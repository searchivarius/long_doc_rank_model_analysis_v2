"""Batch evaluation for published HF runs, FlexNeuART retrieval and CEDR test runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from tqdm.auto import tqdm

from .evaluation import METHODS, FARRELEVANT_METHODS, MSMARCO_METHODS, evaluate, read_qrels, write_run
from .api_rankers import API_METHODS, DEFAULT_API_MODEL, APIReranker
from .cedr import CEDRCollection
from .hf import DATASET_ID, HFCollection
from .neural import NeuralReranker
from .retrieval import FlexRetriever, read_queries


class EvaluationWorker:
    """Initialize retrieval resources and the optional neural ranker once per worker."""

    def __init__(
        self, backend, collection, method, depth, model_id=None, device="cpu", batch_size=16,
        amp=False, ranker_options=None, api_method=None, api_config=None, cache_dir=None,
    ):
        self.method = method
        self.depth = depth
        self.backend = (
            FlexRetriever(collection, methods=(method,))
            if backend == "flexneuart" else HFCollection(collection) if backend == "hf" else None
        )
        self.reranker = (APIReranker(api_method, model_id, api_config, cache_dir) if api_method else
                         NeuralReranker(model_id, device, batch_size, amp=amp, **(ranker_options or {}))
                         if model_id else None)

    def __call__(self, task):
        query_id, query, cached = task
        scores = self.backend.retrieve(query, self.method, self.depth) if cached is None else cached
        if self.reranker is not None:
            lookup = self.backend.document_text if self.backend is not None else query["documents"].__getitem__
            scores = self.reranker.rerank(query["text_raw"], scores, lookup)
        return query_id, scores


def rank_queries(
    tasks, *, backend, collection, method, depth=100, model_id=None,
    devices=("cpu",), workers=1, batch_size=16, amp=False,
    ranker_options=None, api_method=None, api_config=None, cache_dir=None, total=None,
):
    """Rank plain Python query records, optionally using a pool of device workers.

    Each task is (query_id, query fields, cached scores or None).
    """
    if workers < 1 or depth < 1 or batch_size < 1 or not devices:
        raise ValueError("Specify positive workers, depth and batch_size and at least one device")
    if model_id and workers < len(devices):
        raise ValueError("Use at least one worker per selected device")
    args = (backend, collection, method, depth, model_id)
    options = dict(ranker_options=ranker_options, api_method=api_method, api_config=api_config, cache_dir=cache_dir)
    if workers == 1:
        worker = EvaluationWorker(*args, device=devices[0], batch_size=batch_size, amp=amp, **options)
        return dict(worker(task) for task in tqdm(tasks, desc=method, total=total))

    import multiprocess
    from mtasklite import ExceptionBehaviour, delayed_init
    from mtasklite.processes import pqdm

    # JNI and accelerator runtimes must be initialized in the child process.
    multiprocess.set_start_method("spawn", force=True)
    delayed_worker = delayed_init(EvaluationWorker)
    pool_workers = [
        delayed_worker(*args, device=devices[i % len(devices)], batch_size=batch_size, amp=amp, **options)
        for i in range(workers)
    ]
    with pqdm(tasks, pool_workers, exception_behaviour=ExceptionBehaviour.IMMEDIATE,
              desc=method, total=total) as results:
        return dict(results)


def evaluate_split(
    *, backend="hf", collection=None, split=None, methods=None, depth=100,
    neural=False, candidate_method=None, model_id=None,
    rerank_depth=100, devices=("cpu",), workers=1, batch_size=16, amp=False,
    max_queries=None, output_dir=None, revision=None, max_doc_len=None, max_query_len=None,
    api_method=None, api_model=None, api_config=None, cache_dir=None, cedr_files=None,
):
    """Return aggregate metrics for one split.

    candidate_method selects the classical run used for neural reranking.
    model_id identifies the neural reranker and is required when neural=True.
    amp enables FP16 mixed-precision inference on CUDA or MPS.
    """
    if backend not in ("hf", "flexneuart", "cedr"):
        raise ValueError(f"Unknown backend: {backend}")
    if neural and not model_id:
        raise ValueError("Specify model_id when neural=True")
    if neural and amp and any(str(device).split(":")[0] not in ("cuda", "mps") for device in devices):
        raise ValueError("FP16 AMP requires CUDA or MPS devices")
    if depth < 1 or rerank_depth < 1 or (max_queries is not None and max_queries < 1):
        raise ValueError("Candidate depths and query limit must be positive")
    if neural and api_method:
        raise ValueError("Select either neural or API reranking per invocation")
    if api_method and api_method not in API_METHODS:
        raise ValueError(f"Unknown API ranker: {api_method}")
    ranker_options = dict(revision=revision, max_doc_len=max_doc_len, max_query_len=max_query_len)
    rerank = neural or api_method is not None
    if api_method:
        model_id = api_model or DEFAULT_API_MODEL
        if cache_dir is None and output_dir is not None:
            cache_dir = Path(output_dir) / "api_cache"
    if workers < 1 or not devices or batch_size < 1:
        raise ValueError("Specify positive workers and batch_size and at least one device")
    if neural and workers < len(devices):
        raise ValueError("Use at least one worker per selected device")
    if backend == "cedr":
        if collection is None:
            raise ValueError("Specify the CEDR export directory with --collection")
        split = split or (Path(collection).parent.name if Path(collection).name == "text_raw" else "test")
        return _evaluate_cedr(collection, split, depth, rerank_depth, model_id if rerank else None,
                              devices, workers, batch_size, amp, max_queries, output_dir,
                              ranker_options, api_method, api_config, cache_dir, cedr_files)
    msmarco = backend == "flexneuart" and collection is not None and (
        Path(collection).name == "msmarco_doc_v1"
        or (Path(collection).expanduser() / "exper_desc/bm25_doc2query_conf.json").is_file()
    )
    allowed_methods = MSMARCO_METHODS if msmarco else FARRELEVANT_METHODS
    methods = tuple(allowed_methods if methods is None else methods)
    candidate_method = candidate_method or allowed_methods[-1]
    split = split or ("dev" if msmarco else "dev_official_sample1K")
    if any(method not in allowed_methods for method in (*methods, candidate_method)):
        raise ValueError(f"Available methods for this collection: {allowed_methods}")

    if backend == "hf":
        collection = collection or DATASET_ID
        data = HFCollection(collection)
        queries, qrels = data.queries(split), data.qrels(split)
    else:
        collection = Path(collection or default_collection()).expanduser().resolve()
        queries = read_queries(collection, split)
        qrels = read_qrels(collection / "input_data" / split / "qrels.txt")
        if split == "dev_official_sample1K":
            qrels = {qid: rels for qid, rels in qrels.items() if qid in queries}
        if workers == 1:
            selected_methods = set(methods)
            if rerank:
                selected_methods.add(candidate_method)
            data = FlexRetriever(collection, methods=selected_methods)
    missing = set(qrels).difference(queries)
    if missing:
        raise ValueError(f"Judgments have no query text: {sorted(missing)[:5]}")
    query_ids = list(qrels)[:max_queries]
    qrels = {qid: qrels[qid] for qid in query_ids}

    rows = []
    neural_candidates = None
    for method in methods:
        if backend == "hf":
            cached = data.run(method, split, depth)
            run = {qid: cached.get(qid, {}) for qid in query_ids}
        elif workers == 1:
            run = {
                qid: data.retrieve(queries[qid], method, depth)
                for qid in tqdm(query_ids, desc=method)
            }
        else:
            tasks = [(qid, queries[qid], None) for qid in query_ids]
            run = rank_queries(
                tasks, backend=backend, collection=collection, method=method, depth=depth,
                devices=devices, workers=workers, batch_size=batch_size,
            )
        # HF publishes separate runs at each depth. Use the matching cached
        # candidate run, even when classical metrics use a larger depth.
        if rerank and method == candidate_method and depth == rerank_depth:
            neural_candidates = run
        rows.append(_report(qrels, run, split, method, depth, output_dir))

    if rerank:
        if neural_candidates is None and backend == "hf":
            neural_candidates = data.run(candidate_method, split, rerank_depth)
        if workers == 1:
            reranker = (APIReranker(api_method, model_id, api_config, cache_dir) if api_method else
                        NeuralReranker(model_id, devices[0], batch_size, amp=amp, **ranker_options))
            run = {}
            for qid in tqdm(query_ids, desc=f"{candidate_method}_{api_method or 'neural'}"):
                candidates = (
                    data.retrieve(queries[qid], candidate_method, rerank_depth)
                    if neural_candidates is None else neural_candidates.get(qid, {})
                )
                run[qid] = reranker.rerank(queries[qid]["text_raw"], candidates, data.document_text)
        else:
            if backend == "hf":
                # Prepare the Arrow cache before the workers open it.
                _ = data.passages
            tasks = [
                (qid, queries[qid], None if neural_candidates is None else neural_candidates.get(qid, {}))
                for qid in query_ids
            ]
            run = rank_queries(
                tasks, backend=backend, collection=collection, method=candidate_method, depth=rerank_depth,
                model_id=model_id, devices=devices, workers=workers, batch_size=batch_size, amp=amp,
                ranker_options=ranker_options, api_method=api_method, api_config=api_config, cache_dir=cache_dir,
            )
        rows.append(_report(
            qrels, run, split, f"{candidate_method}_{api_method or 'neural'}", rerank_depth, output_dir,
            model_id=model_id, amp=amp, settings=api_config if api_method else ranker_options,
        ))
    return rows


def _evaluate_cedr(collection, split, depth, rerank_depth, model_id, devices, workers,
                   batch_size, amp, max_queries, output_dir, ranker_options,
                   api_method, api_config, cache_dir, cedr_files):
    data = CEDRCollection(collection, **(cedr_files or {}))
    queries, qrels, candidates = data.load(max_queries=max_queries,
                                           depth=max(depth, rerank_depth) if model_id else depth,
                                           need_documents=bool(model_id))
    baseline = {qid: dict(list(scores.items())[:depth]) for qid, scores in candidates.items()}
    rows = [_report(qrels, baseline, split, "cedr", depth, output_dir)]
    if model_id:
        candidates = {qid: dict(list(scores.items())[:rerank_depth]) for qid, scores in candidates.items()}
        if workers == 1:
            reranker = (APIReranker(api_method, model_id, api_config, cache_dir) if api_method else
                        NeuralReranker(model_id, devices[0], batch_size, amp=amp, **ranker_options))
            run = {qid: reranker.rerank(queries[qid]["text_raw"], scores, data.document_text)
                   for qid, scores in tqdm(candidates.items(), desc="cedr reranking")}
        else:
            # Transfer only one query's candidate texts to a worker, rather than
            # reopening the full CEDR document export in each spawned process.
            tasks = ((qid, dict(queries[qid], documents={did: data.document_text(did) for did in scores}), scores)
                     for qid, scores in candidates.items())
            run = rank_queries(tasks, backend="cedr", collection=None, method="cedr", depth=rerank_depth,
                               model_id=model_id, devices=devices, workers=workers, batch_size=batch_size,
                               amp=amp, ranker_options=ranker_options, api_method=api_method,
                               api_config=api_config, cache_dir=cache_dir, total=len(candidates))
        rows.append(_report(qrels, run, split, f"cedr_{api_method or 'neural'}", rerank_depth,
                            output_dir, model_id=model_id, amp=amp,
                            settings=api_config if api_method else ranker_options))
    return rows


def _report(qrels, run, split, method, depth, output_dir, *, model_id=None, amp=False, settings=None):
    aggregate, per_query = evaluate(qrels, run)
    row = {"split": split, "method": method, "depth": depth, **aggregate}
    if model_id is not None:
        row.update(model_id=str(model_id), amp=amp)
        if settings:
            row["settings"] = settings
    if output_dir is not None:
        directory = Path(output_dir) / split
        directory.mkdir(parents=True, exist_ok=True)
        if model_id is not None:
            identity = hashlib.sha256(json.dumps([str(model_id), amp, settings], sort_keys=True, default=str).encode()).hexdigest()[:12]
            directory = directory / identity
            directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"{method}_{depth}"
        write_run(run, stem.with_suffix(".trec"), method)
        stem.with_suffix(".metrics.json").write_text(
            json.dumps({"aggregate": row, "per_query": per_query}, indent=2) + "\n",
            encoding="utf-8",
        )
    return row


def default_collection():
    return Path(os.environ.get("COLLECT_ROOT", "~/data/flexneuart_collections")).expanduser() / "msmarco_farrelevant"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hf", "flexneuart", "cedr"), default="hf")
    parser.add_argument("--collection", help="HF dataset ID, FlexNeuART collection or CEDR export directory")
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--methods", choices=METHODS, nargs="*", default=None)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--neural", action="store_true", help="also evaluate neural reranking")
    parser.add_argument("--candidate-method", "--neural-method",
                        choices=METHODS, default=None,
                        help="classical candidate run for neural reranking")
    parser.add_argument("--model", help="HF model ID or local model directory (required with --neural)")
    parser.add_argument("--revision", help="HF revision, e.g. seed-1")
    parser.add_argument("--max-doc-len", type=int, help="override exported tokenizer document limit")
    parser.add_argument("--max-query-len", type=int, help="override exported tokenizer query limit")
    parser.add_argument("--api-ranker", choices=API_METHODS)
    parser.add_argument("--api-model", help=f"API model ID (default {DEFAULT_API_MODEL})")
    parser.add_argument("--api-config", type=Path, help="JSON API ranker settings")
    parser.add_argument("--cache-dir", type=Path, help="persistent API result cache")
    for name in ("query-file", "doc-file", "run-file", "qrels-file"):
        parser.add_argument(f"--{name}", type=Path, help="override CEDR input file")
    parser.add_argument("--amp", action="store_true", help="use FP16 AMP for neural reranking on CUDA or MPS")
    parser.add_argument("--rerank-depth", type=int, default=100)
    parser.add_argument("--devices", nargs="+", default=["cpu"], help="e.g. cpu, mps, cuda:0 cuda:1")
    parser.add_argument("--workers", type=int, help="default: one worker per selected device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-queries", type=int, help="limit each split for a quick smoke test")
    parser.add_argument("--output-dir", type=Path, help="optionally export TREC runs and per-query metrics")
    args = parser.parse_args()
    if args.neural and not args.model:
        parser.error("--neural requires --model")
    if args.workers is None:
        args.workers = len(args.devices)
    rows = []
    api_config = json.loads(args.api_config.read_text()) if args.api_config else None
    cedr_files = {name: getattr(args, name) for name in ("query_file", "doc_file", "run_file", "qrels_file") if getattr(args, name)}
    for split in args.split or [None]:
        rows.extend(evaluate_split(
            backend=args.backend, collection=args.collection, split=split,
            methods=args.methods, depth=args.depth, neural=args.neural,
            candidate_method=args.candidate_method, model_id=args.model, rerank_depth=args.rerank_depth,
            devices=args.devices, workers=args.workers, batch_size=args.batch_size, amp=args.amp,
            max_queries=args.max_queries, output_dir=args.output_dir, revision=args.revision,
            max_doc_len=args.max_doc_len, max_query_len=args.max_query_len,
            api_method=args.api_ranker, api_model=args.api_model, api_config=api_config,
            cache_dir=args.cache_dir, cedr_files=cedr_files,
        ))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
