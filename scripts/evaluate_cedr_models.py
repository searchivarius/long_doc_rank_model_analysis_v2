#!/usr/bin/env python3
"""Evaluate one seed of all released long-document rankers on two CEDR pools."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
README_START = "<!-- CEDR_RESULTS_START -->"
README_END = "<!-- CEDR_RESULTS_END -->"

MODELS = (
    ("MaxP", "maxp-electra"),
    ("PARADE Attn", "parade-attn-electra"),
    ("PARADE Transf-RAND-L2", "parade-transf-rand-l2-electra"),
)
VARIANTS = {"original": 1431, "debiased": 8109}
DATASETS = (
    ("msmarco_original", "msmarco_doc_v1/derived_data/training/original/text_raw", 50),
    ("farrelevant", "msmarco_farrelevant/derived_data/training/synthetic/text_raw", 100),
)
INPUT_FILES = ("data_query.tsv", "data_docs.tsv", "test_run.txt", "qrels.txt")
METRICS = ("NDCG@10", "NDCG@20", "NDCG@100", "P@20", "MAP", "MRR", "Recall")
QUERY_COUNT = 1000
QUERY_LIMIT = 32


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temp_path = Path(out.name)
        out.write(content)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_inputs(collection: Path) -> tuple[dict, list[str]]:
    files = {}
    for name in INPUT_FILES:
        path = collection / name
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        files[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for name in ("test_run.txt", "qrels.txt"):
        files[name]["sha256"] = sha256_file(collection / name)
    with (collection / "test_run.txt").open(encoding="utf-8") as source:
        query_ids = list(dict.fromkeys(line.split()[0] for line in source if line.strip()))
    if len(query_ids) != QUERY_COUNT:
        raise ValueError(f"Expected {QUERY_COUNT} CEDR queries in {collection}, found {len(query_ids)}")
    return files, query_ids


def evaluation_command(job: dict, output_dir: Path) -> list[str]:
    command = [
        sys.executable, "-m", "long_doc_rank_model_analysis.evaluate",
        "--backend", "cedr", "--collection", job["collection"],
        "--split", job["dataset"], "--neural", "--model", job["model_id"],
        "--revision", job["revision"], "--depth", str(job["depth"]),
        "--rerank-depth", str(job["depth"]), "--devices", *job["devices"],
        "--workers", str(job["workers"]), "--batch-size", str(job["batch_size"]),
        "--output-dir", str(output_dir),
    ]
    if job["amp"]:
        command.append("--amp")
    if job["max_queries"] is not None:
        command.extend(["--max-queries", str(job["max_queries"])])
    return command


def read_metrics(path: Path, job: dict, query_ids: list[str]) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    aggregate = report["aggregate"]
    expected = {
        "method": "cedr_neural", "model_id": job["model_id"],
        "split": job["dataset"], "depth": job["depth"],
        "amp": job["amp"], "queries": len(query_ids),
    }
    if any(aggregate.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected evaluation metadata in {path}")
    if aggregate.get("settings") != {
        "revision": job["revision"], "max_doc_len": None, "max_query_len": None,
    }:
        raise ValueError(f"Unexpected revision or tokenizer overrides in {path}")
    if set(report["per_query"]) != set(query_ids):
        raise ValueError(f"Unexpected evaluation query IDs in {path}")
    if any(not math.isfinite(aggregate[metric]) for metric in METRICS):
        raise ValueError(f"Non-finite aggregate metrics in {path}")
    return aggregate


def trec_path(metrics_path: Path) -> Path:
    return metrics_path.with_name(metrics_path.name.removesuffix(".metrics.json") + ".trec")


def run_logged(command: list[str], log_path: Path) -> None:
    # Preserve carriage returns from tqdm so its progress bar updates in place.
    with log_path.open("wb") as log:
        log.write((shlex.join(command) + "\n\n").encode("utf-8"))
        log.flush()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONUNBUFFERED": "1"}) as process:
            for chunk in iter(process.stdout.read1, b""):
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)


def cache_settings(job: dict) -> dict:
    """Reuse completed scores when only batching or worker parallelism changes."""
    settings = dict(job)
    del settings["batch_size"]
    del settings["workers"]
    return settings


def fingerprint(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def run_job(raw_root: Path, job: dict, query_ids: list[str]) -> dict:
    settings = cache_settings(job)
    model_name = job["model_id"].split("/")[-1]
    model_dir = raw_root / job["dataset"] / model_name
    job_dir = model_dir / fingerprint(settings)
    marker = job_dir / "completed.json"
    label = f'{job["dataset"]} / {job["model_id"]}@{job["revision"]}'
    # Older sweeps hashed workers and sometimes batch size as well. Check
    # existing markers before launching another evaluation.
    legacy = model_dir / fingerprint(job) / "completed.json"
    for candidate in dict.fromkeys([legacy, marker, *sorted(model_dir.glob("*/completed.json"))]):
        if not candidate.is_file():
            continue
        try:
            saved = json.loads(candidate.read_text(encoding="utf-8"))
            saved_job = saved["job"]
            if cache_settings(saved_job) != settings:
                continue
            metrics_path = candidate.parent / saved["metrics"]
            if (sha256_file(metrics_path) != saved["metrics_sha256"]
                    or sha256_file(trec_path(metrics_path)) != saved["trec_sha256"]):
                raise ValueError("Saved output differs from the completed job")
            result = read_metrics(metrics_path, job, query_ids)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Skipping invalid cache entry for {label}: {error}", flush=True)
        else:
            print(f'Reusing {label} (saved batch size {saved_job["batch_size"]}, '
                  f'workers {saved_job["workers"]})', flush=True)
            return summary_row(saved_job, result)

    job_dir.mkdir(parents=True, exist_ok=True)
    # Keep failed attempts and their logs separate from subsequent runs.
    attempt = Path(mkdtemp(prefix="attempt-", dir=job_dir))
    log_path = attempt / "evaluation.log"
    command = evaluation_command(job, attempt)
    print(f"Evaluating {label}\n  Log: {log_path}", flush=True)
    run_logged(command, log_path)

    matches = list(attempt.glob(f'{job["dataset"]}/*/cedr_neural_{job["depth"]}.metrics.json'))
    if len(matches) != 1:
        raise ValueError(f"Expected one neural metrics file under {attempt}, found {len(matches)}")
    metrics_path = matches[0]
    result = read_metrics(metrics_path, job, query_ids)
    write_atomic(marker, json.dumps({
        "job": job,
        "metrics": str(metrics_path.relative_to(job_dir)),
        "metrics_sha256": sha256_file(metrics_path),
        "trec_sha256": sha256_file(trec_path(metrics_path)),
    }, indent=2) + "\n")
    return summary_row(job, result)


def summary_row(job: dict, metrics: dict) -> dict:
    return {
        "dataset": job["dataset"], "model_id": job["model_id"],
        "architecture": job["architecture"], "training_data": job["training_data"],
        "revision": job["revision"], "max_query_len": QUERY_LIMIT,
        "max_doc_len": job["max_doc_len"], "candidate_depth": job["depth"],
        "queries": metrics["queries"], "devices": " ".join(job["devices"]),
        "workers": job["workers"], "batch_size": job["batch_size"], "amp": job["amp"],
        "test_run_sha256": job["input_files"]["test_run.txt"]["sha256"],
        "qrels_sha256": job["input_files"]["qrels.txt"]["sha256"],
        **{metric: metrics[metric] for metric in METRICS},
    }


def write_summary(path: Path, rows: list[dict]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, buffer.getvalue())


def readme_section(rows: list[dict], summary_path: Path, revision: str) -> str:
    by_model = {(row["model_id"], row["dataset"]): row for row in rows}
    if len(rows) != len(MODELS) * len(VARIANTS) * len(DATASETS):
        raise ValueError("Expected twelve complete model/dataset results")
    lines = [
        "## Released model validation results",
        "",
        f"We rerank the fixed candidates in `test_run.txt` from the [downloaded exports](REPRODUCTION.md#validate-rankers-on-downloaded-candidates) in CEDR format. We use Hugging Face revision `{revision}` for each model. Query and document limits follow the published tokenizer defaults.",
        "",
        "MS MARCO Doc v1 results use a 1,000-query sample of the 5,193-query dev partition, with up to 50 candidates per query. FarRelevant results use `dev_official_sample1K`, a 1,000-query subset of the 6,980-query dev partition, with up to 100 candidates per query. These are sampled candidate reranking results. All queries are included, including those without a relevant retrieved candidate.",
        "",
    ]
    if summary_path.is_relative_to(REPO_ROOT):
        relative = summary_path.relative_to(REPO_ROOT).as_posix()
        lines.append(f"[Full aggregate metrics and settings](<{relative}>).")
        lines.append("")
    lines.extend([
        "| Ranker | Training data | Query / doc tokens | MS MARCO NDCG@10 | MS MARCO MRR@50 | FarRelevant NDCG@10 | FarRelevant MRR@100 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for architecture, model_prefix in MODELS:
        for variant, max_doc_len in VARIANTS.items():
            model_id = f"searchivarius-tech/{model_prefix}-{variant}-mmarco"
            msmarco = by_model[model_id, "msmarco_original"]
            far = by_model[model_id, "farrelevant"]
            lines.append(f"| {architecture} | {variant} | {QUERY_LIMIT} / {max_doc_len:,} | "
                         f"{msmarco['NDCG@10']:.4f} | {msmarco['MRR']:.4f} | "
                         f"{far['NDCG@10']:.4f} | {far['MRR']:.4f} |")
    return "\n".join(lines).rstrip()


def update_readme(rows: list[dict], summary_path: Path, revision: str) -> None:
    content = README.read_text(encoding="utf-8")
    if content.count(README_START) != 1 or content.count(README_END) != 1:
        raise ValueError("Expected one marked CEDR results section in README.md")
    prefix, rest = content.split(README_START, 1)
    _, suffix = rest.split(README_END, 1)
    section = readme_section(rows, summary_path, revision)
    write_atomic(README, f"{prefix}{README_START}\n\n{section}\n\n{README_END}{suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--workers", type=int, help="Default: one worker per selected device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-queries", type=int, help="Use a separate smoke output directory")
    parser.add_argument("--output-root", "--output-dir", type=Path, default=REPO_ROOT / "results/cedr")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = len(args.devices)
    if args.workers < len(args.devices) or args.batch_size < 1:
        parser.error("Require at least one worker per device and a positive batch size")
    if args.amp and any(device.split(":")[0] not in ("cuda", "mps") for device in args.devices):
        parser.error("FP16 AMP requires CUDA or MPS devices")
    if args.max_queries is not None and not 1 <= args.max_queries <= QUERY_COUNT:
        parser.error(f"--max-queries must be between 1 and {QUERY_COUNT}")

    root = args.output_root.expanduser().resolve()
    revision = f"seed-{args.seed}"
    if args.max_queries is not None:
        output = root / "smoke" / revision / f"queries-{args.max_queries}"
    else:
        output = root / revision
        content = README.read_text(encoding="utf-8")
        if content.count(README_START) != 1 or content.count(README_END) != 1:
            parser.error("Expected one marked CEDR results section in README.md")

    collection_root = Path(os.environ.get("COLLECT_ROOT", "~/data/flexneuart_collections")).expanduser().resolve()
    datasets = []
    for dataset, relative_path, depth in DATASETS:
        collection = collection_root / relative_path
        files, query_ids = dataset_inputs(collection)
        datasets.append((dataset, collection, depth, files, query_ids[:args.max_queries]))

    rows = []
    for architecture, model_prefix in MODELS:
        for variant, max_doc_len in VARIANTS.items():
            for dataset, collection, depth, files, query_ids in datasets:
                job = {
                    "dataset": dataset, "collection": str(collection), "depth": depth,
                    "input_files": files, "architecture": architecture, "training_data": variant,
                    "model_id": f"searchivarius-tech/{model_prefix}-{variant}-mmarco",
                    "revision": revision, "max_doc_len": max_doc_len,
                    "devices": args.devices, "workers": args.workers, "batch_size": args.batch_size,
                    "amp": args.amp, "max_queries": args.max_queries,
                }
                rows.append(run_job(output / "raw", job, query_ids))

    summary_path = output / "summary.tsv"
    write_summary(summary_path, rows)
    print(f"Aggregate results: {summary_path}", flush=True)
    if args.max_queries is None:
        update_readme(rows, summary_path, revision)
        print(f"Updated {README}", flush=True)


if __name__ == "__main__":
    main()
