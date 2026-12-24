"""API rerankers using the paper's RankGPT and UMBRELA implementations."""

import hashlib
import json
import os
from pathlib import Path
from importlib.resources import files
from time import sleep

from .cache_handler import CacheManagerJSON
from .chunk_utils import combine_adjacent_chunks, extract_n_chunks, extract_sentences_up_to_the_limit
from .llm_judge_utils import extract_judgment, judge_query_doc_pair
from .rank_gpt_lib import OpenaiClient, sliding_windows

DEFAULT_API_MODEL = "gpt-6-luna"
API_METHODS = ("rankgpt", "umbrela", "umbrela_chunk_max", "umbrela_chunk_sum")
DEFAULT_CHUNKING = {
    "max_chunk_size": 256, "max_chunk_qty": 24, "chunk_merge_qty": 2,
    "chunk_merge_stride": 1, "heuristic_max_avg_tok_size": 10,
}
DEFAULT_TOKENIZATION = {"tokenizer_model": "bert-base-uncased", "spacy_model": "en_core_web_sm"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _retry(call):
    for attempt in range(3):
        try:
            return call()
        except Exception:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


class UmbrelaJudge:
    """Use UMBRELA's Bing relevance prompt and parser with the current OpenAI API."""

    def __init__(self, model_id, config):
        from umbrela.utils import common_utils

        self.model_id = model_id
        self.common_utils = common_utils
        if config.get("prompt_type", "bing") != "bing":
            raise ValueError("The API ranker uses UMBRELA's Bing relevance prompt")
        prompt_file = config.get("prompt_file")
        self.prompt = (Path(prompt_file).read_text(encoding="utf-8") if prompt_file else
                       files("umbrela").joinpath("prompts/qrel_fewshot_bing.txt").read_text(encoding="utf-8"))
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_API_KEY")
        self.client = OpenaiClient(key)
        self.max_tokens = config.get("max_completion_tokens", 128)

    def judge(self, request_dict):
        pairs = self.common_utils.preprocess_request_dict(request_dict)
        prompts = self.common_utils.generate_prompts(pairs, "", self.prompt)
        judgments = []
        for prompt, (query, text) in zip(prompts, pairs):
            kwargs = {"max_completion_tokens": self.max_tokens}
            if self.model_id.startswith("gpt-6"):
                kwargs["reasoning_effort"] = "none"
            else:
                kwargs["temperature"] = 0
            response = self.client.chat(model=self.model_id, messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ], return_text=True, **kwargs)
            try:
                normalized = json.dumps(json.loads(response))
            except (TypeError, ValueError):
                normalized = response or ""
            score, valid = self.common_utils.parse_fewshot_response(normalized, text, query)
            if not valid:
                raise ValueError("Invalid UMBRELA relevance response")
            judgments.append({"judgment": score})
        return judgments


class APIReranker:
    def __init__(self, method, model_id=DEFAULT_API_MODEL, config=None, cache_dir=None):
        from dotenv import load_dotenv

        load_dotenv()
        self.method = method
        self.model_id = model_id
        self.config = dict(config or {})
        self.cache = CacheManagerJSON(str(Path(cache_dir).expanduser())) if cache_dir else None
        if method not in API_METHODS:
            raise ValueError(f"Unknown API reranker: {method}")
        if method == "rankgpt":
            if model_id.startswith("claude"):
                self.api_key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
            else:
                self.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_API_KEY")
        else:
            self.judge = UmbrelaJudge(model_id, self.config)
        if method.startswith("umbrela_chunk") or self.config.get("prefix_config"):
            import spacy
            from transformers import AutoTokenizer

            tokenizer_config = self.config.get("prefix_config") or self.config.get("tokenization", DEFAULT_TOKENIZATION)
            nlp = spacy.load(tokenizer_config["spacy_model"], disable=["ner", "parser", "tagger"])
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            self.sentencizer = lambda text: nlp(text).sents
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config["tokenizer_model"])

    def _judge(self, query, doc_id, text):
        return float(_retry(lambda: extract_judgment(judge_query_doc_pair(
            self.judge, _digest(query), doc_id, query, text,
        ))))

    def _chunk_scores(self, query, doc_id, text):
        config = DEFAULT_CHUNKING | self.config.get("chunking", {})
        key = _digest(["umbrela_chunks", self.model_id, self.config, self.judge.prompt, query, doc_id, text])
        if self.cache:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        chunks = extract_n_chunks(text, self.sentencizer, self.tokenizer,
                                  max_chunk_qty=config["max_chunk_qty"],
                                  max_chunk_size=config["max_chunk_size"],
                                  heuristic_max_avg_tok_size=config["heuristic_max_avg_tok_size"])
        merged = combine_adjacent_chunks(chunks, span=config["chunk_merge_qty"],
                                        stride=config["chunk_merge_stride"])
        if not merged:
            # An empty document or one without a complete sentence is still a candidate.
            tokens = self.tokenizer.tokenize(text)[:config["max_chunk_size"]]
            merged = [(0, self.tokenizer.convert_tokens_to_string(tokens))]
        scores = [self._judge(query, doc_id, chunk) for _, chunk in merged]
        if self.cache:
            self.cache.put(key, scores)
        return scores

    def rerank(self, query, candidates, document_text):
        if not candidates:
            return {}
        hits = [{"doc_id": did, "content": document_text(did)} for did in candidates]
        prompt = getattr(getattr(self, "judge", None), "prompt", None)
        key = _digest([self.method, self.model_id, self.config, prompt, query, hits, list(candidates.items())])
        if self.cache:
            cached = self.cache.get(key)
            if cached is not None:
                return dict(cached)
        if self.method == "rankgpt":
            prefix = self.config.get("prefix_config")
            if prefix:
                for hit in hits:
                    hit["content"] = extract_sentences_up_to_the_limit(
                        hit["content"], self.sentencizer, self.tokenizer,
                        max_tok_qty=prefix["max_tok_qty"],
                        heuristic_max_avg_tok_size=prefix.get("heuristic_max_avg_tok_size"),
                    )
            result = _retry(lambda: sliding_windows(
                {"query": query, "hits": hits}, rank_start=0, rank_end=len(hits),
                window_size=self.config.get("window_size", 20), step=self.config.get("step", 10),
                model_name=self.model_id, api_key=self.api_key,
            ))
            scores = {hit["doc_id"]: -float(rank) for rank, hit in enumerate(result["hits"])}
        else:
            scores = {}
            for hit in hits:
                did, text = hit["doc_id"], hit["content"]
                if self.method == "umbrela":
                    score = self._judge(query, did, text)
                else:
                    chunk_scores = self._chunk_scores(query, did, text)
                    score = max(chunk_scores) if self.method.endswith("max") else sum(chunk_scores)
                # The historical scoring adds a small random value to break ties.
                # Hash-based jitter makes the tie break reproducible across cache resumes.
                scores[did] = score + 0.1 * int(_digest([query, did])[:12], 16) / 16**12
            scores = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
        if self.cache:
            self.cache.put(key, list(scores.items()))
        return scores
