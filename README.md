# Positional bias in long-document ranking

**License.** The [Apache License v2](LICENSE) applies only to the code in this repository. The released models were trained on MS MARCO, whose [terms of use](https://microsoft.github.io/msmarco/Submission.html#terms-and-conditions) limit dataset use to non-commercial research. The models and datasets are excluded from the code license.

This repository accompanies our IJCNLP–AACL 2025 paper,
[Positional Bias in Long-Document Ranking: Impact, Assessment, and Mitigation](https://aclanthology.org/2025.ijcnlp-long.46/),
by Leonid Boytsov, David Akinpelu, Nipun Katyal, Tianyi Lin, Fangwei Gao,
Yutian Zhao, Jeffrey Huang, and Eric Nyberg. The [preprint](https://arxiv.org/abs/2207.01262)
contains additional details.

## Data and models

- [MS MARCO FarRelevant](https://huggingface.co/datasets/searchivarius-tech/msmarco_farrelevant)
  includes the full and 1K dev splits, cached BM25 top-100 runs, and the synthetic CEDR export.
  See the [dataset description](MSMARCO_FarRelevant.md).
- [MS MARCO Doc v1 original and debiased training exports](https://huggingface.co/datasets/searchivarius-tech/msmarco-doc-v1)
  contain CEDR query and document text, training pairs, qrels and validation candidates.
- [Preprocessed MS MARCO Doc v1 collection](https://pub-31b207e206fc448aa58401dc893868ae.r2.dev/msmarco_doc_v1_2024-07-18.tar.bz2)
  provides the native data for live FlexNeuART retrieval.
- [Original SentenceBERT triples](https://huggingface.co/datasets/searchivarius-tech/msmarco-doc-v1-sbert-original)
  and [debiased SentenceBERT triples](https://huggingface.co/datasets/searchivarius-tech/msmarco-doc-v1-sbert-debiased)
  are also available.
- Native downloads use the [FlexNeuART collection registry](https://github.com/searchivarius-tech/FlexNeuART-registry).

The following released ELECTRA rerankers have revisions `seed-0`, `seed-1`, and
`seed-2`. The default `main` revision uses seed 0.

| Ranker | Original MS MARCO | Debiased MS MARCO |
| --- | --- | --- |
| MaxP | [Model](https://huggingface.co/searchivarius-tech/maxp-electra-original-mmarco) | [Model](https://huggingface.co/searchivarius-tech/maxp-electra-debiased-mmarco) |
| PARADE Attn | [Model](https://huggingface.co/searchivarius-tech/parade-attn-electra-original-mmarco) | [Model](https://huggingface.co/searchivarius-tech/parade-attn-electra-debiased-mmarco) |
| PARADE Transf-RAND-L2 | [Model](https://huggingface.co/searchivarius-tech/parade-transf-rand-l2-electra-original-mmarco) | [Model](https://huggingface.co/searchivarius-tech/parade-transf-rand-l2-electra-debiased-mmarco) |

## Evaluation

Use Python 3.10+ and install the package from this repository.

```sh
python -m pip install -e .
longdoc-evaluate --backend hf --split dev_official_sample1K --depth 100
```

- [Hugging Face evaluation](notebooks/evaluate_hf.ipynb) uses cached FarRelevant
  runs and HF models without FlexNeuART.
- [FlexNeuART evaluation](notebooks/evaluate_flexneuart.ipynb) provides live
  BM25 retrieval, interactive search and fresh evaluation.
- [CEDR evaluation](notebooks/evaluate_cedr.ipynb) reranks downloaded validation
  candidates from MS MARCO or FarRelevant using FlexNeuART's Python data readers.
- All three support the HF neural rankers and the RankGPT and UMBRELA API rankers.
  We used a [custom UMBRELA fork](https://github.com/searchivarius/umbrela)
  that keeps the judging code and removes extra dependencies.
  Install `.[api]` for the API workflows. It currently installs `umbrela==0.0.7`
  from PyPI. GPT-6 Luna (`gpt-6-luna`) is the default
  OpenAI model.

<!-- CEDR_RESULTS_START -->

## Released model CEDR validation results

Run `python scripts/evaluate_cedr_models.py --seed 0 --devices mps --amp` to populate the comparison table and save the aggregate metrics. The script also works with CUDA and CPU devices.

MS MARCO Doc v1 uses a 1,000-query sample of the 5,193-query dev partition, with up to 50 fixed CEDR candidates per query. FarRelevant uses `dev_official_sample1K`, a 1,000-query subset of the 6,980-query dev partition, with up to 100 candidates per query. These are sampled candidate reranking results using the published model tokenizer limits.

<!-- CEDR_RESULTS_END -->

## Full reproduction

See [REPRODUCTION.md](REPRODUCTION.md) for collection preparation, caching runs,
CLI examples, original/debiased/FarRelevant model training in FlexNeuART, and
[the SentenceBERT converter](REPRODUCTION.md#generate-sentencebert-training-data).
See the [historical scripts](hist_scripts/README.md) and [model configurations](model_conf/README.md)
for training recipes, the [notebook guide](notebooks/README.md) for evaluation
and paper figures, and the [cached TREC runs](trec_runs_cached/README.md) for
the candidate lists used by historical rerankers.
