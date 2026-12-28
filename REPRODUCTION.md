# Reproducing the positional bias experiments

The evaluation entry points are `longdoc-evaluate`, `scripts/evaluate.py` and
`long_doc_rank_model_analysis.evaluate.evaluate_split`. They follow the KazQAD
IR baselines implementation. Three backends use the same candidate-score
representation, neural and API rerankers, and TREC evaluation.

## Setup

```sh
python -m pip install -e .
# Optional, depending on the workflow:
python -m pip install -e '.[flexneuart,api]' jupyter
```

The HF-only backend needs the base package. CEDR evaluation needs `.[cedr]`
for the FlexNeuART Python CEDR readers, with no JVM initialization. Live
retrieval requires JDK 17 or later and FlexNeuART additional scripts.

```sh
./scripts/install_flexneuart_extra.sh "$HOME/flexneuart_scripts" 0
./scripts/prepare_flexneuart_collection.sh msmarco_farrelevant
```

On Apple Silicon the installer wrapper uses the macOS 26.5 SDK when available
and `SDKROOT` is unset. The preparation script downloads missing native
FarRelevant resources from the collection registry and builds its `text_raw`
forward index. The scripts respect `COLLECT_ROOT` (default
`~/data/flexneuart_collections`), `FLEXNEUART_SCRIPTS_DIR`, and the optional local
registry checkout `FLEXNEUART_REGISTRY_DIR`.

For live MS MARCO Doc v1 retrieval, download the
[preprocessed MS MARCO Doc v1 collection](https://pub-31b207e206fc448aa58401dc893868ae.r2.dev/msmarco_doc_v1_2024-07-18.tar.bz2).
The native collection uses FlexNeuART preprocessing and Doc2Query expansion,
including `input_data/docs` and the `dev`, `test2019`, and `test2020` query/qrel
partitions. The registered MS MARCO dataset contains the CEDR exports.
Extract the corpus and its BM25 descriptors under `msmarco_doc_v1` and
run `./scripts/prepare_flexneuart_collection.sh msmarco_doc_v1` to build missing
indexes. The BM25 method searches `text` and `bm25_doc2query` searches
`doc2query_text_fusion`, both with the supplied `exper_desc` parameters.

## Cached FarRelevant BM25 runs

From the repository root:

```sh
./scripts/cache_runs_all_n100.sh
# Or generate a single split:
./scripts/cache_runs_all_n100.sh dev_official_sample1K
```

This uses the published index, `exper_desc/bm25_lucene_test.json`, and
`exper_desc/lucene_conf.json` (k1=1.2, b=0.75). The output is
`$COLLECT_ROOT/msmarco_farrelevant/derived_data/trec_runs_cached/bm25_lucene/<split>/run_100.bz2`.
The two splits are `dev_official` (6,980 queries) and `dev_official_sample1K`
(1,000 queries). The full dev and sampled runs are generated separately.
The published HF configuration `bm25_lucene_100` contains both splits. Native
registry resources `runs/bm25_lucene_100/dev_official` and
`runs/bm25_lucene_100/dev_official_sample1K` restore the corresponding files.

The index covers both `bitext` and `dev_official` documents. The HF evaluator uses
both `passages` splits for document text and restricts qrels to the selected
query IDs. FlexNeuART's fake document ID represents an empty retrieval result;
the evaluator excludes it from candidate scoring and counts the query. The
historical run in this repository remains available for the paper's experiments.

## Evaluate FarRelevant with Hugging Face

```sh
longdoc-evaluate --backend hf --split dev_official_sample1K dev_official \
    --depth 100 --output-dir results/hf

longdoc-evaluate --backend hf --split dev_official_sample1K --neural \
    --model searchivarius-tech/maxp-electra-original-mmarco --revision seed-0 \
    --devices mps --batch-size 16 --output-dir results/hf
```

For freshly retrieved runs use `--backend flexneuart`; provide `--collection`
with the native collection directory. For MS MARCO Doc v1, the candidate
method defaults to `bm25_doc2query`. FarRelevant defaults to `bm25_lucene`.

```sh
longdoc-evaluate --backend flexneuart --split dev_official_sample1K \
    --neural --model searchivarius-tech/parade-attn-electra-debiased-mmarco \
    --revision seed-1 --devices cuda:0 cuda:1 --amp --output-dir results/live
```

`--devices cpu`, `--devices mps`, and `--devices cuda:0 cuda:1` choose devices;
`--workers` defaults to the number of selected devices. `--amp` enables
FP16 inference on CUDA or MPS. Set `--max-queries 2` for a smoke test. The
published tokenizer supplies its training limits by default. For longer
document experiments, specify `--max-doc-len 32768`; `--max-query-len` also
overrides the tokenizer limit when supported. Specify `--model` explicitly
with `--neural` and use `--revision seed-0`, `seed-1` or `seed-2` to select a
checkpoint. A local HF export directory is also a valid model ID.

The metrics are NDCG@10/20/100, P@20, MAP, MRR and micro-averaged recall. When
using `--output-dir`, the CLI writes TREC files and JSON aggregate and per-query
metrics. Model/settings-specific subdirectories avoid collisions between
rerankers or seed revisions. `--methods --neural` skips the classical baseline
for live/HF evaluation.

## Evaluate a downloaded CEDR export

Restore the native resources from the registry (from a FlexNeuART checkout):

```sh
python -m scripts.resources.collection download --collection msmarco_doc_v1 \
    --root "$HOME/data/flexneuart_collections"
python -m scripts.resources.collection download --collection msmarco_farrelevant \
    --root "$HOME/data/flexneuart_collections"
```

The MS MARCO CEDR exports are in `derived_data/training/original/text_raw` and
`derived_data/training/debiased/text_raw`; FarRelevant uses
`derived_data/training/synthetic/text_raw`. Each contains `data_query.tsv`,
`data_docs.tsv`, `test_run.txt`, `qrels.txt`, and `train_pairs.tsv`. The first
four files suffice for evaluating the validation pool. `test_run.txt` selects
1,000 test queries. The evaluator restricts the possibly larger training qrels
to those queries and retains queries with no positive retrieved candidate.
It reads CEDR through `flexneuart.io.train_data.read_datafiles`,
`flexneuart.io.runs.read_run_dict` and `flexneuart.io.qrels.read_qrels_dict`.
It filters the large document TSV to the candidate IDs before materializing
text and sends only the per-query candidate texts to parallel workers.

```sh
python -m pip install -e '.[cedr]'
COLLECT_ROOT=${COLLECT_ROOT:-$HOME/data/flexneuart_collections}
longdoc-evaluate --backend cedr \
    --collection "$COLLECT_ROOT/msmarco_doc_v1/derived_data/training/original/text_raw" \
    --split original --neural --model searchivarius-tech/maxp-electra-original-mmarco \
    --revision seed-0 --devices cuda:0 --depth 50 --rerank-depth 50 \
    --output-dir results/cedr

longdoc-evaluate --backend cedr \
    --collection "$COLLECT_ROOT/msmarco_farrelevant/derived_data/training/synthetic/text_raw" \
    --split synthetic --neural --model searchivarius-tech/maxp-electra-debiased-mmarco \
    --revision seed-1 --devices cuda:0 --output-dir results/cedr
```

You can override the four files with `--query-file`, `--doc-file`, `--run-file`
and `--qrels-file`. Use the original MS MARCO candidate depth of 50 or up to 100
for FarRelevant. The code truncates to available candidates. You can score the
same validation pool with each released model and seed revision.

## Evaluate all released models on the CEDR test runs

Run one seed of all six released ELECTRA rankers on the original MS MARCO Doc v1 CEDR validation run and the synthetic FarRelevant CEDR validation run. From the repository root in the environment where the evaluation package is installed:

```sh
python scripts/evaluate_cedr_models.py --seed 0 --devices cuda:0 cuda:1 --amp
```

Use `--devices mps` on Apple Silicon or `--devices cpu` for CPU inference (omit `--amp` for CPU). Set `--batch-size` or `--workers` as needed. The two CEDR exports are located under `COLLECT_ROOT`, which defaults to `~/data/flexneuart_collections`. The script uses each model's saved tokenizer limits and requests depths 50 and 100 respectively.

Rerun the command to reuse completed jobs with matching inputs and settings.
You can change `--batch-size` and `--workers` between runs. The script reuses
completed results across both settings, including older cached runs. The summary
records the batch size and worker count that produced each result. Unfinished
jobs restart at the first query with the requested settings. To compare these
settings in separate runs, use a fresh `--output-root`.

Each attempt displays its query progress bar and writes a log, TREC run and per-query metrics under `results/cedr/seed-<seed>/raw/`. After all twelve full evaluations succeed, `results/cedr/seed-<seed>/summary.tsv` contains the aggregate results and the script updates the marked README table. The raw directory is ignored by Git. Use `--max-queries 2` for a smoke test, which saves artifacts under `results/cedr/smoke/` without changing the full results table. Use `--output-root` to select a different output directory.

## API rankers

```sh
python -m pip install -e '.[api]'
longdoc-evaluate --backend hf --split dev_official_sample1K \
    --api-ranker rankgpt --api-model gpt-6-luna \
    --rerank-depth 100 --cache-dir results/api_cache --output-dir results/api
```

Set `OPENAI_API_KEY` (the previous `OPEN_AI_API_KEY` is also accepted); for
RankGPT with Claude, specify `--api-model` and set `ANTHROPIC_API_KEY` or
`CLAUDE_API_KEY`. Available API methods are:

- `rankgpt`: sliding window listwise reranking, using the original RankGPT prompt.
- `umbrela`: UMBRELA Bing relevance judgment over each full document.
- `umbrela_chunk_max` and `umbrela_chunk_sum`: combine adjacent sentence chunks
  and aggregate UMBRELA chunk judgments using max or sum.

The current default is [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
(`gpt-6-luna`). The API backend uses the UMBRELA package's Bing prompt and parser
with the current OpenAI client. For chunk scoring, install the English spaCy
model (`python -m spacy download en_core_web_sm`). `--api-config` accepts JSON
settings such as `window_size`, `step`, `prefix_config`, `tokenization`, and
`chunking`; examples of the paper's settings are in `hist_scripts/llm_rank/configs/`.
The persistent cache keys include the model, method, configuration, query,
candidate identities and text, and scores. The historical scripts and configs
retain their original models and experiment parameters.

## FlexNeuART training

The original training setup used MS MARCO Doc v1 titles and document bodies,
BM25 on Doc2Query-expanded text, paired training data, and validation runs in
CEDR format. The public [MS MARCO training exports](https://huggingface.co/datasets/searchivarius-tech/msmarco-doc-v1)
contain the original and debiased versions. For debiasing, rotate each document
at a random word boundary with seed 0, moving the suffix before the prefix.
This preserves words while changing the location of relevance evidence. The
historical transformation is `hist_scripts/msmarco_resample_train/resplit_train_docs_random.py`.
Its wrapper can recreate a separate debiased export from the original one.

The FarRelevant collection is constructed by concatenating passages and placing
known relevant evidence at or after token 512. The in-domain training export
used 50,000 training queries, 100 train and test candidates, five sampled
negatives and the 1K validation sample. The corresponding original MS MARCO
checkpoint was used for initialization and fine-tuned for one epoch. Relevant
historical scripts are in `hist_scripts/msmarco_synthetic_longdoc/`, including
`export_train_50K.sh` and `train_msmarco_synthetic_longdoc_one_model_one_seed.sh`.

### Train released architecture families

The released original and debiased ELECTRA configurations and epoch counts are:

| Model | FlexNeuART code | Original config (`model_conf/main/`) | Debiased config (`model_conf/superlong/`) | Epochs |
| --- | --- | --- | --- | ---: |
| MaxP | `bert_maxp` | `config_long_electra.json` | `config_superlong_electra.json` | 1 |
| PARADE Attn | `parade_attn` | `config_long_parade_150_100_electra.json` | `config_superlong_parade_electra.json` | 1 |
| PARADE Transf-RAND-L2 | `parade_transf_rand` | `config_long_parade_rand_electra_150_100.json` | `config_superlong_parade_rand_electra.json` | 2 original / 1 debiased |

All use `cross-encoder/ms-marco-electra-base` and a query limit of 32 tokens.
The original and debiased document limits are 1,431 and 8,109 tokens,
respectively. The three released seed revisions are 0, 1 and 2.

Copy the desired config directories into the native collection's `model_conf`
folder and run FlexNeuART's training wrapper from its scripts directory. For
example, the MaxP seed-0 commands after restoring both CEDR exports are:

```sh
export COLLECT_ROOT=${COLLECT_ROOT:-$HOME/data/flexneuart_collections}
# Run the copy command from this repository root.
mkdir -p "$COLLECT_ROOT/msmarco_doc_v1/model_conf"
cp -R model_conf/main model_conf/superlong "$COLLECT_ROOT/msmarco_doc_v1/model_conf/"
cd "${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
./train_nn/train_model.sh -epoch_qty 1 -seed 0 -device_qty 1 \
    -add_exper_subdir original/maxp -json_conf model_conf/main/config_long_electra.json \
    msmarco_doc_v1 training/original/text_raw bert_maxp
./train_nn/train_model.sh -epoch_qty 1 -seed 0 -device_qty 1 \
    -add_exper_subdir debiased/maxp -json_conf model_conf/superlong/config_superlong_electra.json \
    msmarco_doc_v1 training/debiased/text_raw bert_maxp
```

For FarRelevant, copy the corresponding original config to the FarRelevant
collection, and run `train_nn/train_model.sh` with `msmarco_farrelevant
training/synthetic/text_raw <model_type>`, the original config, `-epoch_qty 1`
and `-init_model /path/to/original/model.best`. Use the original scripts under
`hist_scripts/msmarco/` and the resampled scripts under
`hist_scripts/msmarco_resample_train/` for the historical experiment layout.
These use the old collection/directory names from the original experiments;
the commands above use the published collection structure. The full paper
configuration inventory is in [model_conf/README.md](model_conf/README.md).

## Generate SentenceBERT training data

FlexNeuART provides `scripts/data_convert/biencoder/sbert/convert_to_sbert_format.py`
to convert CEDR data to SentenceBERT train triplets and validation data. From
its checkout, point it at the original, debiased, or synthetic CEDR export:

```sh
CEDR_DIR="$COLLECT_ROOT/msmarco_doc_v1/derived_data/training/original/text_raw"
mkdir -p /tmp/sbert-original
python scripts/data_convert/biencoder/sbert/convert_to_sbert_format.py \
    --datafiles "$CEDR_DIR/data_query.tsv" "$CEDR_DIR/data_docs.tsv" \
    --qrels "$CEDR_DIR/qrels.txt" --train_pairs "$CEDR_DIR/train_pairs.tsv" \
    --valid_run "$CEDR_DIR/test_run.txt" --output_dir /tmp/sbert-original \
    --neg_qty_per_query 1 --epochs 1 --seed 0
```

The converter emits text triplets, ID triplets and validation examples. The
released SentenceBERT original/debiased training data is linked in the README.

## Code provenance

The new evaluation package was copied from the KazQAD IR baseline working tree
at HEAD `84687ab85ffa33c8e773cfec12e709e0b4d239d3` (including the then-current
AMP, explicit-model and dependency fixes). The evaluation metrics and output
format, batching, worker initialization and loop structure retain the KazQAD
implementation. The required differences are the English query preprocessing,
BM25 providers, FarRelevant HF splits and corpus union, handling of empty
retrieval sentinels, CEDR input adapter, API rerankers and model revision/length
parameters. Compare the matching modules in the two `src/` packages with
`diff -u` or `diff -ru`.
