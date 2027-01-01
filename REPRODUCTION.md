# Reproducing the positional bias experiments

The evaluation entry points are `longdoc-evaluate`, `scripts/evaluate.py` and
`long_doc_rank_model_analysis.evaluate.evaluate_split`. All three backends share
the same format for candidate scores, neural and API rerankers, and TREC evaluation.

## Setup

```sh
python -m pip install -e .
# Optional, depending on the workflow:
python -m pip install -e '.[flexneuart,api]' jupyter
```

The HF-only backend needs the base package. Reading local exports in CEDR format requires `.[cedr]`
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
partitions. The registered MS MARCO dataset contains the exports in CEDR format.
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

## Validate rankers on downloaded candidates

For the released model table, download the training exports in CEDR format
first. Both datasets are hosted on Hugging Face. The registry places the files
in the local directories used below. For [FarRelevant on Hugging Face](#evaluate-farrelevant-with-hugging-face),
the HF backend loads the collection and cached BM25 runs directly. You can
skip the registry download for that workflow.

Restore the native resources from the registry (from a FlexNeuART checkout):

```sh
python -m scripts.resources.collection download --collection msmarco_doc_v1 \
    --root "$HOME/data/flexneuart_collections"
python -m scripts.resources.collection download --collection msmarco_farrelevant \
    --root "$HOME/data/flexneuart_collections"
```

The MS MARCO exports are in `derived_data/training/original/text_raw` and
`derived_data/training/debiased/text_raw`; FarRelevant uses
`derived_data/training/synthetic/text_raw`. Each contains `data_query.tsv`,
`data_docs.tsv`, `test_run.txt`, `qrels.txt`, and `train_pairs.tsv`. The first
four files suffice for evaluating the validation pool. `test_run.txt` selects
1,000 test queries. The evaluator restricts the possibly larger training qrels
to those queries and retains queries with no positive retrieved candidate.
It reads the local files through `flexneuart.io.train_data.read_datafiles`,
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

## Validate all released models on both collections

Run one seed of all six released ELECTRA rankers on the original MS MARCO Doc v1 validation run and the synthetic FarRelevant validation run. From the repository root in the environment where the evaluation package is installed:

```sh
python scripts/evaluate_cedr_models.py --seed 0 --devices cuda:0 cuda:1 --amp
```

Use `--devices mps` on Apple Silicon or `--devices cpu` for CPU inference (omit `--amp` for CPU). Set `--batch-size` or `--workers` as needed. The two exports in CEDR format are located under `COLLECT_ROOT`, which defaults to `~/data/flexneuart_collections`. The script uses each model's saved tokenizer limits and requests depths 50 and 100 respectively.

Rerun the command to reuse completed jobs with matching inputs and settings.
You can change `--batch-size` and `--workers` between runs. The script reuses
completed results across both settings, including older cached runs. The summary
records the batch size and worker count that produced each result. Unfinished
jobs restart at the first query with the requested settings. To compare these
settings in separate runs, use a fresh `--output-root`.

Each attempt displays its query progress bar and writes a log, TREC run and per-query metrics under `results/cedr/seed-<seed>/raw/`. After all twelve full evaluations succeed, `results/cedr/seed-<seed>/summary.tsv` contains the aggregate results and the script updates the marked README table. The raw directory is ignored by Git. Use `--max-queries 2` for a smoke test, which saves artifacts under `results/cedr/smoke/` without changing the full results table. Use `--output-root` to select a different output directory.

## API rankers

For the paper experiments we used a [simplified UMBRELA fork](https://github.com/searchivarius/umbrela).
It keeps the same judging code and removes extra dependencies. The current
repository's `api` extra pins `umbrela==0.0.7` in [pyproject.toml](pyproject.toml).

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

## Historical LLM experiments

For new reranking runs use [API rankers](#api-rankers). To reconstruct the
paper experiments, choose the input first. Use human qrels to locate relevance evidence within documents. Use a
candidate run to produce new rankings. Each workflow runs independently.

Start from the repository root. Copy the linked example JSONs to a working
directory and edit `collect_root` (historically `/disk3/collections`),
`dataset`, split, text fields and model. Keep the original field names in
the JSON. Save edited copies in `$HOME/longdoc-configs`. Prepare a native
FlexNeuART collection with queries in `input_data/<split>/` and a forward
index for `doc_field_name`. Install the configured tokenizer and spaCy model
for chunking or prefix extraction. Check model access and provider credentials
before launching. These commands send text to paid APIs.

### Collect relevance judgments

Use the [2019 collector config](notebooks/relev_match/llm_judge/configs_chunk256_no_adj_merge/msmarco_doc_v1_test2019.json)
with queries and human qrels in `input_data/test2019/`. Start with a small
`pos_query_doc_pair_qty` to inspect the output.

```sh
work="$HOME/longdoc-configs"
python notebooks/relev_match/llm_judge/collect_data_generic.py     --config "$work/msmarco_doc_v1_test2019.json"
```

1. The collector shuffles queries with `random_seed`, splits judged pairs at
   `human_relev_grade_treshold` (spelled this way in JSON), interleaves documents
   across queries and caps each group. The example selects up to 2,000 pairs
   with grade at least 1 and zero negatives.
2. It reads document text by ID, splits it into up to 36 chunks of 256 tokens
   and judges each window. `chunk_merge_qty` and `chunk_merge_stride` control
   adjacent windows. Set `judge_doc_text_chunk_prefix` to true to also judge
   the concatenation of the retained chunks.
3. Inspect `judged_chunks` in `<collect_root>/<dataset>/<output_subdir>/<gpt_model_name>/output.json`.
   The sibling `cache/` stores query-document records for reuse. Use a fresh
   output directory when changing segmentation or prompts. Continue with the
   [analysis notebooks](notebooks/README.md#relevance-analysis-and-figures).

The collector and both pointwise rankers import UMBRELA's
`umbrela.gpt_judge.GPTJudge`. They construct
`GPTJudge(qrel="test_qrels", prompt_type="bing", engine=...)`, call
`judge(request_dict=...)` and read `response[0]['judgment']`. Check that
interface and credential handling in your installed UMBRELA version.

### Rerank historical candidates

Stage the [cached runs](trec_runs_cached/README.md) under each input
collection. Match `query_part` and `rank_end` to the split and run depth.
Set `sample_qty` to a small query count for a trial. The scripts look up
query text by `query_field_name` and fetch each candidate from the forward
index. Check these details in a working copy before running the examples.

- [RankGPT](hist_scripts/llm_rank/configs/rank_gpt/openai/test2019.json)
  uses `model_name` and slides a window of 20 documents by 10 ranks.
  `*_firstp.json` limits the prefix through `prefix_config`. The historical
  OpenAI path reads `OPEN_AI_API_KEY` and calls `chat.completions.create`.
  The Anthropic path reads `CLAUDE_API_KEY` and uses `anthropic.beta.messages.create`.
- [Whole-document scoring](hist_scripts/llm_rank/configs/rank_llm_judge/test2019_all_doc.json)
  uses `gpt_model` to grade each document once. [Chunk scoring](hist_scripts/llm_rank/configs/rank_llm_judge/msmarco_synthetic_longdoc_chunk_doc.json)
  uses `chunking` and `tokenization` to grade overlapping windows and computes
  both maximum and summed scores. In both judge scripts remove the trailing
  comma in `query_text = queries[qid][query_field_name],` to pass a string.
  Give the chunk experiment its own `judge_type` because the supplied JSON
  uses `all_doc` in the output path.

```sh
work="$HOME/longdoc-configs"
cd hist_scripts/llm_rank
python run_rank_gpt.py --config "$work/test2019.json"
python run_rank_llm_judge_all_doc.py --config "$work/test2019_all_doc.json"
python run_rank_llm_judge_chunk_doc.py --config "$work/msmarco_synthetic_longdoc_chunk_doc.json"
```

Follow the printed result directory under
`<collect_root>/longp_results/<dataset_result_dir>/derived_data/ir_models/`.
The synthetic example reads `msmarco_synthetic_longdoc` and writes under
`msmarco_v1`. Each launcher reuses completed queries from `cache/` by query
ID. Choose a new result directory when changing candidates or prompts.
RankGPT and whole-document scoring write `run_rerank.txt`. Chunk scoring
writes `run_max_rerank.txt` and `run_sum_rerank.txt`. `eval_rerank.json`
records elapsed validation time. Score the runs separately against the
matching qrels.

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

Restore both exports under `$COLLECT_ROOT/msmarco_doc_v1/derived_data/training/`. Start
in this repository, then switch to the installed FlexNeuART scripts directory.
The wrapper resolves `-json_conf` relative to the collection. Each call below
trains one seed-0 model. Change `-seed` for a different revision.

```sh
export COLLECT_ROOT=${COLLECT_ROOT:-$HOME/data/flexneuart_collections}
mkdir -p "$COLLECT_ROOT/msmarco_doc_v1/model_conf"
cp -R model_conf/main model_conf/superlong "$COLLECT_ROOT/msmarco_doc_v1/model_conf/"
cd "${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"

train_ranker() {
    variant=$1
    model=$2
    config=$3
    epochs=$4
    ./train_nn/train_model.sh -epoch_qty "$epochs" -seed 0 -device_qty 1 \
        -add_exper_subdir "$variant/$model" -json_conf "model_conf/$config" \
        msmarco_doc_v1 "training/$variant/text_raw" "$model"
}

train_ranker original bert_maxp main/config_long_electra.json 1
train_ranker debiased bert_maxp superlong/config_superlong_electra.json 1

train_ranker original parade_attn main/config_long_parade_150_100_electra.json 1
train_ranker debiased parade_attn superlong/config_superlong_parade_electra.json 1

train_ranker original parade_transf_rand main/config_long_parade_rand_electra_150_100.json 2
train_ranker debiased parade_transf_rand superlong/config_superlong_parade_rand_electra.json 1
```

For example, original PARADE Attn uses a 150-token window with stride 100.
The debiased JSON keeps the window at 150 and changes the stride to 75.
Look for `train.log` and the checkpoint under the collection's
`derived_data/ir_models/<model>/<variant>/<model>/<seed>/`. Use the matching
original `model.best` from this directory to initialize FarRelevant training.

For FarRelevant, copy the corresponding original config to the FarRelevant
collection, and run `train_nn/train_model.sh` with `msmarco_farrelevant
training/synthetic/text_raw <model_type>`, the original config, `-epoch_qty 1`
and `-init_model /path/to/original/model.best`. Use the original scripts under
`hist_scripts/msmarco/` and the resampled scripts under
`hist_scripts/msmarco_resample_train/` for the historical experiment layout.
These use the old collection/directory names from the original experiments;
the commands above use the published collection structure. The full paper
configuration inventory is in [model_conf/README.md](model_conf/README.md).

### Historical MS MARCO launchers

Use [msmarco](hist_scripts/msmarco/) to recover experiment settings. Read
`model_type`, `model_conf` and `epoch_qty` from each script. The scripts
expect a seed argument, local FlexNeuART checkout, old `msmarco_v1` paths
and a flat `model_conf/`. To adapt one, use the function above with
`original`, the model type, `main/<filename>` and the epoch count. Check
that your FlexNeuART installation registers that model and supports its
encoder. The filenames below are relative to [main](model_conf/main/).

| Launcher | Model type | JSON requested by launcher | Epochs |
| --- | --- | --- | ---: |
| [train_bert_maxp_deberta.sh](hist_scripts/msmarco/train_bert_maxp_deberta.sh) | `bert_maxp` | `config_long_deberta.json` | 1 |
| [train_bert_maxp_electra.sh](hist_scripts/msmarco/train_bert_maxp_electra.sh) | `bert_maxp` | `config_long_electra.json` | 1 |
| [train_bigbird_firstp.sh](hist_scripts/msmarco/train_bigbird_firstp.sh) | `vanilla_bert` | `config_short_bigbird.json` | 1 |
| [train_jina_v2_base_long.sh](hist_scripts/msmarco/train_jina_v2_base_long.sh) | `vanilla_bert_stand` | `config_long_jina_base_v2.json` | 2 |
| [train_jina_v2_base_short.sh](hist_scripts/msmarco/train_jina_v2_base_short.sh) | `vanilla_bert_stand` | `config_short_jina_base_v2.json` | 2 |
| [train_long_mosaic_base.sh](hist_scripts/msmarco/train_long_mosaic_base.sh) | `mosaic_bert` | `config_long_mosaic_base.json` | 2 |
| [train_parade_lateir_transf.sh](hist_scripts/msmarco/train_parade_lateir_transf.sh) | `parade_lateir_transf` | `config_long_parade_lateir_transf_pretr_L6.json` | 3 |
| [train_parade_transf_L6.sh](hist_scripts/msmarco/train_parade_transf_L6.sh) | `parade_transf_pretr` | `config_long_parade_pretr_L6.json` | wrapper default (currently 1) |
| [train_parade_transf_rand_electra.sh](hist_scripts/msmarco/train_parade_transf_rand_electra.sh) | `parade_transf_rand` | `config_long_parade_rand_electra.json` | 2 |
| [train_short_mosaic_base.sh](hist_scripts/msmarco/train_short_mosaic_base.sh) | `mosaic_bert` | `config_short_mosaic_base.json` | 2 |
| [train_vanilla_bert_deberta_firstp.sh](hist_scripts/msmarco/train_vanilla_bert_deberta_firstp.sh) | `vanilla_bert` | `config_short_deberta.json` | 1 |

The archive has no standalone original PARADE Attn launcher. Use the released
example above. For FirstP, AvgP, MaxP, SumP, CEDR, other PARADE variants,
long-context encoders and T5, use the [model and JSON inventory](model_conf/README.md)
to select a model code and config even when a dedicated launcher is absent.
Choose epochs explicitly when the historical setting is unknown.

The [debiased seed launcher](hist_scripts/msmarco_resample_train/train_msmarco_resample_train_one_seed.sh)
passes the seed, model code and JSON stem to the single-model wrapper.
It also trains `cedr_knrm` with `superlong/config_superlong_cedr_knrm.json`
for one epoch. The [historical scripts guide](hist_scripts/README.md)
lists the separate export and zero-shot evaluation workflows.

## Generate SentenceBERT training data

FlexNeuART provides `scripts/data_convert/biencoder/sbert/convert_to_sbert_format.py`
to convert data in CEDR format to SentenceBERT train triplets and validation data. From
its checkout, point it at the original, debiased, or synthetic export in CEDR format:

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
