# Historical TREC candidate runs

Each compressed file contains query ID, iteration, document ID, rank, score
and run tag. Depth is the maximum number of candidates observed per query.
The three `out_100.rep` reports include NDCG, precision, MAP, MRR and recall.

| Collection | Split | Queries | Depth | Report |
| --- | --- | ---: | ---: | --- |
| msmarco_v1 | [dev_official](msmarco_v1/dev_official/run_100.bz2) | 5,193 | 100 | [dev](msmarco_v1/dev_official/out_100.rep) |
| msmarco_v1 | [test2019](msmarco_v1/test2019/run_100.bz2) | 43 | 100 | [2019](msmarco_v1/test2019/out_100.rep) |
| msmarco_v1 | [test2020](msmarco_v1/test2020/run_100.bz2) | 45 | 100 | [2020](msmarco_v1/test2020/out_100.rep) |
| msmarco_v1 | [test2021](msmarco_v1/test2021/run_100.bz2) | 477 | 100 | — |
| msmarco_v2 | [test2021](msmarco_v2/test2021/run_100.bz2) | 477 | 100 | — |
| msmarco_synthetic_longdoc | [dev_official_sample1K](msmarco_synthetic_longdoc/dev_official_sample1K/run_100.bz2) | 1,000 | 100 | — |
| robust04 | [all_title](robust04/all_title/run_1000.bz2) | 250 | 1,000 | — |
| robust04 | [all_description](robust04/all_description/run_1000.bz2) | 250 | 1,000 | — |

## Stage a run for historical reranking

The [LLM rerankers](../REPRODUCTION.md#rerank-historical-candidates) read
`<collect_root>/<dataset>/derived_data/trec_runs_cached/<dataset>/<query_part>/run_<rank_end>.bz2`.
For the 2019 example run this from the repository root with `COLLECT_ROOT`
set to the same path as `collect_root` in the JSON.

```sh
dest="$COLLECT_ROOT/msmarco_v1/derived_data/trec_runs_cached/msmarco_v1/test2019"
mkdir -p "$dest"
cp trec_runs_cached/msmarco_v1/test2019/run_100.bz2 "$dest/"
```

`trec_run_subdir` replaces the inner `<dataset>/<query_part>`. For Robust04
the historical configs use `trec-robust04`, `bm25/all_title` and depth 100.
Select the appropriate title or description candidates and stage a top-100
subset per query for those settings. To use the entire file, set `rank_end`
to 1000 and point `trec_run_subdir` at the staged directory. Verify document
IDs against the chosen index, especially for the two 2021 runs.

For the published FarRelevant splits see [BM25 caching](../REPRODUCTION.md#cached-farrelevant-bm25-runs).
[Validation on fixed candidates](../REPRODUCTION.md#validate-rankers-on-downloaded-candidates) reads
`test_run.txt` from the downloaded export.
