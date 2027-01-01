# Historical scripts

The scripts in this directory preserve the paper's training, evaluation and
API ranking recipes. The original experiment directory names include
`msmarco_v1`, `msmarco_synthetic_longdoc`, and `resample_train`. The registered
collection names and paths to the released exports in CEDR format are documented in
[REPRODUCTION.md](../REPRODUCTION.md). Those current commands use the available
artifacts and configurations.

- `msmarco/` contains the original MS MARCO training and evaluation launchers.
- `msmarco_resample_train/` contains the debiasing transformation and training
  and zero-shot testing scripts.
- `msmarco_synthetic_longdoc/` contains the FarRelevant 50K query export,
  initialization, fine-tuning and zero-shot testing scripts.
- `llm_rank/` contains the original RankGPT and UMBRELA scripts and their
  experiment configurations. Their shared utilities are linked from
  `notebooks/relev_match/llm_judge/`.
- `legacy/` contains the scripts previously in `some_scripts/`.

Use the current evaluation package and scripts for new runs, including GPT-6
Luna API ranking and validation on the released data in CEDR format.

See the [MS MARCO launcher table](../REPRODUCTION.md#historical-ms-marco-launchers)
and [model inventory](../model_conf/README.md) for training settings.
The [historical LLM instructions](../REPRODUCTION.md#historical-llm-experiments)
cover input paths, API clients, cache reuse and fixes for replaying the scripts.
