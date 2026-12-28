# Model configurations

The six published original and debiased ELECTRA rankers use the settings in `main/` and `superlong/`, respectively, and expose three seed revisions each. See the [released models](../README.md#data-and-models) and [FlexNeuART training recipes](../REPRODUCTION.md#flexneuart-training). The `ablations/` configurations support the historical sensitivity experiments.

Resolve filenames under [main/](main/). The ELECTRA rows for the released rankers use the published settings. See the [launcher inventory](../REPRODUCTION.md#historical-ms-marco-launchers) for historical training settings.

| model name                     | model code                  | configuration file                                 |
|--------------------------------|-----------------------------|----------------------------------------------------|
| AvgP                           | vanilla_bert                | config_long.json                                   |
| FirstP (BERT)                  | vanilla_bert                | config_short.json                                  |
| FirstP (Longformer)            | longformer                  | config_short_longformer.json                       |
| FirstP (ELECTRA)               | vanilla_bert                | config_short_electra.json                          |
| FirstP (DeBERTA)               | vanilla_bert                | config_short_deberta.json                          |
|                                |                             |                                                    |
| MaxP (ELECTRA) | bert_maxp | config_long_electra.json |
| MaxP (DeBERTa) | bert_maxp | config_long_deberta.json |
| FirstP (BigBird) | vanilla_bert | config_short_bigbird.json |
| FirstP (Mosaic) | mosaic_bert | config_short_mosaic_base.json |
| FirstP (Jina) | vanilla_bert_stand | config_short_jina_base_v2.json |
| MaxP                           | bert_maxp                   | config_long.json                                   |
| SumP                           | bert_sump                   | config_long.json                                   |
|                                |                             |                                                    |
| CEDR-DRMM                      | cedr_drmm                   | config_long_drmm.json                              |
| CEDR-KNRM                      | cedr_knrm                   | config_long_knrm.json                              |
| CEDR-PACRR                     | cedr_pacrr                  | config_long_cedr_pacrr.json                        |
|                                |                             |                                                    |
| PARADE Attn                    | parade_attn                 | config_long_parade.json                            |
| PARADE Attn (ELECTRA)          | parade_attn                 | config_long_parade_150_100_electra.json                    |
| PARADE Avg                     | parade_avg                  | config_long_parade.json                            |
| PARADE Max                     | parade_max                  | config_long_parade.json                            |
|                                |                             |                                                    |
| PARADE Transf-RAND-L2          | parade_transf_rand          | config_long_parade_rand_150_100.json                       |
| PARADE Transf-RAND-L2          | parade_transf_rand          | config_long_parade_rand_electra_150_100.json               |
| PARADE Transf-PRETR-L6         | parade_transf_pretr         | config_long_parade_pretr_L6.json                   |
| PARADE-Transf-Pretr-LATEIR-L6  | parade_lateir_transf        | config_long_parade_lateir_transf_pretr_L6.json     |
|                                |                             |                                                    |
| Big-BIRD                       | vanilla_bert                | config_long_bigbird.json                           |
| Longformer                     | longformer                  | config_long_longformer.json                        |
| MOSAIC BERT                    | mosaic_bert                 | config_long_mosaic_base.json                       |
| JINA BERT                      | vanilla_bert_stand          | config_long_jina_base_v2.json                      |

Two additional experiments encountered issues.
1. LongT5 models have been converging very slowly. After 10 epochs their accuracy was still about 10% below other models.
2. Roformer models worked only when input was truncated to 512 characters. Otherwise, they crashed with CUDA errors.
For completeness, we list respective configuration files as well:

| model name                     | model code                  | configuration file                                 |
|--------------------------------|-----------------------------|----------------------------------------------------|
| Roformer                       | vanilla_bert_stand          | config_long_roformer.json                          |
| T5 encoder-only                | t5_enc                      | config_long_t5_base.json                           |
| T5 encoder-decoder             | t5_encdec                   | config_long_t5_base.json                           |
