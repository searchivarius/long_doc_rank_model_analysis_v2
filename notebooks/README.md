# Notebook guide

Run the evaluation notebooks independently with the repository installed in
the kernel environment. Set collection paths and model revisions in the
first cells. Start with a small query limit. Optional API cells send requests
to the configured provider. See [setup](../REPRODUCTION.md#setup).

| Notebook | Inputs and results |
| --- | --- |
| [Evaluate HF](evaluate_hf.ipynb) | Loads FarRelevant queries, documents, qrels and cached candidates from Hugging Face. Displays baseline and reranking metrics for the selected splits. |
| [Evaluate FlexNeuART](evaluate_flexneuart.ipynb) | Retrieves candidates using local FarRelevant indexes and displays retrieval and reranking metrics. |
| [Validate on fixed candidates](evaluate_cedr.ipynb) | Reads local training exports in CEDR format. Download them first using the [registry instructions](../REPRODUCTION.md#validate-rankers-on-downloaded-candidates). Displays scores and writes evaluation artifacts under `results/cedr/`. |
| [Create a FlexNeuART dataset](misc/create_flexneuart_dataset.ipynb) | Edit `COLLECTION_ROOT` and select LongEmbed tasks such as `passkey` and `needle`. Converts the Hugging Face corpus, queries and judgments to native `input_data/` files, including length subsets, and writes candidate runs under `derived_data/trec_runs_cached/`. |

## Relevance analysis and figures

Use [final_data_and_results](relev_match/final_data_and_results/) as the working
directory. Inspect the saved figures first if you only need the paper plots.
To regenerate them, run the appropriate processor before its plotting notebook.
Check the historical absolute paths and create a separate working copy to
preserve archived outputs.

1. For MS MARCO, [msmarco_matching.py](relev_match/msmarco/msmarco_matching.py)
   aligns relevant passages with documents using text overlap. Place the
   [matching results](relev_match/msmarco/) for `train` and `dev_official`
   in `raw/msmarco/final_results_<split>.txt`. Run [proc_mmarco](relev_match/final_data_and_results/proc_mmarco.ipynb)
   to extract document lengths and evidence positions for both splits.
2. For LLM labels, use the [collector](../REPRODUCTION.md#collect-relevance-judgments)
   or restore the corresponding `output.json` files. Set `data_root` to the
   local results tree. [proc_configs](relev_match/final_data_and_results/proc_configs.ipynb)
   reads the 256-token configs. [proc_configs_beir](relev_match/final_data_and_results/proc_configs_beir.ipynb)
   reads the 128-token BEIR configs. Both save compressed judgments in
   `raw/<part>/output.json.bz2` for each collection.
   All three processors write `doc_lens_dict.json` and `match_start_dict.json`
   under `processed/<part>/`.
3. [draw_distr_plots](relev_match/final_data_and_results/draw_distr_plots.ipynb)
   reads the processed length and position dictionaries for the main analysis
   and saves figures in `plots/`. [draw_distr_plots_beir](relev_match/final_data_and_results/draw_distr_plots_beir.ipynb)
   uses the smaller BEIR chunk size and saves figures in `plots_beir/`.
