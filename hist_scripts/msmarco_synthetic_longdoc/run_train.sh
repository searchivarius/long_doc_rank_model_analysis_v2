#!/bin/bash -e
for seed in 0 ; do
    ./train_msmarco_synthetic_longdoc_one_model_one_seed.sh $seed parade_transf_rand config_long_parade_rand_electra_150_100.json
    ./train_msmarco_synthetic_longdoc_one_model_one_seed.sh $seed cedr_knrm config_long_knrm.json
    ./train_msmarco_synthetic_longdoc_one_model_one_seed.sh $seed bert_maxp config_long_electra.json
    ./train_msmarco_synthetic_longdoc_one_model_one_seed.sh $seed parade_attn config_long_150_100_electra.json
done
