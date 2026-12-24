#!/bin/bash
seed=$1
[ "$seed" != "" ] || { echo "Specify seed " ; exit 1 ; }

set -e -o pipefail

./train_msmarco_resample_train_one_model_one_seed.sh $seed parade_transf_rand config_superlong_parade_rand_electra  
./train_msmarco_resample_train_one_model_one_seed.sh $seed parade_attn config_superlong_parade_electra 
./train_msmarco_resample_train_one_model_one_seed.sh $seed bert_maxp config_superlong_electra  
./train_msmarco_resample_train_one_model_one_seed.sh $seed cedr_knrm config_superlong_cedr_knrm
