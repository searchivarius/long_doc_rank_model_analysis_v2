#!/bin/bash
seed=$1
[ "$seed" != "" ] || { echo "Specify seed " ; exit 1 ; }
model_type=$2
[ "$model_type" != "" ] || { echo "Specify model type " ; exit 1 ; }
model_conf=$3
[ "$model_conf" != "" ] || { echo "Specify model configuration file (wihout model_conf prefix) " ; exit 1 ; }

set -e -o pipefail

export COLLECT_ROOT=$HOME/data/collections
dataset=msmarco_v1
train_data=resample_train/resample_resplit_random/cedr_mcds_100_50_0_5_0_s0_bitext_2021-11-17_train_resampled/text_raw/
epoch_qty=1

cd $HOME/src/FlexNeuART/scripts 

./train_nn/train_model.sh  \
     -add_exper_subdir model_conf/$model_conf/$train_data/ \
     -epoch_qty $epoch_qty \
     -seed $seed \
     $dataset \
     $train_data \
     $model_type \
     -json_conf model_conf/$model_conf.json 2>&1|tee log.train_model.$model_type.$model_conf
