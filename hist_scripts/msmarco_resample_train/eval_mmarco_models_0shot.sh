#!/bin/bash -e
seed=$1
[ "$seed" != "" ] || { echo "Specify seed " ; exit 1 ; }
dataset=$2
[ "$dataset" != "" ] || { echo "Specify dataset " ; exit 1 ; }
part=$3
[ "$part" != "" ] || { echo "Specify dataset part " ; exit 1 ; }

set -e -o pipefail

export COLLECT_ROOT=$HOME/data/collections
DEVICE_NAME=cuda:0
EVAL_RERUN_STAT=eval_rerank.json
BATCH_SIZE=8

ADD_OPT=""
DATASET_MODELS=msmarco_v1
#DATASET_MODELS=msmarco_synthetic_longdoc
METRIC=recip_rank

COLLECT_DIR=$COLLECT_ROOT/$dataset
COLLECT_DIR_MODELS=$COLLECT_ROOT/$DATASET_MODELS
[ ! -d $COLLECT_DIR ] && { echo "Missing dir: $COLLECT_DIR" ; exit 1 ; }
[ ! -d $COLLECT_DIR_MODELS ] && { echo "Missing dir: $COLLECT_DIR_MODELS" ; exit 1 ; }
MODEL_ROOT_DIR=$COLLECT_DIR_MODELS/derived_data/ir_models/
RUN_FILE=$COLLECT_DIR/derived_data/trec_runs_cached/$dataset/$part/run_100.bz2

echo "Searching in $MODEL_ROOT_DIR"
echo "Run file $RUN_FILE"

gpu_qty=`nvidia-smi -L|wc -l`
echo "Number of GPUs: $gpu_qty"

# -L => follow symlinks
#for train_stat in `find -L $MODEL_ROOT_DIR -name train_stat.json|fgrep "/$seed/train_stat.json"` ; do
#for train_stat in `find -L $MODEL_ROOT_DIR -name train_stat.json|fgrep "/$seed/train_stat.json"|grep cedr_knrm|grep superlong` ; do
#for train_stat in `find -L $MODEL_ROOT_DIR -name train_stat.json|fgrep "/$seed/train_stat.json"|grep cedr_knrm` ; do
for train_stat in `find -L $MODEL_ROOT_DIR -name train_stat.json|fgrep "/$seed/train_stat.json"` ; do
    model_dir=`dirname $train_stat`
    echo "Processing $model_dir"
    chmod +w "$model_dir"
    dst_dir=$model_dir/$part
    if [ ! -d "$dst_dir" ] ; then
        echo "Making dir: $dst_dir"
        mkdir $dst_dir
    else
        echo "Making dir writeable: $dst_dir"
        chmod +w "$dst_dir"
    fi

    echo $part $METRIC $train_stat

    out_summary_file=$model_dir/$dataset/$part/$EVAL_RERUN_STAT
    out_rerank_file=$model_dir/$dataset/$part/run_rerank.txt
    if [ -f "$out_summary_file" -a -f "$out_rerank_file" ] ; then 
        echo "Skipping!"
        continue
    else
        echo "Running eval!"
        echo $out_rerank_file
        echo $out_summary_file
    fi

      #--device_name $DEVICE_NAME \
    cd $HOME/src/FlexNeuART/scripts 
    ./train_nn/eval_model_distr.py \
      $ADD_OPT \
      --amp \
      --batch_size $BATCH_SIZE \
      --eval_metric $METRIC \
      --device_qty $gpu_qty \
      --init_model $model_dir/model.best \
      --collect_dir $COLLECT_DIR  \
      --run_orig $RUN_FILE \
      --run_rerank $out_rerank_file \
      --summary_json $out_summary_file  \
      --qrels $COLLECT_DIR/input_data/$part/qrels.txt \
      --query_file $COLLECT_DIR/input_data/$part/QuestionFields.jsonl  \
      --fwd_index_subdir forward_index \
      --index_field text_raw
  
done
