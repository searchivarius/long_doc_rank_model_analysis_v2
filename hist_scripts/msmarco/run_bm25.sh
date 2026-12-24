#!/bin/bash -e
export COLLECT_ROOT=$HOME/data/collections
DATASET=msmarco_v1
collect_dir=$COLLECT_ROOT/$DATASET
N=100
RUN_SUBDIR=bm25
cd $HOME/src/FlexNeuART/scripts
for test_set in test2020 test2019 dev_official ; do
    ./exper/run_experiments.sh $DATASET exper_desc/bm25_test.json -no_separate_shell -test_part $test_set -clean
    dst_dir="$collect_dir/derived_data/trec_runs_cached/$DATASET/$RUN_SUBDIR/$test_set"
    mkdir -p $dst_dir

    cp $collect_dir/results/$test_set/final_exper/$RUN_SUBDIR/trec_runs/run_${N}.bz2 $dst_dir
done
