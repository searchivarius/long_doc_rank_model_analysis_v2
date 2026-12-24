#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    printf 'Usage: cache_run.sh run_name run_part candidate_count [thread_count]\n' >&2
    exit 2
fi

run_name=$1
run_part=$2
if [[ "$run_name" != bm25_lucene || ! "$run_part" =~ ^dev_official(_sample1K)?$ ]]; then
    printf "Expected bm25_lucene and dev_official or dev_official_sample1K.\n" >&2
    exit 2
fi
candidate_count=$3
thread_count=${4:-}
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ || ! "$run_part" =~ ^[a-zA-Z0-9_-]+$ || ! "$candidate_count" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected run and partition names and a positive candidate count.\n' >&2
    exit 2
fi
if [[ -n "$thread_count" && ! "$thread_count" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected a positive thread count.\n' >&2
    exit 2
fi

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
flex_scripts="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
collection_dir="$COLLECT_ROOT/msmarco_farrelevant"
descriptor="exper_desc/${run_name}_test.json"
cache_dir="$collection_dir/derived_data/trec_runs_cached/$run_name/$run_part"
cached_run="$cache_dir/run_${candidate_count}.bz2"

if [[ -f "$cached_run" ]]; then
    bzip2 -t "$cached_run"
    printf '%s\n' "$cached_run"
    exit 0
fi
if [[ ! -x "$flex_scripts/exper/run_experiments.sh" ]]; then
    printf 'FlexNeuART experiment runner is missing in %s\n' "$flex_scripts" >&2
    exit 1
fi
for required_path in "$descriptor" "input_data/$run_part/QuestionFields.jsonl" \
    lucene_index; do
    if [[ ! -e "$collection_dir/$required_path" ]]; then
        printf 'Required collection path is missing: %s\n' "$collection_dir/$required_path" >&2
        exit 1
    fi
done

mkdir -p "$cache_dir"
# Give FlexNeuART its own results directory without rebuilding the indexes.
work_dir=$(mktemp -d "$cache_dir/.run.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT
mkdir "$work_dir/msmarco_farrelevant"
for resource in input_data lucene_index exper_desc; do
    ln -s "$collection_dir/$resource" "$work_dir/msmarco_farrelevant/$resource"
done
if [[ -d "$collection_dir/forward_index" ]]; then
    ln -s "$collection_dir/forward_index" "$work_dir/msmarco_farrelevant/forward_index"
fi

set --
if [[ -n "$thread_count" ]]; then
    set -- -thread_qty "$thread_count"
fi
(
    cd "$flex_scripts"
    COLLECT_ROOT="$work_dir" ./exper/run_experiments.sh msmarco_farrelevant "$descriptor" \
        -test_part "$run_part" \
        -test_cand_qty_list "$candidate_count" \
        -no_separate_shell -skip_eval "$@"
) >&2

result="$work_dir/msmarco_farrelevant/results/$run_part/final_exper/$run_name/trec_runs/run_${candidate_count}.bz2"
if [[ ! -s "$result" ]]; then
    printf 'FlexNeuART produced no run at %s\n' "$result" >&2
    exit 1
fi
bzip2 -t "$result"
ln "$result" "$cached_run"
printf '%s\n' "$cached_run"
