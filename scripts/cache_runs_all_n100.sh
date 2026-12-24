#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    printf 'Usage: cache_runs_all_n100.sh [run_part] (default: both dev partitions)\n'
    exit 0
fi
if (( $# > 1 )); then
    printf 'Usage: cache_runs_all_n100.sh [run_part]\n' >&2
    exit 2
fi

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
N=100
THREAD_QTY=${THREAD_QTY:-10}

cache_partition() {
    local run_part=$1
    "$script_dir/cache_run.sh" bm25_lucene "$run_part" "$N" "$THREAD_QTY"
}

if (( $# == 1 )); then
    cache_partition "$1"
    exit 0
fi

cache_partition dev_official
cache_partition dev_official_sample1K
