#!/usr/bin/env bash
# Restore published retrieval resources and build only missing indexes.
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'USAGE'
Usage: prepare_flexneuart_collection.sh [msmarco_farrelevant|msmarco_doc_v1]

Defaults to msmarco_farrelevant. Set COLLECT_ROOT and FLEXNEUART_SCRIPTS_DIR
 to change the collection parent and installed scripts directory. Set
 FLEXNEUART_REGISTRY_DIR to use a local registry checkout. The complete MS MARCO
 Doc v1 corpus must already be installed for live retrieval.
USAGE
    exit 0
fi
root="${COLLECT_ROOT:-$HOME/data/flexneuart_collections}"
flex_scripts="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
registry="${FLEXNEUART_REGISTRY_DIR:-}"
name="${1:-msmarco_farrelevant}"
if (( $# > 1 )) || [[ "$name" != msmarco_farrelevant && "$name" != msmarco_doc_v1 ]]; then
    echo 'Specify msmarco_farrelevant or msmarco_doc_v1.' >&2; exit 2
fi
if [[ ! -x "$flex_scripts/index/create_fwd_index.sh" ]]; then
    echo "Install FlexNeuART's additional scripts into $flex_scripts first." >&2; exit 1
fi
mkdir -p "$root"
root=$(cd "$root" && pwd)
flex_scripts=$(cd "$flex_scripts" && pwd)
collection="$root/$name"
resources=()
add_resource() {
    local id=$1; shift
    local file
    for file in "$@"; do
        if [[ ! -e "$collection/$file" ]]; then
            resources+=(--resource "$id"); return
        fi
    done
}

if [[ "$name" == msmarco_farrelevant ]]; then
    for split in bitext dev_official; do
        add_resource "documents/passages/$split" "input_data/$split/AnswerFields.jsonl.gz"
    done
    for split in dev_official dev_official_sample1K; do
        add_resource "queries/questions/$split" "input_data/$split/QuestionFields.jsonl"
        add_resource "qrels/judgments/$split" "input_data/$split/qrels.txt"
    done
    add_resource lucene_index/lucene_index/default lucene_index/segments_1
    add_resource experiment_config/exper_desc/default exper_desc/lucene_conf.json exper_desc/bm25_lucene_test.json
else
    if [[ ! -d "$collection/input_data/docs" || ! -e "$collection/exper_desc/bm25_conf.json" || ! -e "$collection/exper_desc/bm25_doc2query_conf.json" ]]; then
        echo 'Prepare the complete MS MARCO Doc v1 collection and BM25 configs first.' >&2; exit 1
    fi
fi
if (( ${#resources[@]} )); then
    registry_args=()
    if [[ -n "$registry" ]]; then registry_args=(--registry "$(cd "$registry" && pwd)"); fi
    (cd "$flex_scripts" && python -m resources.collection download \
        "${registry_args[@]}" --collection "$name" --root "$root" "${resources[@]}")
fi
export COLLECT_ROOT="$root"
cd "$flex_scripts"
if [[ "$name" == msmarco_doc_v1 ]]; then
    for field in text doc2query_text_fusion; do
        index="lucene_index_$field"
        if [[ ! -d "$collection/$index" ]]; then
            ./index/create_lucene_index.sh "$name" -index_field "$field" -index_subdir "$index"
        fi
    done
fi
if [[ ! -e "$collection/forward_index/text_raw" || ! -e "$collection/forward_index/text_raw.mapdb_dataDict" ]]; then
    ./index/create_fwd_index.sh "$name" text_raw:textRaw -clean
fi
echo "Collection ready: $collection"
