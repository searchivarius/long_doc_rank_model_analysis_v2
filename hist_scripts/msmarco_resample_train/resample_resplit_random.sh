#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${COLLECT_ROOT:-$HOME/data/flexneuart_collections}/msmarco_doc_v1/derived_data/training
output=${2:-$root/debiased_recreated/text_raw}
if [[ -e "$output" ]]; then
    echo "Output already exists: $output" >&2; exit 1
fi
python -u "$script_dir/resplit_train_docs_random.py" \
  --input_train_dir "${1:-$root/original/text_raw}" \
  --output_train_dir "$output"
