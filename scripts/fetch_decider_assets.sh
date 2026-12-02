#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/.." && pwd)"
components=(tokenizer decision_config)
if [[ "${1:-}" == "--with-mmproj" ]]; then
  components+=(mmproj)
fi

args=()
for component in "${components[@]}"; do
  args+=(--component "$component")
done

cd "$project_dir"
exec uv run python scripts/fetch_assets.py "${args[@]}"
