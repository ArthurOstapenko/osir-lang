#!/usr/bin/env bash
# Compare the native single-process runner with two and three local ranks.
set -euo pipefail
cd "$(dirname "$0")/.."
prefix=${OSIR_TEST_PREFIX:-$PWD/build/local}
[ "$(uname -s)" = Darwin ] && ext=dylib || ext=so
export LOTE="$prefix/lib/libllm_lote.$ext"
export TEXTO="$prefix/lib/libllm_texto.$ext"
export SERVIDOR="$prefix/bin/osir-llm"
export CLUSTER="$prefix/bin/osir-llm-cluster"
for file in "$LOTE" "$TEXTO" "$SERVIDOR" "$CLUSTER"; do
  [ -f "$file" ] || { echo "Missing $file. Follow docs/48-cluster.md." >&2; exit 1; }
done
export SIN_GPU=1
exec "${OSIR_PYTHON:-python3}" -B engine/test_cluster.py -v Arranque EntreDos EntreTresDesiguales
