#!/bin/sh
# Compila examples/red/modelo_filas.osir en $1 (por defecto, build/modelo_filas) con las piezas de la pasada de Glimmer,
# la repartida y las de la red.
#   OSIRC=target/release/osirc benchmarks/cluster/filas.sh SALIDA [opciones de build-exe]
set -e
cd "$(dirname "$0")/../.."
exe=${1:-build/modelo_filas}; [ $# = 0 ] || shift
mkdir -p "$(dirname "$exe")"
{ cat examples/red/modelo_filas.osir
  for f in lib/llm/reparte_glimmer lib/llm/reparte_mide lib/red/reparto lib/llm/gemv lib/llm/gemv_e16 lib/llm/decode lib/llm/qwen35 lib/llm/bloque \
      lib/llm/pasada lib/llm/paso_glimmer lib/red/nodos lib/texto/texto lib/texto/consola; do
    sed '/^module /d' "$f.osir"; echo
  done
  # De la pasada de Qwen3.5, solo la función que usa la de Glimmer.
  awk '/^fn p35_tras</,/^}/' lib/llm/paso_qwen35.osir; } > "$exe.osir"
exec "${OSIRC:-target/debug/osirc}" build-exe --target=auto "$@" "$exe.osir" -o "$exe"
