#!/bin/sh
# Compila examples/red/modelo_capas.osir en $1 (por defecto, build/modelo_capas) con las piezas del
# motor, todas las de osir-llm con su `main` cambiado de nombre, y las de la red.
#   OSIRC=target/release/osirc benchmarks/cluster/capas.sh SALIDA [opciones de build-exe]
set -e
cd "$(dirname "$0")/../.."
exe=${1:-build/modelo_capas}; [ $# = 0 ] || shift
mkdir -p "$(dirname "$exe")"
{ cat examples/red/modelo_capas.osir
  for f in $(python3 -c '
import json
p = next(p for p in json.load(open("engine/osir.json"))["programs"] if p["name"] == "osir-llm")
print(*[f[3:] for f in p["osir"]])') \
      lib/red/nodos.osir lib/texto/texto.osir lib/texto/consola.osir; do
    sed '/^module /d; s/^fn main</fn main_de_osir_llm</' "$f"; echo
  done; } > "$exe.osir"
exec "${OSIRC:-target/debug/osirc}" build-exe --target=auto "$@" "$exe.osir" -o "$exe"
