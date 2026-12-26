#!/bin/sh
# Compila un programa de consola junto con lib/texto/: aún no hay import.
# Uso: compila.sh OSIRC PROGRAMA SALIDA [opciones de osirc build-exe]
#   compila.sh target/release/osirc suma build/suma
set -e
osirc=$1; prog=$2; out=$3; shift 3
root=$(cd "$(dirname "$0")/../.." && pwd)
dir=$(mktemp -d "${TMPDIR:-/tmp}/consola.XXXXXX")
trap 'rm -rf "$dir"' EXIT
{ head -n 1 "$root/examples/consola/$prog.osir"; echo ";@file $root/examples/consola/$prog.osir 2"; tail -n +2 "$root/examples/consola/$prog.osir"
  for m in texto consola; do echo; echo ";@file $root/lib/texto/$m.osir 2"; tail -n +2 "$root/lib/texto/$m.osir"; done; } > "$dir/$prog.osir"
"$osirc" build-exe "$dir/$prog.osir" -o "$out" "$@"
