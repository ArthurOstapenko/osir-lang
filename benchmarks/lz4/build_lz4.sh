#!/bin/sh
# Uso: build_lz4.sh [OSIRC] [SALIDA] [opciones de osirc build-exe]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
osirc=${1:-"$root/target/release/osirc"}
out=${2:-"$root/build/lz4"}
if [ $# -ge 1 ]; then shift; fi
if [ $# -ge 1 ]; then shift; fi
mkdir -p "$(dirname "$out")"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/lz4_cli.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
src="$tmp/cli.osir"
{ echo "module compress.lz4_cli v1"
  for m in lz4 lz4_cli; do echo ";@file $root/lib/compress/$m.osir 2"; tail -n +2 "$root/lib/compress/$m.osir"; echo; done; } > "$src"
"$osirc" build-exe "$src" -o "$out" "$@"
