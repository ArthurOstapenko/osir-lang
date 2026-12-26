#!/bin/sh
# Uso: build_zstd.sh [OSIRC] [SALIDA] [opciones de osirc build-exe]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
osirc=${1:-"$root/target/release/osirc"}
out=${2:-"$root/build/zstd"}
if [ $# -ge 1 ]; then shift; fi
if [ $# -ge 1 ]; then shift; fi
mkdir -p "$(dirname "$out")"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/zstd_cli.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
src="$tmp/cli.osir"
sed '1s/^module .*/module compress.zstd_cli v1/' "$root/lib/compress/zstd.osir" > "$src"
tail -n +2 "$root/lib/compress/zstd_cli.osir" >> "$src"
"$osirc" build-exe "$src" -o "$out" "$@"
