#!/bin/sh
# Junta cada ejemplo de examples/entrena con sus bibliotecas y lo compila en $1 (por defecto,
# build/entrena). Con TIPO=f64, todos los números de coma flotante pasan a f64: es lo que usa la prueba
# del gradiente, solo con solo (PROGRAMAS=solo): reparte manda palabras de 32 bits (lib/entrena/bf16.osir).
set -e
cd "$(dirname "$0")/../.."
dir=${1:-build/entrena}
mkdir -p "$dir"
junta() { cat "$1"; shift; for f; do tail -n +2 "$f"; done; }
libs="lib/entrena/mlp.osir lib/entrena/arbol.osir lib/entrena/consola.osir lib/texto/texto.osir lib/texto/consola.osir"
programas=${PROGRAMAS:-solo reparte}
case ${TIPO:-f32} in
  f32) ;;
  f64) programas=${PROGRAMAS:-solo}
       [ "$programas" = solo ] || { echo "TIPO=f64 solo admite PROGRAMAS=solo" >&2; exit 2; } ;;
  *) echo "TIPO debe ser f32 o f64" >&2; exit 2 ;;
esac
for p in $programas; do
  extra=; [ "$p" = reparte ] && extra="lib/red/nodos.osir lib/entrena/bf16.osir lib/entrena/local.osir"
  junta "examples/entrena/$p.osir" $libs $extra > "$dir/$p.osir"
  if [ "${TIPO:-f32}" = f64 ]; then
    sed 's/f32/f64/g' "$dir/$p.osir" > "$dir/$p.f64.osir"
    mv "$dir/$p.f64.osir" "$dir/$p.osir"
  fi
  "${OSIRC:-target/release/osirc}" build-exe $OPCIONES "$dir/$p.osir" -o "$dir/$p"
done
