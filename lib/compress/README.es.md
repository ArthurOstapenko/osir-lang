# Compresión en OSIR

LZ4 y Zstandard, escritos en OSIR. [English](README.md)

```sh
osirc install osir-lz4
. ~/.osir/env
lz4-osir FICHERO FICHERO.lz4
zstd-osir FICHERO -o FICHERO.zst
```

`osir-zstd` es otro nombre del mismo paquete, que trae los dos programas. Los nombres cortos piden `osirc` 1.0.1; con la 1.0.0, usa `osirc install ploybot-ai/osir-lang/lib/compress`. Se compila todo en tu equipo. Hace falta Clang. Las clases de Java y Rust son opcionales.

| Fichero | Qué es |
| --- | --- |
| [`lz4.osir`](lz4.osir) | Códec de bloques LZ4, el de la biblioteca `lz4osir` para C, Java y Rust |
| [`lz4_cli.osir`](lz4_cli.osir) | El programa `lz4-osir` |
| [`zstd.osir`](zstd.osir), [`zstd_cli.osir`](zstd_cli.osir) | El programa `zstd-osir` |
| [`lz4_parallel.h`](lz4_parallel.h) | Elegir los hilos en cada llamada desde C o C++ |
| [`lz4d.osir`](lz4d.osir) | Un descompresor de LZ4 pequeño, para leerlo |
| [`float_exp3.osir`](float_exp3.osir), [`float_ans.osir`](float_ans.osir) | Códecs sin pérdida para pesos bf16 de modelos |

Los ficheros de `lz4-osir` se abren con `lz4`, los de `zstd-osir` con `zstd`, y al revés. `zstd-osir` tiene un solo nivel de compresión y no admite diccionarios.

Desde C, después de `osirc install`:

```sh
clang -O2 docs/ejemplos/lz4.c $(pkg-config --cflags --libs lz4osir) -o ejemplo-lz4
```

Las pruebas comparan los dos programas con `lz4` y `zstd` oficiales, que tienen que estar en el PATH. Si no están, esas pruebas se saltan.

```sh
cargo test --locked -p osirc --test lz4 --test lz4_cli --test zstd_cli
```

Licencia Apache-2.0: véase [LICENSING.md](../../LICENSING.md).
