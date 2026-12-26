# Compression in OSIR

LZ4 and Zstandard, written in OSIR. [Español](README.es.md)

```sh
osirc install osir-lz4
. ~/.osir/env
lz4-osir FILE FILE.lz4
zstd-osir FILE -o FILE.zst
```

`osir-zstd` is another name for the same package, which contains both programs. The short names need `osirc` 1.0.1; with 1.0.0, use `osirc install ploybot-ai/osir-lang/lib/compress`. Everything is built on your machine. You need Clang. The Java and Rust wrappers are optional.

| File | What it is |
| --- | --- |
| [`lz4.osir`](lz4.osir) | LZ4 block codec, used by the `lz4osir` library for C, Java and Rust |
| [`lz4_cli.osir`](lz4_cli.osir) | The `lz4-osir` program |
| [`zstd.osir`](zstd.osir), [`zstd_cli.osir`](zstd_cli.osir) | The `zstd-osir` program |
| [`lz4_parallel.h`](lz4_parallel.h) | Choose the number of threads on each call from C or C++ |
| [`lz4d.osir`](lz4d.osir) | A small LZ4 decompressor for reading |
| [`float_exp3.osir`](float_exp3.osir), [`float_ans.osir`](float_ans.osir) | Lossless codecs for bf16 model weights |

Files made by `lz4-osir` open with `lz4`, files made by `zstd-osir` open with `zstd`, and the other way round. `zstd-osir` has one compression level and does not support dictionaries.

From C, after `osirc install`:

```sh
clang -O2 docs/ejemplos/lz4.c $(pkg-config --cflags --libs lz4osir) -o lz4-example
```

Tests compare both programs with the official `lz4` and `zstd`, which must be on your PATH. Without them, those tests are skipped.

```sh
cargo test --locked -p osirc --test lz4 --test lz4_cli --test zstd_cli
```

Source comments are in Spanish. Apache-2.0, see [Licensing](../../LICENSING.md).
