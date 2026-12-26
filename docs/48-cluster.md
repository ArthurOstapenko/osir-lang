# Distributed inference

The experimental `osir-llm-cluster` server partitions Glimmer by rows. Each process owns part of the weights and cache. Rank 0 handles HTTP, selects tokens and coordinates the workers. At startup the ranks measure the links and compute capacity. If a single process fits and is preferable, the other ranks may exit.

**Use only trusted machines on an isolated network.** The worker protocol is plain TCP without authentication or encryption. Do not expose worker ports to the Internet. Losing a participating rank ends the run.

## Reproduce the local comparison

Follow the [runner installation](../engine/README.md) first. From the repository root, install the cluster variant alongside the runner.

```sh
osirc install . --path=engine/cluster --prefix="$PWD/build/local"
```

With a Python environment containing NumPy and tokenizers, compare the native runner against two and three processes on the same host.

```sh
scripts/test-cluster.sh
```

The [test](../engine/test_cluster.py) creates synthetic Glimmer weights and connects through loopback sockets. It checks generated responses, multi-turn requests, memory limits, mismatched configurations and lost workers. This checks local behavior. Throughput on physical machines depends on the network and devices.

## Run on a private network

Build both packages on each host and prepare the same Glimmer model on each. Replace the addresses and local model path. Use identical arguments except for the rank. Start both commands within the connection timeout.

```sh
# Host 0
build/local/bin/osir-llm-cluster /models/glimmer --equipos 10.0.0.1:7000,10.0.0.2:7000 --puesto 0 --host 127.0.0.1 --port 8000 --paralelo 4
# Host 1
build/local/bin/osir-llm-cluster /models/glimmer --equipos 10.0.0.1:7000,10.0.0.2:7000 --puesto 1 --host 127.0.0.1 --port 8000 --paralelo 4
```

Send requests locally to rank 0 using the [runner API](../engine/README.md). The optional `--memoria MIB` limits the memory budget per node. The distributed server currently supports Glimmer without `--tensor`, `--prefijo` or `--precalcula`.

## Standalone examples

- [Split Qwen3.5 by layers](../examples/red/modelo_capas.osir). Build with `OSIRC=target/release/osirc benchmarks/cluster/capas.sh`. This reduces the weights needed on each node.
- [Split synthetic Glimmer by rows](../examples/red/modelo_filas.osir). Build with `OSIRC=target/release/osirc benchmarks/cluster/filas.sh`. The source documents the dimensions and rank arguments.
- [Network primitives](../spec/io.md) and [partition policy](../lib/red/reparto.osir).
