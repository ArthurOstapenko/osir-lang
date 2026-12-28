# Running a model

Build [osirc](../README.md#run-your-first-program) and put it on your PATH. From the repository root, install the engine into a local directory.

```sh
osirc install . --path=engine --prefix="$PWD/build/local"
export PATH="$PWD/build/local/bin:$PATH"
osir-llm --lista
```

The native runner works without Python. The package also provides native libraries and a Python reference runner. Java bindings are optional. Models have their own terms and disk and memory requirements. The list command does not download weights.

To use a local Qwen3.5 GGUF, substitute the path to your own compatible file.

```sh
osir-llm /path/to/model.gguf "What is 2 + 3?" --tokens 32
osir-llm /path/to/model.gguf --host 127.0.0.1 --port 8000
```

A Qwen3.5 in ONNX also works if its weights are 4-bit `MatMulNBits` with blocks of 32, with `config.json` and `tokenizer.json` next to it or one directory up. Prepare it once and then use it like any other model. The runner reads the weights and does not execute the graph.

```sh
osir-llm model_q4.onnx --prepara
osir-llm model_q4.onnx "What is 2 + 3?" --tokens 32
```

For any other ONNX graph, use the [importer](../spec/onnx.md).

Alternatively, `osir-llm qwen3.5 "Hola" --tokens 64` downloads and prepares the named model on first use. Check model terms before proceeding. Use a chat model with a supported template to try this request from a second terminal.

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hola"}],"max_tokens":64,"stream":true}'
```

The server also accepts `/v1/completions`. Use `--cpu` to force CPU inference. For distributed Glimmer, follow the [cluster guide](../docs/48-cluster.md).

For a minimal example, inspect the largest next-token score without any weights. Run `osirc run '--args=z=[1,3,2]' engine/score.osir` from the repository root. The interpreter prints `score = 3`.
