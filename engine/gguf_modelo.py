"""Un GGUF como directorio de modelo: lo que el motor lee aparte de los pesos, sacado de los metadatos del propio fichero.

    python3 engine/gguf_modelo.py modelo.gguf        # escribe el directorio, si no está, y dice cuál es

Deja `config.json`, `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`, `generation_config.json` y
`modelo.gguf`, que es un enlace al fichero: los pesos no se copian ni se convierten (fuente.py). El directorio va en
`<modelos>/gguf/` con el nombre del fichero y una huella de su ruta, su tamaño y su fecha, así que si el GGUF cambia se hace otro.

El tokenizador es el del GGUF escrito como lo escribe `tokenizers`. Lo que el GGUF no dice, cómo se parte el texto antes de
juntar los bytes, se deduce del nombre que trae en `tokenizer.ggml.pre` (`PARTE`).
"""

import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuente  # noqa: E402
import pesos  # noqa: E402

VERSION = 1  # De lo que se escribe aquí: al cambiarla se vuelven a hacer los directorios.
# De `tokenizer.ggml.pre`: si el texto se normaliza a NFC y con qué expresión se parte.
PARTE = {"qwen35": (True, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")}
NORMAL, CONTROL, DE_USUARIO, SIN_USO = 1, 3, 4, 5  # De `tokenizer.ggml.token_type`.
FINES = ("<|im_end|>", "<|endoftext|>")  # Acaban la respuesta aunque el GGUF solo nombre uno.


def _tokenizador(g):
    m = g.metadata
    clase, parte = m.get("tokenizer.ggml.model"), m.get("tokenizer.ggml.pre")
    if clase != "gpt2" or parte not in PARTE:
        raise ValueError(f"{g.path}: su tokenizador es «{clase}» con el corte «{parte}», y solo sé leer BPE por bytes (gpt2) con {', '.join(PARTE)}")
    tokens, tipos = m["tokenizer.ggml.tokens"], [int(t) for t in m["tokenizer.ggml.token_type"]]
    if raro := set(tipos) - {NORMAL, CONTROL, DE_USUARIO, SIN_USO}:
        raise ValueError(f"{g.path}: hay tokens de tipo {sorted(raro)}, que no sé qué son")
    nfc, expresion = PARTE[parte]
    por_bytes = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": k == CONTROL}
                         for i, (t, k) in enumerate(zip(tokens, tipos)) if k in (CONTROL, DE_USUARIO)],
        "normalizer": {"type": "NFC"} if nfc else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": expresion}, "behavior": "Isolated", "invert": False}, por_bytes]},
        "post_processor": por_bytes, "decoder": por_bytes,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False, "vocab": {t: i for i, (t, k) in enumerate(zip(tokens, tipos)) if k == NORMAL},
                  "merges": [par.split(" ") for par in m["tokenizer.ggml.merges"]]},
    }


def ficheros(g):
    """{nombre: texto} de lo que va en el directorio, además de los pesos."""
    m, tok = g.metadata, _tokenizador(g)
    tokens = m["tokenizer.ggml.tokens"]
    especiales = {t["content"]: t["id"] for t in tok["added_tokens"]}
    fin = int(m["tokenizer.ggml.eos_token_id"])
    fines = list(dict.fromkeys([fin, *(especiales[t] for t in FINES if t in especiales)]))
    salen = {
        "config.json": fuente.config_gguf(g),
        "tokenizer.json": tok,
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": tokens[fin], "clean_up_tokenization_spaces": False,
                                  "model_max_length": int(m.get(m["general.architecture"] + ".context_length", 0))},
        "generation_config.json": {"eos_token_id": fines},
    }
    salen = {n: json.dumps(d, ensure_ascii=False) for n, d in salen.items()}
    if plantilla := m.get("tokenizer.chat_template"):
        salen["chat_template.jinja"] = plantilla
    return salen


def directorio(fichero, modelos):
    s = os.stat(fichero)
    h = hashlib.sha256(f"{VERSION}\0{os.path.realpath(fichero)}\0{s.st_size}\0{s.st_mtime_ns}".encode()).hexdigest()[:8]
    return os.path.join(modelos, "gguf", f"{os.path.splitext(os.path.basename(fichero))[0]}-{h}")


def prepara(fichero, modelos, salida=sys.stderr):
    """El directorio de modelo de un GGUF. Lo escribe la primera vez."""
    d = directorio(fichero, modelos)
    if os.path.isdir(d):
        return d
    g = pesos.GGUF(fichero)
    if int(g.metadata.get("split.count", 1)) > 1:
        raise ValueError(f"{fichero}: es un trozo de un modelo partido en {g.metadata['split.count']}. Hay que unirlos antes (llama-gguf-split --merge)")
    textos = ficheros(g)
    tmp = f"{d}.{os.getpid()}.tmp"
    os.makedirs(tmp)
    try:
        for n, t in textos.items():
            with open(os.path.join(tmp, n), "w", encoding="utf-8") as f:
                f.write(t)
        os.symlink(os.path.realpath(fichero), os.path.join(tmp, "modelo.gguf"))
        try:
            os.rename(tmp, d)
        except OSError:  # Otro proceso lo ha hecho a la vez.
            if not os.path.isdir(d):
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[gguf] {os.path.basename(fichero)}: configuración y tokenizador en {d}", file=salida)
    return d


def main(argv):
    if len(argv) != 1:
        sys.exit(__doc__)
    base = os.environ.get("OSIR_MODELOS") or os.path.join(os.path.expanduser("~"), ".osir", "modelos")
    print(prepara(os.path.expanduser(argv[0]), os.path.expanduser(base)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
