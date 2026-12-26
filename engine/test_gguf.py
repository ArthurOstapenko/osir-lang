"""Leer un GGUF en OSIR (lib/llm/gguf_lee.osir) da lo mismo que las referencias: el índice de pesos.py, la configuración de fuente.py y las tablas que
`tk_prepara` saca del tokenizer.json, bit a bit. Y con un fichero cortado o estropeado no lee fuera de él. Los productos con los bloques del fichero
(gguf.osir y gguf_matriz.osir) dan lo que numpy, en la CPU y en la GPU. Dónde está cada peso se prueba en test_safetensors.py.

    python3 engine/test_gguf.py          # TEXTO: la biblioteca de texto.py; LOTE: la de lote_gpu.py; GGUF: un Qwen3.5, para probar también con él
    SEGUNDOS=60 SEMILLA=3 python3 engine/test_gguf.py Estropeado
"""

import ctypes as C
import functools
import json
import mmap
import os
import random
import re
import struct
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuantiza  # noqa: E402
import cuda_emu  # noqa: E402
import fuente  # noqa: E402
import gguf_modelo  # noqa: E402
import pesos  # noqa: E402
import texto  # noqa: E402

LIB = os.environ.get("TEXTO", texto.LIB)
LOTE = os.environ.get("LOTE", texto.LIB.replace("libllm_texto", "libllm_lote"))
MODELO = os.path.expanduser(os.environ.get("GGUF", "~/modelos/qwen35-08b-gguf/Qwen3.5-0.8B-Q4_K_M.gguf"))
SEGUNDOS = float(os.environ.get("SEGUNDOS", "3"))
SEMILLA = int(os.environ.get("SEMILLA", "1"))
ESCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TEXTO, LISTA, NADA = 8, 9, 2**64 - 1

lib = C.CDLL(os.path.abspath(LIB))
for f, n, r in (("gu_sitio", 3, C.c_uint64), ("gu_lee", 5, C.c_uint64), ("gu_dato", 6, C.c_uint64), ("gu_tensor", 6, C.c_uint64), ("gu_de_capa", 7, C.c_uint64),
                ("gu_natural", 5, C.c_uint64), ("gu_real", 5, C.c_double), ("gu_config", 10, C.c_uint64), ("gu_finales", 6, C.c_uint64),
                ("gu_pesos", 10, C.c_uint64), ("gu_tk_mide", 6, None), ("gu_tk_prepara", 10, C.c_uint64), ("json_lee", 5, C.c_uint64), ("tk_mide", 6, None), ("tk_prepara", 12, C.c_uint64)):
    getattr(lib, f).argtypes, getattr(lib, f).restype = [C.c_uint64] * n, r


def a(z):
    return z.ctypes.data, z.size


@functools.cache  # Tiene que seguir vivo mientras lo lee C.
def nombre(s):
    return np.frombuffer(s.encode(), np.uint8)


def cadena(s):
    s = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<Q", len(s)) + s


def valor(t, v):
    if t == TEXTO:
        return cadena(v)
    if t == LISTA:
        e, v = v
        return struct.pack("<IQ", e, len(v)) + b"".join(valor(e, x) for x in v)
    return struct.pack("<" + ESCALAR[t], v)


def escribe(meta, tensores=(), alinea=32, version=3):
    """Un GGUF en memoria. meta: (nombre, tipo, valor); tensores: (nombre, dimensiones como en el fichero, tipo, bytes)."""
    s = b"GGUF" + struct.pack("<IQQ", version, len(tensores), len(meta)) + b"".join(cadena(k) + struct.pack("<I", t) + valor(t, v) for k, t, v in meta)
    de, datos = 0, b""
    for n, dims, t, d in tensores:
        s += cadena(n) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t, de)
        datos += d + bytes(-len(d) % alinea)
        de = len(datos)
    return s + bytes(-len(s) % alinea) + datos


class Pegado:
    """Unos bytes que acaban justo donde empieza una página que no se puede leer."""

    def __init__(self, sitio):
        self.pag = mmap.PAGESIZE
        self.sitio = -(-sitio // self.pag) * self.pag
        self.m = mmap.mmap(-1, self.sitio + self.pag)
        self.todo = np.frombuffer(self.m, np.uint8)
        libc = C.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
        assert libc.mprotect(self.todo.ctypes.data + self.sitio, self.pag, 0) == 0

    def pon(self, b):
        x = self.todo[self.sitio - len(b):self.sitio]
        x[:] = np.frombuffer(b, np.uint8)
        return x


def lee(x):
    g = np.full(lib.gu_sitio(*a(x), x.size), 7, np.uint64)
    return int(lib.gu_lee(*a(x), x.size, *a(g))), g


def dentro(x, g):
    """Lo que promete `gu_lee`: todo lo que dice el índice está en el fichero."""
    nm, nt, n = int(g[0]), int(g[1]), x.size
    for i in range(nm):
        p, l, de, c = (int(v) for v in g[8 + 4 * i:12 + 4 * i])
        assert p + (l & 0xffffffff) <= n and de <= n
        t, e = l >> 32 & 255, l >> 40 & 255
        if t == TEXTO or t == LISTA and e in ESCALAR:
            assert de + c * (1 if t == TEXTO else struct.calcsize("<" + ESCALAR[e])) <= n
    for i in range(nt):
        p, l, _, de, b, *_ = (int(v) for v in g[8 + 4 * nm + 8 * i:16 + 4 * nm + 8 * i])
        assert p + l <= n and de + b <= n and de % int(g[2]) == 0


def config(x, g):
    cfg, r, tipos = np.zeros(32, np.uint64), np.zeros(4), np.zeros(256, np.uint64)
    return int(lib.gu_config(*a(x), *a(g), *a(cfg), *a(r), *a(tipos))), cfg, r, tipos


def finales(x, g):
    eos = np.zeros(8, np.uint32)
    return eos[:lib.gu_finales(*a(x), *a(g), *a(eos))].tolist()


def tablas(x, j, med, prepara):
    """Las tres tablas que llena `prepara`."""
    nt, ocupan, pares, na = int(med[1]), int(med[2]), int(med[3]), int(med[7])
    b, t = np.zeros(2228224 + ocupan + 16, np.uint8), np.zeros(320 + 2 * nt + pares + 4 * na, np.uint32)
    m = np.zeros(16384 + (1 << max(10, (2 * pares).bit_length())), np.uint64)
    mal = prepara(*a(x), *j, *a(med), *a(b), *a(t), *a(m))
    return int(mal), b, t, m


def de_gguf(x, g):
    med = np.zeros(16, np.uint64)
    lib.gu_tk_mide(*a(x), *a(g), *a(med))
    return med, *(tablas(x, (), med, lib.gu_tk_prepara) if med[0] == 0 else ())


def de_json(d):
    x, j = np.frombuffer(d + bytes(16), np.uint8), np.empty(len(d) + 4, np.uint64)
    assert lib.json_lee(*a(x), len(d), *a(j))
    med = np.zeros(16, np.uint64)
    lib.tk_mide(*a(x), *a(j), *a(med))
    assert med[0] == 0, med
    return med, *tablas(x, a(j), med, lib.tk_prepara)


def iguales(uno, otro):
    (md, mal, b, t, m), (md2, mal2, b2, t2, m2) = uno, otro
    assert mal == mal2 == 0
    assert (md[[0, 1, 3, 7, 8, 9, 10]] == md2[[0, 1, 3, 7, 8, 9, 10]]).all(), (md, md2)
    k = min(b.size, b2.size)
    assert (b[:k] == b2[:k]).all() and not b[k:].any() and not b2[k:].any()
    assert (t == t2).all() and (m == m2).all()


def qwen(tokens, tipos, pares, capas="dda", nk=2, **cambia):
    """Los metadatos y los tensores de un Qwen3.5 diminuto: `capas`, d por cada DeltaNet y a por cada capa de atención."""
    dim, v = 32, len(tokens)
    u = {"block_count": len(capas), "embedding_length": dim, "feed_forward_length": 64, "ssm.group_count": nk, "ssm.time_step_rank": 2, "ssm.state_size": 8,
         "ssm.inner_size": 16, "ssm.conv_kernel": 4, "attention.head_count": 2, "attention.head_count_kv": 1, "attention.key_length": 16,
         "rope.dimension_count": 4, "context_length": 512} | cambia
    meta = [("general.architecture", TEXTO, "qwen35"), ("general.alignment", 4, 32)]
    meta += [(f"qwen35.{k}", 4, x) for k, x in u.items() if x is not None]
    meta += [("qwen35.rope.freq_base", 6, 1e7), ("qwen35.attention.layer_norm_rms_epsilon", 6, 1e-6), ("tokenizer.ggml.model", TEXTO, "gpt2"),
             ("tokenizer.ggml.pre", TEXTO, "qwen35"), ("tokenizer.ggml.tokens", LISTA, (TEXTO, tokens)), ("tokenizer.ggml.token_type", LISTA, (5, tipos)),
             ("tokenizer.ggml.merges", LISTA, (TEXTO, pares)), ("tokenizer.ggml.eos_token_id", 4, tokens.index("<|im_end|>") if "<|im_end|>" in tokens else 0),
             ("tokenizer.chat_template", TEXTO, "{{ messages }}")]
    ts = [("token_embd.weight", (dim, v), 0, bytes(4 * dim * v))]
    for i, c in enumerate(capas):
        ts += [(f"blk.{i}.{'attn_qkv' if c == 'd' else 'attn_q'}.weight", (dim, 32), 1, bytes(2 * dim * 32))]
    return meta, ts


def entrenado():
    """El tokenizer.json de un BPE por bytes y lo que un GGUF guarda de él."""
    from test_texto import QWEN35, entrena
    d = entrena(QWEN35, True, 900)
    puestos = {t["id"]: t for t in d["added_tokens"]}
    voc = {i: t for t, i in d["model"]["vocab"].items() if i not in puestos}
    n = max([*voc, *puestos]) + 1
    tokens = [voc.get(i) or (puestos[i]["content"] if i in puestos else f"[PAD{i}]") for i in range(n)] + ["[PAD]", "[PAD]"]
    tipos = [1 if i in voc else 5 if i not in puestos else 3 if puestos[i]["special"] else 4 for i in range(n)] + [5, 5]
    d["model"]["vocab"] = {t: i for i, t in sorted(voc.items())}
    d["added_tokens"] = [puestos[i] for i in sorted(puestos)]
    return d, tokens, tipos, [p if isinstance(p, str) else " ".join(p) for p in d["model"]["merges"]]


class Cabecera(unittest.TestCase):
    META = [("general.architecture", TEXTO, "otra"), ("vacio", TEXTO, ""), ("ñandú", TEXTO, "東京 \\u0041 \"x\"")] + \
           [(f"e{t}", t, {6: 0.1, 7: True, 12: 0.1}.get(t, 77)) for t in ESCALAR] + [(f"n{t}", t, -3) for t in (1, 3, 5, 11)] + \
           [(f"l{t}", LISTA, (t, [{6: 0.5, 7: True, 12: 0.5}.get(t, k) for k in range(t + 1)])) for t in ESCALAR] + \
           [("lt", LISTA, (TEXTO, ["a", "", "東京"])), ("lv", LISTA, (TEXTO, [])), ("fin", 4, 9)]

    def prueba(self, b):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(b)
            f.flush()
            ref = pesos.GGUF(f.name)
        x = np.frombuffer(b, np.uint8)
        que, g = lee(x)
        self.assertEqual(que, 0)
        dentro(x, g)
        self.assertEqual((int(g[0]), int(g[1])), (len(ref.metadata), len(ref.tensors)))
        for k, v in ref.metadata.items():
            i = int(lib.gu_dato(*a(x), *a(g), *a(nombre(k))))
            self.assertEqual(b[int(g[i]):int(g[i]) + (int(g[i + 1]) & 0xffffffff)].decode(), k)
            t, de, c = int(g[i + 1]) >> 32 & 255, int(g[i + 2]), int(g[i + 3])
            if t == TEXTO:
                self.assertEqual(b[de:de + c].decode(), v)
            elif t == LISTA:
                self.assertEqual(c, len(v))
                if not isinstance(v, list):
                    self.assertEqual(np.frombuffer(b, v.dtype, c, de).tolist(), v.tolist())
            else:
                self.assertEqual(int(lib.gu_natural(*a(x), *a(g), i)), int(v) if t not in (6, 12) and v >= 0 else NADA)
                self.assertEqual(lib.gu_real(*a(x), *a(g), i), -1.0 if t == 12 or v < 0 else float(v))
        for n, t in ref.tensors.items():
            i = int(lib.gu_tensor(*a(x), *a(g), *a(nombre(n))))
            de, cuantos, k, filas = (int(v) for v in g[i + 3:i + 7])
            self.assertEqual((int(g[i + 2]), de, cuantos, k, filas), (t.ggml_type, ref._data + t.offset, t.nbytes, t.shape[-1], int(np.prod(t.shape[:-1]))))
        for n in ("nada", "", "general.architectur", "general.architecture2"):
            self.assertEqual((lib.gu_dato(*a(x), *a(g), *a(nombre(n or " "))), lib.gu_tensor(*a(x), *a(g), *a(nombre(n or " ")))), (0, 0))
        return x, g

    def test_todos_los_tipos(self):
        ts = [("a", (3,), 0, bytes(12)), ("blk.0.x", (256, 2), 12, bytes(288)), ("blk.1.x", (256, 3), 13, bytes(528)), ("blk.12.x", (512, 1), 14, bytes(420)),
              ("blk.12.xx", (32, 5), 8, bytes(170)), ("m", (4, 1, 6), 1, bytes(48)), ("bf", (5, 7), 30, bytes(70))]
        for alinea in (32, 64, 4096):
            x, g = self.prueba(escribe([*self.META, ("general.alignment", 4, alinea)], ts, alinea))
        for capa, n, esta in ((0, "x", True), (12, "x", True), (12, "xx", True), (2, "x", False), (1, "xx", False), (120, "x", False)):
            i = lib.gu_de_capa(*a(x), *a(g), capa, *a(nombre(n)))
            self.assertEqual(i, lib.gu_tensor(*a(x), *a(g), *a(nombre(f"blk.{capa}.{n}"))))
            self.assertEqual(i != 0, esta)

    def test_versiones_y_formatos(self):
        t = [("a", (64,), 0, bytes(256))]
        self.prueba(escribe(self.META, t, version=2))
        for v, que in ((1, 2), (4, 2), (3 << 24, 2)):
            self.assertEqual(lee(np.frombuffer(escribe(self.META, t, version=v), np.uint8))[0], que)
        self.assertEqual(lee(np.frombuffer(b"GGML" + bytes(200), np.uint8))[0], 1)
        # De un formato que no se conoce se sabe dónde está, y que mide 0.
        x = np.frombuffer(escribe(self.META, [("raro", (256,), 16, bytes(66)), *t]), np.uint8)
        que, g = lee(x)
        i = int(lib.gu_tensor(*a(x), *a(g), *a(nombre("raro"))))
        self.assertEqual((que, int(g[i + 2]), int(g[i + 4])), (0, 16, 0))

    def test_no_vale(self):
        t = ("a", (64,), 0, bytes(256))
        for meta, ts in (([("x", LISTA, (LISTA, [(4, [1])]))], [t]), ([], [("a", (0,), 0, b""), t]), ([], [("a", (1,) * 5, 0, bytes(4)), t]),
                         ([], [("a", (100,), 12, bytes(144)), t]), ([("general.alignment", 4, 24)], [t]), ([("general.alignment", 4, 0)], [t]),
                         ([], [t, ("b", (1 << 20,), 0, bytes(64))])):
            self.assertEqual(lee(np.frombuffer(escribe(meta, ts), np.uint8))[0], 3, (meta, ts[0][:3]))


class Configuracion(unittest.TestCase):
    def test_como_la_referencia(self):
        tokens, tipos = ["a", "b", "ab", "<|endoftext|>", "x", "<|im_end|>"], [1, 1, 1, 3, 1, 3]
        for capas, mas in (("dda", {}), ("ddadda", {"rope.dimension_count": 16}), ("ddda" * 6, {}), ("dda", {"block_count": 4, "nextn_predict_layers": 1})):
            meta, ts = qwen(tokens, tipos, ["a b"], capas, **mas)
            b = escribe(meta, ts)
            with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
                f.write(b)
                f.flush()
                x = np.frombuffer(b, np.uint8)
                que, g = lee(x)
                self.assertEqual(que, 0)
                compara_config(self, x, g, pesos.GGUF(f.name))
            self.assertEqual(finales(x, g), [5, 3])

    def test_no_vale(self):
        buenos = ["a", "b", "ab"], [1, 1, 1], ["a b"]
        for cambia, que in (({"nk": 4}, 5), ({"embedding_length": None}, 5), ({"ssm.inner_size": 15}, 5), ({"block_count": 400}, 5), ({"block_count": 4}, 5),
                            ({"attention.head_count": 0}, 5), ({"rope.dimension_count": None}, 5)):
            x = np.frombuffer(escribe(*qwen(*buenos, **cambia)), np.uint8)
            mal, g = lee(x)
            self.assertEqual((mal, config(x, g)[0]), (0, que), cambia)
        meta, ts = qwen(*buenos)
        x = np.frombuffer(escribe([("general.architecture", TEXTO, "llama"), *meta[1:]], ts), np.uint8)
        self.assertEqual(config(x, lee(x)[1])[0], 4)


def compara_config(t, x, g, ref):
    """La configuración que sale en OSIR, frente al config.json que escribe fuente.py."""
    c = json.loads(json.dumps(fuente.config_gguf(ref)))["text_config"]
    que, cfg, r, tipos = config(x, g)
    t.assertEqual(que, 0)
    n = c["num_hidden_layers"]
    t.assertEqual(cfg[:10].tolist(), [c[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "linear_num_key_heads", "linear_num_value_heads",
                                                    "linear_key_head_dim", "linear_value_head_dim", "num_attention_heads", "num_key_value_heads", "head_dim")])
    t.assertEqual(tipos[:n].tolist(), [int(k == "full_attention") for k in c["layer_types"]])
    t.assertEqual((r[0], r[1], np.float32(r[2])), (c["rope_parameters"]["rope_theta"], c["rope_parameters"]["partial_rotary_factor"], np.float32(c["rms_norm_eps"])))


class Tokenizador(unittest.TestCase):
    def test_mismas_tablas(self):
        d, tokens, tipos, pares = entrenado()
        x = np.frombuffer(escribe(*qwen(tokens, tipos, pares)), np.uint8)
        que, g = lee(x)
        self.assertEqual(que, 0)
        iguales(de_gguf(x, g), de_json(json.dumps(d, ensure_ascii=False).encode()))

    def test_no_vale(self):
        _, tokens, tipos, pares = entrenado()

        def falla(cambia=None, **k):
            meta, ts = qwen(*(k.get(n, v) for n, v in (("tokens", tokens), ("tipos", tipos), ("pares", pares))))
            x = np.frombuffer(escribe([cambia if cambia and m[0] == cambia[0] else m for m in meta], ts), np.uint8)
            que, g = lee(x)
            self.assertEqual(que, 0)
            r = de_gguf(x, g)
            return int(r[0][0]) or 10 * r[1]
        self.assertEqual(falla(), 0)
        self.assertEqual(falla(("tokenizer.ggml.model", TEXTO, "llama")), 2)
        self.assertEqual(falla(("tokenizer.ggml.pre", TEXTO, "gpt-4o")), 3)
        self.assertEqual(falla(tipos=[6, *tipos[1:]]), 4)
        self.assertEqual(falla(tipos=tipos[1:]), 1)
        self.assertEqual(falla(tokens=["x" * 5000, *tokens[1:]]), 4)
        self.assertEqual(falla(pares=[*pares, "zzzz yyyy"]), 10)
        self.assertEqual(falla(pares=[*pares, "sinespacio"]), 10)
        self.assertEqual(falla(("tokenizer.ggml.merges", LISTA, (4, [1, 2]))), 1)


class Estropeado(unittest.TestCase):
    """Con lo que sea, ni se lee fuera del fichero ni el índice dice nada de fuera."""

    @classmethod
    def setUpClass(cls):
        d, tokens, tipos, pares = entrenado()
        meta, ts = qwen(tokens[:300], tipos[:300], pares[:20])
        cls.b = escribe(meta, ts[:2] + [("blk.2.attn_q.weight", (256, 1), 12, bytes(144))])
        cls.sitio = Pegado(len(cls.b))

    def prueba(self, b):
        x = self.sitio.pon(b)
        que, g = lee(x)
        if que == 0:
            dentro(x, g)
            config(x, g)
            finales(x, g)
            de_gguf(x, g)
        return que

    def test_cortado(self):
        self.assertEqual(self.prueba(self.b), 0)
        n = len(self.b) - 16  # Lo último es relleno: sin él, el fichero vale.
        for k in [*range(4, 700), *range(700, n, max(1, n // 1500))]:
            self.assertNotEqual(self.prueba(self.b[:k]), 0, k)

    def test_bytes_cambiados(self):
        r, fin, casos, valen = random.Random(SEMILLA), time.time() + SEGUNDOS, 0, 0
        raros = [0, 1, 7, 8, 9, 31, 127, 128, 255]
        while time.time() < fin:
            b = bytearray(self.b)
            for _ in range(r.choice((1, 1, 2, 8))):
                p = r.randrange(4, 1400 if r.random() < 0.7 else len(b))
                b[p] = r.choice(raros) if r.random() < 0.7 else r.randrange(256)
                if r.random() < 0.2:
                    b[p:p + 8] = struct.pack("<Q", r.choice((0, 2**63, 2**64 - 1, 2**64 - 8, 2**32, len(b), len(b) - p, 2**61)))[:len(b) - p]
            valen += self.prueba(bytes(b)) == 0
            casos += 1
        print(f"  {casos} ficheros estropeados, {valen} aún legibles", file=sys.stderr)


def relativo(y, w, x):
    """El mayor error de y frente a x·wᵀ, en partes de la suma de |w·x|."""
    w, x = w.astype(np.float64), x.astype(np.float64)
    return float((np.abs(y - np.einsum("tk,nk->tn", x, w)) / np.maximum(np.einsum("tk,nk->tn", np.abs(x), np.abs(w)), 1e-30)).max())


@unittest.skipUnless(os.path.exists(LOTE), f"no está {LOTE}")
class Productos(unittest.TestCase):
    FORMATOS = {"Q4_K": (12, 144, (0, 2)), "Q5_K": (13, 176, (0, 2)), "Q6_K": (14, 210, (208,)), "Q8_0": (8, 34, (0,)), "F16": (1, 0, ()), "BF16": (30, 0, ()), "F32": (0, 0, ())}

    @classmethod
    def setUpClass(cls):
        cls.lib = C.CDLL(os.path.abspath(LOTE))
        vista = [C.c_uint64] * 2
        cls.lib.gguf_matriz.argtypes, cls.lib.gguf_matriz.restype = vista * 7 + [C.c_uint64] + vista * 2 + [C.c_uint64, C.c_bool], None
        cls.lib.gguf_filas.argtypes, cls.lib.gguf_filas.restype = vista * 2 + [C.c_uint64] * 2 + vista + [C.c_uint64], None
        cls.r = np.random.default_rng(SEMILLA)
        cls.gpu = hasattr(cls.lib, "osir_rt_lote_inicio")

    def bloques(self, f, n, k):
        """Una matriz al azar en ese formato, como la guarda el fichero, y la misma en f32."""
        if f in ("F16", "BF16", "F32"):
            w = self.r.normal(0, 0.05, (n, k)).astype(np.float32)
            if f == "F32":
                return w.tobytes(), w
            c = w.astype(np.float16) if f == "F16" else (w.view(np.uint32) >> 16).astype(np.uint16)
            return c.tobytes(), c.astype(np.float32) if f == "F16" else cuantiza.bf16_to_f32(c)
        _, by, escalas = self.FORMATOS[f]
        c = 32 if f == "Q8_0" else 256
        b = self.r.integers(0, 256, (n * k // c, by), np.uint8)
        for e in escalas:
            b[:, e:e + 2] = self.r.uniform(-0.01, 0.01, len(b)).astype(np.float16)[:, None].view(np.uint8)
        b = b.reshape(n, -1)
        return b.tobytes(), cuantiza.DEQUANT[f](b)

    def junta(self, trozos, k):
        """El «fichero» con esos trozos, la tabla de su matriz y la matriz en f32."""
        datos, mt, ws, n = bytes(64), np.zeros(32, np.uint32), [], 0
        mt[16] = len(trozos)
        for p, (f, filas) in enumerate(trozos):
            b, w = self.bloques(f, filas, k)
            mt[22 + p], mt[26 + p] = self.FORMATOS[f][0], len(datos)
            datos += b + bytes(-len(b) % 32)
            n += filas
            mt[18 + p] = n
            ws.append(w)
        crudo = np.frombuffer(bytearray(datos + bytes(-len(datos) % 64)), np.uint8)
        return crudo, mt, np.concatenate(ws)

    def lanza(self, gpu, f, *args):
        if gpu:
            self.assertEqual(self.lib.osir_rt_lote_inicio(), 0)
        f(*args)
        if gpu:
            self.assertEqual(self.lib.osir_rt_lote_fin(), 0)

    def producto(self, gpu, crudo, mt, m, x, n):
        filas, k = x.shape
        xs = x.reshape(filas, -1, 32).sum(2).astype(np.float32) if k % 32 == 0 else np.zeros(1, np.float32)
        y, jn = np.full((filas, n), 7, np.float32), np.zeros((filas, n), np.float32)
        self.lanza(gpu, self.lib.gguf_matriz, *a(x), *a(xs), *a(crudo), *a(crudo.view(np.uint32)), *a(crudo.view(np.uint16)), *a(crudo.view(np.float16)),
                   *a(mt), m, *a(y), *a(jn), k, not gpu)
        return y

    def test_matrices(self):
        casos = [[(f, 37)] for f in self.FORMATOS] + [[("Q4_K", 40), ("Q6_K", 16), ("Q5_K", 3), ("Q8_0", 2)], [("BF16", 5), ("Q4_K", 9)], [("F16", 1), ("Q8_0", 1)]]
        for trozos in casos:
            for k in (256, 1024):
                crudo, mt, w = self.junta(trozos, k)
                for filas in (1, 3):
                    x = self.r.normal(0, 1, (filas, k)).astype(np.float32)
                    for gpu in (False, True)[:1 + self.gpu]:
                        self.assertLess(relativo(self.producto(gpu, crudo, mt, 1, x, len(w)), w, x), 1e-6, (trozos, k, filas, gpu))

    def test_canal_muerto(self):
        """Los originales de Qwen3.5-0.8B traen filas con pesos de 1,2e-37, que multiplicados son subnormales. La GPU de Apple no los calcula y el lote fallaba: ahora,
        por debajo de 2^-63 cuentan como cero. En la CPU no cambia nada."""
        crudo, mt, w = self.junta([("BF16", 12)], 1024)
        c = crudo.view(np.uint16)[32:32 + 12 * 1024].reshape(12, 1024)
        c[[2, 7]] = cuantiza.f32_to_bf16(np.float32([1.2e-37]))[0]
        c[3] = cuantiza.f32_to_bf16(np.float32([2.0**-63]))[0]
        c[4] = c[3] - 1
        c[5, ::3] = cuantiza.f32_to_bf16(np.float32([-3e-30]))[0]
        for filas in (1, 3):
            x = self.r.normal(0, 1, (filas, 1024)).astype(np.float32)
            for gpu in (False, True)[:1 + self.gpu]:
                y, w = self.producto(gpu, crudo, mt, 1, x, 12), cuantiza.bf16_to_f32(c)
                self.assertLess(relativo(y[:, [0, 1, 3, 5, 6, 8, 9, 10, 11]], w[[0, 1, 3, 5, 6, 8, 9, 10, 11]], x), 1e-6, (filas, gpu))
                self.assertLess(np.abs(y[:, [2, 7]]).max(), 1e-34)
                if gpu:
                    self.assertFalse(y[:, [2, 4, 7]].any())

    def test_lejos(self):
        """Un trozo que empieza más allá de los 4 GiB: los bits altos del sitio van junto al formato. En la CPU, que no toca lo de en medio."""
        crudo, mt, w = self.junta([("Q4_K", 5), ("BF16", 3)], 256)
        lejos = 5 << 30
        with mmap.mmap(-1, lejos + crudo.size) as m:
            todo = np.frombuffer(m, np.uint8)
            todo[lejos:] = crudo
            mt[22:24] |= (mt[26:28].astype(np.uint64) + lejos >> 32 << 8).astype(np.uint32)
            mt[26:28] = (mt[26:28].astype(np.uint64) + lejos).astype(np.uint32)
            x = self.r.normal(0, 1, (2, 256)).astype(np.float32)
            y = self.producto(False, todo, mt, 1, x, 8)
            del todo
        self.assertLess(relativo(y, w, x), 1e-6)

    def test_filas(self):
        ids = np.array([3, 0, 11, 3, 7], np.uint32)
        for f, (tipo, *_) in self.FORMATOS.items():
            crudo, mt, w = self.junta([(f, 12)], 512)
            for gpu in (False, True)[:1 + self.gpu]:
                y = np.zeros((len(ids), 512), np.float32)
                self.lanza(gpu, self.lib.gguf_filas, *a(ids), *a(crudo), tipo, int(mt[26]), *a(y), 512)
                np.testing.assert_allclose(y, w[ids], rtol=2e-7, atol=1e-9, err_msg=f"{f} {gpu}")


class Cuda(unittest.TestCase):
    """Los productos para la GPU traducidos a CUDA y ejecutados en la CPU (cuda_emu.py): lo mismo que numpy, leyendo los pesos una vez
    para varias filas, y cada fila con los mismos bits que ella sola."""

    def test_productos(self):
        osirc = os.environ.get("OSIRC", os.path.join(texto.RAIZ, "target/debug/osirc"))
        if not os.path.exists(osirc):
            self.skipTest(f"no está {osirc}")
        with open(os.path.join(texto.RAIZ, "lib/llm/gguf.osir")) as f:
            fns = re.findall(r"^fn gguf_lineal_\w+_w<.*?^}\n", f.read(), re.S | re.M)
        with tempfile.TemporaryDirectory() as d:
            modulo = os.path.join(d, "gguf_w.osir")
            with open(modulo, "w") as f:
                f.write("module osir.llm.gguf_w v1\n\n" + "\n".join(fns))
            cu, so = cuda_emu.build(osirc, modulo, d)
            with open(cu) as f:
                nucleos = f.read().split('extern "C" __global__ void ')[1:]
            self.assertEqual([n.split("(")[0] for n in nucleos if "// osir-tile " not in n], [], "van fila a fila")
            emu, p = cuda_emu.EmuLib(so, modulo, cu), Productos()
            p.r = np.random.default_rng(SEMILLA)
            for f, v, xs in (("Q4_K", np.uint32, True), ("Q5_K", np.uint32, True), ("Q6_K", np.uint16, False), ("Q8_0", np.uint16, False)):
                for n, k in ((7, 512), (33, 256)):
                    b, w = p.bloques(f, n, k)
                    q = np.frombuffer(b, v).copy()

                    def hace(x):
                        y, sumas = np.zeros((len(x), n), np.float32), x.reshape(len(x), -1, 32).sum(2).astype(np.float32)
                        args = *a(x), *(a(sumas) if xs else ()), *a(q), *a(y), k, n
                        getattr(emu, f"gguf_lineal_{f.lower()}_w")(*map(C.c_uint64, args))
                        return y

                    x = p.r.normal(0, 1, (9, k)).astype(np.float32)
                    solas = np.concatenate([hace(x[i:i + 1].copy()) for i in range(9)])
                    self.assertLess(relativo(solas, w, x), 1e-6, f)
                    for t in (2, 3, 4, 9):
                        self.assertEqual(hace(x[:t].copy()).tobytes(), solas[:t].tobytes(), f"{f}, {t} filas de {n}")


@unittest.skipUnless(os.path.exists(MODELO), f"no está {MODELO}")
class Modelo(unittest.TestCase):
    def test_entero(self):
        ref, x = pesos.GGUF(MODELO), np.memmap(MODELO, np.uint8, "r")
        ts = [time.perf_counter()]
        que, g = lee(x)
        ts.append(time.perf_counter())
        self.assertEqual(que, 0)
        dentro(x, g)
        mio = de_gguf(x, g)
        ts.append(time.perf_counter())
        compara_config(self, x, g, ref)
        for n, t in ref.tensors.items():
            i = int(lib.gu_tensor(*a(x), *a(g), *a(nombre(n))))
            self.assertEqual((int(g[i + 2]), int(g[i + 3]), int(g[i + 4])), (t.ggml_type, ref._data + t.offset, t.nbytes), n)
        f = gguf_modelo.ficheros(ref)
        self.assertEqual(finales(x, g), json.loads(f["generation_config.json"])["eos_token_id"])
        d = f["tokenizer.json"].encode()
        t0 = time.perf_counter()
        suyo = de_json(d)
        t1 = time.perf_counter()
        iguales(mio, suyo)
        print(f"  índice {1e3 * (ts[1] - ts[0]):.1f} ms y tokenizador {1e3 * (ts[2] - ts[1]):.1f} ms; con tokenizer.json, {1e3 * (t1 - t0):.1f} ms", file=sys.stderr)


if __name__ == "__main__":
    unittest.main(warnings="ignore")
