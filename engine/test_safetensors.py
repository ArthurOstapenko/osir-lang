"""Leer los safetensors de Hugging Face en OSIR (safetensors_lee.osir y pesos_lee.osir) da lo mismo que las referencias en Python: qué ficheros son y
dónde está cada tensor (pesos.py), y las matrices y los vectores de un Qwen3.5 (fuente.py). Con ficheros cortados o estropeados no lee fuera de ellos.
La tabla de pesos es la misma que la de un GGUF, y con él también se compara.

    python3 engine/test_safetensors.py          # TEXTO: la biblioteca de texto.py; GGUF: un Qwen3.5 en GGUF; HF: el directorio de uno en safetensors
    SEGUNDOS=60 SEMILLA=3 python3 engine/test_safetensors.py Estropeado
"""

import ctypes as C
import json
import os
import random
import struct
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuantiza  # noqa: E402
import fuente  # noqa: E402
import pesos  # noqa: E402
import test_gguf  # noqa: E402
from test_gguf import MODELO, SEGUNDOS, SEMILLA, Pegado, a, lib, nombre  # noqa: E402

HF = os.path.expanduser(os.environ.get("HF", ""))
for f, n, r in (("st_ficheros", 6, C.c_uint64), ("st_carga", 6, C.c_uint64), ("st_sitio", 2, C.c_uint64), ("st_lee", 8, C.c_uint64), ("st_de_capa", 7, C.c_uint64),
                ("gu_tensor", 6, C.c_uint64), ("gu_vectores", 10, C.c_uint64), ("gu_vectores_miden", 4, C.c_uint64)):
    getattr(lib, f).argtypes, getattr(lib, f).restype = [C.c_uint64] * n, r

# dim, ff, vocabulario, nk, nv, dk, dv, h, hkv y dh.
MEDIDAS = DIM, FF, VOC, NK, NV, DK, DV, NH, HKV, DH = 32, 48, 21, 2, 2, 8, 12, 2, 1, 16
CREA = {"BF16": lambda r, s: r.integers(0, 0x7f80, s, np.uint16) | r.integers(0, 2, s, np.uint16) << 15, "F16": lambda r, s: r.normal(0, 1, s).astype(np.float16),
        "F32": lambda r, s: r.normal(0, 1, s).astype(np.float32)}
VECTORES = [["input_layernorm.weight", "post_attention_layernorm.weight", *("gdn." + v for v in ("conv1d.weight", "A_neg_exp", "dt_bias", "norm.weight"))],
            ["input_layernorm.weight", "post_attention_layernorm.weight", "attn.q_norm.layernorm.weight", "attn.k_norm.layernorm.weight"]]


def formas(capas, raiz="model.language_model.", cabeza=True, medidas=MEDIDAS):
    """Los nombres y las formas de un Qwen3.5, con algunos tensores que no son del modelo de texto."""
    dim, ff, voc, nk, nv, dk, dv, nh, hkv, dh = medidas
    vv, kk = nv * dv, nk * dk
    ts = {"model.visual.patch_embed.proj.weight": (4, 3), "mtp.layers.0.mlp.up_proj.weight": (ff, dim), raiz + "embed_tokens.weight": (voc, dim), raiz + "norm.weight": (dim,)}
    if cabeza:
        ts["lm_head.weight"] = voc, dim
    for i, c in enumerate(capas):
        p = f"{raiz}layers.{i}."
        ts |= {p + n + "_layernorm.weight": (dim,) for n in ("input", "post_attention")}
        ts |= {p + "mlp.down_proj.weight": (dim, ff), p + "mlp.gate_proj.weight": (ff, dim), p + "mlp.up_proj.weight": (ff, dim)}
        if c == "d":
            p += "linear_attn."
            ts |= {p + "A_log": (nv,), p + "dt_bias": (nv,), p + "norm.weight": (dv,), p + "conv1d.weight": (2 * kk + vv, 1, 4), p + "in_proj_qkv.weight": (2 * kk + vv, dim),
                   p + "in_proj_z.weight": (vv, dim), p + "in_proj_b.weight": (nv, dim), p + "in_proj_a.weight": (nv, dim), p + "out_proj.weight": (dim, vv)}
        else:
            p += "self_attn."
            ts |= {p + "q_proj.weight": (2 * nh * dh, dim), p + "k_proj.weight": (hkv * dh, dim), p + "v_proj.weight": (hkv * dh, dim), p + "o_proj.weight": (dim, nh * dh),
                   p + "q_norm.weight": (dh,), p + "k_norm.weight": (dh,)}
    return dict(sorted(ts.items()))  # El orden en que los guarda transformers.


def modelo(capas="ddad", tipo="BF16", raiz="model.language_model.", cabeza=True, chicos=None):
    """Los tensores de uno diminuto, al azar: las matrices en `tipo` y lo demás en `chicos`."""
    r = np.random.default_rng(SEMILLA)
    ts = {n: CREA[tipo if len(s) == 2 else chicos or tipo](r, s) for n, s in formas(capas, raiz, cabeza).items()}
    for n in ts:
        if n.endswith("A_log"):  # Que quepa su exponencial.
            ts[n] = {"BF16": lambda v: (v.view(np.uint32) >> 16).astype(np.uint16), "F16": np.float16, "F32": np.float32}[chicos or tipo](r.uniform(-3, 3, NV).astype(np.float32))
    return ts


def configura(capas, medidas=MEDIDAS):
    cfg, tipos = np.zeros(32 + 16 * len(capas), np.uint64), np.zeros(256, np.uint64)
    cfg[:10] = len(capas), medidas[0], 1, *medidas[3:]
    tipos[:len(capas)] = [c == "a" for c in capas]
    return cfg, tipos


def guarda(d, ts, trozos=1, relleno=8, indice=None):
    """Escribe los tensores en `trozos` ficheros. `relleno`: a cuánto se redondea la cabecera."""
    nombres, de = list(ts), {}
    for t in range(trozos):
        f = "model.safetensors" if trozos == 1 and not indice else f"model.safetensors-{t + 1:05}-of-{trozos:05}.safetensors"
        suyos = {n: ts[n] for n in nombres[t * len(ts) // trozos:(t + 1) * len(ts) // trozos]}
        de |= dict.fromkeys(suyos, f)
        with open(os.path.join(d, f), "wb") as s:
            s.write(bytes_de(suyos, relleno))
    if trozos > 1 or indice:
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as s:
            json.dump({"metadata": {"total_size": 1}, "weight_map": de} if not isinstance(indice, dict) else indice, s)


def bytes_de(ts, relleno=8, meta={"format": "pt", "raro": "ñ \" \\ {}"}, **cambia):
    cab, de = {"__metadata__": meta} if meta else {}, 0
    tipos = {np.uint16: "BF16", np.float16: "F16", np.float32: "F32", np.int8: "I8", np.float64: "F64"}
    for n, v in ts.items():
        cab[n] = {"dtype": tipos[v.dtype.type], "shape": list(v.shape), "data_offsets": [de, de + v.nbytes]} | cambia.get(n, {})
        de += v.nbytes
    h = json.dumps(cab, separators=(",", ":"), ensure_ascii=False).encode()  # Como la biblioteca de Hugging Face.
    h += b" " * (-len(h) % relleno)
    return struct.pack("<Q", len(h)) + h + b"".join(v.tobytes() for v in ts.values())


def ficheros(d, sitio=1 << 21):
    nom, f = np.zeros(sitio, np.uint8), np.full(8 + 4 * 1024, 7, np.uint64)
    return int(lib.st_ficheros(*a(nombre(d)), *a(nom), *a(f))), nom, f


def indice(x, f):
    j, g = np.zeros(int(f[3]) + 4, np.uint64), np.full(int(lib.st_sitio(*a(f))), 7, np.uint64)
    return int(lib.st_lee(*a(x), *a(f), *a(j), *a(g))), g


def abre(d):
    """La memoria con los ficheros de `d`, su índice y los nombres de cada uno."""
    que, nom, f = ficheros(d)
    assert que == 0, que
    rutas = [bytes(nom[int(p):int(p + l)]).decode() for p, l in f[8:8 + 4 * int(f[0])].reshape(-1, 4)[:, :2]]
    if f[2] == 1:
        x = np.memmap(rutas[0], np.uint8, "r")
        assert x.size == f[1]
    else:
        x = np.zeros(int(f[1]) + 64, np.uint8)
        x = x[-x.ctypes.data % 64:][:int(f[1])]
        assert lib.st_carga(*a(nom), *a(f), *a(x)) == 0
    que, g = indice(x, f)
    assert que == 0, que
    return x, f, g, rutas


def tablas(x, g, cfg, tipos):
    mt = np.full(16 * (2 + 4 * int(cfg[0])), 7, np.uint32)
    if que := int(lib.gu_pesos(*a(x), *a(g), *a(cfg), *a(tipos), *a(mt))):
        return que, None, None
    pv = np.full(int(lib.gu_vectores_miden(*a(cfg), *a(tipos))) + 1, 7, np.float32)
    que = int(lib.gu_vectores(*a(x), *a(g), *a(cfg), *a(tipos), *a(pv)))
    assert pv[-1] == 7  # Lo justo.
    return que, mt.reshape(-1, 16), pv


def compara(t, x, g, cfg, tipos, f, donde):
    """Las tablas frente a `f`, la fuente en Python. `donde(vista)`: en qué byte de x está."""
    que, mt, pv = tablas(x, g, cfg, tipos)
    t.assertEqual(que, 0)
    nl = int(cfg[0])
    quiere = {14: ["embed_tokens"], 15: ["lm_head"]}
    for i in range(nl):
        p = f"layers.{i}."
        ns = [["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"], *([["attn." + n for n in ("q_proj", "k_proj", "v_proj")], ["attn.o_proj"]] if tipos[i] else
                                                                      [["gdn.in_proj_" + n for n in ("qkv", "z", "b", "a")], ["gdn.out_proj"]])]
        quiere |= {32 + 16 * i + 4 + k: [p + n for n in m] for k, m in enumerate(ns)}
    t.assertEqual(sorted(int(cfg[k]) for k in quiere), list(range(len(mt))))
    for k, ns in quiere.items():
        m = mt[int(cfg[k])].tolist()
        partes = []  # Aquí no se juntan los que están en ficheros distintos, aunque queden seguidos.
        for v in map(f.matriz, ns):
            tipo, datos = (v.tipo, v.datos) if isinstance(v, cuantiza.Bloques) else ("BF16", v)
            partes.append([tipo, donde(datos), v.shape[0], datos.nbytes])
            if len(partes) > 1 and partes[-2][0] == tipo and partes[-2][1] + partes[-2][3] == partes[-1][1]:
                b = partes.pop()
                partes[-1][2:] = partes[-1][2] + b[2], partes[-1][3] + b[3]
        t.assertEqual(m[0], len(partes), ns)
        t.assertEqual(m[1:m[0] + 2], np.cumsum([0, *(p[2] for p in partes)]).tolist(), ns)
        for q, p in enumerate(partes):
            t.assertEqual((pesos.GGML_TYPES[m[6 + q] & 255][0], m[6 + q] >> 8 << 32 | m[10 + q]), (p[0], p[1]), ns)
    t.assertEqual((int(cfg[2]), int(cfg[13])), (f.matriz("layers.0.mlp.down_proj").shape[1], f.matriz("embed_tokens").shape[0]))
    suyos = [(16, f"layers.{nl - 1}.final_norm_layernorm.weight")] + [
        (32 + 16 * i + k, f"layers.{i}.{n}") for i in range(nl) for k, n in zip((2, 3, 8, 9, 10, 11), VECTORES[int(tipos[i])])]
    vistos = np.zeros(len(pv) - 1, bool)
    for k, n in suyos:
        v, de = f.vector(n), int(cfg[k])
        v = v.T.reshape(-1) if n.endswith("conv1d.weight") else v  # El paso la lee por coeficientes, como `Qwen35.lee`, y no por canales.
        t.assertEqual(de % 64, 0)
        t.assertFalse(vistos[de:de + len(v)].any())
        vistos[de:de + len(v)] = True
        # La exponencial de numpy, en f32, puede quedarse a un bit de la exacta.
        np.testing.assert_array_max_ulp(pv[de:de + len(v)], v, 1 if n.endswith("A_neg_exp") else 0)
        np.testing.assert_array_equal(np.signbit(pv[de:de + len(v)]), np.signbit(v))
    t.assertFalse(pv[:-1][~vistos].any())


class Indice(unittest.TestCase):
    def prueba(self, ts, **k):
        with tempfile.TemporaryDirectory() as d:
            guarda(d, ts, **k)
            x, f, g, rutas = abre(d)
            ref = pesos.Checkpoint(d)
            self.assertEqual(sorted(rutas), sorted(ref.ficheros()))
            self.assertEqual((int(g[0]), int(g[1])), (0, len(ref.names())))
            sitio = {r: int(de) for r, de in zip(rutas, f[11::4])}
            for n in ref.names():
                i = int(lib.gu_tensor(*a(x), *a(g), *a(nombre(n))))
                self.assertNotEqual(i, 0, n)
                desde, hasta = ref._st(n).tramo(n)
                s, t = ref.shape(n), {"F32": 0, "F16": 1, "BF16": 30}.get(ref.dtype(n), 255)
                self.assertEqual(g[i + 2:i + 7].tolist(), [t, desde + sitio[ref._st(n).path], hasta - desde if t != 255 else 0, s[-1] if s else 1, int(np.prod(s[:-1]))], n)
                self.assertEqual(x[int(g[i + 3]):][:hasta - desde].tobytes(), ref.tensor(n).tobytes(), n)
            return f

    def test_uno_y_varios(self):
        ts = modelo()
        self.assertEqual(self.prueba(ts)[:3].tolist()[0::2], [1, 1])
        self.assertEqual(int(self.prueba(ts, indice=True)[2]), 1)  # Como publica Qwen el de 0,8B: uno solo, con índice.
        for trozos in (2, 3, 7, len(ts)):
            f = self.prueba(ts, trozos=trozos)
            self.assertEqual((int(f[0]), int(f[2])), (trozos, 0))

    def test_sin_alinear(self):
        ts = modelo("da")
        for sobra in range(1, 5):
            f = self.prueba(ts | {"x" * sobra: np.zeros(1, np.int8)}, relleno=1)
            datos = 8 + int(f[3])
            self.assertEqual(int(f[2]), datos % 4 == 0)
            self.assertEqual((int(f[11]) + datos) % (4 if f[2] else 64), 0)

    def test_formas_y_formatos(self):
        self.prueba({"a": np.zeros((), np.float32), "b": np.zeros((2, 3, 4), np.float16), "c": np.zeros((0, 5), np.float32), "d": np.ones((3, 5), np.float64),
                     "vacio": np.zeros((4, 0), np.uint16), "ñ": np.ones(7, np.int8), "e": np.ones((1, 2, 3, 4, 5), np.uint16)})

    def test_faltan_ficheros(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ficheros(d)[0], 1)
            guarda(d, modelo(), trozos=3)
            os.remove(os.path.join(d, "model.safetensors-00002-of-00003.safetensors"))
            que, _, f = ficheros(d)
            self.assertEqual((que, int(f[0])), (0, 2))  # Falta un trozo: lo que hay se lee, y `gu_pesos` dirá si basta.
            x, _, g, _ = abre(d)
            self.assertEqual(tablas(x, g, *configura("ddad"))[0], 5)
            for f in os.listdir(d):
                if f.endswith("safetensors"):
                    os.remove(os.path.join(d, f))
            self.assertEqual(ficheros(d)[0], 1)

    def test_indice_malo(self):
        for m in ({"a": "../model.safetensors"}, {"a": "sub/model.safetensors"}, {"a": 3}, {"a": ""}, {"a": "x" * 2000}, {"a": "a\0b"}, [1, 2], "x", None):
            with tempfile.TemporaryDirectory() as d:
                guarda(d, modelo("da"), indice={"weight_map": m} if m is not None else {"otro": 1})
                self.assertEqual(ficheros(d)[0], 3, m)
        with tempfile.TemporaryDirectory() as d:
            guarda(d, modelo("da"), indice={"weight_map": {str(i): f"f{i}" for i in range(1025)}})
            self.assertEqual(ficheros(d)[0], 3)
            self.assertEqual(ficheros(d, 5000)[0], 3)  # Sin sitio para las rutas.


class Tablas(unittest.TestCase):
    def test_claves_ultima_capa(self):
        """La vista KV empieza en K incluso cuando Q y K son contiguas. La proyección completa mantiene sus fusiones."""
        capas = "da"
        ultima = len(capas) - 1
        for orden, completos, kv in (("qkvo", 1, 1), ("qkov", 2, 2), ("qokv", 2, 1), ("vkqo", 3, 2)):
            with self.subTest(orden=orden), tempfile.TemporaryDirectory() as d:
                ts = modelo(capas)
                nombres = {c: f"model.language_model.layers.{ultima}.self_attn.{c}_proj.weight" for c in orden}
                for n in nombres.values():
                    ts[n] = ts.pop(n)
                guarda(d, ts)
                x, _, g, _ = abre(d)
                cfg, tipos = configura(capas)
                mt = np.full((3 + 4 * len(capas), 16), 0xffffffff, np.uint32)
                self.assertEqual(lib.gu_pesos(*a(x), *a(g), *a(cfg), *a(tipos), *a(mt)), 0)
                self.assertEqual(mt[cfg[32 + 16 * ultima + 6], 0], completos)
                ficha = mt[-1]
                filas = HKV * DH
                self.assertEqual(ficha[:kv + 2].tolist(), [1, 0, 2 * filas] if kv == 1 else [2, 0, filas, 2 * filas])
                for i, c in enumerate("kv"[:kv]):
                    j = int(lib.gu_tensor(*a(x), *a(g), *a(nombre(nombres[c]))))
                    self.assertNotEqual(j, 0)
                    tipo = int(ficha[6 + i])
                    self.assertEqual((tipo & 255, (tipo >> 8 << 32) | int(ficha[10 + i])), (g[j + 2], g[j + 3]))

    def prueba(self, capas="ddad", trozos=1, relleno=8, **k):
        with tempfile.TemporaryDirectory() as d:
            guarda(d, modelo(capas, **k), trozos, relleno)
            with open(os.path.join(d, "config.json"), "w") as s:
                s.write("{}")
            x, f, g, rutas = abre(d)
            ref = fuente.DeSafetensors(d)
            for r in ref.c.ficheros():
                ref.c._st(next(n for n, p in ref.c._where.items() if r.endswith(p)))
            zonas = [(st.direccion, st.bytes, int(f[11 + 4 * rutas.index(st.path)])) for st in ref.c._files.values()]

            def donde(v):
                p = v.ctypes.data
                return next(p - m + de for m, n, de in zonas if m <= p < m + n)
            compara(self, x, g, *configura(capas), ref, donde)

    def test_formatos(self):
        for tipo in CREA:
            for chicos in (None, *CREA):
                self.prueba(tipo=tipo, chicos=chicos)

    def test_nombres(self):
        for raiz in ("model.", "model.language_model.", "language_model.model."):
            for cabeza in (True, False):
                self.prueba("da", raiz=raiz, cabeza=cabeza)

    def test_ficheros_y_capas(self):
        for capas, trozos, relleno in (("dddadddadddaa", 1, 8), ("dddadddadddaa", 4, 8), ("da", 1, 1), ("da", 30, 1), ("a" * 101 + "d", 2, 8)):
            self.prueba(capas, trozos, relleno)

    def test_no_vale(self):
        bien, p = modelo("da"), "model.language_model."
        ajena = np.zeros((FF, DIM), np.int8)
        for cambia, quita in (({}, "embed_tokens.weight"), ({}, "layers.0.mlp.up_proj.weight"), ({"layers.1.mlp.up_proj.weight": ajena}, ""), ({"norm.weight": ajena[0]}, ""),
                              ({"layers.0.mlp.gate_proj.weight": bien[p + "layers.0.mlp.gate_proj.weight"][:-1]}, ""), ({}, "norm.weight"),
                              ({"layers.1.self_attn.q_norm.weight": bien[p + "layers.1.self_attn.q_norm.weight"][:-1]}, ""), ({}, "layers.0.linear_attn.A_log")):
            ts = {n: v for n, v in bien.items() if n != p + quita} | {p + n: v for n, v in cambia.items()}
            with tempfile.TemporaryDirectory() as d:
                guarda(d, ts)
                x, _, g, _ = abre(d)
                self.assertEqual(tablas(x, g, *configura("da"))[0], 5, (list(cambia), quita))


class Estropeado(unittest.TestCase):
    """Con lo que sea, ni se lee fuera del fichero ni el índice dice nada de fuera."""

    @classmethod
    def setUpClass(cls):
        cls.b = bytes_de(modelo("da"))
        cls.sitio = Pegado(len(cls.b) + 72)

    def prueba(self, b):
        """Lo que hace el servidor, con los bytes ya en memoria y justo delante de una página que no se puede leer."""
        cab = int.from_bytes(b[:8], "little")
        with open(self.ruta, "wb") as s:
            s.write(b)
        que, _, f = ficheros(self.d)
        if que:
            return que
        x = self.sitio.pon(bytes(int(f[11])) + b + bytes(0 if f[2] else 8))
        self.assertEqual((int(f[1]), int(f[3])), (x.size, cab))
        que, g = indice(x, f)
        if que == 0:
            for p, l, _, de, n, *_ in g[8:8 + 8 * int(g[1])].reshape(-1, 8).tolist():
                assert p + l <= x.size and de + n <= x.size
            tablas(x, g, *configura("da"))
        return que

    def run(self, r=None):
        with tempfile.TemporaryDirectory() as self.d:
            self.ruta = os.path.join(self.d, "model.safetensors")
            return super().run(r)

    def test_cortado(self):
        self.assertEqual(self.prueba(self.b), 0)
        n = len(self.b)
        for k in [*range(0, 200), *range(200, n, max(1, n // 1000)), n - 1]:
            self.assertEqual(self.prueba(self.b[:k]), 3, k)

    def test_cabeceras(self):
        def con(h, datos=64):
            return self.prueba(struct.pack("<Q", len(h)) + h + bytes(datos))
        t = '"a":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}'
        self.assertEqual(con(f"{{{t}}}".encode()), 0)
        self.assertEqual(con(b"{}"), 0)
        self.assertEqual(con(f"{{{t}}}   ".encode()), 0)
        for h in ("", "[]", "3", "{", f"{{{t},}}", f"{{{t}}}\0", '{"a":3}', '{"a":{}}', '{"a":[]}'):
            self.assertEqual(con(h.encode()), 3, h)
        for de, con_ in (('"F32"', "3"), ("[4,4]", "4"), ("[4,4]", "[4,5]"), ("[4,4]", "[-4,-4]"), ("[4,4]", "[4.0,4]"), ("[4,4]", "[4294967296,4294967296]"),
                         ("[4,4]", "[" + "1," * 20 + "16]"), ("[0,64]", "[0]"), ("[0,64]", "[0,64,64]"), ("[0,64]", "[64,0]"), ("[0,64]", "[4,68]"),
                         ("[0,64]", "[18446744073709551552,0]"), ("[0,64]", "[-64,0]"), ("[0,64]", '"x"'), ('"dtype"', '"tipo"')):
            self.assertIn(de, t)
            self.assertEqual(con(f"{{{t.replace(de, con_)}}}".encode()), 3, con_)

    def test_bytes_cambiados(self):
        r, fin, casos, valen = random.Random(SEMILLA), time.time() + SEGUNDOS, 0, 0
        cab = 8 + int.from_bytes(self.b[:8], "little")
        while time.time() < fin:
            b = bytearray(self.b)
            for _ in range(r.choice((1, 1, 2, 8))):
                p = r.randrange(8) if r.random() < 0.05 else r.randrange(8, cab)
                b[p] = r.choice(b'0123456789,:"[]{}\\ -.e\0\xff') if r.random() < 0.8 else r.randrange(256)
            valen += self.prueba(bytes(b)) == 0
            casos += 1
        print(f"  {casos} ficheros estropeados, {valen} aún legibles", file=sys.stderr)


@unittest.skipUnless(os.path.exists(MODELO), f"no está {MODELO}")
class ModeloGGUF(unittest.TestCase):
    """Las mismas tablas, desde un GGUF de verdad."""

    def test_entero(self):
        x = np.memmap(MODELO, np.uint8, "r")
        que, g = test_gguf.lee(x)
        self.assertEqual(que, 0)
        cfg, r, tipos = np.zeros(32 + 16 * 64, np.uint64), np.zeros(4), np.zeros(256, np.uint64)
        self.assertEqual(lib.gu_config(*a(x), *a(g), *a(cfg), *a(r), *a(tipos)), 0)
        ref = fuente.DeGGUF(MODELO)
        t = ref.g.tensors["token_embd.weight"]
        base = ref.g.tensor("token_embd.weight").ctypes.data - ref.g._data - t.offset
        compara(self, x, g, cfg, tipos, ref, lambda v: v.ctypes.data - base)


@unittest.skipUnless(HF, "sin HF")
class ModeloHF(unittest.TestCase):
    def test_entero(self):
        with open(os.path.join(HF, "config.json")) as s:
            c = json.load(s)["text_config"]
        t0 = time.perf_counter()
        que, _, f = ficheros(HF)
        self.assertEqual(que, 0)
        t1 = time.perf_counter()
        x, f, g, rutas = abre(HF)
        cfg, tipos = np.zeros(32 + 16 * 256, np.uint64), np.zeros(256, np.uint64)
        nl = c["num_hidden_layers"]
        cfg[:10] = [nl, c["hidden_size"], 1, *(c[k] for k in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                                                                "num_attention_heads", "num_key_value_heads", "head_dim"))]
        tipos[:nl] = [k == "full_attention" for k in c["layer_types"]]
        t2 = time.perf_counter()
        indice(x, f)
        t3 = time.perf_counter()
        self.assertEqual(tablas(x, g, cfg, tipos)[0], 0)
        t4 = time.perf_counter()
        print(f"  ficheros {1e3 * (t1 - t0):.2f} ms, índice {1e3 * (t3 - t2):.2f} ms, tablas y vectores {1e3 * (t4 - t3):.2f} ms", file=sys.stderr)
        ref = fuente.DeSafetensors(HF)
        ref.matriz("embed_tokens")
        sitio = [(st.direccion, st.bytes, int(f[11 + 4 * rutas.index(st.path)])) for st in ref.c._files.values()]
        compara(self, x, g, cfg, tipos, ref, lambda v: next(v.ctypes.data - m + de for m, n, de in sitio if m <= v.ctypes.data < m + n))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *(["-v"] if len(sys.argv) == 1 else sys.argv[1:])])
