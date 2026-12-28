"""El servidor sin Python (lib/llm/servidor.osir) contesta lo mismo que sirve.py, con un Qwen3.5 diminuto de pesos al azar.

    python3 engine/test_servidor.py                # OSIRC: el compilador; LOTE: la biblioteca de lote_gpu.py; SERVIDOR: el ejecutable, si ya está hecho
    MODELO=~/modelos/qwen35-08b-osir ...           # de ahí sale la plantilla de chat; sin ella, solo /v1/completions
    SIN_GPU=1 ...                                  # los dos por la CPU, con build/libllm_gemv y build/libllm_decode para la referencia
    OSIR_PRUEBAS_CORTAS=1 ESPERA=600 ...           # segundos por petición; con el driver de CUDA simulado, compilar cada kernel cuesta

La referencia lee el texto con build/libllm_texto (`engine/texto.py --construye`) y, si no está, con `transformers` y http.server. Tienen que contestar lo mismo de las dos formas.

Los dos van en procesos aparte y con OSIR_GPU_PERCENT=0: fuera de los lotes, el reparto entre CPU y GPU cambia los bits de una llamada a otra.
"""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
import unittest.mock
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bloque_gpu import FORMA_BLOQUE
import calculadora
import cuantiza
import edicion
import fuente
import gguf_modelo
import mma_gpu
import parche
import preparado
import programa
import qwen35
import test_especula
import test_gguf as tg
import test_safetensors as ts
import texto
from pesos import Checkpoint, escribe_safetensors
from test_preparado import qwen
from test_texto import GLIMMER15, QWEN35, entrena, escribe

EXT = ".dylib" if sys.platform == "darwin" else ".so"
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOTE = os.path.abspath(os.environ.get("LOTE", f"build/libllm_lote{EXT}"))
OSIRC = os.environ.get("OSIRC", os.path.join(RAIZ, "target", "debug", "osirc"))
PLANTILLA = os.path.join(os.path.expanduser(os.environ.get("MODELO", "~/modelos/qwen35-08b-osir")), "chat_template.jinja")
HAY_CHAT = os.path.exists(PLANTILLA)
PLANTILLA_GLIMMER = os.path.join(os.path.expanduser(os.environ.get("GLIMMER", "~/modelos/glimmer15-tokenizador")), "chat_template.jinja")
HAY = os.path.exists(LOTE) and (os.path.exists(OSIRC) or "SERVIDOR" in os.environ)
CONTEXTO, PARALELO = 512, 4
SIN_GPU, ESPERA = bool(int(os.environ.get("SIN_GPU", "0"))), int(os.environ.get("ESPERA", "60"))
CORTAS = bool(os.environ.get("OSIR_PRUEBAS_CORTAS"))  # Menos tokens, para el driver de CUDA simulado: a cada uno le cuesta cerca de un segundo.
CON_QUE = [] if SIN_GPU else ["--gpu", "--lote", LOTE]
ENV = dict(os.environ, OSIR_GPU_PERCENT="0", OSIR_AUTOMATICO="0", PYTHONDONTWRITEBYTECODE="1")


def compila(d):
    """El ejecutable, con los mismos ficheros con que lo instala engine/osir.json."""
    return os.path.abspath(os.environ["SERVIDOR"]) if "SERVIDOR" in os.environ else programa.construye("osir-llm", os.path.join(d, "osir-llm"), OSIRC)


def junta(t):
    """Una respuesta en streaming, sin mirar cómo se ha partido: si la red va con retraso, varios tokens salen en un trozo."""
    texto, resto = "", []
    for x in t.split("\n\n"):
        if x.startswith("data: {"):
            d = json.loads(x[6:])
            for c in d.get("choices", ()):
                donde = c["delta"] if "delta" in c else c
                for k in ("content", "text"):
                    texto += donde.pop(k, None) or ""
            x = json.dumps(d)
        if x and (not resto or resto[-1] != x):
            resto.append(x)
    return "\n".join([texto, *resto])


class Servidor:
    """Uno de los dos, en su proceso y en un puerto libre, que dice al arrancar."""

    def __init__(self, orden, **mas):
        self.p = subprocess.Popen(orden, stderr=subprocess.PIPE, env=ENV | mas, text=True)
        self.dicho = []
        for linea in self.p.stderr:
            self.dicho.append(linea)
            if m := re.search(r"http://127\.0\.0\.1:(\d+)", linea):
                self.puerto = int(m.group(1))
                break
        else:
            raise AssertionError(f"no arranca (código {self.p.wait()}): {''.join(self.dicho)}")
        threading.Thread(target=lambda: self.dicho.extend(self.p.stderr), daemon=True).start()

    def pide(self, ruta, d=None, crudo=None):
        c = http.client.HTTPConnection("127.0.0.1", self.puerto, timeout=ESPERA)
        cuerpo = crudo if crudo is not None else None if d is None else json.dumps(d)
        c.request("GET" if cuerpo is None else "POST", ruta, cuerpo, {"Content-Type": "application/json"})
        r = c.getresponse()
        t = r.read().decode("utf-8")
        c.close()
        t = re.sub(r'"created": \d+', '"created": 0', re.sub(r"cmpl-[0-9a-f]+", "cmpl-X", t))
        return r.status, junta(t) if t.startswith("data: ") else t

    def cierra(self):
        self.p.send_signal(signal.SIGTERM)
        self.p.wait(20)
        self.p.stderr.close()


def _modelo(d):
    qwen(d, V=448)
    escribe(entrena(QWEN35, True, 400), d)
    with open(os.path.join(d, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": [401, 402]}, f)
    if HAY_CHAT:
        shutil.copy(PLANTILLA, d)


def _gguf(ruta, plantilla, cambia=None, cabezas=2, guarda=None, normas=1.0, sueltas=None, salida=1.0):
    """Un Qwen3.5 pequeño en un GGUF, con las matrices repartidas entre todos los formatos que se saben ejecutar. `cabezas`, las de la DeltaNet; a `guarda` van los números
    de cada matriz; `normas`, por cuánto van los pesos de las normas de cada capa: con 1, el residual llega a millones; `sueltas`, las de las capas
    que solo miran su token, y `salida`, la de antes de los logits: cuanto menor, más parecidas las probabilidades y más se nota al elegir cualquier cambio."""
    _, tokens, tipos, pares = tg.entrenado()
    D, FF, NK, DK, VV, H, HKV, DH, V, capas = 256, 512, cabezas, 256 // cabezas, 256, 2, 1, 128, len(tokens), "ddda"
    meta, _ = tg.qwen(tokens, tipos, pares, capas, embedding_length=D, feed_forward_length=FF, **{
        "ssm.group_count": NK, "ssm.time_step_rank": NK, "ssm.state_size": DK, "ssm.inner_size": VV, "attention.head_count": H, "attention.head_count_kv": HKV,
        "attention.key_length": DH, "rope.dimension_count": 32})
    if plantilla:
        meta = [m if m[0] != "tokenizer.chat_template" else (*m[:2], plantilla) for m in meta]
    p, r, ts = tg.Productos(), np.random.default_rng(6), []
    p.r = r

    def mat(nombre, n, k, formato):
        b, w = p.bloques(formato, n, k)
        if guarda is not None:
            guarda[nombre] = w
        ts.append((nombre + ".weight", (k, n), p.FORMATOS[formato][0], b))

    def vec(nombre, *forma, media=1.0, por=1.0):
        ts.append((nombre, forma[::-1], 0, (por * (media + 0.1 * r.standard_normal(forma))).astype(np.float32).tobytes()))
    mat("token_embd", V, D, "Q6_K")
    vec("output_norm.weight", D, por=salida)
    for i, capa in enumerate(capas):
        b = f"blk.{i}."
        vec(b + "attn_norm.weight", D, por=normas)
        vec(b + "post_attention_norm.weight", D, por=normas if sueltas is None else sueltas)
        for n, o, k, q in (("ffn_gate", FF, D, "Q4_K"), ("ffn_up", FF, D, ("Q4_K", "Q5_K", "BF16", "Q4_K")[i]), ("ffn_down", D, FF, ("Q6_K", "F16", "Q5_K", "Q4_K")[i])):
            mat(b + n, o, k, q)
        if capa == "a":
            for n, o, k, q in (("attn_q", 2 * H * DH, D, "Q4_K"), ("attn_k", HKV * DH, D, "Q4_K"), ("attn_v", HKV * DH, D, "Q6_K"), ("attn_output", D, H * DH, "Q8_0")):
                mat(b + n, o, k, q)
            vec(b + "attn_q_norm.weight", DH)
            vec(b + "attn_k_norm.weight", DH)
        else:
            for n, o, k, q in (("attn_qkv", 2 * NK * DK + VV, D, "Q4_K"), ("attn_gate", VV, D, "Q4_K"), ("ssm_beta", NK, D, "Q8_0"), ("ssm_alpha", NK, D, ("F32", "BF16", "Q8_0")[i]),
                               ("ssm_out", D, VV, "Q4_K")):
                mat(b + n, o, k, q)
            vec(b + "ssm_conv1d.weight", 2 * NK * DK + VV, 4, media=0.2)
            vec(b + "ssm_a", NK, media=-1.0)
            vec(b + "ssm_dt.bias", NK, media=0.0)
            vec(b + "ssm_norm.weight", VV // NK)
    with open(ruta, "wb") as f:
        f.write(tg.escribe(meta, [(*t[:3], cambia(t[0], t[3])) for t in ts] if cambia else ts))


def comparan(t, servidores, casos, hilos=1, cambia=lambda t: t):
    """Las mismas respuestas en los dos. Devuelve las del segundo."""
    salen = []
    for s in servidores:
        with ThreadPoolExecutor(hilos) as ex:
            salen.append(list(ex.map(lambda c, s=s: s.pide(*c), casos)))
    for c, (ea, a), (eb, b) in zip(casos, *salen):
        t.assertEqual((ea, cambia(a)), (eb, cambia(b)), c)
    return salen[1]


SIN_COMPARTIDOS = lambda t: re.sub(r'(, )?"prompt_tokens_details": \{[^}]*\}', "", t)  # noqa: E731


def tensores(x):
    """De un fichero de pesos preparado (lib/llm/pesos.osir): los bytes de cada zona de matrices y sus fichas, y cada vector. Entre dos vectores puede
    haber relleno."""
    p = x.view(np.uint64)
    nz, nt = int(p[10]), int(p[11])
    zonas = [tuple(int(v) for v in p[16 + 8 * z:19 + 8 * z]) for z in range(nz)]
    fichas = p[16 + 8 * nz:][:8 * nt].reshape(-1, 8).astype(np.int64)
    nombres = 8 * (16 + 8 * (nz + nt))
    matrices, vectores = [], {}
    for clase, zona, de, a, b, donde, largo, c in fichas:
        n = bytes(x[nombres + donde:nombres + donde + largo]).decode()
        if clase == 4:
            forma = [int(v) for v in (a, b, c) if v]
            vectores[n] = x[zonas[zona][0] + 4 * de:][:4 * int(np.prod(forma))].view(np.float32).reshape(forma)
        else:
            matrices.append((n, clase, zona, de, a, b, c))
    ultima = max(m[2] for m in matrices) + 4  # Una matriz de 4 bits ocupa cuatro zonas: códigos, escalas y dos formas de los ceros.
    return ([x[de:de + n].tobytes() for de, n, _ in zonas[:ultima]], matrices), vectores


def _suma(p):
    """`pe_tramo` de pesos.osir, desde 0."""
    r = 0
    for i, v in enumerate(p.tolist()):
        m = v ^ (i * 11400714785074694791 % 2**64)
        r = (r + (m & 0xffffffff) * (m >> 32) + v) % 2**64
    return r


def _tiempos(ruta, copia, lee):
    """Cambia en un prefijo guardado lo que cuesta partir de la copia y leer: con un modelo diminuto sale cada vez una cosa. En los dos formatos."""
    if zipfile.is_zipfile(ruta):
        with np.load(ruta) as z:
            d = dict(z)
        with open(ruta, "wb") as f:
            np.savez(f, **d | {"tiempos": np.array([copia, lee], np.float64)})
    else:
        p = np.memmap(ruta, np.uint64, "r+", shape=(9,))
        assert p[8] == _suma(p[:8])
        p[6], p[7] = copia, lee
        p[8] = _suma(p[:8])
        p.flush()


class _Prefijo:
    """Lo que se pide al arrancar: `--prefijo`, `--precalcula` y una pregunta suelta. `orden_py` y `orden`, cómo se lanza cada uno sin nada de esto; `medidas`, las que llevan los dos."""

    @classmethod
    def lanzan(cls, orden_py, orden, medidas, **entorno):
        orden = [*orden, "--cpu"] if SIN_GPU else orden
        cls.orden_py, cls.orden, cls.medidas, cls.entorno = orden_py, orden, medidas, entorno
        cls.py = Servidor([*orden_py, *medidas], **entorno)
        cls.addClassCleanup(cls.py.cierra)
        cls.osir = Servidor([*orden, *medidas], **entorno)
        cls.addClassCleanup(cls.osir.cierra)

    def lanza_uno(self, orden, *mas):
        return subprocess.run([*orden, *self.medidas, *mas], env=ENV | self.entorno, capture_output=True, text=True, timeout=2*ESPERA)

    def test_prefijo(self):
        r = np.random.default_rng(21)
        dos = [[int(t) for t in r.integers(0, 390, n)] for n in (137, 60)]
        with tempfile.TemporaryDirectory() as t:
            ficheros = []
            for i, ids in enumerate(dos):
                ficheros.append([os.path.join(t, f"{quien}{i}.json") for quien in ("py", "osir")])
                for f in ficheros[-1]:
                    with open(f, "w") as x:
                        json.dump({"prompt": ids}, x)
            pide = lambda k: [x for f in ficheros for x in ("--prefijo", f[k])]  # noqa: E731
            sin = Servidor([*self.orden, *self.medidas, *pide(1)], **self.entorno)
            self.assertIn("no están", "".join(sin.dicho))
            self.assertEqual(sin.pide("/v1/completions", {"prompt": dos[0], "max_tokens": 2})[0], 200)
            sin.cierra()
            for k, orden in enumerate((self.orden_py, self.orden)):
                p = self.lanza_uno(orden, *pide(k), "--precalcula")
                self.assertEqual(p.returncode, 0, p.stderr)
                for f in ficheros:
                    _tiempos(f[k] + ".prefijo", 1, 2)
            casos = [("/v1/completions", {"prompt": ids[:n] + [int(x) for x in r.integers(0, 390, m)], "max_tokens": 9, "ignore_eos": True, "seed": 3, "temperature": temp})
                     for ids in dos for n, m, temp in ((len(ids), 1, 0), (len(ids), 30, 0), (len(ids), 7, 1.1), (len(ids) - 5, 9, 0), (len(ids), 0, 0))]
            van = []
            try:
                for k, orden in enumerate((self.orden_py, self.orden)):
                    van.append(Servidor([*orden, *self.medidas, *pide(k)], **self.entorno))
                for v, dice in zip(van, ("cargados y comprobados", "cargadas y comprobadas")):
                    self.assertEqual("".join(v.dicho).count(dice), 2, v.dicho)
                salen = comparan(self, van, casos)
                usan = [json.loads(x)["usage"]["prompt_tokens_details"]["cached_tokens"] for _, x in salen]
                self.assertEqual([usan[0], usan[5]], [len(ids) for ids in dos])
                comparan(self, van, casos * 2, 8, SIN_COMPARTIDOS)
                comparan(self, (self.osir, van[1]), casos, 1, SIN_COMPARTIDOS)  # Y las mismas que sin él.
            finally:
                for s in van:
                    s.cierra()
            self._no_vale(ficheros[1][1])

    def test_pregunta(self):
        """`osir-llm MODELO "pregunta"` escribe lo mismo que contesta el servidor, y lo que no vale se dice y sale con error."""
        def suelta(*mas):
            p = subprocess.run([*self.orden, *self.medidas, *mas], env=ENV | self.entorno, capture_output=True, timeout=2*ESPERA)
            return p.returncode, p.stdout.decode("utf-8"), p.stderr.decode("utf-8")
        for texto in ("La capital", "a \"b\"\n\\ñ 😀", "x" * 300):
            for mas, d in (([], {"max_tokens": 64}), (["--tokens", "17", "--temperatura", "1.3", "--semilla=5", "--top-p", "0.9", "--top-k", "30", "--presencia", "-0.5"],
                                                      {"max_tokens": 17, "temperature": 1.3, "seed": 5, "top_p": 0.9, "top_k": 30, "presence_penalty": -0.5})):
                cod, sale, dice = suelta(texto, "--crudo", *mas)
                self.assertEqual(cod, 0, dice)
                bien = json.loads(self.osir.pide("/v1/completions", {"prompt": texto, **d})[1])
                self.assertEqual(sale, bien["choices"][0]["text"] + "\n")
                self.assertIn(f"{bien['usage']['prompt_tokens']} tokens de entrada y {bien['usage']['completion_tokens']} de respuesta", dice)
                # Detrás de la pregunta no tiene por qué haber nada.
                self.assertEqual(suelta("--crudo", *mas, texto), (cod, sale, unittest.mock.ANY))
        for mas, dice in ((["--tokens", "0"], "max_tokens"), (["--tokens", "9999"], "max_tokens"), (["--temperatura", "-1"], "temperature"), (["--tokens", "x"], "Uso"),
                          (["--tokens", '1, "n": 2'], "Uso"), (["otra"], "Uso"), (["--semilla"], "Uso")):
            cod, sale, error = suelta("x", "--crudo", *mas)
            self.assertNotEqual(cod, 0, mas)
            self.assertEqual(sale, "")
            self.assertIn(dice, error)
        cod, sale, error = suelta("ñ" * 3000, "--crudo")
        self.assertNotEqual(cod, 0)
        self.assertIn("el contexto es de", error)
        chat = self.osir.pide("/v1/chat/completions", {"messages": [{"role": "user", "content": "¿Qué tal?"}], "max_tokens": 9})
        cod, sale, error = suelta("¿Qué tal?", "--tokens", "9")
        if chat[0] == 200:
            self.assertEqual((cod, sale), (0, json.loads(chat[1])["choices"][0]["message"]["content"] + "\n"))
            piensa = self.osir.pide("/v1/chat/completions", {"messages": [{"role": "user", "content": "¿Qué tal?"}], "max_tokens": 9, "chat_template_kwargs": {"enable_thinking": True}})
            self.assertEqual(suelta("¿Qué tal?", "--tokens", "9", "--piensa")[1], json.loads(piensa[1])["choices"][0]["message"]["content"] + "\n")
        else:
            self.assertNotEqual(cod, 0)
            self.assertIn("--crudo", error)

    def _no_vale(self, f):
        """Lo que no sirve no se usa: se dice, y se arranca sin ello."""
        ruta = f + ".prefijo"
        bueno = np.fromfile(ruta, np.uint8)

        def dice(*mas):
            s = Servidor([*self.orden, *self.medidas, "--prefijo", f, *mas], **self.entorno)
            self.assertEqual(s.pide("/health")[0], 200)
            s.cierra()
            return "".join(s.dicho)
        self.assertIn("cargadas", dice())
        for sitio in (3, 30, 600, bueno.size // 2, bueno.size - 1):  # La cabecera, los tokens, las cachés y el final.
            malo = bueno.copy()
            malo[sitio] ^= 1
            malo.tofile(ruta)
            self.assertIn("estropeado", dice(), sitio)
        bueno[:bueno.size // 2].tofile(ruta)
        self.assertIn("estropeado", dice())
        bueno.tofile(ruta)
        self.assertIn("han cambiado", dice("--contexto", str(CONTEXTO - 8)))
        _tiempos(ruta, 2, 1)
        self.assertIn("no se usa", dice())
        with open(f, "w") as x:
            json.dump({"prompt": "La capital de Francia es"}, x)
        self.assertIn("han cambiado", dice())
        # Se vuelve a calcular encima, y otra vez no hace falta.
        self.assertIn("calculadas y guardadas", self.lanza_uno(self.orden, "--prefijo", f, "--precalcula").stderr)
        self.assertIn("cargadas", self.lanza_uno(self.orden, "--prefijo", f, "--precalcula").stderr)
        for mal in ("{roto", "[1]", '{"messages": 3}', '{"prompt": [1]}', '{"prompt": [99999999, 1, 2]}'):
            with open(f, "w") as x:
                x.write(mal)
            p = self.lanza_uno(self.orden, "--prefijo", f)
            self.assertNotEqual(p.returncode, 0, mal)
            self.assertIn(f, p.stderr)
        for mas in (["--precalcula"], ["--prefijo", f] * 5, ["--prefijo", f + "no"]):
            self.assertNotEqual(self.lanza_uno(self.orden, *mas).returncode, 0, mas)


class _Peticiones(_Prefijo):
    """Lo que tienen que contestar igual los dos con cualquier modelo: `py` y `osir`."""

    def comparan(self, casos, hilos=1, cambia=lambda t: t):
        return comparan(self, (self.py, self.osir), casos, hilos, cambia)

    def test_completions(self):
        R = np.random.default_rng(3)
        casos = [("/v1/completions", {"prompt": p, "max_tokens": 12}) for p in ("La capital", "x", [5, 9, 200, 301], "a b\nñ 😀")]
        casos += [("/v1/completions", {"prompt": [int(t) for t in R.integers(0, 390, n)], "max_tokens": 9, "ignore_eos": True, "temperature": [0, .7, 1.4][i % 3],
                                       "top_p": [1, .9, .4][i % 3], "top_k": [0, 7][i % 2], "seed": [1, 0, 12345678901, 2**63 - 1][i % 4],
                                       "presence_penalty": [0, 1.5, -1][i % 3], "stream": i % 2 == 1,
                                       **({"stream_options": {"include_usage": True}} if i % 4 == 1 else {})}) for i, n in enumerate((1, 7, 8, 9, 31, 64, 130, 300))]
        for estado, _ in self.comparan(casos):
            self.assertEqual(estado, 200)
        # A la vez entran en otro orden, y con él cambia cuánto comparten; el texto, no.
        self.comparan(casos, 9, SIN_COMPARTIDOS)

    def test_principio_en_comun(self):
        comun = [int(t) for t in np.random.default_rng(8).integers(0, 390, 150)]
        casos = [("/v1/completions", {"prompt": comun + [i, i + 1], "max_tokens": 6, "ignore_eos": True}) for i in range(5)]
        ultima = self.comparan(casos)[-1][1]
        self.assertGreater(json.loads(ultima)["usage"]["prompt_tokens_details"]["cached_tokens"], 100)

    def test_rechazos(self):
        va = lambda **k: ("/v1/completions", {"prompt": "x", **k})  # noqa: E731
        casos = [va(prompt=""), va(prompt=[10**9]), va(temperature=-1), va(max_tokens=0), va(max_tokens=10**7), va(seed=-1), va(n=2), va(stop=["a"]), ("/nada", {}),
                 ("/v1/models",), ("/v1/chat/completions", {"messages": []}), ("/v1/completions", None, b"{roto"), ("/v1/completions", None, b"")]
        for (estado, _), c in zip(self.comparan(casos), casos):
            self.assertEqual(estado == 200, c == ("/v1/models",), c)

    def test_se_va_a_medias(self):
        """Quien corta deja libre su sitio, y los demás siguen."""
        cuerpo = json.dumps({"prompt": "x", "max_tokens": 480, "ignore_eos": True, "stream": True}).encode()
        for _ in range(2 * PARALELO):
            with socket.create_connection(("127.0.0.1", self.osir.puerto)) as s:
                s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(cuerpo), cuerpo))
                self.assertTrue(s.recv(64).startswith(b"HTTP/1.1 200"))
        fin = time.time() + 20
        while (h := json.loads(self.osir.pide("/health")[1]))["en_marcha"] and time.time() < fin:
            time.sleep(0.02)
        self.assertEqual(h["en_marcha"], 0, h)
        self.assertEqual(self.osir.pide("/v1/completions", {"prompt": "x", "max_tokens": 3})[0], 200)

    def test_cola_llena(self):
        with ThreadPoolExecutor(40) as ex:
            r = list(ex.map(lambda i: self.osir.pide("/v1/completions", {"prompt": [i], "max_tokens": 60, "ignore_eos": True})[0], range(40)))
        self.assertEqual(set(r), {200, 503})
        self.assertGreaterEqual(r.count(200), PARALELO + 8)


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class Iguales(_Peticiones, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.d = os.path.join(cls.tmp.name, "m")
        _modelo(d)
        cls.exe = compila(cls.tmp.name)
        cls.sin_pesos = subprocess.run([cls.exe, d, "--port", "0"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        cls.ruta = os.path.join(d, preparado.NOMBRE)
        cls.prepara = subprocess.run([cls.exe, d, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        with open(cls.ruta, "rb") as f:
            cls.suyo = f.read()
        os.remove(cls.ruta)
        preparado.prepara(d, LOTE)
        medidas = ["--port", "0", "--paralelo", str(PARALELO), "--contexto", str(CONTEXTO), "--cola", "8", "--comparte", "16"]
        cls.lanzan([sys.executable, os.path.join(RAIZ, "engine", "sirve.py"), "--modelo", d, "--arquitectura", "qwen3.5", *CON_QUE], [cls.exe, d], medidas)

    def test_pesos_preparados(self):
        """Los mismos bytes que preparado.py, salvo la huella de los originales, que va a 0, y la suma de la cabecera."""
        self.assertIn("--prepara", self.sin_pesos.stderr)
        self.assertNotEqual(self.sin_pesos.returncode, 0)
        self.assertEqual(self.prepara.returncode, 0, self.prepara.stderr)
        with open(self.ruta, "rb") as f:
            a, b = (np.frombuffer(x, np.uint8).copy() for x in (f.read(), self.suyo))
        self.assertEqual(a.size, b.size)
        self.assertFalse(b[64:72].any())
        a[56:72], b[56:72] = 0, 0
        np.testing.assert_array_equal(a, b)
        otra = subprocess.run([self.exe, self.d, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(otra.returncode, 0)  # Ya hay uno que vale: no se pisa.

    def lanza(self, d, *mas):
        return subprocess.run([self.exe, d, *mas], env=ENV, capture_output=True, text=True, timeout=ESPERA)

    def test_de_safetensors(self):
        """`--prepara` desde los pesos de Hugging Face deja los mismos tensores que desde los .npy que calcula Python, y sirve."""
        hf, npy = (os.path.join(self.tmp.name, x) for x in ("hf", "npy"))
        for d in (hf, npy):
            shutil.copytree(self.d, d, ignore=shutil.ignore_patterns(preparado.NOMBRE))
        for x in os.listdir(hf):
            if x.endswith(".npy"):
                os.remove(os.path.join(hf, x))
        r = np.random.default_rng(5)
        formas = ts.formas("ddda", medidas=(128, 256, 448, 2, 2, 32, 32, 2, 1, 64))
        pesos = {n: (r.normal(0, 0.05, f).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16) for n, f in formas.items()}
        for n in pesos:
            if n.endswith("A_log"):
                pesos[n][:] = 0  # Su exponencial es exacta en los dos.
        ts.guarda(hf, pesos, trozos=2)
        f = fuente.DeSafetensors(hf)
        for x in os.listdir(npy):
            ruta = os.path.join(npy, x)
            if x.endswith(".qs.npy"):
                m = cuantiza.quantize_q4b(cuantiza.bf16_to_f32(f._crudo(f._nombre(x[:-7]))))
                for k in ("qs", "sc", "zp"):
                    self.assertEqual(np.load(f"{ruta[:-7]}.{k}.npy").shape, getattr(m, k).shape)
                    np.save(f"{ruta[:-7]}.{k}.npy", getattr(m, k))
            elif x.startswith("model."):
                v = f.vector(x[6:-4])
                self.assertEqual(np.load(ruta).shape, v.shape, x)
                np.save(ruta, v)
        salen = []
        for d in (hf, npy):
            p = self.lanza(d, "--prepara")
            self.assertEqual(p.returncode, 0, p.stderr)
            salen.append(np.fromfile(os.path.join(d, preparado.NOMBRE), np.uint8))
        (zonas, vectores), (suyas, suyos) = map(tensores, salen)
        self.assertEqual(zonas, suyas)
        self.assertEqual(list(vectores), list(suyos))
        for n, x in vectores.items():
            np.testing.assert_array_equal(x, suyos[n], n)
        self.assertNotEqual(self.lanza(hf, "--prepara").returncode, 0)  # Ya está hecho.
        s = Servidor([self.exe, hf, "--port", "0", "--contexto", "64", "--paralelo", "1"])
        try:
            estado, t = s.pide("/v1/completions", {"prompt": "Hola", "max_tokens": 4, "ignore_eos": True})
            self.assertEqual((estado, json.loads(t)["usage"]["completion_tokens"]), (200, 4), t)
        finally:
            s.cierra()
        # Uno cortado, y ninguno.
        os.remove(os.path.join(hf, preparado.NOMBRE))
        uno = next(os.path.join(hf, x) for x in sorted(os.listdir(hf)) if x.endswith(".safetensors"))
        os.truncate(uno, os.path.getsize(uno) - 100)
        for dice in ("cortado", "no hay Safetensors"):
            p = self.lanza(hf, "--prepara")
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(dice, p.stderr)
            self.assertNotIn(preparado.NOMBRE, os.listdir(hf))
            for x in os.listdir(hf):
                if ".safetensors" in x:
                    os.remove(os.path.join(hf, x))

    @unittest.skipUnless(HAY_CHAT, "falta la plantilla de chat de Qwen3.5")
    def test_chat(self):
        yo = lambda q, **k: ("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 10, **k})  # noqa: E731
        tiempo = {"type": "function", "function": {"name": "tiempo", "parameters": {"type": "object", "properties": {"ciudad": {"type": "string"}}}}}
        self.comparan([yo("Hola"), yo("Hola", stream=True, temperature=1, seed=4), yo("¿Llueve?", tools=[tiempo]), yo("Piensa", chat_template_kwargs={"enable_thinking": True}),
                       ("/v1/chat/completions", {"messages": [{"role": "system", "content": "Eres un pirata."}, {"role": "user", "content": "Hola"},
                                                              {"role": "assistant", "content": "¡Arr!"}, {"role": "user", "content": "¿Quién?"}], "max_tokens": 10})])

    @unittest.skipUnless(HAY_CHAT, "falta la plantilla de chat de Qwen3.5")
    def test_carpeta_instrucciones(self):
        """Los textos de la carpeta `instrucciones` del modelo se usan sin nombrarlos: hasta donde no depende de lo que diga el usuario."""
        texto = "Eres un ayudante amable.\nContesta \"en breve\", con ñ y 😀.\n" * 4
        with tempfile.TemporaryDirectory() as t:
            van = []
            try:
                for k, (orden, i) in enumerate(((self.orden_py, 3), (self.orden, 1))):
                    d = shutil.copytree(self.d, os.path.join(t, str(k)))
                    os.mkdir(os.path.join(d, "instrucciones"))
                    for nombre, x in (("b.txt", texto), ("a.json", json.dumps({"messages": [{"role": "system", "content": "Traduce."}], "chat_template_kwargs": {"enable_thinking": True}})),
                                      (".no.txt", "x"), ("leeme.md", "x")):
                        with open(os.path.join(d, "instrucciones", nombre), "w", encoding="utf-8") as f:
                            f.write(x)
                    orden = [*orden[:i], d, *orden[i + 1:]]
                    p = self.lanza_uno(orden, "--precalcula")
                    self.assertEqual(p.returncode, 0, p.stderr)
                    for n in ("a.json", "b.txt"):
                        _tiempos(os.path.join(d, "instrucciones", n + ".prefijo"), 1, 2)
                    van.append(Servidor([*orden, *self.medidas], **self.entorno))
                casos = [("/v1/chat/completions", {"messages": [{"role": "system", "content": x}, {"role": "user", "content": q}], "max_tokens": 6, **mas})
                         for x, mas in ((texto, {}), ("Traduce.", {"chat_template_kwargs": {"enable_thinking": True}}), ("Otra cosa.", {})) for q in ("Hola", "¿Y tú?", "\"")]
                salen = comparan(self, van, casos)
                usan = [json.loads(x)["usage"]["prompt_tokens_details"]["cached_tokens"] for _, x in salen]
                self.assertGreater(min(usan[:3]), 40)
                self.assertGreater(min(usan[3:6]), 2)
                # Con cinco no se sabe cuáles.
                for n in "cde":
                    shutil.copy(os.path.join(d, "instrucciones", "b.txt"), os.path.join(d, "instrucciones", n + ".txt"))
                self.assertIn("cuatro", self.lanza_uno(orden).stderr)
            finally:
                for s in van:
                    s.cierra()


@unittest.skipUnless(HAY and os.path.exists(tg.LIB), "falta alguna biblioteca o el compilador")
class DeGGUF(_Prefijo, unittest.TestCase):
    """Un GGUF, sin convertir nada: las mismas respuestas que Python con el mismo fichero."""

    @classmethod
    def setUpClass(cls):
        if SIN_GPU:
            raise unittest.SkipTest("la referencia lee los GGUF solo con --gpu")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.ruta, plantilla = os.path.join(cls.tmp.name, "chico.gguf"), None
        if HAY_CHAT:
            with open(PLANTILLA, encoding="utf-8") as f:
                plantilla = f.read()
        _gguf(cls.ruta, plantilla)
        cls.exe = compila(cls.tmp.name)
        medidas = ["--port", "0", "--paralelo", str(PARALELO), "--contexto", str(CONTEXTO), "--cola", "8", "--comparte", "16"]
        cls.lanzan([sys.executable, os.path.join(RAIZ, "engine", "sirve.py"), "--modelo", gguf_modelo.prepara(cls.ruta, cls.tmp.name), "--arquitectura", "qwen3.5", *CON_QUE],
                   [cls.exe, cls.ruta], medidas, OSIR_PASO="")

    def test_completions(self):
        R = np.random.default_rng(4)
        casos = [("/v1/completions", {"prompt": p, "max_tokens": 12}) for p in ("La capital", "x", [5, 9, 200, 301])]
        casos += [("/v1/completions", {"prompt": [int(t) for t in R.integers(0, 390, n)], "max_tokens": 9, "ignore_eos": True, "temperature": [0, 1][i % 2], "seed": i})
                  for i, n in enumerate((1, 8, 9, 65, 300))]
        for estado, _ in comparan(self, (self.py, self.osir), casos):
            self.assertEqual(estado, 200)
        comparan(self, (self.py, self.osir), casos, 8, SIN_COMPARTIDOS)

    @unittest.skipUnless(HAY_CHAT, "falta la plantilla de chat de Qwen3.5")
    def test_chat(self):
        for estado, _ in comparan(self, (self.py, self.osir), [("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 10}) for q in ("Hola", "¿Qué tal?")]):
            self.assertEqual(estado, 200)

    def test_parche(self):
        """Con `--parche`, lo mismo que el GGUF con esos pesos ya cambiados: un vector, una matriz F32 y filas de una BF16."""
        R, D, FF = np.random.default_rng(2), 256, 512
        v, a, bt = (R.normal(0, e, f).astype(np.float32) for e, f in ((60, D), (30, (2, 1)), (1, (1, D))))  # Grandes: si no, repite el último token.
        filas, viejas = np.arange(5, 300, 7), {}

        def cambia(nombre, b):
            if nombre == "blk.1.attn_norm.weight":
                return (np.frombuffer(b, np.float32) + v).tobytes()
            if nombre == "blk.0.ssm_alpha.weight":
                return (np.frombuffer(b, np.float32).reshape(2, D) + a @ bt).tobytes()
            if nombre == "blk.2.ffn_up.weight":
                w = np.frombuffer(b, np.uint16).reshape(FF, D).copy()
                viejas["w"] = (w[filas].astype(np.uint32) << 16).view(np.float32)
                w[filas] = w[filas[::-1]] + 0x300  # Por 64.
                viejas["n"] = (w[filas].astype(np.uint32) << 16).view(np.float32)
                return w.tobytes()
            return b
        otro, ruta = os.path.join(self.tmp.name, "otro.gguf"), os.path.join(self.tmp.name, "gguf.npz")
        _gguf(otro, None, cambia)
        parche.Parche(tensores={"layers.0.gdn.in_proj_a": (a, bt)}, vectores={"layers.1.input_layernorm.weight": v},
                      filas={"layers.2.mlp.up_proj": (filas, viejas["n"] - viejas["w"])}).guarda(ruta)
        dicen = []
        for orden in ([self.ruta, "--parche", ruta], [self.ruta, "--parche", ruta, "--cpu"], [otro], [self.ruta]):
            s = Servidor([self.exe, *orden, "--port", "0", "--contexto", str(CONTEXTO)])
            try:
                dicen.append([json.loads(s.pide("/v1/completions", {"prompt": p, "max_tokens": 12, "ignore_eos": True, "temperature": 1, "seed": 4})[1])["choices"][0]["text"]
                              for p in ([5, 9, 200, 301], [7] * 30)])
            finally:
                s.cierra()
        self.assertEqual(dicen[0], dicen[2])
        self.assertEqual(dicen[1], dicen[2])
        self.assertNotEqual(dicen[0], dicen[3])

    def test_no_vale(self):
        """Un fichero cortado o de otro modelo se rechaza al abrirlo, y uno bueno no se prepara."""
        def lanza(b, *mas):
            ruta = os.path.join(self.tmp.name, "malo.gguf")
            with open(ruta, "wb") as f:
                f.write(b)
            p = subprocess.run([self.exe, ruta, "--port", "0", *mas], env=ENV, capture_output=True, text=True, timeout=ESPERA)
            self.assertNotEqual(p.returncode, 0)
            return p.stderr
        with open(self.ruta, "rb") as f:
            b = f.read()
        self.assertIn("cortado", lanza(b[:len(b) // 2]))
        self.assertIn("cortado", lanza(b[:20]))
        self.assertIn("Qwen3.5", lanza(b.replace(b"qwen35", b"qwen99", 1)))
        self.assertIn("matriz", lanza(b.replace(b"blk.2.ffn_up.weight", b"blk.2.ffn_xx.weight")))
        self.assertIn("vector", lanza(b.replace(b"blk.1.ssm_norm.weight", b"blk.1.ssm_nada.weight")))
        self.assertIn("prepararlo", lanza(b, "--prepara"))


def _falla(t):
    """El servidor con una GPU que da por mala toda tanda de varias filas, después de haberla hecho."""
    bien = "          %ok_2 = u64.eq(%v_8, 0:u64<wrap>)\n          %si_3 = u64.gt(%j_3, 0:u64<wrap>)\n"
    assert t.count(bien) == 1
    return t.replace(bien, bien.replace("%ok_2 =", "%acaba =").replace("%si_3 =", "%sola = u64.eq(%n_3, 1:u64<wrap>)\n          %ok_2 = bool.and(%acaba, %sola)\n          %si_3 =", 1))


@unittest.skipUnless(os.path.exists(OSIRC) or "SERVIDOR" in os.environ, "falta el compilador")
class DeGGUFFilas(unittest.TestCase):
    """Sin `--filas`, un Mac lee con más mientras nadie escribe (`sv_solo`). Da igual cuántas vayan juntas: el mismo estado, los mismos logits y las mismas respuestas."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.ruta, cls.exe = os.path.join(cls.tmp.name, "chico.gguf"), compila(cls.tmp.name)
        _gguf(cls.ruta, None)

    @unittest.skipUnless(os.environ.get("OSIR_CUDA_DRIVER") and not SIN_GPU, "requiere el controlador CUDA simulado")
    def test_embedding_q6_en_gpu(self):
        """Un token de entrada y otro paso de generación. Repetir el lote en la CPU también daría el texto correcto."""
        self.comprueba_lotes_gpu("a")

    @unittest.skipUnless(os.environ.get("OSIR_CUDA_DRIVER") and not SIN_GPU, "requiere el controlador CUDA simulado")
    def test_claves_en_gpu(self):
        """Cuatro tokens de entrada activan la última capa parcial. En este GGUF Q y K son un solo trozo Q4_K y V es Q6_K."""
        self.comprueba_lotes_gpu("Madrid")

    def comprueba_lotes_gpu(self, entrada):
        p = subprocess.run([self.exe, self.ruta, entrada, "--crudo", "--gpu", "--contexto", "128", "--tokens", "2", "--temperatura", "0"],
                           env=ENV | {"OSIR_TRACE_LOTE": "1"}, capture_output=True, timeout=ESPERA)
        traza = p.stderr.decode(errors="replace")
        self.assertEqual(p.returncode, 0, traza)
        self.assertNotIn("FALLO", traza)
        lotes = re.findall(r"osir lote: (\d+) kernels en la GPU .*?, (\d+) en la CPU", traza)
        self.assertEqual(len(lotes), 2, traza)
        for gpu, cpu in lotes:
            self.assertGreater(int(gpu), 0, traza)
            self.assertEqual(int(cpu), 0, traza)

    def test_estado(self):
        R, largos, salen = np.random.default_rng(12), (2, 17, 66, 130, 301, 480), {}
        for n in largos:
            with open(os.path.join(self.tmp.name, f"{n}.json"), "w") as x:
                json.dump({"prompt": [int(t) for t in R.integers(0, 390, n)]}, x)
        for mas in (["--paralelo", "1"], ["--paralelo", "4"], ["--paralelo", "1", "--filas", "1"], ["--paralelo", "4", "--filas", "7"], ["--paralelo", "4", "--filas", "100"]):
            for k in range(0, len(largos), 3):  # De tres en tres: caben cuatro.
                ficheros = [os.path.join(self.tmp.name, f"{n}.json") for n in largos[k:k + 3]]
                p = subprocess.run([self.exe, self.ruta, *([] if SIN_GPU else ["--gpu"]), "--contexto", str(CONTEXTO), *mas, *(x for f in ficheros for x in ("--prefijo", f)), "--precalcula"],
                                   env=ENV, capture_output=True, text=True, timeout=ESPERA)
                self.assertEqual(p.returncode, 0, p.stderr)
                for n, f in zip(largos[k:], ficheros):
                    with open(f + ".prefijo", "rb") as x:
                        salen.setdefault(n, []).append(x.read()[72:])  # Delante van las opciones y los tiempos.
                    os.remove(f + ".prefijo")
        self.assertEqual(len({x[0] for x in salen.values()}), len(largos))
        for n, x in salen.items():
            self.assertGreater(len(x[0]), 10000)
            self.assertEqual([y == x[0] for y in x], [True] * 5, f"con {n} tokens, otro estado")

    def test_a_la_vez(self):
        """Cortas y largas que llegan juntas, y unas escriben mientras otras leen."""
        R = np.random.default_rng(13)
        casos = [("/v1/completions", {"prompt": [int(t) for t in R.integers(0, 390, n)], "max_tokens": 1 + i % 5 * 7, "ignore_eos": True, "temperature": i % 2, "seed": i})
                 for i, n in enumerate((3, 300, 24, 130, 1, 450, 65, 64, 200, 9, 350, 31))]
        servidores = []
        for mas in (["--filas", "8"], []):
            servidores.append(Servidor([self.exe, self.ruta, *([] if SIN_GPU else ["--gpu"]), "--port", "0", "--paralelo", "4", "--contexto", str(CONTEXTO), "--cola", "16", *mas]))
            self.addCleanup(servidores[-1].cierra)
        for hilos in (1, 4, 12):
            for estado, _ in comparan(self, servidores, casos, hilos, SIN_COMPARTIDOS):
                self.assertEqual(estado, 200)


@unittest.skipUnless(HAY_CHAT and (os.path.exists(OSIRC) or "SERVIDOR" in os.environ), "falta el compilador o la plantilla de chat de Qwen3.5")
class Turnos(unittest.TestCase):
    """Un Qwen3.5 no puede olvidar lo que acaba de leer, así que de cada conversación guarda aparte lo que sabía al empezar su último turno (`sv_fotos`). El siguiente sigue
    desde ahí, y contesta lo mismo que otro servidor que lo lee siempre todo."""

    CONTEXTO, FILAS = 1024, 32
    PALABRAS = "la casa de su madre está en una calle que no se ve desde el río y por eso nadie sabe cuántos años lleva allí cerrada".split()

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.ruta, cls.exe = os.path.join(cls.tmp.name, "chico.gguf"), compila(cls.tmp.name)
        with open(PLANTILLA, encoding="utf-8") as f:
            _gguf(cls.ruta, f.read(), normas=100, sueltas=1e-3, salida=.03)  # Una palabra distinta al principio cambia casi siempre lo que contesta.
        cls.sin = cls.abre("--conserva", "0", "--comparte", "0")
        # Lo que va detrás de la última marca <|im_start|>, que se lee en cada turno.
        cls.cola, cls.piensa = (json.loads(cls.sin.pide("/v1/completions", {"prompt": x, "max_tokens": 1})[1])["usage"]["prompt_tokens"]
                                for x in ("assistant\n<think>\n\n</think>\n\n", "assistant\n<think>\n"))

    @classmethod
    def abre(cls, *mas):
        s = Servidor([cls.exe, cls.ruta, *([] if SIN_GPU else ["--gpu"]), "--port", "0", "--paralelo", "2", "--contexto", str(cls.CONTEXTO), "--cola", "16",
                      *(() if "--de-serie" in mas else ("--filas", str(cls.FILAS))), *(x for x in mas if x != "--de-serie")])
        cls.addClassCleanup(s.cierra)
        return s

    @classmethod
    def guarda(cls, n, sigue=False, cola=None):
        """Lo que el turno siguiente encontrará leído tras una entrada de n tokens (`sv_corte`)."""
        c, f = n - (cola or cls.cola), cls.FILAS
        if sigue or n >= 768 or -(-c // f) - (c - n) // f <= -(-n // f):
            return c if sigue or c >= 256 else 0
        return c // f * f if c // f * f >= 256 else 0

    def setUp(self):
        self.r = np.random.default_rng(zlib.crc32(self.id().encode()))

    def dice(self, n):
        return " ".join(self.r.choice(self.PALABRAS, n))

    def charla(self, n, sistema=None):
        return ([{"role": "system", "content": sistema}] if sistema else []) + [{"role": "user", "content": self.dice(n)}]

    def sigue(self, ms, contesta, n):
        return [*ms, {"role": "assistant", "content": contesta}, {"role": "user", "content": self.dice(n)}]

    @staticmethod
    def pide(s, ms, **mas):
        estado, r = s.pide("/v1/chat/completions", {"messages": ms, "max_tokens": 16, "temperature": 1, "seed": 5, "ignore_eos": True, **mas})
        assert estado == 200, r
        r = json.loads(r)
        u = r["usage"]
        return r["choices"][0]["message"]["content"], u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    def compara(self, s, ms, **mas):
        """El texto, los tokens de la entrada y cuántos estaban ya leídos."""
        sale, n, sabia = self.pide(s, ms, **mas)
        self.assertEqual((sale, n), self.pide(self.sin, ms, **mas)[:2])
        return sale, n, sabia

    def test_turnos(self):
        """Tres conversaciones que se turnan: cada una lee solo lo suyo nuevo, caiga donde caiga el corte."""
        s, charlas, antes, dicho, cortes = self.abre("--conserva", "3", "--comparte", "0"), [self.charla(n) for n in (150, 171, 200)], {}, set(), set()
        for turno in range(4):
            for i in self.r.permutation(3):
                sale, n, sabia = self.compara(s, charlas[i])
                self.assertEqual(sabia, antes.get(i, 0), f"conversación {i}, turno {turno}")
                antes[i] = self.guarda(n, turno > 0)
                cortes.add(antes[i] % 2)  # La DeltaNet va de un búfer a otro según la posición.
                dicho.add(sale)
                charlas[i] = self.sigue(charlas[i], sale, int(self.r.integers(1, 30)))
        self.assertEqual(cortes, {0, 1})
        self.assertGreater(len(dicho), 9)  # Si contestara siempre lo mismo, no se vería un estado estropeado.

    def test_de_serie(self):
        """Sin pedirlo, tantas como `--paralelo`; y mientras piensa, igual: la plantilla quita del historial lo que pensó."""
        s, ms, antes = self.abre("--de-serie"), self.charla(180), 0
        for turno in range(3):
            sale, n, sabia = self.compara(s, ms, chat_template_kwargs={"enable_thinking": turno != 1})
            self.assertLessEqual(sabia, antes)
            self.assertGreater(sabia, antes - 64 if turno == 1 else antes - 1)  # Tras el primero, como mucho una vuelta menos.
            antes = n - (self.cola if turno == 1 else self.piensa)
            ms = self.sigue(ms, "Vale.", 12)

    def test_repite_y_ramas(self):
        """Volver a pedir lo mismo, y dos preguntas distintas tras la misma respuesta."""
        s, ms = self.abre("--conserva", "4", "--comparte", "0"), self.charla(190)
        sale, n, sabia = self.compara(s, ms)
        self.assertEqual(sabia, 0)
        for semilla in (5, 6):  # La primera vez, donde acababa una vuelta; al volver, donde empieza la respuesta.
            self.assertEqual(self.compara(s, ms, seed=semilla)[2], self.guarda(n, semilla == 6))
        ramas = [self.sigue(ms, sale, k) for k in (9, 14)]
        with ThreadPoolExecutor(2) as ex:  # A la vez, las dos parten de lo mismo.
            salen = list(ex.map(lambda x: self.pide(s, x), ramas))
        for x, (dice, m, sabia) in zip(ramas, salen):
            self.assertEqual((dice, m), self.pide(self.sin, x)[:2])
            self.assertEqual(sabia, n - self.cola)
            self.assertEqual(self.compara(s, self.sigue(x, dice, 5))[2], m - self.cola)
        # Si cambia algo de antes, no vale lo guardado.
        otra = [{"role": "user", "content": "x " + ms[0]["content"]}, *ramas[0][1:]]
        self.assertEqual(self.compara(s, otra)[2], 0)

    def test_no_caben(self):
        """Más conversaciones de las que se guardan: se olvida la que hace más que no habla."""
        s, charlas, antes = self.abre("--conserva", "2", "--comparte", "0"), [self.charla(150 + 7 * i) for i in range(4)], {}
        for i in (0, 1, 2, 3, 3, 2, 0, 0):
            sale, n, sabia = self.compara(s, charlas[i])
            charlas[i] = self.sigue(charlas[i], sale, 6)
            antes.setdefault(i, []).append(sabia)
        self.assertEqual([antes[i][1] > 0 for i in (3, 2, 0)], [True, True, False])
        self.assertGreater(antes[0][2], 0)

    def test_corte(self):
        """La primera respuesta no espera a una vuelta de más, salvo que la entrada sea larga: se guarda justo donde empieza la respuesta solo si no cuesta nada o casi nada."""
        s, vistos = self.abre("--comparte", "0"), set()
        for palabras in (100, *range(130, 165, 2), 420, 440, 455):
            ms = self.charla(palabras)
            _, n, _ = self.compara(s, ms)
            espera = self.guarda(n)
            self.assertEqual(self.compara(s, ms)[2], espera, n)
            vistos.add((espera > 0, espera == n - self.cola, n >= 768))
        self.assertGreaterEqual(vistos, {(False, False, False), (True, False, False), (True, True, False), (True, True, True)})

    def test_cortas(self):
        """Una pregunta corta no se para a guardar nada: la vuelta de más no la recuperaría."""
        s = self.abre("--comparte", "0")
        sale, _, sabia = self.compara(s, self.charla(20))
        self.assertEqual((sabia, self.compara(s, self.sigue(self.charla(20), sale, 5))[2]), (0, 0))

    def test_instrucciones_comunes(self):
        """Lo que comparten varias sigue en su sitio aunque haya muchas conversaciones."""
        s, sistema = self.abre("--conserva", "2", "--comparte", "16"), self.dice(130)
        charlas = [self.charla(120 + 5 * i, sistema) for i in range(5)]
        comunes = [self.compara(s, x)[2] for x in charlas]
        self.assertGreater(min(comunes[1:]), 100, comunes)
        self.assertGreater(self.compara(s, self.charla(3, sistema))[2], 100)

    def test_a_la_vez(self):
        """Seis charlas de cuatro turnos a la vez en dos sitios, y algunos se van a medias."""
        s = self.abre("--conserva", "6")
        guiones = [(self.charla(90 + 25 * i), [self.dice(4 + 3 * k) for k in range(3)]) for i in range(6)]

        def habla(i):
            ms, dichos = guiones[i][0], []
            for pregunta in [*guiones[i][1], None]:
                if i % 3 == 0:  # Se va antes de que le contesten.
                    c = http.client.HTTPConnection("127.0.0.1", s.puerto, timeout=ESPERA)
                    c.request("POST", "/v1/chat/completions", json.dumps({"messages": ms, "max_tokens": 200, "ignore_eos": True}), {"Content-Type": "application/json"})
                    time.sleep(0.01 * i)
                    c.close()
                dichos.append((ms, *self.pide(s, ms, seed=i)))
                ms = [*ms, {"role": "assistant", "content": dichos[-1][1]}, {"role": "user", "content": pregunta}]
            return dichos
        with ThreadPoolExecutor(6) as ex:
            salen = list(ex.map(habla, range(6)))
        for i, dichos in enumerate(salen):
            for ms, dice, n, _ in dichos:
                self.assertEqual((dice, n), self.pide(self.sin, ms, seed=i)[:2])
        self.assertGreater(sum(sabia > 0 for dichos in salen for *_, sabia in dichos[1:]), 9)

    def test_no_vale(self):
        p = subprocess.run([self.exe, self.ruta, "--conserva", "2", "--sin-releer", "--port", "0"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--sin-releer", p.stderr)


@unittest.skipUnless(HAY and not SIN_GPU and "SERVIDOR" not in os.environ, "hace falta la GPU y compilar el servidor")
class DeGGUFSiFalla(unittest.TestCase):
    """Una tanda con varias filas de una conversación pisa el estado del que parte: si la GPU falla, hay que volver a lo guardado."""

    def test_falla(self):
        # Lo que guarda `--precalcula` es el estado entero: el texto de un modelo al azar apenas lo nota.
        R, largos = np.random.default_rng(11), (2, 17, 64, 201)
        with tempfile.TemporaryDirectory() as d:
            ruta, salen = os.path.join(d, "chico.gguf"), []
            _gguf(ruta, None)
            textos = [[int(t) for t in R.integers(0, 390, n)] for n in largos]
            with ThreadPoolExecutor(2) as ex:
                exes = list(ex.map(lambda c: programa.construye("osir-llm", os.path.join(d, c[0], "osir-llm"), OSIRC, cambia=c[1]), (("bien", lambda t: t), ("falla", _falla))))
            for exe in exes:
                ficheros = [os.path.join(os.path.dirname(exe), f"{n}.json") for n in largos]
                for f, ids in zip(ficheros, textos):
                    with open(f, "w") as x:
                        json.dump({"prompt": ids}, x)
                p = subprocess.run([exe, ruta, "--paralelo", str(PARALELO), "--contexto", str(CONTEXTO), *(x for f in ficheros for x in ("--prefijo", f)), "--precalcula"],
                                   env=ENV, capture_output=True, text=True, timeout=ESPERA)
                self.assertEqual(p.returncode, 0, p.stderr)
                salen.append([])
                for f in ficheros:
                    with open(f + ".prefijo", "rb") as x:
                        salen[-1].append(x.read()[72:])  # Delante van los tiempos, que cambian.
        for n, a, b in zip(largos, *salen):
            self.assertGreater(len(a), 10000)
            self.assertTrue(a == b, f"con {n} tokens, otro estado")


class _Glimmer(_Prefijo):
    """Un Glimmer pequeño, con capas con ventana y sin ella."""

    MAS, CONTEXTO, FINALES = (), CONTEXTO, [401, 402]

    @classmethod
    def modelo(cls, d):
        test_especula.glimmer(d, (LOTE, LOTE))

    @classmethod
    def mas(cls):
        return cls.MAS

    @classmethod
    def setUpClass(cls):
        if SIN_GPU and {"--atras", "--borrador"} & set(cls.MAS) or SIN_GPU and issubclass(cls, DeGlimmerConBorrador):
            raise unittest.SkipTest("la referencia lo hace solo en la GPU")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.d = os.path.join(cls.tmp.name, "m")
        # Los pesos al azar, siempre los mismos en cada clase: si dependen de las que van antes, alguna vez dos tokens empatan y la GPU y la CPU eligen distinto.
        test_especula.RNG = np.random.default_rng(zlib.crc32(cls.__name__.encode()))
        cls.modelo(d)
        cls.tokenizador(d)
        with open(os.path.join(d, "generation_config.json"), "w") as f:
            json.dump({"eos_token_id": cls.FINALES}, f)
        cls.exe = compila(cls.tmp.name)
        cls.sin_pesos = subprocess.run([cls.exe, d, "--port", "0"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        cls.ruta = os.path.join(d, preparado.NOMBRE)
        cls.prepara = subprocess.run([cls.exe, d, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        if cls.prepara.returncode == 0:
            with open(cls.ruta, "rb") as f:
                cls.suyo = f.read()
            os.remove(cls.ruta)
        preparado.prepara(d, LOTE)
        medidas = ["--port", "0", "--paralelo", str(PARALELO), "--contexto", str(cls.CONTEXTO), "--cola", "8", "--comparte", "16", *cls.mas()]
        cls.lanzan([sys.executable, os.path.join(RAIZ, "engine", "sirve.py"), "--modelo", d, "--arquitectura", "glimmer", *CON_QUE], [cls.exe, d], medidas, OSIR_PASO="")

    @classmethod
    def tokenizador(cls, d):
        escribe(entrena(QWEN35, True, 400), d)


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class DeGlimmer(_Glimmer, _Peticiones, unittest.TestCase):
    def test_dice_que_falta(self):
        self.assertNotEqual(self.sin_pesos.returncode, 0)
        self.assertIn("--prepara", self.sin_pesos.stderr)

    def test_pesos_preparados(self):
        """Los mismos bytes que preparado.py, salvo la huella de los originales y la suma de la cabecera. Un fichero cortado no deja nada a medias."""
        self.assertEqual(self.prepara.returncode, 0, self.prepara.stderr)
        with open(self.ruta, "rb") as f:
            a, b = (np.frombuffer(x, np.uint8).copy() for x in (f.read(), self.suyo))
        self.assertEqual(a.size, b.size)
        a[56:72], b[56:72] = 0, 0
        np.testing.assert_array_equal(a, b)
        otra = subprocess.run([self.exe, self.d, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(otra.returncode, 0)  # Ya hay uno que vale: no se pisa.
        cortado = os.path.join(self.tmp.name, "cortado")
        shutil.copytree(self.d, cortado, ignore=shutil.ignore_patterns(preparado.NOMBRE))
        uno = next(os.path.join(cortado, x) for x in sorted(os.listdir(cortado)) if x.endswith(".safetensors"))
        os.truncate(uno, os.path.getsize(uno) - 100)
        p = subprocess.run([self.exe, cortado, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("cortado", p.stderr)
        self.assertNotIn(preparado.NOMBRE, os.listdir(cortado))

    def test_en_la_cpu(self):
        """Sin GPU, los mismos tokens."""
        s = Servidor([self.exe, self.d, "--port", "0", "--cpu", "--paralelo", "2", "--contexto", "128", *self.mas()])
        try:
            comparan(self, (self.osir, s), [("/v1/completions", {"prompt": list(range(n)), "max_tokens": 20, "ignore_eos": True}) for n in (3, 40, 70)], 2, SIN_COMPARTIDOS)
        finally:
            s.cierra()


@unittest.skipUnless(HAY and os.path.exists(PLANTILLA_GLIMMER), "falta la biblioteca de lotes, el compilador o la plantilla de Glimmer")
class DeGlimmerChat(_Glimmer, unittest.TestCase):
    """Con un tokenizador como el suyo y su plantilla de chat."""

    CONTEXTO, FINALES = 2048, [403]
    test_prefijo = None  # Ya lo prueban las demás.

    @classmethod
    def tokenizador(cls, d):
        t = entrena(GLIMMER15, False, 400)
        for a, nombre in zip(t["added_tokens"], ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>")):
            a.update(content=nombre, special=True)
        escribe(t, d)
        shutil.copy(PLANTILLA_GLIMMER, d)
        # Sin esto, `transformers` no sabe cuál es el de principio y lo calla: la plantilla pone `bos_token`.
        with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
            json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|begin_of_text|>"}, f)

    def test_chat(self):
        """Con temperatura alta escribe la estructura de vez en cuando, y se ve si lo que piensa y lo que contesta van a su sitio."""
        if SIN_GPU:
            self.skipTest("la referencia redondea de otra forma sin --gpu, y a esa temperatura se nota")
        r = np.random.default_rng(5)
        yo, casos = lambda q: {"role": "user", "content": q}, []
        pirata = {"role": "system", "content": "Eres un pirata.\nReasoning effort: poco"}
        charlas = ([yo("Hola")], [pirata, yo("¿Quién?")], [pirata, yo("Otra <|eot|>"), {"role": "assistant", "reasoning_content": "mm", "content": "sí"}, yo("¿Y?")],
                   [yo("Hola"), {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"a": 1, "b": "<x>"}}}]},
                    {"role": "tool", "tool_call_id": "1", "content": "42"}], [{"role": "developer", "content": "Solo."}])
        for i in range(20):
            casos.append(("/v1/chat/completions", {"messages": charlas[i % 5], "max_tokens": 160, "ignore_eos": True, "temperature": [50, 0, 50, 50][i % 4], "seed": int(r.integers(1 << 40)),
                                                   "stream": i % 3 == 1, **({"chat_template_kwargs": {"reasoning_effort": "low", "current_date": "2026-01-02"}} if i % 4 == 2 else {})}))
        salen = self.comparan(casos)
        self.assertEqual({e for e, _ in salen}, {200}, salen)
        dichos = [json.loads(t)["choices"][0]["message"] for (_, t), (_, d) in zip(salen, casos) if not d["stream"]]
        self.assertTrue(any(m["content"] for m in dichos), dichos)
        self.assertGreater(json.loads(salen[5][1])["usage"]["prompt_tokens_details"]["cached_tokens"], 100)
        malos = [("/v1/chat/completions", {"messages": [{"role": "tool", "content": "x"}]}), ("/v1/chat/completions", {"messages": [yo("x")], "chat_template_kwargs": {"reasoning_effort": "no"}}),
                 ("/v1/chat/completions", {"messages": [yo("x")], "reasoning_effort": "no"})]
        # Sin la biblioteca, el motivo lo redacta la plantilla del modelo.
        igual = (lambda t: t) if os.path.exists(texto.LIB) else lambda t: re.sub(r'(la plantilla de chat los rechaza: )[^"]*', r"\1", t)
        self.assertEqual([e for e, _ in comparan(self, (self.py, self.osir), malos, cambia=igual)], [400, 400, 400])

    def test_esfuerzo(self):
        """`reasoning_effort` vale fuera, como en la API de OpenAI, y en las opciones de la plantilla, que mandan."""
        fuera, dentro = lambda x: {"reasoning_effort": x}, lambda x: {"chat_template_kwargs": {"reasoning_effort": x}}  # noqa: E731
        casos = [("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hola"}], "max_tokens": 1, "temperature": 0, **mas})
                 for mas in ({}, fuera(None), fuera("xhigh"), fuera("low"), dentro("low"), {**fuera("high"), **dentro("low")}, {**fuera("no"), **dentro("low")}, fuera("high"), dentro("high"))]
        salen = self.comparan(casos)
        self.assertEqual({e for e, _ in salen}, {200}, salen)
        n = [json.loads(t)["usage"]["prompt_tokens"] for _, t in salen]
        self.assertTrue(n[0] == n[1] == n[2] and n[3] == n[4] == n[5] == n[6] and n[7] == n[8] and n[0] != n[3], n)

    def comparan(self, casos):
        return comparan(self, (self.py, self.osir), casos)

    def test_pregunta(self):
        """Lo que piensa va por la salida de errores y lo que contesta por la de siempre."""
        contesta = 0
        for i, mas in enumerate(([], [], [], ["--esfuerzo", "low"], ["--esfuerzo=high"], [], [], [])):
            p = subprocess.run([*self.orden, *self.medidas, "¿Qué tal?", "--tokens", "300", "--temperatura", "50", "--semilla", str(i), *mas], env=ENV | self.entorno, capture_output=True, timeout=2*ESPERA)
            sale, dice = p.stdout.decode(), p.stderr.decode()
            self.assertEqual(p.returncode, 0, dice)
            d = {"messages": [{"role": "user", "content": "¿Qué tal?"}], "max_tokens": 300, "temperature": 50, "seed": i}
            if mas:
                d["chat_template_kwargs"] = {"reasoning_effort": mas[-1].rpartition("=")[2]}
            m = json.loads(self.osir.pide("/v1/chat/completions", d)[1])["choices"][0]["message"]
            self.assertEqual(sale, m["content"] + "\n" if m["content"] else "")
            self.assertIn(m.get("reasoning_content", ""), dice)
            self.assertEqual("antes de que contestara" in dice, not m["content"])
            contesta += bool(m["content"])
        self.assertGreater(contesta, 0)
        p = self.lanza_uno(self.orden, "x", "--esfuerzo", "mucho")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Uso", p.stderr)


class DeGlimmerConVentana(DeGlimmer):
    """Las capas con ventana solo guardan lo que se ve y 8 posiciones más: las conversaciones largas mueven sus cachés."""

    MAS = ("--atras", "8")


class DeGlimmerConserva(DeGlimmer):
    """Las conversaciones terminadas se quedan en memoria, y el turno siguiente solo lee lo nuevo."""

    MAS = ("--conserva", "6")

    def setUp(self):
        """Los dos parten de las mismas seis guardadas, que no empiezan como ninguna otra: lo que deja una prueba con peticiones a la vez, o solo a
        uno de los dos, depende de cuál acabe antes."""
        for i in range(6):
            self.comparan([("/v1/completions", {"prompt": [391 + i], "max_tokens": 1, "ignore_eos": True})])

    def test_turnos(self):
        """Varias conversaciones que avanzan a la vez por turnos, y más de las que caben. Lo que ya estaba leído, también lo mismo que en Python."""
        r = np.random.default_rng(12)
        nuevos = lambda n: [int(t) for t in r.integers(0, 390, n)]  # noqa: E731
        comun, usan = nuevos(40), 0
        charlas = [comun * (i % 2) + nuevos(20 + 9 * i) for i in range(8)]
        for turno in range(3):
            for i in r.permutation(len(charlas)):
                p = {"prompt": charlas[i], "max_tokens": 5 + int(i), "ignore_eos": True}
                t = json.loads(comparan(self, (self.py, self.osir), [("/v1/completions", p)])[0][1])
                usan += t["usage"]["prompt_tokens_details"]["cached_tokens"]
                if i % 3 != 2:
                    charlas[i] = charlas[i] + nuevos(3 + turno)  # Sigue por donde iba, sin la respuesta.
                else:
                    charlas[i] = charlas[i][:-6] + nuevos(12)  # Cambia algo de antes.
        self.assertGreater(usan, 150)

    def test_pide_glimmer(self):
        p = subprocess.run([self.exe, self.d, "--conserva", "2", "--paralelo", "4", "--port", "0"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--conserva", p.stderr)


class DeGlimmerConservaConVentana(DeGlimmerConserva):
    MAS = ("--conserva", "6", "--atras", "8")


RUEDA = range(100, 140)  # Tokens en rueda: tras cada uno, el modelo de `con_rueda` casi siempre pone el siguiente, y el borrador lo propone.


def cambia_pesos(d, pone):
    """Los pesos de un modelo ya escrito, tras pasar por `pone`, que recibe todos por su nombre."""
    ck = Checkpoint(d)
    ts = {n: np.array(ck.tensor(n)) for n in ck.names()}
    del ck
    pone(ts)
    escribe_safetensors(os.path.join(d, "model.safetensors"), ts)


def con_rueda(d, b, forma=(4, 2, 64), suya=(4, 2, 64), rueda=RUEDA):
    """Un Glimmer y un DFlash-2 diminutos que se ponen de acuerdo en los tokens de `rueda`. Con pesos al azar, el borrador no acertaría casi nunca."""
    m = test_especula.glimmer(d, (LOTE, LOTE), forma=forma)
    test_especula.borrador(b, m, ventana=70, bloque=6, top=40, forma=suya)
    del m
    V, D, hueco, r = test_especula.V, test_especula.D, test_especula.V - 1, np.random.default_rng(4)
    sigue = np.arange(V)
    rueda = list(rueda)
    sigue[rueda] = [*rueda[1:], rueda[0]]
    e = 4 * r.standard_normal((V, D)).astype(np.float32) / D**.5
    e[rueda] = e[hueco] + .8 * e[rueda]  # Se parecen al token de los huecos: salen entre los candidatos.
    cabeza = np.empty_like(e)
    cabeza[sigue] = e

    def maestro(ts):
        for n in ts:
            if ".post_" in n:
                ts[n] = test_especula.a_bf16(-.95 + .3 * test_especula.azar(D))  # Lo que añade cada capa: poco.
        for n, x in ((test_especula.LM + "embed_tokens", 32 * e), ("lm_head", cabeza / 4)):
            z = test_especula.quantize_q4f(x)
            ts |= {n + ".weight_packed": z.qs, n + ".weight_scale": z.sc, n + ".weight_offset": z.zp}

    def selector(ts):
        s = "candidate_selector."
        x = r.standard_normal(ts[s + "predecessor_codebook"].shape)
        x *= 5 / np.linalg.norm(x, axis=1, keepdims=True)
        y = np.empty_like(x)
        y[sigue] = x
        p = np.tile(.1 * e[hueco] / np.linalg.norm(e[hueco]), (x.shape[1], 1))
        ts |= {s + "predecessor_codebook": test_especula.a_bf16(x), s + "successor_codebook": test_especula.a_bf16(y), s + "hidden_projection.weight": test_especula.a_bf16(p)}

    cambia_pesos(d, maestro)
    cambia_pesos(b, selector)


class DeGlimmerConBorrador(DeGlimmer):
    """Con un DFlash-2 que propone varios tokens de una vez: las mismas respuestas, en menos pasadas."""

    @classmethod
    def modelo(cls, d):
        cls.b = os.path.join(cls.tmp.name, "b")
        con_rueda(d, cls.b)
        preparado.prepara(cls.b, LOTE)

    @classmethod
    def mas(cls):
        return ("--borrador", cls.b, *cls.MAS)

    def cuentas(self):
        return [json.loads(s.pide("/health")[1])["borrador"] for s in (self.py, self.osir)]

    def test_acierta(self):
        r = np.random.default_rng(5)
        casos = [("/v1/completions", {"prompt": [int(t) for t in r.integers(0, 390, n)] + [RUEDA[n % 40]], "max_tokens": m, "ignore_eos": True,
                                      **({"temperature": .3 * i, "seed": 7 + i, "top_p": [.9, 1][i % 2], "top_k": [0, 9][i % 2]} if i else {})})
                 for i, n, m in (((0, 3, 40), (0, 40, 24), (1, 23, 16)) if CORTAS else
                                 ((0, 3, 60), (0, 40, 100), (0, 150, 200), (0, 300, 150), (1, 23, 60), (2, 43, 60), (3, 63, 60)))]
        antes = self.cuentas()
        self.comparan(casos)
        luego = self.cuentas()
        van = [{k: b[k] - a[k] for k in a} for a, b in zip(antes, luego)]
        self.assertEqual(van[0], van[1])  # Una a una, hasta las pasadas son las mismas.
        self.assertGreater(van[1]["tokens"], 1.5 * van[1]["pasadas"])
        self.comparan(casos * 2, 8, SIN_COMPARTIDOS)

    def test_no_vale(self):
        """Un borrador que no se sabe usar, o medidas en las que no cabe, se dicen al arrancar."""
        def lanza(*mas, modelo=self.d):
            p = subprocess.run([self.exe, modelo, "--port", "0", "--paralelo", "4", "--contexto", "128", *mas], env=ENV, capture_output=True, text=True, timeout=ESPERA)
            self.assertNotEqual(p.returncode, 0, mas)
            return p.stderr
        with tempfile.TemporaryDirectory() as t:
            v1, sin = os.path.join(t, "v1"), os.path.join(t, "sin")
            shutil.copytree(self.b, v1)
            test_especula.pon(v1, architectures=["DFlashDraftModel"])
            shutil.copytree(self.b, sin, ignore=shutil.ignore_patterns(preparado.NOMBRE))
            self.assertIn("DFlash-2", lanza("--borrador", v1))
            self.assertIn("--prepara", lanza("--borrador", sin))
        self.assertIn("--huecos", lanza("--borrador", self.b, "--huecos", "6"))  # Su bloque es de 6: el token de antes y 5 huecos.
        self.assertIn("--filas", lanza("--borrador", self.b, "--filas", "4"))
        self.assertIn("--atras", lanza("--borrador", self.b, "--atras", "2"))
        self.assertIn("--filas", lanza("--borrador", self.b, "--huecos", "1:5,3", "--filas", "15"))  # Con 16 sí: cuatro que proponen 3.
        self.assertIn("--huecos", lanza("--borrador", self.b, "--huecos", "2:6,3"))  # El mayor tampoco cabe en su bloque.
        for mal in "4:5", "4:5,", ":5,3", "4:,3", "4:5:6,3", "4:5,4:3,1", "3,4:5", "4:0,3", "4:5,0", "0:5,3", "256:5,3", "1:1,2:1,3:1,4:1,1", "4:5, 3", "x":
            with self.subTest(huecos=mal):
                self.assertIn("Uso", lanza("--borrador", self.b, "--huecos", mal))

    def test_prepara_el_borrador(self):
        """Los mismos bytes que preparado.py con las matrices en 4 bits, en 16 y mezcladas. Si falta algo, se dice y no se deja nada escrito."""
        lanza = lambda d: subprocess.run([self.exe, d, "--prepara"], env=ENV, capture_output=True, text=True, timeout=ESPERA)  # noqa: E731
        with tempfile.TemporaryDirectory() as t:
            m = test_especula.glimmer(os.path.join(t, "m"), (LOTE, LOTE))
            q4, q16, ruta = os.path.join(t, "4"), os.path.join(t, "16"), lambda d: os.path.join(d, preparado.NOMBRE)
            test_especula.borrador(q4, m)
            test_especula.borrador(q16, m, q4=False)
            de16 = Checkpoint(q16)

            def en_16(*cuales):
                def pone(ts):
                    for n in cuales:
                        for k in ("_packed", "_scale", "_offset"):
                            del ts[f"{n}.weight{k}"]
                        ts[n + ".weight"] = np.array(de16.tensor(n + ".weight"))
                return pone
            for caso, d, pone in (("4 bits", q4, None), ("16 bits", q16, None), ("la primera en 16", q4, en_16("layers.0.self_attn.q_proj")),
                                  ("alguna en 16", q4, en_16("layers.1.mlp.down_proj", "fc"))):
                with self.subTest(caso):
                    if pone:
                        d = shutil.copytree(d, os.path.join(t, caso))
                        cambia_pesos(d, pone)
                    p = lanza(d)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    suyo = np.fromfile(ruta(d), np.uint8)
                    os.remove(ruta(d))
                    preparado.prepara(d, LOTE)
                    bueno = np.fromfile(ruta(d), np.uint8)
                    os.remove(ruta(d))
                    bueno[56:72], suyo[56:72] = 0, 0  # La suma de la cabecera y la huella de los originales.
                    np.testing.assert_array_equal(suyo, bueno)
            for falta in ("fc.weight", "candidate_selector.predecessor_codebook", "layers.1.mlp_conv.base_kernel", "hidden_norm.weight"):
                with self.subTest(falta=falta):
                    d = shutil.copytree(q16, os.path.join(t, "sin " + falta))
                    cambia_pesos(d, lambda ts: ts.pop(falta))
                    p = lanza(d)
                    self.assertNotEqual(p.returncode, 0)
                    self.assertIn("falta", p.stderr)
                    self.assertNotIn(preparado.NOMBRE, os.listdir(d))


class DeGlimmerConBorradorYVentana(DeGlimmerConBorrador):
    """Más huecos, turnos entre los que leen y los que escriben, y pocas filas por pasada."""

    MAS = ("--huecos", "5", "--atras", "8", "--prisa", "3", "--filas", "32")


class DeGlimmerConBorradorPorTramos(DeGlimmerConBorrador):
    """Los huecos según las peticiones en marcha: 5 con una, 2 con dos o tres y 1 con más. Las respuestas, las de siempre."""

    MAS = ("--huecos", "1:5,3:2,1", "--atras", "8", "--prisa", "3")

    def test_por_tramos(self):
        r = np.random.default_rng(6)
        pide = lambda i, n, **mas: {"prompt": [int(t) for t in r.integers(0, 390, 9 + i)] + [RUEDA[i]], "max_tokens": n, "ignore_eos": True, **mas}  # noqa: E731
        n = 40 if CORTAS else 120
        sola, azar = pide(0, n), pide(1, n//2, temperature=.8, seed=5)

        def por_pasada(cuerpos):
            antes = self.cuentas()[1]
            with ThreadPoolExecutor(len(cuerpos)) as pool:
                salen = [json.loads(t)["choices"][0]["text"] for _, t in pool.map(lambda c: self.osir.pide("/v1/completions", c), cuerpos)]
            luego = self.cuentas()[1]
            return (luego["tokens"] - antes["tokens"]) / (luego["pasadas"] - antes["pasadas"]), salen
        con_una, (texto,) = por_pasada([sola])
        con_semilla, (suyo,) = por_pasada([azar])
        con_seis, textos = por_pasada([sola, azar, *(pide(i, n) for i in range(2, 6))])
        self.assertGreater(con_una, 3)  # Con 2 huecos no pasaría de 3.
        self.assertLessEqual(con_semilla, 2)  # La que tiene que repetirse lleva 1 siempre.
        self.assertLess(con_seis, con_una)
        self.assertEqual(textos[:2], [texto, suyo])


class DeGlimmerConBorradorConserva(DeGlimmerConBorrador, DeGlimmerConserva):
    MAS = ("--conserva", "6", "--atras", "8")


@unittest.skipUnless(HAY and not SIN_GPU, "falta la biblioteca de lotes, el compilador o una GPU")
class SinReleer(unittest.TestCase):
    """`--sin-releer`: al devolver una respuesta como texto, el modelo sigue desde los tokens que escribió y no desde los que salen de volver a partirla. Aquí escribe
    letra a letra lo que el tokenizador junta en sílabas. Lo que debe salir se pide a otro servidor, dándole esos tokens uno a uno."""

    LETRAS = "cionpar selfgu"
    CONTEXTO = 512

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        d, b = os.path.join(cls.tmp.name, "m"), os.path.join(cls.tmp.name, "b")
        os.makedirs(d)
        escribe(entrena(QWEN35, True, 400), d)
        cls.tok = texto.abre(d, os.environ.get("TEXTO", texto.LIB))
        cls.rueda = [cls.tok.codifica(c)[0] for c in cls.LETRAS]
        test_especula.RNG = np.random.default_rng(7)
        con_rueda(d, b, rueda=cls.rueda)
        with open(os.path.join(d, "generation_config.json"), "w") as f:
            json.dump({"eos_token_id": [401, 402]}, f)
        preparado.prepara(d, LOTE)
        preparado.prepara(b, LOTE)
        cls.exe, cls.d = compila(cls.tmp.name), d
        orden = [cls.exe, d, "--port", "0", "--paralelo", "2", "--contexto", str(cls.CONTEXTO), "--comparte", "0", "--conserva", "4", "--atras", "128", "--borrador", b]
        cls.con, cls.sin = Servidor([*orden, "--sin-releer"]), Servidor(orden)
        cls.addClassCleanup(cls.con.cierra)
        cls.addClassCleanup(cls.sin.cierra)

    def pide(self, s, prompt, n, **mas):
        estado, r = s.pide("/v1/completions", {"prompt": prompt, "max_tokens": n, "ignore_eos": True, **mas})
        self.assertEqual(estado, 200, r)
        r = json.loads(r)
        return r["choices"][0]["text"], r["usage"]["prompt_tokens"], r["usage"]["prompt_tokens_details"]["cached_tokens"]

    def turno(self, dice, n):
        """Una respuesta de n letras. Devuelve el texto entero hasta ahí y sus tokens."""
        antes = self.tok.codifica(dice) + self.rueda[:1]
        sale = (2 * n * self.LETRAS)[1:n + 1]
        for s in (self.con, self.sin):
            self.assertEqual(self.pide(s, antes, n)[0], sale)
        return dice + self.LETRAS[0] + sale, antes + [self.rueda[(1 + i) % len(self.rueda)] for i in range(n)]

    def compara(self, texto, tokens, leidos, n=24, **mas):
        """Con la opción, `texto` se lee como `tokens`, y de ellos solo se leen los que no estaban. Sin ella, como los del tokenizador."""
        sale, son, sabia = self.pide(self.con, texto, n, **mas)
        self.assertEqual((sale, son), self.pide(self.sin, tokens, n, **mas)[:2])
        self.assertEqual(son, len(tokens))
        self.assertEqual(son - sabia, leidos)

    def test_sigue(self):
        # El primer mensaje nuevo, más largo que lo que se corre: al moverlo pisa su propio sitio.
        larga = " y después otra cosa: " + " ".join(map(str, range(100, 130))) + "\n"
        for i, (dice, cola, n) in enumerate((("la tabla de los datos: ", larga, 60), ("un número 12345 y ", "\n\ndime más", 90), ("x", ".", 33))):
            texto, suyos = self.turno(dice, n)
            canon = self.tok.codifica(texto + cola)
            self.assertLess(len(self.tok.codifica(texto)), len(suyos) - 8)  # Si no, no se prueba nada.
            # El último que escribió no lo ha leído: desde ahí mandan los del tokenizador, que empiezan donde acabe uno de los suyos.
            de, resto = len(suyos) - 1, None
            while resto is None:
                va = self.tok.texto(suyos[:de])
                resto = next((canon[k:] for k in range(len(canon)) if self.tok.texto(canon[:k]) == va), None)
                de -= resto is None
            self.assertGreater(de, len(suyos) - 6)
            self.compara(texto + cola, suyos[:de] + resto, len(resto))
            # Y sin la opción se relee casi toda la respuesta.
            _, son, sabia = self.pide(self.sin, texto + cola, 4)
            self.assertEqual(son, len(canon))
            self.assertGreater(son - sabia, len(resto) + 8, i)

    def test_lo_que_cambia(self):
        """Un cambio en medio de la respuesta: hasta ahí, los suyos, y después los del tokenizador."""
        texto, suyos = self.turno("cambia esto: ", 70)
        corte = len(texto) - 30
        otro = texto[:corte] + "#" + texto[corte + 1:]
        canon = self.tok.codifica(otro)
        k = next(k for k in range(len(canon)) if "#" in self.tok.texto(canon[:k + 1]))
        de = len(suyos) - 30
        while self.tok.texto(suyos[:de]) != self.tok.texto(canon[:k]):
            de, k = (de - 1, k) if len(self.tok.texto(suyos[:de])) > len(self.tok.texto(canon[:k])) else (de, k - 1)
        self.compara(otro, suyos[:de] + canon[k:], len(canon) - k)

    def test_no_cabe(self):
        """Si con los suyos ya no cabría lo que se pide escribir, se leen los del tokenizador."""
        texto, suyos = self.turno("no cabe: ", 200)
        canon = self.tok.codifica(texto + "!")
        n = self.CONTEXTO - len(suyos) + 1
        self.assertGreater(self.CONTEXTO - n, len(canon) + 50)
        self.compara(texto + "!", suyos[:-1] + self.tok.codifica(self.LETRAS[200 % len(self.LETRAS)] + "!"), 2, n - 2)  # Con sitio para los suyos, sí.
        self.assertEqual(self.pide(self.con, texto + "!", n)[:2], (self.pide(self.sin, canon, n)[0], len(canon)))

    def test_no_vale(self):
        p = subprocess.run([self.exe, self.d, "--port", "0", "--sin-releer"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--sin-releer pide --conserva", p.stderr)


class _PorPaginas:
    """Con la memoria de las conversaciones por páginas (lib/llm/paginas.osir), frente a sirve.py también con ellas: todo lo de antes, igual. Las de una
    tarjeta de verdad son de 2 MiB, demasiado para estos modelos: aquí son las del driver simulado, de 4 KiB o, donde el sistema no las tiene, de 16."""

    MAS, CABEN = ("--conserva", "6", "--atras", "8", "--filas", "32"), 600
    GRANO = max(4096, os.sysconf("SC_PAGESIZE"))

    @classmethod
    def setUpClass(cls):
        if SIN_GPU or not os.environ.get("OSIR_CUDA_DRIVER"):
            raise unittest.SkipTest("requiere el driver simulado")
        super().setUpClass()

    @classmethod
    def lanzan(cls, orden_py, orden, medidas, **entorno):
        cls.orden_py, cls.orden, cls.medidas = orden_py, orden, medidas
        # Las páginas de sirve.py van con el recorrido en Python.
        cls.entorno = entorno | {"OSIR_PASO": "python", "OSIR_FAKE_CUDA_GRANO": str(cls.GRANO), "OSIR_FAKE_CUDA_MEM": str(820 << 20)}
        cls.py = cls.con(cls.CABEN, orden_py)
        cls.addClassCleanup(cls.py.cierra)
        cls.osir = cls.con(cls.CABEN, orden)
        cls.addClassCleanup(cls.osir.cierra)

    @staticmethod
    def paginas(s):
        """Las que dice que tiene, sus KiB y las que pide una conversación con el contexto entero."""
        m = re.search(r"va por páginas: (\d+) de (\d+) KiB, y una con el contexto entero pide (\d+)", "".join(s.dicho))
        return m and tuple(map(int, m.groups()))

    @classmethod
    def con(cls, n, orden):
        """Un servidor con justo `n` páginas. Cuántas salen depende de sus pesos y de lo que deja libre cada programa: antes se arranca otro para verlo."""
        libre = int(cls.entorno["OSIR_FAKE_CUDA_MEM"])
        for _ in range(2):
            s = Servidor([*orden, *cls.medidas], **cls.entorno | {"OSIR_FAKE_CUDA_MEM": str(libre)})
            if not (hay := cls.paginas(s)) or hay[0] == n:
                break
            s.cierra()
            libre -= (hay[0] - n) * hay[1] << 10
        if not hay or hay[0] != n:
            s.cierra()
            raise AssertionError(f"no salen {n} páginas: {''.join(s.dicho)}")
        return s

    def test_pocas_paginas(self):
        """Con sitio para una conversación y poco más: las que no caben esperan aunque no se llegue a --paralelo, y todas acaban con las respuestas de siempre,
        también las que comparten un principio, siguen una guardada o cambian algo de ella."""
        una = self.paginas(self.osir)[2]
        self.assertEqual(una, self.paginas(self.py)[2])
        r = np.random.default_rng(31)
        nuevos = lambda n: [int(t) for t in r.integers(0, 390, n)]  # noqa: E731
        pide = lambda ids, n, i: ("/v1/completions", {"prompt": ids, "max_tokens": n, "ignore_eos": True, "temperature": 1, "seed": i + 1})  # noqa: E731

        def a_la_vez(s, casos):
            """Las respuestas, y cuántas se han visto en marcha y esperando."""
            with ThreadPoolExecutor(len(casos)) as ex:
                van, vistas = [ex.submit(s.pide, *c) for c in casos], set()
                while not all(v.done() for v in van):
                    h = json.loads(s.pide("/health")[1])
                    vistas.add((h["en_marcha"], h["esperan"]))
                    time.sleep(0.005)
                return [v.result() for v in van], vistas
        sin = Servidor([*self.orden, *self.medidas], **self.entorno | {"OSIR_PAGINAS": "0"})
        self.addCleanup(sin.cierra)
        self.assertNotIn("páginas", "".join(sin.dicho))
        pocas = []
        for orden in (self.orden_py, self.orden):
            pocas.append(self.con(una + una // 4, orden))
            self.addCleanup(pocas[-1].cierra)
        largas = [pide(nuevos(380 if CORTAS else 300), 20 if CORTAS else 100, i) for i in range(2)]  # Las dos no caben: 400 cada una.
        buenas = [a_la_vez(s, largas) for s in (*pocas, sin)]
        self.assertEqual(buenas[0][0], buenas[2][0])
        self.assertEqual(buenas[1][0], buenas[2][0])
        for quien, (_, vistas), s in zip(("sirve.py", "osir-llm"), buenas, pocas):
            self.assertEqual(max(m for m, _ in vistas), 1, (quien, vistas, s.dicho))
            self.assertIn((1, 1), vistas, quien)
        self.assertEqual(max(m for m, _ in buenas[2][1]), 2)

        largo, n, turnos, limite = (70, 4, 2, 5) if CORTAS else (140, 6, 3, 9)
        comun = nuevos(largo)
        charlas = [comun + nuevos(3 + 4 * i) for i in range(n)]
        for turno in range(turnos):
            casos = [pide(ids, limite, i) for i, ids in enumerate(charlas)]
            for s in pocas:
                comparan(self, (sin, s), casos, n, SIN_COMPARTIDOS)
            charlas = [ids[:-6] + nuevos(9) if i % 3 == 2 else ids + nuevos(4) for i, ids in enumerate(charlas)]
        for s in pocas:  # Lo que tenía cada una ha vuelto: cabe otra con el contexto entero.
            self.assertEqual(s.pide(*pide(nuevos(self.CONTEXTO - 5), 5, 0))[0], 200)

    def test_vuelve_atras(self):
        """Un turno que cambia lo del final sigue en la misma conversación, que relee solo eso, con lo ya leído contado como en Python."""
        r = np.random.default_rng(32)
        ids = [int(t) for t in r.integers(0, 390, 200)]
        casos = [("/v1/completions", {"prompt": ids[:n] + [int(t) for t in r.integers(0, 390, m)], "max_tokens": 4, "ignore_eos": True, "temperature": 1, "seed": 5})
                 for n, m in ((200, 0), (198, 6), (197, 0), (150, 9))]
        usan = [json.loads(x)["usage"]["prompt_tokens_details"]["cached_tokens"] for _, x in self.comparan(casos)]
        self.assertGreater(min(usan[1:3]), 150)


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class DeGlimmerPorPaginas(_PorPaginas, DeGlimmerConserva):
    pass


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class DeGlimmerConBorradorPorPaginas(_PorPaginas, DeGlimmerConBorradorConserva):
    MAS = (*_PorPaginas.MAS, "--huecos", "5")

    @classmethod
    def modelo(cls, d):
        cls.b = os.path.join(cls.tmp.name, "b")
        con_rueda(d, cls.b)
        test_especula.pon(cls.b, layer_types=["sliding_attention"] * 2)  # Con una capa que lo guarda todo no se usan.
        preparado.prepara(cls.b, LOTE)


class _EnLaRAM(_PorPaginas):
    """Con `--ram`, la conversación que se cierra para hacer sitio duerme en el host, y su turno siguiente la despierta. Tres servidores: con páginas para todas, con sitio
    para una y con el mismo sitio y `--ram`. Los tres contestan lo mismo, y el tercero relee como el primero. Con el contexto corto, casi todo lo suyo son los anillos: una
    conversación de treinta tokens ya ocupa casi lo que una entera."""

    MAS, CONTEXTO, SON = ("--conserva", "9", "--atras", "8", "--filas", "32"), 128, 5 if CORTAS else 8
    test_prefijo = test_pocas_paginas = test_vuelve_atras = None

    @classmethod
    def lanzan(cls, orden_py, orden, medidas, **entorno):
        cls.orden, cls.medidas = orden, medidas
        cls.entorno = entorno | {"OSIR_FAKE_CUDA_GRANO": str(cls.GRANO), "OSIR_FAKE_CUDA_MEM": str(820 << 20)}
        cls.osir = cls.con(cls.CABEN, orden)
        cls.addClassCleanup(cls.osir.cierra)
        una = cls.paginas(cls.osir)[2]
        with ThreadPoolExecutor(2) as ex:
            van = [ex.submit(cls.con, una + una // 4, [*orden, *mas]) for mas in ((), ("--ram", "256"))]
            for v in van:
                if not v.exception():
                    cls.addClassCleanup(v.result().cierra)
            cls.pocas, cls.ram = (v.result() for v in van)

    @staticmethod
    def salud(s, que="ram"):
        return json.loads(s.pide("/health")[1]).get(que)

    def pide(self, s, ids, n, i):
        estado, t = s.pide("/v1/completions", {"prompt": ids, "max_tokens": n, "ignore_eos": True, "temperature": 1, "seed": i + 1})
        self.assertEqual(estado, 200, t)
        t = json.loads(t)
        return t["choices"][0]["text"], t["usage"]["prompt_tokens_details"]["cached_tokens"]

    def piden(self, servidores, *a):
        with ThreadPoolExecutor(len(servidores)) as ex:
            return list(ex.map(lambda s: self.pide(s, *a), servidores))

    def nuevos(self, r, n):
        """La mitad de las veces acaban donde el borrador acierta."""
        ids = [int(t) for t in r.integers(0, 390, n)]
        return ids[:-1] + [RUEDA[ids[-1] % 40]] if r.integers(2) else ids

    def test_turnos(self):
        """Varias conversaciones, de una en una y salteadas. En las pocas páginas solo cabe la última."""
        r, tres = np.random.default_rng(41), (self.osir, self.pocas, self.ram)
        self.assertGreater(self.salud(self.ram)["caben"], self.SON)
        self.assertIsNone(self.salud(self.pocas))
        comun, antes, van = self.nuevos(r, 20), self.salud(self.ram), {id(s): self.salud(s, "borrador") or {} for s in tres}
        propone = lambda s: {k: v - van[id(s)][k] for k, v in (self.salud(s, "borrador") or {}).items()}  # noqa: E731
        charlas, leidos = [comun * (i % 2) + self.nuevos(r, (24, 12)[i % 2] + 5 * i) for i in range(self.SON)], [0, 0, 0]
        for turno in range(3):
            for i in (int(x) for x in r.permutation(self.SON)):
                # Tras escribir uno solo, el turno siguiente parte justo de la última posición que duerme; y si escribe varios, se ve si algo ha cambiado.
                salen = self.piden(tres, charlas[i], (1, 5)[(turno + i) % 2], i)
                self.assertEqual(len({t for t, _ in salen}), 1, (turno, i, salen))
                if turno:
                    leidos = [x + len(charlas[i]) - y for x, (_, y) in zip(leidos, salen)]
                # Unas siguen por donde iban, otras cambian lo del final y otras vuelven atrás más de lo que recuerdan las capas con ventana.
                charlas[i] = charlas[i] + self.nuevos(r, 3 + turno) if i % 4 < 2 else charlas[i][:-(4 if i % 4 == 2 else 20)] + self.nuevos(r, 9)
        self.assertEqual(propone(self.ram), propone(self.osir))
        ahora = self.salud(self.ram)
        self.assertGreater(ahora["guardadas"], antes["guardadas"] + self.SON)
        self.assertGreater(ahora["vueltas"], antes["vueltas"] + self.SON)
        self.assertLess(leidos[2], .6 * leidos[1], leidos)
        self.assertLessEqual(leidos[2], leidos[0] + 4 * self.SON, leidos)

    def test_a_la_vez(self):
        """Con cuatro clientes: las que esperan sitio, las que duermen y las que despiertan se cruzan."""
        r = np.random.default_rng(42)
        comun = self.nuevos(r, 30)
        charlas = [comun * (i % 3 == 0) + self.nuevos(r, 14 + 5 * i) for i in range(self.SON)]

        def todas(s):
            with ThreadPoolExecutor(4) as ex:
                return [t for t, _ in ex.map(lambda i: self.pide(s, charlas[i], 3, i), range(self.SON))]
        for turno in range(2 if CORTAS else 4):
            with ThreadPoolExecutor(2) as ex:
                a, b = ex.map(todas, (self.osir, self.ram))
            self.assertEqual(a, b, turno)
            charlas = [x[:-5] + self.nuevos(r, 9) if i % 3 == 2 else x + self.nuevos(r, 4) for i, x in enumerate(charlas)]
        self.assertGreater(self.salud(self.ram)["vueltas"], 0)

    def test_llena(self):
        """Con sitio para pocas en la RAM se pierde la que lleva más tiempo dormida, y contestan lo mismo."""
        cada = int(re.search(r"de hasta (\d+) MiB cada una", "".join(self.ram.dicho)).group(1))
        s = self.con(self.paginas(self.ram)[0], [*self.orden, "--ram", str(cada * 11)])  # Nueve, que en la tarjeta ya se cuentan, y dos.
        self.addCleanup(s.cierra)
        self.assertEqual(self.salud(s)["caben"], 2)
        r = np.random.default_rng(43)
        charlas = [self.nuevos(r, 25 + 4 * i) for i in range(self.SON)]
        for turno in range(2 if CORTAS else 4):
            # De la segunda a la última y otra vez las dos últimas: unas siguen dormidas y otras ya no están.
            for i in [*range(self.SON), self.SON - 2, self.SON - 1][turno:]:
                a, b = self.piden((s, self.osir), charlas[i], 2, i)
                self.assertEqual(a[0], b[0], (turno, i))
                charlas[i] = charlas[i] + self.nuevos(r, 3)
        self.assertGreater(self.salud(s)["vueltas"], 0)

    def test_no_hace_nada(self):
        """Sin sitio para ninguna, o sin páginas, lo dice y sigue."""
        for mas, entorno, dice in ((["--ram", "1"], {}, "hacen falta al menos"), (["--ram", "64"], {"OSIR_PAGINAS": "0"}, "no hace nada"), (["--ram", "64", "--cpu"], {}, "no hace nada")):
            s = Servidor([*self.orden, *self.medidas, *mas], **self.entorno | entorno)
            try:
                self.assertIn(dice, "".join(s.dicho))
                self.assertIsNone(self.salud(s))
            finally:
                s.cierra()
        p = self.lanza_uno(self.orden, "--ram", "mucha")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Uso", p.stderr)


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class DeGlimmerEnLaRAM(_EnLaRAM, _Glimmer, unittest.TestCase):
    pass


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class DeGlimmerConBorradorEnLaRAM(_EnLaRAM, _Glimmer, unittest.TestCase):
    """Con un borrador, que también duerme: propone lo mismo que si no se hubiera ido."""

    MAS, CONTEXTO, CABEN = (*_EnLaRAM.MAS, "--huecos", "5"), 256, 2400  # Con menos, sus anillos, de 512 posiciones y lo que ve, no compensan y no hay páginas.
    mas = classmethod(DeGlimmerConBorrador.mas.__func__)

    @classmethod
    def modelo(cls, d):
        cls.b = os.path.join(cls.tmp.name, "b")
        con_rueda(d, cls.b, suya=(4, 2, 64) if cls.GRANO == 4096 else (4, 4, 128))  # Con páginas de 16 KiB, la caché de uno pequeño no llega a dos.
        test_especula.pon(cls.b, layer_types=["sliding_attention"] * 2)
        preparado.prepara(cls.b, LOTE)


class DeGlimmerTensor(DeGlimmerConBorrador):
    """Con los núcleos tensor de una GPU de NVIDIA, y los dos modelos de la forma de los publicados. Sin una, dice que no puede."""

    TENSOR = "productos,atencion"

    @classmethod
    def modelo(cls, d):
        cls.b = os.path.join(cls.tmp.name, "b")
        con_rueda(d, cls.b, mma_gpu.FORMA, FORMA_BLOQUE)
        preparado.prepara(cls.b, LOTE)

    @classmethod
    def setUpClass(cls):
        if sys.platform == "darwin" or SIN_GPU:
            raise unittest.SkipTest("requiere una GPU de NVIDIA, o su driver simulado")
        super().setUpClass()

    @classmethod
    def lanzan(cls, orden_py, orden, medidas, **entorno):
        super().lanzan(orden_py, [*orden, "--tensor", cls.TENSOR], medidas, **entorno, OSIR_TENSOR=cls.TENSOR)

    def test_huecos_de_serie(self):
        """Sin --huecos se propone como con `1:5,5:4,3` si cabe en lo que se pide y, si no, 3. Los textos son los mismos."""
        r = np.random.default_rng(8)
        pide = [{"prompt": [int(t) for t in r.integers(0, 390, 9 + i)] + [RUEDA[i]], "max_tokens": 24, "ignore_eos": True} for i in range(4)]

        def cuenta(*mas, varias=True):
            s = Servidor([self.exe, self.d, "--port", "0", "--contexto", "256", "--borrador", self.b, "--tensor", self.TENSOR, *mas], **self.entorno)
            try:
                suyo = lambda: json.loads(s.pide("/health")[1])["borrador"]  # noqa: E731
                textos, antes = [json.loads(s.pide("/v1/completions", pide[0])[1])["choices"][0]["text"]], suyo()
                textos.append(json.loads(s.pide("/v1/completions", pide[1])[1])["choices"][0]["text"])
                luego = suyo()
                if varias:
                    with ThreadPoolExecutor(4) as pool:
                        textos += [json.loads(t)["choices"][0]["text"] for _, t in pool.map(lambda c: s.pide("/v1/completions", c), pide)]
                return textos, {k: luego[k] - antes[k] for k in luego}
            finally:
                s.cierra()

        tabla, tres = ("--huecos", "1:5,5:4,3"), ("--huecos", "3")
        with ThreadPoolExecutor(3) as pool:
            serie, con_tabla, con_tres = pool.map(lambda mas: cuenta("--paralelo", "4", *mas), ((), tabla, tres))
            # Con una sola hacen falta 6 filas para la tabla. Y detrás tienen que caber los 5 que puede proponer.
            justas, pocas, justo, corto = pool.map(lambda mas: cuenta("--paralelo", "1", *mas, varias=False),
                                                   (("--filas", "6"), ("--filas", "5"), ("--atras", "5"), ("--atras", "4")))
        self.assertEqual(serie, con_tabla)
        self.assertEqual(con_tabla[0], con_tres[0])
        self.assertLess(con_tabla[1]["pasadas"], con_tres[1]["pasadas"])
        self.assertEqual([x[0] for x in (justas, pocas, justo, corto)], [serie[0][:2]]*4)
        self.assertEqual([x[1]["pasadas"] for x in (justas, pocas, justo, corto)], [x[1]["pasadas"] for x in (serie, con_tres, serie, con_tres)])

    @unittest.skipUnless(os.environ.get("OSIR_CUDA_DRIVER"), "cuenta la memoria del driver simulado")
    def test_paneles_y_memoria(self):
        """Los pesos se recolocan en la tarjeta, de matriz en matriz, sin que ninguna se quede allí dos veces. Si no hay sitio para hacerlo, van como vienen.
        Las respuestas son siempre las mismas."""
        pide = {"prompt": [5, 9, 300, 41, 7], "max_tokens": 12, "ignore_eos": True}
        salen, quedan = {}, {}
        with open(os.path.join(self.d, "config.json")) as f:
            capas = (c := json.load(f)).get("text_config", c)["num_hidden_layers"]
        with tempfile.TemporaryDirectory() as t:
            # Los pesos, y un sitio libre más pequeño que la primera matriz.
            justa = -(-os.path.getsize(os.path.join(self.d, preparado.NOMBRE)) >> 21 << 21) + (1 << 20)
            for caso, mas in {"filas": {"OSIR_PANELES": "0"}, "paneles": {}, "no caben": {"OSIR_FAKE_CUDA_MEM": str(justa)}}.items():
                f = os.path.join(t, caso)
                s = Servidor([*self.orden, *self.medidas], OSIR_FAKE_CUDA_RESERVA=f, OSIR_TRACE_LOTE="1", **mas)
                try:
                    dicho = "".join(s.dicho)
                    with open(f) as reservas:
                        quedan[caso] = [int(x) for x in reservas]
                    self.assertEqual("en la tarjeta no caben" in dicho, caso == "no caben", dicho)
                    self.assertEqual(re.findall(r"osir lote: (\d+) kernels en la GPU .*?, (\d+) en la CPU", dicho),
                                     [("1", "0")]*(4*capas + 1) if caso == "paneles" else [], dicho)
                    estado, r = s.pide("/v1/completions", pide)
                    self.assertEqual(estado, 200, r)
                    salen[caso] = json.loads(r)["choices"]
                finally:
                    s.cierra()
        self.assertLessEqual(quedan["paneles"][-1], quedan["filas"][-1])
        self.assertEqual(salen["paneles"], salen["filas"])
        self.assertEqual(salen["no caben"], salen["filas"])


class DeGlimmerTensorDoce(DeGlimmerTensor):
    TENSOR, MAS = "productos,doce,atencion", ("--atras", "8")


class DeGlimmerTensorUnidasOcho(DeGlimmerTensor):
    """Las cuentas unidas desde 128 filas y la entrada en 8 bits desde 32."""

    TENSOR = "productos,atencion,unidas,ocho"


REAL = os.path.expanduser(os.environ.get("MODELO", "~/modelos/qwen35-08b-osir"))


class Parches(unittest.TestCase):
    """`--edicion` y `--parche`: los mismos tokens que qwen35.py con los mismos ficheros, matriz a matriz."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.d = os.path.join(cls.tmp.name, "m")
        _modelo(cls.d)
        cls.exe = compila(cls.tmp.name)
        subprocess.run([cls.exe, cls.d, "--prepara"], env=ENV, capture_output=True, check=True, timeout=ESPERA)
        with open(os.path.join(RAIZ, "engine", "osir.json")) as f:
            suyas = {x["name"]: x.get("sources") or [x["source"]] for x in json.load(f)["libraries"]}
        cls.libs = [os.path.join(cls.tmp.name, f"{n}{EXT}") for n in ("llm_gemv", "llm_decode", "llm_edicion")]
        for lib, n in zip(cls.libs, ("llm_gemv", "llm_decode", "llm_edicion")):
            with open(lib + ".osir", "w") as sale:
                sale.write(f"module osir.{n} v1\n")
                for ruta in suyas[n]:
                    with open(os.path.join(RAIZ, "engine", ruta)) as f:
                        sale.write(re.sub(r"(?m)^module .*$", "", f.read()))
            subprocess.run([OSIRC, "build-lib", "--advice=off", "--threads=4", lib + ".osir", "-o", lib], check=True, capture_output=True, timeout=600)
        R = np.random.default_rng(3)
        cls.prompts = [[int(t) for t in R.integers(0, 390, n)] for n in (1, 7, 40)]
        cls.tok = texto.abre(cls.d, os.environ.get("TEXTO", texto.LIB))
        cls.base = cls.referencia(None)

    @classmethod
    def referencia(cls, npz):
        """Los tokens de qwen35.py, el de más puntos cada vez, con los parches puestos."""
        m = qwen35.Qwen35(cls.d, cls.libs[0], cls.libs[1], contexto=CONTEXTO)
        cls.m = m
        if npz:
            parche.aplica_parche(m, parche.combina_parches(npz), cls.libs[2])
        sale = []
        for p in cls.prompts:
            m.reinicia()
            for t in p:
                lg = m.paso(t)
            ts = []
            for _ in range(8):
                ts.append(int(np.argmax(lg)))
                lg = m.paso(ts[-1])
            sale.append(ts)
        return sale

    def escribe(self, nombre, p):
        ruta = os.path.join(self.tmp.name, f"{nombre}.npz")
        p.guarda(ruta)
        return ruta

    def comprueba(self, rutas, *mas, cambia=True, opcion="--parche"):
        espera = self.referencia(rutas)
        if cambia:
            self.assertNotEqual(espera, self.base, "el parche no cambia nada: la prueba no prueba")
        s = Servidor([self.exe, self.d, "--port", "0", "--paralelo", "4", "--contexto", str(CONTEXTO), *(x for r in rutas for x in (opcion, r)), *mas])
        try:
            with ThreadPoolExecutor(4) as pool:
                r = list(pool.map(lambda p: s.pide("/v1/completions", {"prompt": p, "max_tokens": 8, "ignore_eos": True, "temperature": 0}), self.prompts))
            self.assertEqual([json.loads(t)["choices"][0]["text"] for _, t in r], [self.tok.texto(ts) for ts in espera])
        finally:
            s.cierra()

    def cambio(self, nombre, filas, cols, escala, semilla, forma):
        R = np.random.default_rng(semilla)
        if forma == "rango":
            return parche.Parche(tensores={nombre: (R.normal(0, escala, (filas, 3)), R.normal(0, 1, (3, cols)))})
        n = max(1, filas // 3)
        return parche.Parche(filas={nombre: (R.permutation(filas)[:n], R.normal(0, 2 * escala, (n, cols)))})

    def test_cada_matriz(self):
        """Un parche con todas, y uno por cada una, de rango bajo y por filas."""
        self.referencia(None)
        mapa = {n: (filas, mat.shape[1]) for n, (mat, _, filas) in edicion.mapa_qwen35(self.m).items()}
        self.assertGreaterEqual({re.sub(r"\d+", "N", n) for n in mapa},
                                {"lm_head", "layers.N.mlp.gate_proj", "layers.N.mlp.up_proj", "layers.N.mlp.down_proj", "layers.N.gdn.in_proj_z", "layers.N.attn.v_proj"})
        vistas, rutas = set(), []
        for i, (n, (filas, cols)) in enumerate(sorted(mapa.items())):
            clase = re.sub(r"\d+", "N", n)
            if clase not in vistas:
                vistas.add(clase)
                rutas += [(self.escribe(f"m{i}{f}", self.cambio(n, filas, cols, 0.3, i, f)),) for f in ("rango", "filas")]
        filas, cols = self.m.embed.shape
        rutas.append((self.escribe("embed", self.cambio("embed_tokens", filas, cols, 0.3, 99, "filas")),))
        todas = parche.combina_parches([r for (r,) in rutas])
        rutas.append((self.escribe("todas", todas),))
        rutas.append(tuple(r for (r,) in rutas[:4]))  # Varios a la vez se suman.
        for r in rutas:
            with self.subTest(parche=[os.path.basename(x) for x in r]):
                self.comprueba(list(r), cambia=False)
        self.comprueba(list(rutas[-2]))
        self.comprueba(list(rutas[-2]), "--cpu")

    def test_vectores(self):
        self.referencia(None)
        R = np.random.default_rng(8)
        mapa = {n: x[k] if isinstance(x, dict) else getattr(x, k) for n, (x, k) in parche.mapa_vectores_qwen35(self.m).items()}
        vs = {n: R.normal(0, 0.2, v.shape).astype(np.float32) * np.abs(np.asarray(v, np.float32)).mean() for n, v in mapa.items()}
        # `norm` es otro nombre de la última: con los dos a la vez, Python se queda con uno y aquí se suman.
        self.comprueba([self.escribe("vectores", parche.Parche(vectores={n: v for n, v in vs.items() if n != "norm"}))])
        for n in {re.sub(r"\d+", "N", n): n for n in vs}.values():
            with self.subTest(vector=n):
                self.comprueba([self.escribe("vector", parche.Parche(vectores={n: 4 * vs[n]}))], cambia=False)

    def test_edicion(self):
        self.referencia(None)
        mat, _, filas = edicion.mapa_qwen35(self.m)["layers.0.mlp.down_proj"]
        R = np.random.default_rng(5)
        ed = edicion.Edicion()
        ed.añade("layers.0.mlp.down_proj", R.normal(0, 1, (filas, 2)), R.normal(0, 1, (2, mat.shape[1])))
        ruta = os.path.join(self.tmp.name, "edicion.npz")
        ed.guarda(ruta)
        self.comprueba([ruta], opcion="--edicion")

    def test_no_vale(self):
        self.referencia(None)
        mat, _, filas = edicion.mapa_qwen35(self.m)["layers.0.mlp.down_proj"]
        a, bt = np.ones((filas, 1), np.float32), np.ones((1, mat.shape[1]), np.float32)
        meta = np.array(json.dumps({"formato": 2}))
        malos = [("no.npz", None, "no se puede leer"),
                 ("otra", {"meta": meta, "a:layers.0.mlp.otra": a, "bt:layers.0.mlp.otra": bt}, "layers.0.mlp.otra: el modelo no tiene esa matriz"),
                 ("mide", {"meta": meta, "a:layers.0.mlp.down_proj": a[1:], "bt:layers.0.mlp.down_proj": bt}, "layers.0.mlp.down_proj: no mide"),
                 ("nan", {"meta": meta, "a:layers.0.mlp.down_proj": a * np.float32(np.nan), "bt:layers.0.mlp.down_proj": bt}, "no son finitos"),
                 ("sin_bt", {"meta": meta, "a:layers.0.mlp.down_proj": a}, "no es una edición"),
                 ("sin_meta", {"a:layers.0.mlp.down_proj": a, "bt:layers.0.mlp.down_proj": bt}, "no es una edición"),
                 ("formato", {"meta": np.array(json.dumps({"formato": 9}))}, "no es una edición"),
                 ("fila", {"meta": meta, "fi:lm_head": np.array([10**6]), "fd:lm_head": np.ones((1, mat.shape[0]), np.float32)}, "lm_head: no mide"),
                 ("dos", {"meta": meta, "fi:lm_head": np.array([3, 3]), "fd:lm_head": np.ones((2, mat.shape[0]), np.float32)}, "filas repetidas"),
                 ("vector", {"meta": meta, "v:layers.0.nada.weight": np.ones(4, np.float32)}, "el modelo no tiene"),
                 ("canales", {"meta": meta, "cm_g:0": np.ones((1, 4), np.float32)}, "añade canales"),
                 ("exacto", {"meta": meta, "xi:lm_head": np.zeros(1, np.uint32), "xv:lm_head": np.zeros(1, np.uint8)}, "parche_exacto.py"),
                 ("tokens", {"meta": np.array(json.dumps({"formato": 2, "tokens_nuevos": {"401": "<ñ€😀>"}}))}, "los textos de algunos tokens")]
        for nombre, d, dice in malos:
            with self.subTest(que=nombre):
                ruta = os.path.join(self.tmp.name, nombre)
                if d is not None:
                    ruta += ".npz"
                    np.savez(ruta, **d)
                r = subprocess.run([self.exe, self.d, "--parche", ruta, "--port", "0"], env=ENV, capture_output=True, text=True, timeout=ESPERA)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn(dice, r.stderr)
                self.assertEqual(r.stderr.count("osir-llm:"), 1, r.stderr)
        with open(os.path.join(self.tmp.name, "basura.npz"), "wb") as f:
            f.write(b"PK\x05\x06" + b"\xff" * 18)
        with open(ruta, "rb") as f:
            bien = f.read()
        R = np.random.default_rng(1)
        for i in range(60):  # Un fichero roto da un error, no un acceso fuera de sitio.
            x = bytearray(bien if i else open(os.path.join(self.tmp.name, "basura.npz"), "rb").read())
            for _ in range(i % 5 + 1 if i else 0):
                x[R.integers(len(x))] = R.integers(256)
            with open(ruta, "wb") as f:
                f.write(x[:len(x) - (int(R.integers(len(x))) if i % 7 == 3 else 0)])
            r = subprocess.run([self.exe, self.d, "--parche", ruta, "--port", "0"], env=ENV, capture_output=True, text=True, errors="replace", timeout=ESPERA)
            self.assertEqual(r.returncode, 2, r.stderr)


class Calculadora(unittest.TestCase):
    """`--calculadora`, con el Qwen3.5 de verdad: uno al azar no escribe cuentas. Las que hace la comprueba engine/test_calculadora.py."""

    CUENTAS = [f"Work out step by step, one equation per line, writing the whole calculation before each equals sign: a shop sells {a} boxes at {b} dollars "
               f"each and gives back 2/3 of {c} dollars. What is the total?" for a, b, c in ((137, "23.45", "1,250"), (89, "17.2", "410"), (412, "0.35", "77"), (23, "19.99", "1,000"))]

    @unittest.skipUnless(HAY and os.path.exists(os.path.join(REAL, "embed_tokens.qs.npy")), "requiere el Qwen3.5 de verdad en MODELO")
    def test_cuentas(self):
        with tempfile.TemporaryDirectory() as t:
            exe, d = compila(t), os.path.join(t, "m")
            shutil.copytree(REAL, d, copy_function=os.symlink, ignore=shutil.ignore_patterns("preparado.pesos*"))
            subprocess.run([exe, d, "--prepara"], env=ENV, check=True, capture_output=True)
            s = Servidor([exe, d, "--port", "0", "--calculadora", *(["--cpu"] if SIN_GPU else [])])
            try:
                def pide(k):
                    n = 60 + 61*(k % 3)  # Que alguna se corte en medio de un resultado.
                    estado, r = s.pide("/v1/chat/completions", {"messages": [{"role": "user", "content": self.CUENTAS[k % 4]}], "max_tokens": n})
                    self.assertEqual(estado, 200, r)
                    r = json.loads(r)
                    return n, r["usage"]["completion_tokens"], r["choices"][0]["finish_reason"], r["choices"][0]["message"]["content"]
                with ThreadPoolExecutor(4) as varias:
                    salen = list(varias.map(pide, range(12)))
            finally:
                s.cierra()
            hechas = 0
            for n, van, fin, texto in salen:
                self.assertTrue(van == n and fin == "length" or van < n and fin == "stop", (n, van, fin))
                for m in re.finditer("= ?", texto):
                    sale = calculadora.calcula(texto[:m.end()])
                    if sale is not None and texto[m.end():m.end() + 1] not in ("$", "\\", "*"):
                        hechas += 1
                        self.assertTrue(texto[m.end():].startswith(sale) or sale.startswith(texto[m.end():]), (texto[max(0, m.end() - 60):m.end() + 30], sale))
            self.assertGreater(hechas, 8)

    def test_no_vale(self):
        """Con un borrador, no: propone tras el último token, y aquí se añaden otros detrás."""
        with tempfile.TemporaryDirectory() as t:
            p = subprocess.run([compila(t), t, "--port", "0", "--calculadora", "--borrador", t], env=ENV, capture_output=True, text=True, timeout=ESPERA)
            self.assertEqual(p.returncode, 2)
            self.assertIn("no van juntas", p.stderr)


class Tensor(unittest.TestCase):
    def test_no_vale(self):
        """Donde no pueden ir los núcleos tensor, se dice en vez de seguir sin ellos."""
        with tempfile.TemporaryDirectory() as t:
            exe, g, q = compila(t), os.path.join(t, "g"), os.path.join(t, "q")
            test_especula.glimmer(g, (LOTE, LOTE))
            _modelo(q)
            for d, que, mas, dice in ((q, "productos", (), "Glimmer"), (g, "productos", ("--cpu",), "NVIDIA"), (g, "doce", (), "Uso"), (g, "productos,otra", (), "Uso"),
                                      (g, "productos,doce,unidas,ocho", ("--cpu",), "NVIDIA"), (g, "unidas", (), "Uso"), (g, "atencion,ocho", (), "Uso"),
                                      *(((g, "atencion", (), "NVIDIA"),) if sys.platform == "darwin" else ())):
                p = subprocess.run([exe, d, "--port", "0", "--tensor", que, *mas], env=ENV, capture_output=True, text=True, timeout=ESPERA)
                with self.subTest(que=que, dice=dice):
                    self.assertEqual(p.returncode, 2)
                    self.assertIn(dice, p.stderr)


if __name__ == "__main__":
    unittest.main()
