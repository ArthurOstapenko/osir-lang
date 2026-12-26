"""Glimmer repartido entre varios equipos (lib/llm/servidor_cluster.osir) contesta lo mismo que en uno, con un Glimmer diminuto de pesos al azar.

    python3 engine/test_cluster.py       # OSIRC: el compilador; LOTE: la biblioteca de lote_gpu.py; SERVIDOR y CLUSTER: los ejecutables, si ya están hechos
    SIN_GPU=1 ...                        # todos por la CPU

Los equipos son procesos de este, cada uno en su puerto. La referencia es osir-llm, que se compara con la de Python en test_servidor.py. Casi siempre solo uno
usa la GPU: si la comparten dos, a veces cada uno la ocupa esperando al otro hasta que el sistema corta, cerca de 0,8 s después, y esa pasada se repite.
"""
import json
import os
import re
import socket
import subprocess
import tempfile
import time
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import preparado
import programa
import test_especula
from test_servidor import ENV, ESPERA, HAY, LOTE, OSIRC, RUEDA, SIN_COMPARTIDOS, SIN_GPU, Servidor, comparan, con_rueda
from test_texto import QWEN35, entrena, escribe

# OSIR_REPARTO: los tramos que se reparten, un bit cada uno, más 1; con 64, sin medir, y con 128, cada puesto más lento que el anterior.
TODO, DESIGUAL = 64 + 32, 64 + 128 + 32


def puertos(n):
    """n puertos libres, de los que no da el sistema a quien pide uno cualquiera."""
    salen, r = [], np.random.default_rng()
    while len(salen) < n:
        p = int(r.integers(20000, 45000))
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
        if p not in salen:
            salen.append(p)
    return salen


class Cluster:
    """Los `n` equipos. El 0 es un `Servidor`; de los demás queda lo que dicen en `ayudan[i].dicho()`."""

    def __init__(self, orden, medidas, n, reparto=TODO, de_uno=None, arranca=True, **mas):
        self.t = tempfile.TemporaryDirectory()
        self.entorno = {"OSIR_REPARTO": str(reparto), "OSIR_REPARTO_ESPERA": "30", **mas}
        self.equipos = ",".join(f"127.0.0.1:{p}" for p in puertos(n))
        de_uno = de_uno or {}
        self.ayudan = [self.lanza([*orden, *de_uno.get(i, medidas), "--equipos", self.equipos, "--puesto", str(i)], i) for i in range(1, n)]
        self.primero = [*orden, *de_uno.get(0, medidas), f"--equipos={self.equipos}", "--puesto=0"]
        self.s = None
        if arranca:
            try:
                self.s = Servidor(self.primero, **self.entorno)
            except BaseException:
                self.cierra()
                raise
            self.pide = self.s.pide

    def lanza(self, orden, i):
        ruta = os.path.join(self.t.name, str(i))
        with open(ruta, "w") as f:
            p = subprocess.Popen(orden, stderr=f, env=ENV | self.entorno)

        def dicho():
            with open(ruta, encoding="utf-8") as f:
                return f.read()
        p.dicho = dicho
        return p

    def cierra(self):
        """Se acaba el primero, y los demás tienen que acabar solos y bien."""
        if self.s:
            self.s.cierra()
        salen = []
        for p in self.ayudan:
            try:
                salen.append(p.wait(20 if self.s else 0.01))
            except subprocess.TimeoutExpired:
                p.kill()
                salen.append(p.wait())
        self.t.cleanup()
        return salen


_HECHOS = {}


def hecho(clave, f):
    if clave not in _HECHOS:
        _HECHOS[clave] = f()
    return _HECHOS[clave]


TMP = tempfile.TemporaryDirectory()


def ejecutable(nombre, var):
    return hecho(nombre, lambda: os.path.abspath(os.environ[var]) if var in os.environ else programa.construye(nombre, os.path.join(TMP.name, nombre), OSIRC))


def modelo(cual, semilla):
    """El Glimmer pequeño, con su borrador, y ya preparado."""
    def prepara():
        d, b = (os.path.join(TMP.name, x, f"{cual}") for x in ("m", "b"))
        test_especula.RNG = np.random.default_rng(zlib.crc32(semilla.encode()))
        con_rueda(d, b)
        escribe(entrena(QWEN35, True, 400), d)
        with open(os.path.join(d, "generation_config.json"), "w") as f:
            json.dump({"eos_token_id": [401, 402]}, f)
        for x in d, b:
            preparado.prepara(x, LOTE)
        return d, b
    return hecho(("modelo", cual), prepara)


def pide(prompt, n, **k):
    return "/v1/completions", {"prompt": [int(t) for t in prompt], "max_tokens": n, "ignore_eos": True, **k}


class _Iguales:
    """`N` equipos con `REPARTO`; las demás opciones, iguales que en uno solo."""
    N, REPARTO, MAS, PARALELO, CPU = 2, TODO, (), 4, (1, 2)  # CPU: los puestos que van sin GPU.

    @classmethod
    def setUpClass(cls):
        d, cls.b = modelo("a", "cluster")
        cls.medidas = ["--port", "0", "--paralelo", str(cls.PARALELO), "--contexto", "512", "--cola", "8", "--comparte", "16", *cls.mas(), *(["--cpu"] if SIN_GPU else [])]
        cls.uno = Servidor([ejecutable("osir-llm", "SERVIDOR"), d, *cls.medidas])
        cls.addClassCleanup(cls.uno.cierra)
        cada = {i: [*cls.medidas, "--cpu"] for i in cls.CPU} if not SIN_GPU else None
        cls.varios = Cluster([ejecutable("osir-llm-cluster", "CLUSTER"), d], cls.medidas, cls.N, cls.REPARTO, cada)
        cls.addClassCleanup(cls.acaba)

    @classmethod
    def mas(cls):
        return cls.MAS

    @classmethod
    def acaba(cls):
        dicho = [p.dicho() for p in cls.varios.ayudan]
        salen = cls.varios.cierra()
        assert salen == [0] * (cls.N - 1), (salen, dicho)

    def comparan(self, casos, hilos=1, cambia=lambda t: t):
        for estado, t in comparan(self, (self.uno, self.varios), casos, hilos, cambia):
            self.assertEqual(estado, 200, t)

    def test_reparten(self):
        dicho = "".join(self.varios.s.dicho) + "".join(p.dicho() for p in self.varios.ayudan)
        self.assertEqual(len(re.findall(rf"repartido entre {self.N} equipos", dicho)), self.N, dicho)

    def test_peticiones(self):
        r = np.random.default_rng(3)
        casos = [("/v1/completions", {"prompt": p, "max_tokens": 12}) for p in ("La capital", "x", "a b\nñ 😀")]
        casos += [pide(r.integers(0, 390, n), 9 + 8 * (i % 3), temperature=[0, .7, 1.4][i % 3], top_p=[1, .9, .4][i % 3], top_k=[0, 7][i % 2], seed=i,
                       presence_penalty=[0, 1.5, -1][i % 3], stream=i % 2 == 1) for i, n in enumerate((1, 7, 8, 9, 31, 64, 130, 300))]
        self.comparan(casos)
        self.comparan(casos * 2, 9, SIN_COMPARTIDOS)

    def test_principio_en_comun(self):
        comun = np.random.default_rng(8).integers(0, 390, 150).tolist()
        self.comparan([pide(comun + [i, i + 1], 6) for i in range(5)])

    def test_turnos(self):
        r = np.random.default_rng(12)
        charlas = [r.integers(0, 390, 20 + 9 * i).tolist() for i in range(7)]
        for turno in range(3):
            for i in r.permutation(len(charlas)):
                self.comparan([pide(charlas[i], 5 + int(i))])
                charlas[i] = (charlas[i] if i % 3 != 2 else charlas[i][:-6]) + r.integers(0, 390, 3 + turno).tolist()


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class EntreDos(_Iguales, unittest.TestCase):
    pass


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class EntreTresDesiguales(_Iguales, unittest.TestCase):
    N, REPARTO, MAS = 3, DESIGUAL, ("--conserva", "6")


@unittest.skipUnless(HAY and not SIN_GPU, "falta la biblioteca de lotes o el compilador, o no hay GPU")
class ConVentana(_Iguales, unittest.TestCase):
    MAS = ("--conserva", "6", "--atras", "8")


@unittest.skipUnless(HAY and not SIN_GPU, "falta la biblioteca de lotes o el compilador, o no hay GPU")
class ConBorrador(_Iguales, unittest.TestCase):
    """El borrador va entero en el primero, y vuelve atrás en las cachés de todos."""
    N, REPARTO, MAS = 3, DESIGUAL, ("--conserva", "6", "--atras", "8", "--filas", "32")

    @classmethod
    def mas(cls):
        return ("--borrador", cls.b, *cls.MAS)

    def cuentas(self):
        return [json.loads(s.pide("/health")[1])["borrador"] for s in (self.uno, self.varios)]

    def test_acierta(self):
        """Los mismos tokens en las mismas pasadas, más o menos: en la CPU cambia algún bit, y con él alguna propuesta. Con temperatura, el texto depende de ellas."""
        r, antes = np.random.default_rng(5), self.cuentas()
        self.comparan([pide([*r.integers(0, 390, n), RUEDA[n % 40]], m) for n, m in ((3, 60), (150, 200), (300, 150), (23, 60), (43, 60))])
        van = [{k: b[k] - a[k] for k in a} for a, b in zip(antes, self.cuentas())]
        self.assertGreater(van[0]["tokens"], 2 * van[0]["pasadas"])
        self.assertLess(abs(van[1]["pasadas"] / van[0]["pasadas"] - 1), 0.1, van)


@unittest.skipUnless(HAY and not SIN_GPU, "falta la biblioteca de lotes o el compilador, o no hay GPU")
class ElPrimeroSinGPU(_Iguales, unittest.TestCase):
    CPU = (0,)


@unittest.skipUnless(HAY and not SIN_GPU, "falta la biblioteca de lotes o el compilador, o no hay GPU")
class UnaGPUParaDos(unittest.TestCase):
    """Los dos en la GPU, que es una: las pasadas que se cortan se repiten y no se nota en el texto."""

    def test_iguales(self):
        d, _ = modelo("a", "cluster")
        medidas = ["--port", "0", "--paralelo", "2", "--contexto", "256"]
        uno = Servidor([ejecutable("osir-llm", "SERVIDOR"), d, *medidas])
        self.addCleanup(uno.cierra)
        varios = Cluster([ejecutable("osir-llm-cluster", "CLUSTER"), d], medidas, 2)
        try:
            comparan(self, (uno, varios), [pide(range(5, 5 + n), 12) for n in (3, 40, 9)], 2, SIN_COMPARTIDOS)
        finally:
            self.assertEqual(varios.cierra(), [0])


@unittest.skipUnless(HAY, "falta la biblioteca de lotes o el compilador")
class Arranque(unittest.TestCase):
    """Lo que no vale se dice, y quien se queda solo acaba."""
    MEDIDAS = ("--port", "0", "--paralelo", "2", "--contexto", "256", "--cpu")

    def setUp(self):
        self.d, self.b = modelo("a", "cluster")
        self.exe = ejecutable("osir-llm-cluster", "CLUSTER")

    def solo(self, *mas, **env):
        p = subprocess.run([self.exe, self.d, *self.MEDIDAS, *mas], env=ENV | {"OSIR_REPARTO_ESPERA": "1", **env}, capture_output=True, text=True, timeout=ESPERA)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        return p.stderr

    def test_opciones(self):
        a, b = (f"127.0.0.1:{p}" for p in puertos(2))
        for mal in ("", a, f"{a},{b}x", f"{a},,{b}", "10.0.0:1,10.0.0.1:2"):
            with self.subTest(equipos=mal):
                self.assertIn("--equipos quiere", self.solo("--equipos", mal))
        for mal in ("--puesto", "2"), ("--puesto", "x"), ("--memoria", "4G"), ("--memoria=",):
            with self.subTest(mal=mal):
                self.assertIn("--equipos quiere", self.solo("--equipos", f"{a},{b}", *mal))
        self.assertIn("--borrador", self.solo("--equipos", f"{a},{b}", "--borrador", self.b, "--filas", "32"))
        self.assertIn("Faltan: 1", self.solo("--equipos", f"{a},{b}"))
        self.assertIn("Uso", self.solo("--puesto", "1"))

    def test_sin_equipos(self):
        """Sin --equipos es osir-llm."""
        uno, otro = (Servidor([x, self.d, *self.MEDIDAS]) for x in (ejecutable("osir-llm", "SERVIDOR"), self.exe))
        for s in uno, otro:
            self.addCleanup(s.cierra)
        comparan(self, (uno, otro), [pide([5, 6, 7], 20)])

    def test_no_llevan_lo_mismo(self):
        otro, _ = modelo("b", "otro")
        for que, primero, segundo in (("mismas opciones", (), ("--paralelo", "3")), ("mismas opciones", (), ("--contexto", "128"))):
            with self.subTest(segundo=segundo):
                c = Cluster([self.exe, self.d], self.MEDIDAS, 2, de_uno={1: [*self.MEDIDAS, *segundo]}, arranca=False)
                p = subprocess.run(c.primero, env=ENV | c.entorno, capture_output=True, text=True, timeout=ESPERA)
                self.assertEqual((p.returncode, c.ayudan[0].wait(20)), (2, 2))
                for dicho in p.stderr, c.ayudan[0].dicho():
                    self.assertIn(que, dicho)
                c.cierra()
        c = Cluster([self.exe], [self.d, *self.MEDIDAS], 2, de_uno={1: [otro, *self.MEDIDAS]}, arranca=False)
        p = subprocess.run(c.primero, env=ENV | c.entorno, capture_output=True, text=True, timeout=ESPERA)
        self.assertEqual((p.returncode, c.ayudan[0].wait(20)), (2, 2))
        self.assertIn("mismo modelo", p.stderr)
        c.cierra()

    def test_uno_solo(self):
        """Con un modelo tan pequeño no conviene repartir: el primero sigue solo y el otro acaba."""
        c = Cluster([self.exe, self.d], self.MEDIDAS, 2, reparto=64)
        uno = Servidor([ejecutable("osir-llm", "SERVIDOR"), self.d, *self.MEDIDAS])
        self.addCleanup(uno.cierra)
        try:
            self.assertEqual(c.ayudan[0].wait(20), 0)
            self.assertIn("no hace falta", c.ayudan[0].dicho())
            self.assertIn("no se reparte", "".join(c.s.dicho))
            comparan(self, (uno, c), [pide([5, 6, 7], 20)])
        finally:
            c.cierra()

    def test_no_cabe(self):
        c = Cluster([self.exe, self.d], [*self.MEDIDAS, "--memoria", "1"], 2, arranca=False)
        p = subprocess.run(c.primero, env=ENV | c.entorno, capture_output=True, text=True, timeout=ESPERA)
        self.assertEqual((p.returncode, c.ayudan[0].wait(20)), (2, 2))
        self.assertIn("no cabe", p.stderr)
        c.cierra()

    def test_se_pierde_uno(self):
        """Si se va uno de los que ayudan, el primero lo dice y acaba; los demás, también."""
        c = Cluster([self.exe, self.d], self.MEDIDAS, 3)
        with ThreadPoolExecutor(1) as ex:
            r = ex.submit(lambda: c.pide(*pide([5, 6, 7], 240)))
            time.sleep(0.1)
            c.ayudan[0].kill()
            self.assertEqual(c.s.p.wait(20), 1)
            self.assertRaises(Exception, r.result)
        time.sleep(0.2)
        self.assertIn("se ha perdido otro equipo", "".join(c.s.dicho))
        self.assertIn(c.ayudan[1].wait(20), (0, 1))
        c.ayudan[0].wait()
        c.t.cleanup()

    def test_se_va_el_primero(self):
        c = Cluster([self.exe, self.d], self.MEDIDAS, 3)
        self.assertEqual(c.pide(*pide([5, 6, 7], 5))[0], 200)
        c.s.p.kill()
        self.assertEqual([p.wait(20) for p in c.ayudan], [0, 0])
        c.s.p.wait()
        c.t.cleanup()


if __name__ == "__main__":
    unittest.main(warnings="ignore")
