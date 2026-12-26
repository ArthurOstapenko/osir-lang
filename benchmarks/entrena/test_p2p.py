"""Contrato, autenticación, fallos y exclusión del coordinador sin puertos TCP."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import shutil
import socket
import ssl
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"examples/entrena"))
import p2p
from p2p_red import Vecinos, conecta, contexto, crear, huella, lee


class Pruebas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name)
        self.red = SimpleNamespace(identidad=d/"a", escuchar=None, max_pares=2, plazo=1.,
                                   replica=d/"r", relevo=False)
        self.e = SimpleNamespace(factores={"a": torch.zeros(2)})
        self.a = SimpleNamespace(checkpoint=d/"c.npz", salida=d/"salida", recuperar=False)
        with redirect_stdout(io.StringIO()):
            for nombre in ["a", "b", "c"]:
                crear(d/nombre)

    def sesion(self, nombre, acepta):
        d = self.d
        permiso = d/"b/publico.pem"
        contexto_a = contexto(d/"a", [permiso], True)
        def servidor(s):
            with contexto_a.wrap_socket(s, server_side=True) as seguro:
                self.assertEqual(lee(seguro, 32, time.monotonic()+2), bytes(32))
                seguro.sendall(b"+" if acepta else b"-")
        with ThreadPoolExecutor(max_workers=1) as pool:
            cliente, par = socket.socketpair()
            par.settimeout(2)
            futuro = pool.submit(servidor, par)
            with patch("socket.create_connection", return_value=cliente), patch.object(socket.socket, "setsockopt"):
                try:
                    with conecta(d/nombre, ("local", 1), d/"a/publico.pem", bytes(32), 2):
                        pass
                finally:
                    futuro.result()

    def test_tls(self):
        self.sesion("b", True)
        with self.assertRaises((ssl.SSLError, ConnectionError)):
            self.sesion("c", True)
        with self.assertRaisesRegex(ValueError, "incompatibles"):
            self.sesion("b", False)

    def test_altas_y_revocacion(self):
        d = self.d
        with Vecinos(self.red, bytes(32)) as red:
            self.assertEqual(red.elige(2), [])
            for nombre in ["b", "c"]:
                ruta = d/nombre/"publico.pem"
                shutil.copyfile(ruta, d/"a/admitidos"/(nombre+".pem"))
                red.pendientes[huella(ruta)] = socket.socket()
            self.assertNotEqual(red.elige(1), red.elige(1))
            (d/"a/admitidos/incompleto.pem").write_bytes(b"")
            (d/"a/admitidos/b.pem").unlink()
            self.assertEqual([k for k, s in red.elige(2)], [huella(d/"c/publico.pem")])

    def test_arranque_degradado(self):
        self.red.plazo, self.red.esperar = .01, 1
        with Vecinos(self.red, bytes(32)) as red:
            red.espera()
            self.assertEqual(red.elige(2), [])

    def test_un_solo_escritor(self):
        with p2p.titular(self.red, self.a):
            with self.assertRaisesRegex(RuntimeError, "coordinador activo"):
                with p2p.titular(self.red, self.a):
                    self.fail()
        self.a.salida.mkdir()
        self.red.relevo = True
        with p2p.titular(self.red, self.a) as activo:
            self.assertFalse(activo)

    def test_plazo_y_truncado(self):
        a, b = socket.socketpair()
        with a, b:
            with self.assertRaises(TimeoutError):
                lee(a, 2, time.monotonic()+.02)
            b.sendall(b"1")
            b.close()
            with self.assertRaises(ConnectionError):
                lee(a, 2, time.monotonic()+1)

    def test_respuesta_invalida(self):
        for fallo in ("otro_paso", "nan", "tokens", "infinito", "truncado"):
            with self.subTest(fallo=fallo):
                a, b = socket.socketpair()
                with a, b, ThreadPoolExecutor(max_workers=1) as pool:
                    f = pool.submit(p2p.solicita, a, self.e, np.zeros(2, np.float32), 4, 1, 2, 8, 3, 1)
                    pedido = lee(b, 1+p2p.PETICION.size+8, time.monotonic()+1)[1:-8]
                    if fallo == "otro_paso":
                        pedido[23] ^= 1
                    b.sendall(pedido+p2p.RESULTADO.pack(math.inf if fallo == "infinito" else 1.,
                                                        1 if fallo == "tokens" else 3))
                    if fallo != "truncado":
                        b.sendall(np.array([1., np.nan if fallo == "nan" else 2.], "<f4"))
                    b.shutdown(socket.SHUT_WR)
                    with self.assertRaises((ValueError, ConnectionError)):
                        f.result()

    def test_recalculo_sin_duplicar(self):
        p = self.e.factores["a"]
        p.grad = torch.zeros_like(p)
        lotes = [[([i], [1])] for i in range(5)]
        def local(e, eq, lote, total):
            i = lote[0][0][0][0]
            p.grad.add_(i)
            return i, []
        with Vecinos(self.red, bytes(32)) as red, patch("etapas.ventana", side_effect=local):
            def respuesta(s, e, pesos, paso, inicio, fin, total, tokens, plazo):
                if inicio == 1:
                    raise TimeoutError()
                return 7., np.full(2, 7., "<f4")
            red.elige = lambda n: [(b"b", None), (b"c", None)]
            red.activos[b"b"] = socket.socket()
            with patch("p2p.solicita", side_effect=respuesta):
                self.assertEqual(p2p.calcula(red, self.e, None, lotes, 0, 0, 5, 5), 10.)
            self.assertEqual(p.grad.tolist(), [10., 10.])
            self.assertNotIn(b"b", red.activos)


if __name__ == "__main__":
    unittest.main()
