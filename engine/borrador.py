"""Los tokens que propone un borrador DFlash, elegidos en OSIR (lib/llm/borrador.osir). Los mismos que `DFlash.selecciona` (dflash.py)."""

import ctypes as C
import os

import numpy as np

try:
    from .lote_gpu import TROZO
    from .vuelta import firma, zonas
except ImportError:
    from lote_gpu import TROZO
    from vuelta import firma, zonas

_U, _F, _D = C.c_uint64, C.c_float, C.c_double


def selector(d, paralelo, huecos):
    """El de un `DFlashGPU` con DFlash-2, o None si se pide con Python (OSIR_PASO=python) o la biblioteca es de antes de tenerlo."""
    lib = d.motor.lib
    if os.environ.get("OSIR_PASO") == "python" or not hasattr(lib, "bo_propone"):
        return None
    return Selector(lib, d.motor.lm_head.shape[0], d.top, paralelo, huecos, d.anterior, d.siguiente, d.escala_logits, d.tope)


class Selector:
    """Para `paralelo` conversaciones de hasta `huecos` tokens. `anterior` y `siguiente`, las tablas de DFlash-2 en bf16, (vocabulario,
    rango); con rango 0, cada hueco da su mayor."""

    def __init__(self, lib, voc, top, paralelo, huecos, anterior, siguiente, escala, tope):
        self.voc, self.top, self.r, self.nc = voc, top, anterior.shape[1], -(-voc // TROZO)
        self.t = min(top, self.nc)
        self.ant, self.sig = np.ascontiguousarray(anterior), np.ascontiguousarray(siguiente)
        self.reales = _F(escala), _F(tope)
        self._trozos, self._propone = firma(lib, "bo_trozos", [_U] * 4, 3), firma(lib, "bo_propone", [_U] * 6 + [_F] * 2 + [_D, C.c_bool], 13)
        F = paralelo * huecos
        self.ini, self.v = np.zeros(F * self.t, np.uint32), np.zeros(max(top, self.t), np.float32)
        self.ancla, self.temp, self.azar = np.zeros(paralelo, np.uint32), np.zeros(paralelo), np.zeros(F)
        self.tok, self.van, self.cq, self.q = np.zeros(F, np.uint32), np.zeros(paralelo, np.uint64), np.zeros(F * top, np.uint32), np.zeros(F * top)

    def __call__(self, piden, k, maximos, z, ph, corta=0.0, toma=None):
        """`piden`: (ancla, muestreo o None) por conversación. `maximos`: el mayor de cada `TROZO` logits. `z`, los logits de todos los huecos,
        o con `toma`, una función que da seguidos solo los trozos que empiezan donde se le dice. Da (tokens, reparto o None) por cada una."""
        n, top = len(piden), self.top
        F, ini = n * k, self.ini[:n * k * self.t]
        self._trozos(F, self.t, self.nc, self.voc, *zonas(maximos, ini, self.v))
        for i, (a, m) in enumerate(piden):
            self.ancla[i], self.temp[i] = a, m.t if m else 0.0
            if m and m.t:
                self.azar[i * k:(i + 1) * k] = m.rng.random(k)
        juntos = toma(ini) if toma else z
        self._propone(n, k, top, self.t, self.voc, self.r, *self.reales, corta, toma is not None,
                      *zonas(self.ancla, self.temp, self.azar, juntos, ini, ph, self.ant, self.sig, self.tok, self.van, self.cq, self.q, self.v))
        salen = []
        for i, (_, m) in enumerate(piden):
            hay, reparto = int(self.van[i]), None
            if m and m.t:
                m.rng.bit_generator.advance(hay - k)
                reparto = [(self.cq[j * top:(j + 1) * top].copy(), self.q[j * top:(j + 1) * top].copy()) for j in range(i * k, i * k + hay)] or None
            salen.append((self.tok[i * k:i * k + hay].tolist(), reparto))
        return salen
