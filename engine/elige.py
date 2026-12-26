"""Elegir los tokens de una vuelta con lib/llm/elige.osir: todas las conversaciones en una llamada.

La referencia es Python: `Muestreo` (muestreo.py) y `comprueba` (especula.py). El número al azar lo sigue
dando el generador de cada conversación, en el mismo orden, así que con la misma semilla salen los mismos
tokens. Las dos diferencias posibles son de redondeo y están contadas en docs/07: un número que cae justo
en el borde entre dos tokens y, con `tanh`, dos logits que solo se distinguen en el último bit.
"""

import ctypes as C
import os
import sys

import numpy as np

try:
    from .muestreo import Muestreo
except ImportError:
    from muestreo import Muestreo

_P = C.c_void_p
_L = C.c_int64


def voraz(e):
    """¿Se elige siempre el token más probable? `Peticion` lo dice con su propia función."""
    return e is None or e is np.argmax or getattr(e, "voraz", False)


def toca(lib):
    """¿Se elige con OSIR? `OSIR_PASO` manda, como en paso_glimmer.py: `osir` o `python`. Si no dice nada, donde se ha medido, que
    por ahora es el Mac (docs/07 §5.162)."""
    pide = os.environ.get("OSIR_PASO", "")
    return pide != "python" and hasattr(lib, "el_elige") and (pide == "osir" or sys.platform == "darwin")


def abre(modelo):
    """Quien elige para ese modelo del servidor, con sus logits ya acabados, o None si lo hace Python."""
    lib = getattr(modelo, "lib", None) or getattr(getattr(modelo, "motor", None), "lib", None)
    return Elector(lib, modelo.vocabulario) if lib and toca(lib) else None


class Elector:
    """`voc` logits por fila sin acabar: se multiplican por `mult` y, con `tope`, pasan por su `tanh`."""

    def __init__(self, lib, voc, mult=None, tope=None):
        self.fn = lib.el_elige
        self.fn.restype = None
        self.fn.argtypes = [C.c_uint64, C.c_uint64, C.c_float, C.c_float] + [_P, _L] * 19
        self.voc, self.mult, self.tope = voc, 1.0 if mult is None else mult, 0.0 if tope is None else tope
        self.trabajo = [np.empty(voc), np.empty(voc), np.empty((voc + 63) // 64), np.empty(1024), np.empty(1024), np.empty(voc, np.uint32), np.empty(voc, np.uint32)]

    def llama(self, n, *tablas):
        """`el_elige` con las tablas ya hechas, para `n` conversaciones."""
        self.fn(n, self.voc, self.mult, self.tope, *(x for a in (*tablas, *self.trabajo) for x in (a.ctypes.data, a.size)))

    def __call__(self, z, piden, maximos=None):
        """`z`: las filas seguidas, sin acabar. `piden`, por conversación y en su orden: (cómo se elige, propuestos,
        repartos del borrador o None); a cada una le tocan 1 + len(propuestos) filas. Devuelve los tokens de cada
        una, o None si sus logits no valen. `maximos`: el mayor de cada 64 logits de cada fila, si ya se sabe."""
        n = len(piden)
        pide, real = np.zeros((n, 12), np.uint64), np.zeros((n, 3))
        prop, cq, q, dq, azar, vis = [], [], [], [], [], []
        fila = nq = na = nv = 0
        for i, (e, t, r) in enumerate(piden):
            m = e if isinstance(e, Muestreo) else None
            p = pide[i]
            p[0], p[1], p[2], p[7] = fila, len(t), len(prop), fila
            real[i] = (m.t, m.p, m.pres) if m else (0, 1, 0)
            if m and m.pres:
                v = np.empty(len(m.vistos) + len(t) + 1, np.uint32)
                v[:len(m.vistos)] = list(m.vistos)
                p[4], p[5], p[8] = len(m.vistos), nv, 1
                vis.append(v)
                nv += len(v)
            if m and m.t:
                p[3], p[6], p[9] = m.k, na, bool(t) and r is not None
                azar.append(m.rng.random(len(t) + 1))
                na += len(t) + 1
            for j in range(len(t)):
                a = r[j] if r is not None and m and m.t else ((), ())
                cq.append(np.asarray(a[0], np.uint32))
                q.append(np.asarray(a[1], np.float64))
                dq += [nq, len(cq[-1])]
                nq += len(cq[-1])
            prop += t
            fila += 1 + len(t)
        junta = lambda xs, tipo: np.concatenate(xs).astype(tipo, copy=False) if xs else np.empty(0, tipo)  # noqa: E731
        vis, sale, res = junta(vis, np.uint32), np.empty(fila, np.uint32), np.empty((n, 4), np.uint64)
        tablas = [pide, real, z, np.empty(0, np.float32) if maximos is None else maximos, np.asarray(prop, np.uint32), np.asarray(dq, np.uint64), junta(cq, np.uint32), junta(q, np.float64), junta(azar, np.float64),
                  vis, sale, res]
        self.llama(n, *tablas)
        salen = []
        for i, (e, t, _) in enumerate(piden):
            nuevos, gasta, _, mal = res[i].tolist()
            a = int(pide[i, 7])
            suyos = sale[a:a + nuevos].tolist()
            if isinstance(e, Muestreo):
                if e.t:
                    e.rng.bit_generator.advance(gasta - len(t) - 1)
                e.vistos.update(suyos)
            salen.append(None if mal else suyos)
        return salen
