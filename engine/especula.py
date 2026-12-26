"""Decodificación especulativa para cualquier modelo y cualquier borrador.

El borrador propone k tokens y el modelo completo los comprueba en una sola pasada. Se
aceptan los que él mismo habría elegido, y de esa pasada sale además un token suyo. Un
borrador malo cuesta tiempo, pero no cambia el texto:

- sin temperatura, los tokens son los que da el modelo solo;
- con temperatura, siguen la misma distribución (aceptación con probabilidad p/q y, al
  rechazar, un token de lo que falta, max(p − q, 0)). No son los mismos tokens que sin
  borrador con la misma semilla.

El modelo da `reinicia()`, `pos`, `bloque(tokens, capas, logits)` y `recorta(pos)`. El
borrador, `k`, `capas_maestro`, `reinicia()`, `observa(tokens, estados)` y
`propone(ancla, k, muestreo)`. Hay tres: `DFlash` (dflash.py), `ModeloMenor` y `Copia`.
"""

import time

import numpy as np


class ModeloMenor:
    """Un modelo completo más pequeño como borrador: propone de token en token."""

    capas_maestro = ()

    def __init__(self, m, k=4):
        self.m, self.k = m, k

    def reinicia(self):
        self.m.reinicia()

    def observa(self, tokens, ocultos):
        self.m.bloque(tokens, logits=False)

    def propone(self, ancla, k, muestreo=None):
        pos, tokens, reparto = self.m.pos, [], []
        for _ in range(k):
            z = self.m.bloque([ancla], reversible=not tokens)[0][-1]
            if muestreo and muestreo.t:
                c, q = muestreo.reparto(z, vistos=False)
                ancla = int(c[muestreo.rng.choice(len(c), p=q)])
                reparto.append((c, q))
            else:
                ancla = int(z.argmax())
            tokens.append(ancla)
        self.m.recorta(pos)
        return tokens, reparto or None


class Copia:
    """Sin red: busca las últimas palabras más atrás en el texto y propone lo que las seguía.
    Es la referencia que un borrador entrenado tiene que superar."""

    capas_maestro = ()

    def __init__(self, k=4, largo=3):
        self.k, self.largo = k, largo

    def reinicia(self):
        self.t = []

    def observa(self, tokens, ocultos):
        self.t += [int(t) for t in tokens]

    def propone(self, ancla, k, muestreo=None):
        t, sigue = self.t + [int(ancla)], []
        for n in range(min(self.largo, len(t) - 1), 0, -1):
            i = next((i for i in range(len(t) - n - 1, -1, -1) if t[i:i + n] == t[-n:]), None)
            if i is not None:
                sigue = t[i + n:i + n + k]
                break
        # Con temperatura, cada token propuesto tiene probabilidad 1.
        return sigue, [(np.array([x]), np.ones(1)) for x in sigue] if muestreo and muestreo.t else None


def comprueba(propuestos, reparto, logits, muestreo):
    """Tokens que quedan de una pasada: los aceptados y uno más del modelo completo."""
    salida = []
    for i, z in enumerate(logits):
        t = propuestos[i] if i < len(propuestos) else None
        if not getattr(muestreo, "t", 0):  # Voraz: None, un `Muestreo` sin temperatura u otra función de los logits.
            bueno = int(muestreo(z)) if muestreo else int(z.argmax())
            salida.append(bueno)
            if bueno != t:
                break
            continue
        c, p = muestreo.reparto(z)
        if t is not None:
            cq, q = reparto[i]
            pt, qt = p[c == t].sum(), q[cq == t].sum()
            if muestreo.rng.random() * qt < pt:
                salida.append(t)
                muestreo.vistos.add(t)
                continue
            falta = p.copy()
            orden = np.argsort(cq)
            j = orden[np.minimum(np.searchsorted(cq, c, sorter=orden), len(cq) - 1)]
            falta = np.maximum(falta - np.where(cq[j] == c, q[j], 0), 0)
            if falta.sum() > 0:
                p = falta / falta.sum()
        salida.append(int(c[muestreo.rng.choice(len(c), p=p)]))
        muestreo.vistos.add(salida[-1])
        break
    return salida


def lee(m, borrador, ids, lote=32):
    """Lee el prompt desde el principio, los dos a la vez. Devuelve los logits del último token."""
    m.reinicia()
    borrador.reinicia()
    for i in range(0, len(ids), lote):
        trozo = list(ids[i:i + lote])
        ultimo = i + lote >= len(ids)
        z, oc = m.bloque(trozo, borrador.capas_maestro, logits="ultimo" if ultimo else False)
        borrador.observa(trozo, oc)
    return z[-1]


def especula(m, borrador, ids, n, muestreo=None, eos=(), k=None, lote=32, leido=None):
    """Hasta n tokens tras el prompt `ids`. Devuelve los tokens y las medidas:
    `aceptados`, los tokens que dejó cada pasada, `pasadas`, y `prompt_s`, los segundos hasta
    el primer token. Con k = 0 genera sin borrador, que se queda donde esté, con el mismo código. `leido`: los logits que
    dio `lee`, si el modelo y el borrador ya están justo detrás del prompt."""
    k = borrador.k if k is None else min(k, borrador.k)
    if not len(ids) or n < 0 or k < 0:
        raise ValueError("hace falta un prompt, y n y k no pueden ser negativos")
    capas = borrador.capas_maestro
    t0 = time.perf_counter()
    z = lee(m, borrador, ids, lote) if leido is None else leido
    salida, aceptados = [], []
    if n:
        salida.append(muestreo(z) if muestreo else int(z.argmax()))
    prompt_s = time.perf_counter() - t0
    while len(salida) < n and salida[-1] not in eos:
        kk = min(k, n - len(salida) - 1, m.contexto - m.pos - 1)
        prop, reparto = borrador.propone(salida[-1], kk, muestreo) if kk > 0 else ([], None)
        pos, trozo = m.pos, [salida[-1]] + prop
        z, oc = m.bloque(trozo, capas, reversible=kk > 0)
        nuevos = comprueba(prop, reparto, z, muestreo)
        fin = next((i for i, t in enumerate(nuevos) if t in eos), None)
        nuevos = nuevos if fin is None else nuevos[:fin + 1]
        m.recorta(pos + len(nuevos))
        if k:
            borrador.observa(trozo[:len(nuevos)], oc[:len(nuevos)])
        salida += nuevos
        aceptados.append(len(nuevos))
    return salida, {"pasadas": len(aceptados), "aceptados": aceptados, "prompt_s": prompt_s}
