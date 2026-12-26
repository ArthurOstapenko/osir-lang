"""Memoria por activaciones (opcional; solo con `--memoria DIR` en engine/qwen35.py).

Idea: el estado oculto de una capa intermedia dice "de qué va" una pregunta. Cuando una
pregunta ya tiene una solución buena (porque la dio el modelo y se aceptó con `--aprende`,
o porque la puso el usuario con `--recuerda`), se guarda el par (estado, solución). Ante
una pregunta nueva se calcula su estado del mismo modo, se busca el más parecido con el
núcleo de OSIR `llm_mem_scores` (lib/llm/memoria.osir) y, si la similitud pasa el umbral,
la solución entra como contexto antes de la pregunta.

No toca los pesos ni el ejecutor: la clave se calcula con un paso aparte por las primeras
`capa` capas, sin plantilla de chat, sobre el texto de la pregunta, y luego se deja el
modelo como estaba. Sin `--memoria` este módulo ni se importa.

    osirc build-lib --threads=N lib/llm/memoria.osir -o build/libllm_memoria.dylib

Formato del directorio: `meta.json` (capa, dimensión y modelo), `claves.npy` (n, dim) en
float32 normalizadas y `entradas.json` (lista de {"pregunta", "solucion", "origen"}).
"""

import ctypes
import json
import os
import time

import numpy as np

from cuantiza import dequant_q4b
from nucleos import _U64, _ptr

# Lo guardado es el método ("cómo se resuelve este tipo de problema"), no el resultado: el
# modelo sigue razonando con él como pista y decide si le sirve.
PLANTILLA = ("Estrategia que funcionó en un problema parecido («{pregunta}»):\n{solucion}\n"
             "Es una pista sobre cómo razonar, no la respuesta: compruébala y adáptala a este problema.")


def claves_por_capa(m, ids, capas, modo="media"):
    """Para cada capa de `capas`, el estado oculto a su entrada, normalizado a norma 1:
    con modo "media", el de cada token normalizado y luego promediado; con "ultimo", el del
    último token (que en un modelo causal ya ha visto toda la pregunta). Una sola pasada hasta la mayor. Usa las
    mismas funciones del modelo `m` (Qwen35), con su estado vacío, y lo vacía al terminar."""
    from qwen35 import rms, silu  # las mismas funciones que el ejecutor
    capas = sorted(set(capas))
    if not capas or not 0 < capas[0] or capas[-1] > m.nl:
        raise ValueError(f"las capas deben estar entre 1 y {m.nl}")
    if not ids:
        raise ValueError("pregunta vacía")
    if modo not in ("media", "ultimo"):
        raise ValueError("modo: media o ultimo")
    m.reinicia()
    sumas = {c: np.zeros(m.dim, np.float64) for c in capas}
    try:
        for t in ids:
            h = dequant_q4b(m.embed, [int(t)])[0]
            for i in range(capas[-1]):
                L = m.capas[i]
                x = rms(h) * L["n1"]
                h = h + (m.delta_net(i, x) if m.tipos[i] == "linear_attention" else m.atencion(i, x, m.pos))
                x = rms(h) * L["n2"]
                gu = m.lin(x, L["gu"])
                f = gu.shape[0] // 2
                h = h + m.lin(silu(gu[:f]) * gu[f:], L["down"])
                if i + 1 in sumas:
                    if modo == "media":
                        sumas[i + 1] += rms(h)
                    else:
                        sumas[i + 1] = rms(h).astype(np.float64)
            m.pos += 1
    finally:
        m.reinicia()
    r = {}
    for c, suma in sumas.items():
        v = (suma / (len(ids) if modo == "media" else 1)).astype(np.float32)
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n == 0.0:
            raise ValueError("la clave no es finita o es cero")
        r[c] = v / np.float32(n)
    return r


def clave(m, ids, capa, modo="media"):
    """La clave de una pregunta: claves_por_capa con una sola capa."""
    return claves_por_capa(m, ids, [capa], modo)[capa]


class Memoria:
    def __init__(self, directorio, lib_path, capa, dim, modelo=""):
        self.dir = directorio
        self.lib = ctypes.CDLL(lib_path)
        self.lib.llm_mem_scores.restype = None
        os.makedirs(directorio, exist_ok=True)
        meta_p = os.path.join(directorio, "meta.json")
        if os.path.exists(meta_p):
            meta = json.load(open(meta_p))
            if meta["capa"] != capa or meta["dim"] != dim:
                raise ValueError(f"{directorio} se hizo con capa {meta['capa']} y dimensión {meta['dim']}, "
                                 f"no {capa} y {dim}: las claves no son comparables")
            self.claves = np.load(os.path.join(directorio, "claves.npy"))
            self.entradas = json.load(open(os.path.join(directorio, "entradas.json")))
            if self.claves.shape != (len(self.entradas), dim):
                raise ValueError(f"{directorio}: claves y entradas no coinciden")
        else:
            json.dump({"capa": capa, "dim": dim, "modelo": modelo}, open(meta_p, "w"))
            self.claves = np.zeros((0, dim), np.float32)
            self.entradas = []
        self.capa, self.dim = capa, dim

    def __len__(self):
        return len(self.entradas)

    def similitudes(self, c):
        if c.shape != (self.dim,) or c.dtype != np.float32:
            raise ValueError(f"la clave debe ser float32 ({self.dim},)")
        s = np.empty(len(self), np.float32)
        if len(self):
            self.lib.llm_mem_scores(*_ptr(np.ascontiguousarray(c), np.float32), *_ptr(self.claves, np.float32),
                                    *_ptr(s, np.float32), _U64(self.dim))
        return s

    def busca(self, c, umbral):
        """(entrada, similitud, µs) de la más parecida si pasa el umbral; si no, (None, sim, µs)."""
        t0 = time.perf_counter()
        s = self.similitudes(c)
        us = 1e6 * (time.perf_counter() - t0)
        if not len(s):
            return None, float("nan"), us
        i = int(np.argmax(s))
        return (self.entradas[i] if s[i] >= umbral else None), float(s[i]), us

    def añade(self, c, pregunta, solucion, origen):
        self.claves = np.ascontiguousarray(np.concatenate([self.claves, c[None].astype(np.float32)]))
        self.entradas.append({"pregunta": pregunta, "solucion": solucion, "origen": origen})
        # Primero a ficheros temporales y luego se renombran: si se corta, queda la versión anterior.
        pc, pe = os.path.join(self.dir, "claves.tmp.npy"), os.path.join(self.dir, "entradas.tmp.json")
        np.save(pc, self.claves)
        json.dump(self.entradas, open(pe, "w"), ensure_ascii=False, indent=1)
        os.replace(pc, os.path.join(self.dir, "claves.npy"))
        os.replace(pe, os.path.join(self.dir, "entradas.json"))
