"""Muse Glimmer 1.5 con el token entero en la GPU, con el motor por lotes de engine/lote_gpu.py.

engine/glimmer.py calcula en la GPU solo los productos de matrices: la atención, las
normalizaciones y las activaciones van por la CPU, y cada token cruza de una a otra unas 200
veces. Aquí los pesos, las activaciones y la caché KV están en la GPU, el token entero se
encola de una vez y solo vuelven los logits. Pide que el modelo quepa en la GPU.

    python3 engine/glimmer_gpu.py --construye --hilos 4
    python3 engine/glimmer_gpu.py --guarda ref.npz      # el modo de siempre (glimmer.py)
    python3 engine/glimmer_gpu.py --compara ref.npz     # los mismos tokens, el token entero en la GPU

Los dos modos no caben a la vez en 24 GB: por eso se guarda y se compara. OSIR_CUDA_GRAFOS=1
graba el token como grafos de CUDA.

glimmer.py lo usa solo cuando es la forma más rápida (engine/automatico.py).
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from glimmer import Glimmer  # noqa: E402
from lote_gpu import LIB, construye_lib_llm  # noqa: E402
from nucleos import GEMV, Decode  # noqa: E402
import paso_glimmer  # noqa: E402


class GlimmerGPU(Glimmer):
    def __init__(self, modelo, lib=LIB, capas=None, contexto=4096, chunk=512, destino="auto"):
        self.motor = None
        super().__init__(modelo, lib, lib, capas=capas, residente=False, contexto=contexto)
        self._pon_motor(lib, chunk, destino)

    @classmethod
    def desde(cls, m, lib=LIB, chunk=512, destino="auto"):
        """El token entero en la GPU con los pesos que `m` ya tiene cargados."""
        o = cls.__new__(cls)
        o.__dict__.update(m.__dict__)
        o.g, o.d, o.pos = GEMV(lib), Decode(lib), 0
        o._pon_motor(lib, chunk, destino)
        return o

    def _pon_motor(self, lib, chunk, destino):
        clase = paso_glimmer.elige(lib, self.cfg, self.capas, self.lm_head)
        suyo = {"embed": self.embed} if clase is paso_glimmer.LoteGlimmer else {}
        self.motor = clase(lib, self.cfg, self.capas, self.norm, self.lm_head, self.cos, self.sin,
                           contexto=self.contexto, chunk=chunk, destino=destino, gemv_helper=self.g, embed_norm=True, **suyo)
        self.kc, self.vc = self.motor.kc, self.motor.vc
        print(self.motor.resumen(), file=sys.stderr)

    def cierra(self, pesos=False):
        self.motor.cierra(pesos)

    def prepara_bloque(self, filas=32, capas=(), junta=None):
        """Memoria para `bloque`, que si no la reserva solo. OSIR_ATENCION=filas pone la atención
        token a token."""
        if junta is None:
            junta = os.environ.get("OSIR_ATENCION", "junta") != "filas"
        self.motor.prepara_bloque(filas, capas, junta)
        self._bloque = filas, tuple(capas)

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        """Como en glimmer.py, sin traer de la GPU más que lo que se mire: da los logits como
        `Filas` y los estados como `Estados` (engine/bloque_gpu.py)."""
        if not self.motor.usa_gpu:
            return super().bloque(tokens, capas, logits)
        filas, hechas = getattr(self, "_bloque", (0, None))
        if len(tokens) > filas or tuple(capas) != hechas:
            self.prepara_bloque(max(len(tokens), 32), capas)
        z, oc = self.motor.avanza_bloque(self.pos, self.embebe(tokens), capas, logits)
        self.pos += len(tokens)
        return z, oc

    def reinicia(self):
        self.pos = 0
        if self.motor is not None:  # la caché KV es la del motor
            self.motor.reinicia()
            self.kc, self.vc = self.motor.kc, self.motor.vc

    def entrada(self, tokens):
        """Los embeddings de esos tokens, como los pide `avanza_filas`."""
        return self.embed.filas(tokens)

    def paso(self, token, traza=None, logits=True):
        if traza is not None:
            raise ValueError("la traza por capas solo está en glimmer.py")
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        self.motor.b["h"][:] = self.embed_row(token)
        lg = self.motor.ejecuta_paso(self.pos, logits=logits)
        self.pos += 1
        return lg


def mide(m, prompt, forzados):
    """Los logits tras el prompt y tras cada token forzado, y el tiempo de cada paso."""
    lg = [m.paso(int(t), logits=(i == len(prompt) - 1)) for i, t in enumerate(prompt)][-1]
    salida, pasos = [lg], []
    for t in forzados:
        t0 = time.perf_counter()
        salida.append(m.paso(int(t)))
        pasos.append(time.perf_counter() - t0)
    return np.stack(salida), np.array(pasos) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--construye", action="store_true", help="compila la biblioteca unificada")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/glimmer-int4"))
    ap.add_argument("--lib", default=LIB)
    ap.add_argument("--prompt", type=int, default=40, help="tokens de prompt; también calientan")
    ap.add_argument("--mide", type=int, default=60)
    ap.add_argument("--contexto", type=int, default=4096)
    ap.add_argument("--salto", type=int, default=0, help="mide desde esta posición, con la caché KV a cero: el coste del contexto largo")
    ap.add_argument("--guarda", help="mide glimmer.py y guarda sus tokens y logits en este npz")
    ap.add_argument("--compara", help="mide el token entero en la GPU con los tokens de este npz")
    a = ap.parse_args()
    if a.construye:
        construye_lib_llm(hilos=a.hilos, lib=a.lib)
    if a.guarda:
        m = Glimmer(a.modelo, a.lib, a.lib, contexto=a.contexto)
        prompt, forz = np.arange(1000, 1000 + a.prompt), np.arange(2000, 2000 + a.mide)
        lg, ms = mide(m, prompt, forz)
        np.savez(a.guarda, prompt=prompt, forzados=forz, logits=lg)
    elif a.compara:
        ref = np.load(a.compara)
        m = GlimmerGPU(a.modelo, a.lib, contexto=a.contexto)
        lg, ms = mide(m, ref["prompt"], ref["forzados"])
        r = ref["logits"]
        rel = np.linalg.norm(lg - r, axis=1) / np.linalg.norm(r, axis=1)
        print(f"[compara] argmax {(lg.argmax(1) == r.argmax(1)).sum()}/{len(r)}, error relativo máx. {rel.max():.2e}, "
              f"pasos repetidos en la CPU {m.motor.repetidos}")
    elif a.salto:
        m = GlimmerGPU(a.modelo, a.lib, contexto=a.contexto)
        m.pos = a.salto
        _, ms = mide(m, np.arange(1000, 1000 + a.prompt), np.arange(2000, 2000 + a.mide))
        print(f"[salto] desde la posición {a.salto}, pasos repetidos en la CPU {m.motor.repetidos}")
    else:
        return
    med = float(np.median(ms))
    print(f"[glimmer] {med:.1f} ms/token de mediana, {np.percentile(ms, 95):.1f} de p95 ({1e3 / med:.2f} tokens/s)")


if __name__ == "__main__":
    main()
