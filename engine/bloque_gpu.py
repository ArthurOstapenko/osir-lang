"""Varios tokens seguidos de una conversación en la GPU: lo que comparten la comprobación de un
borrador (`CompiladorLote.avanza_bloque`) y la red DFlash (dflash_gpu.py).

La atención de los T tokens se lanza una vez por etapa, no una por token, con los núcleos de
lib/llm/bloque.osir. Las claves van en trozos que empiezan en múltiplos de `chunk`, así que un
token da los mismos bits solo que dentro de cualquier bloque.
"""

import ctypes
import mmap

import numpy as np

VP, I64, U64, F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
_S = [VP, I64]
FIRMAS = {
    "llm_bloque_q": 6 * _S + [U64] * 5,
    "llm_bloque_k": 6 * _S + [U64] * 5,
    "llm_bloque_v": 2 * _S + [U64] * 2,
    "llm_bloque_puntua": 3 * _S + [U64] * 8 + [F32],
    "llm_bloque_probs": 3 * _S + [U64] * 3,
    "llm_bloque_combina": 4 * _S + [U64] * 4,
    "llm_bloque_junta": 2 * _S + [U64] * 3,
    "llm_bloque_conv": 4 * _S + [U64] * 4,
    "llm_bloque_toma": 3 * _S + [U64],
    "q35_gate_mul": 3 * _S + [U64] * 3,
}
FORMA_BLOQUE = 32, 8, 128  # Cabezas, las de claves y ancho con los que la atención va con núcleos tensor: las del borrador DFlash-2.
LEJOS = 1 << 30  # sin límite, en los índices de 32 bits de los núcleos


def zona(n, tipo=np.float32):
    """Memoria a cero en páginas propias: las zonas residentes de Metal no pueden compartirlas."""
    n = max(int(n), 1)
    return np.frombuffer(mmap.mmap(-1, n * np.dtype(tipo).itemsize), tipo, n)


def propia(a):
    """Copia de `a` en páginas propias. Un vector pequeño sin registrar se copia en cada llamada:
    0,14 ms en Metal."""
    z = zona(a.size, a.dtype)
    z[:] = np.asarray(a).reshape(-1)
    return z.reshape(a.shape)


def arg(a):
    if not a.flags.c_contiguous:
        raise ValueError("argumento no contiguo")
    return VP(a.ctypes.data), I64(a.size)


class Atencion:
    """La atención de hasta `filas` tokens con `h` cabezas (`hkv` de claves) y hasta `largo`
    claves a la vista. Pone llamadas en una lista; no ejecuta nada. `trozos`: puede ir con los núcleos tensor de mma_gpu.py."""

    def __init__(self, motor, filas, h, hkv, dh, largo, trozos=False):
        self.m, self.h, self.hkv, self.dh = motor, h, hkv, dh
        self.trozos = trozos and (h, hkv, dh) == FORMA_BLOQUE
        largo += filas + motor.chunk  # el bloque y lo que se retrocede para empezar en un trozo entero
        nc, n = largo // motor.chunk + 1, filas * h
        # Con núcleos tensor las filas van de 4 en 4: `q` y `po` llevan las que faltan, y cada fila de `po`, cuatro números más.
        self.b = {"q": zona((n + 3) * dh), "s": zona(n * largo), "p": zona(n * largo), "pm": zona(n * nc),
                  "pl": zona(n * nc), "po": zona(-(-filas // 4) * 4 * h * nc * (dh + 4)), "nq": zona(4 * n), "nk": zona(4 * n),
                  "unos": zona(dh), "cos0": zona(1), "sen0": zona(1)}
        self.b["unos"][:] = self.b["cos0"][:] = 1  # sin peso en la norma; RoPE identidad

    def _rope(self, tablas, pos, T):
        """cos y sin de las posiciones, elementos por token y dimensiones que giran."""
        if tablas is None:
            return arg(self.b["cos0"]) + arg(self.b["sen0"]), 0, 2
        cos, sin, rot = tablas
        if cos.shape[1] != rot // 2:
            raise ValueError(f"tabla de RoPE de {cos.shape[1]} columnas para {rot} dimensiones")
        return arg(cos[pos:pos + T]) + arg(sin[pos:pos + T]), rot // 2, rot

    def guarda(self, calls, x, ancho, eps, norma, tablas, pos, kc, vc, base=0, r=None):
        """Claves y valores de T tokens a la caché (posiciones, hkv, dh) desde `pos`. x es (T, ancho)
        con las hkv·dh claves al principio de cada fila y los valores detrás. `base`: la posición de la
        primera fila de la caché. `r`: las normas de x, si ya están calculadas."""
        f, d, n = self.m._req_fn, self.dh, self.hkv * self.dh
        T = -(-x.size // ancho)
        rope, paso, rot = self._rope(tablas, pos, T)
        if r is None:
            r = self.b["nk"][:x.size // d]
            calls.append((f("q35_row_inv"), arg(x) + arg(r) + (U64(d), U64(d), F32(d), F32(eps))))
        pos -= base
        calls.append((f("llm_bloque_k"), arg(x) + arg(r) + arg(self.b["unos"] if norma is None else norma) + rope
                      + arg(kc[pos:pos + T]) + (U64(d), U64(self.hkv), U64(ancho), U64(paso), U64(rot))))
        calls.append((f("llm_bloque_v"), arg(x[n:]) + arg(vc[pos:pos + T]) + (U64(n), U64(ancho))))

    def atiende(self, calls, x, ancho, eps, norma, tablas, pos, kc, vc, sale, escala, ventana=None, causal=True, base=0, r=None, cero=None):
        """sale (T, h, dh) = la atención de T tokens desde `pos`, con las consultas al principio de
        cada fila de x (T, ancho) y las claves y los valores del bloque ya en la caché. `base` y `r`: como
        en `guarda`; no se mira nada anterior a `base`. `cero`: la posición de la primera fila de la caché, si no es esa."""
        f, b, d, H, C = self.m._req_fn, self.b, self.dh, self.h, self.m.chunk
        T = sale.size // (H * d)
        n = H * T
        q = b["q"][:n * d]
        rope, paso, rot = self._rope(tablas, pos, T)
        if r is None:
            r = b["nq"][:x.size // d]
            calls.append((f("q35_row_inv"), arg(x) + arg(r) + (U64(d), U64(d), F32(d), F32(eps))))
        calls.append((f("llm_bloque_q"), arg(x) + arg(r) + arg(self.b["unos"] if norma is None else norma) + rope + arg(q)
                      + (U64(d), U64(T), U64(ancho), U64(paso), U64(rot))))
        desde = max(base, 0 if ventana is None else max(0, pos + 1 - ventana) // C * C)
        fin = pos + T
        L = fin - desde
        nc = (L + C - 1) // C
        izq = LEJOS if ventana is None else ventana
        der = 1 if causal else izq
        s, p, pm, pl, po = b["s"][:n * L], b["p"][:n * L], b["pm"][:n * nc], b["pl"][:n * nc], b["po"][:n * nc * d]
        cero = base if cero is None else cero
        k, v = arg(kc[desde - cero:fin - cero]), arg(vc[desde - cero:fin - cero])
        Lu, Cu, ncu, Hu, KVu, du, Tu = (U64(z) for z in (L, C, nc, n, self.hkv, d, T))
        seis = [
            (f("llm_bloque_puntua"), arg(q) + k + arg(s) + (Hu, KVu, du, Lu, Tu, U64(pos - desde), U64(izq), U64(der), F32(escala))),
            (f("llm_attn_chunk_max"), arg(s) + arg(pm) + (Lu, Cu, ncu)),
            (f("llm_bloque_probs"), arg(s) + arg(pm) + arg(p) + (Lu, Cu, ncu)),
            (f("llm_attn_chunk_sum"), arg(p) + arg(pl) + (Lu, Cu, ncu)),
            (f("llm_attn_chunk_out"), arg(p) + v + arg(po) + (Hu, KVu, du, Lu, Cu, ncu)),
            (f("llm_bloque_combina"), arg(pm) + arg(pl) + arg(po) + arg(sale) + (U64(H), Tu, du, ncu))]
        if self.trozos and "atencion" in self.m.tensor:
            seis = [self.m._tensor.bloque(kc[desde - cero:fin - cero].reshape(-1), vc[desde - cero:fin - cero].reshape(-1), b["q"][:(n + 3) * d], b["po"], sale, escala, T, pos - desde, izq, der)]
        calls += seis


class Estados:
    """Los estados de unas capas para T tokens, en la GPU. `[:n]` da los de los primeros n y
    `np.asarray` los trae como (T, capas, D). Valen hasta el siguiente bloque."""

    def __init__(self, motor, datos, filas, n=None):
        self.m, self.datos, self.filas, self.n = motor, datos, filas, filas if n is None else n

    def __len__(self):
        return self.n

    def __getitem__(self, corte):
        ini, fin, paso = corte.indices(self.n)
        if ini or paso != 1:
            raise IndexError("solo los primeros")
        return Estados(self.m, self.datos, self.filas, fin)

    def __array__(self, dtype=None, copy=None):
        self.m.trae(self.datos)
        J = self.datos.size // (self.filas * self.m.dim)
        return self.datos.reshape(J, self.filas, -1)[:, :self.n].swapaxes(0, 1).astype(dtype or np.float32)


class Filas:
    """Logits en la GPU: cada fila se trae al pedirla. Valen hasta el siguiente bloque."""

    def __init__(self, motor, datos, n):
        self.m, self.datos, self.n = motor, datos.reshape(n, -1), n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        fila = self.datos[i]
        self.m.trae(fila)
        return self.m._acaba_logits(fila)
