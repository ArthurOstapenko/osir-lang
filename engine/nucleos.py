"""Llamadas por ctypes a los núcleos de lib/llm/gemv.osir.

La biblioteca se compila en la máquina que la va a ejecutar (osirc elige allí las
instrucciones):

    osirc build-lib --threads=N lib/llm/gemv.osir -o build/libllm_gemv.so   # .dylib en macOS

Un índice fuera de rango hace que OSIR atrape y termine el proceso, así que aquí se
comprueban las formas antes de llamar.
"""

import ctypes
import os
import warnings
import weakref

import numpy as np

from cuantiza import GROUP, SUPER, Bloques, Filas, Q4B, Q4F, Q4G, Q4P, q4p_escalas

_I64 = ctypes.c_int64
_U64 = ctypes.c_uint64


# De cada formato de lib/llm/gguf.osir: columnas y bytes por bloque, cómo lee los pesos la forma de la GPU (None: hay una
# sola forma) y si necesita las sumas de x.
GGUF_NUCLEO = {"Q4_K": (256, np.uint32, True), "Q5_K": (256, np.uint32, True), "Q6_K": (256, np.uint16, False),
               "Q8_0": (32, np.uint16, False), "F16": (1, None, False), "F32": (1, None, False)}
GGUF_BYTES = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "Q8_0": 34, "F16": 2, "F32": 4}


def vecmat(q, S):
    """q (h, k) por S (h, k, v), cabeza a cabeza: (h, v). Es el producto del estado de
    la DeltaNet. numpy 2 con Accelerate (macOS) avisa en matmul de desbordamientos y
    divisiones que no hay, también con datos pequeños y en float64. Aquí se ignoran esos
    avisos y se mira el resultado, que es lo que importa: un valor no finito sí se avisa.
    einsum no da el falso aviso, pero es 5-6 veces más lento."""
    with np.errstate(all="ignore"):
        r = np.matmul(q[:, None, :], S)[:, 0, :]
    if not np.isfinite(r).all():
        warnings.warn("vecmat: el resultado tiene valores no finitos", RuntimeWarning, stacklevel=2)
    return r


def _ptr(a, dtype):
    if a.dtype != dtype:
        raise TypeError(f"se esperaba {np.dtype(dtype)} y llega {a.dtype}")
    if not a.flags.c_contiguous:
        raise ValueError("el array debe ser contiguo")
    return ctypes.c_void_p(a.ctypes.data), _I64(a.size)


def suelta_al_morir(a, lib):
    """Da de baja la zona residente de `a` cuando muere el array dueño de su memoria. El runtime la
    reconoce por la dirección: si siguiera registrada, otro array en el mismo sitio heredaría su
    copia de la GPU, y lo que la GPU tuviera pendiente se escribiría en memoria ajena."""
    ptr, n, dueno = ctypes.c_void_p(a.ctypes.data), _U64(a.nbytes), a
    while isinstance(dueno.base, np.ndarray):
        dueno = dueno.base
    cambia, suelta = getattr(lib, "osir_rt_residente_cambia", None), lib.osir_rt_residente_suelta

    def baja():
        # `suelta` devuelve antes al host lo pendiente en la GPU, y aquí la memoria puede no existir
        # ya (con numpy 2.5 está liberada; con 2.2, todavía no). Anunciar la zona entera como
        # escrita por el host descarta lo pendiente.
        if cambia is not None:
            cambia(ptr, n)
        suelta(ptr)

    weakref.finalize(dueno, baja).atexit = False


class GEMV:
    def __init__(self, lib_path, q4b_gpu=None):
        self.lib = ctypes.CDLL(lib_path)
        # Dos formas del producto Q4B: `llm_linear_q4b32`, que LLVM vectoriza en la CPU, y
        # `llm_linear_q4b32w`, que lee los pesos como conviene a una GPU (en la GPU del M4,
        # 45 frente a 18 GB/s; en la CPU, 5 frente a 17). Por defecto la primera: en el M4
        # con `--target=auto` casi todo va a la CPU y la segunda iba al doble de ms/token.
        # Falta medirla en la L4. OSIR_Q4B=gpu elige la segunda.
        if q4b_gpu is None:
            q4b_gpu = os.environ.get("OSIR_Q4B") == "gpu"
        self.q4b_gpu = q4b_gpu
        for name in ("llm_linear_bf16", "llm_group_sums", "llm_linear_q4g", "llm_group_scales",
                     "llm_quantize_i8", "llm_linear_q4g_a8", "llm_linear_q4f", "llm_linear_q4f_sel", "llm_linear_q4b32",
                     "llm_linear_q4b32w"):
            getattr(self.lib, name).restype = None
        # Con el cero en un byte (cuantiza.q4b_cero_u8); las bibliotecas viejas no los tienen.
        for name in ("llm_linear_q4b32z", "llm_linear_q4b32wq", "llm_q4b32_paneles", "llm_linear_q4b32p"):
            if hasattr(self.lib, name):
                getattr(self.lib, name).restype = None

    def _partes(self, pesos):
        vistas = set()
        for p in pesos:
            if hasattr(p, "zonas"):  # De un fichero preparado: las zonas enteras, una vez, que es como las piden los motores.
                yield from (z for z in p.zonas if z.ctypes.data not in vistas)
                vistas |= {z.ctypes.data for z in p.zonas}
            elif isinstance(p, Q4G):
                yield from (p.qs, p.sc, p.mn, p.d, p.dm)
            elif isinstance(p, (Q4F, Q4B)):
                yield from (p.qs, p.sc, p.zp)
            elif isinstance(p, Bloques):
                yield p.datos
            elif isinstance(p, Filas):
                yield from self._partes(p.partes)
            else:
                yield p

    def residente(self, *pesos, repetidos=False):
        """Deja los pesos (arrays o Q4G) en la memoria de la GPU entre llamadas.

        Solo con bibliotecas `--target=auto` en una máquina con GPU NVIDIA; en otro caso
        no hace nada y devuelve False. Los arrays no pueden cambiar hasta `suelta`, salvo
        lo que se anuncie con `cambia`, y tienen que seguir vivos mientras tanto. Con
        `repetidos`, los que ya lo estén se quedan como están.
        """
        f = getattr(self.lib, "osir_rt_residente", None)
        if f is None:
            return False
        for a in self._partes(pesos):
            if not a.flags.c_contiguous:
                raise ValueError("el array debe ser contiguo")
            if f(ctypes.c_void_p(a.ctypes.data), _U64(a.nbytes)):
                if repetidos and a.nbytes:
                    continue
                raise ValueError("el array está vacío o solapa con otro ya residente")
            suelta_al_morir(a, self.lib)
        return True

    def cambia(self, a, desde=0, hasta=None):
        """Anuncia que el host escribió a.flat[desde:hasta] de un array residente."""
        f = getattr(self.lib, "osir_rt_residente_cambia", None)
        if f is not None:
            hasta = a.size if hasta is None else hasta
            f(ctypes.c_void_p(a.ctypes.data + desde * a.itemsize), _U64((hasta - desde) * a.itemsize))

    def suelta(self, *pesos):
        f = getattr(self.lib, "osir_rt_residente_suelta", None)
        if f is not None:
            for a in self._partes(pesos):
                f(ctypes.c_void_p(a.ctypes.data))

    def linear_bf16(self, x, w, y=None):
        """x: float32 (T, K) o (K,); w: uint16 (N, K) con bits de bf16. Devuelve (T, N)."""
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        n, kw = w.shape
        if kw != k:
            raise ValueError(f"x tiene K = {k} y w, {kw}")
        if y is None:
            y = np.empty((t, n), np.float32)
        if y.shape != (t, n):
            raise ValueError(f"y debe ser {(t, n)}")
        self.lib.llm_linear_bf16(*_ptr(x2, np.float32), *_ptr(w, np.uint16),
                                 *_ptr(y, np.float32), _U64(k), _U64(n))
        return y.reshape(n) if x.ndim == 1 else y

    def linear_q4f(self, x, m: Q4F, y=None):
        """x: float32 (T, K) o (K,); m: INT4 de Meta de (N, K). Devuelve (T, N)."""
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        n, km = m.shape
        if km != k or k % SUPER:
            raise ValueError(f"x tiene K = {k}, los pesos {km}; debe ser múltiplo de {SUPER}")
        if m.sc.shape != (n, k // SUPER) or m.zp.shape != (n, k // SUPER):
            raise ValueError("escalas o ceros con forma equivocada")
        if y is None:
            y = np.empty((t, n), np.float32)
        if y.shape != (t, n):
            raise ValueError(f"y debe ser {(t, n)}")
        self.lib.llm_linear_q4f(*_ptr(x2, np.float32), *_ptr(m.qs.reshape(-1).view(np.uint32), np.uint32), *_ptr(m.sc, np.float16),
                                *_ptr(m.zp, np.float16), *_ptr(y, np.float32), _U64(k), _U64(n))
        return y.reshape(n) if x.ndim == 1 else y

    def paneles(self, m: Q4B) -> Q4P:
        """Los pesos de m en paneles de 64 filas, sin pérdida, para `linear_q4b32`. Compensa
        en una CPU con SME2, donde osirc los baja a LUTI4 + FMLA sobre ZA; sin SME2 es más
        lento que Q4B. El resultado puede diferir de Q4B en el último bit: suma en otro orden."""
        n, k = m.shape
        if k % 64 or m.qs.size != n * k // 2:
            raise ValueError(f"K = {k}: los paneles piden un múltiplo de 64")
        sc, zp = q4p_escalas(m)
        qs = np.empty((sc.shape[0], k // 32, 32, 32), np.uint8)
        self.lib.llm_q4b32_paneles(*_ptr(m.qs.reshape(-1), np.uint8), *_ptr(qs, np.uint8), _U64(k), _U64(n))
        return Q4P(qs=qs, sc=sc, zp=zp, filas=n)

    def _linear_q4p(self, x2, xs, m: Q4P):
        t, (p, ng) = len(x2), m.qs.shape[:2]
        if m.sc.shape != (p, ng, 64) or m.zp.shape != (p, ng, 32) or not 0 <= p * 64 - m.filas < 64:
            raise ValueError("paneles con forma equivocada")
        y = np.empty((t, p * 64), np.float32)
        self.lib.llm_linear_q4b32p(*_ptr(x2, np.float32), *_ptr(xs, np.float32), *_ptr(m.qs, np.uint8), *_ptr(m.sc, np.float32),
                                   *_ptr(m.zp, np.uint8), *_ptr(y, np.float32), _U64(ng), _U64(p))
        return y[:, :m.filas]

    def linear_q4b32(self, x, m: Q4B | Q4P, y=None):
        """x: float32 (T, K) o (K,); m: MatMulNBits de 4 bits en bloques de 32, (N, K), o el
        mismo en paneles (`paneles`)."""
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        n, km = m.shape
        if km != k or k % 32:
            raise ValueError(f"x tiene K = {k}, los pesos {km}; debe ser múltiplo de 32")
        if isinstance(m, Q4P):
            r = self._linear_q4p(x2, np.ascontiguousarray(x2.reshape(t, k // 32, 32).sum(axis=2, dtype=np.float32)), m)
            if y is not None:
                y[...] = r
                r = y
            return r.reshape(n) if x.ndim == 1 else r
        if m.sc.shape != (n, k // 32) or m.zp.shape != (n, k // 32):
            raise ValueError("escalas o ceros con forma equivocada")
        if y is None:
            y = np.empty((t, n), np.float32)
        if y.shape != (t, n):
            raise ValueError(f"y debe ser {(t, n)}")
        xs = np.ascontiguousarray(x2.reshape(t, k // 32, 32).sum(axis=2, dtype=np.float32))
        if m.zp.dtype == np.uint8:
            # El cero en un byte: 21 bytes por bloque en vez de 24.
            z = _ptr(m.zp, np.uint8)
            if self.q4b_gpu and k % 64 == 0:
                # Forma de GPU con el cero dentro del bucle: no usa xs.
                self.lib.llm_linear_q4b32wq(*_ptr(x2, np.float32), *_ptr(m.qs.reshape(-1).view(np.uint32), np.uint32),
                                            *_ptr(m.sc, np.float32), *z, *_ptr(y, np.float32), _U64(k), _U64(n))
            else:
                self.lib.llm_linear_q4b32z(*_ptr(x2, np.float32), *_ptr(xs, np.float32), *_ptr(m.qs.reshape(-1), np.uint8),
                                           *_ptr(m.sc, np.float32), *z, *_ptr(y, np.float32), _U64(k), _U64(n))
        elif self.q4b_gpu and k % 64 == 0:
            # Forma para la GPU: los mismos bytes leídos como palabras de 32 bits.
            self.lib.llm_linear_q4b32w(*_ptr(x2, np.float32), *_ptr(xs, np.float32),
                                       *_ptr(m.qs.reshape(-1).view(np.uint32), np.uint32),
                                       *_ptr(m.sc, np.float32), *_ptr(m.zp, np.float32), *_ptr(y, np.float32),
                                       _U64(k), _U64(n))
        else:
            self.lib.llm_linear_q4b32(*_ptr(x2, np.float32), *_ptr(xs, np.float32), *_ptr(m.qs.reshape(-1), np.uint8),
                                      *_ptr(m.sc, np.float32), *_ptr(m.zp, np.float32), *_ptr(y, np.float32),
                                      _U64(k), _U64(n))
        return y.reshape(n) if x.ndim == 1 else y

    def linear(self, x, m, y=None):
        """x: float32 (T, K) o (K,); m: una matriz (N, K) en cualquiera de los formatos del motor. Devuelve (T, N)."""
        if isinstance(m, (Q4B, Q4P)):
            return self.linear_q4b32(x, m, y)
        if isinstance(m, Q4F):
            return self.linear_q4f(x, m, y)
        if isinstance(m, np.ndarray):
            return self.linear_bf16(x, m, y)
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        n, km = m.shape
        if km != k:
            raise ValueError(f"x tiene K = {k} y los pesos, {km}")
        if y is None:
            y = np.empty((t, n), np.float32)
        if y.shape != (t, n):
            raise ValueError(f"y debe ser {(t, n)}")
        if isinstance(m, Bloques):
            self._linear_gguf(x2, m, y)
        else:
            i = 0
            for p in m.partes:
                f = p.shape[0]
                if t == 1:
                    self.linear(x2, p, y[:, i:i + f])
                else:
                    y[:, i:i + f] = self.linear(x2, p)
                i += f
        return y.reshape(n) if x.ndim == 1 else y

    def _linear_gguf(self, x, m, y):
        """Los productos de lib/llm/gguf.osir: `y` contigua, (T, N)."""
        t, k = x.shape
        paso, dt, con_xs = GGUF_NUCLEO[m.tipo]
        if k % paso or m.datos.shape[1] * paso != GGUF_BYTES[m.tipo] * k:
            raise ValueError(f"{m.tipo} con {k} columnas y {m.datos.shape[1]} bytes por fila")
        de_gpu = self.q4b_gpu and dt is not None
        nombre = "gguf_lineal_" + m.tipo.lower() + ("_w" if de_gpu else "")
        f = getattr(self.lib, nombre, None)
        if f is None:
            raise RuntimeError(f"la biblioteca no tiene {nombre}: hay que volver a construirla")
        f.restype = None
        q = m.datos.reshape(-1)
        q = q.view(dt) if de_gpu else q.view({"F16": np.float16, "F32": np.float32}.get(m.tipo, np.uint8))
        xs = ()
        if con_xs:
            xs = _ptr(np.ascontiguousarray(x.reshape(t, k // 32, 32).sum(axis=2, dtype=np.float32)), np.float32)
        f(*_ptr(x, np.float32), *xs, *_ptr(q, q.dtype), *_ptr(y, np.float32), _U64(k), _U64(m.shape[0]))

    def linear_q4f_sel(self, x, m: Q4F, sel, filas, y=None):
        """Bloques de `filas` filas elegidos por `sel` (los expertos de un MoE).

        m: Q4F (E·filas, K); sel: uint32 (S,) con valores < E; x: float32 (K,), la misma
        para todos los bloques, o (S, K), una por bloque. Devuelve (S, filas).
        """
        n, k = m.shape
        s = sel.shape[0]
        if n % filas or k % SUPER or sel.dtype != np.uint32 or sel.ndim != 1:
            raise ValueError("formas de m o sel incompatibles")
        if sel.size and int(sel.max()) >= n // filas:
            raise ValueError("sel fuera de rango")
        if x.shape == (k,):
            xs = 0
        elif x.shape == (s, k):
            xs = k
        else:
            raise ValueError(f"x debe ser ({k},) o ({s}, {k})")
        if y is None:
            y = np.empty((s, filas), np.float32)
        if y.shape != (s, filas):
            raise ValueError(f"y debe ser {(s, filas)}")
        self.lib.llm_linear_q4f_sel(*_ptr(x, np.float32), *_ptr(m.qs.reshape(-1).view(np.uint32), np.uint32),
                                    *_ptr(m.sc, np.float16), *_ptr(m.zp, np.float16), *_ptr(sel, np.uint32),
                                    *_ptr(y, np.float32), _U64(k), _U64(filas), _U64(xs))
        return y

    def group_sums(self, x):
        x2 = np.atleast_2d(x)
        if x2.shape[1] % GROUP:
            raise ValueError(f"K = {x2.shape[1]} no es múltiplo de {GROUP}")
        xs = np.empty((x2.shape[0], x2.shape[1] // GROUP), np.float32)
        self.lib.llm_group_sums(*_ptr(x2, np.float32), *_ptr(xs, np.float32))
        return xs

    def quantize_a8(self, x):
        """x float32 (T, K) → (xq int8 (T, K), sx float32 (T, K/32)), simétrico por grupo."""
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        if k % GROUP:
            raise ValueError(f"K = {k} no es múltiplo de {GROUP}")
        sx = np.empty((t, k // GROUP), np.float32)
        xq = np.empty((t, k), np.int8)
        self.lib.llm_group_scales(*_ptr(x2, np.float32), *_ptr(sx, np.float32))
        self.lib.llm_quantize_i8(*_ptr(x2, np.float32), *_ptr(sx, np.float32), *_ptr(xq, np.int8))
        return xq, sx

    @staticmethod
    def _check_q4g(m, n, k):
        for a, shape in ((m.qs, (n, k // 2)), (m.sc, (n, k // GROUP)), (m.mn, (n, k // GROUP)),
                         (m.d, (n, k // SUPER)), (m.dm, (n, k // SUPER))):
            if a.shape != shape:
                raise ValueError(f"forma {a.shape}, se esperaba {shape}")

    def _shapes(self, x, m, xs):
        x2 = np.atleast_2d(x)
        t, k = x2.shape
        n, km = m.shape
        if km != k or k % SUPER:
            raise ValueError(f"x tiene K = {k}, los pesos {km}; debe ser múltiplo de {SUPER}")
        if xs is None:
            xs = self.group_sums(x2)
        if xs.shape != (t, k // GROUP):
            raise ValueError("xs no corresponde a x")
        self._check_q4g(m, n, k)
        return x2, t, k, n, xs

    def linear_q4g(self, x, m: Q4G, y=None, xs=None):
        """x: float32 (T, K) o (K,); m: pesos Q4G de (N, K). Devuelve (T, N).
        xs (sumas por grupo de x) se puede pasar si ya está calculado."""
        x2, t, k, n, xs = self._shapes(x, m, xs)
        if y is None:
            y = np.empty((t, n), np.float32)
        self.lib.llm_linear_q4g(*_ptr(x2, np.float32), *_ptr(xs, np.float32),
                                *_ptr(m.qs, np.uint8), *_ptr(m.sc, np.uint8), *_ptr(m.mn, np.uint8),
                                *_ptr(m.d, np.float32), *_ptr(m.dm, np.float32),
                                *_ptr(y, np.float32), _U64(k), _U64(n))
        return y.reshape(n) if x.ndim == 1 else y

    def linear_q4g_a8(self, x, m: Q4G, y=None, xs=None, xq=None, sx=None):
        """Como linear_q4g, con x cuantizado a int8 por grupos (W4A8). xq y sx se pueden
        pasar si ya están calculados (se reutilizan en todas las capas que leen el mismo x)."""
        x2, t, k, n, xs = self._shapes(x, m, xs)
        if xq is None or sx is None:
            xq, sx = self.quantize_a8(x2)
        if xq.shape != (t, k) or sx.shape != (t, k // GROUP):
            raise ValueError("xq o sx no corresponden a x")
        if y is None:
            y = np.empty((t, n), np.float32)
        self.lib.llm_linear_q4g_a8(*_ptr(xq, np.int8), *_ptr(sx, np.float32), *_ptr(xs, np.float32),
                                   *_ptr(m.qs, np.uint8), *_ptr(m.sc, np.uint8), *_ptr(m.mn, np.uint8),
                                   *_ptr(m.d, np.float32), *_ptr(m.dm, np.float32),
                                   *_ptr(y, np.float32), _U64(k), _U64(n))
        return y.reshape(n) if x.ndim == 1 else y


_F32 = ctypes.c_float


class Decode:
    """Llamadas a lib/llm/decode.osir: RMSNorm, RoPE, SwiGLU, la atención de un token con
    la caché KV en trozos (flash-decoding) y un token de la Gated DeltaNet. Mismo modo de
    compilar que GEMV."""

    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        for name in ("llm_rms_inv", "llm_rms_scale", "llm_rope", "llm_swiglu", "llm_attn_scores",
                     "llm_attn_chunk_max", "llm_attn_probs", "llm_attn_chunk_sum", "llm_attn_chunk_out",
                     "llm_attn_combine", "llm_gdn_paso"):
            # `llm_gdn_paso` falta en las bibliotecas compiladas antes de añadirla.
            if name != "llm_gdn_paso" or hasattr(self.lib, name):
                getattr(self.lib, name).restype = None

    def rmsnorm(self, x, w, eps=1e-6):
        """x float32 (T, D), w float32 (D,) → x / rms(x) · w por filas."""
        x2 = np.atleast_2d(x)
        t, d = x2.shape
        if w.shape != (d,):
            raise ValueError(f"w debe ser ({d},)")
        r = np.empty(t, np.float32)
        y = np.empty_like(x2)
        self.lib.llm_rms_inv(*_ptr(x2, np.float32), *_ptr(r, np.float32), _U64(d), _F32(eps))
        self.lib.llm_rms_scale(*_ptr(x2, np.float32), *_ptr(r, np.float32), *_ptr(w, np.float32),
                               *_ptr(y, np.float32), _U64(d))
        return y.reshape(x.shape)

    def rope(self, x, cos, sin):
        """x float32 (T, H, Dh); cos, sin float32 (T, Dh/2). Mitad rotada (rotate_half)."""
        t, h, dh = x.shape
        if cos.shape != (t, dh // 2) or sin.shape != cos.shape or dh % 2:
            raise ValueError(f"cos y sin deben ser ({t}, {dh // 2}) y Dh par")
        y = np.empty_like(x)
        self.lib.llm_rope(*_ptr(x, np.float32), *_ptr(cos, np.float32), *_ptr(sin, np.float32),
                          *_ptr(y, np.float32), _U64(h), _U64(dh))
        return y

    def swiglu(self, g, u):
        if g.shape != u.shape:
            raise ValueError("g y u deben tener la misma forma")
        y = np.empty_like(g)
        self.lib.llm_swiglu(*_ptr(g, np.float32), *_ptr(u, np.float32), *_ptr(y, np.float32))
        return y

    def deltanet(self, hist, slot, x, conv, a, dt, w, s, s2, nk, dk, con_silu=True, eps=1e-6):
        """Un token de una capa Gated DeltaNet. Devuelve la entrada de la proyección de salida
        (nv·dv) y deja en s2 el estado siguiente a s: dos buffers distintos (nv, dv, dk).
        hist (3, C), con C = 2·nk·dk + nv·dv, es un anillo con las entradas anteriores de la
        convolución: la más vieja está en la fila `slot`, y ahí hay que guardar después
        x[:C]. x = (qkv de C, z de nv·dv, b de nv, a de nv); conv (4, C); a y dt (nv,);
        w (dv,). La puerta de salida es silu(z) o, sin `con_silu`, sigmoid(z)."""
        nv, dv = a.size, w.size
        c, vn = 2 * nk * dk + nv * dv, nv * dv
        if nk < 1 or nv < nk or nv % nk or dt.shape != a.shape or a.ndim != 1 or w.ndim != 1:
            raise ValueError(f"cabezas incompatibles: nk = {nk}, a {a.shape}, dt {dt.shape}, w {w.shape}")
        if not 0 <= slot < 3 or hist.shape != (3, c) or conv.shape != (4, c) or x.shape != (c + vn + 2 * nv,):
            raise ValueError(f"con C = {c}, slot {slot}, hist {hist.shape}, conv {conv.shape} y x {x.shape} no valen")
        if s.shape != (nv, dv, dk) or s2.shape != s.shape or np.may_share_memory(s, s2):
            raise ValueError(f"s y s2 deben ser dos buffers ({nv}, {dv}, {dk})")
        if not hasattr(self.lib, "llm_gdn_paso"):
            raise RuntimeError("esta biblioteca no tiene llm_gdn_paso: compila otra vez lib/llm/decode.osir")
        y = np.empty(vn, np.float32)
        self.lib.llm_gdn_paso(*_ptr(hist, np.float32), *_ptr(x, np.float32), *_ptr(conv, np.float32),
                              *_ptr(a, np.float32), *_ptr(dt, np.float32), *_ptr(w, np.float32),
                              *_ptr(s, np.float32), *_ptr(s2, np.float32), *_ptr(y, np.float32),
                              _U64(slot), _U64(nk), _U64(dk), _F32(1.0 / np.sqrt(dk)), _F32(eps), ctypes.c_bool(con_silu))
        return y

    def attention(self, q, k, v, chunk=256, scale=None):
        """Un token: q float32 (H, Dh); k, v float16 (L, Hkv, Dh). Devuelve (H, Dh)."""
        h, dh = q.shape
        ln, hkv, dk = k.shape
        if dk != dh or v.shape != k.shape or h % hkv:
            raise ValueError("formas de q, k, v incompatibles")
        nc = (ln + chunk - 1) // chunk
        scale = 1.0 / np.sqrt(dh) if scale is None else scale
        s = np.empty((h, ln), np.float32)
        p = np.empty((h, ln), np.float32)
        pm = np.empty((h, nc), np.float32)
        pl = np.empty((h, nc), np.float32)
        po = np.empty((nc, h, dh), np.float32)
        o = np.empty((h, dh), np.float32)
        L, C, NC = _U64(ln), _U64(chunk), _U64(nc)
        self.lib.llm_attn_scores(*_ptr(q, np.float32), *_ptr(k, np.float16), *_ptr(s, np.float32),
                                 _U64(h), _U64(hkv), _U64(dh), L, _F32(scale))
        self.lib.llm_attn_chunk_max(*_ptr(s, np.float32), *_ptr(pm, np.float32), L, C, NC)
        self.lib.llm_attn_probs(*_ptr(s, np.float32), *_ptr(pm, np.float32), *_ptr(p, np.float32), L, C, NC)
        self.lib.llm_attn_chunk_sum(*_ptr(p, np.float32), *_ptr(pl, np.float32), L, C, NC)
        self.lib.llm_attn_chunk_out(*_ptr(p, np.float32), *_ptr(v, np.float16), *_ptr(po, np.float32),
                                    _U64(h), _U64(hkv), _U64(dh), L, C, NC)
        self.lib.llm_attn_combine(*_ptr(pm, np.float32), *_ptr(pl, np.float32), *_ptr(po, np.float32),
                                  *_ptr(o, np.float32), _U64(h), _U64(dh), NC)
        return o
