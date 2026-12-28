"""Formatos de pesos cuantizados: descuantizar los de GGUF y el formato Q4G de OSIR.

Q4G es el formato int4 que leen los núcleos de lib/llm/gemv.osir. Para una matriz de O
filas y K columnas (K múltiplo de 256), con grupos de 32 columnas y superbloques de 8 grupos:

    w[o, k] = d[o, b] * sc[o, g] * q[o, k] - dm[o, b] * mn[o, g]     g = k // 32, b = k // 256

    qs : uint8   (O, K/2)   dos códigos q de 4 bits por byte
    sc : uint8   (O, K/32)  escala del grupo, en unidades de d
    mn : uint8   (O, K/32)  mínimo del grupo, en unidades de dm
    d  : float32 (O, K/256)
    dm : float32 (O, K/256)

Los códigos van como en Q4_K de llama.cpp: cada 64 columnas ocupan 32 bytes; el nibble
bajo del byte l es la columna l y el alto, la columna l + 32. Por eso un Q4_K de GGUF pasa a
Q4G sin pérdida: d y dmin de f16 caben exactos en f32 y las escalas de 6 bits, en un byte.
Lo mismo el INT4 asimétrico de grupo 256 de Meta (sc = mn = 1, d = s, dm = z·s, producto
exacto en f32). Ocupa 4,75 bits por peso (Q4_K: 4,5).
"""

from dataclasses import dataclass

import numpy as np

GROUP = 32
SUPER = 256


@dataclass
class Q4F:
    """INT4 de Meta (`fractional_q4`, Muse Glimmer 1.5 INT4), tal como viene en el safetensors:
    w[o, k] = sc[o, k//256] * (q[o, k] + zp[o, k//256]); q en qs[o, k//2], nibble bajo si k
    es par. Lo lee llm_linear_q4f sin reempaquetar."""

    qs: np.ndarray  # uint8 (O, K/2)
    sc: np.ndarray  # float16 (O, K/256)
    zp: np.ndarray  # float16 (O, K/256)

    @property
    def shape(self):
        return self.qs.shape[0], self.qs.shape[1] * 2

    def __len__(self):
        return len(self.qs)

    def filas(self, cuales):
        """Solo esas filas: una lista (copia) o un corte."""
        return Q4F(self.qs[cuales], self.sc[cuales], self.zp[cuales])


def dequant_q4f(m: Q4F, dtype=np.float32):
    n, k = m.shape
    q = np.empty((n, k), np.uint8)
    q[:, 0::2] = m.qs & 0x0F
    q[:, 1::2] = m.qs >> 4
    g = q.astype(np.float32).reshape(n, k // 256, 256) + m.zp.astype(np.float32)[..., None]
    return (g * m.sc.astype(np.float32)[..., None]).reshape(n, k).astype(dtype)


def onnx_a_q4b(qs):
    """Códigos de MatMulNBits (fila de K/2 bytes; en cada bloque de 32, nibble bajo =
    columna par) al orden de Q4B. Sin pérdida: los mismos códigos."""
    n, k = qs.shape[0], qs.shape[1] * 2
    q = np.empty((n, k), np.uint8)
    q[:, 0::2] = qs & 0x0F
    q[:, 1::2] = qs >> 4
    return q4b_empaqueta(q)


def q4b_empaqueta(q):
    """Códigos (N, K) de 0 a 15 al orden de Q4B: en los 32 bytes de cada par de bloques, el
    nibble bajo del byte l es la columna l del bloque par y el alto, la del impar."""
    n, k = q.shape
    if k % 64:
        raise ValueError(f"K = {k}: Q4B pide un múltiplo de 64")
    p = q.reshape(n, k // 64, 2, 32)
    return np.ascontiguousarray((p[:, :, 0] | (p[:, :, 1] << 4)).reshape(n, k // 2), np.uint8)


def q4b_codigos(qs):
    """Inversa de q4b_empaqueta."""
    n, k = qs.shape[0], qs.shape[1] * 2
    p = qs.reshape(n, k // 64, 32)
    q = np.empty((n, k // 64, 2, 32), np.uint8)
    q[:, :, 0] = p & 0x0F
    q[:, :, 1] = p >> 4
    return q.reshape(n, k)


@dataclass
class Q4B:
    """`MatMulNBits` de ONNX Runtime con 4 bits y bloques de 32 (las exportaciones de
    onnx-community): w[o, k] = sc[o, k//32] * (q[o, k] + zp[o, k//32]), con zp = −(cero
    entero de 4 bits). Los códigos, en el orden de q4b_empaqueta. Lo lee llm_linear_q4b32."""

    qs: np.ndarray  # uint8 (O, K/2)
    sc: np.ndarray  # float32 (O, K/32)
    zp: np.ndarray  # float32 (O, K/32): −cero; o uint8: el cero entero (q4b_cero_u8)
    finos: np.ndarray = None  # uint8 (O, K/4): dos bits más por peso (`q4b_finos`), si los tiene

    @property
    def shape(self):
        return self.qs.shape[0], self.qs.shape[1] * 2


def q4b_finos(w, m: Q4B) -> Q4B:
    """`m`, que sale de `w`, con dos bits más por peso: en qué cuarto de su paso cae, w ≈ sc·(q + zp + (r − 1,5)/4). Los códigos no cambian: sin los finos es
    el mismo modelo de 4 bits. Cada 64 columnas son 16 bytes, y el byte i lleva las columnas 2i, 32 + 2i, 2i + 1 y 33 + 2i, de abajo arriba.
    En un bloque de ceros la escala pasa a 0: con los finos no hay otra forma de que un peso valga cero justo, y sin él un canal muerto da subnormales."""
    n, k = m.shape
    sc = np.asarray(m.sc, np.float32)[..., None]
    t = np.asarray(w, np.float32).reshape(n, k // 32, 32) / sc - np.asarray(m.zp, np.float32)[..., None]
    d = t - q4b_codigos(np.asarray(m.qs)).astype(np.float32).reshape(t.shape)
    r = np.clip(np.floor(d * 4 + 2), 0, 3).astype(np.uint8).reshape(n, k // 64, 2, 32)
    finos = r[:, :, 0, 0::2] | r[:, :, 1, 0::2] << 2 | r[:, :, 0, 1::2] << 4 | r[:, :, 1, 1::2] << 6
    return Q4B(m.qs, np.where(np.asarray(m.sc) > np.float32(1e-8), m.sc, np.float32(0)), m.zp, finos.reshape(n, k // 4))


def q4b_cero_u8(m: Q4B) -> Q4B:
    """El mismo Q4B con el cero en un byte (zp = −z, z de 0 a 15): 21 bytes por bloque en
    vez de 24. Los núcleos (llm_linear_q4b32z, llm_linear_q4b32wq) dan lo mismo salvo el orden
    que permite reassoc. Sin pérdida:
    si algún cero no es un entero de 0 a 15, ValueError."""
    if m.zp.dtype == np.uint8:
        return m
    z = -np.asarray(m.zp, np.float32)
    zu = z.astype(np.uint8)
    if not np.array_equal(zu.astype(np.float32), z) or z.min(initial=0) < 0 or z.max(initial=0) > 15:
        raise ValueError("los ceros no son enteros de 0 a 15")
    return Q4B(qs=m.qs, sc=m.sc, zp=np.ascontiguousarray(zu), finos=m.finos)


@dataclass
class Q4P:
    """Un Q4B en paneles de 64 filas (`llm_linear_q4b32p` de lib/llm/gemv.osir): los mismos
    códigos, escalas y ceros en otro orden, con ceros en las filas que completan el último
    panel. Lo construye `GEMV.paneles`. 0,66 bytes por peso en vez de 0,75."""
    qs: np.ndarray  # uint8 (P, K/32, 32, 32): columna del grupo, pareja de filas
    sc: np.ndarray  # float32 (P, K/32, 64)
    zp: np.ndarray  # uint8 (P, K/32, 32): el cero entero, dos filas por byte
    filas: int

    @property
    def shape(self):
        return self.filas, self.qs.shape[1] * 32


def q4p_escalas(m: Q4B):
    """Escalas y ceros de un Q4B en el orden de Q4P."""
    n, k = m.shape
    ng, p = k // 32, -(-n // 64)
    z = m.zp if m.zp.dtype == np.uint8 else -np.asarray(m.zp, np.float32)
    zu = z.astype(np.uint8)
    if not np.array_equal(zu, z) or zu.max(initial=0) > 15:
        raise ValueError("los paneles piden ceros enteros de 0 a 15")

    def paneles(a):
        r = np.zeros((p * 64, ng), a.dtype)
        r[:n] = a
        return r.reshape(p, 64, ng).transpose(0, 2, 1)
    zb = paneles(zu)
    return np.ascontiguousarray(paneles(np.asarray(m.sc, np.float32))), np.ascontiguousarray(zb[..., 0::2] | (zb[..., 1::2] << 4))


def dequant_q4b(m: Q4B, filas=None, dtype=np.float32):
    """Descuantiza todas las filas, o las de `filas` (para un embedding)."""
    qs, sc, zp = (m.qs, m.sc, m.zp) if filas is None else (m.qs[filas], m.sc[filas], m.zp[filas])
    if np.asarray(zp).dtype == np.uint8:
        zp = -np.asarray(zp, np.float32)
    n, k = qs.shape[0], qs.shape[1] * 2
    g = q4b_codigos(np.asarray(qs)).astype(np.float32).reshape(n, k // 32, 32) + np.asarray(zp, np.float32)[..., None]
    if m.finos is not None:
        f = np.asarray(m.finos if filas is None else m.finos[filas]).reshape(n, k // 64, 16)
        f = np.stack([f >> 2 * i & 3 for i in range(4)], -1).reshape(n, k // 64, 16, 2, 2).transpose(0, 1, 4, 2, 3)  # (bloque de 64, 16 bytes, columna par o impar, mitad)
        g += (f.reshape(n, k // 32, 32) - np.float32(1.5)) / 4
    return (g * np.asarray(sc, np.float32)[..., None]).reshape(n, k).astype(dtype)


def quantize_q4b(w):
    """Para pruebas: como MatMulNBits asimétrico, con cero entero."""
    n, k = w.shape
    g = w.reshape(n, k // 32, 32)
    lo, hi = np.minimum(g.min(axis=2), 0), np.maximum(g.max(axis=2), 0)
    sc = np.maximum((hi - lo) / 15, 1e-8).astype(np.float32)
    z = np.clip(np.rint(-lo / sc), 0, 15)
    q = np.clip(np.rint(g / sc[..., None] + z[..., None]), 0, 15).astype(np.uint8).reshape(n, k)
    return Q4B(qs=q4b_empaqueta(q), sc=sc, zp=(-z).astype(np.float32))


def quantize_q4f(w):
    """Para pruebas: códigos y ceros fraccionarios aleatorios que aproximan w."""
    n, k = w.shape
    g = w.reshape(n, k // 256, 256)
    lo, hi = g.min(axis=2), g.max(axis=2)
    sc = np.maximum((hi - lo) / 15, 1e-8).astype(np.float16)
    zp = (lo / sc.astype(np.float32)).astype(np.float16)
    q = np.clip(np.rint(g / sc.astype(np.float32)[..., None] - zp.astype(np.float32)[..., None]), 0, 15).astype(np.uint8)
    q = q.reshape(n, k)
    return Q4F(qs=(q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), sc=sc, zp=zp)


@dataclass
class Q4G:
    qs: np.ndarray
    sc: np.ndarray
    mn: np.ndarray
    d: np.ndarray
    dm: np.ndarray

    @property
    def shape(self):
        return (self.qs.shape[0], self.qs.shape[1] * 2)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.qs, self.sc, self.mn, self.d, self.dm))


def bf16_to_f32(u):
    """uint16 con bits de bf16 → float32 (exacto)."""
    return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 → uint16 de bf16, redondeo al par más cercano (como torch)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((b >> 16) & 1) + 0x7FFF
    out = ((b + r) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    out[nan] = 0x7FC0
    return out


# --- Q4G -----------------------------------------------------------------------------------

def pack_codes(q):
    """Códigos (O, K) en 0..15 → bytes (O, K/2) con el orden de Q4_K."""
    o, k = q.shape
    c = q.reshape(o, k // 64, 2, 32).astype(np.uint8)
    return (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).reshape(o, k // 2)


def unpack_codes(qs):
    o, h = qs.shape
    b = qs.reshape(o, h // 32, 32)
    return np.stack([b & 15, b >> 4], axis=2).reshape(o, h * 2)


def dequant_q4g(m):
    o, k = m.shape
    q = unpack_codes(m.qs).astype(np.float32).reshape(o, k // GROUP, GROUP)
    d = np.repeat(m.d, SUPER // GROUP, axis=1)
    dm = np.repeat(m.dm, SUPER // GROUP, axis=1)
    s = d * m.sc.astype(np.float32)
    mm = dm * m.mn.astype(np.float32)
    return (s[:, :, None] * q - mm[:, :, None]).reshape(o, k)


def quantize_q4g(w):
    """float32 (O, K) → Q4G, redondeo al más cercano en dos niveles (como Q4_K, sin
    la búsqueda de escala de llama.cpp)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    o, k = w.shape
    if k % SUPER:
        raise ValueError(f"K = {k} no es múltiplo de {SUPER}")
    g = w.reshape(o, k // GROUP, GROUP)
    lo = np.minimum(g.min(axis=2), 0.0)
    hi = g.max(axis=2)
    s = (hi - lo) / 15.0
    m = -lo

    def two_level(v):
        sb = v.reshape(o, k // SUPER, SUPER // GROUP)
        top = sb.max(axis=2) / 255.0
        safe = np.where(top > 0, top, 1.0)
        u = np.clip(np.rint(sb / safe[:, :, None]), 0, 255).astype(np.uint8)
        return top.astype(np.float32), u.reshape(o, k // GROUP)

    d, sc = two_level(s)
    dm, mn = two_level(m)
    se = np.repeat(d, SUPER // GROUP, axis=1) * sc.astype(np.float32)
    me = np.repeat(dm, SUPER // GROUP, axis=1) * mn.astype(np.float32)
    safe = np.where(se > 0, se, 1.0)
    q = np.clip(np.rint((g + me[:, :, None]) / safe[:, :, None]), 0, 15)
    q = np.where(se[:, :, None] > 0, q, 0).astype(np.uint8).reshape(o, k)
    return Q4G(pack_codes(q), sc, mn, d, dm)


# --- GGUF ----------------------------------------------------------------------------------

def _f16(raw, a, b):
    return raw[:, a:b].copy().view(np.float16).astype(np.float32)


def _blocks(raw, nbytes):
    rows, width = raw.shape
    return raw.reshape(rows * (width // nbytes), nbytes), rows


def _q4k_scales(s):
    """12 bytes de Q4_K → escalas y mínimos de 6 bits de los 8 grupos."""
    sc = np.empty((s.shape[0], 8), np.uint8)
    mn = np.empty((s.shape[0], 8), np.uint8)
    sc[:, :4] = s[:, 0:4] & 63
    mn[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def q4k_to_q4g(raw):
    """Q4_K crudo (filas, bytes) → Q4G, sin pérdida."""
    blk, rows = _blocks(raw, 144)
    nb = blk.shape[0] // rows
    d = _f16(blk, 0, 2).reshape(rows, nb)
    dm = _f16(blk, 2, 4).reshape(rows, nb)
    sc, mn = _q4k_scales(blk[:, 4:16])
    qs = np.ascontiguousarray(blk[:, 16:144]).reshape(rows, nb * 128)
    return Q4G(qs, sc.reshape(rows, nb * 8), mn.reshape(rows, nb * 8), d, dm)


def dequant_q4k(raw):
    return dequant_q4g(q4k_to_q4g(raw))


def dequant_q5k(raw):
    """Q5_K: las escalas y los mínimos de Q4_K, y códigos de 5 bits: 4 en los 128 últimos bytes y el
    quinto en los 32 de en medio (el bit g del byte l es el de la columna l del grupo g)."""
    blk, rows = _blocks(raw, 176)
    como_q4k = np.concatenate([blk[:, :16], blk[:, 48:]], axis=1)
    g = q4k_to_q4g(como_q4k)
    sc, mn = g.sc.astype(np.float32), g.mn.astype(np.float32)
    h, qs = blk[:, 16:48].astype(np.int32), blk[:, 48:].reshape(-1, 4, 32).astype(np.int32)
    out = np.empty((blk.shape[0], 8, 32), np.float32)
    for j in range(8):
        q = ((qs[:, j // 2] >> (4 * (j & 1))) & 15) | (((h >> j) & 1) << 4)
        out[:, j] = g.d * sc[:, j:j + 1] * q - g.dm * mn[:, j:j + 1]
    return out.reshape(rows, -1)


def dequant_q6k(raw):
    blk, rows = _blocks(raw, 210)
    ql = blk[:, 0:128].astype(np.int32)
    qh = blk[:, 128:192].astype(np.int32)
    sc = blk[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = _f16(blk, 208, 210)
    out = np.empty((blk.shape[0], 256), np.float32)
    for n in range(2):
        l, h, s = ql[:, 64 * n:64 * n + 64], qh[:, 32 * n:32 * n + 32], sc[:, 8 * n:8 * n + 8]
        q1 = (l[:, :32] & 15) | (((h >> 0) & 3) << 4)
        q2 = (l[:, 32:] & 15) | (((h >> 2) & 3) << 4)
        q3 = (l[:, :32] >> 4) | (((h >> 4) & 3) << 4)
        q4 = (l[:, 32:] >> 4) | (((h >> 6) & 3) << 4)
        for j, q in enumerate((q1, q2, q3, q4)):
            # 32 columnas: las 16 primeras con la escala is, las 16 siguientes con is + 1.
            sj = np.repeat(s[:, 2 * j:2 * j + 2], 16, axis=1)
            out[:, 128 * n + 32 * j:128 * n + 32 * j + 32] = d * sj * (q - 32)
    return out.reshape(rows, -1)


def dequant_q8_0(raw):
    blk, rows = _blocks(raw, 34)
    d = _f16(blk, 0, 2)
    q = blk[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, -1)


def dequant_q4_0(raw):
    blk, rows = _blocks(raw, 18)
    d = _f16(blk, 0, 2)
    b = blk[:, 2:18].astype(np.int32)
    q = np.concatenate([b & 15, b >> 4], axis=1) - 8
    return (d * q).reshape(rows, -1)


DEQUANT = {"Q4_K": dequant_q4k, "Q5_K": dequant_q5k, "Q6_K": dequant_q6k, "Q8_0": dequant_q8_0, "Q4_0": dequant_q4_0}


@dataclass
class Bloques:
    """Una matriz tal como está en un GGUF o en un safetensors, que puede ser una vista del fichero: la leen los
    productos de lib/llm/gguf.osir sin convertirla. `tipo` es el de GGUF. BF16 no va aquí: es un array uint16."""

    tipo: str  # Q4_K, Q5_K, Q6_K, Q8_0, F16 o F32
    datos: np.ndarray  # uint8 (N, bytes por fila)
    columnas: int

    TIPOS = ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16", "F32")

    @property
    def shape(self):
        return self.datos.shape[0], self.columnas


@dataclass
class Filas:
    """Varias matrices con las mismas columnas, una debajo de otra y cada una en su formato (`apila`)."""

    partes: list

    @property
    def shape(self):
        return sum(m.shape[0] for m in self.partes), self.partes[0].shape[1]


def apila(mats):
    """Una matriz con las filas de todas. Las del mismo formato que están seguidas en memoria, como suelen estar en su
    fichero, quedan en una sola vista: un producto en vez de varios. No copia nada."""
    partes = []
    for m in mats:
        if partes and m.shape[1] != partes[0].shape[1]:
            raise ValueError(f"matrices de {partes[0].shape[1]} y {m.shape[1]} columnas")
        a = partes[-1] if partes else None
        crudos = [x.datos if isinstance(x, Bloques) else x for x in (a, m)]
        if (type(a) is type(m) and isinstance(m, (Bloques, np.ndarray)) and getattr(a, "tipo", None) == getattr(m, "tipo", None)
                and crudos[0].dtype == crudos[1].dtype and crudos[0].ctypes.data + crudos[0].nbytes == crudos[1].ctypes.data
                and (junta := _seguidas(*crudos)) is not None):
            partes[-1] = Bloques(m.tipo, junta, m.columnas) if isinstance(m, Bloques) else junta
        else:
            partes.append(m)
    return partes[0] if len(partes) == 1 else Filas(partes)


def _seguidas(a, b):
    """Una vista con las filas de `a` y las de `b`, que empiezan donde acaban las de `a`, o None si no son del mismo fichero."""
    def raiz(x):
        while isinstance(x.base, np.ndarray):
            x = x.base
        return x.base.obj if isinstance(x.base, memoryview) else x.base  # `frombuffer` hace una vista distinta cada vez.

    if raiz(a) is None or raiz(a) is not raiz(b):
        return None
    v = np.lib.stride_tricks.as_strided(a, (len(a) + len(b), a.shape[1]), (a.shape[1] * a.itemsize, a.itemsize), writeable=False)
    return v


def filas_f32(m, filas=None):
    """Las filas pedidas de una matriz en cualquier formato, o todas, en f32: para los embeddings."""
    if isinstance(m, Q4B):
        return dequant_q4b(m, filas)
    if isinstance(m, Q4P):
        # Inversa de llm_q4b32_paneles. Dos filas sucesivas comparten un byte.
        ids = np.arange(m.filas) if filas is None else np.atleast_1d(np.arange(m.filas)[filas])
        panel, fila = ids // 64, ids % 64
        turno = ((fila % 2)*4).astype(np.uint8)
        q = (m.qs[panel, :, :, fila//2] >> turno[:, None, None]) & 15
        z = (m.zp[panel, :, fila//2] >> turno[:, None]) & 15
        return ((q.astype(np.float32)-z[..., None])*m.sc[panel, :, fila, None]).reshape(len(ids), m.shape[1])
    if isinstance(m, Q4F):
        return dequant_q4f(m if filas is None else m.filas(filas))
    if isinstance(m, Filas):
        if filas is not None:
            raise ValueError("de una matriz por partes solo se abren todas las filas")
        return np.concatenate([filas_f32(p) for p in m.partes])
    crudo = m.datos if isinstance(m, Bloques) else m
    crudo = crudo if filas is None else crudo[filas]
    if not isinstance(m, Bloques):
        return bf16_to_f32(crudo)
    if m.tipo in ("F16", "F32"):
        return np.ascontiguousarray(crudo).view(np.float16 if m.tipo == "F16" else np.float32).astype(np.float32)
    return DEQUANT[m.tipo](np.ascontiguousarray(crudo))


def gguf_f32(g, name):
    """Un tensor de un GGUF como float32 (para pruebas y para tensores pequeños)."""
    t = g.tensors[name]
    a = g.tensor(name)
    if t.type_name == "BF16":
        return bf16_to_f32(a)
    if t.type_name in ("F32", "F16", "F64"):
        return a.astype(np.float32)
    if t.type_name not in DEQUANT:
        raise NotImplementedError(f"{name}: {t.type_name} sin descuantizar")
    return DEQUANT[t.type_name](a).reshape(t.shape)
