"""Motor genérico de compilación de pasos en lote (GPU+CPU) para modelos OSIR.

Analiza los pesos (`Q4B`, `Q4F`, `Q4G`, `bf16` y los de GGUF) y los tipos de capa (`CapaDeltaNet`,
`CapaAtencion`) sin depender de nombres de modelos, empaqueta ceros Q4B de 4 bits
(`zp4`) sin pérdida cuando proceda, mantiene activaciones en una única arena contigua
residente y preconstruye planes estáticos de `ctypes` tanto para GPU en lote como para
CPU (ejecución directa o repetición automática si el lote de la GPU atrapa o da un
subnormal).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import contextlib
import ctypes
import json
import os
import re
import subprocess
import sys
from typing import Any, Optional

import numpy as np

try:
    from . import automatico, bloque_gpu, mma_gpu, paginas_gpu
    from .cuantiza import Bloques, Filas, Q4B, Q4F, Q4G, dequant_q4f
    from .nucleos import GGUF_NUCLEO, suelta_al_morir
except ImportError:
    import automatico
    import bloque_gpu
    import mma_gpu
    import paginas_gpu
    from cuantiza import Bloques, Filas, Q4B, Q4F, Q4G, dequant_q4f
    from nucleos import GGUF_NUCLEO, suelta_al_morir

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = ".dylib" if sys.platform == "darwin" else ".so"
LIB = os.path.join(RAIZ, "build", f"libllm_lote{EXT}")

# Las CPU de este proceso, que en un contenedor pueden ser menos que las del equipo.
_CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
TROZO = 64  # Logits por máximo: para elegir el mayor sin traerlos todos de la GPU.
RESERVA = 128 << 20  # Bytes de GPU que quedan libres al abrir una conversación: para el paso de datos y los grafos.
_C_VP = ctypes.c_void_p
_C_I64 = ctypes.c_int64
_C_U64 = ctypes.c_uint64
_C_F32 = ctypes.c_float

_SIGNATURES = {
    "q35_block_sums": [_C_VP, _C_I64, _C_VP, _C_I64],
    "q35_add": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64],
    "q35_copy": [_C_VP, _C_I64, _C_VP, _C_I64],
    "q35_to_f16": [_C_VP, _C_I64, _C_VP, _C_I64],
    "q35_conv": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "q35_row_inv": [_C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_F32, _C_F32],
    "q35_qk_row_inv": [_C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_F32],
    "q35_gdn_gates": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64],
    "q35_gdn_delta": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "q35_gdn_state": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "q35_gdn_out": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_F32],
    "q35_gated": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64],
    "q35_gated_sigmoid": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64],
    "q35_rms_scale": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64],
    "q35_norm_rope": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "q35_norm_rope_f16": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "q35_attn_scores_u32": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64, _C_U64, _C_F32],
    "q35_attn_out_gate": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64],
    "q35_attn_combine_gate": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64],
    "llm_linear_q4b32": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "llm_linear_q4b32w": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "q35_linear_q4b32_zp4": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "q35_linear_q4b32_m": [_C_VP, _C_I64] * 5 + [_C_U64, _C_U64],
    "q35_linear_q4b32_cpu_zp4": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "llm_linear_q4f": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "llm_abre_q4f": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64],
    "llm_linear_bf16": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    # Los de lib/llm/gemv_e16.osir y pasada.osir, con núcleos tensor (mma_gpu.GENERADOS).
    "llm_e16_entrada": [_C_VP, _C_I64, _C_VP, _C_I64, ctypes.c_uint32],
    **{f"llm_linear_q4f_e{b}": [_C_VP, _C_I64] * 5 + [_C_U64, _C_U64] for b in (12, 16)},
    "llm_pasada_filas": [_C_VP, _C_I64] * 4 + [_C_F32] + [_C_U64] * 6,
    "llm_pasada_bloque": [_C_VP, _C_I64] * 4 + [_C_F32] + [_C_U64] * 7,
    "llm_pasada_junta": [_C_VP, _C_I64] * 2 + [_C_U64] * 5,
    "llm_pasada_junta_puerta": [_C_VP, _C_I64] * 3 + [_C_U64] * 6,
    "llm_linear_bf16_aprox": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "llm_linear_bf16_nulos": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    "llm_linear_q4g": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64],
    **{"gguf_lineal_" + n: [_C_VP, _C_I64] * a + [_C_U64, _C_U64] for n, a in (
        ("q4_k", 4), ("q5_k", 4), ("q6_k", 3), ("q8_0", 3), ("q4_k_w", 4), ("q5_k_w", 4), ("q6_k_w", 3), ("q8_0_w", 3), ("f16", 3), ("f32", 3),
        ("q4_k_m", 3), ("q5_k_m", 3), ("q6_k_m", 3), ("q8_0_m", 3))},
    "gguf_junta": [_C_VP, _C_I64] * 3 + [_C_U64],
    "llm_swiglu": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64],
    "llm_swiglu_filas": [_C_VP, _C_I64, _C_VP, _C_I64, _C_U64],
    "llm_rms_scale_filas": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64],
    "llm_attn_chunk_max": [_C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "llm_attn_probs": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "llm_attn_chunk_sum": [_C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    "llm_attn_chunk_out": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64, _C_U64],
    "llm_attn_combine": [_C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64, _C_U64, _C_U64, _C_U64],
    # Edición de pesos opcional (lib/llm/edicion.osir, engine/edicion.py).
    "llm_lowrank_proj_filas": [_C_VP, _C_I64] * 3 + [_C_U64] * 2,
    "llm_lowrank_suma_filas": [_C_VP, _C_I64] * 4 + [_C_U64] * 4,
    **bloque_gpu.FIRMAS,
}


def construye_lib_llm(hilos=6, lib=LIB, target="auto", osirc=None):
    """Junta los módulos de `llm_lote` (engine/osir.json, los mismos que instala el paquete) y los compila con osirc build-lib."""
    lib_abs = os.path.abspath(lib)
    os.makedirs(os.path.dirname(lib_abs), exist_ok=True)
    partes = []
    with open(os.path.join(RAIZ, "engine", "osir.json"), encoding="utf-8") as fp:
        fuentes = next(b["sources"] for b in json.load(fp)["libraries"] if b["name"] == "llm_lote")
    for f in fuentes:
        with open(os.path.join(RAIZ, "engine", f), encoding="utf-8") as fp:
            s = fp.read()
        partes.append(f"; ---- {f.removeprefix('../')}\n" + re.sub(r"^module [^\n]*\n", "", s, count=1))
    src = os.path.splitext(lib_abs)[0] + ".osir"
    with open(src, "w") as fp:
        fp.write("module osir.llm.lote v1\n\n" + "\n".join(partes))
    if osirc is None:
        osirc = os.environ.get("OSIRC")
    if osirc is None:
        rel = os.path.join(RAIZ, "target", "release", "osirc")
        dbg = os.path.join(RAIZ, "target", "debug", "osirc")
        osirc = rel if os.path.exists(rel) else (dbg if os.path.exists(dbg) else rel)
    subprocess.run([osirc, "build-lib", f"--threads={hilos}", f"--target={target}", src, "-o", lib_abs], check=True)
    return lib


def seguidas(filas):
    """Los grupos de números seguidos de una lista, como (dónde empieza, su primer número, cuántos)."""
    j = 0
    while j < len(filas):
        i, n = filas[j], 1
        while j + n < len(filas) and filas[j + n] == i + n:
            n += 1
        yield j, i, n
        j += n


def pack_zp4(zp):
    """Empaqueta ceros Q4B (enteros exactos en [-15, 0], forma (N, K/32)) en uint8 (N, K/64):
    nibble bajo = -zp del bloque par 2c, nibble alto = -zp del bloque impar 2c+1."""
    zp_arr = np.asarray(zp)
    if zp_arr.ndim != 2 or zp_arr.shape[1] % 2 != 0:
        raise ValueError(f"zp4 requiere forma (N, K/32) con K/32 par, recibido {zp_arr.shape}")
    neg = -np.asarray(zp_arr, np.float32)
    if not np.all(np.isfinite(neg) & (neg == np.floor(neg)) & (neg >= 0.0) & (neg <= 15.0)):
        raise ValueError("zp4 requiere ceros enteros exactos en [-15, 0]")
    u = neg.astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4), np.uint8)


@dataclass
class PesoOpt:
    """Descriptor de matriz lineal optimizada según formato de pesos y destino."""

    kind: str  # "q4b_zp4" | "q4b_w" | "q4b" | "q4f" | "bf16" | "q4g" | uno de `Bloques.TIPOS` | "filas"
    shape: tuple[int, int]
    raw: Any
    arrays: list[np.ndarray]
    bytes_saved: int = 0
    needs_xs: bool = False
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    partes: list = field(default_factory=list)  # De "filas": el `PesoOpt` de cada una.

    def filas(self, desde, hasta):
        """Solo esas filas, sin copiar nada: todos los formatos van por filas."""
        if self.partes:
            suyas, i = [], 0
            for p in self.partes:
                a, b = max(desde - i, 0), min(hasta - i, p.shape[0])
                if a < b:
                    suyas.append(p.filas(a, b))
                i += p.shape[0]
            return suyas[0] if len(suyas) == 1 else _por_filas(suyas, self.raw)
        extra = {k: a.reshape(self.shape[0], -1)[desde:hasta].reshape(-1) for k, a in self.extra.items()}
        return PesoOpt(self.kind, (hasta - desde, self.shape[1]), self.raw, list(extra.values()), needs_xs=self.needs_xs, extra=extra)


def _por_filas(partes, raw):
    de = np.cumsum([0] + [p.shape[0] for p in partes]).astype(np.uint32)
    return PesoOpt("filas", (int(de[-1]), partes[0].shape[1]), raw, [a for p in partes for a in p.arrays] + [de],
                   bytes_saved=sum(p.bytes_saved for p in partes), needs_xs=any(p.needs_xs for p in partes), extra={"de": de}, partes=partes)


def detecta_peso(m, destino="gpu", allow_zp4=True) -> PesoOpt:
    """Inspecciona el tipo de peso y devuelve las vistas y buffers óptimos para GPU/CPU."""
    if destino not in ("gpu", "cpu"):
        raise ValueError(f"destino debe ser 'gpu' o 'cpu', recibido {destino!r}")

    if isinstance(m, Q4B):
        n, k = m.shape
        qs_2d = np.ascontiguousarray(m.qs, np.uint8)
        qs_u8 = qs_2d.reshape(-1)
        sc = np.ascontiguousarray(m.sc, np.float32)
        zp_raw = np.ascontiguousarray(m.zp)
        qw = qs_u8.view(np.uint32) if (k % 64 == 0 and qs_u8.nbytes % 4 == 0) else None

        z4 = None
        if allow_zp4 and hasattr(m, "zp4"):  # De un fichero preparado.
            z4 = m.zp4
        elif allow_zp4 and k % 64 == 0:
            zp_para_pack = (-zp_raw.astype(np.float32)) if zp_raw.dtype == np.uint8 else zp_raw
            try:
                z4 = pack_zp4(zp_para_pack)
            except ValueError:
                z4 = None

        if z4 is not None:
            extra = {"qs": qs_u8, "sc": sc, "zp4": z4}
            if qw is not None:
                extra["qw"] = qw
            return PesoOpt(
                kind="q4b_zp4",
                shape=(n, k),
                raw=m,
                arrays=[qs_u8, sc, z4],
                bytes_saved=int(zp_raw.nbytes - z4.nbytes),
                needs_xs=(destino == "cpu"),
                extra=extra,
            )

        zp_f32 = (-zp_raw.astype(np.float32)) if zp_raw.dtype == np.uint8 else np.ascontiguousarray(zp_raw, np.float32)
        extra = {"qs": qs_u8, "sc": sc, "zp": zp_f32}
        if qw is not None:
            extra["qw"] = qw
        kind = "q4b_w" if (destino == "gpu" and k % 64 == 0) else "q4b"
        return PesoOpt(
            kind=kind,
            shape=(n, k),
            raw=m,
            arrays=[qs_u8, sc, zp_f32],
            bytes_saved=0,
            needs_xs=True,
            extra=extra,
        )

    if isinstance(m, Q4F):
        n, k = m.shape
        qs = np.ascontiguousarray(m.qs, np.uint8)
        qw = qs.reshape(-1).view(np.uint32)
        sc = np.ascontiguousarray(m.sc, np.float16)
        zp = np.ascontiguousarray(m.zp, np.float16)
        return PesoOpt(
            kind="q4f",
            shape=(n, k),
            raw=m,
            arrays=[qs, sc, zp],
            bytes_saved=0,
            needs_xs=False,
            extra={"qw": qw, "sc": sc, "zp": zp},
        )

    if isinstance(m, Q4G):
        n, k = m.shape
        qs = np.ascontiguousarray(m.qs, np.uint8)
        sc = np.ascontiguousarray(m.sc, np.uint8)
        mn = np.ascontiguousarray(m.mn, np.uint8)
        d = np.ascontiguousarray(m.d, np.float32)
        dm = np.ascontiguousarray(m.dm, np.float32)
        return PesoOpt(
            kind="q4g",
            shape=(n, k),
            raw=m,
            arrays=[qs, sc, mn, d, dm],
            bytes_saved=0,
            needs_xs=True,
            extra={"qs": qs, "sc": sc, "mn": mn, "d": d, "dm": dm},
        )

    if isinstance(m, np.ndarray) and m.dtype == np.uint16 and m.ndim == 2:
        n, k = m.shape
        w = np.ascontiguousarray(m, np.uint16)
        return PesoOpt(
            kind="bf16",
            shape=(n, k),
            raw=m,
            arrays=[w],
            bytes_saved=0,
            needs_xs=False,
            extra={"w": w},
        )

    if isinstance(m, Bloques):
        q = m.datos.reshape(-1)
        de_gpu, con_xs = GGUF_NUCLEO[m.tipo][1:]
        extra = {"q": q.view({"F16": np.float16, "F32": np.float32}.get(m.tipo, np.uint8))}
        if de_gpu is not None:
            extra["qw"] = q.view(de_gpu)
        return PesoOpt(kind=m.tipo, shape=m.shape, raw=m, arrays=[q], needs_xs=con_xs, extra=extra)

    if isinstance(m, Filas):
        return _por_filas([detecta_peso(p, destino, allow_zp4) for p in m.partes], m)

    raise TypeError(f"tipo de peso no soportado: {type(m)}")


@dataclass
class CapaDeltaNet:
    """Descriptor tipado de una capa Gated DeltaNet."""

    idx: int
    nk: int
    nv: int
    dk: int
    dv: int
    cdim: int
    gate_act: str  # "silu" | "sigmoid"
    qkvzba: Any
    out: Any
    conv: np.ndarray
    A: np.ndarray
    dt: np.ndarray
    norm: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    gu: Any
    down: Any
    eps: float
    n_post_attn: Optional[np.ndarray] = None
    n_post_ff: Optional[np.ndarray] = None
    post_eps: float = 1e-8


@dataclass
class CapaAtencion:
    """Descriptor tipado de una capa de atención GQA (completa o con ventana)."""

    idx: int
    h: int
    hkv: int
    dh: int
    rot: int
    window: Optional[int]
    interleaved_gate: bool
    qk_norm: bool
    qk_scale: float
    qkv: Any
    o: Any
    qn: Optional[np.ndarray]
    kn: Optional[np.ndarray]
    n1: np.ndarray
    n2: np.ndarray
    gu: Any
    down: Any
    eps: float
    n_post_attn: Optional[np.ndarray] = None
    n_post_ff: Optional[np.ndarray] = None
    post_eps: float = 1e-8
    has_gate: bool = True


def _pick(d, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _as_f32(a):
    return np.ascontiguousarray(a, np.float32)


def detecta_capas(cfg, capas) -> list[Any]:
    """Infiere descriptores tipados (`CapaDeltaNet` / `CapaAtencion`) desde `cfg` y `capas`."""
    c = cfg.get("text_config", cfg)
    tipos = c.get("layer_types")
    default_eps = float(c.get("rms_norm_eps", 1e-6))
    default_post_eps = float(c.get("post_norm_eps", 1e-8))
    rope_params = c.get("rope_parameters") or {}
    partial_rope = float(rope_params.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
    layer_thetas = c.get("layer_rope_theta")
    qk_scale = float(c.get("qk_scale_factor", 1.0))

    out = []
    for idx, L in enumerate(capas):
        if isinstance(L, (CapaDeltaNet, CapaAtencion)):
            out.append(L)
            continue

        if tipos is not None and idx < len(tipos):
            ltype = tipos[idx]
        elif "qkvzba" in L or "conv" in L:
            ltype = "linear_attention"
        else:
            ltype = "full_attention"

        n1 = _as_f32(_pick(L, "n1", "n_in"))
        n2 = _as_f32(_pick(L, "n2", "n_pre_ff"))
        gu = _pick(L, "gu", "mlp_in")
        down = L["down"]
        n_post_attn = L.get("n_post_attn")
        n_post_ff = L.get("n_post_ff")
        if n_post_attn is not None:
            n_post_attn = _as_f32(n_post_attn)
        if n_post_ff is not None:
            n_post_ff = _as_f32(n_post_ff)
        eps = float(L.get("eps", default_eps))
        post_eps = float(L.get("post_eps", default_post_eps))

        if ltype == "linear_attention":
            nk = int(c["linear_num_key_heads"])
            nv = int(c["linear_num_value_heads"])
            dk = int(c["linear_key_head_dim"])
            dv = int(c["linear_value_head_dim"])
            if nv % nk != 0:
                raise ValueError(f"capa {idx}: nv={nv} no es múltiplo de nk={nk}")
            cdim = 2 * nk * dk + nv * dv
            gate_act = L.get("gate_act", "silu")
            if gate_act not in ("silu", "sigmoid"):
                raise ValueError(f"capa {idx}: gate_act inválido {gate_act!r}")
            conv = _as_f32(L["conv"])
            if conv.shape == (cdim, 4) and cdim != 4:
                conv = np.ascontiguousarray(conv.T, np.float32)
            if conv.shape != (4, cdim):
                raise ValueError(f"capa {idx}: conv debe tener forma (4, {cdim}), recibido {conv.shape}")
            out.append(CapaDeltaNet(
                idx=idx,
                nk=nk,
                nv=nv,
                dk=dk,
                dv=dv,
                cdim=cdim,
                gate_act=gate_act,
                qkvzba=L["qkvzba"],
                out=L["out"],
                conv=conv,
                A=_as_f32(L["A"]),
                dt=_as_f32(L["dt"]),
                norm=_as_f32(L["norm"]),
                n1=n1,
                n2=n2,
                gu=gu,
                down=down,
                eps=eps,
                n_post_attn=n_post_attn,
                n_post_ff=n_post_ff,
                post_eps=post_eps,
            ))
            continue

        if ltype not in ("full_attention", "sliding_attention"):
            raise ValueError(f"capa {idx}: tipo desconocido {ltype!r}")

        h = int(c["num_attention_heads"])
        hkv = int(c["num_key_value_heads"])
        dh = int(c["head_dim"])
        if h % hkv != 0:
            raise ValueError(f"capa {idx}: h={h} no es múltiplo de hkv={hkv}")

        qkv = _pick(L, "qkv", "attn_in")
        qkv_rows = qkv.shape[0]
        if qkv_rows == (h + 2 * hkv) * dh:
            has_gate = False
            interleaved_gate = False
        elif qkv_rows == h * 2 * dh + 2 * hkv * dh:
            has_gate = True
            if "interleaved_gate" in L:
                interleaved_gate = bool(L["interleaved_gate"])
            elif "attn_in" in L and "qkv" not in L:
                interleaved_gate = False
            elif n_post_attn is not None or n_post_ff is not None or "qk_scale_factor" in c or "post_norm_eps" in c:
                interleaved_gate = False
            else:
                interleaved_gate = True
        else:
            raise ValueError(
                f"capa {idx}: qkv tiene {qkv_rows} filas, incompatible con h={h}, hkv={hkv}, dh={dh}"
            )

        window = int(c["sliding_window"]) if ltype == "sliding_attention" and c.get("sliding_window") else None
        if "rot" in L and L["rot"] is not None:
            rot = int(L["rot"])
        elif layer_thetas is not None:
            th = layer_thetas[idx] if idx < len(layer_thetas) else 0
            rot = int(dh * partial_rope) if th else 0
        else:
            rot = int(dh * partial_rope)

        if rot < 0 or rot > dh or rot % 2 != 0:
            raise ValueError(f"capa {idx}: rot={rot} inválido para head_dim={dh}")

        qn = _as_f32(L["qn"]) if L.get("qn") is not None else None
        kn = _as_f32(L["kn"]) if L.get("kn") is not None else None
        qk_norm = qn is not None and kn is not None

        out.append(CapaAtencion(
            idx=idx,
            h=h,
            hkv=hkv,
            dh=dh,
            rot=rot,
            window=window,
            interleaved_gate=interleaved_gate,
            qk_norm=qk_norm,
            qk_scale=qk_scale,
            qkv=qkv,
            o=L["o"],
            qn=qn,
            kn=kn,
            n1=n1,
            n2=n2,
            gu=gu,
            down=down,
            eps=eps,
            n_post_attn=n_post_attn,
            n_post_ff=n_post_ff,
            post_eps=post_eps,
            has_gate=has_gate,
        ))
    return out


class CompiladorLote:
    """Compila un paso completo (token -> logits) en planes GPU por lotes y CPU."""

    CON_FINOS = False  # ¿Usa los bits finos de un Q4B? Los de aquí, no: solo mirarían los códigos.

    def __init__(self, lib_path, cfg, capas, norm_final, lm_head, cos, sin,
                 contexto=4096, chunk=512, destino="auto", allow_zp4=None,
                 gemv_helper=None, embed_norm=False):
        if destino not in ("auto", "gpu", "cpu"):
            raise ValueError(f"destino inválido: {destino!r}")
        self.cfg = cfg.get("text_config", cfg)
        self.lib = ctypes.CDLL(os.fspath(lib_path))
        self.contexto = self.contexto_max = int(contexto)
        self.chunk = int(chunk)
        self.gemv_helper = gemv_helper
        self.embed_norm = bool(embed_norm)
        self.repetidos = 0
        self._hilos = None  # los de _acaba_filas
        self.unificada = sys.platform == "darwin"

        if destino == "auto":
            self.usa_gpu = hasattr(self.lib, "osir_rt_lote_inicio") and os.environ.get("OSIR_LOTE", "1") != "0"
        elif destino == "gpu":
            self.usa_gpu = True
        else:
            self.usa_gpu = False

        self.allow_zp4 = (os.environ.get("OSIR_ZP4", "1") != "0") if allow_zp4 is None else bool(allow_zp4)

        self._lote_inicio = getattr(self.lib, "osir_rt_lote_inicio", None)
        self._lote_fin = getattr(self.lib, "osir_rt_lote_fin", None)
        self._lote_bloque = getattr(self.lib, "osir_rt_lote_bloque", None)
        self._solo_fn = getattr(self.lib, "osir_rt_solo_cpu", None)
        if self._lote_bloque is not None:
            self._lote_bloque.argtypes, self._lote_bloque.restype = [ctypes.c_uint32], None
        if self._lote_inicio is not None:
            self._lote_inicio.argtypes = []
            self._lote_inicio.restype = ctypes.c_int
        if self._lote_fin is not None:
            self._lote_fin.argtypes = []
            self._lote_fin.restype = ctypes.c_int

        self._residente_fn = getattr(self.lib, "osir_rt_residente", None)
        self._suelta_fn = getattr(self.lib, "osir_rt_residente_suelta", None)
        if self._residente_fn is not None:
            self._residente_fn.argtypes = [_C_VP, _C_U64]
            self._residente_fn.restype = ctypes.c_int
        if self._suelta_fn is not None:
            self._suelta_fn.argtypes = [_C_VP]
            self._suelta_fn.restype = None
        # CUDA (memoria propia): en el lote las activaciones y los estados se quedan en la
        # GPU (runtime/osir_cuda.c). El host anuncia lo que escribe (h) y trae lo que lee
        # (los logits). Sin esas funciones en el runtime, todo sigue como antes.
        self._cambia_fn = getattr(self.lib, "osir_rt_residente_cambia", None)
        self._trae_fn = getattr(self.lib, "osir_rt_residente_trae", None)
        self._sube_fn = getattr(self.lib, "osir_rt_residente_sube", None)
        self._ceros_fn = getattr(self.lib, "osir_rt_residente_ceros", None) or self._sube_fn
        for f in (self._cambia_fn, self._trae_fn):
            if f is not None:
                f.argtypes = [_C_VP, _C_U64]
                f.restype = None
        self.lote_cuda = (self.usa_gpu and not self.unificada
                          and self._cambia_fn is not None and self._trae_fn is not None
                          and os.environ.get("OSIR_LOTE_CUDA", "1") != "0")

        self._fn = {}
        for nm, argtypes in _SIGNATURES.items():
            fn = getattr(self.lib, nm, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = None
                self._fn[nm] = fn

        self.capas = detecta_capas(self.cfg, capas)
        self.norm_final = _as_f32(norm_final)
        self.dim = int(self.cfg.get("hidden_size", self.norm_final.size))
        self.eps_final = float(self.cfg.get("rms_norm_eps", 1e-6))

        mult = self.cfg.get("output_multiplier")
        self.output_multiplier = np.float32(mult) if (mult is not None and float(mult) != 1.0) else None
        cap = self.cfg.get("final_logit_softcapping")
        self.final_logit_softcapping = np.float32(cap) if (cap is not None and float(cap) > 0.0) else None

        self.cos = _as_f32(cos) if cos is not None else None
        self.sin = _as_f32(sin) if sin is not None else None
        if self.cos is not None and self.cos.ndim != 2:
            raise ValueError(f"cos debe ser 2D, recibido {self.cos.shape}")
        if self.sin is not None and self.sin.ndim != 2:
            raise ValueError(f"sin debe ser 2D, recibido {self.sin.shape}")
        self._cos_ptr = self.cos.ctypes.data if self.cos is not None else 0
        self._sin_ptr = self.sin.ctypes.data if self.sin is not None else 0
        self._cos_stride = self.cos.shape[1] if self.cos is not None else 0
        self._sin_stride = self.sin.shape[1] if self.sin is not None else 0

        # Optimización de pesos única por matriz (sin duplicar zp4 entre GPU y CPU).
        destino_peso = "gpu" if self.usa_gpu else "cpu"
        self._pesos: dict[int, PesoOpt] = {}
        self.ancho_partes = 0  # Las filas de la mayor matriz por partes.
        zp4_residentes = []
        otros_pesos = []
        raw_mats = [lm_head]
        for L in self.capas:
            if isinstance(L, CapaDeltaNet):
                raw_mats.extend([L.qkvzba, L.out, L.gu, L.down])
            else:
                raw_mats.extend([L.qkv, L.o, L.gu, L.down])

        for m in raw_mats:
            mid = id(m)
            if mid in self._pesos:
                continue
            if getattr(m, "finos", None) is not None and not self.CON_FINOS:
                raise ValueError("esos pesos llevan bits finos y solo los usa el recorrido en OSIR (OSIR_PASO=osir), sin ediciones")
            peso = detecta_peso(m, destino=destino_peso, allow_zp4=self.allow_zp4)
            self._pesos[mid] = peso
            if peso.kind == "filas":
                self.ancho_partes = max(self.ancho_partes, peso.shape[0])
            if peso.kind == "q4b_zp4":
                self._suelta_zp(m.zp)
                zp4_residentes.append(peso.extra["zp4"])
                otros_pesos.extend([peso.extra["qs"], peso.extra["sc"]])
            else:
                otros_pesos.extend(peso.arrays)

        self.lm_head = self._pesos[id(lm_head)]

        # Dimensionamiento de arena única contigua con alineación a 64 elementos.
        deltas = [L for L in self.capas if isinstance(L, CapaDeltaNet)]
        attns = [L for L in self.capas if isinstance(L, CapaAtencion)]
        max_ff = max((self._pesos[id(L.gu)].shape[0] // 2 for L in self.capas), default=0)
        max_gu = max((self._pesos[id(L.gu)].shape[0] for L in self.capas), default=0)
        max_cdim = max((L.cdim for L in deltas), default=0)
        max_nvdv = max((L.nv * L.dv for L in deltas), default=0)
        max_nv = max((L.nv for L in deltas), default=0)
        max_qkv = max((self._pesos[id(L.qkv)].shape[0] for L in attns), default=0)
        max_hdh = max((L.h * L.dh for L in attns), default=0)
        max_h = max((L.h for L in attns), default=0)
        max_dh = max((L.dh for L in attns), default=0)
        max_k = max([self.dim] + [p.shape[1] for p in self._pesos.values()])
        # La atención de mma_gpu usa otros trozos: con sitio para los dos, se puede cambiar sin volver a reservar.
        nc_max = max((self.contexto + self.chunk - 1) // self.chunk, mma_gpu.trozos_max(self.contexto))

        tam = {
            "h": self.dim,
            "h2": self.dim,
            "x": self.dim,
            "o2": self.dim,
            "r1": 64,
            "xs": max_k // 32 + 64,
            "r": max(max_cdim + max_nvdv + 2 * max_nv, max_qkv, max_gu, 1),
            "y": max(max_cdim, 1),
            "nrm": max([2 * L.nk + L.nv for L in deltas] + [L.h + L.hkv for L in attns] + [1]),
            "g": max(2 * max_nv, 1),
            "dl": max(max_nvdv, 1),
            "o": max(max_nvdv, 1),
            "og": max(max_nvdv, max_hdh, 1),
            "q": max(max_hdh, 1),
            "s": max(max_h * self.contexto, 1),
            "p": max(max_h * self.contexto, 1),
            "pm": max(max_h * nc_max, 1),
            "pl": max(max_h * nc_max, 1),
            "po": max(max_h * nc_max * (max_dh + 4), 1),  # Con el máximo y la suma de cada trozo, si van en la misma tabla (lib/llm/pasada.osir).
            "act": max(max_ff, 1),
            "logits": self.lm_head.shape[0],
        }
        total = sum((v + 63) // 64 * 64 for v in tam.values())
        self.arena = np.zeros(total, np.float32)
        self.b = {}
        off = 0
        for k, v in tam.items():
            self.b[k] = self.arena[off:off + v]
            off += (v + 63) // 64 * 64

        # Vectores unitarios para QK-Norm sin peso o embed_norm, y cos/sin identidad para rot=0.
        self._unos_dim = np.ones(self.dim, np.float32) if self.embed_norm else None
        self._unos_dh = {L.dh: np.ones(L.dh, np.float32) for L in attns if not L.qk_norm}
        self._rope_id_cos = np.array([1.0], np.float32)
        self._rope_id_sin = np.array([0.0], np.float32)
        self._rope_id_cos_arg = self._arg_arr(self._rope_id_cos)
        self._rope_id_sin_arg = self._arg_arr(self._rope_id_sin)

        pequenos = [self.norm_final, self._rope_id_cos, self._rope_id_sin]
        if self.cos is not None:
            pequenos.append(self.cos)
        if self.sin is not None:
            pequenos.append(self.sin)
        if self._unos_dim is not None:
            pequenos.append(self._unos_dim)
        pequenos.extend(self._unos_dh.values())
        for L in self.capas:
            pequenos.extend([L.n1, L.n2])
            if L.n_post_attn is not None:
                pequenos.append(L.n_post_attn)
            if L.n_post_ff is not None:
                pequenos.append(L.n_post_ff)
            if isinstance(L, CapaDeltaNet):
                pequenos.extend([L.conv, L.A, L.dt, L.norm])
            else:
                if L.qn is not None:
                    pequenos.append(L.qn)
                if L.kn is not None:
                    pequenos.append(L.kn)

        self._pequenos = pequenos
        self._fijos = otros_pesos + zp4_residentes + pequenos
        if self.usa_gpu:
            self._residente_si_nuevo(*(otros_pesos + zp4_residentes + pequenos))
            if self.unificada:
                self._residente_si_nuevo(self.arena)
            elif self.lote_cuda:
                # Un buffer por zona: anunciar h no trae el resto de la arena.
                self._residente_si_nuevo(*self.b.values())

        self._residentes = []
        # Ediciones de pesos (engine/edicion.py): id(matriz) -> [(fila, filas, A, Bᵀ, t, tmp)].
        # Vacío salvo con pon_ediciones: los planes son entonces los de siempre.
        self._ediciones = {}
        self._residentes_ed = []
        self.S, self.S2, self.kc, self.vc, self.anillo = {}, {}, {}, {}, {}
        self.filas, self.filas_logits, self.bf, self._planes_filas, self._vias = 1, 1, {}, {}, [self.b]
        self.estados, self.junta, self._zonas_bloque, self._atencion = np.zeros(0, np.float32), False, [], {}
        self.tandas = self._edicion = 0
        self._planes = {}  # De cada conversación, o de todas si no hay DeltaNet (`_plan`).
        self.tensor, self.variantes, self._tensor = frozenset(), {}, None
        self.ancho_fuera, self.con_borrador = 0, False  # La matriz más ancha de `pon_pesos_de_fuera`, y si se ha llamado.
        self._vuelve, self._bases = None, {}
        self._ventanas = {L.idx: L.window for L in self.capas if isinstance(L, CapaAtencion)}
        self.reinicia()
        if self.lote_cuda:
            self.pon_tensor(mma_gpu.pedidas())

    def bytes_gpu(self):
        """Memoria que ocupa el modelo entero en la GPU: pesos, activaciones y estados."""
        vistos = {a.ctypes.data: a.nbytes for a in self._fijos + self._residentes}
        otras = [*self.bf.values(), *self._zonas_bloque, *(self._tensor.zonas if self._tensor else ())]
        return sum(vistos.values()) + self.arena.nbytes + sum(a.nbytes for a in otras)

    def cierra(self, pesos=False):
        """Libera la GPU. Los pesos, solo con `pesos`: otra forma de ejecutar el modelo puede seguir
        usándolos. Después no se puede ejecutar ningún paso."""
        self._suelta_lista((self._fijos if pesos else self._pequenos) + self._residentes + self._residentes_ed)
        self._suelta_lista([self.arena] if self.unificada else self.b.values())
        self._suelta_lista([*self.bf.values(), *self._zonas_bloque, *(self._tensor.zonas if self._tensor else ())])
        self._residentes, self._residentes_ed = [], []
        self._planes = None
        if self._hilos is not None:
            self._hilos.shutdown()
            self._hilos = None

    def pon_ediciones(self, ediciones):
        """Suma A·(Bᵀ·x) a la salida de las matrices editadas, dentro del plan (también en
        el lote de la GPU). `ediciones`: lista de (matriz, primera fila, filas, A, Bᵀ); una
        lista vacía las quita. Rehace los planes."""
        if ediciones and not ({"llm_lowrank_proj_filas", "llm_lowrank_suma_filas"} <= set(self._fn)):
            raise ValueError("la biblioteca no tiene lib/llm/edicion.osir: hay que volver a construirla")
        if self._residentes_ed:
            self._suelta_lista(self._residentes_ed)
            self._residentes_ed = []
        self._ediciones = {}
        for mat, off, filas, a, bt in ediciones:
            if id(mat) not in self._pesos:
                raise KeyError("la matriz editada no está en el plan")
            a = np.ascontiguousarray(a, np.float32)
            bt = np.ascontiguousarray(bt, np.float32)
            ent = (off, filas, a, bt, np.zeros(a.shape[1], np.float32), np.zeros(filas, np.float32))
            self._ediciones.setdefault(id(mat), []).append(ent)
            self._residentes_ed += list(ent[2:])
        if self.usa_gpu and (self.unificada or self.lote_cuda) and self._residentes_ed:
            self._residente_si_nuevo(*self._residentes_ed)
        self._planes_filas, self._edicion = {}, self._edicion + 1
        self._prepara_planes()

    def pon_tensor(self, que=()):
        """Pasa a los núcleos tensor de CUDA (engine/mma_gpu.py) los `productos`, la `atencion` o los dos; sin nada, vuelve a los de
        siempre. Cambia el redondeo, no el reparto: cada conversación da los mismos bits sola que en una tanda. Los
        bloques de `avanza_bloque` con la atención junta solo usan los productos. Rehace los planes. También con
        OSIR_TENSOR=productos,atencion. Cada una puede llevar una variante (`mma_gpu.OPCIONES`), que no cambia los bits."""
        que, variantes = mma_gpu.separa(que)
        if (que, variantes) == (self.tensor, self.variantes):
            return
        if self._tensor is None:
            self._tensor = mma_gpu.Nucleos(self)
        self.tensor, self.variantes = que, variantes
        self._tensor.prepara(self.filas)
        self._planes_filas, self._edicion = {}, self._edicion + 1
        self._prepara_planes()

    def pon_pesos_de_fuera(self, pesos):
        """Los `PesoOpt` de otra red que calcula con este motor (dflash_gpu.py), antes de registrarlos: que valgan para los
        núcleos tensor, y sitio para su entrada."""
        self.con_borrador = self.lote_cuda
        if self.lote_cuda:
            for p in pesos:
                if mma_gpu.Nucleos.vale_peso(p):
                    self.ancho_fuera = max(self.ancho_fuera, p.shape[1])
                elif not mma_gpu.Nucleos.vale_bf16(p):
                    continue
                mma_gpu.alinea(p)
        if self._tensor is not None:
            self._tensor.prepara(self.filas)

    def cambia_fijo(self, a, b):
        """Pone la zona `b`, con los mismos datos, en el lugar de `a`, que era fija en la GPU."""
        self._suelta_lista([a])
        if self._residente_si_nuevo(b):
            raise RuntimeError("la copia de los pesos solapa con otra zona registrada en la GPU")
        self._fijos = [b if z is a else z for z in self._fijos]

    def _prepara_planes(self):
        """Vuelve a montar los planes de la conversación activa."""
        self._planes.clear()
        for target in ("gpu", "cpu") if self.usa_gpu else ("cpu",):
            self._plan(target)

    def _plan(self, target):
        """Los planes de un token de la conversación activa, de uno en uno. Se montan la primera vez que hacen falta: son miles de
        llamadas (0,3 s con Glimmer), y el servidor va casi siempre por tandas, que tienen los suyos."""
        if self._planes.get("edicion") != self._edicion:  # `pon_ediciones` o `pon_tensor` los cambian.
            self._planes.clear()
            self._planes["edicion"] = self._edicion
        if target not in self._planes:
            self._planes[target] = self._prepara_plan(target)
        return self._planes[target]

    def _suelta_zp(self, zp):
        if zp is None:
            return
        if self.gemv_helper is not None:
            self.gemv_helper.suelta(zp)
        if self._suelta_fn is not None and zp.flags.c_contiguous:
            self._suelta_fn(_C_VP(zp.ctypes.data))

    def _suelta_lista(self, arrays):
        if self._suelta_fn is None:
            return
        for a in arrays:
            self._suelta_fn(_C_VP(a.ctypes.data))

    def _anuncia(self, a):
        """El host escribió `a` entero (una zona residente)."""
        self._cambia_fn(_C_VP(a.ctypes.data), _C_U64(a.nbytes))

    def _residente_si_nuevo(self, *arrays):
        """Registra las zonas en el runtime. Devuelve cuántas ha rechazado por solapar con otra."""
        if self._residente_fn is None:
            return 0
        vistos, rechazadas = set(), 0
        for a in arrays:
            if a is None or a.nbytes == 0:
                continue
            if not a.flags.c_contiguous:
                raise ValueError("argumento residente no contiguo")
            clave = (a.ctypes.data, a.nbytes)
            if clave in vistos:
                continue
            vistos.add(clave)
            if self._residente_fn(_C_VP(a.ctypes.data), _C_U64(a.nbytes)) == 0:
                suelta_al_morir(a, self.lib)
            else:
                rechazadas += 1
        return rechazadas

    @staticmethod
    def _arg_arr(a):
        if not a.flags.c_contiguous:
            raise ValueError("argumento no contiguo")
        return (_C_VP(a.ctypes.data), _C_I64(a.size))

    def _req_fn(self, nombre):
        fn = self._fn.get(nombre)
        if fn is None:
            raise RuntimeError(f"falta el núcleo {nombre!r} en la biblioteca")
        return fn

    def reinicia(self, monta=True):
        """Reinicia estados DeltaNet (doble buffer transpuesto), anillos y caché KV. Devuelve
        cuántas de sus zonas no se han podido registrar en la GPU. Sin `monta`, los planes se dejan para cuando hagan falta."""
        rechazadas = 0
        viejos = self._residentes
        if viejos:
            self._suelta_lista(viejos)
            self._residentes = []

        self._S0, self._S1, self.anillo, self.kc, self.vc = {}, {}, {}, {}, {}
        self._delta_filas, self._bases = {}, {}
        for L in self.capas:
            if isinstance(L, CapaDeltaNet):
                self._S0[L.idx] = np.zeros((L.nv, L.dv, L.dk), np.float32)
                self._S1[L.idx] = np.zeros((L.nv, L.dv, L.dk), np.float32)
                self.anillo[L.idx] = np.zeros((4, L.cdim), np.float32)
            else:
                caben = self.contexto
                if self._vuelve is not None and L.window is not None:
                    # Lo que se ve y lo que se puede volver atrás. Al llenarse pasa al principio (`_haz_sitio`), y con el
                    # doble de sitio nunca se pisa: se puede repetir si la GPU falla a medias.
                    caben = min(caben, 2 * (L.window + self._vuelve) + self.filas)
                    if caben < self.contexto:
                        self._bases[L.idx] = 0
                self.kc[L.idx], self.vc[L.idx] = (self._cache((caben, L.hkv, L.dh)) for _ in range(2))

        self.S = self._S0
        self.S2 = self._S1
        # Donde estaría la posición 0: lo usa todo lo que lee o escribe la caché, también cuando ya no empieza ahí.
        self._kc_ptr = {i: a.ctypes.data for i, a in self.kc.items()}
        self._vc_ptr = {i: a.ctypes.data for i, a in self.vc.items()}

        nuevos = (
            list(self._S0.values())
            + list(self._S1.values())
            + list(self.anillo.values())
            + list(self.kc.values())
            + list(self.vc.values())
        )
        if self.usa_gpu and (self.unificada or self.lote_cuda) and nuevos:
            rechazadas = self._residente_si_nuevo(*nuevos)
            self._residentes = nuevos

        if self._S0:  # Los de la DeltaNet nombran su estado. Los de la atención valen para todas las conversaciones.
            self._planes = {}
        if monta:
            for target in ("gpu", "cpu") if self.usa_gpu else ("cpu",):
                self._plan(target)
        return rechazadas

    def _cache(self, forma):
        """Memoria para las claves o los valores de una capa, en páginas propias: con `np.zeros`, la segunda vez el host tendría que poner a
        cero lo que dejó la conversación anterior."""
        return bloque_gpu.zona(np.prod(forma), np.float16).reshape(forma)

    _libro, paginas, _vuelta = None, None, 0  # Con `pon_paginas`: lo de cada conversación, la reserva y las posiciones de un anillo.
    # Lo que `reinicia` crea para una conversación: cachés, anillos y los planes que los nombran.
    _DE_CONVERSACION = ("contexto", "_S0", "_S1", "S", "S2", "anillo", "kc", "vc", "_kc_ptr", "_vc_ptr",
                        "_residentes", "_planes", "_delta_filas", "_bases", "_vuelve", "_libro")

    def conversacion(self):
        """El de la conversación activa, para volver a ella con `activa_conversacion`. Hay que guardarlo antes
        de activar otra: si se pierde, su memoria se libera estando registrada en la GPU."""
        return {n: getattr(self, n) for n in self._DE_CONVERSACION}

    def pon_paginas(self, vuelve):
        """Las conversaciones que se abran desde ahora con `vuelve` toman su memoria de la GPU por páginas (paginas_gpu.py), con los mismos
        bits. RuntimeError si no puede ser o no compensa. Faltan por pedir (`paginas.reserva`)."""
        formas = {(L.hkv, L.dh) if isinstance(L, CapaAtencion) else None for L in self.capas}
        if not self.lote_cuda or self.junta or None in formas or len(formas) != 1:
            raise RuntimeError("las páginas son para una GPU con CUDA y capas de atención iguales")
        p, ((hkv, dh),) = paginas_gpu.Paginas(self.lib), formas
        fila, ventana = 2 * hkv * dh, max(w or 0 for w in self._ventanas.values())
        vuelta = p.da_la_vuelta(fila, ventana + vuelve + self.filas)
        # Con páginas grandes y cachés pequeñas ocuparía más que reservarlo todo.
        con, sin = (self._pide(p, vuelta, self.contexto_max) * p.grano,
                    2 * fila * sum(self.contexto_max if w is None else min(self.contexto_max, 2 * (w + vuelve) + self.filas) for w in self._ventanas.values()))
        if con > 2 * sin:
            raise RuntimeError(f"las páginas son de {p.grano >> 10} KiB, demasiado para las cachés de este modelo")
        self.paginas, self._vuelta = p, vuelta

    def _pide(self, p, vuelta, hasta, comunes=0):
        anillos = sum(w is not None for w in self._ventanas.values())
        L = self.capas[0]
        return paginas_gpu.Libro.pide(p, 2 * L.hkv * L.dh, 2 * (len(self._ventanas) - anillos), 2 * anillos, vuelta, hasta, comunes)

    def pide(self, hasta, comunes=0):
        """Las páginas de una conversación que llegue a la posición `hasta` y comparta las primeras `comunes`."""
        return self._pide(self.paginas, self._vuelta, hasta, comunes)

    def _abre_por_paginas(self, contexto, vuelve, hasta, comunes):
        L, anillos = self.capas[0], [i for i, w in self._ventanas.items() if w is not None]
        seguidas = [i for i, w in self._ventanas.items() if w is None]
        libro = paginas_gpu.Libro(self.paginas, contexto, 2 * L.hkv * L.dh, 2 * len(seguidas), 2 * len(anillos), self._vuelta, hasta, comunes)
        kc, vc = ({i: z.reshape(-1, L.hkv, L.dh) for i, z in (*zip(seguidas, libro.seguidas[n::2]), *zip(anillos, libro.anillos[n::2]))} for n in range(2))
        return self.conversacion() | {
            "contexto": contexto, "_S0": {}, "_S1": {}, "S": {}, "S2": {}, "anillo": {}, "kc": kc, "vc": vc, "_residentes": [], "_delta_filas": {},
            "_kc_ptr": {i: a.ctypes.data for i, a in kc.items()}, "_vc_ptr": {i: a.ctypes.data for i, a in vc.items()},
            "_bases": dict.fromkeys(anillos, 0), "_vuelve": vuelve, "_libro": libro}

    def abre_conversacion(self, contexto, vuelve=None, hasta=None, comunes=0):
        """El estado vacío de otra conversación, de hasta `contexto` posiciones, sin tocar la
        activa. Los pesos y la arena son comunes. Se termina con
        `cierra_conversacion`. Con `vuelve`, las capas con ventana solo guardan lo que se ve y esas posiciones más: son los
        mismos bits, con menos memoria, pero no se puede volver más atrás (`puede_volver`). Con `pon_paginas`: solo se le asegura memoria
        hasta la posición `hasta`, sin contar la de las primeras `comunes`, que va a compartir con otra (`copia_de`). Si no la hay, `SinSitio`."""
        if not 0 < contexto <= self.contexto_max:
            raise ValueError(f"se piden {contexto} posiciones y hay {self.contexto_max}")
        if self.paginas and vuelve is not None:
            return self._abre_por_paginas(contexto, vuelve, contexto if hasta is None else hasta, comunes)
        actual = self.conversacion()
        try:
            self.contexto, self._residentes, self._vuelve = contexto, [], vuelve
            rechazadas, nuevo = self.reinicia(monta=False), self.conversacion()
        finally:
            self.activa_conversacion(actual)
        if rechazadas:  # Funcionaría, pero token a token por la CPU y sin avisar.
            self.cierra_conversacion(nuevo)
            raise RuntimeError("la memoria de la conversación solapa con otra registrada en la GPU")
        if not self.sube(nuevo["_residentes"], ceros=True):
            self.cierra_conversacion(nuevo)
            raise RuntimeError("no cabe otra conversación en la GPU")
        return nuevo

    def activa_conversacion(self, estado):
        for n, v in estado.items():
            setattr(self, n, v)

    def puede_volver(self, estado, pos):
        """¿Queda en la caché todo lo que se ve desde `pos`?"""
        if libro := estado["_libro"]:
            return libro.primera() <= max(0, pos + 1 - self._la_mayor(estado))
        return all(base == 0 or pos + 1 - self._ventanas[i] >= base for i, base in estado["_bases"].items())

    def recuerda(self, estado, n, pos, mas=0):
        """Una conversación que va por `pos`, ¿podrá dar una foto de `n` cuando lea hasta `mas` posiciones más de una vez? Si hasta `n` cabe
        todo, tiene que seguir todo: de esa foto puede partir una conversación corta, que no olvida nada."""
        if libro := estado["_libro"]:  # Aquí las cortas son como las demás.
            return libro.primera(pos + mas) <= max(0, n + 1 - self._la_mayor(estado))
        def vale(i, b):
            if pos + mas - b > len(estado["kc"][i]):
                b = max(0, pos + 1 - self._ventanas[i] - estado["_vuelve"])
            return b == 0 or n > len(estado["kc"][i]) and b <= n + 1 - self._ventanas[i]
        return all(vale(i, b) for i, b in estado["_bases"].items())

    def _la_mayor(self, estado):
        return max((self._ventanas[i] for i in estado["_bases"]), default=1)

    def _prepara_cache(self, filas):
        """Antes de una tanda: que lo que ve cada conversación esté en su caché, y que quepa lo que escribe."""
        tramos = {}  # De cada una, la primera posición y la última.
        for estado, pos in filas:
            if estado["_bases"] or estado["_libro"]:
                tramos.setdefault(id(estado), [estado, pos, pos])[2] = pos
        if not all(self.puede_volver(estado, pos) for estado, pos, _ in tramos.values()):
            raise ValueError("la conversación ya no guarda lo que se ve desde ahí")
        for estado, pos, fin in tramos.values():
            (self._pon_en_su_pagina if estado["_libro"] else self._haz_sitio)(estado, pos, fin + 1 - pos)

    def _pon_en_su_pagina(self, estado, pos, n):
        """Que haya memoria para [pos, pos + n), y que se vean seguidas con lo que se ve desde ellas."""
        libro, visto = estado["_libro"], self._la_mayor(estado)
        if estado["_bases"] and visto - 1 + n > libro.vuelta:
            raise ValueError(f"tanda de {n} posiciones en un anillo de {libro.vuelta}: `prepara_filas` va antes de `pon_paginas`")
        libro.escribe(pos, n)
        cero = max(0, pos + 1 - visto) // libro.vuelta * libro.vuelta
        for i, base in estado["_bases"].items():
            if base != cero:
                self._mueve_base(estado, i, cero)

    def _mueve_base(self, estado, i, base):
        """La caché de la capa `i` empieza ahora en la posición `base`."""
        estado["_bases"][i], atras = base, base * estado["kc"][i][0].nbytes
        estado["_kc_ptr"][i], estado["_vc_ptr"][i] = (estado[z][i].ctypes.data - atras for z in ("kc", "vc"))

    def _haz_sitio(self, estado, pos, n):
        """Que quepan las posiciones [pos, pos + n) en las capas que no guardan todo el contexto."""
        calls, nuevas = [], {}
        for i, base in estado["_bases"].items():
            kc, vc = estado["kc"][i], estado["vc"][i]
            if pos + n - base <= len(kc):
                continue
            nuevas[i] = max(0, pos + 1 - self._ventanas[i] - estado["_vuelve"])
            if pos + n - nuevas[i] > len(kc) or 2 * nuevas[i] < pos + base:
                raise ValueError(f"tanda de {n} posiciones en una caché de {len(kc)}: `prepara_filas` va antes de abrir conversaciones")
            fila = kc[0].size // 2  # De dos en dos elementos de 16 bits.
            for a in (kc, vc):
                z = a.reshape(-1).view(np.float32)
                calls.append(self.llama_copia(z[(nuevas[i] - base) * fila:(pos - base) * fila], z[:(pos - nuevas[i]) * fila]))
        if not calls:
            return

        def copia():
            for fn, args in calls:
                fn(*args)
        if self.usa_gpu and self._lote_inicio is not None:
            self.lanza(copia)
        else:
            copia()
        for i, base in nuevas.items():
            self._mueve_base(estado, i, base)

    def _zonas_de(self, estado, pos):
        """Lo que sabe una conversación que ha leído `pos` tokens: nombre -> zona, seguida. De las cachés, lo que hay escrito."""
        z = {f"{n}{i}": a.reshape(-1) for n in ("_S0", "_S1", "anillo") for i, a in estado[n].items()}
        libro, bases = estado["_libro"], estado["_bases"]
        desde = min(libro.primera(), pos) if libro else 0
        for n in ("kc", "vc"):
            for i, a in estado[n].items():
                de, base = (desde, desde // libro.vuelta * libro.vuelta) if libro and i in bases else (0, 0) if libro else 2 * (bases.get(i, 0),)
                z[f"{n}{i}"] = a[de - base:pos - base].reshape(-1)
        return z

    def foto(self, estado, pos):
        """Una copia, para empezar otras conversaciones desde ahí con `pon_foto`."""
        zonas = self._zonas_de(estado, pos)
        for z in zonas.values():
            self.trae(z)
        return {n: z.copy() for n, z in zonas.items()}

    def _como_en(self, estado, foto, pos):
        """Lo de `foto`, que ha leído `pos` tokens, con la zona que le toca en una conversación recién abierta, ya colocada: [(foto, zona)]."""
        # Las capas con ventana pueden no guardar el principio: la foto empieza donde empezaba la suya.
        desde = {i: pos - foto[f"kc{i}"].size // kc[0].size for i, kc in estado["kc"].items()}
        if any(d for i, d in desde.items() if i not in estado["_bases"]):
            raise ValueError("la foto no tiene el principio y esta conversación lo necesita")
        if libro := estado["_libro"]:  # De una foto más larga que el anillo, el final.
            de = max((desde[i] for i in estado["_bases"]), default=0)
            libro.salta(max(de, pos - libro.vuelta) if estado["_bases"] else 0, pos)
            corta = {f"{n}{i}": (libro.primera() - desde[i]) * estado["kc"][i][0].size for n in ("kc", "vc") for i in estado["_bases"]}
            foto = {n: z[corta.get(n, 0):] for n, z in foto.items()}
        else:
            for i in estado["_bases"]:
                self._mueve_base(estado, i, desde[i])
        zonas = self._zonas_de(estado, pos)
        if not self.puede_volver(estado, pos) or {n: (z.dtype, z.size) for n, z in zonas.items()} != {n: (z.dtype, z.size) for n, z in foto.items()}:
            raise ValueError("la foto es de otro modelo o de otras opciones")
        return [(foto[n], z) for n, z in zonas.items()]

    def pon_foto(self, estado, foto, pos):
        """Deja una conversación recién abierta como si hubiera leído los `pos` tokens de `foto`. Las páginas que comparta ya los tienen: parte
        de otra más corta que empieza igual."""
        parejas, libro = self._como_en(estado, foto, pos), estado["_libro"]
        if libro:
            libro.llega(pos)
            suyas, comun = {z.ctypes.data for z in libro.seguidas}, libro.comunes * libro.p.grano // 2
            parejas = [(x[comun:], z[comun:]) if z.ctypes.data in suyas else (x, z) for x, z in parejas]
        for x, z in parejas:
            if z.size:
                self.escribe(z, x)

    def copia_de(self, estado, otra, pos):
        """Las llamadas que hacen lo que `pon_foto` con otra conversación abierta que ha leído `pos` tokens, sin pasar por el host. Por páginas,
        las enteras de lo que no olvidan las dos ya son las mismas al volver, y se copia el resto."""
        parejas, libro, comun = self._como_en(estado, self._zonas_de(otra, pos), pos), estado["_libro"], 0
        if libro:
            comun = libro.comparte(otra["_libro"], pos)
        suyas = {z.ctypes.data for z in libro.seguidas} if comun else ()
        parejas = [(x[comun:], z[comun:]) if z.ctypes.data in suyas else (x, z) for x, z in parejas]
        return [self.llama_copia(x, z) for x, z in parejas if z.size]

    def llama_copia(self, x, y):
        """y = x, dos zonas seguidas. Los elementos de 16 bits van de dos en dos."""
        return self._req_fn("q35_copy"), self._arg_arr(x.view(np.float32)) + self._arg_arr(y.view(np.float32))

    def olvida(self, zonas):
        """Suelta unas zonas que ya no va a leer nadie: lo que la GPU haya escrito en ellas no vuelve al host."""
        if self.lote_cuda:
            for z in zonas:
                self._anuncia(z)
        self._suelta_lista(zonas)

    def cierra_conversacion(self, estado):
        """Suelta la memoria de la GPU de una conversación terminada."""
        if estado["_libro"]:
            estado["_libro"].cierra()
        self.olvida(estado["_residentes"])
        estado["_residentes"].clear()  # La misma lista que ve el motor si es la activa.
        estado.clear()

    def _call_rms(self, calls, x, w, y, eps, filas=1):
        d = x.size // filas
        r = self.bf["r1"][:filas] if filas > 1 else self.b["r1"][:1]
        xa, ra, wa, ya = self._arg_arr(x), self._arg_arr(r), self._arg_arr(w), self._arg_arr(y)
        calls.append((self._req_fn("q35_row_inv"), xa + ra + (_C_U64(d), _C_U64(d), _C_F32(d), _C_F32(eps))))
        if filas > 1:
            calls.append((self._req_fn("llm_rms_scale_filas"), xa + ra + wa + ya + (_C_U64(d),)))
        else:
            calls.append((self._req_fn("q35_rms_scale"), xa + ra + wa + ya))

    def _call_lin(self, calls, x, peso: PesoOpt, y, target, filas=1, sumas=True):
        """y = x · pesosᵀ, con x (filas, K) e y (filas, N) contiguas. Sin `sumas`, las de `x` ya están en `xs`."""
        n, k = peso.shape
        xa, ya = self._arg_arr(x), self._arg_arr(y)
        ku, nu = _C_U64(k), _C_U64(n)
        usa_cpu_zp4 = (peso.kind == "q4b_zp4" and target == "cpu" and "q35_linear_q4b32_cpu_zp4" in self._fn)
        necesita_xs = usa_cpu_zp4 or peso.kind in ("q4b_w", "q4b", "q4g")
        # En la GPU de un Mac, los productos `_m` (docs/07 §5.259), como `gguf_en_apple` en OSIR: sin sumas por bloque y con los mismos bits para cualquier número de filas.
        apple = target != "cpu" and sys.platform == "darwin" and "q35_linear_q4b32_m" in self._fn

        def usa_sumas(p):
            return p.kind in GGUF_NUCLEO and GGUF_NUCLEO[p.kind][2] and (target == "cpu" or "qw" not in p.extra or not apple)

        xsa = None
        if peso.kind == "filas":
            # Cada parte, en su sitio. Con varias filas de `x`, seguidas aparte y después `gguf_junta`.
            sale = y if filas == 1 else self.bf["partes"][:filas * n]
            i, con_sumas = 0, sumas
            for p in peso.partes:
                self._call_lin(calls, x, p, sale[filas * i:filas * (i + p.shape[0])], target, filas, con_sumas)
                con_sumas = con_sumas and not usa_sumas(p)
                i += p.shape[0]
            if filas > 1:
                calls.append((self._req_fn("gguf_junta"), self._arg_arr(peso.extra["de"]) + self._arg_arr(sale) + ya + (nu,)))
        elif peso.kind in GGUF_NUCLEO:
            nombre = "gguf_lineal_" + peso.kind.lower()
            de_cpu = target == "cpu" or "qw" not in peso.extra
            args = self._arg_arr(peso.extra["q" if de_cpu else "qw"]) + ya + (ku, nu)
            if usa_sumas(peso):
                xsa = self._arg_arr((self.bf if filas > 1 else self.b)["xs"][:filas * (k // 32)])
                if sumas:
                    calls.append((self._req_fn("q35_block_sums"), xa + xsa))
                args = xsa + args
            con_m = apple and not (peso.kind == "Q8_0" and n < 64)  # Como `gguf_trozo`: una matriz tan pequeña, con el de antes.
            calls.append((self._req_fn(nombre + ("" if de_cpu else "_m" if con_m else "_w")), xa + args))
        if necesita_xs:
            xs = (self.bf if filas > 1 else self.b)["xs"][:filas * (k // 32)]
            xsa = self._arg_arr(xs)
            calls.append((self._req_fn("q35_block_sums"), xa + xsa))

        if peso.kind == "q4b_zp4":
            sca = self._arg_arr(peso.extra["sc"])
            z4a = self._arg_arr(peso.extra["zp4"])
            if usa_cpu_zp4:
                qsa = self._arg_arr(peso.extra["qs"])
                calls.append((self._fn["q35_linear_q4b32_cpu_zp4"], xa + xsa + qsa + sca + z4a + ya + (ku, nu)))
            else:
                qwa = self._arg_arr(peso.extra["qw"])
                calls.append((self._req_fn("q35_linear_q4b32_m" if apple else "q35_linear_q4b32_zp4"), xa + qwa + sca + z4a + ya + (ku, nu)))
        elif peso.kind == "q4b_w":
            sca = self._arg_arr(peso.extra["sc"])
            zpa = self._arg_arr(peso.extra["zp"])
            if target == "gpu":
                qwa = self._arg_arr(peso.extra["qw"])
                calls.append((self._req_fn("llm_linear_q4b32w"), xa + xsa + qwa + sca + zpa + ya + (ku, nu)))
            else:
                qsa = self._arg_arr(peso.extra["qs"])
                calls.append((self._req_fn("llm_linear_q4b32"), xa + xsa + qsa + sca + zpa + ya + (ku, nu)))
        elif peso.kind == "q4b":
            qsa = self._arg_arr(peso.extra["qs"])
            sca = self._arg_arr(peso.extra["sc"])
            zpa = self._arg_arr(peso.extra["zp"])
            calls.append((self._req_fn("llm_linear_q4b32"), xa + xsa + qsa + sca + zpa + ya + (ku, nu)))
        elif peso.kind == "q4f":
            qwa = self._arg_arr(peso.extra["qw"])
            sca = self._arg_arr(peso.extra["sc"])
            zpa = self._arg_arr(peso.extra["zp"])
            lin = self._req_fn("llm_linear_q4f"), xa + qwa + sca + zpa + ya + (ku, nu)
            if target == "gpu" and "productos" in self.tensor:
                lin = self._tensor.producto(lin, x, peso, y, filas)
            calls.append(lin)
        elif peso.kind == "bf16":
            wa = self._arg_arr(peso.extra["w"])
            # En la GPU de Apple, los pesos de 1e-37 de un canal muerto cuentan como cero: con ellos repetía el token en la CPU.
            nulos = target == "gpu" and self.unificada and "llm_linear_bf16_nulos" in self._fn
            lin = self._req_fn("llm_linear_bf16" + "_nulos" * nulos), xa + wa + ya + (ku, nu)
            if target == "gpu" and "productos" in self.tensor:
                lin = self._tensor.producto_bf16(lin, x, peso, y)
            calls.append(lin)
        elif peso.kind == "q4g":
            qsa = self._arg_arr(peso.extra["qs"])
            sca = self._arg_arr(peso.extra["sc"])
            mna = self._arg_arr(peso.extra["mn"])
            da = self._arg_arr(peso.extra["d"])
            dma = self._arg_arr(peso.extra["dm"])
            calls.append((self._req_fn("llm_linear_q4g"), xa + xsa + qsa + sca + mna + da + dma + ya + (ku, nu)))
        elif peso.kind != "filas" and peso.kind not in GGUF_NUCLEO:
            raise ValueError(f"formato de peso desconocido: {peso.kind!r}")
        for off, alto, a, bt, t, tmp in self._ediciones.get(id(peso.raw), ()):
            for i in range(filas):
                ys = y[i * n + off:i * n + off + alto]
                r = _C_U64(a.shape[1])
                calls.append((self._req_fn("llm_lowrank_proj_filas"), self._arg_arr(x[i * k:(i + 1) * k]) + self._arg_arr(bt)
                              + self._arg_arr(t) + (ku, r)))
                calls.append((self._req_fn("llm_lowrank_suma_filas"), self._arg_arr(ys) + self._arg_arr(a) + self._arg_arr(t)
                              + self._arg_arr(tmp) + (_C_U64(alto), _C_U64(0), _C_U64(alto), r)))
                calls.append((self._req_fn("q35_copy"), self._arg_arr(tmp) + self._arg_arr(ys)))

    def _emit_deltanet(self, cur, L: CapaDeltaNet, slot, S_in, S_out, target):
        b = self.b
        r = b["r"][:L.cdim + L.nv * L.dv + 2 * L.nv]
        og = b["og"][:L.nv * L.dv]
        self._call_lin(cur, b["x"], self._pesos[id(L.qkvzba)], r, target)
        self._delta_fila(cur, L, slot, r, og, S_in, S_out, self.anillo[L.idx])
        self._call_lin(cur, og, self._pesos[id(L.out)], b["o2"], target)

    def _delta_fila(self, cur, L: CapaDeltaNet, slot, r, og, S_in, S_out, anillo, b=None):
        """Lo que hace una fila con el estado de su conversación, entre los dos productos. En `b`, la
        memoria de trabajo (`_vias`)."""
        b = b or self.b
        nk, nv, dk, dv, C = L.nk, L.nv, L.dk, L.dv, L.cdim
        qkv = r[:C]
        z = r[C:C + nv * dv]
        bb = r[C + nv * dv:C + nv * dv + nv]
        a = r[C + nv * dv + nv:]
        y = b["y"][:C]

        C_u, slot_u = _C_U64(C), _C_U64(slot)
        nk_u, nv_u, dk_u, dv_u = _C_U64(nk), _C_U64(nv), _C_U64(dk), _C_U64(dv)
        cur.append((self._req_fn("q35_conv"),
                    self._arg_arr(anillo) + self._arg_arr(qkv) + self._arg_arr(L.conv) + self._arg_arr(y) + (C_u, slot_u)))
        cur.append((self._req_fn("q35_copy"), self._arg_arr(qkv) + self._arg_arr(anillo[slot])))

        nrm = b["nrm"][:2 * nk]
        g = b["g"][:2 * nv]
        cur.append((self._req_fn("q35_row_inv"),
                    self._arg_arr(y[:2 * nk * dk]) + self._arg_arr(nrm) + (dk_u, dk_u, _C_F32(1.0), _C_F32(1e-6))))
        cur.append((self._req_fn("q35_gdn_gates"),
                    self._arg_arr(a) + self._arg_arr(bb) + self._arg_arr(L.A) + self._arg_arr(L.dt) + self._arg_arr(g) + (nv_u,)))

        dl = b["dl"][:nv * dv]
        o = b["o"][:nv * dv]
        qscale = _C_F32(1.0 / np.sqrt(dk))
        cur.append((self._req_fn("q35_gdn_delta"),
                    self._arg_arr(y) + self._arg_arr(nrm) + self._arg_arr(g) + self._arg_arr(S_in) + self._arg_arr(dl) + (nk_u, dk_u, dv_u)))
        cur.append((self._req_fn("q35_gdn_state"),
                    self._arg_arr(S_in) + self._arg_arr(y) + self._arg_arr(nrm) + self._arg_arr(g) + self._arg_arr(dl) + self._arg_arr(S_out) + (nk_u, dk_u, dv_u)))
        cur.append((self._req_fn("q35_gdn_out"),
                    self._arg_arr(S_out) + self._arg_arr(y) + self._arg_arr(nrm) + self._arg_arr(o) + (dk_u, dv_u, qscale)))

        r16 = b["nrm"][2 * nk:2 * nk + nv]
        cur.append((self._req_fn("q35_row_inv"),
                    self._arg_arr(o) + self._arg_arr(r16) + (dv_u, dv_u, _C_F32(dv), _C_F32(L.eps))))
        gate_fn = "q35_gated_sigmoid" if L.gate_act == "sigmoid" else "q35_gated"
        cur.append((self._req_fn(gate_fn),
                    self._arg_arr(o) + self._arg_arr(r16) + self._arg_arr(z) + self._arg_arr(L.norm) + self._arg_arr(og) + (dv_u,)))

    def _emit_attn(self, segs, cur, L: CapaAtencion, target):
        b = self.b
        peso_qkv = self._pesos[id(L.qkv)]
        r = b["r"][:peso_qkv.shape[0]]
        ga = b["og"][:L.h * L.dh]
        self._call_lin(cur, b["x"], peso_qkv, r, target)
        info = self._attn_fila(cur, L, r, ga)
        segs.append(cur)
        segs.append(("attn", info))
        post = []
        self._call_lin(post, ga, self._pesos[id(L.o)], b["o2"], target)
        return post

    def _attn_fila(self, cur, L: CapaAtencion, r, ga, b=None):
        """La atención de una fila, de la salida `r` del producto qkv a la entrada `ga` del de
        salida: pone en `cur` las normas de q y k y devuelve lo que necesita `_run_attn`. En `b`, la
        memoria de trabajo (`_vias`)."""
        b = b or self.b
        H, HKV, DH = L.h, L.hkv, L.dh
        H_u, HKV_u, DH_u = _C_U64(H), _C_U64(HKV), _C_U64(DH)
        qkv_inv = b["nrm"][:H + HKV]
        rq, rk = qkv_inv[:H], qkv_inv[H:H + HKV]

        if L.interleaved_gate:
            cur.append((self._req_fn("q35_qk_row_inv"),
                        self._arg_arr(r) + self._arg_arr(qkv_inv) + (H_u, DH_u, _C_F32(L.eps))))
            qa_in = self._arg_arr(r)
            q_stride_u = _C_U64(2 * DH)
            kx = r[H * 2 * DH:H * 2 * DH + HKV * DH]
            vx = r[H * 2 * DH + HKV * DH:H * 2 * DH + 2 * HKV * DH]
            gate_a = self._arg_arr(r)
            g_stride_u, g_off_u = _C_U64(2 * DH), _C_U64(DH)
        else:
            qx = r[:H * DH]
            kx = r[H * DH:(H + HKV) * DH]
            vx = r[(H + HKV) * DH:(H + 2 * HKV) * DH]
            cur.append((self._req_fn("q35_row_inv"),
                        self._arg_arr(qx) + self._arg_arr(rq) + (DH_u, DH_u, _C_F32(DH), _C_F32(L.eps))))
            cur.append((self._req_fn("q35_row_inv"),
                        self._arg_arr(kx) + self._arg_arr(rk) + (DH_u, DH_u, _C_F32(DH), _C_F32(L.eps))))
            qa_in = self._arg_arr(qx)
            q_stride_u = DH_u
            if L.has_gate:
                gate = r[(H + 2 * HKV) * DH:(2 * H + 2 * HKV) * DH]
                gate_a = self._arg_arr(gate)
                g_stride_u, g_off_u = DH_u, _C_U64(0)
            else:
                gate_a = None
                g_stride_u, g_off_u = _C_U64(0), _C_U64(0)

        qn_buf = L.qn if (L.qk_norm and L.qn is not None) else self._unos_dh[DH]
        kn_buf = L.kn if (L.qk_norm and L.kn is not None) else self._unos_dh[DH]
        rot_zero = L.rot == 0
        # Con rot=0, m1 = (rot >> 1) - 1 haría wrap en u32; rot=2 con cos=1, sin=0 es identidad exacta.
        R_u = _C_U64(2 if rot_zero else L.rot)
        scale_f = _C_F32(float(np.float32(DH ** -0.5) * np.float32(L.qk_scale)))
        return (
            L, qa_in, self._arg_arr(kx), self._arg_arr(vx),
            self._arg_arr(rq), self._arg_arr(rk),
            self._arg_arr(qn_buf), self._arg_arr(kn_buf),
            self._arg_arr(b["q"][:H * DH]), self._arg_arr(ga),
            gate_a, H_u, HKV_u, DH_u, q_stride_u, R_u,
            g_stride_u, g_off_u, scale_f, rot_zero, tuple(b[n].ctypes.data for n in ("s", "p", "pm", "pl", "po")),
        )

    def _prepara_plan(self, target):
        b = self.b
        h, h2, x, o2 = b["h"], b["h2"], b["x"], b["o2"]
        plans = []
        for slot in range(4 if self._S0 else 1):  # Solo la DeltaNet mira la posición.
            parity = slot & 1
            S_in_map = self._S0 if parity == 0 else self._S1
            S_out_map = self._S1 if parity == 0 else self._S0
            segs = []
            cur = []
            if self.embed_norm:
                self._call_rms(cur, h, self._unos_dim, h2, self.eps_final)
                cur.append((self._req_fn("q35_copy"), self._arg_arr(h2) + self._arg_arr(h)))
            for L in self.capas:
                self._call_rms(cur, h, L.n1, x, L.eps)
                if isinstance(L, CapaDeltaNet):
                    self._emit_deltanet(cur, L, slot, S_in_map[L.idx], S_out_map[L.idx], target)
                else:
                    cur = self._emit_attn(segs, cur, L, target)
                if L.n_post_attn is not None:
                    self._call_rms(cur, o2, L.n_post_attn, x, L.post_eps)
                    cur.append((self._req_fn("q35_add"), self._arg_arr(h) + self._arg_arr(x) + self._arg_arr(h2)))
                else:
                    cur.append((self._req_fn("q35_add"), self._arg_arr(h) + self._arg_arr(o2) + self._arg_arr(h2)))

                self._call_rms(cur, h2, L.n2, x, L.eps)
                peso_gu = self._pesos[id(L.gu)]
                gu = b["r"][:peso_gu.shape[0]]
                self._call_lin(cur, x, peso_gu, gu, target)
                f = gu.size // 2
                act = b["act"][:f]
                cur.append((self._req_fn("llm_swiglu"), self._arg_arr(gu[:f]) + self._arg_arr(gu[f:]) + self._arg_arr(act)))
                self._call_lin(cur, act, self._pesos[id(L.down)], o2, target)
                if L.n_post_ff is not None:
                    self._call_rms(cur, o2, L.n_post_ff, x, L.post_eps)
                    cur.append((self._req_fn("q35_add"), self._arg_arr(h2) + self._arg_arr(x) + self._arg_arr(h)))
                else:
                    cur.append((self._req_fn("q35_add"), self._arg_arr(h2) + self._arg_arr(o2) + self._arg_arr(h)))

            segs.append(cur)
            head = []
            self._call_rms(head, h, self.norm_final, x, self.eps_final)
            self._call_lin(head, x, self.lm_head, b["logits"], target)
            plans.append((segs, head))
        return plans if self._S0 else 4 * plans

    def _run_attn(self, pos, info, kc=None, vc=None, en_lote=True):
        """`kc` y `vc`: las cachés (`_kc_ptr`, `_vc_ptr`) de otra conversación que no es la activa."""
        (
            L, qa_in, kxa, vxa, rqa, rka, qna, kna, qa, gaa,
            gate_a, H_u, HKV_u, DH_u, q_stride_u, R_u,
            g_stride_u, g_off_u, scale_f, rot_zero, (s_ptr, p_ptr, pm_ptr, pl_ptr, po_ptr),
        ) = info
        fn = self._fn
        H, HKV, DH = L.h, L.hkv, L.dh
        if rot_zero:
            csa = self._rope_id_cos_arg
            sna = self._rope_id_sin_arg
        else:
            if self.cos is None or self.sin is None:
                raise ValueError(f"capa {L.idx}: rot={L.rot} requiere tablas cos y sin")
            rope_elems = L.rot // 2
            rope_off = pos * self._cos_stride * 4
            rope_off_sin = pos * self._sin_stride * 4
            csa = (_C_VP(self._cos_ptr + rope_off), _C_I64(rope_elems))
            sna = (_C_VP(self._sin_ptr + rope_off_sin), _C_I64(rope_elems))

        kv_row_elems = HKV * DH
        kv_off = pos * kv_row_elems * 2
        kcp = (self._kc_ptr if kc is None else kc)[L.idx]
        vcp = (self._vc_ptr if vc is None else vc)[L.idx]

        fn["q35_norm_rope"](*(qa_in + rqa + qna + csa + sna + qa + (DH_u, q_stride_u, R_u)))
        fn["q35_norm_rope_f16"](*(kxa + rka + kna + csa + sna + (_C_VP(kcp + kv_off), _C_I64(kv_row_elems), DH_u, DH_u, R_u)))
        fn["q35_to_f16"](*(vxa + (_C_VP(vcp + kv_off), _C_I64(kv_row_elems))))

        lo = max(0, pos + 1 - L.window) if L.window is not None else 0
        ln = (pos + 1) - lo
        kv_lo_bytes = lo * kv_row_elems * 2
        kv_len = ln * kv_row_elems
        sp_len = H * ln
        C = self.chunk
        nc = (ln + C - 1) // C
        pm_len = H * nc

        if en_lote and "atencion" in self.tensor and self._tensor.vale_atencion(L):
            self._tensor.atencion(kcp + kv_lo_bytes, vcp + kv_lo_bytes, qa[0].value, gate_a[0].value if L.has_gate else 0, gaa[0].value, po_ptr, ln, scale_f.value)
            return
        ln_u, C_u, nc_u = _C_U64(ln), _C_U64(C), _C_U64(nc)
        kka = (_C_VP(kcp + kv_lo_bytes), _C_I64(kv_len))
        vva = (_C_VP(vcp + kv_lo_bytes), _C_I64(kv_len))
        sa = (_C_VP(s_ptr), _C_I64(sp_len))
        pa = (_C_VP(p_ptr), _C_I64(sp_len))
        pma = (_C_VP(pm_ptr), _C_I64(pm_len))

        fn["q35_attn_scores_u32"](*(qa + kka + sa + (H_u, HKV_u, DH_u, ln_u, scale_f)))
        fn["llm_attn_chunk_max"](*(sa + pma + (ln_u, C_u, nc_u)))
        fn["llm_attn_probs"](*(sa + pma + pa + (ln_u, C_u, nc_u)))

        if L.has_gate:
            if nc == 1:
                fn["q35_attn_out_gate"](*(pa + vva + gate_a + gaa + (H_u, HKV_u, DH_u, ln_u, g_stride_u, g_off_u)))
            else:
                pla = (_C_VP(pl_ptr), _C_I64(pm_len))
                poa = (_C_VP(po_ptr), _C_I64(pm_len * DH))
                fn["llm_attn_chunk_sum"](*(pa + pla + (ln_u, C_u, nc_u)))
                fn["llm_attn_chunk_out"](*(pa + vva + poa + (H_u, HKV_u, DH_u, ln_u, C_u, nc_u)))
                fn["q35_attn_combine_gate"](*(pma + pla + poa + gate_a + gaa + (H_u, DH_u, nc_u, g_stride_u, g_off_u)))
        else:
            pla = (_C_VP(pl_ptr), _C_I64(pm_len))
            poa = (_C_VP(po_ptr), _C_I64(pm_len * DH))
            fn["llm_attn_chunk_sum"](*(pa + pla + (ln_u, C_u, nc_u)))
            fn["llm_attn_chunk_out"](*(pa + vva + poa + (H_u, HKV_u, DH_u, ln_u, C_u, nc_u)))
            fn["llm_attn_combine"](*(pma + pla + poa + gaa + (H_u, DH_u, nc_u)))

    def _ejecuta_plan(self, plans, pos, logits=True):
        segs, head = plans[pos & 3]
        for seg in segs:
            if isinstance(seg, list):
                for fn, args in seg:
                    fn(*args)
            else:
                self._run_attn(pos, seg[1], en_lote=plans is not self._planes.get("cpu"))
        if logits:
            for fn, args in head:
                fn(*args)

    def _abre_lote(self, filas=0):
        """Abre un lote de la GPU. `filas`: cuántas avanza, si es una vuelta normal. Elige los hilos por
        bloque de CUDA por lo medido en la L4 con Glimmer (docs/07 §5.110): con 64 en vez de 256, un token
        tarda un 1–5 % menos con 1, 4 y 8 filas, un 4–5 % más con 10 y un 6–9 % más con 12 (§5.112 y §5.134). Con
        DeltaNet no gana."""
        if self._lote_bloque is not None:
            delta = any(isinstance(L, CapaDeltaNet) for L in self.capas)
            self._lote_bloque(64 if 0 < filas <= 8 and not delta else 256)
        return self._lote_inicio()

    @contextlib.contextmanager
    def _solo_cpu(self):
        """Lo que la GPU no ha podido hacer, en la CPU y siempre con los mismos bits: fuera de un lote, la biblioteca prueba
        a repartir cada bucle con la GPU según lo que tarda, y con el reparto cambia el orden de las sumas. En CUDA no:
        allí repetir un token solo en la CPU costaría mucho más, y no está medido."""
        if self._solo_fn is None or not self.unificada:
            yield
            return
        antes = self._solo_fn(1)
        try:
            yield
        finally:
            self._solo_fn(antes)

    def ejecuta_paso(self, pos, logits=True):
        """Ejecuta el paso para `pos` leyendo `b['h']`; devuelve copia de logits si `logits=True`."""
        if pos < 0 or pos >= self.contexto:
            raise ValueError(f"posición {pos} fuera de rango [0, {self.contexto})")

        ok = self.usa_gpu and self._lote_inicio is not None
        if self.lote_cuda:
            self._anuncia(self.b["h"])
        if ok:
            h_save = self.b["h"].copy()
            if self._abre_lote(1) == 0:
                self._ejecuta_plan(self._plan("gpu"), pos, logits=logits)
                ok = self._lote_fin() == 0
                if not ok:
                    self.repetidos += 1
                    self.b["h"][:] = h_save
                    if self.lote_cuda:
                        self._anuncia(self.b["h"])
                elif logits and self.lote_cuda:
                    lg = self.b["logits"]
                    self._trae_fn(_C_VP(lg.ctypes.data), _C_U64(lg.nbytes))
            else:
                ok = False

        if not ok:
            with self._solo_cpu():
                self._ejecuta_plan(self._plan("cpu"), pos, logits=logits)

        parity = pos & 1
        self.S = self._S1 if parity == 0 else self._S0
        self.S2 = self._S0 if parity == 0 else self._S1

        if not logits:
            return None
        return self._acaba_logits(self.b["logits"])

    def _acaba_logits(self, lg):
        """Copia de una fila de logits con la escala y el tope del modelo. Mientras, la GPU espera: se
        calcula en el sitio, porque reservar los arrays intermedios cuesta como la `tanh`."""
        z = lg.copy() if self.output_multiplier is None else lg * self.output_multiplier
        if self.final_logit_softcapping is not None:
            z /= self.final_logit_softcapping
            np.tanh(z, out=z)
            z *= self.final_logit_softcapping
        return z

    def _acaba_filas(self, filas):
        """`_acaba_logits` de cada fila, a la vez: NumPy suelta el GIL. Sin `tanh` no compensa."""
        n = min(len(filas), _CPUS)
        if n < 2 or self.final_logit_softcapping is None:
            return [self._acaba_logits(lg) for lg in filas]
        if self._hilos is None:
            self._hilos = ThreadPoolExecutor(min(_CPUS, 8), thread_name_prefix="logits")
        return list(self._hilos.map(self._acaba_logits, filas))

    # --- varias filas a la vez ----------------------------------------------------------
    #
    # Una fila es un token de una conversación. Los productos, las normas, las sumas y la SwiGLU
    # se calculan una vez para todas las filas de la tanda: los pesos se leen una vez, no una por
    # fila (docs/07 §5.101). La atención y la DeltaNet van fila a fila, con la caché de cada una.

    def prepara_filas(self, filas, con_logits=None):
        """Reserva la memoria de `avanza_filas` para tandas de hasta `filas` filas, y de ellas hasta `con_logits` que pidan los suyos
        (todas, si no se dice). Va antes de abrir conversaciones: sus planes la nombran."""
        faltan = {"llm_rms_scale_filas", "llm_swiglu_filas"} - set(self._fn)
        if faltan and self.usa_gpu:
            raise RuntimeError(f"la biblioteca no tiene {', '.join(sorted(faltan))}: hay que volver a construirla")
        if self.bf:
            self._suelta_lista(self.bf.values())
        self.filas, self._planes_filas = int(filas), {}
        self.filas_logits = min(self.filas, max(int(con_logits or filas), 1))
        if self._tensor is not None:
            self._tensor.prepara(self.filas)
        ancho = {n: self.b[n].size for n in ("h", "h2", "x", "o2", "xs", "r", "og", "act", "logits")}
        ancho["maximos"] = -(-self.lm_head.shape[0] // TROZO)
        cuantas = {"logits": self.filas_logits, "maximos": self.filas_logits}
        if self.ancho_partes:
            ancho["partes"] = self.ancho_partes
        self.bf = {n: np.zeros(cuantas.get(n, self.filas) * v, np.float32) for n, v in {**ancho, "r1": 1}.items()} if self.usa_gpu else {}
        # Con OSIR_LOTE_VIAS=V, la atención o la DeltaNet de cada fila usa una de V memorias de trabajo,
        # y con OSIR_CUDA_GRAFOS=ramas la GPU puede hacer V a la vez. Sin eso, todas la misma.
        vias = min(self.filas, max(int(os.environ.get("OSIR_LOTE_VIAS", 1)), 1)) if self.usa_gpu else 1
        if self.usa_gpu and "llm_abre_q4f" in self._fn and self.dim % 256 == 0:  # La entrada, con los pesos como vienen (`Q4F`).
            self.bf |= {"qe": np.zeros(self.filas * self.dim // 8, np.uint32), "se": np.zeros(self.filas * self.dim // 256, np.float16),
                        "ze": np.zeros(self.filas * self.dim // 256, np.float16)}
        ultima = self.capas[-1]
        if (self.usa_gpu and isinstance(ultima, CapaAtencion) and {"llm_bloque_k", "llm_bloque_v"} <= set(self._fn)
                and self._cos_stride == self._sin_stride):
            self.bf["inv"] = np.zeros(self.filas * 2 * ultima.hkv, np.float32)  # Para `_kv_ultima`.
        propias = ("nrm", "q", "s", "p", "pm", "pl", "po", "y", "g", "dl", "o")
        for v in range(1, vias):
            self.bf.update({(n, v): np.zeros(self.b[n].size, np.float32) for n in propias})
        self._vias = [self.b] + [{n: self.bf[n, v] for n in propias} for v in range(1, vias)]
        if self.usa_gpu and (self.unificada or self.lote_cuda) and self._residente_si_nuevo(*self.bf.values()):
            raise RuntimeError("la memoria de las filas solapa con otra registrada en la GPU")

    def _plan_filas(self, T, capas=(), junta=False, desde=0, hasta=None):
        """El plan de una tanda de T filas: listas de llamadas para todas y, entre los dos productos
        de cada capa, (capa, lo que necesita `_attn_tramo` si su atención va por tramos, o None). Con
        `capas`, copia los estados a la salida de esas. `junta`: la atención es la de `_atencion_junta`.
        `desde` y `hasta`: solo esas capas."""
        clave = T, capas, junta, desde, hasta
        if clave in self._planes_filas:
            return self._planes_filas[clave]
        bf, d, plan, cur = self.bf, self.dim, [], []
        h, h2, x, o2 = (bf[n][:T * d] for n in ("h", "h2", "x", "o2"))

        def suma(a, norma, b, y, eps):
            if norma is not None:
                self._call_rms(cur, b, norma, x, eps, T)
                b = x
            cur.append((self._req_fn("q35_add"), self._arg_arr(a) + self._arg_arr(b) + self._arg_arr(y)))

        if self.embed_norm and not desde:
            self._call_rms(cur, h, self._unos_dim, h2, self.eps_final, T)
            cur.append((self._req_fn("q35_copy"), self._arg_arr(h2) + self._arg_arr(h)))
        for L in self.capas[desde:hasta]:
            delta = isinstance(L, CapaDeltaNet)
            entra, sale = (self._pesos[id(m)] for m in ((L.qkvzba, L.out) if delta else (L.qkv, L.o)))
            n, k = entra.shape[0], sale.shape[1]
            r, og = bf["r"][:T * n], bf["og"][:T * k]
            self._call_rms(cur, h, L.n1, x, L.eps, T)
            self._call_lin(cur, x, entra, r, "gpu", T)
            tramo = None
            if not delta and not junta and self._tensor is not None and self._tensor.vale_tanda(L):
                nrm, unos = self._tensor.nrm[:T * n // L.dh], self._unos_dh.get(L.dh)
                cur.append((self._req_fn("q35_row_inv"), self._arg_arr(r) + self._arg_arr(nrm)
                            + (_C_U64(L.dh), _C_U64(L.dh), _C_F32(L.dh), _C_F32(L.eps))))
                tramo = (n, r.ctypes.data, og.ctypes.data, *((unos if w is None or not L.qk_norm else w).ctypes.data for w in (L.qn, L.kn)),
                         float(np.float32(L.dh ** -0.5) * np.float32(L.qk_scale)))
            plan += [cur, (L, tramo)]
            cur = []
            self._call_lin(cur, og, sale, o2, "gpu", T)
            suma(h, L.n_post_attn, o2, h2, L.post_eps)

            peso_gu = self._pesos[id(L.gu)]
            f = peso_gu.shape[0] // 2
            gu, act = bf["r"][:T * 2 * f], bf["act"][:T * f]
            self._call_rms(cur, h2, L.n2, x, L.eps, T)
            self._call_lin(cur, x, peso_gu, gu, "gpu", T)
            cur.append((self._req_fn("llm_swiglu_filas"), self._arg_arr(gu) + self._arg_arr(act) + (_C_U64(f),)))
            self._call_lin(cur, act, self._pesos[id(L.down)], o2, "gpu", T)
            suma(h2, L.n_post_ff, o2, h, L.post_eps)
            for j, c in enumerate(capas):
                if c == L.idx:
                    cur.append((self._req_fn("q35_copy"), self._arg_arr(h) + self._arg_arr(self.estados[j * T * d:(j + 1) * T * d])))
        plan.append(cur)
        self._planes_filas[clave] = plan
        return plan

    def _solo_ultimas(self, T, J, capas, junta):
        """¿Va la última capa solo con las J filas que piden logits? De las demás, solo hacen falta sus claves y sus valores: en un
        prompt, casi todas."""
        L = self.capas[-1]
        return (J < T and not junta and "inv" in self.bf and L.idx not in capas and id(self._pesos[id(L.qkv)].raw) not in self._ediciones)

    def _kv_ultima(self, filas):
        """Guarda las claves y los valores de la última capa de todas las filas, sin calcular nada más de ella: los mismos bits que
        en la tanda entera."""
        L, T = self.capas[-1], len(filas)
        fn, DH, kv = self._fn, L.dh, L.hkv * L.dh
        r, inv = self.bf["r"][:2 * T * kv], self.bf["inv"][:2 * T * L.hkv]
        calls = self._planes_filas.get(("claves", T))
        if calls is None:
            calls = self._planes_filas["claves", T] = []
            x, q = self.bf["x"][:T * self.dim], L.h * DH * (2 if L.interleaved_gate else 1)
            self._call_rms(calls, self.bf["h"][:T * self.dim], L.n1, x, L.eps, T)
            self._call_lin(calls, x, self._pesos[id(L.qkv)].filas(q, q + 2 * kv), r, "gpu", T)
            calls.append((self._req_fn("q35_row_inv"), self._arg_arr(r) + self._arg_arr(inv)
                          + (_C_U64(DH), _C_U64(DH), _C_F32(DH), _C_F32(L.eps))))
        for f, args in calls:
            f(*args)
        kn = (L.kn if L.qk_norm and L.kn is not None else self._unos_dh[DH]).ctypes.data
        for i, n in mma_gpu.tramos(filas, 1):  # Solo que sean posiciones seguidas.
            estado, pos = filas[i]
            de, sitio = r.ctypes.data + 8 * i * kv, 2 * pos * kv
            paso, rot, rope = self._rope_tramo(L, pos, n)
            fn["llm_bloque_k"](de, 2 * n * kv, inv.ctypes.data + 8 * i * L.hkv, 2 * n * L.hkv, kn, DH, *rope,
                               estado["_kc_ptr"][L.idx] + sitio, n * kv, DH, L.hkv, 2 * kv, paso, rot)
            fn["llm_bloque_v"](de + 4 * kv, (2 * n - 1) * kv, estado["_vc_ptr"][L.idx] + sitio, n * kv, kv, 2 * kv)

    def _rope_tramo(self, L, pos, n):
        """Los elementos de las tablas por posición, los que gira el RoPE, y las tablas de `n` posiciones desde `pos`."""
        if not L.rot:  # Con cos = 1 y sin = 0, la identidad.
            return 0, 2, (*self._rope_id_cos_arg, *self._rope_id_sin_arg)
        if self.cos is None or self.sin is None:
            raise ValueError(f"capa {L.idx}: rot={L.rot} requiere tablas cos y sin")
        paso = self._cos_stride
        de, cuantos = 4 * pos * paso, (n - 1) * paso + L.rot // 2
        return paso, L.rot, (self._cos_ptr + de, cuantos, self._sin_ptr + de, cuantos)

    def _delta_de_fila(self, estado, L, slot, i):
        """Las llamadas de la DeltaNet de la fila `i` de la tanda para una conversación."""
        calls = estado["_delta_filas"].get((L.idx, slot, i))
        if calls is None:
            n, k = self._pesos[id(L.qkvzba)].shape[0], self._pesos[id(L.out)].shape[1]
            entra, sale = (estado["_S0"], estado["_S1"])[::-1 if slot & 1 else 1]
            calls = estado["_delta_filas"][L.idx, slot, i] = []
            self._delta_fila(calls, L, slot, self.bf["r"][i * n:(i + 1) * n], self.bf["og"][i * k:(i + 1) * k],
                             entra[L.idx], sale[L.idx], estado["anillo"][L.idx], self._vias[i % len(self._vias)])
        return calls

    def _attn_de_fila(self, L, i, estado, pos, en_lote=True):
        """La atención de la fila `i` de la tanda, con los lanzamientos de una sola."""
        z = self._planes_filas.get(("atención", L.idx, i))
        if z is None:
            n, k, normas = self._pesos[id(L.qkv)].shape[0], self._pesos[id(L.o)].shape[1], []
            info = self._attn_fila(normas, L, self.bf["r"][i * n:(i + 1) * n], self.bf["og"][i * k:(i + 1) * k], self._vias[i % len(self._vias)])
            z = self._planes_filas["atención", L.idx, i] = normas, info
        for fn, args in z[0]:
            fn(*args)
        self._run_attn(pos, z[1], estado["_kc_ptr"], estado["_vc_ptr"], en_lote)

    def _attn_tramo(self, L, tramo, i, n, estado, pos):
        """La atención de `n` filas de la tanda desde la `i`, posiciones seguidas de una conversación desde `pos`, con un lanzamiento
        por etapa, o por etapa y parte (`mma_gpu.PARTES`), y los mismos bits que fila a fila. El plan ya ha dejado las normas."""
        ancho, r, og, qn, kn, escala = tramo
        fn, H, HKV, DH, sitio = self._fn, L.h, L.hkv, L.dh, self._tensor.sitio
        q, kv, porf = H * DH, HKV * DH, ancho // DH
        zq = sitio["q"][0] + i * sitio["q"][1]
        nrm = sitio["nrm"][0] + 4 * i * porf  # Seguidas, con las que tenga cada fila de esta capa.
        r, og, kc, vc = r + 4 * i * ancho, og + 4 * i * q, estado["_kc_ptr"][L.idx], estado["_vc_ptr"][L.idx]
        paso, rot, rope = self._rope_tramo(L, pos, n)
        fn["llm_bloque_q"](r, n * ancho, nrm, n * porf, qn, DH, *rope, zq, n * q, DH, n, ancho, paso, rot)
        fn["llm_bloque_k"](r + 4 * q, n * ancho - q, nrm + 4 * H, n * porf - H, kn, DH, *rope, kc + 2 * pos * kv, n * kv, DH, HKV, ancho, paso, rot)
        fn["llm_bloque_v"](r + 4 * (q + kv), n * ancho - q - kv, vc + 2 * pos * kv, n * kv, kv, ancho)
        for j, m, tabla in self._tensor.partes(i, n):
            largo = min(pos + j + 1, L.window or pos + j + 1)
            lo = 2 * (pos + j + 1 - largo) * kv
            self._tensor.atencion(kc + lo, vc + lo, zq + 4 * j * DH, r + 4 * (j * ancho + q + 2 * kv) if L.has_gate else 0, og + 4 * j * q,
                                  tabla, largo, escala, L.window, m, ancho, n)

    def _ejecuta_filas(self, filas, con_logits, capas=(), junta=False, maximos=False):
        J, d = len(con_logits), self.dim
        if self._solo_ultimas(len(filas), J, capas, junta):
            ultima = len(self.capas) - 1
            self._ejecuta_capas(filas, self._plan_filas(len(filas), capas, junta, 0, ultima), junta)
            self._kv_ultima(filas)
            if not J:
                return
            if list(con_logits) != list(range(J)):  # Las que siguen, juntas y al principio.
                h, h2, copia = self.bf["h"], self.bf["h2"], self._req_fn("q35_copy")
                for j, i, n in seguidas(con_logits):
                    copia(*self._arg_arr(h[i * d:(i + n) * d]), *self._arg_arr(h2[j * d:(j + n) * d]))
                copia(*self._arg_arr(h2[:J * d]), *self._arg_arr(h[:J * d]))
            self._ejecuta_capas([filas[i] for i in con_logits], self._plan_filas(J, capas, junta, ultima), junta)
            con_logits = range(J)
        else:
            self._ejecuta_capas(filas, self._plan_filas(len(filas), capas, junta), junta)
        if J:
            calls, x = [], self.bf["x"][:J * d]
            for j, i, n in seguidas(con_logits):
                self._call_rms(calls, self.bf["h"][i * d:(i + n) * d], self.norm_final, x[j * d:(j + n) * d], self.eps_final, n)
            V, nc = self.lm_head.shape[0], self.bf["maximos"].size // self.filas_logits
            z = self.bf["logits"][:J * V]
            self._call_lin(calls, x, self.lm_head, z, "gpu", J)
            if maximos:
                calls.append((self._req_fn("llm_attn_chunk_max"), self._arg_arr(z) + self._arg_arr(self.bf["maximos"][:J * nc])
                              + (_C_U64(V), _C_U64(TROZO), _C_U64(nc))))
            for fn, args in calls:
                fn(*args)

    def _ejecuta_capas(self, filas, plan, junta=False):
        tramos = {}  # Los de cada ventana.
        for seg in plan:
            if isinstance(seg, list):
                for fn, args in seg:
                    fn(*args)
                continue
            L, tramo = seg
            if junta:
                for fn, args in self._atencion_junta(L, len(filas), *filas[0]):
                    fn(*args)
                continue
            if tramo:
                if L.window not in tramos:
                    tramos[L.window] = mma_gpu.tramos(filas, L.window)
                for i, n in tramos[L.window]:
                    self._attn_tramo(L, tramo, i, n, *filas[i])
                continue
            for i, (estado, pos) in enumerate(filas):
                if isinstance(L, CapaAtencion):
                    self._attn_de_fila(L, i, estado, pos)
                else:
                    for fn, args in self._delta_de_fila(estado, L, pos & 3, i):
                        fn(*args)

    def _entra(self, h):
        """Deja los embeddings de una tanda en `bf["h"]`. Devuelve las llamadas que faltan para eso y las zonas en las que ha escrito el
        host y que la tanda también escribe. Empaquetados (`Q4F`), los abre la GPU: con 256 filas, el host tardaba 22 ms en la L4."""
        T, zona = len(h), self.bf["h"][:len(h) * self.dim]
        if isinstance(h, Q4F):
            if "qe" in self.bf:
                partes = [self.bf[n][:T * m] for n, m in (("qe", self.dim // 8), ("se", self.dim // 256), ("ze", self.dim // 256))]
                for z, a in zip(partes, (np.ascontiguousarray(h.qs).view(np.uint32), h.sc, h.zp)):
                    self.escribe(z, a)
                return [(self._fn["llm_abre_q4f"], sum((self._arg_arr(z) for z in (*partes, zona)), ()))], ()
            h = dequant_q4f(h)
        self.escribe(zona, np.asarray(h, np.float32))
        return [], (zona,)

    def avanza_filas(self, filas, h, con_logits=(), capas=(), mayores=()):
        """Avanza un token cada fila: `filas` son (conversación, posición) y `h` (T, dim), sus
        embeddings, en f32 o empaquetados (`Q4F`). Una conversación puede llevar varias posiciones seguidas, en orden. Devuelve
        los logits de las filas `con_logits`, los mismos que con `ejecuta_paso` una a una. De las que van en `mayores`, que son
        índices de `con_logits`, solo el token del mayor (int): los logits no salen de la GPU. Con `capas`, las de
        `prepara_bloque`, deja en `estados` (capas, T, dim) los de todas las filas, que tienen que caber en una tanda."""
        for estado, pos in filas:
            if not 0 <= pos < estado["contexto"]:
                raise ValueError(f"posición {pos} fuera de rango [0, {estado['contexto']})")
        con_logits, salen, ini = list(con_logits), {}, 0
        mayores = frozenset(con_logits[j] for j in mayores)
        if capas:
            T = len(filas)
            if T > self.filas or len(con_logits) > self.filas_logits or len(capas) * T * self.dim > self.estados.size:
                raise ValueError(f"{T} filas, {len(con_logits)} con logits, y {len(capas)} capas: hay sitio para {self.filas} y {self.filas_logits}")
            self._prepara_cache(filas)
            abre, entra = self._entra(h)

            def encola():
                for fn, args in abre:
                    fn(*args)
                self._ejecuta_filas(filas, con_logits, tuple(capas), maximos=bool(mayores))
            self.lanza(encola, entra, T)
            self.tandas += 1
            return self._logits_de(con_logits, mayores)
        tope = self.filas if self.usa_gpu and self._lote_inicio is not None else 1
        hay_delta, piden_logits = any(isinstance(L, CapaDeltaNet) for L in self.capas), frozenset(con_logits)
        while ini < len(filas):
            # La DeltaNet escribe su estado en el sitio del anterior: si hubiera que repetir la
            # tanda, dos filas de la misma conversación ya lo habrían perdido.
            fin, vistas, con = ini, set(), 0
            while fin < len(filas) and fin - ini < tope and not (hay_delta and id(filas[fin][0]) in vistas):
                con += fin in piden_logits
                if con > self.filas_logits:
                    break
                vistas.add(id(filas[fin][0]))
                fin += 1
            piden = [i - ini for i in con_logits if ini <= i < fin]
            self._prepara_cache(filas[ini:fin])
            suyos = h.filas(slice(ini, fin)) if isinstance(h, Q4F) else h[ini:fin]
            for i, z in zip(piden, self._tanda(filas[ini:fin], suyos, piden, {i - ini for i in mayores if ini <= i < fin})):
                salen[ini + i] = z
            ini = fin
        return [salen[i] for i in con_logits]

    def _tanda(self, filas, h, con_logits, mayores=()):
        T = len(filas)
        ok = False
        if T > 1:
            abre, _ = self._entra(h)
            if self._abre_lote(T) == 0:
                for fn, args in abre:
                    fn(*args)
                self._ejecuta_filas(filas, con_logits, maximos=bool(mayores))
                ok = self._lote_fin() == 0
                self.tandas += 1
                self.repetidos += not ok
        if ok:
            return self._logits_de(con_logits, mayores)
        # Una sola fila, o la GPU no pudo con la tanda (por ejemplo, un subnormal en Metal): cada
        # una como si estuviera sola, para que su resultado no dependa de las demás.
        activa, salen = self.conversacion(), []
        if isinstance(h, Q4F):
            h = dequant_q4f(h)
        try:
            for i, (estado, pos) in enumerate(filas):
                self.activa_conversacion(estado)
                self.b["h"][:] = h[i]
                z = self.ejecuta_paso(pos, logits=i in con_logits)
                if z is not None:
                    salen.append(int(z.argmax()) if i in mayores else z)
        finally:
            self.activa_conversacion(activa)
        return salen

    def _logits_de(self, con_logits, mayores=()):
        """Los de las filas que los pedían, acabados en el host. De las de `mayores`, el token del mayor."""
        n, v = len(con_logits), self.lm_head.shape[0]
        filas = [self.bf["logits"][j * v:(j + 1) * v] for j in range(n)]
        salen = [None] * n
        if mayores:
            pm = self.bf["maximos"][:n * (self.bf["maximos"].size // self.filas_logits)]
            self.trae(pm)
            salen = [self._mayor(*z) if i in mayores else None for i, *z in zip(con_logits, filas, pm.reshape(n, -1))]
        faltan = [j for j in range(n) if salen[j] is None]
        if len(faltan) == n and n:
            self.trae(self.bf["logits"][:n * v])
        else:
            for j in faltan:
                self.trae(filas[j])
        for j, z in zip(faltan, self._acaba_filas([filas[j] for j in faltan])):
            salen[j] = int(z.argmax()) if con_logits[j] in mayores else z
        return salen

    def _mayor(self, fila, maximos):
        """El `argmax` de una fila acabada que está en la GPU, con el máximo de cada trozo de `TROZO`: solo se traen los trozos en los
        que puede estar. None si son muchos (con los logits pegados al tope, o con NaN) y hay que traerla entera."""
        z = self._acaba_logits(maximos)
        # Al acabarlos, dos logits distintos pueden quedar iguales o, por el último bit de la `tanh`, al revés.
        trozos = np.flatnonzero(z >= z.max() - 4e-6 * abs(z.max()))
        if not 0 < len(trozos) <= 8:
            return None
        mejor, token = None, None
        for t in trozos.tolist():
            x = fila[t * TROZO:(t + 1) * TROZO]
            self.trae(x)
            x = self._acaba_logits(x)
            i = int(x.argmax())
            if mejor is None or x[i] > mejor:
                mejor, token = x[i], t * TROZO + i
        return token

    # --- un bloque de tokens seguidos de una conversación (engine/especula.py) ---------------

    def prepara_bloque(self, filas, capas=(), junta=True):
        """Reserva la memoria de `avanza_bloque` para hasta `filas` tokens. Con `junta`, la atención
        del bloque va en un lanzamiento por etapa (engine/bloque_gpu.py); sin ella, token a token y con
        los mismos bits que `ejecuta_paso`. Entre las dos solo cambia el redondeo."""
        if not self.usa_gpu or self._lote_inicio is None:
            raise RuntimeError("los bloques piden la GPU")
        if any(isinstance(L, CapaDeltaNet) for L in self.capas):
            raise ValueError("la DeltaNet no puede olvidar tokens: su estado no se recorta")
        if junta and any(L.interleaved_gate or not L.has_gate for L in self.capas):
            raise ValueError("la atención junta espera q, k, v y la puerta seguidas")
        if self.filas < filas or not self.bf:
            self.prepara_filas(filas)
        self._suelta_lista(self._zonas_bloque)
        self.estados = bloque_gpu.zona(len(capas) * self.filas * self.dim)
        self._zonas_bloque, self._atencion, self.junta = [self.estados], {}, junta
        if junta:
            self._prepara_junta()
        self._planes_filas = {}
        self.registra(self._zonas_bloque)

    def _prepara_junta(self):
        for forma in {(L.h, L.hkv, L.dh) for L in self.capas}:
            a = self._atencion[forma] = bloque_gpu.Atencion(self, self.filas, *forma, self.contexto_max)
            self._zonas_bloque += a.b.values()

    def registra(self, zonas):
        """Deja unas zonas en la GPU. Las suelta quien las creó, con `_suelta_lista`."""
        if (self.unificada or self.lote_cuda) and self._residente_si_nuevo(*zonas):
            raise RuntimeError("la memoria del bloque solapa con otra registrada en la GPU")

    def sube(self, zonas, ceros=False):
        """Copia ya a la GPU unas zonas registradas. False si no caben o si quedan menos de `RESERVA` bytes libres. Sin esto, lo que no
        cabe se copia en cada llamada: sale lo mismo, pero mucho más despacio y sin avisar. `ceros`: están recién creadas y a cero, y la
        GPU las pone a cero sin copiarlas: abrir una conversación cuesta lo mismo con cualquier contexto."""
        fn = self._ceros_fn if ceros else self._sube_fn
        if not self.lote_cuda or fn is None:
            return True
        if any(fn(_C_VP(z.ctypes.data)) for z in zonas):
            return False
        g = automatico.gpu(self.lib)
        return not g or not g.total or g.libre >= RESERVA

    def trae(self, a):
        """Lo que la GPU haya escrito en `a`, a la memoria del host."""
        if self.lote_cuda:
            self._trae_fn(_C_VP(a.ctypes.data), _C_U64(a.nbytes))

    def escribe(self, zona, datos):
        """El host escribe `datos` al principio de una zona y lo anuncia."""
        z = zona[:datos.size]
        z[:] = datos.reshape(-1)
        if self.lote_cuda:
            self._anuncia(z)

    def lanza(self, encola, entra=(), filas=0):
        """`encola` hace llamadas a los núcleos: en un lote de la GPU o, si no puede con él (por
        ejemplo, por un subnormal en Metal), otra vez fuera de él. `entra`: las zonas que lee y
        también escribe, que se guardan para poder repetirlo. `filas`: como en `_abre_lote`."""
        copias = [z.copy() for z in entra]
        if self._abre_lote(filas) == 0:
            encola()
            if self._lote_fin() == 0:
                return
        self.repetidos += 1
        for z, c in zip(entra, copias):
            self.escribe(z, c)
        encola()  # Con el reparto automático: son los núcleos de la GPU, y solo en la CPU no está medido lo que tardan.

    def _atencion_junta(self, L, T, estado, pos):
        a, n = self._atencion[L.h, L.hkv, L.dh], self._pesos[id(L.qkv)].shape[0]
        r, q, kv, calls = self.bf["r"][:T * n], L.h * L.dh, L.hkv * L.dh, []
        tablas = (self.cos, self.sin, L.rot) if L.rot else None
        kc, vc = estado["kc"][L.idx], estado["vc"][L.idx]
        sale, og = a.b["q"][:T * q], self.bf["og"][:T * q]  # las consultas ya no hacen falta al combinar
        base = estado["_bases"].get(L.idx, 0)
        a.guarda(calls, r[q:], n, L.eps, L.kn if L.qk_norm else None, tablas, pos, kc, vc, base)
        a.atiende(calls, r, n, L.eps, L.qn if L.qk_norm else None, tablas, pos, kc, vc, sale,
                  float(np.float32(L.dh ** -0.5) * np.float32(L.qk_scale)), L.window, base=base)
        calls.append((self._req_fn("q35_gate_mul"), self._arg_arr(sale) + self._arg_arr(r) + self._arg_arr(og)
                      + (_C_U64(q), _C_U64(n), _C_U64(q + 2 * kv))))
        return calls

    def avanza_bloque(self, pos, h, capas=(), con_logits=True):
        """T tokens seguidos de la conversación activa desde `pos`; h son sus embeddings, (T, dim).
        `con_logits`: True, los de todos; "ultimo"; o False. Devuelve los logits (`Filas`) y los
        estados a la salida de `capas` (`Estados`). Volver atrás es repetir con otro `pos`."""
        h = np.asarray(h, np.float32)
        T, d, capas = len(h), self.dim, tuple(capas)
        if not 0 < T <= self.filas or len(capas) * T * d > self.estados.size:
            raise ValueError(f"bloque de {T} tokens y {len(capas)} capas: hay sitio para {self.filas}")
        if pos < 0 or pos + T > self.contexto:
            raise ValueError(f"posición {pos + T - 1} fuera de rango [0, {self.contexto})")
        cuales = list(range(T)) if con_logits is True else [T - 1] if con_logits else []
        if len(cuales) > self.filas_logits:
            raise ValueError(f"los logits de {T} filas: hay sitio para {self.filas_logits}")
        estado = self.conversacion()
        self._prepara_cache([(estado, pos + t) for t in range(T)])
        _, entra = self._entra(h)
        self.lanza(lambda: self._ejecuta_filas([(estado, pos + t) for t in range(T)], cuales, capas, self.junta), entra)
        self.tandas += 1
        lg = self.bf["logits"][:len(cuales) * self.lm_head.shape[0]]
        return (bloque_gpu.Filas(self, lg, len(cuales)) if cuales else None,
                bloque_gpu.Estados(self, self.estados[:len(capas) * T * d], T))

    def _cuenta_nucleos(self, plan):
        segs, head = plan
        total = sum(len(seg) for seg in segs if isinstance(seg, list)) + len(head)
        for seg in segs:
            if isinstance(seg, tuple):
                # 3 norm/rope/f16 + 3 scores/max/probs + 1 (out_gate) o 3 (sum/out/combine)
                L = seg[1][0]
                total += 7 if L.has_gate else 9
        return total

    def resumen(self) -> str:
        """Resumen conciso en una línea de capas, optimización de pesos y núcleos."""
        n_delta = sum(1 for L in self.capas if isinstance(L, CapaDeltaNet))
        attns = [L for L in self.capas if isinstance(L, CapaAtencion)]
        n_attn = len(attns)
        n_slide = sum(1 for L in attns if L.window is not None)
        partes_capa = []
        if n_delta:
            partes_capa.append(f"{n_delta} DeltaNet")
        if n_attn:
            if n_slide:
                partes_capa.append(f"{n_attn} Atención ({n_slide} sliding, {n_attn - n_slide} full)")
            else:
                partes_capa.append(f"{n_attn} Atención")
        capas_txt = " + ".join(partes_capa) or "0 capas"

        kinds = sorted({q.kind for p in self._pesos.values() for q in p.partes or [p]})
        saved_mb = sum(p.bytes_saved for p in self._pesos.values()) / (1024.0 * 1024.0)
        pesos_txt = "+".join(kinds) + (f" ({saved_mb:.1f} MB ahorrados)" if saved_mb > 0 else "")

        k_cpu = self._cuenta_nucleos(self._plan("cpu")[0])
        k_gpu = self._cuenta_nucleos(self._plan("gpu")[0]) if self.usa_gpu else 0
        extras = []
        if n_delta:
            extras.append("estado DeltaNet transpuesto")
        if n_attn:
            extras.append("atención fusionada")
        if self.tensor:
            extras.append("núcleos tensor en " + " y ".join(sorted(self.tensor)))
        extras_txt = (" | " + " | ".join(extras)) if extras else ""
        return f"[lote_gpu] {capas_txt} | pesos: {pesos_txt} | GPU: {k_gpu} núcleos/tok, CPU: {k_cpu} núcleos/tok{extras_txt}"
