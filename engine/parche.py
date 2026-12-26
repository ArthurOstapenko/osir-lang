"""Parches de pesos no destructivos y modificación de etiquetas <think> en OSIR.

Un **parche** (`.npz`, formato 2) agrupa tres tipos de cambios en float32:
- `tensores`: cambios de rango bajo ΔW = A·Bᵀ (como `engine/edicion.py`, ejecutados con
  `lib/llm/edicion.osir` sin reescribir los pesos cuantizados).
- `filas`: cambios dispersos por fila `(indices int64, delta float32)` sobre cualquier matriz
  lineal (incluida `lm_head`) o sobre `embed_tokens`.
- `vectores`: cambios densos sobre pesos pequeños (RMSNorm, `dt_bias`, `A_neg_exp`, `conv1d`).

Permite:
- Renombrar o intercambiar las etiquetas `<think>` / `</think>` (p. ej. a `<thinking>` /
  `</thinking>`) editando las filas de `embed_tokens` y `lm_head` y los metadatos del
  tokenizador y `chat_template.jinja`.
- Controlar la apertura y el cierre del pensamiento escalando o dirigiendo las filas de
  `lm_head`, o calibrándolos con activaciones reales (`direccion` / `ajusta`).
- Componer, escalar, inspeccionar y aplicar parches en ejecución (`--parche`) en CPU con o
  sin `--paneles`, o exportarlos a un directorio de modelo independiente sin tocar el base.

    python3 engine/parche.py etiquetas --abrir '<thinking>' --cerrar '</thinking>' -o thinking.npz
    python3 engine/parche.py control --escala-cerrar 1.8 -o cerrar.npz
    python3 engine/parche.py muestra thinking.npz
    python3 engine/parche.py exportar --parche thinking.npz --salida ~/modelos/qwen35-thinking
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import (Q4B, Q4F, bf16_to_f32, dequant_q4b, dequant_q4f,  # noqa: E402
                      f32_to_bf16, q4b_cero_u8, quantize_q4b)
from edicion import (Edicion, Nucleos, ajusta, columnas_por_activacion, direccion,  # noqa: E402
                     mapa_qwen35, pesos_de, proyeccion, separacion, unidad)

FORMATO = 2
FORMATO_EDICION = 1
ETIQUETAS_BASE = ("<think>", "</think>")
ACTIVACIONES_VALIDAS = ("silu", "relu", "tanh")


# --- Utilidades internas -------------------------------------------------------------------

def _valida_tokens_nuevos(tokens_nuevos):
    """Normaliza {id_int: texto} y rechaza conflictos entre IDs y cadenas."""
    out = {}
    inverso = {}
    for raw_id, texto in (tokens_nuevos or {}).items():
        tid = int(raw_id)
        if tid < 0 or not isinstance(texto, str) or not texto:
            raise ValueError(f"token nuevo inválido: {raw_id!r} -> {texto!r}")
        if texto in inverso and inverso[texto] != tid:
            raise ValueError(f"token {texto!r} asignado a dos IDs: {inverso[texto]} y {tid}")
        out[tid] = texto
        inverso[texto] = tid
    return out


def _fusiona_tokens_nuevos(a, b):
    ta = _valida_tokens_nuevos(a)
    tb = _valida_tokens_nuevos(b)
    out = dict(ta)
    inverso = {txt: tid for tid, txt in out.items()}
    for tid, txt in tb.items():
        if tid in out and out[tid] != txt:
            raise ValueError(f"conflicto en ID {tid}: {out[tid]!r} frente a {txt!r}")
        if txt in inverso and inverso[txt] != tid:
            raise ValueError(f"conflicto en token {txt!r}: ID {inverso[txt]} frente a {tid}")
        out[tid] = txt
        inverso[txt] = tid
    return out


def _tokens_a_json(tokens_nuevos):
    return {str(k): v for k, v in sorted(_valida_tokens_nuevos(tokens_nuevos).items())}


def _tokens_de_json(meta):
    raw = meta.get("tokens_nuevos")
    if not raw:
        return {}
    return _valida_tokens_nuevos({int(k): v for k, v in raw.items()})


def _dot_filas(x_vec, delta):
    """Producto f32 fila a fila con propagación estándar de NaN, inf y cero con signo."""
    with np.errstate(all="ignore"):
        return np.asarray(delta @ x_vec, dtype=np.float32)


def _suma_f32(a, b):
    with np.errstate(all="ignore"):
        return np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)


# --- Formato Parche ------------------------------------------------------------------------

class Parche:
    """Conjunto combinable y portátil de cambios para modelos OSIR.

    Admite en un único `.npz` (formato 2):
    - `tensores`: rango bajo ΔW = A·Bᵀ (`a:<n>`, `bt:<n>`).
    - `filas`: cambios dispersos por fila (`fi:<n>`, `fd:<n>`).
    - `vectores`: deltas densos (`v:<n>`), compatibles con f32 y bf16.
    - `canales_mlp`: canales adicionales para MLP Q4B (`cm_g:<capa>`, `cm_u:<capa>`, `cm_d:<capa>`).
    - `expertos_nuevos`: expertos MoE adicionales con router (`ex_g|u|d|r:<capa>:<k>`).
    - `expertos_slots`: expertos MoE que materializan un slot virtual existente (`es_g|u|d:<capa>:<slot>`).
    - `meta["activaciones"]`: `{f"{capa}:{id}": "silu"|"relu"|"tanh"}`.
    - `meta["redirecciones"]`: `{f"{capa}:{origen}": int(destino)}`.
    """

    def __init__(self, tensores=None, filas=None, vectores=None, canales_mlp=None,
                 expertos_nuevos=None, expertos_slots=None, meta=None):
        self.tensores = {}
        self.filas = {}
        self.vectores = {}
        self.canales_mlp = {}
        self.expertos_nuevos = {}
        self.expertos_slots = {}
        self.meta = dict(meta or {})
        # Solo informativo, de un parche de `parche_exacto.py`: sus sha256 valen para ese
        # fichero y ese checkpoint, así que no pasan a lo que se combine, escale o guarde.
        self.exacto = self.meta.pop("exacto", None) or {}
        fuera = [n for n, t in self.exacto.items() if not t["rango"]]
        if fuera:
            raise ValueError(f"{', '.join(fuera)}: sin forma de rango bajo; este parche solo se puede "
                             "aplicar al checkpoint (parche_exacto.py aplica)")
        for n, (a, bt) in (tensores or {}).items():
            self.añade_rango(n, a, bt)
        for n, (idx, d) in (filas or {}).items():
            self.añade_filas(n, idx, d)
        for n, v in (vectores or {}).items():
            self.añade_vector(n, v)
        for capa, (g, u, d) in (canales_mlp or {}).items():
            self.añade_canales(capa, g, u, d)
        for capa, lista in (expertos_nuevos or {}).items():
            for g, u, d, r in lista:
                self.añade_experto(capa, g, u, d, r)
        for capa, mapa in (expertos_slots or {}).items():
            for slot, (g, u, d) in mapa.items():
                self.añade_experto_slot(capa, slot, g, u, d)
        for k, act in list(self.meta.get("activaciones", {}).items()):
            c, eid = map(int, k.split(":"))
            self.pon_activacion(c, eid, act)
        for k, dest in list(self.meta.get("redirecciones", {}).items()):
            c, orig = map(int, k.split(":"))
            self.pon_redireccion(c, orig, int(dest))

    def añade_rango(self, nombre, a, bt):
        a = np.asarray(a, np.float32)
        bt = np.asarray(bt, np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if bt.ndim == 1:
            bt = bt[None, :]
        if a.ndim != 2 or bt.ndim != 2 or a.shape[1] != bt.shape[0]:
            raise ValueError(f"{nombre}: A {a.shape} y Bᵀ {bt.shape} no tienen el mismo rango")
        if not (np.isfinite(a).all() and np.isfinite(bt).all()):
            raise ValueError(f"{nombre}: la edición de rango bajo tiene valores no finitos")
        if nombre in self.tensores:
            a0, b0 = self.tensores[nombre]
            if a0.shape[0] != a.shape[0] or b0.shape[1] != bt.shape[1]:
                raise ValueError(f"{nombre}: formas incompatibles al sumar rango bajo")
            a = np.concatenate([a0, a], axis=1)
            bt = np.concatenate([b0, bt], axis=0)
        self.tensores[nombre] = (np.ascontiguousarray(a), np.ascontiguousarray(bt))

    def añade_filas(self, nombre, indices, delta):
        idx = np.asarray(indices)
        if idx.ndim == 0:
            idx = idx[None]
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"{nombre}: los índices de fila deben ser enteros 1D")
        idx = idx.astype(np.int64, copy=False)
        if idx.size and int(idx.min()) < 0:
            raise ValueError(f"{nombre}: índice de fila negativo {int(idx.min())}")
        d = np.asarray(delta, np.float32)
        if d.ndim == 1:
            d = d[None, :]
        if d.ndim != 2 or len(d) != len(idx):
            raise ValueError(f"{nombre}: {len(idx)} índices frente a delta {d.shape}")
        if not np.isfinite(d).all():
            raise ValueError(f"{nombre}: el cambio por filas tiene valores no finitos")
        if len(idx) == 0:
            if nombre in self.filas and d.shape[1] != self.filas[nombre][1].shape[1]:
                raise ValueError(f"{nombre}: ancho de columna incompatible")
            return
        if nombre in self.filas:
            idx0, d0 = self.filas[nombre]
            if d0.shape[1] != d.shape[1]:
                raise ValueError(f"{nombre}: ancho {d.shape[1]} frente a {d0.shape[1]}")
            idx = np.concatenate([idx0, idx])
            d = np.concatenate([d0, d], axis=0)
        unicos, inv = np.unique(idx, return_inverse=True)
        acum = np.zeros((len(unicos), d.shape[1]), dtype=np.float64)
        np.add.at(acum, inv, d.astype(np.float64))
        acum32 = acum.astype(np.float32)
        if not np.isfinite(acum32).all():
            raise ValueError(f"{nombre}: la suma por filas produjo valores no finitos")
        self.filas[nombre] = (np.ascontiguousarray(unicos, np.int64),
                              np.ascontiguousarray(acum32, np.float32))

    def añade_vector(self, nombre, delta):
        d = np.asarray(delta, np.float32)
        if d.ndim == 0 or not np.isfinite(d).all():
            raise ValueError(f"{nombre}: el cambio de vector debe ser finito y no escalar")
        if nombre in self.vectores:
            v0 = self.vectores[nombre]
            if v0.shape != d.shape:
                raise ValueError(f"{nombre}: forma de vector {d.shape} frente a {v0.shape}")
            d = (v0.astype(np.float64) + d.astype(np.float64)).astype(np.float32)
            if not np.isfinite(d).all():
                raise ValueError(f"{nombre}: la suma de vectores produjo valores no finitos")
        self.vectores[nombre] = np.ascontiguousarray(d, np.float32)

    def añade_canales(self, capa, gate, up, down):
        c = int(capa)
        if c < 0:
            raise ValueError(f"capa negativa: {capa}")
        g = np.asarray(gate, np.float32)
        u = np.asarray(up, np.float32)
        d = np.asarray(down, np.float32)
        if (g.ndim != 2 or not g.size or u.shape != g.shape or d.shape != g.T.shape
                or not all(np.isfinite(x).all() for x in (g, u, d))):
            raise ValueError(f"capa {c}: se esperan gate y up [r,dim], down [dim,r] finitas")
        if c in self.canales_mlp:
            g0, u0, d0 = self.canales_mlp[c]
            if g0.shape[1] != g.shape[1]:
                raise ValueError(f"capa {c}: dim {g.shape[1]} frente a {g0.shape[1]}")
            g = np.concatenate([g0, g], axis=0)
            u = np.concatenate([u0, u], axis=0)
            d = np.concatenate([d0, d], axis=1)
        self.canales_mlp[c] = (np.ascontiguousarray(g), np.ascontiguousarray(u), np.ascontiguousarray(d))

    def añade_experto(self, capa, gate, up, down, router):
        c = int(capa)
        if c < 0:
            raise ValueError(f"capa negativa: {capa}")
        g = np.asarray(gate, np.float32)
        u = np.asarray(up, np.float32)
        d = np.asarray(down, np.float32)
        r = np.asarray(router, np.float32)
        if (g.ndim != 2 or not g.size or u.shape != g.shape or d.shape != g.T.shape
                or not all(np.isfinite(x).all() for x in (g, u, d))):
            raise ValueError(f"capa {c}: experto con formas inválidas o no finitas")
        if r.shape != (g.shape[1],) or not np.isfinite(r).all():
            raise ValueError(f"capa {c}: router debe ser finito de forma ({g.shape[1]},)")
        self.expertos_nuevos.setdefault(c, []).append(
            (np.ascontiguousarray(g), np.ascontiguousarray(u), np.ascontiguousarray(d), np.ascontiguousarray(r))
        )

    def añade_experto_slot(self, capa, slot, gate, up, down):
        c, s = int(capa), int(slot)
        if c < 0 or s < 0:
            raise ValueError(f"capa o slot negativo: {capa}:{slot}")
        g = np.asarray(gate, np.float32)
        u = np.asarray(up, np.float32)
        d = np.asarray(down, np.float32)
        if (g.ndim != 2 or not g.size or u.shape != g.shape or d.shape != g.T.shape
                or not all(np.isfinite(x).all() for x in (g, u, d))):
            raise ValueError(f"capa {c} slot {s}: formas inválidas o valores no finitos")
        self.expertos_slots.setdefault(c, {})[s] = (
            np.ascontiguousarray(g), np.ascontiguousarray(u), np.ascontiguousarray(d)
        )

    def pon_activacion(self, capa, experto_id, nombre):
        c, eid = int(capa), int(experto_id)
        if c < 0 or eid < 0 or nombre not in ACTIVACIONES_VALIDAS:
            raise ValueError(f"activación inválida {capa}:{experto_id}:{nombre}")
        acts = dict(self.meta.get("activaciones", {}))
        acts[f"{c}:{eid}"] = nombre
        self.meta["activaciones"] = acts

    def pon_redireccion(self, capa, origen, destino):
        c, o, d = int(capa), int(origen), int(destino)
        if c < 0 or o < 0 or d < 0:
            raise ValueError(f"redirección inválida {capa}:{origen}:{destino}")
        red = dict(self.meta.get("redirecciones", {}))
        red[f"{c}:{o}"] = d
        self.meta["redirecciones"] = red

    def vacio(self):
        return not (self.tensores or self.filas or self.vectores or self.canales_mlp
                    or self.expertos_nuevos or self.expertos_slots or self.meta.get("activaciones")
                    or self.meta.get("redirecciones"))

    def combina(self, otro, meta=None):
        """Suma dos parches y fusiona `tokens_nuevos`, `etiquetas`, `activaciones` y `redirecciones`."""
        fusion_tokens = _fusiona_tokens_nuevos(_tokens_de_json(self.meta), _tokens_de_json(otro.meta))
        m = dict(self.meta)
        acts = dict(self.meta.get("activaciones", {}))
        acts.update(otro.meta.get("activaciones", {}))
        reds = dict(self.meta.get("redirecciones", {}))
        reds.update(otro.meta.get("redirecciones", {}))
        for k, v in otro.meta.items():
            if k in ("tokens_nuevos", "formato", "activaciones", "redirecciones"):
                continue
            m[k] = v
        if fusion_tokens:
            m["tokens_nuevos"] = _tokens_a_json(fusion_tokens)
        elif "tokens_nuevos" in m:
            del m["tokens_nuevos"]
        if acts:
            m["activaciones"] = acts
        if reds:
            m["redirecciones"] = reds
        if meta:
            m.update(meta)
        out = Parche(meta=m)
        for p in (self, otro):
            for n, (a, bt) in p.tensores.items():
                out.añade_rango(n, a, bt)
            for n, (idx, d) in p.filas.items():
                out.añade_filas(n, idx, d)
            for n, v in p.vectores.items():
                out.añade_vector(n, v)
            for c, (g, u, d) in p.canales_mlp.items():
                out.añade_canales(c, g, u, d)
            for c, lista in p.expertos_nuevos.items():
                for g, u, d, r in lista:
                    out.añade_experto(c, g, u, d, r)
            for c, mapa in p.expertos_slots.items():
                for s, (g, u, d) in mapa.items():
                    out.añade_experto_slot(c, s, g, u, d)
        return out

    def escala(self, factor):
        f = float(factor)
        if not np.isfinite(f):
            raise ValueError(f"factor no finito: {factor}")
        out = Parche(meta=dict(self.meta))
        for n, (a, bt) in self.tensores.items():
            out.añade_rango(n, a * np.float32(f), bt)
        for n, (idx, d) in self.filas.items():
            out.añade_filas(n, idx, d * np.float32(f))
        for n, v in self.vectores.items():
            out.añade_vector(n, v * np.float32(f))
        for c, (g, u, d) in self.canales_mlp.items():
            out.añade_canales(c, g, u, d)
        for c, lista in self.expertos_nuevos.items():
            for g, u, d, r in lista:
                out.añade_experto(c, g, u, d, r)
        for c, mapa in self.expertos_slots.items():
            for s, (g, u, d) in mapa.items():
                out.añade_experto_slot(c, s, g, u, d)
        return out

    def a_edicion(self):
        return Edicion(self.tensores, meta=dict(self.meta))

    @classmethod
    def desde_edicion(cls, ed):
        meta = {k: v for k, v in ed.meta.items() if k != "formato"}
        return cls(tensores=ed.tensores, meta=meta)

    def guarda(self, path):
        meta = dict(self.meta)
        meta["formato"] = FORMATO
        if "tokens_nuevos" in meta:
            meta["tokens_nuevos"] = _tokens_a_json(_tokens_de_json(meta))
        d = {"meta": np.array(json.dumps(meta, ensure_ascii=False))}
        for n, (a, bt) in self.tensores.items():
            d["a:" + n] = np.ascontiguousarray(a, np.float32)
            d["bt:" + n] = np.ascontiguousarray(bt, np.float32)
        for n, (idx, delta) in self.filas.items():
            d["fi:" + n] = np.ascontiguousarray(idx, np.int64)
            d["fd:" + n] = np.ascontiguousarray(delta, np.float32)
        for n, v in self.vectores.items():
            d["v:" + n] = np.ascontiguousarray(v, np.float32)
        for c, (g, u, dn) in self.canales_mlp.items():
            d[f"cm_g:{c}"] = np.ascontiguousarray(g, np.float32)
            d[f"cm_u:{c}"] = np.ascontiguousarray(u, np.float32)
            d[f"cm_d:{c}"] = np.ascontiguousarray(dn, np.float32)
        for c, lista in self.expertos_nuevos.items():
            for idx, (g, u, dn, r) in enumerate(lista):
                d[f"ex_g:{c}:{idx}"] = np.ascontiguousarray(g, np.float32)
                d[f"ex_u:{c}:{idx}"] = np.ascontiguousarray(u, np.float32)
                d[f"ex_d:{c}:{idx}"] = np.ascontiguousarray(dn, np.float32)
                d[f"ex_r:{c}:{idx}"] = np.ascontiguousarray(r, np.float32)
        for c, mapa in self.expertos_slots.items():
            for s, (g, u, dn) in mapa.items():
                d[f"es_g:{c}:{s}"] = np.ascontiguousarray(g, np.float32)
                d[f"es_u:{c}:{s}"] = np.ascontiguousarray(u, np.float32)
                d[f"es_d:{c}:{s}"] = np.ascontiguousarray(dn, np.float32)
        np.savez(path, **d)

    @classmethod
    def carga(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            fmt = meta.get("formato")
            if fmt == FORMATO_EDICION:
                p = cls(meta={k: v for k, v in meta.items() if k != "formato"})
                for k in z.files:
                    if k.startswith("a:"):
                        n = k[2:]
                        p.añade_rango(n, z[k], z["bt:" + n])
                return p
            if fmt != FORMATO:
                raise ValueError(f"{path}: formato {fmt}, se espera {FORMATO} o {FORMATO_EDICION}")
            meta_limpio = {k: v for k, v in meta.items() if k != "formato"}
            if "tokens_nuevos" in meta_limpio:
                meta_limpio["tokens_nuevos"] = _tokens_a_json(_tokens_de_json(meta_limpio))
            p = cls(meta=meta_limpio)
            ex_claves = []
            for k in z.files:
                if k.startswith("a:"):
                    n = k[2:]
                    if "bt:" + n not in z.files:
                        raise ValueError(f"{path}: falta bt:{n}")
                    p.añade_rango(n, z[k], z["bt:" + n])
                elif k.startswith("fi:"):
                    n = k[3:]
                    if "fd:" + n not in z.files:
                        raise ValueError(f"{path}: falta fd:{n}")
                    p.añade_filas(n, z[k], z["fd:" + n])
                elif k.startswith("v:"):
                    p.añade_vector(k[2:], z[k])
                elif k.startswith("cm_g:"):
                    c = int(k[5:])
                    p.añade_canales(c, z[k], z[f"cm_u:{c}"], z[f"cm_d:{c}"])
                elif k.startswith("ex_g:"):
                    _, c_s, idx_s = k.split(":")
                    ex_claves.append((int(c_s), int(idx_s)))
                elif k.startswith("es_g:"):
                    _, c_s, s_s = k.split(":")
                    c_i, s_i = int(c_s), int(s_s)
                    p.añade_experto_slot(c_i, s_i, z[k], z[f"es_u:{c_i}:{s_i}"], z[f"es_d:{c_i}:{s_i}"])
            for c, idx in sorted(ex_claves):
                p.añade_experto(c, z[f"ex_g:{c}:{idx}"], z[f"ex_u:{c}:{idx}"],
                                z[f"ex_d:{c}:{idx}"], z[f"ex_r:{c}:{idx}"])
            return p

    def resumen(self):
        lineas = []
        for n, t in sorted(self.exacto.items()):
            lineas.append(f"exacto {n}: {t['cambian']} valores {t['tipo']}, {t['correcciones']} correcciones, "
                          f"sha256 {t['sha256_editado'][:12]}…")
        if "etiquetas" in self.meta:
            ea, ec = self.meta["etiquetas"]
            lineas.append(f"etiquetas: {ea!r} / {ec!r}")
        tn = _tokens_de_json(self.meta)
        if tn:
            lineas.append("tokens nuevos: " + ", ".join(f"{tid}={txt!r}" for tid, txt in sorted(tn.items())))
        for n, (a, bt) in sorted(self.tensores.items()):
            cols = int((np.abs(bt).sum(0) > 0).sum())
            with np.errstate(all="ignore"):
                norma = float(np.linalg.norm(a.astype(np.float64) @ bt.astype(np.float64)))
            lineas.append(f"rango {n}: {a.shape[0]}×{bt.shape[1]}, r={a.shape[1]}, {cols} cols, ‖ΔW‖ {norma:.4g}")
        for n, (idx, d) in sorted(self.filas.items()):
            norma = float(np.linalg.norm(d.astype(np.float64)))
            lineas.append(f"filas {n}: {len(idx)} filas ({list(int(i) for i in idx[:6])}{'…' if len(idx) > 6 else ''}), "
                          f"‖ΔW‖ {norma:.4g}")
        for n, v in sorted(self.vectores.items()):
            norma = float(np.linalg.norm(v.astype(np.float64)))
            lineas.append(f"vector {n}: forma {tuple(v.shape)}, ‖Δv‖ {norma:.4g}")
        for c, (g, _, _) in sorted(self.canales_mlp.items()):
            lineas.append(f"canales MLP capa {c}: +{g.shape[0]} canales (dim {g.shape[1]})")
        for c, lista in sorted(self.expertos_nuevos.items()):
            anchos = [g.shape[0] for g, _, _, _ in lista]
            lineas.append(f"expertos capa {c}: +{len(lista)} (anchos {anchos})")
        for c, mapa in sorted(self.expertos_slots.items()):
            lineas.append(f"slots capa {c}: {sorted(mapa)}")
        acts = self.meta.get("activaciones", {})
        if acts:
            lineas.append("activaciones: " + ", ".join(f"{k}:{v}" for k, v in sorted(acts.items())))
        reds = self.meta.get("redirecciones", {})
        if reds:
            lineas.append("redirecciones: " + ", ".join(f"{k}->{v}" for k, v in sorted(reds.items())))
        return "\n".join(lineas) if lineas else "(parche vacío)"


def combina_parches(parches):
    """Carga y combina una lista de rutas o instancias de `Parche` / `Edicion`."""
    items = [parches] if isinstance(parches, (str, os.PathLike, Parche, Edicion)) else list(parches)
    if not items:
        return Parche()
    total = None
    for item in items:
        if isinstance(item, (str, os.PathLike)):
            p = Parche.carga(item)
        elif isinstance(item, Edicion):
            p = Parche.desde_edicion(item)
        elif isinstance(item, Parche):
            p = item
        else:
            raise TypeError(f"tipo de parche no admitido: {type(item).__name__}")
        total = p if total is None else total.combina(p)
    return total


# --- Lectura selectiva del modelo y metadatos ----------------------------------------------

def huella_modelo(directorio):
    """Huella SHA-256 determinista del directorio del modelo."""
    d = Path(directorio)
    h = hashlib.sha256()
    for nombre in ("config.json", "manifiesto.json"):
        p = d / nombre
        if p.exists():
            h.update(nombre.encode())
            h.update(p.read_bytes())
    if not (d / "manifiesto.json").exists():
        for p in sorted(d.glob("*.npy")):
            arr = np.load(p, mmap_mode="r")
            h.update(f"{p.name}:{arr.shape}:{arr.dtype}".encode())
    return h.hexdigest()


def forma_q4b(directorio, nombre):
    b = os.path.join(directorio, nombre)
    qs = np.load(b + ".qs.npy", mmap_mode="r")
    return qs.shape[0], qs.shape[1] * 2


def filas_q4b(directorio, nombre, indices):
    """Descuantiza únicamente las filas solicitadas usando mmap."""
    b = os.path.join(directorio, nombre)
    qs = np.load(b + ".qs.npy", mmap_mode="r")
    sc = np.load(b + ".sc.npy", mmap_mode="r")
    zp = np.load(b + ".zp.npy", mmap_mode="r")
    n = qs.shape[0]
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError(f"{nombre}: se esperan índices 1D")
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError(f"{nombre}: fila fuera de rango 0..{n - 1}")
    return dequant_q4b(Q4B(qs=qs, sc=sc, zp=zp), idx)


def mapa_vectores_qwen35(m):
    """{nombre: (contenedor, clave_o_attr)} de los pesos densos editables de Qwen3.5."""
    r = {f"layers.{m.nl}.final_norm_layernorm.weight": (m, "norm"), "norm": (m, "norm")}
    for i, L in enumerate(m.capas):
        p = f"layers.{i}."
        r[p + "input_layernorm.weight"] = (L, "n1")
        r[p + "post_attention_layernorm.weight"] = (L, "n2")
        if "out" in L:
            r[p + "gdn.A_neg_exp"] = (L, "A")
            r[p + "gdn.dt_bias"] = (L, "dt")
            r[p + "gdn.norm.weight"] = (L, "norm")
            r[p + "gdn.conv1d.weight"] = (L, "conv")
        else:
            r[p + "attn.q_norm.layernorm.weight"] = (L, "qn")
            r[p + "attn.k_norm.layernorm.weight"] = (L, "kn")
    return r


def lee_vocabulario(directorio):
    """Lee `tokenizer.json` y devuelve `(token_a_id, id_a_token, max_id)`."""
    p = Path(directorio) / "tokenizer.json"
    datos = json.loads(p.read_text(encoding="utf-8"))
    token_a_id = {}
    id_a_token = {}
    for tok, tid in datos.get("model", {}).get("vocab", {}).items():
        tid = int(tid)
        token_a_id[tok] = tid
        id_a_token[tid] = tok
    for ent in datos.get("added_tokens", ()):
        tid = int(ent["id"])
        tok = ent["content"]
        token_a_id[tok] = tid
        id_a_token[tid] = tok
    max_id = max(id_a_token) if id_a_token else -1
    return token_a_id, id_a_token, max_id


def huecos_libres(directorio, vocab_rows):
    """IDs libres por encima de `max_id` en el padding de las tablas de vocabulario."""
    _, _, max_id = lee_vocabulario(directorio)
    return list(range(max_id + 1, int(vocab_rows)))


def etiquetas_de(parche=None, directorio=None):
    """Devuelve `(abrir, cerrar)` desde el parche, `<directorio>/parche.json` o el defecto."""
    if parche is not None and parche.meta.get("etiquetas"):
        ea, ec = parche.meta["etiquetas"]
        return str(ea), str(ec)
    if directorio is not None:
        p = Path(directorio) / "parche.json"
        if p.exists():
            info = json.loads(p.read_text(encoding="utf-8"))
            if info.get("etiquetas"):
                ea, ec = info["etiquetas"]
                return str(ea), str(ec)
    return ETIQUETAS_BASE


# --- Tokenizador y chat_template -----------------------------------------------------------

def parchea_tokenizer_json(datos, tokens_nuevos):
    """Añade o actualiza entradas en `added_tokens` sin conflictos de ID ni de texto."""
    tn = _valida_tokens_nuevos(tokens_nuevos)
    out = json.loads(json.dumps(datos))
    vocab = out.get("model", {}).get("vocab", {})
    added = list(out.get("added_tokens", []))
    por_id = {int(e["id"]): e for e in added}
    por_txt = {e["content"]: e for e in added}
    for tid, txt in sorted(tn.items()):
        if txt in vocab and int(vocab[txt]) != tid:
            raise ValueError(f"el token {txt!r} ya existe en vocab con ID {vocab[txt]} (pedido {tid})")
        if tid in por_id and por_id[tid]["content"] != txt:
            raise ValueError(f"el ID {tid} ya pertenece a {por_id[tid]['content']!r}")
        if txt in por_txt and int(por_txt[txt]["id"]) != tid:
            raise ValueError(f"el token {txt!r} ya pertenece a added_tokens con ID {por_txt[txt]['id']}")
        if tid not in por_id:
            ent = {"id": tid, "content": txt, "single_word": False, "lstrip": False,
                   "rstrip": False, "normalized": False, "special": False}
            added.append(ent)
            por_id[tid] = ent
            por_txt[txt] = ent
    out["added_tokens"] = sorted(added, key=lambda e: int(e["id"]))
    return out


def parchea_chat_template(texto, origen_abrir, origen_cerrar, abrir, cerrar):
    """Sustituye ambas etiquetas en una sola pasada para evitar solapamientos."""
    mapa = {}
    if origen_abrir != abrir:
        mapa[origen_abrir] = abrir
    if origen_cerrar != cerrar:
        mapa[origen_cerrar] = cerrar
    if not mapa:
        return texto
    patron = re.compile("|".join(re.escape(k) for k in sorted(mapa, key=len, reverse=True)))
    return patron.sub(lambda m: mapa[m.group(0)], texto)


def parchea_tokenizer_config(datos, tokens_nuevos, etiquetas=None, origen_etiquetas=ETIQUETAS_BASE):
    """Actualiza `added_tokens_decoder` y el `chat_template` incrustado si existen."""
    tn = _valida_tokens_nuevos(tokens_nuevos)
    out = json.loads(json.dumps(datos))
    if tn and "added_tokens_decoder" in out and isinstance(out["added_tokens_decoder"], dict):
        dec = out["added_tokens_decoder"]
        for tid, txt in sorted(tn.items()):
            dec[str(tid)] = {"content": txt, "lstrip": False, "normalized": False,
                             "rstrip": False, "single_word": False, "special": False}
    if etiquetas and isinstance(out.get("chat_template"), str):
        oa, oc = origen_etiquetas
        ea, ec = etiquetas
        out["chat_template"] = parchea_chat_template(out["chat_template"], oa, oc, ea, ec)
    return out


def escribe_tokenizador(origen_dir, destino_dir, tokens_nuevos=None, etiquetas=None, origen_etiquetas=ETIQUETAS_BASE):
    """Copia y parchea los archivos del tokenizador de `origen_dir` a `destino_dir`."""
    src, dst = Path(origen_dir), Path(destino_dir)
    dst.mkdir(parents=True, exist_ok=True)
    tn = _valida_tokens_nuevos(tokens_nuevos)
    tj = src / "tokenizer.json"
    if tj.exists():
        datos = json.loads(tj.read_text(encoding="utf-8"))
        if tn:
            datos = parchea_tokenizer_json(datos, tn)
        (dst / "tokenizer.json").write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    tc = src / "tokenizer_config.json"
    if tc.exists():
        datos = json.loads(tc.read_text(encoding="utf-8"))
        datos = parchea_tokenizer_config(datos, tn, etiquetas=etiquetas, origen_etiquetas=origen_etiquetas)
        (dst / "tokenizer_config.json").write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    ct = src / "chat_template.jinja"
    if ct.exists():
        texto = ct.read_text(encoding="utf-8")
        if etiquetas:
            texto = parchea_chat_template(texto, origen_etiquetas[0], origen_etiquetas[1],
                                          etiquetas[0], etiquetas[1])
        (dst / "chat_template.jinja").write_text(texto, encoding="utf-8")


def carga_tokenizador(directorio, parche=None):
    """Carga `AutoTokenizer` aplicando `tokens_nuevos` y `etiquetas` si el parche los trae."""
    from transformers import AutoTokenizer
    if parche is None:
        return AutoTokenizer.from_pretrained(directorio, local_files_only=True)
    tn = _tokens_de_json(parche.meta)
    etiquetas = parche.meta.get("etiquetas")
    origen_et = tuple(parche.meta.get("origen_etiquetas", ETIQUETAS_BASE))
    if not tn and not etiquetas:
        return AutoTokenizer.from_pretrained(directorio, local_files_only=True)
    with tempfile.TemporaryDirectory() as tmp:
        escribe_tokenizador(directorio, tmp, tokens_nuevos=tn, etiquetas=etiquetas, origen_etiquetas=origen_et)
        return AutoTokenizer.from_pretrained(tmp, local_files_only=True)


# --- Mapas de arquitectura y aplicación en tiempo de ejecución -----------------------------

def mapa_mini_moe(m):
    """{nombre: (matriz, primera_fila, filas)} para matrices lineales Q4F de `MiniMoE`."""
    r = {"lm_head": (m.lm_head, 0, m.lm_head.shape[0])}
    for i, L in enumerate(m.capas):
        p = f"layers.{i}."
        r[p + "qkv"] = (L["qkv"], 0, L["qkv"].shape[0])
        r[p + "o"] = (L["o"], 0, L["o"].shape[0])
    return r


def mapa_vectores_mini_moe(m):
    """{nombre: (contenedor, clave_o_attr)} para pesos densos f32/bf16 de `MiniMoE`."""
    r = {"final_norm": (m, "final_norm"), "final_norm.f32": (m, "final_norm"), "norm": (m, "final_norm")}
    for i, L in enumerate(m.capas):
        p = f"layers.{i}."
        r[p + "n1"] = (L, "n1")
        r[p + "n2"] = (L, "n2")
        r[p + "router"] = (L, "router")
    return r


def _detecta_arquitectura(m):
    if hasattr(m, "tipos") and hasattr(m, "norm"):
        return "qwen35"
    if hasattr(m, "ne") and hasattr(m, "fe") and hasattr(m, "final_norm"):
        return "mini_moe"
    if hasattr(m, "ne") and hasattr(m, "fe") and hasattr(m, "mezcla"):
        return "qwen4"
    raise TypeError(f"arquitectura de ejecutor no soportada por Parche: {type(m).__name__}")


class GanchosParche:
    """Aplica un `Parche` universal sobre `Qwen35`, `MiniMoE` o `Qwen4`."""

    def __init__(self, m, parche, lib=None, observa_expertos=None):
        self.m = m
        self.parche = parche
        self.arq = _detecta_arquitectura(m)
        if self.arq == "qwen35":
            # Ampliar MLP antes de leer el mapa de formas de Qwen3.5.
            if parche.canales_mlp:
                from intervencion import amplia
                for c, (g, u, d) in sorted(parche.canales_mlp.items()):
                    amplia(m, (c, g, u, d))
            if parche.expertos_nuevos or parche.expertos_slots or parche.meta.get("activaciones") or parche.meta.get("redirecciones"):
                raise ValueError("Qwen3.5 no tiene expertos MoE")
            self.mapa = mapa_qwen35(m)
            self.mapa_vec = mapa_vectores_qwen35(m)
        elif self.arq == "mini_moe":
            if parche.canales_mlp:
                raise ValueError("MiniMoE usa expertos_nuevos, no canales_mlp")
            self.mapa = mapa_mini_moe(m)
            self.mapa_vec = mapa_vectores_mini_moe(m)
        else:  # qwen4
            if parche.tensores or parche.filas or parche.vectores or parche.canales_mlp:
                raise ValueError("en Qwen4 el parche admite expertos_nuevos, activaciones y redirecciones")
            self.mapa = {}
            self.mapa_vec = {}
        self.nuc = Nucleos(lib) if parche.tensores else None
        self.por_matriz_rango = {}
        self.por_matriz_filas = {}
        self.embed_filas = None
        self._respaldo_vec = []
        self._previa_lin = None
        self._previa_emb = None
        self._previa_moe = None
        self._tuvo_moe = False
        self._base_lin = None
        self._base_emb = None
        self._observa_expertos = observa_expertos
        self._instalado = False
        self._instala()

    def _instala(self):
        p = self.parche
        # Validar todo antes de mutar el modelo.
        rango_items = []
        for n, (a, bt) in p.tensores.items():
            if n not in self.mapa:
                raise KeyError(f"{n}: el ejecutor {self.arq} no tiene esa matriz")
            mat, off, filas = self.mapa[n]
            if a.shape[0] != filas or bt.shape[1] != mat.shape[1]:
                raise ValueError(f"{n}: rango bajo {a.shape[0]}×{bt.shape[1]} frente a matriz {filas}×{mat.shape[1]}")
            rango_items.append((mat, off, filas, a, bt))

        filas_items = []
        embed_item = None
        for n, (idx, d) in p.filas.items():
            if n == "embed_tokens":
                rows, cols = self.m.embed.shape
                if d.shape[1] != cols:
                    raise ValueError(f"embed_tokens: delta con {d.shape[1]} columnas frente a {cols}")
                if idx.size and int(idx.max()) >= rows:
                    raise IndexError(f"embed_tokens: fila {int(idx.max())} fuera de 0..{rows - 1}")
                embed_item = (idx, d)
                continue
            if n not in self.mapa:
                raise KeyError(f"{n}: el ejecutor {self.arq} no tiene esa matriz")
            mat, off, filas = self.mapa[n]
            if d.shape[1] != mat.shape[1]:
                raise ValueError(f"{n}: delta por filas con {d.shape[1]} columnas frente a {mat.shape[1]}")
            if idx.size and int(idx.max()) >= filas:
                raise IndexError(f"{n}: fila {int(idx.max())} fuera de 0..{filas - 1}")
            filas_items.append((mat, off, idx, d))

        vec_items = []
        for n, dv in p.vectores.items():
            if n not in self.mapa_vec:
                raise KeyError(f"{n}: el ejecutor {self.arq} no tiene ese vector")
            cont, clave = self.mapa_vec[n]
            orig = cont[clave] if isinstance(cont, dict) else getattr(cont, clave)
            if orig.shape != dv.shape:
                raise ValueError(f"{n}: vector {dv.shape} frente a {orig.shape}")
            vec_items.append((cont, clave, orig, dv))

        # Instalar matrices, embeddings y vectores.
        for mat, off, filas, a, bt in rango_items:
            self.por_matriz_rango.setdefault(id(mat), []).append((off, filas, a, bt))
        for mat, off, idx, d in filas_items:
            self.por_matriz_filas.setdefault(id(mat), []).append((off, idx, d))

        if self.por_matriz_rango or self.por_matriz_filas:
            self._previa_lin = self.m.__dict__.get("lin")
            self._base_lin = self.m.lin
            self.m.lin = self._lin

        if embed_item is not None:
            idx, d = embed_item
            self.embed_filas = {int(i): d[pos] for pos, i in enumerate(idx)}
            self._previa_emb = self.m.__dict__.get("embebe")
            self._base_emb = self.m.embebe
            self.m.embebe = self._embebe

        for cont, clave, orig, dv in vec_items:
            self._respaldo_vec.append((cont, clave, orig))
            if orig.dtype == np.uint16:
                suma = bf16_to_f32(orig).astype(np.float64) + dv.astype(np.float64)
                if not np.isfinite(suma).all():
                    self.quita()
                    raise ValueError(f"vector {clave}: resultado no finito tras aplicar el parche")
                nuevo = np.ascontiguousarray(f32_to_bf16(suma.astype(np.float32)))
            else:
                nuevo = np.ascontiguousarray((orig.astype(np.float64) + dv.astype(np.float64)).astype(np.float32))
                if not np.isfinite(nuevo).all():
                    self.quita()
                    raise ValueError(f"vector {clave}: resultado no finito tras aplicar el parche")
            if isinstance(cont, dict):
                cont[clave] = nuevo
            else:
                setattr(cont, clave, nuevo)

        # Instalar expertos, slots virtuales, activaciones y redirecciones en MoE.
        acts = p.meta.get("activaciones", {})
        reds = p.meta.get("redirecciones", {})
        if self.arq == "mini_moe" and p.expertos_slots:
            from mini_moe import _sigmoid, _silu
            self._tuvo_moe = "moe" in self.m.__dict__
            self._previa_moe = self.m.__dict__.get("moe")
            slots_map = p.expertos_slots
            acts_map = {(int(k.split(":")[0]), int(k.split(":")[1])): v for k, v in acts.items()}
            reds_map = {(int(k.split(":")[0]), int(k.split(":")[1])): int(v) for k, v in reds.items()}
            act_fns = {"silu": _silu, "relu": lambda t: np.maximum(t, 0).astype(np.float32), "tanh": lambda t: np.tanh(t).astype(np.float32)}
            obs_fn = self._observa_expertos
            m_ref = self.m

            en_sep_modo = bool(getattr(m_ref, "enrutado_en_sep", False))

            def moe_slots(i, x):
                L, g = m_ref.capas[i], m_ref.g
                r = g.linear_bf16(x, L["router"])
                lg, sg = r[:m_ref.num_slots], r[m_ref.num_slots]
                if en_sep_modo:
                    if m_ref.slot_fijo is None:
                        if not (getattr(m_ref, "_en_sep", False) and i == m_ref.nl - 1):
                            sgu = g.linear_q4f(x, L["sgu"])
                            hs = np.ascontiguousarray(_silu(sgu[:m_ref.fe]) * sgu[m_ref.fe:], np.float32)
                            return _sigmoid(sg) * g.linear_q4f(hs, L["sdn"])
                        pr = np.exp(lg - lg.max())
                        pr /= pr.sum()
                        s_pick = int(np.argmax(pr))
                        m_ref.slot_fijo = s_pick
                        sel = np.array([s_pick], dtype=np.int64)
                        w = np.array([1.0], dtype=np.float32)
                        prob_top = float(pr[s_pick])
                    else:
                        s_pick = int(m_ref.slot_fijo)
                        sel = np.array([s_pick], dtype=np.int64)
                        w = np.array([1.0], dtype=np.float32)
                        prob_top = 1.0
                else:
                    pr = np.exp(lg - lg.max())
                    pr /= pr.sum()
                    sel = np.argsort(-pr, kind="stable")[:m_ref.topk]
                    w = (pr[sel] / pr[sel].sum()).astype(np.float32)
                    prob_top = float(pr[sel[0]])
                dest = np.array([reds_map.get((i, int(s)), int(s)) for s in sel], dtype=np.int64)
                if obs_fn is not None:
                    obs_fn(i, sel.copy(), dest.copy(), w.copy())
                out = np.zeros(m_ref.dim, dtype=np.float32)
                for j, s_id in enumerate(dest):
                    si = int(s_id)
                    if si in m_ref.slot_a_fisico:
                        phys = np.array([m_ref.slot_a_fisico[si]], dtype=np.uint32)
                        gu = g.linear_q4f_sel(x, L["gu"], phys, 2 * m_ref.fe)
                        act_fn = act_fns.get(acts_map.get((i, si), "silu"), _silu)
                        h = np.ascontiguousarray(act_fn(gu[0, :m_ref.fe]) * gu[0, m_ref.fe:], np.float32)
                        dn = g.linear_q4f_sel(h, L["dn"], phys, m_ref.dim)
                        out += w[j] * dn[0]
                    elif i in slots_map and si in slots_map[i]:
                        gate_w, up_w, down_w = slots_map[i][si]
                        act_fn = act_fns.get(acts_map.get((i, si), "silu"), _silu)
                        with np.errstate(all="ignore"):
                            h = act_fn(gate_w @ x) * (up_w @ x)
                            out += w[j] * (down_w @ h)
                    else:
                        m_ref.faltantes.append((i, si))
                if getattr(m_ref, "registrar_rutado", False):
                    s0 = int(dest[0])
                    falta = (s0 not in m_ref.slot_a_fisico) and not (i in slots_map and s0 in slots_map[i])
                    m_ref.ultimo_rutado.append((i, s0, falta, prob_top))
                sgu = g.linear_q4f(x, L["sgu"])
                hs = np.ascontiguousarray(_silu(sgu[:m_ref.fe]) * sgu[m_ref.fe:], np.float32)
                return out + _sigmoid(sg) * g.linear_q4f(hs, L["sdn"])

            self.m.moe = moe_slots
        elif self.arq in ("mini_moe", "qwen4") and (p.expertos_nuevos or acts or reds or self._observa_expertos):
            from intervencion import expertos
            tuplas = [(c, g, u, d, r) for c, lista in sorted(p.expertos_nuevos.items())
                      for g, u, d, r in lista]
            cambios = [f"{k}:{v}" for k, v in sorted(acts.items())]
            destinos = [f"{k}:{v}" for k, v in sorted(reds.items())]
            self._tuvo_moe = "moe" in self.m.__dict__
            self._previa_moe = self.m.__dict__.get("moe")
            expertos(self.m, archivos=tuplas, cambios=cambios, destinos=destinos, observa=self._observa_expertos)
        self._instalado = True

    def quita(self):
        if self._tuvo_moe:
            self.m.moe = self._previa_moe
            self._tuvo_moe = False
        elif "moe" in self.m.__dict__ and self.arq in ("mini_moe", "qwen4"):
            self.m.__dict__.pop("moe", None)
        for cont, clave, orig in reversed(self._respaldo_vec):
            if isinstance(cont, dict):
                cont[clave] = orig
            else:
                setattr(cont, clave, orig)
        self._respaldo_vec.clear()
        if self._base_lin is not None:
            if self._previa_lin is None:
                self.m.__dict__.pop("lin", None)
            else:
                self.m.lin = self._previa_lin
            self._base_lin = None
        if self._base_emb is not None:
            if self._previa_emb is None:
                self.m.__dict__.pop("embebe", None)
            else:
                self.m.embebe = self._previa_emb
            self._base_emb = None
        self.por_matriz_rango.clear()
        self.por_matriz_filas.clear()
        self.embed_filas = None
        self._instalado = False

    def _lin(self, x, mat):
        y = self._base_lin(x, mat)
        rng_ed = self.por_matriz_rango.get(id(mat))
        fil_ed = self.por_matriz_filas.get(id(mat))
        if not rng_ed and not fil_ed:
            return y
        es_2d = x.ndim == 2
        x32 = np.ascontiguousarray(x, np.float32)
        if rng_ed:
            for off, filas, a, bt in rng_ed:
                if es_2d:
                    y[:, off:off + filas] = self.nuc.aplica(
                        np.ascontiguousarray(y[:, off:off + filas], np.float32), x32, a, bt)
                else:
                    y[off:off + filas] = self.nuc.aplica(
                        np.ascontiguousarray(y[off:off + filas], np.float32), x32, a, bt)
        if fil_ed:
            for off, idx, d in fil_ed:
                cols = off + idx
                if es_2d:
                    for t in range(x32.shape[0]):
                        y[t, cols] = _suma_f32(y[t, cols], _dot_filas(x32[t], d))
                else:
                    y[cols] = _suma_f32(y[cols], _dot_filas(x32, d))
        return y

    def _embebe(self, tokens):
        e = self._base_emb(tokens)
        if not self.embed_filas:
            return e
        out = e.copy()
        for pos, tid in enumerate(tokens):
            d = self.embed_filas.get(int(tid))
            if d is not None:
                out[pos] = _suma_f32(out[pos], d)
        return out


def aplica_parche(m, parches, lib=None, observa_expertos=None):
    """Combina y aplica uno o varios parches sobre `Qwen35`, `MiniMoE` o `Qwen4`."""
    total = combina_parches(parches)
    if total.tensores and lib is None:
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib = f"build/libllm_edicion{ext}"
    return GanchosParche(m, total, lib=lib, observa_expertos=observa_expertos)


# --- Constructores de parches para etiquetas <think> ---------------------------------------

def _resuelve_id(token_a_id, texto=None, explicit_id=None, descripcion="etiqueta"):
    if explicit_id is not None:
        return int(explicit_id)
    if texto is None:
        raise ValueError(f"falta {descripcion} o su ID")
    if texto not in token_a_id:
        raise ValueError(f"{descripcion} {texto!r} no está en tokenizer.json")
    return int(token_a_id[texto])


def parche_etiquetas(directorio, abrir=None, cerrar=None, id_abrir=None, id_cerrar=None,
                     modo="intercambiar", origen_abrir="<think>", origen_cerrar="</think>",
                     incluir_embed=True, incluir_lm_head=True, escala_origen=0.0,
                     descripcion=None):
    """Reasigna o intercambia las etiquetas de pensamiento mediante `embed_tokens` y `lm_head`."""
    if modo not in ("intercambiar", "copiar"):
        raise ValueError(f"modo desconocido: {modo!r} (usa 'intercambiar' o 'copiar')")
    if not incluir_embed and not incluir_lm_head:
        raise ValueError("hay que modificar embed_tokens, lm_head o ambas")
    token_a_id, id_a_token, _ = lee_vocabulario(directorio)
    src_open = _resuelve_id(token_a_id, origen_abrir, None, "etiqueta origen de apertura")
    src_close = _resuelve_id(token_a_id, origen_cerrar, None, "etiqueta origen de cierre")
    if src_open == src_close:
        raise ValueError("las etiquetas de apertura y cierre de origen coinciden")
    if abrir is None:
        abrir = origen_abrir
    if cerrar is None:
        cerrar = origen_cerrar
    if abrir == cerrar:
        raise ValueError("las etiquetas de apertura y cierre de destino coinciden")

    vocab_rows = forma_q4b(directorio, "lm_head")[0]
    if incluir_embed and forma_q4b(directorio, "embed_tokens")[0] != vocab_rows:
        raise ValueError("embed_tokens y lm_head tienen distinto número de filas")
    libres = iter(huecos_libres(directorio, vocab_rows))
    tokens_nuevos = {}
    ocupados = set()

    def asigna(texto, explicito, src_id, origen_txt):
        nonlocal ocupados
        if explicito is not None:
            tid = int(explicito)
            if not 0 <= tid < vocab_rows:
                raise IndexError(f"ID {tid} fuera de 0..{vocab_rows - 1}")
            if texto != id_a_token.get(tid):
                tokens_nuevos[tid] = texto
        elif texto == origen_txt:
            tid = src_id
        elif texto in token_a_id:
            tid = int(token_a_id[texto])
        else:
            while True:
                try:
                    cand = next(libres)
                except StopIteration:
                    raise ValueError(f"no quedan huecos libres en el vocabulario para {texto!r}") from None
                if cand not in ocupados:
                    tid = cand
                    break
            tokens_nuevos[tid] = texto
        if tid in ocupados:
            raise ValueError(f"apertura y cierre comparten el mismo ID {tid}")
        ocupados.add(tid)
        return tid

    dst_open = asigna(abrir, id_abrir, src_open, origen_abrir)
    dst_close = asigna(cerrar, id_cerrar, src_close, origen_cerrar)

    meta = {
        "origen": "etiquetas",
        "modo": modo,
        "modelo": huella_modelo(directorio),
        "origen_etiquetas": [origen_abrir, origen_cerrar],
        "etiquetas": [abrir, cerrar],
        "ids": {"origen_abrir": src_open, "origen_cerrar": src_close,
                "destino_abrir": dst_open, "destino_cerrar": dst_close},
    }
    if tokens_nuevos:
        meta["tokens_nuevos"] = _tokens_a_json(tokens_nuevos)
    if descripcion:
        meta["descripcion"] = descripcion

    p = Parche(meta=meta)
    pares = [(src_open, dst_open), (src_close, dst_close)]
    ids_leer = sorted({i for par in pares for i in par})
    pos = {i: k for k, i in enumerate(ids_leer)}

    def construye_deltas(nombre, es_lm_head):
        w = filas_q4b(directorio, nombre, ids_leer).astype(np.float64)
        idx_out, del_out = [], []
        for src, dst in pares:
            if src == dst:
                continue
            ws, wd = w[pos[src]], w[pos[dst]]
            idx_out.append(dst)
            del_out.append(ws - wd)
            if modo == "intercambiar":
                idx_out.append(src)
                del_out.append(wd - ws)
            elif es_lm_head:
                idx_out.append(src)
                del_out.append((float(escala_origen) - 1.0) * ws)
        if idx_out:
            p.añade_filas(nombre, np.array(idx_out, np.int64), np.stack(del_out).astype(np.float32))

    if incluir_lm_head:
        construye_deltas("lm_head", True)
    if incluir_embed:
        construye_deltas("embed_tokens", False)
    return p


def _nombre_final_norm(directorio):
    d = Path(directorio)
    cands = sorted(d.glob("model.layers.*.final_norm_layernorm.weight.npy"))
    if not cands:
        raise FileNotFoundError(f"no se encontró final_norm_layernorm.weight.npy en {directorio}")
    return cands[0]


def parche_control_pensamiento(directorio, escala_abrir=None, escala_cerrar=None,
                               sesgo_abrir=None, sesgo_cerrar=None,
                               dir_abrir=None, dir_cerrar=None,
                               etiqueta_abrir="<think>", etiqueta_cerrar="</think>",
                               id_abrir=None, id_cerrar=None, descripcion=None):
    """Ajusta los logits de apertura/cierre de pensamiento editando las filas de `lm_head`."""
    if all(v is None for v in (escala_abrir, escala_cerrar, sesgo_abrir, sesgo_cerrar)):
        raise ValueError("indica al menos una escala o sesgo para abrir o cerrar")
    token_a_id, _, _ = lee_vocabulario(directorio)
    tids = {}
    if escala_abrir is not None or sesgo_abrir is not None:
        tids["abrir"] = _resuelve_id(token_a_id, etiqueta_abrir, id_abrir, "etiqueta de apertura")
    if escala_cerrar is not None or sesgo_cerrar is not None:
        tids["cerrar"] = _resuelve_id(token_a_id, etiqueta_cerrar, id_cerrar, "etiqueta de cierre")

    ids_leer = sorted(set(tids.values()))
    w = filas_q4b(directorio, "lm_head", ids_leer).astype(np.float64)
    pos = {tid: k for k, tid in enumerate(ids_leer)}
    norm_vec = None

    def vec_sesgo(personal):
        nonlocal norm_vec
        if personal is not None:
            return unidad(personal)
        if norm_vec is None:
            norm_vec = np.load(_nombre_final_norm(directorio)).astype(np.float64)
        return unidad(norm_vec)

    meta = {"origen": "control_pensamiento", "modelo": huella_modelo(directorio), "ids": tids}
    if descripcion:
        meta["descripcion"] = descripcion
    p = Parche(meta=meta)
    for lado, esc, ses, direc in (("abrir", escala_abrir, sesgo_abrir, dir_abrir),
                                  ("cerrar", escala_cerrar, sesgo_cerrar, dir_cerrar)):
        if lado not in tids:
            continue
        tid = tids[lado]
        delta = np.zeros(w.shape[1], dtype=np.float64)
        if esc is not None:
            e = float(esc)
            if not np.isfinite(e):
                raise ValueError(f"escala_{lado} no finita: {esc}")
            delta += (e - 1.0) * w[pos[tid]]
        if ses is not None:
            s = float(ses)
            if not np.isfinite(s):
                raise ValueError(f"sesgo_{lado} no finito: {ses}")
            delta += s * vec_sesgo(direc)
        if np.any(delta != 0):
            p.añade_filas("lm_head", [tid], delta.astype(np.float32))
    return p


def captura_entrada_lm_head(m, secuencias, posiciones=None, capas=None):
    """Captura `(x_final, logits)` en la entrada de `lm_head` y opcionalmente `down_proj`."""
    if not secuencias:
        raise ValueError("se necesita al menos una secuencia")
    if posiciones is None:
        posiciones = [-1] * len(secuencias)
    if len(posiciones) != len(secuencias):
        raise ValueError("posiciones y secuencias deben tener la misma longitud")
    capas = list(capas or ())
    por_down = {id(m.capas[i]["down"]): i for i in capas}
    lm_id = id(m.lm_head)
    previa = m.__dict__.get("lin")
    base = m.lin
    actual_x = None
    actual_z = None
    actual_down = {}

    def lin(x, w):
        nonlocal actual_x, actual_z
        y = base(x, w)
        if id(w) == lm_id:
            actual_x = np.asarray(x, np.float32).copy()
            actual_z = np.asarray(y, np.float32).copy()
        elif id(w) in por_down:
            actual_down[por_down[id(w)]] = np.asarray(x, np.float32).copy()
        return y

    xs, zs = [], []
    downs = {i: [] for i in capas}
    m.lin = lin
    try:
        for seq, pos in zip(secuencias, posiciones):
            ids = [int(t) for t in seq]
            if not ids:
                raise ValueError("secuencia vacía")
            target = pos % len(ids)
            m.reinicia()
            actual_x = None
            actual_z = None
            actual_down = {}
            for j, t in enumerate(ids):
                m.paso(t, logits=(j == target))
            if actual_x is None or actual_z is None:
                raise RuntimeError("no se capturó la entrada de lm_head")
            xs.append(actual_x)
            zs.append(actual_z)
            for i in capas:
                downs[i].append(actual_down[i])
    finally:
        if previa is None:
            m.__dict__.pop("lin", None)
        else:
            m.lin = previa
        m.reinicia()
    return np.stack(xs), np.stack(zs), {i: np.stack(v) for i, v in downs.items()}


def parche_cierre_activaciones(m, directorio, secuencias_cerrar, secuencias_seguir,
                               etiqueta_cerrar="</think>", id_cerrar=None,
                               metodo="direccion", fuerza=1.0, margen=2.0,
                               penalizacion=1e-2, capas=None, rango=1, descripcion=None):
    """Calibra un parche de cierre sobre `lm_head[tid]` (y opcionalmente `down_proj`)."""
    if metodo not in ("direccion", "ajusta"):
        raise ValueError(f"metodo desconocido: {metodo!r} (usa 'direccion' o 'ajusta')")
    if not secuencias_cerrar or not secuencias_seguir:
        raise ValueError("se necesitan ejemplos para cerrar y para seguir")
    token_a_id, _, _ = lee_vocabulario(directorio)
    tid = _resuelve_id(token_a_id, etiqueta_cerrar, id_cerrar, "etiqueta de cierre")
    capas = list(capas or ())

    xc, zc, dc = captura_entrada_lm_head(m, secuencias_cerrar, capas=capas)
    xs, zs, ds = captura_entrada_lm_head(m, secuencias_seguir, capas=capas)
    u = direccion(xc, xs)
    auc = separacion(xc @ u, xs @ u)

    def max_otro(z):
        otro = z.astype(np.float64).copy()
        otro[:, tid] = -np.inf
        return otro.max(axis=1)

    mc_antes = zc[:, tid].astype(np.float64) - max_otro(zc)
    ms_antes = zs[:, tid].astype(np.float64) - max_otro(zs)

    if metodo == "direccion":
        delta_row = (float(fuerza) * u).astype(np.float32)
    else:
        obj_c = np.maximum(0.0, max_otro(zc) - zc[:, tid].astype(np.float64) + float(margen))
        obj_s = np.minimum(0.0, max_otro(zs) - float(margen) - zs[:, tid].astype(np.float64))
        x_all = np.concatenate([xc, xs], axis=0)
        t_all = np.concatenate([obj_c, obj_s], axis=0)[:, None]
        ed = ajusta("lm_head", x_all, np.zeros_like(t_all), t_all, rango=1, penalizacion=penalizacion)
        a, bt = ed.tensores["lm_head"]
        delta_row = (a[0, 0] * bt[0]).astype(np.float32)

    meta = {"origen": "cierre_activaciones", "metodo": metodo, "modelo": huella_modelo(directorio),
            "etiqueta_cerrar": etiqueta_cerrar, "id_cerrar": tid}
    if descripcion:
        meta["descripcion"] = descripcion
    p = Parche(meta=meta)
    p.añade_filas("lm_head", [tid], delta_row)

    if capas:
        w_row = filas_q4b(directorio, "lm_head", [tid])[0].astype(np.float64)
        eje = unidad(w_row * m.norm.astype(np.float64))
        for i in capas:
            xi = np.concatenate([dc[i], ds[i]], axis=0)
            ti = np.concatenate([np.broadcast_to(eje * float(fuerza), (len(xc), len(eje))),
                                 np.zeros((len(xs), len(eje)))], axis=0)
            r = min(int(rango), xi.shape[1], ti.shape[1])
            ed = ajusta(f"layers.{i}.mlp.down_proj", xi, np.zeros_like(ti), ti,
                        rango=r, penalizacion=penalizacion)
            a, bt = ed.tensores[f"layers.{i}.mlp.down_proj"]
            p.añade_rango(f"layers.{i}.mlp.down_proj", a, bt)

    mc_desp = mc_antes + (xc.astype(np.float64) @ delta_row.astype(np.float64))
    ms_desp = ms_antes + (xs.astype(np.float64) @ delta_row.astype(np.float64))
    informe = {
        "metodo": metodo,
        "id_cerrar": tid,
        "auc": float(auc),
        "norma_delta": float(np.linalg.norm(delta_row.astype(np.float64))),
        "margen_cerrar_antes": float(mc_antes.mean()),
        "margen_cerrar_despues": float(mc_desp.mean()),
        "margen_seguir_antes": float(ms_antes.mean()),
        "margen_seguir_despues": float(ms_desp.mean()),
    }
    return p, informe


# --- Cambiar o añadir razonamiento dentro de <think>...</think> ----------------------------

def _normaliza_ejemplo_think(ej, tok, incluir_cierre=True):
    """Convierte `(pregunta, think)` o dict en `(prompt_ids, think_ids)`."""
    if isinstance(ej, (tuple, list)) and len(ej) == 2:
        pregunta, think_txt = ej
        dict_ej = {"pregunta": pregunta, "think": think_txt}
    elif isinstance(ej, dict):
        dict_ej = ej
    else:
        raise ValueError(f"ejemplo inválido: {ej!r}")
    if "prompt_ids" in dict_ej and "think_ids" in dict_ej:
        p_ids = [int(t) for t in dict_ej["prompt_ids"]]
        t_ids = [int(t) for t in dict_ej["think_ids"]]
    else:
        if tok is None:
            raise ValueError("se necesita un tokenizador para ejemplos de texto")
        pregunta = str(dict_ej["pregunta"])
        think_txt = str(dict_ej["think"])
        raw = tok.apply_chat_template([{"role": "user", "content": pregunta}],
                                      add_generation_prompt=True, enable_thinking=True)
        p_ids = [int(t) for t in (raw["input_ids"] if hasattr(raw, "keys") else raw)]
        t_ids = [int(t) for t in tok.encode(think_txt, add_special_tokens=False)]
        if incluir_cierre:
            fin = tok.convert_tokens_to_ids("</think>")
            if fin is not None and (not t_ids or t_ids[-1] != int(fin)):
                t_ids.append(int(fin))
    if not p_ids or not t_ids:
        raise ValueError("prompt_ids y think_ids no pueden estar vacíos")
    return p_ids, t_ids


def _captura_tramo_think(m, p_ids, t_ids, capas=None, capturar_sal_down=False):
    """Teacher-forcing de `p_ids + t_ids[:-1]`: captura `(x_lm, z_lm)` y `down_proj` en el tramo `<think>`."""
    capas = list(capas or ())
    por_down = {id(m.capas[i]["down"]): i for i in capas}
    lm_id = id(m.lm_head)
    previa = m.__dict__.get("lin")
    base = m.lin
    actual_x = actual_z = None
    actual_down = {}

    def lin(x, w):
        nonlocal actual_x, actual_z
        y = base(x, w)
        if id(w) == lm_id:
            actual_x = np.asarray(x, np.float32).copy()
            actual_z = np.asarray(y, np.float32).copy()
        elif id(w) in por_down:
            idx = por_down[id(w)]
            if capturar_sal_down:
                actual_down[idx] = (np.asarray(x, np.float32).copy(), np.asarray(y, np.float32).copy())
            else:
                actual_down[idx] = np.asarray(x, np.float32).copy()
        return y

    xs, zs = [], []
    downs = {i: [] for i in capas}
    m.lin = lin
    try:
        m.reinicia()
        if getattr(m, "gdn_osir", False) and len(p_ids) > 1:
            m.prefill(p_ids[:-1])
            cola = [p_ids[-1]] + t_ids[:-1]
        else:
            for t in p_ids[:-1]:
                m.paso(t, logits=False)
            cola = [p_ids[-1]] + t_ids[:-1]
        for t in cola:
            actual_x = actual_z = None
            actual_down = {}
            m.paso(t, logits=True)
            if actual_x is None or actual_z is None:
                raise RuntimeError("no se capturó lm_head en el tramo <think>")
            xs.append(actual_x)
            zs.append(actual_z)
            for i in capas:
                downs[i].append(actual_down[i])
    finally:
        if previa is None:
            m.__dict__.pop("lin", None)
        else:
            m.lin = previa
        m.reinicia()
    return np.stack(xs), np.stack(zs), downs


def parche_razonamiento(m, directorio, tok, ejemplos, margen=3.0, penalizacion=1e-2,
                        incluir_cierre=True, capas=None, rango=4, descripcion=None):
    """Modifica o añade trazas de razonamiento dentro de `<think>...</think>` mediante los pesos.

    No renombra `<think>` ni `</think>`. Ajusta únicamente las filas afectadas de `lm_head`
    mediante regresión ridge (y opcionalmente `down_proj` en `capas`) para que el modelo emita
    el razonamiento objetivo a partir de los prompts dados.
    """
    if not ejemplos:
        raise ValueError("se necesita al menos un ejemplo de razonamiento")
    if not np.isfinite(margen) or margen <= 0:
        raise ValueError("el margen debe ser positivo y finito")
    if not np.isfinite(penalizacion) or penalizacion <= 0:
        raise ValueError("la penalización debe ser positiva y finita")
    capas = list(capas or ())

    xs_l, zs_l, ys_l = [], [], []
    down_x = {i: [] for i in capas}
    for ej in ejemplos:
        p_ids, t_ids = _normaliza_ejemplo_think(ej, tok, incluir_cierre=incluir_cierre)
        xs, zs, downs = _captura_tramo_think(m, p_ids, t_ids, capas=capas, capturar_sal_down=False)
        xs_l.append(xs)
        zs_l.append(zs)
        ys_l.append(np.array(t_ids, dtype=np.int64))
        for i in capas:
            down_x[i].append(np.stack(downs[i]))

    X = np.concatenate(xs_l, axis=0).astype(np.float64)
    Z = np.concatenate(zs_l, axis=0).astype(np.float64)
    Y = np.concatenate(ys_l, axis=0)
    acierto_antes = float((Z.argmax(axis=1) == Y).mean())

    # Subconjunto disperso: cada token objetivo y el mayor competidor equivocado por paso.
    competidores = set()
    argmax_z = Z.argmax(axis=1)
    for t in range(len(Y)):
        if argmax_z[t] != Y[t]:
            competidores.add(int(argmax_z[t]))
    v_sub = np.array(sorted(set(int(y) for y in Y) | competidores), dtype=np.int64)
    col_pos = {int(v): k for k, v in enumerate(v_sub)}

    D = np.zeros((len(Y), len(v_sub)), dtype=np.float64)
    for t in range(len(Y)):
        yt = int(Y[t])
        z_t = Z[t]
        zt_y = z_t[yt]
        otro = z_t.copy()
        otro[yt] = -np.inf
        max_o = float(otro.max())
        D[t, col_pos[yt]] = max(0.0, max_o - zt_y + float(margen))
        umbral = zt_y - float(margen)
        for v in v_sub:
            vi = int(v)
            if vi != yt and z_t[vi] > umbral:
                D[t, col_pos[vi]] = umbral - z_t[vi]

    u, s, vt = np.linalg.svd(X, full_matrices=False)
    coef = s / (s * s + float(penalizacion))
    with np.errstate(all="ignore"):
        delta_sub = (((D.T @ u) * coef) @ vt).astype(np.float32)

    meta = {
        "origen": "razonamiento",
        "modelo": huella_modelo(directorio),
        "tokens_objetivo": int(len(Y)),
        "ejemplos": int(len(ejemplos)),
        "margen": float(margen),
        "penalizacion": float(penalizacion),
    }
    if descripcion:
        meta["descripcion"] = descripcion
    p = Parche(meta=meta)
    p.añade_filas("lm_head", v_sub, delta_sub)

    if capas:
        w_lm_sub = filas_q4b(directorio, "lm_head", v_sub).astype(np.float64)
        obj_dir = np.stack([w_lm_sub[col_pos[int(yt)]] for yt in Y])
        norm_eje = np.linalg.norm(obj_dir, axis=1, keepdims=True)
        norm_eje = np.where(norm_eje > 0, norm_eje, 1.0)
        obj_dir = (obj_dir / norm_eje) * float(margen)
        for i in capas:
            xi = np.concatenate(down_x[i], axis=0)
            r = min(int(rango), xi.shape[1], obj_dir.shape[1])
            ed = ajusta(f"layers.{i}.mlp.down_proj", xi, np.zeros_like(obj_dir), obj_dir,
                        rango=r, penalizacion=penalizacion)
            a, bt = ed.tensores[f"layers.{i}.mlp.down_proj"]
            p.añade_rango(f"layers.{i}.mlp.down_proj", a, bt)

    # Comprobar acierto sobre los estados capturados (sin cambiar pesos del modelo).
    Z_desp = Z.copy()
    with np.errstate(all="ignore"):
        Z_desp[:, v_sub] += X @ delta_sub.astype(np.float64).T
    acierto_despues = float((Z_desp.argmax(axis=1) == Y).mean())

    informe = {
        "origen": "razonamiento",
        "ejemplos": int(len(ejemplos)),
        "tokens_objetivo": int(len(Y)),
        "filas_lm_head": int(len(v_sub)),
        "norma_delta": float(np.linalg.norm(delta_sub.astype(np.float64))),
        "acierto_antes": acierto_antes,
        "acierto_despues": acierto_despues,
        "capas_down": capas,
    }
    return p, informe


def parche_estilo_razonamiento(m, directorio, tok, deseados, evitar, capas=(15, 19),
                               alfa=1.0, columnas=64, descripcion=None):
    """Resta en `down_proj` la dirección que separa `<think>` no deseado del deseado."""
    if not deseados or not evitar:
        raise ValueError("se necesitan ejemplos deseados y ejemplos a evitar")
    capas = [int(i) for i in capas]
    if not capas:
        raise ValueError("indica al menos una capa")

    def recolecta(lista):
        ent = {i: [] for i in capas}
        sal = {i: [] for i in capas}
        for ej in lista:
            p_ids, t_ids = _normaliza_ejemplo_think(ej, tok, incluir_cierre=False)
            _, _, downs = _captura_tramo_think(m, p_ids, t_ids, capas=capas, capturar_sal_down=True)
            for i in capas:
                ent[i].append(np.mean([e for e, _ in downs[i]], axis=0))
                sal[i].append(np.mean([s for _, s in downs[i]], axis=0))
        return ({i: np.stack(ent[i]) for i in capas},
                {i: np.stack(sal[i]) for i in capas})

    ent_d, sal_d = recolecta(deseados)
    ent_e, sal_e = recolecta(evitar)

    meta = {
        "origen": "estilo_razonamiento",
        "modelo": huella_modelo(directorio),
        "capas": capas,
        "alfa": float(alfa),
        "columnas": int(columnas),
    }
    if descripcion:
        meta["descripcion"] = descripcion
    p = Parche(meta=meta)
    por_capa = {}
    for i in capas:
        nombre = f"layers.{i}.mlp.down_proj"
        u = direccion(sal_e[i], sal_d[i])
        auc = separacion(sal_e[i] @ u, sal_d[i] @ u)
        w = pesos_de(directorio, nombre)
        cols = None
        if columnas and columnas > 0:
            entradas = np.concatenate([ent_e[i], ent_d[i]], axis=0)
            cols = columnas_por_activacion(w, u, entradas, min(int(columnas), w.shape[1]))
        a, bt = proyeccion(w, u, float(alfa), cols)
        p.añade_rango(nombre, a, bt)
        por_capa[str(i)] = {
            "auc": float(auc),
            "proy_evitar_antes": float((sal_e[i] @ u).mean()),
            "proy_deseado_antes": float((sal_d[i] @ u).mean()),
        }
    return p, {"origen": "estilo_razonamiento", "capas": por_capa}


# --- Exportación a directorio independiente ------------------------------------------------

def _enlaza_o_copia(src, dst, copiar=False):
    if copiar:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _exporta_q4b(src_dir, dst_dir, nombre, rango=None, filas=None):
    b_src = os.path.join(src_dir, nombre)
    b_dst = os.path.join(dst_dir, nombre)
    qs = np.load(b_src + ".qs.npy")
    sc = np.load(b_src + ".sc.npy")
    zp = np.load(b_src + ".zp.npy")
    es_u8 = zp.dtype == np.uint8
    if rango is None and filas is not None:
        idx, delta = filas
        n = qs.shape[0]
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise IndexError(f"{nombre}: fila fuera de 0..{n - 1}")
        base_f = dequant_q4b(Q4B(qs=qs, sc=sc, zp=zp), idx).astype(np.float64)
        obj = (base_f + delta.astype(np.float64)).astype(np.float32)
        if not np.isfinite(obj).all():
            raise ValueError(f"{nombre}: pesos no finitos tras aplicar el parche")
        nuevo = quantize_q4b(obj)
        if es_u8:
            nuevo = q4b_cero_u8(nuevo)
        qs[idx] = nuevo.qs
        sc[idx] = nuevo.sc
        zp[idx] = nuevo.zp
        rec = dequant_q4b(nuevo).astype(np.float64)
        err = float(np.linalg.norm(rec - obj) / max(np.linalg.norm(delta.astype(np.float64)), 1e-12))
    else:
        w = dequant_q4b(Q4B(qs=qs, sc=sc, zp=zp)).astype(np.float64)
        delta_norm = 0.0
        if rango is not None:
            a, bt = rango
            d_r = a.astype(np.float64) @ bt.astype(np.float64)
            w += d_r
            delta_norm += float(np.linalg.norm(d_r))
        if filas is not None:
            idx, delta = filas
            w[idx] += delta.astype(np.float64)
            delta_norm += float(np.linalg.norm(delta.astype(np.float64)))
        obj = w.astype(np.float32)
        if not np.isfinite(obj).all():
            raise ValueError(f"{nombre}: pesos no finitos tras aplicar el parche")
        nuevo = quantize_q4b(obj)
        if es_u8:
            nuevo = q4b_cero_u8(nuevo)
        qs, sc, zp = nuevo.qs, nuevo.sc, nuevo.zp
        rec = dequant_q4b(nuevo).astype(np.float64)
        err = float(np.linalg.norm(rec - obj) / max(delta_norm, 1e-12))
    np.save(b_dst + ".qs.npy", qs)
    np.save(b_dst + ".sc.npy", sc)
    np.save(b_dst + ".zp.npy", zp)
    return err


def _archivo_vector(src_dir, nombre):
    if nombre.startswith("model."):
        p = Path(src_dir) / (nombre + ".npy")
        if p.exists():
            return p
    if nombre == "norm":
        return _nombre_final_norm(src_dir)
    p = Path(src_dir) / (f"model.{nombre}.npy")
    if p.exists():
        return p
    raise FileNotFoundError(f"no se encontró el vector {nombre!r} en {src_dir}")


def _exporta_canales_q4b(src_dir, dst_dir, capa, gate, up, down):
    """Añade canales Q4B a gate_proj, up_proj y down_proj sin recuantizar la base."""
    if len(gate) % 64:
        raise ValueError(f"capa {capa}: canales_mlp requiere ancho múltiplo de 64 ({len(gate)})")
    p = f"layers.{capa}.mlp."
    for nombre, extra, axis in ((p + "gate_proj", gate, 0),
                                (p + "up_proj", up, 0),
                                (p + "down_proj", down, 1)):
        base_in = dst_dir / (nombre + ".qs.npy")
        b = str((dst_dir if base_in.exists() else src_dir) / nombre)
        qs = np.load(b + ".qs.npy")
        sc = np.load(b + ".sc.npy")
        zp = np.load(b + ".zp.npy")
        nuevo = quantize_q4b(extra)
        if not np.isfinite(nuevo.sc).all():
            raise ValueError(f"{nombre}: escala Q4B no finita")
        if zp.dtype == np.uint8:
            nuevo = q4b_cero_u8(nuevo)
        out_dst = str(dst_dir / nombre)
        np.save(out_dst + ".qs.npy", np.ascontiguousarray(np.concatenate([qs, nuevo.qs], axis=axis)))
        np.save(out_dst + ".sc.npy", np.ascontiguousarray(np.concatenate([sc, nuevo.sc], axis=axis)))
        np.save(out_dst + ".zp.npy", np.ascontiguousarray(np.concatenate([zp, nuevo.zp], axis=axis)))


def _exporta_mini_moe(src, dst, total, copiar=False):
    """Materializa un `Parche` universal sobre un directorio `MiniMoE` (Q4F/bf16/f32)."""
    from mini_moe import _cuantiza_q4f_torch, cuenta_parametros

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    nl = int(cfg["num_hidden_layers"])
    ne = int(cfg["num_experts"])

    mats_mod = set(total.tensores) | set(total.filas)
    mats_q4f = mats_mod - {"embed_tokens"}
    vec_map = {}
    for n, dv in total.vectores.items():
        if n in ("norm", "final_norm", "final_norm.f32"):
            fname = "final_norm.f32.npy"
        elif n.endswith(".router"):
            fname = n + ".bf16.npy"
        elif (src / (n + ".f32.npy")).exists():
            fname = n + ".f32.npy"
        elif (src / (n + ".bf16.npy")).exists():
            fname = n + ".bf16.npy"
        else:
            raise FileNotFoundError(f"no se encontró el vector {n!r} en {src}")
        if fname in vec_map:
            vec_map[fname] = (vec_map[fname].astype(np.float64) + dv.astype(np.float64)).astype(np.float32)
        else:
            vec_map[fname] = dv

    omitir = {"config.json", "parche.json"} | {f"{n}.{ext}.npy" for n in mats_q4f for ext in ("qs", "sc", "zp")}
    if "embed_tokens" in total.filas:
        omitir.add("embed_tokens.bf16.npy")
    for c in set(total.expertos_nuevos) | set(total.expertos_slots):
        p = f"layers.{c}."
        omitir |= {p + "router.bf16.npy", p + "gu.qs.npy", p + "gu.sc.npy", p + "gu.zp.npy",
                   p + "dn.qs.npy", p + "dn.sc.npy", p + "dn.zp.npy"}

    for entrada in sorted(src.iterdir()):
        if not entrada.is_file() or entrada.name in omitir:
            continue
        if entrada.name in vec_map:
            orig = np.load(entrada)
            dv = vec_map[entrada.name]
            if orig.dtype == np.uint16:
                out_v = f32_to_bf16((bf16_to_f32(orig).astype(np.float64) + dv.astype(np.float64)).astype(np.float32))
            else:
                out_v = (orig.astype(np.float64) + dv.astype(np.float64)).astype(np.float32)
            np.save(dst / entrada.name, out_v)
        elif entrada.name.endswith(".npy"):
            _enlaza_o_copia(entrada, dst / entrada.name, copiar=copiar)
        else:
            shutil.copy2(entrada, dst / entrada.name)

    if "embed_tokens" in total.filas:
        emb = bf16_to_f32(np.load(src / "embed_tokens.bf16.npy")).astype(np.float64)
        idx, delta = total.filas["embed_tokens"]
        emb[idx] += delta.astype(np.float64)
        np.save(dst / "embed_tokens.bf16.npy", f32_to_bf16(emb.astype(np.float32)))

    residuos = {}
    for n in sorted(mats_q4f):
        b_src = str(src / n)
        b_dst = str(dst / n)
        w = dequant_q4f(Q4F(qs=np.load(b_src + ".qs.npy"), sc=np.load(b_src + ".sc.npy"),
                            zp=np.load(b_src + ".zp.npy"))).astype(np.float64)
        if n in total.tensores:
            a, bt = total.tensores[n]
            w += a.astype(np.float64) @ bt.astype(np.float64)
        if n in total.filas:
            idx, delta = total.filas[n]
            w[idx] += delta.astype(np.float64)
        obj = w.astype(np.float32)
        qs, sc, zp = _cuantiza_q4f_torch(obj, dispositivo="cpu")
        np.save(b_dst + ".qs.npy", qs)
        np.save(b_dst + ".sc.npy", sc)
        np.save(b_dst + ".zp.npy", zp)
        rec = dequant_q4f(Q4F(qs=qs, sc=sc, zp=zp)).astype(np.float64)
        residuos[n] = float(np.linalg.norm(rec - obj) / max(np.linalg.norm(obj), 1e-12))

    # Expertos MoE nuevos: preservar bit a bit los expertos anteriores y expandir num_experts si aplica.
    extra_por_capa = {c: len(lst) for c, lst in total.expertos_nuevos.items()}
    uniforme = (set(extra_por_capa) == set(range(nl)) and len(set(extra_por_capa.values())) == 1)
    for c, lista in sorted(total.expertos_nuevos.items()):
        p = f"layers.{c}."
        b_src, b_dst = str(src / p), str(dst / p)
        gu_qs = [np.load(b_src + "gu.qs.npy")]
        gu_sc = [np.load(b_src + "gu.sc.npy")]
        gu_zp = [np.load(b_src + "gu.zp.npy")]
        dn_qs = [np.load(b_src + "dn.qs.npy")]
        dn_sc = [np.load(b_src + "dn.sc.npy")]
        dn_zp = [np.load(b_src + "dn.zp.npy")]
        r_nuevos = []
        for g, u, d, r in lista:
            q, s, z = _cuantiza_q4f_torch(np.vstack([g, u]), dispositivo="cpu")
            gu_qs.append(q); gu_sc.append(s); gu_zp.append(z)
            q, s, z = _cuantiza_q4f_torch(d, dispositivo="cpu")
            dn_qs.append(q); dn_sc.append(s); dn_zp.append(z)
            r_nuevos.append(f32_to_bf16(r[None, :]))
        for mat, qs, sc, zp in (("gu", gu_qs, gu_sc, gu_zp), ("dn", dn_qs, dn_sc, dn_zp)):
            np.save(b_dst + f"{mat}.qs.npy", np.ascontiguousarray(np.concatenate(qs, axis=0)))
            np.save(b_dst + f"{mat}.sc.npy", np.ascontiguousarray(np.concatenate(sc, axis=0)))
            np.save(b_dst + f"{mat}.zp.npy", np.ascontiguousarray(np.concatenate(zp, axis=0)))
        r_src = src / (p + "router.bf16.npy")
        r_old = np.load(r_src)
        if p + "router.bf16.npy" in vec_map:
            r_old = f32_to_bf16((bf16_to_f32(r_old).astype(np.float64) + vec_map[p + "router.bf16.npy"].astype(np.float64)).astype(np.float32))
        r_out = np.ascontiguousarray(np.concatenate([r_old[:ne], *r_nuevos, r_old[ne:]], axis=0))
        np.save(dst / (p + "router.bf16.npy"), r_out)

    nuevo_cfg = dict(cfg)
    # Materialización de slots virtuales (no toca router.bf16.npy ni expertos existentes).
    slots_activos = [int(x) for x in cfg.get("expertos_activos", list(range(ne)))]
    slots_por_capa = {c: sorted(m) for c, m in total.expertos_slots.items()}
    slots_nuevos_unif = []
    if slots_por_capa:
        comunes = set.intersection(*(set(v) for v in slots_por_capa.values())) if set(slots_por_capa) == set(range(nl)) else set()
        slots_nuevos_unif = sorted(s for s in comunes if s not in slots_activos)
        for c, mapa in sorted(total.expertos_slots.items()):
            p = f"layers.{c}."
            b_src, b_dst = str(src / p), str(dst / p)
            gu_qs = [np.load((dst if (dst / (p + "gu.qs.npy")).exists() else src) / (p + "gu.qs.npy"))]
            gu_sc = [np.load((dst if (dst / (p + "gu.sc.npy")).exists() else src) / (p + "gu.sc.npy"))]
            gu_zp = [np.load((dst if (dst / (p + "gu.zp.npy")).exists() else src) / (p + "gu.zp.npy"))]
            dn_qs = [np.load((dst if (dst / (p + "dn.qs.npy")).exists() else src) / (p + "dn.qs.npy"))]
            dn_sc = [np.load((dst if (dst / (p + "dn.sc.npy")).exists() else src) / (p + "dn.sc.npy"))]
            dn_zp = [np.load((dst if (dst / (p + "dn.zp.npy")).exists() else src) / (p + "dn.zp.npy"))]
            for s in sorted(mapa):
                if s in slots_activos:
                    raise ValueError(f"el slot {s} ya está materializado en {src}")
                g, u, d = mapa[s]
                q, sc, zp = _cuantiza_q4f_torch(np.vstack([g, u]), dispositivo="cpu")
                gu_qs.append(q); gu_sc.append(sc); gu_zp.append(z := zp)
                q, sc, zp = _cuantiza_q4f_torch(d, dispositivo="cpu")
                dn_qs.append(q); dn_sc.append(sc); dn_zp.append(zp)
            for mat, qs, sc, zp in (("gu", gu_qs, gu_sc, gu_zp), ("dn", dn_qs, dn_sc, dn_zp)):
                np.save(b_dst + f"{mat}.qs.npy", np.ascontiguousarray(np.concatenate(qs, axis=0)))
                np.save(b_dst + f"{mat}.sc.npy", np.ascontiguousarray(np.concatenate(sc, axis=0)))
                np.save(b_dst + f"{mat}.zp.npy", np.ascontiguousarray(np.concatenate(zp, axis=0)))
            if not (dst / (p + "router.bf16.npy")).exists():
                r_old = np.load(b_src + "router.bf16.npy")
                if p + "router.bf16.npy" in vec_map:
                    r_old = f32_to_bf16((bf16_to_f32(r_old).astype(np.float64) + vec_map[p + "router.bf16.npy"].astype(np.float64)).astype(np.float32))
                np.save(dst / (p + "router.bf16.npy"), r_old)
        if slots_nuevos_unif:
            nuevo_cfg["expertos_activos"] = slots_activos + slots_nuevos_unif
            nuevo_cfg["num_experts"] = len(nuevo_cfg["expertos_activos"])
            nuevo_cfg.update(cuenta_parametros(nuevo_cfg))

    if uniforme:
        nuevo_cfg["num_experts"] = ne + next(iter(extra_por_capa.values()))
        nuevo_cfg.update(cuenta_parametros(nuevo_cfg))
    (dst / "config.json").write_text(json.dumps(nuevo_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    info = {
        "origen_modelo": str(src),
        "arquitectura": "mini_moe",
        "huella_base": huella_modelo(src),
        "matrices": sorted(mats_mod),
        "vectores": sorted(vec_map),
        "expertos_agregados": {str(c): n for c, n in sorted(extra_por_capa.items())},
        "slots_materializados": {str(c): v for c, v in sorted(slots_por_capa.items())},
        "residuos_q4f": residuos,
        "en_ejecucion": {
            "activaciones": total.meta.get("activaciones", {}),
            "redirecciones": total.meta.get("redirecciones", {}),
        },
    }
    if "descripcion" in total.meta:
        info["descripcion"] = total.meta["descripcion"]
    (dst / "parche.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def exportar(modelo_dir, parches, salida_dir, copiar=False):
    """Materializa uno o varios parches en un directorio de modelo nuevo sin tocar `modelo_dir`."""
    src = Path(modelo_dir).resolve()
    dst = Path(salida_dir).resolve()
    if src == dst:
        raise ValueError("el directorio de salida debe ser distinto del modelo base")
    if dst.exists():
        raise FileExistsError(f"el directorio de salida ya existe: {dst}")
    total = combina_parches(parches)
    dst.mkdir(parents=True)

    if (src / "embed_tokens.bf16.npy").exists():
        return _exporta_mini_moe(src, dst, total, copiar=copiar)

    # Normalizar nombres de matrices y vectores modificados (Qwen3.5 Q4B).
    mats_mod = set(total.tensores) | set(total.filas)
    mats_canales = {f"layers.{c}.mlp.{p}" for c in total.canales_mlp for p in ("gate_proj", "up_proj", "down_proj")}
    vectores_por_archivo = {}
    for n, dv in total.vectores.items():
        p = _archivo_vector(src, n)
        if p.name in vectores_por_archivo:
            if vectores_por_archivo[p.name].shape != dv.shape:
                raise ValueError(f"{n}: forma incompatible con otra edición del mismo vector")
            vectores_por_archivo[p.name] = (vectores_por_archivo[p.name].astype(np.float64)
                                            + dv.astype(np.float64)).astype(np.float32)
        else:
            vectores_por_archivo[p.name] = dv

    omitidos_q4 = {f"{n}.{ext}.npy" for n in (mats_mod | mats_canales) for ext in ("qs", "sc", "zp")}
    tok_files = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    cfg_files = {"config.json", "generation_config.json", "manifiesto.json"}

    for entrada in sorted(src.iterdir()):
        if not entrada.is_file():
            continue
        nombre = entrada.name
        if nombre in omitidos_q4 or nombre in tok_files or nombre == "parche.json":
            continue
        if nombre in vectores_por_archivo:
            v = np.load(entrada).astype(np.float64)
            dv = vectores_por_archivo[nombre].astype(np.float64)
            if v.shape != dv.shape:
                raise ValueError(f"{nombre}: forma {dv.shape} frente a {v.shape}")
            out_v = (v + dv).astype(np.float32)
            if not np.isfinite(out_v).all():
                raise ValueError(f"{nombre}: vector no finito tras exportar")
            np.save(dst / nombre, out_v)
        elif nombre in cfg_files:
            shutil.copy2(entrada, dst / nombre)
        elif nombre.endswith(".npy"):
            _enlaza_o_copia(entrada, dst / nombre, copiar=copiar)
        else:
            shutil.copy2(entrada, dst / nombre)

    residuos = {}
    for n in sorted(mats_mod):
        residuos[n] = _exporta_q4b(src, dst, n, rango=total.tensores.get(n), filas=total.filas.get(n))
    for c, (g, u, d) in sorted(total.canales_mlp.items()):
        _exporta_canales_q4b(src, dst, c, g, u, d)

    etiquetas = total.meta.get("etiquetas")
    origen_et = tuple(total.meta.get("origen_etiquetas", ETIQUETAS_BASE))
    tokens_nuevos = _tokens_de_json(total.meta)
    escribe_tokenizador(src, dst, tokens_nuevos=tokens_nuevos, etiquetas=etiquetas, origen_etiquetas=origen_et)

    info = {
        "origen_modelo": str(src),
        "arquitectura": "qwen35",
        "huella_base": huella_modelo(src),
        "etiquetas": list(etiquetas or ETIQUETAS_BASE),
        "tokens_nuevos": _tokens_a_json(tokens_nuevos) if tokens_nuevos else {},
        "matrices": sorted(mats_mod | mats_canales),
        "vectores": sorted(vectores_por_archivo),
        "canales_mlp": {str(c): int(g.shape[0]) for c, (g, _, _) in sorted(total.canales_mlp.items())},
        "residuos_q4b": residuos,
    }
    if "descripcion" in total.meta:
        info["descripcion"] = total.meta["descripcion"]
    (dst / "parche.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


# --- Línea de órdenes ----------------------------------------------------------------------

def main(argv=None):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="orden", required=True)

    c = sub.add_parser("crear", help="empaqueta una o varias ediciones de rango bajo como parche")
    c.add_argument("--edicion", action="append", required=True)
    c.add_argument("--escala", type=float, default=1.0)
    c.add_argument("--descripcion")
    c.add_argument("-o", "--salida", required=True)

    e = sub.add_parser("etiquetas", help="reasigna o intercambia las etiquetas <think> / </think>")
    e.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    e.add_argument("--abrir")
    e.add_argument("--cerrar")
    e.add_argument("--id-abrir", type=int)
    e.add_argument("--id-cerrar", type=int)
    e.add_argument("--origen-abrir", default="<think>")
    e.add_argument("--origen-cerrar", default="</think>")
    e.add_argument("--modo", choices=("intercambiar", "copiar"), default="intercambiar")
    e.add_argument("--escala-origen", type=float, default=0.0)
    e.add_argument("--escala-abrir", type=float)
    e.add_argument("--escala-cerrar", type=float)
    e.add_argument("--solo-lm-head", action="store_true")
    e.add_argument("--descripcion")
    e.add_argument("-o", "--salida", required=True)

    k = sub.add_parser("control", help="controla apertura/cierre de pensamiento por escala, sesgo o activaciones")
    k.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    k.add_argument("--escala-abrir", type=float)
    k.add_argument("--escala-cerrar", type=float)
    k.add_argument("--sesgo-abrir", type=float)
    k.add_argument("--sesgo-cerrar", type=float)
    k.add_argument("--etiqueta-abrir", default="<think>")
    k.add_argument("--etiqueta-cerrar", default="</think>")
    k.add_argument("--id-abrir", type=int)
    k.add_argument("--id-cerrar", type=int)
    k.add_argument("--calibrar", help="JSON con {'cerrar': [...], 'seguir': [...]} (textos o listas de IDs)")
    k.add_argument("--metodo", choices=("direccion", "ajusta"), default="direccion")
    k.add_argument("--fuerza", type=float, default=1.0)
    k.add_argument("--margen", type=float, default=2.0)
    k.add_argument("--penalizacion", type=float, default=1e-2)
    k.add_argument("--gemv", default=f"build/libllm_gemv{ext}")
    k.add_argument("--decode", default=f"build/libllm_decode{ext}")
    k.add_argument("--paneles", action="store_true")
    k.add_argument("--descripcion")
    k.add_argument("-o", "--salida", required=True)

    cb = sub.add_parser("combinar", help="suma varios parches en uno solo")
    cb.add_argument("parches", nargs="+")
    cb.add_argument("--descripcion")
    cb.add_argument("-o", "--salida", required=True)

    m = sub.add_parser("muestra", help="resume el contenido de un parche")
    m.add_argument("parche")

    ex = sub.add_parser("exportar", help="aplica uno o varios parches a un directorio de modelo nuevo")
    ex.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    ex.add_argument("--parche", action="append", required=True)
    ex.add_argument("--salida", required=True)
    ex.add_argument("--copiar", action="store_true", help="copiar los .npy intactos en lugar de enlazarlos")

    rz = sub.add_parser("razonamiento", help="cambia o añade razonamiento dentro de <think>...</think> sin renombrar etiquetas")
    rz.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    rz.add_argument("--pregunta", action="append", default=[])
    rz.add_argument("--think", action="append", default=[], help="razonamiento objetivo dentro de <think> (admite \\n)")
    rz.add_argument("--datos", help="JSON con [{'pregunta': ..., 'think': ...}]")
    rz.add_argument("--estilo", help="JSON con {'deseados': [...], 'evitar': [...]} para restar estilo no deseado")
    rz.add_argument("--margen", type=float, default=3.0)
    rz.add_argument("--penalizacion", type=float, default=1e-2)
    rz.add_argument("--sin-cierre", action="store_true", help="no añadir automáticamente </think> al final")
    rz.add_argument("--capas", help="capas down_proj separadas por comas (p. ej. 15,19)")
    rz.add_argument("--rango", type=int, default=4)
    rz.add_argument("--alfa", type=float, default=1.0)
    rz.add_argument("--columnas", type=int, default=64)
    rz.add_argument("--gemv", default=f"build/libllm_gemv{ext}")
    rz.add_argument("--decode", default=f"build/libllm_decode{ext}")
    rz.add_argument("--paneles", action="store_true")
    rz.add_argument("--descripcion")
    rz.add_argument("-o", "--salida", required=True)

    xp = sub.add_parser("experto", help="empaqueta expertos MoE, canales MLP, activaciones o redirecciones en un parche")
    xp.add_argument("--experto", action="append", default=[], help="archivo capa_*.npz con router")
    xp.add_argument("--experto-dir", action="append", default=[], help="directorio con capa_*.npz")
    xp.add_argument("--canales", action="append", default=[], help="archivo .npz con gate, up, down y capa")
    xp.add_argument("--activacion", action="append", default=[], metavar="CAPA:ID:silu|relu|tanh")
    xp.add_argument("--activacion-todas", action="append", default=[], metavar="ID:silu|relu|tanh")
    xp.add_argument("--redirige", action="append", default=[], metavar="CAPA:ORIGEN:DESTINO")
    xp.add_argument("--redirige-todas", action="append", default=[], metavar="ORIGEN:DESTINO")
    xp.add_argument("--capas-total", type=int, help="número total de capas para *-todas")
    xp.add_argument("--modelo", help="directorio del modelo (para inferir --capas-total)")
    xp.add_argument("--descripcion")
    xp.add_argument("-o", "--salida", required=True)

    a = ap.parse_args(argv)
    if a.orden == "crear":
        p = combina_parches(a.edicion)
        if a.escala != 1.0:
            p = p.escala(a.escala)
        if a.descripcion:
            p.meta["descripcion"] = a.descripcion
        p.guarda(a.salida)
        print(p.resumen())
    elif a.orden == "etiquetas":
        p = parche_etiquetas(
            a.modelo, abrir=a.abrir, cerrar=a.cerrar, id_abrir=a.id_abrir, id_cerrar=a.id_cerrar,
            modo=a.modo, origen_abrir=a.origen_abrir, origen_cerrar=a.origen_cerrar,
            incluir_embed=not a.solo_lm_head, incluir_lm_head=True,
            escala_origen=a.escala_origen, descripcion=a.descripcion,
        )
        if a.escala_abrir is not None or a.escala_cerrar is not None:
            ids = p.meta["ids"]
            ctrl = parche_control_pensamiento(
                a.modelo, escala_abrir=a.escala_abrir, escala_cerrar=a.escala_cerrar,
                etiqueta_abrir=a.origen_abrir, etiqueta_cerrar=a.origen_cerrar,
                id_abrir=ids["origen_abrir"], id_cerrar=ids["origen_cerrar"],
            )
            # Reasignar el ajuste de escala al ID de destino si las etiquetas se movieron.
            mover = {ids["origen_abrir"]: ids["destino_abrir"], ids["origen_cerrar"]: ids["destino_cerrar"]}
            if "lm_head" in ctrl.filas:
                idx, d = ctrl.filas["lm_head"]
                p.añade_filas("lm_head", np.array([mover.get(int(i), int(i)) for i in idx], np.int64), d)
        p.guarda(a.salida)
        print(p.resumen())
    elif a.orden == "control":
        if a.calibrar:
            from qwen35 import Qwen35
            datos = json.loads(Path(a.calibrar).read_text(encoding="utf-8"))
            tok = carga_tokenizador(a.modelo)

            def a_ids(items):
                out = []
                for it in items:
                    out.append(list(it) if isinstance(it, list) else tok.encode(str(it), add_special_tokens=False))
                return out

            modelo = Qwen35(a.modelo, a.gemv, a.decode, paneles=a.paneles)
            p, inf = parche_cierre_activaciones(
                modelo, a.modelo, a_ids(datos["cerrar"]), a_ids(datos["seguir"]),
                etiqueta_cerrar=a.etiqueta_cerrar, id_cerrar=a.id_cerrar,
                metodo=a.metodo, fuerza=a.fuerza, margen=a.margen, penalizacion=a.penalizacion,
                descripcion=a.descripcion,
            )
            print(json.dumps(inf, ensure_ascii=False))
        else:
            p = parche_control_pensamiento(
                a.modelo, escala_abrir=a.escala_abrir, escala_cerrar=a.escala_cerrar,
                sesgo_abrir=a.sesgo_abrir, sesgo_cerrar=a.sesgo_cerrar,
                etiqueta_abrir=a.etiqueta_abrir, etiqueta_cerrar=a.etiqueta_cerrar,
                id_abrir=a.id_abrir, id_cerrar=a.id_cerrar, descripcion=a.descripcion,
            )
        p.guarda(a.salida)
        print(p.resumen())
    elif a.orden == "combinar":
        p = combina_parches(a.parches)
        if a.descripcion:
            p.meta["descripcion"] = a.descripcion
        p.guarda(a.salida)
        print(p.resumen())
    elif a.orden == "muestra":
        p = Parche.carga(a.parche)
        print(json.dumps(p.meta, ensure_ascii=False))
        print(p.resumen())
    elif a.orden == "exportar":
        info = exportar(a.modelo, a.parche, a.salida, copiar=a.copiar)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif a.orden == "razonamiento":
        from qwen35 import Qwen35
        tok = carga_tokenizador(a.modelo)
        modelo = Qwen35(a.modelo, a.gemv, a.decode, paneles=a.paneles)
        capas = [int(x) for x in a.capas.split(",") if x.strip()] if a.capas else None
        if a.estilo:
            datos = json.loads(Path(a.estilo).read_text(encoding="utf-8"))
            p, inf = parche_estilo_razonamiento(
                modelo, a.modelo, tok, datos["deseados"], datos["evitar"],
                capas=capas or (15, 19), alfa=a.alfa, columnas=a.columnas, descripcion=a.descripcion,
            )
        else:
            if a.datos:
                ejemplos = json.loads(Path(a.datos).read_text(encoding="utf-8"))
            elif a.pregunta or a.think:
                if len(a.pregunta) != len(a.think):
                    ap.error("indica el mismo número de --pregunta y --think")
                dec = lambda s: s.replace("\\n", "\n").replace("\\t", "\t")
                ejemplos = [(q, dec(t)) for q, t in zip(a.pregunta, a.think)]
            else:
                ap.error("indica --pregunta/--think, --datos JSON o --estilo JSON")
            p, inf = parche_razonamiento(
                modelo, a.modelo, tok, ejemplos, margen=a.margen, penalizacion=a.penalizacion,
                incluir_cierre=not a.sin_cierre, capas=capas, rango=a.rango, descripcion=a.descripcion,
            )
        print(json.dumps(inf, ensure_ascii=False))
        p.guarda(a.salida)
        print(p.resumen())
    elif a.orden == "experto":
        p = Parche(meta={"origen": "experto"})
        if a.descripcion:
            p.meta["descripcion"] = a.descripcion
        archivos = list(a.experto)
        for d in a.experto_dir:
            rutas = sorted(Path(d).glob("capa_*.npz"), key=lambda x: int(x.stem.split("_")[1]))
            archivos.extend(str(r) for r in rutas)
        for ruta in archivos:
            with np.load(ruta, allow_pickle=False) as z:
                p.añade_experto(int(z["capa"].item()), z["gate"], z["up"], z["down"], z["router"])
        for ruta in a.canales:
            with np.load(ruta, allow_pickle=False) as z:
                p.añade_canales(int(z["capa"].item()), z["gate"], z["up"], z["down"])
        nl = a.capas_total
        if nl is None and a.modelo:
            cfg = json.loads((Path(a.modelo) / "config.json").read_text(encoding="utf-8"))
            nl = int(cfg.get("text_config", cfg)["num_hidden_layers"])
        for spec in a.activacion:
            c, eid, act = spec.split(":")
            p.pon_activacion(int(c), int(eid), act)
        for spec in a.activacion_todas:
            if nl is None:
                ap.error("--activacion-todas requiere --capas-total o --modelo")
            eid, act = spec.split(":")
            for i in range(nl):
                p.pon_activacion(i, int(eid), act)
        for spec in a.redirige:
            c, orig, dest = map(int, spec.split(":"))
            p.pon_redireccion(c, orig, dest)
        for spec in a.redirige_todas:
            if nl is None:
                ap.error("--redirige-todas requiere --capas-total o --modelo")
            orig, dest = map(int, spec.split(":"))
            for i in range(nl):
                p.pon_redireccion(i, orig, dest)
        p.guarda(a.salida)
        print(p.resumen())


if __name__ == "__main__":
    main()
