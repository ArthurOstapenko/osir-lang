"""Edición de pesos e interpretación de activaciones, sin entrenar (opcional).

Herramientas generales para que cualquiera (una persona, un guion o un agente: Claude,
Kimi, GPT…) mire dentro de un modelo de OSIR y cambie sus pesos, como en "Sparks of
Weight-Space Programming" (MIT, 2026) o "Language Models Can Rewrite Their Own Weights"
(arXiv 2611.21885). Nada aquí depende de un modelo ni de quién edita: solo de nombres de
tensor y formas.

- Una **edición** es, por cada matriz W (n×k) que toca, un cambio de rango bajo
  ΔW = A·Bᵀ (A: n×r, B: k×r). Se guarda en un .npz y se aplica en tiempo de ejecución,
  y' = W·x + A·(Bᵀ·x), con los núcleos de `lib/llm/edicion.osir`: los pesos cuantizados no
  se reescriben (una edición pequeña se perdería al volver a cuantizar) y quitar la edición
  es no cargarla.
- `Ganchos` envuelve `m.lin` de un ejecutor ya cargado para aplicar ediciones y **capturar**
  la entrada y la salida de las matrices que se pidan (p. ej. lo que cada MLP escribe en el
  estado residual). Sin ganchos el ejecutor no cambia: ni una comprobación más por token.
- `direccion`, `proyeccion` y `columnas_por_*` construyen ediciones como las publicadas:
  W ← W − α·u·uᵀ·W en un subconjunto de columnas.
- `diferencia` saca la edición entre dos checkpoints (p. ej. el base y uno editado por otro).

    osirc build-lib --threads=N lib/llm/edicion.osir -o build/libllm_edicion.dylib
    python3 engine/edicion.py diferencia BASE.safetensors EDITADO.safetensors -o ed.npz
    python3 engine/edicion.py muestra ed.npz
    python3 engine/qwen35.py --edicion ed.npz "…"
"""

import argparse
import contextlib
import ctypes
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from nucleos import _U64, _ptr  # noqa: E402

FORMATO = 1


# --- Formato ------------------------------------------------------------------------------

class Edicion:
    """{nombre: (A (n, r), Bt (r, k))} en float32, con metadatos libres (origen, fórmula…)."""

    def __init__(self, tensores=None, meta=None):
        self.tensores = dict(tensores or {})
        self.meta = dict(meta or {})

    def añade(self, nombre, a, bt):
        a, bt = np.asarray(a, np.float32), np.asarray(bt, np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if bt.ndim == 1:
            bt = bt[None, :]
        if a.shape[1] != bt.shape[0]:
            raise ValueError(f"{nombre}: A {a.shape} y Bᵀ {bt.shape} no tienen el mismo rango")
        if not (np.isfinite(a).all() and np.isfinite(bt).all()):
            raise ValueError(f"{nombre}: la edición tiene valores no finitos")
        if nombre in self.tensores:  # dos ediciones de la misma matriz se suman: se juntan los factores
            a0, b0 = self.tensores[nombre]
            a, bt = np.concatenate([a0, a], 1), np.concatenate([b0, bt], 0)
        self.tensores[nombre] = (np.ascontiguousarray(a), np.ascontiguousarray(bt))

    def delta(self, nombre):
        a, bt = self.tensores[nombre]
        with np.errstate(all="ignore"):
            return a.astype(np.float64) @ bt.astype(np.float64)

    def guarda(self, path):
        d = {"meta": np.array(json.dumps({"formato": FORMATO, **self.meta}, ensure_ascii=False))}
        for n, (a, bt) in self.tensores.items():
            d["a:" + n], d["bt:" + n] = a, bt
        np.savez(path, **d)

    @classmethod
    def carga(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("formato") != FORMATO:
            raise ValueError(f"{path}: formato {meta.get('formato')}, se espera {FORMATO}")
        e = cls(meta=meta)
        for k in z.files:
            if k.startswith("a:"):
                e.añade(k[2:], z[k], z["bt:" + k[2:]])
        return e

    def resumen(self):
        filas = []
        for n, (a, bt) in sorted(self.tensores.items()):
            cols = int((np.abs(bt).sum(0) > 0).sum())
            filas.append(f"{n}: {a.shape[0]}×{bt.shape[1]}, rango {a.shape[1]}, {cols} columnas tocadas, "
                         f"‖ΔW‖ {np.linalg.norm(self.delta(n)):.4g}")
        return "\n".join(filas)


# --- Construir ediciones ------------------------------------------------------------------

def unidad(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError("dirección nula o no finita")
    return v / n


def direccion(grupo_a, grupo_b):
    """u = unidad(media(a) − media(b)): p. ej. estados de respuestas que se atascan en un
    bucle frente a respuestas que terminan. Cada grupo, (m, d) o lista de vectores."""
    return unidad(np.mean(np.asarray(grupo_a, np.float64), 0) - np.mean(np.asarray(grupo_b, np.float64), 0))


def proyeccion(w, u, alfa, columnas=None):
    """ΔW de W ← W − α·u·uᵀ·W, solo en `columnas` (todas si None). α = 1 quita lo que W
    escribe a lo largo de u; α > 1 lo invierte. Devuelve (A, Bᵀ) de rango 1."""
    u = unidad(u)
    with np.errstate(all="ignore"):  # Accelerate avisa en falso con matmul
        p = u @ np.asarray(w, np.float64)  # (k,) lo que cada columna escribe a lo largo de u
    if columnas is not None:
        m = np.zeros_like(p)
        m[np.asarray(columnas)] = 1
        p = p * m
    return u[:, None].astype(np.float32), (-alfa * p)[None, :].astype(np.float32)


def columnas_por_peso(w, u, n):
    """Las n columnas que más escriben a lo largo de u (|uᵀW|), sin mirar activaciones."""
    with np.errstate(all="ignore"):
        p = unidad(u) @ np.asarray(w, np.float64)
    return np.sort(np.argsort(-np.abs(p))[:n])


def columnas_por_activacion(w, u, entradas, n):
    """Las n columnas con mayor contribución media |x_j·(uᵀW)_j| sobre entradas capturadas
    (m, k) de esa matriz: lo que de verdad se escribe a lo largo de u al ejecutar."""
    with np.errstate(all="ignore"):
        p = unidad(u) @ np.asarray(w, np.float64)
    c = np.abs(np.asarray(entradas, np.float64) * p[None, :]).mean(0)
    return np.sort(np.argsort(-c)[:n])


def columnas_por_contraste(w, u, entradas_a, entradas_b, n):
    """Las n columnas que más suben lo escrito a lo largo de u al pasar del grupo b al a: el mayor
    (uᵀW)_j·(media de x_j en a − media en b), con su signo. Es el criterio de la edición publicada."""
    with np.errstate(all="ignore"):
        p = unidad(u) @ np.asarray(w, np.float64)
    c = p * (np.asarray(entradas_a, np.float64).mean(0) - np.asarray(entradas_b, np.float64).mean(0))
    return np.sort(np.argsort(-c)[:n])


def ajusta(nombre, entradas, salidas, objetivos, rango=1, penalizacion=1e-3):
    """Ajuste local de rango acotado por mínimos cuadrados regularizados.

    Cada fila es un ejemplo. Las salidas son las observadas antes de esta edición.
    No construye ni la matriz de pesos ni la covarianza K×K con pocos ejemplos.
    """
    x, y, t = (np.asarray(z, np.float64) for z in (entradas, salidas, objetivos))
    if (x.ndim != 2 or y.ndim != 2 or t.shape != y.shape or len(x) != len(y)
            or not x.size or not y.size or not all(np.isfinite(z).all() for z in (x, y, t))):
        raise ValueError("se esperan matrices finitas X[M,K], Y[M,N] y objetivo[M,N] no vacías")
    if not isinstance(rango, (int, np.integer)) or not 1 <= rango <= min(x.shape[1], y.shape[1]):
        raise ValueError("rango fuera de las dimensiones de la matriz")
    if not np.isfinite(penalizacion) or penalizacion <= 0:
        raise ValueError("la penalización debe ser positiva y finita")
    # Completar el cuadrado en la base de X convierte el problema en una SVD truncada.
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    escala = np.hypot(s, np.sqrt(penalizacion))
    with np.errstate(all="ignore"):
        z = ((t - y).T @ u) * (s / escala)
        a, d, b = np.linalg.svd(z, full_matrices=False)
        bt = (b[:rango] / escala) @ vt
    ed = Edicion(meta={"origen": "ajuste local", "ejemplos": len(x), "penalizacion": float(penalizacion)})
    ed.añade(nombre, a[:, :rango] * d[:rango], bt)
    return ed


def agrupa(w, grupos):
    """Extrae los bloques diagonales contiguos para groups(G). Descarta las demás conexiones."""
    w = np.asarray(w, np.float32)
    if w.ndim != 2 or not w.size or not isinstance(grupos, (int, np.integer)) or grupos < 1:
        raise ValueError("se espera una matriz y un número positivo de grupos")
    n, k = w.shape
    if n % grupos or k % grupos:
        raise ValueError("los grupos deben dividir ambas dimensiones")
    bloques = w.reshape(grupos, n // grupos, grupos, k // grupos)
    i = np.arange(grupos)
    return np.ascontiguousarray(bloques[i, :, i, :].reshape(n, k // grupos))


def factoriza(d, tol=1e-3, rango_max=16):
    """(A, Bᵀ, residuo relativo) con los valores singulares de d por encima de tol·s₀."""
    d = np.asarray(d, np.float64)
    cols = np.flatnonzero(np.abs(d).sum(0) > 0)
    if not len(cols):
        return None
    with np.errstate(all="ignore"):
        u, s, vt = np.linalg.svd(d[:, cols], full_matrices=False)
    r = int(min(rango_max, max(1, (s > tol * s[0]).sum())))
    bt = np.zeros((r, d.shape[1]))
    bt[:, cols] = vt[:r]
    a = u[:, :r] * s[:r]
    with np.errstate(all="ignore"):
        res = np.linalg.norm(d - a @ bt) / np.linalg.norm(d)
    return a.astype(np.float32), bt.astype(np.float32), float(res)


def a_float(t, dtype):
    t = np.asarray(t)
    if dtype == "BF16":
        return (t.astype(np.uint32) << 16).view(np.float32)
    return t.astype(np.float32)


def nombre_comun(n):
    """Nombre de Hugging Face al de los ficheros de OSIR: sin prefijo del modelo ni .weight."""
    for p in ("model.language_model.", "model."):
        if n.startswith(p):
            n = n[len(p):]
            break
    return n[:-len(".weight")] if n.endswith(".weight") else n


def diferencia(base, editado, tol=1e-3, rango_max=16, informe=print):
    """Edición entre dos checkpoints con la misma lista de tensores (Safetensors o Checkpoint
    de engine/pesos.py). Solo matrices; si cambia otra cosa, se avisa y no se incluye."""
    e = Edicion(meta={"origen": "diferencia", "base": getattr(base, "path", getattr(base, "dir", "")),
                      "editado": getattr(editado, "path", getattr(editado, "dir", ""))})
    for n in sorted(set(base.names()) & set(editado.names())):
        tb, te = base.tensor(n), editado.tensor(n)
        if tb.shape != te.shape:
            raise ValueError(f"{n}: forma {tb.shape} frente a {te.shape}")
        if np.array_equal(tb, te):
            continue
        d = a_float(te, editado.dtype(n)).astype(np.float64) - a_float(tb, base.dtype(n))
        if d.ndim != 2:
            informe(f"[edicion] {n}: cambia pero no es una matriz {d.shape}; no se incluye")
            continue
        f = factoriza(d, tol, rango_max)
        a, bt, res = f
        e.añade(nombre_comun(n), a, bt)
        informe(f"[edicion] {n}: rango {a.shape[1]}, residuo relativo {res:.2e}, "
                f"‖ΔW‖/‖W‖ {np.linalg.norm(d) / np.linalg.norm(a_float(tb, base.dtype(n))):.4f}")
    return e


# --- Aplicar y capturar --------------------------------------------------------------------

def mapa_qwen35(m):
    """{nombre: (matriz del ejecutor, primera fila, filas)} de engine/qwen35.py. Las matrices
    que el ejecutor junta por filas (gate+up, q+k+v…) se dan como trozos de la juntada."""
    cdim = 2 * m.nk * m.dk + m.nv * m.dv
    r = {}
    for i, L in enumerate(m.capas):
        f = L["gu"].shape[0] // 2
        p = f"layers.{i}."
        r[p + "mlp.down_proj"] = (L["down"], 0, L["down"].shape[0])
        r[p + "mlp.gate_proj"] = (L["gu"], 0, f)
        r[p + "mlp.up_proj"] = (L["gu"], f, f)
        if "out" in L:
            r[p + "gdn.out_proj"] = r[p + "linear_attn.out_proj"] = (L["out"], 0, L["out"].shape[0])
            off = 0
            for parte, n in (("in_proj_qkv", cdim), ("in_proj_z", m.nv * m.dv), ("in_proj_b", m.nv), ("in_proj_a", m.nv)):
                r[p + "gdn." + parte] = r[p + "linear_attn." + parte] = (L["qkvzba"], off, n)
                off += n
        else:
            r[p + "attn.o_proj"] = r[p + "self_attn.o_proj"] = (L["o"], 0, L["o"].shape[0])
            off = 0
            for parte, n in (("q_proj", m.h * 2 * m.dh), ("k_proj", m.hkv * m.dh), ("v_proj", m.hkv * m.dh)):
                r[p + "attn." + parte] = r[p + "self_attn." + parte] = (L["qkv"], off, n)
                off += n
    r["lm_head"] = (m.lm_head, 0, m.lm_head.shape[0])
    return r


class Nucleos:
    """llm_lowrank_proj y llm_lowrank_add de lib/llm/edicion.osir."""

    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.llm_lowrank_proj.restype = None
        self.lib.llm_lowrank_add.restype = None

    def aplica(self, y, x, a, bt):
        """y + A·(Bᵀ·x), en un vector (1D) o lote de filas (2D) nuevo."""
        r, k = bt.shape
        if x.ndim == 2:
            if y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[1] != k or a.shape != (y.shape[1], r):
                raise ValueError(f"formas: x {x.shape}, A {a.shape}, Bᵀ {bt.shape}, y {y.shape}")
            o = np.empty_like(y)
            t = np.empty(r, np.float32)
            for idx in range(x.shape[0]):
                xi = np.ascontiguousarray(x[idx], np.float32)
                yi = np.ascontiguousarray(y[idx], np.float32)
                self.lib.llm_lowrank_proj(*_ptr(xi, np.float32), *_ptr(bt, np.float32), *_ptr(t, np.float32), _U64(k))
                self.lib.llm_lowrank_add(*_ptr(yi, np.float32), *_ptr(a, np.float32), *_ptr(t, np.float32),
                                         *_ptr(o[idx], np.float32), _U64(r))
            return o
        if x.shape != (k,) or y.ndim != 1 or a.shape != (y.shape[0], r):
            raise ValueError(f"formas: x {x.shape}, A {a.shape}, Bᵀ {bt.shape}, y {y.shape}")
        t = np.empty(r, np.float32)
        self.lib.llm_lowrank_proj(*_ptr(x, np.float32), *_ptr(bt, np.float32), *_ptr(t, np.float32), _U64(k))
        o = np.empty_like(y)
        self.lib.llm_lowrank_add(*_ptr(y, np.float32), *_ptr(a, np.float32), *_ptr(t, np.float32),
                                 *_ptr(o, np.float32), _U64(r))
        return o


class Ganchos:
    """Ediciones y capturas sobre un ejecutor cargado (`m.lin(x, matriz)` y un mapa de
    nombres). Mientras está puesto, `m.lin` pasa por aquí; `quita()` lo deja como estaba.

    Con el ejecutor por planes (`m.motor`, engine/qwen35_gpu.py y engine/lote_gpu.py), las
    ediciones entran en el plan del paso con `motor.pon_ediciones` (también en el lote de la
    GPU; la biblioteca tiene que llevar lib/llm/edicion.osir). Capturar, por ahora, solo con el
    ejecutor de CPU (`Qwen35`).
    """

    def __init__(self, m, mapa, nucleos=None):
        self.m, self.mapa, self.nuc = m, mapa, nucleos
        self.por_matriz = {}  # id(matriz) -> [(primera fila, filas, A, Bᵀ)]
        self.sondas = {}
        self.capturas = {}  # id(matriz) -> [(nombre, primera fila, filas, lista)]
        self.motor = getattr(m, "motor", None)  # ejecutor por planes: las ediciones van al plan
        self._plan = []
        if self.motor is None:
            self._previa = m.__dict__.get("lin")  # por si otro ya lo había envuelto
            self._base = m.lin
            m.lin = self._lin

    def quita(self):
        if self.motor is not None:
            self.sin_ediciones()
            return
        if self._previa is None:
            del self.m.__dict__["lin"]
        else:
            self.m.lin = self._previa

    def _busca(self, nombre):
        if nombre not in self.mapa:
            raise KeyError(f"{nombre}: el ejecutor no tiene esa matriz")
        return self.mapa[nombre]

    def edita(self, edicion):
        if self.nuc is None and self.motor is None:
            raise ValueError("editar necesita los núcleos de lib/llm/edicion.osir")
        nuevas = []
        for n, (a, bt) in edicion.tensores.items():
            mat, off, filas = self._busca(n)
            if a.shape[0] != filas or bt.shape[1] != mat.shape[1]:
                raise ValueError(f"{n}: la edición es {a.shape[0]}×{bt.shape[1]} y la matriz {filas}×{mat.shape[1]}")
            nuevas.append((mat, off, filas, a, bt))
        if self.motor is not None:
            self._plan += nuevas
            self.motor.pon_ediciones(self._plan)
            return
        for mat, off, filas, a, bt in nuevas:
            self.por_matriz.setdefault(id(mat), []).append((off, filas, a, bt))

    def sin_ediciones(self):
        self.por_matriz = {}
        if self.motor is not None and self._plan:
            self._plan = []
            self.motor.pon_ediciones([])

    @contextlib.contextmanager
    def captura(self, nombres, entrada=True, salida=True):
        """Guarda, en cada llamada a esas matrices, su entrada y su salida (ya editada)."""
        if self.motor is not None:
            raise NotImplementedError("capturar con el ejecutor por planes aún no: usa Qwen35 (CPU)")
        cap = {n: [] for n in nombres}
        puestas = []
        for n in nombres:
            mat, off, filas = self._busca(n)
            reg = (n, off, filas, cap[n], entrada, salida)
            self.capturas.setdefault(id(mat), []).append(reg)
            puestas.append((id(mat), reg))
        try:
            yield cap
        finally:
            for k, reg in puestas:
                self.capturas[k].remove(reg)
                if not self.capturas[k]:
                    del self.capturas[k]

    def observa(self, nombre, fila, recibe):
        """Llama a recibe(entrada, pesos efectivos, salida) por paso hasta quitar los ganchos."""
        if self.motor is not None:
            raise NotImplementedError("la observación requiere el ejecutor CPU")
        mat, off, filas = self._busca(nombre)
        if not 0 <= fila < filas:
            raise ValueError(f"{nombre}: fila fuera de 0..{filas - 1}")
        i = off + fila
        if isinstance(mat, np.ndarray):
            w = mat[i].astype(np.float32)
        else:
            from cuantiza import dequant_q4b
            w = dequant_q4b(mat, [i])[0]
        self.sondas.setdefault(id(mat), []).append((i, w, recibe))

    def _lin(self, x, mat):
        y = self._base(x, mat)
        ed = self.por_matriz.get(id(mat))
        es_2d = x.ndim == 2
        if ed:
            x32 = np.ascontiguousarray(x, np.float32)
            for off, filas, a, bt in ed:
                if es_2d:
                    y[:, off:off + filas] = self.nuc.aplica(
                        np.ascontiguousarray(y[:, off:off + filas], np.float32), x32, a, bt)
                else:
                    y[off:off + filas] = self.nuc.aplica(
                        np.ascontiguousarray(y[off:off + filas], np.float32), x32, a, bt)
        for i, base, recibe in self.sondas.get(id(mat), ()):
            w = base.copy()
            for off, filas, a, bt in ed or ():
                if off <= i < off + filas:
                    w += a[i - off] @ bt
            if es_2d:
                for row in range(x.shape[0]):
                    recibe(np.array(x[row], np.float32), w, float(y[row, i]))
            else:
                recibe(np.array(x, np.float32), w, float(y[i]))
        self._captura(x, mat, y)
        return y

    def _captura(self, x, mat, y):
        cs = self.capturas.get(id(mat))
        if cs:
            es_2d = y.ndim == 2
            for _, off, filas, lista, ent, sal in cs:
                ys = y[:, off:off + filas] if es_2d else y[off:off + filas]
                lista.append((np.array(x, np.float32) if ent else None,
                              ys.copy() if sal else None))


def aplica(m, ediciones, lib=None):
    """Pone las ediciones (rutas o Edicion) en un ejecutor de Qwen3.5 ya creado, de CPU
    (`lib`: lib/llm/edicion.osir compilada) o de GPU (sus núcleos van en su biblioteca).
    Devuelve los Ganchos: `quita()` lo deja como estaba y `sin_ediciones()` las quita."""
    g = Ganchos(m, mapa_qwen35(m), None if hasattr(m, "motor") else Nucleos(lib))
    for e in ([ediciones] if isinstance(ediciones, (str, Edicion)) else ediciones):
        g.edita(Edicion.carga(e) if isinstance(e, str) else e)
    return g


# --- Interpretar: capturar activaciones de textos y sacar direcciones ------------------------

def respuesta(texto):
    """El contenido del último \\boxed{…} (con llaves anidadas); si no hay, el último número."""
    i = texto.rfind("\\boxed{")
    if i >= 0:
        j, prof = i + len("\\boxed{"), 1
        k = j
        while k < len(texto) and prof:
            prof += {"{": 1, "}": -1}.get(texto[k], 0)
            k += 1
        texto = texto[j:k - 1]
    nums = re.findall(r"-?[\d,]*\.?\d+", texto.replace("$", "").replace("{,}", ","))
    for n in reversed(nums):
        try:
            return float(n.replace(",", ""))
        except ValueError:
            continue
    return None


def filtra(filas, filtro):
    """Filas de un JSONL que cumplen «campo=valor,campo=valor» (valores en JSON: true, 3, "x")."""
    conds = []
    for par in filter(None, (filtro or "").split(",")):
        k, v = par.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        conds.append((k.strip(), v))
    return [f for f in filas if all(f.get(k) == v for k, v in conds)]


def escrituras(m, g, textos, nombres, ventana=(0, 256)):
    """Para cada texto ({"prompt": ids, "gen": ids}), la media de la entrada y de la salida de
    cada matriz de `nombres` sobre los tokens gen[ventana]: lo que la matriz lee y lo que
    escribe mientras el modelo «dice» ese trozo. El modelo procesa el texto tal cual (sin
    muestrear) y queda vacío al terminar. Devuelve {nombre: (entradas (t, k), salidas (t, n))}."""
    r = {n: ([], []) for n in nombres}
    a, b = ventana
    def paso(t):
        m.paso(t, logits=False)
    for f in textos:
        gen = list(f["gen"])[a:b]
        if not gen:
            continue
        m.reinicia()
        for t in list(f["prompt"]) + list(f["gen"])[:a]:
            paso(t)
        with g.captura(nombres) as cap:
            for t in gen:
                paso(t)
        for n in nombres:
            r[n][0].append(np.mean([e for e, _ in cap[n]], 0))
            r[n][1].append(np.mean([s for _, s in cap[n]], 0))
    m.reinicia()
    return {n: (np.array(e), np.array(s)) for n, (e, s) in r.items()}


def estados(m, g, textos, nombres):
    """Como `escrituras`, sobre todo `gen` y con el estado residual a la salida de cada capa.
    Lee por bloques, con los mismos bits que token a token.

    Devuelve ({nombre: (entradas (t, k), salidas (t, n))}, residual (t, capas, d))."""
    r, residual = {n: ([], []) for n in nombres}, []
    for f in textos:
        ids, a = list(f["prompt"]) + list(f["gen"]), len(f["prompt"])
        m.reinicia()
        with g.captura(nombres) as cap:
            h = np.concatenate([m.bloque(ids[i:i+32], range(len(m.capas)), logits=False)[1]
                                for i in range(0, len(ids), 32)])
        residual.append(h[a:].astype(np.float64).mean(0))
        for n in nombres:
            for k in (0, 1):
                r[n][k].append(np.concatenate([np.atleast_2d(c[k]) for c in cap[n]])[a:].astype(np.float64).mean(0))
    m.reinicia()
    return {n: (np.array(x), np.array(y)) for n, (x, y) in r.items()}, np.array(residual)


def separacion(pa, pb):
    """AUC: probabilidad de que un texto del grupo A proyecte más que uno del B (1 = separa
    del todo; 0,5 = nada). Con pocos textos, contrastar en un conjunto aparte."""
    pa, pb = np.asarray(pa)[:, None], np.asarray(pb)[None, :]
    return float((pa > pb).mean() + 0.5 * (pa == pb).mean())


def pesos_de(directorio, nombre):
    """La matriz descuantizada de un modelo preparado por OSIR (Q4B: .qs/.sc/.zp)."""
    from cuantiza import Q4B, dequant_q4b
    b = os.path.join(directorio, nombre)
    return dequant_q4b(Q4B(qs=np.load(b + ".qs.npy"), sc=np.load(b + ".sc.npy"), zp=np.load(b + ".zp.npy")))


# --- Línea de órdenes ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="orden", required=True)
    d = sub.add_parser("diferencia", help="edición entre dos .safetensors o directorios de checkpoint")
    d.add_argument("base")
    d.add_argument("editado")
    d.add_argument("-o", "--salida", required=True)
    d.add_argument("--tol", type=float, default=1e-3, help="valores singulares por encima de tol·s₀")
    d.add_argument("--rango-max", type=int, default=16)
    s = sub.add_parser("muestra", help="qué matrices toca una edición")
    s.add_argument("edicion")
    r = sub.add_parser("direccion", help="dirección que separa dos grupos de textos en lo que escriben unas matrices")
    r.add_argument("--textos", required=True, help="JSONL con prompt y gen (p. ej. de engine/bench/edicion_pareada.py)")
    r.add_argument("--grupo-a", required=True, help="filtro, p. ej. 'cond=\"base\",termino=false'")
    r.add_argument("--grupo-b", required=True)
    r.add_argument("--tensores", required=True, help="nombres separados por comas, p. ej. layers.15.mlp.down_proj")
    r.add_argument("--ventana", default="0:256", help="tokens de gen que se miran, inicio:fin")
    r.add_argument("--max-textos", type=int, default=16, help="por grupo")
    r.add_argument("-o", "--salida", required=True)
    c = sub.add_parser("construye", help="edición W ← W − α·u·uᵀ·W a partir de una dirección")
    c.add_argument("--direcciones", required=True, help="npz de «direccion»")
    c.add_argument("--tensor", action="append", required=True)
    c.add_argument("--alfa", type=float, default=1.0)
    c.add_argument("--columnas", type=int, default=0, help="solo las N columnas más implicadas (0: todas)")
    c.add_argument("--criterio", choices=("activacion", "peso"), default="activacion")
    c.add_argument("-o", "--salida", required=True)
    for x in (r, c):
        x.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    r.add_argument("--gemv", default="build/libllm_gemv" + (".dylib" if sys.platform == "darwin" else ".so"))
    r.add_argument("--decode", default="build/libllm_decode" + (".dylib" if sys.platform == "darwin" else ".so"))
    a = ap.parse_args()
    if a.orden == "direccion":
        from qwen35 import Qwen35
        filas = [json.loads(ln) for ln in open(a.textos)]
        ga, gb = filtra(filas, a.grupo_a)[:a.max_textos], filtra(filas, a.grupo_b)[:a.max_textos]
        if not ga or not gb:
            raise SystemExit(f"grupos vacíos: A {len(ga)}, B {len(gb)}")
        nombres = a.tensores.split(",")
        ini, fin = (int(v) for v in a.ventana.split(":"))
        m = Qwen35(a.modelo, a.gemv, a.decode)
        g = Ganchos(m, mapa_qwen35(m))
        ea, eb = escrituras(m, g, ga, nombres, (ini, fin)), escrituras(m, g, gb, nombres, (ini, fin))
        g.quita()
        out = {"meta": np.array(json.dumps({"textos": a.textos, "grupo_a": a.grupo_a, "grupo_b": a.grupo_b,
                                            "ventana": a.ventana, "n_a": len(ga), "n_b": len(gb)}))}
        for n in nombres:
            u = direccion(ea[n][1], eb[n][1])
            pa, pb = ea[n][1] @ u, eb[n][1] @ u
            out["u:" + n] = u.astype(np.float32)
            out["entradas:" + n] = np.concatenate([ea[n][0], eb[n][0]]).astype(np.float32)
            print(f"{n}: A {len(pa)} textos, proyección media {pa.mean():+.4f}; B {len(pb)}, {pb.mean():+.4f}; "
                  f"AUC {separacion(pa, pb):.2f} (sobre los mismos textos)")
        np.savez(a.salida, **out)
        return
    if a.orden == "construye":
        z = np.load(a.direcciones)
        e = Edicion(meta={"origen": "construye", "direcciones": a.direcciones, "alfa": a.alfa,
                          "columnas": a.columnas, "criterio": a.criterio})
        for n in a.tensor:
            u, w = z["u:" + n].astype(np.float64), pesos_de(a.modelo, n)
            cols = None
            if a.columnas:
                cols = (columnas_por_activacion(w, u, z["entradas:" + n], a.columnas) if a.criterio == "activacion"
                        else columnas_por_peso(w, u, a.columnas))
            e.añade(n, *proyeccion(w, u, a.alfa, cols))
        e.guarda(a.salida)
        print(e.resumen())
        return
    if a.orden == "diferencia":
        from pesos import Checkpoint, Safetensors

        def abre(p):
            return Checkpoint(p) if os.path.isdir(p) else Safetensors(p)
        e = diferencia(abre(a.base), abre(a.editado), a.tol, a.rango_max)
        e.guarda(a.salida)
        print(e.resumen())
    else:
        e = Edicion.carga(a.edicion)
        print(json.dumps(e.meta, ensure_ascii=False))
        print(e.resumen())


if __name__ == "__main__":
    main()
