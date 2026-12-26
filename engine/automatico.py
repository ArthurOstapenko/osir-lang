"""Elige cómo ejecutar un modelo midiendo el token completo de cada forma, y se queda con la más rápida.

Lo normal es que gane la GPU cuando el modelo cabe entero en ella; la medida lo confirma y decide
en los demás casos. El runtime reparte cada producto por separado, así que no ve lo que cuesta ir
y volver entre la CPU y la GPU a lo largo del token. Aquí se compara el token entero. La medida
tarda unos segundos; su resultado se guarda y vale mientras no cambien la GPU, las bibliotecas, el
modelo ni el contexto.

El fichero es $OSIR_AUTOMATICO o ~/.osir/automatico.json; se puede borrar sin perder nada.
OSIR_LOTE=0 u OSIR_DISPOSITIVO=cpu dejan fuera la GPU.
"""

import ctypes
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from collections import namedtuple

import numpy as np

Gpu = namedtuple("Gpu", "nombre libre total")
MARGEN = 512 << 20  # memoria de GPU que se deja libre: el driver, los núcleos y el paso de datos
NOMBRES = {"gpu": "el token entero en la GPU", "productos": "solo los productos en la GPU",
           "cpu": "todo en la CPU", "paneles": "todo en la CPU, con los pesos en paneles"}


class NoCabe(Exception):
    """La forma necesita `falta` bytes de GPU y no los hay."""

    def __init__(self, falta):
        super().__init__(f"hacen falta {falta} bytes de GPU")
        self.falta = falta


def reparte(lib_path):
    """¿Es una biblioteca --target=auto, que reparte entre la CPU y la GPU?"""
    return hasattr(ctypes.CDLL(lib_path), "osir_rt_lote_inicio")


def gpu(lib):
    """La GPU que usa la biblioteca (nombre y bytes libres y totales; 0 si no se saben), o None."""
    if os.environ.get("OSIR_LOTE") == "0" or os.environ.get("OSIR_DISPOSITIVO") == "cpu":
        return None
    f = getattr(lib, "osir_rt_gpu", None)
    if f is None:  # una biblioteca anterior a osir_rt_gpu: que decida la medida
        return Gpu("GPU sin identificar", 0, 0) if hasattr(lib, "osir_rt_lote_inicio") else None
    f.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    f.restype = ctypes.c_int
    nombre, libre, total = ctypes.create_string_buffer(256), ctypes.c_uint64(), ctypes.c_uint64()
    if f(nombre, 256, ctypes.byref(libre), ctypes.byref(total)):
        return None
    return Gpu(nombre.value.decode("utf-8", "replace"), libre.value, total.value)


def cabe(falta, g):
    """¿Caben `falta` bytes? Si el driver no dice cuánto queda, que decida la medida."""
    return not g.total or falta + MARGEN <= g.libre


def ruta():
    return os.path.expanduser(os.environ.get("OSIR_AUTOMATICO") or "~/.osir/automatico.json")


def clave(g, libs, modelo, **resto):
    h = hashlib.sha256()
    for p in (*libs, os.path.join(modelo, "config.json")):
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    equipo = [g and g.nombre, g and g.total, platform.machine(), platform.processor(), os.cpu_count()]
    h.update(json.dumps([equipo, resto], sort_keys=True).encode())
    return h.hexdigest()[:24]


def _lee(p):
    try:
        with open(p) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _guarda(p, k, v):
    try:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        d = {**_lee(p), k: v}
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p) or ".", prefix=".automatico-")
        with os.fdopen(fd, "w") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        os.replace(tmp, p)
    except OSError as e:
        print(f"[auto] no se guarda la medida: {e}", file=sys.stderr)


def mide(m, tope=None, calienta=(8, 40), segundos=3.0, pasos=7):
    """Mediana de ms por token de `m` a mitad de su contexto, con la caché KV a cero (vale para el
    tiempo, no para el resultado). Los primeros pasos no cuentan: suben los pesos a la GPU y el
    reparto de cada producto está probando. Son `calienta` como mínimo y como máximo, y dentro de
    eso los que quepan en `segundos`. Si ningún paso baja del triple de `tope` (la más rápida hasta
    ahora), no hace falta medirla mejor. Deja `m` como recién creado."""
    n = min(calienta[1] + pasos, m.contexto)
    m.reinicia()
    m.pos = min(m.contexto // 2, m.contexto - n)
    ts, inicio, faltan = [], time.perf_counter(), None
    for t in range(n):
        t0 = time.perf_counter()
        if faltan is None and (t >= n - pasos or t >= calienta[0] and t0 - inicio >= segundos):
            faltan = pasos
        m.paso(t)
        ts.append(time.perf_counter() - t0)
        if tope is not None and t >= 4 and min(ts[2:]) * 1e3 > 3 * tope:
            break
        if faltan is not None:
            faltan -= 1
            if not faltan:
                break
    m.reinicia()
    return float(np.median(ts[2:][-pasos:])) * 1e3


def _vale(v, formas, g):
    """¿Sirve la medida guardada? No, si es de otras formas o ahora cabe algo que no cabía."""
    if not (isinstance(v, dict) and isinstance(v.get("ms"), dict) and v["ms"]):
        return False
    fuera = v.get("no_cabe") or {}
    return set(v["ms"]) | set(fuera) == set(formas) and not any(cabe(f, g) for f in fuera.values())


def elige(k, formas, g, remide=False):
    """`formas`: nombre -> función que da el modelo listo para medir, o lanza NoCabe. Devuelve el
    nombre de la más rápida, su modelo, los ms de cada una, lo que no cabía y si la medida es de
    ahora. `k` es su sitio en el fichero."""
    p = ruta()
    v = _lee(p).get(k)
    if not remide and _vale(v, formas, g):
        ms, no_cabe = dict(v["ms"]), dict(v.get("no_cabe") or {})
        for n in sorted(ms, key=ms.get):
            try:
                return n, formas[n](), ms, no_cabe, False
            except NoCabe as e:  # otro proceso ocupa ahora la GPU: la siguiente
                no_cabe[n] = e.falta
                del ms[n]
    hechos, no_cabe = {}, {}
    for n, f in formas.items():
        try:
            hechos[n] = f()
        except NoCabe as e:
            no_cabe[n] = e.falta
    if len(hechos) == 1:
        (n, m), = hechos.items()
        return n, m, {}, no_cabe, True
    ms = {}
    for n, m in hechos.items():
        ms[n] = mide(m, min(ms.values(), default=None))
    _guarda(p, k, {"ms": ms, "no_cabe": no_cabe, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")})
    modo = min(ms, key=ms.get)
    for n, m in hechos.items():
        if n != modo and hasattr(m, "cierra"):  # los pesos se quedan en la GPU si el elegido los usa
            m.cierra(pesos=modo not in ("gpu", "productos"))
    return modo, hechos[modo], ms, no_cabe, True


def abre(formas, g, libs, modelo, remide=False, **resto):
    """El modelo en su forma más rápida, y una línea en stderr que dice cuál y por qué."""
    modo, m, ms, no_cabe, nueva = elige(clave(g, libs, modelo, **resto), formas, g, remide)
    motivo = ["no hay GPU"] if g is None else []
    motivo += [f"{NOMBRES[n]} no cabe: pide {f / 2**30:.1f} GiB y la {g.nombre} tiene {g.libre / 2**30:.1f} libres"
               for n, f in no_cabe.items()]
    motivo += [f"{NOMBRES[n]}, {t:.3g} ms/token" for n, t in ms.items()]
    print(f"[auto] {NOMBRES[modo]}: {'; '.join(motivo)}{'' if nueva else ' (medido antes)'}", file=sys.stderr)
    return m
