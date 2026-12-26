"""Los pesos de un modelo en un solo fichero, ya juntos por tipo y alineados: se usan desde el fichero, sin copiarlos.

    python3 engine/preparado.py ~/modelos/glimmer-int4                # escribe ~/modelos/glimmer-int4/preparado.pesos
    python3 engine/preparado.py ~/modelos/glimmer-int4 --comprueba    # lo lee entero y dice si está bien

Vale para Glimmer 1.5, sus borradores DFlash y Qwen3.5. El fichero ocupa casi lo mismo que el modelo, así que solo se escribe si se
pide. Después el modelo lo usa solo, mientras los originales sean los mismos; con `OSIR_PREPARADO=0`, no.

El formato, las comprobaciones y la lectura por delante están en lib/llm/pesos.osir. Aquí se decide qué tensor va en cada sitio. Plan:
docs/41, fase 4.
"""

import argparse
import ctypes as C
import hashlib
import json
import mmap
import os
import shutil
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuantiza import Q4B, Q4F  # noqa: E402
from pesos import _memoria  # noqa: E402

NOMBRE = "preparado.pesos"
MAGIA, VERSION, HOJA = int.from_bytes(b"OSIRPES1", "little"), 1, 65536
Q4F_, Q4B_, BF16, F32, FINOS = 1, 2, 3, 4, 5  # Las clases de tensor.
TIPOS = {1: np.dtype(np.uint8), 2: np.dtype(np.uint32), 3: np.dtype(np.float16), 4: np.dtype(np.float32), 5: np.dtype(np.uint16)}
FALLOS = {1: "no se puede leer", 2: "no es un fichero de pesos de OSIR", 3: "es de otra versión", 4: "está cortado o le sobra algo",
          5: "la cabecera está estropeada", 6: "el índice no cuadra con el fichero", 7: "los pesos originales han cambiado desde que se preparó",
          8: "hay pesos estropeados"}


def une(piezas):
    """Las piezas de un tensor, juntas por filas."""
    if len(piezas) == 1:
        return piezas[0]
    if isinstance(piezas[0], np.ndarray):
        return np.concatenate(piezas)
    return type(piezas[0])(*(np.ascontiguousarray(np.concatenate([getattr(p, c) for p in piezas])) for c in ("qs", "sc", "zp")))


def huella(ficheros):
    """Un número que cambia si cambia alguno de los ficheros: por su nombre, su tamaño y su fecha. 0 si ya no hay ninguno."""
    h, hay = hashlib.blake2b(digest_size=8), False
    for f in sorted(ficheros):
        try:
            s = os.stat(f)
        except FileNotFoundError:
            continue
        hay = True
        h.update(f"{os.path.basename(f)}\0{s.st_size}\0{s.st_mtime_ns}\0".encode())
    return int.from_bytes(h.digest(), "little") | 1 if hay else 0


def _funciones(lib):
    """Las de lib/llm/pesos.osir, o None si la biblioteca es de antes."""
    lib = lib if isinstance(lib, C.CDLL) else C.CDLL(os.path.abspath(os.fspath(lib)))
    if not hasattr(lib, "pe_mira"):
        return None
    P, L, U, I = C.c_void_p, C.c_int64, C.c_uint64, C.c_int32
    for nombre, args, sale in (("pe_mira", [I, U, P, L], None), ("pe_comprueba", [I, P, L], None), ("pe_suma", [P, L], U), ("pe_tramo", [P, L, U, U], U), ("pe_adelanta", [I, U, U, P, L], U)):
        f = getattr(lib, nombre)
        f.argtypes, f.restype = args, sale
    return lib


def _llama(f, *numeros):
    res = np.zeros(2, np.uint64)
    f(*numeros, res.ctypes.data, 2)
    return int(res[0]), int(res[1])


class DelModelo:
    """Lee cada tensor de los ficheros originales y junta sus piezas."""

    def __call__(self, nombre, carga, aparte=False):
        return une(carga())

    def espera(self):
        pass


class Apunta:
    """Para preparar: apunta qué tensores pide el modelo y en qué orden. Las piezas se leen al escribirlas."""

    def __init__(self):
        self.todos = []

    def __call__(self, nombre, carga, aparte=False):
        self.todos.append((nombre, carga, aparte))

    def espera(self):
        pass


class Preparado:
    """Los tensores de un fichero ya preparado: vistas de solo lectura, sin copiar nada."""

    def __init__(self, ruta, lib, original=0):
        self.ruta, self.lib, self._hilo = ruta, _funciones(lib), None
        if self.lib is None:
            raise ValueError("la biblioteca no trae lib/llm/pesos.osir: hay que volver a construirla")
        with open(ruta, "rb") as f:
            falla, cab = _llama(self.lib.pe_mira, f.fileno(), original)
            if falla:
                raise ValueError(f"{ruta}: {FALLOS[falla]}")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._fd = os.dup(f.fileno())
        p = np.frombuffer(self._mm, np.uint64, cab // 8)
        self.modelo, nz, nt, nb = (int(x) for x in p[9:13])
        zonas = p[16:16 + 8 * nz].reshape(nz, 8)
        self.juntos = min((int(z[0]) for z in zonas if z[4]), default=len(self._mm))  # Hasta aquí, lo que se usa entero.
        self.zonas = [np.frombuffer(self._mm, TIPOS[int(t)], int(n) // TIPOS[int(t)].itemsize, int(a)) for a, n, t in zonas[:, :3]]
        fichas = p[16 + 8 * nz:][:8 * nt].reshape(nt, 8)
        nombres = p[16 + 8 * (nz + nt):].tobytes()[:nb]
        self.fichas = {nombres[int(t[5]):int(t[5] + t[6])].decode(): t for t in fichas}

    def __del__(self):
        if getattr(self, "_fd", None) is not None:
            self.espera()
            os.close(self._fd)

    def adelanta(self):
        """Empieza a traer el fichero a la caché del sistema, en otro hilo. Como en `Checkpoint.adelanta`: solo donde se ha medido, el
        Mac, o con `OSIR_ADELANTA=1`, y si cabe en media RAM. De las zonas de `aparte` solo se leen filas sueltas: no se adelantan."""
        modo = os.environ.get("OSIR_ADELANTA", "1" if sys.platform == "darwin" else "0")
        if modo != "0" and self._hilo is None and self.juntos <= _memoria() // 2:
            v = np.zeros(1, np.uint8)
            self._hilo = threading.Thread(target=lambda: self.lib.pe_adelanta(self._fd, 0, self.juntos, v.ctypes.data, 1), name="osir-pesos", daemon=True)
            self._hilo.start()

    def espera(self):
        """Vuelve cuando se ha acabado de leer por delante."""
        if self._hilo is not None:
            self._hilo.join()

    def __call__(self, nombre, carga=None, aparte=False):
        if nombre not in self.fichas:
            raise ValueError(f"{self.ruta}: no tiene {nombre}; hay que volver a prepararlo")
        clase, z, de, a, b, _, _, c = (int(x) for x in self.fichas[nombre])
        if clase in (BF16, F32, FINOS):
            forma = [n for n in (a, b, c) if n]
            return self.zonas[z][de:de + int(np.prod(forma))].reshape(forma)
        n, cada = a * b // 8, 32 if clase == Q4F_ else 4
        qs = self.zonas[z][de:de + n].view(np.uint8).reshape(a, -1)
        sc, zp = (self.zonas[z + k][de // cada:(de + n) // cada].reshape(a, -1) for k in (1, 2))
        m = (Q4F if clase == Q4F_ else Q4B)(qs, sc, zp)
        m.zonas = self.zonas[z:z + 3]
        if clase == Q4B_:
            m.zp4 = self.zonas[z + 3][de // 8:(de + n) // 8].reshape(a, -1)  # Los ceros como los piden los núcleos de la GPU.
            if f"{nombre}.finos" in self.fichas:
                m.finos = self(f"{nombre}.finos").view(np.uint8)
        return m


def abre(directorio, lib, originales):
    """De dónde salen los tensores del modelo: de su fichero preparado, si lo hay y vale, o de los originales."""
    ruta = os.path.join(directorio, NOMBRE)
    if os.environ.get("OSIR_PREPARADO", "1") == "0" or not os.path.exists(ruta):
        return DelModelo()
    original = huella(originales)
    try:
        pre = Preparado(ruta, lib, original)
    except ValueError as e:
        if not original:
            raise
        print(f"[pesos] {e}. Se usan los originales; se arregla con: python3 engine/preparado.py {directorio}", file=sys.stderr)
        return DelModelo()
    pre.adelanta()
    return pre


# --- preparar ---------------------------------------------------------------------------------------


def _ceros4(m):
    from lote_gpu import pack_zp4
    return pack_zp4(-m.zp.astype(np.float32) if m.zp.dtype == np.uint8 else m.zp)


def _describe(nombre, piezas):
    """(clase, sus dimensiones, sus zonas: [(tipo, qué escribir de cada pieza)])."""
    m, filas = piezas[0], sum(p.shape[0] for p in piezas)
    if isinstance(m, Q4F):
        if m.shape[1] % 256:
            raise ValueError(f"{nombre}: las columnas de un Q4F tienen que ser múltiplo de 256")
        return Q4F_, (filas, m.shape[1], 0), [(2, lambda p: p.qs), (3, lambda p: p.sc), (3, lambda p: p.zp)]
    if isinstance(m, Q4B):
        if m.finos is not None:
            raise ValueError(f"{nombre}: los bits finos solo se escriben al convertir los originales (lib/llm/cuantiza.osir)")
        if m.shape[1] % 64:
            raise ValueError(f"{nombre}: las columnas de un Q4B tienen que ser múltiplo de 64")
        return Q4B_, (filas, m.shape[1], 0), [(2, lambda p: p.qs), (4, lambda p: p.sc), (1 if m.zp.dtype == np.uint8 else 4, lambda p: p.zp), (1, _ceros4)]
    if m.ndim > 3 or m.dtype not in (np.uint16, np.float32):
        raise ValueError(f"{nombre}: no se sabe guardar {m.dtype} de {m.ndim} dimensiones")
    return (BF16 if m.dtype == np.uint16 else F32), (*(filas, *m.shape[1:]), 0, 0)[:3], [(5 if m.dtype == np.uint16 else 4, lambda p: p)]


def _trozos(cargas, k):
    """Lo que va en la zona `k` de su clase, tensor a tensor y pieza a pieza: nunca hay más de un tensor en memoria."""
    for carga in cargas:
        piezas = carga()
        saca = _describe("", piezas)[2][k][1]
        for p in piezas:
            yield np.ascontiguousarray(saca(p)).reshape(-1).view(np.uint8)


def guarda(ruta, tensores, lib, original=0, modelo=0):
    """`tensores`: [(nombre, carga, aparte)], con `carga()` → piezas. Los de la misma clase van seguidos y en su orden; los de `aparte`, en
    otras zonas, detrás. Se escribe con otro nombre, se compara con los originales y solo entonces se pone en su sitio. Da sus bytes."""
    lib = _funciones(lib)
    if lib is None:
        raise ValueError("la biblioteca no trae lib/llm/pesos.osir: hay que volver a construirla")
    grupos, fichas, nombres = {}, [], b""
    for nombre, carga, aparte in tensores:
        clase, forma, partes = _describe(nombre, carga())
        tipos = tuple(t for t, _ in partes)
        g = grupos.setdefault((clase, tipos, bool(aparte)), {"partes": tipos, "de": 0, "suyos": [], "aparte": bool(aparte)})
        g["suyos"].append(carga)
        cuantos = int(np.prod([n or 1 for n in forma]))
        if any(n >= 1 << 20 for n in forma):
            raise ValueError(f"{nombre}: {forma} es demasiado grande para el formato")
        fichas.append((clase, g, g["de"], *forma[:2], len(nombres), len(nombre.encode()), forma[2]))
        g["de"] += cuantos // 8 if clase in (Q4F_, Q4B_) else cuantos
        nombres += nombre.encode()
    redondea = lambda n: -(-n // HOJA) * HOJA  # noqa: E731
    grupos, nz = dict(sorted(grupos.items(), key=lambda c: c[1]["aparte"])), 0
    for (clase, _, _), g in grupos.items():
        g["z"], entre = nz, {Q4F_: (1, 32, 32), Q4B_: (1, 4, 4, 8)}.get(clase, (1,))
        g["bytes"] = [g["de"] // e * TIPOS[t].itemsize for e, t in zip(entre, g["partes"])]
        nz += len(g["partes"])
    cab = redondea(8 * (16 + 8 * (nz + len(fichas))) + len(nombres))
    p, total = np.zeros(cab // 8, np.uint64), cab
    for g in grupos.values():
        for k, (t, n) in enumerate(zip(g["partes"], g["bytes"])):
            p[16 + 8 * (g["z"] + k):][:5] = total, n, t, 0, g["aparte"]
            total += redondea(n)
    for i, (clase, g, *resto) in enumerate(fichas):
        p[16 + 8 * (nz + i):][:8] = clase, g["z"], *resto
    p.view(np.uint8)[8 * (16 + 8 * (nz + len(fichas))):][:len(nombres)] = np.frombuffer(nombres, np.uint8)
    p[:4], p[8:13] = (MAGIA, VERSION, total, cab), (original, modelo, nz, len(fichas), len(nombres))

    destino = os.path.dirname(os.path.abspath(ruta))
    libre = shutil.disk_usage(destino).free
    if total > libre:
        raise OSError(f"{ruta} ocupa {total / 1e9:.1f} GB y en el disco quedan {libre / 1e9:.1f}")
    tmp = f"{ruta}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb+") as f:
            f.truncate(total)  # La cabecera va al final: hasta entonces no es un fichero de pesos.
            for g in grupos.values():
                for k in range(len(g["partes"])):
                    f.seek(int(p[16 + 8 * (g["z"] + k)]))
                    for a in _trozos(g["suyos"], k):
                        f.write(a.data)
            f.flush()
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            for g in grupos.values():
                for k in range(len(g["partes"])):
                    de, n = (int(x) for x in p[16 + 8 * (g["z"] + k):][:2])
                    p[16 + 8 * (g["z"] + k) + 3] = lib.pe_suma(np.frombuffer(mm, np.uint64, -(-n // 8), de).ctypes.data, -(-n // 8))
                    for a in _trozos(g["suyos"], k):
                        if not np.array_equal(np.frombuffer(mm, np.uint8, a.size, de), a):
                            raise OSError(f"{tmp}: lo escrito no es igual que el original")
                        de += a.size
            p[7] = lib.pe_tramo(p.ctypes.data, len(p), 8, len(p) - 8)
            f.seek(0)
            f.write(p.data.cast("B"))
            f.flush()
            os.fsync(f.fileno())
            falla, _ = _llama(lib.pe_mira, f.fileno(), original)
            if falla:
                raise ValueError(f"{ruta}: {FALLOS[falla]}")
        os.replace(tmp, ruta)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return total


def _modelo(directorio):
    """(número del modelo, quien sabe leer sus tensores) según su config.json."""
    with open(os.path.join(directorio, "config.json")) as f:
        c = json.load(f)
    if (c.get("architectures") or [""])[0].startswith("DFlash"):
        from dflash import DFlash
        return 2, DFlash
    c = c.get("text_config", c)
    if "linear_num_key_heads" in c:
        from qwen35 import Qwen35
        return 3, Qwen35
    if "layer_rope_theta" in c:
        from glimmer import Glimmer
        return 1, Glimmer
    raise ValueError(f"{directorio}: solo se preparan Glimmer 1.5, sus borradores DFlash y Qwen3.5")


def prepara(directorio, lib):
    """Escribe el fichero de ese modelo. Da su ruta y sus bytes."""
    numero, clase = _modelo(directorio)
    m, pre = clase.__new__(clase), Apunta()
    m.lee(directorio, lambda originales: setattr(pre, "originales", list(originales)) or pre)
    ruta = os.path.join(directorio, NOMBRE)
    return ruta, guarda(ruta, pre.todos, lib, huella(pre.originales), numero)


def comprueba(ruta, lib):
    """Lee el fichero entero. Lanza ValueError si algo no está como se escribió."""
    with open(ruta, "rb") as f:
        falla, zona = _llama(_funciones(lib).pe_comprueba, f.fileno())
    if falla:
        raise ValueError(f"{ruta}: {FALLOS[falla]}" + (f" (zona {zona})" if falla == 8 else ""))


def main():
    EXT = ".dylib" if sys.platform == "darwin" else ".so"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modelo", help="directorio del modelo")
    ap.add_argument("--comprueba", action="store_true", help="no escribe nada: lee entero el que hay y dice si está bien")
    ap.add_argument("--lib", "--decode", default=f"build/libllm_lote{EXT}", help="una biblioteca con lib/llm/pesos.osir")
    a = ap.parse_args()
    t0 = time.time()
    try:
        if a.comprueba:
            ruta = os.path.join(a.modelo, NOMBRE)
            comprueba(ruta, a.lib)
            print(f"{ruta}: bien, {os.path.getsize(ruta) / 1e9:.2f} GB leídos en {time.time() - t0:.1f} s")
        else:
            ruta, n = prepara(a.modelo, a.lib)
            print(f"{ruta}: {n / 1e9:.2f} GB en {time.time() - t0:.1f} s")
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
