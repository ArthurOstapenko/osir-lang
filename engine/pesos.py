"""Lectura de pesos sin copiarlos: safetensors (uno o varios ficheros) y GGUF.

Los dos formatos se abren con mmap y cada tensor es una vista de numpy sobre el fichero
mapeado: no se lee nada del disco hasta que alguien toca los bytes. bf16 no existe en
numpy, así que se entrega como uint16 (los 16 bits altos de un f32), que es lo que leen
los núcleos de OSIR (lib/llm/gemv.osir).

Tocar un mmap en frío es la forma más lenta de leer un fichero: en el M4, 0,4 GB/s frente a los
3,4 del disco. `Checkpoint.adelanta` trae antes a la caché del sistema los tensores que se van a usar
enteros, en segundo plano, y `tensor` pone por delante los que se piden (benchmarks/movimiento_datos.c).

GGUF (formato de llama.cpp, versiones 2 y 3): las dimensiones vienen de la más interna a
la más externa; aquí se dan al revés, como en numpy (filas, columnas). Los tipos
cuantizados se entregan como bytes crudos por fila y se descuantizan en cuantiza.py.
"""

import collections
import ctypes
import json
import mmap
import os
import re
import struct
import sys
import threading

import numpy as np

# --- lectura por delante -------------------------------------------------------------------

TROZO = 8 << 20


def _memoria():
    """Bytes de RAM de este proceso: los del equipo o, si es menor, el tope del contenedor."""
    n = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            n = min(n, int(f.read()))
    except (OSError, ValueError):  # No hay tope, o no es Linux.
        pass
    return n


_mincore = ctypes.CDLL(None, use_errno=True).mincore
_mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def _en_memoria(st, posiciones):
    """¿Están ya en la caché del sistema las páginas del fichero que tienen esas posiciones? Cada una cuesta
    unos microsegundos: mirar todas las de un GiB son 25 ms en un M4, y eso ya se nota."""
    v, pag = ctypes.c_ubyte(), mmap.PAGESIZE
    return all(_mincore(st.direccion + p // pag * pag, 1, ctypes.byref(v)) == 0 and v.value & 1 for p in posiciones)


class Adelanto:
    """Un hilo que lee tramos de ficheros, de 8 en 8 MiB, para que estén en la caché del sistema cuando
    alguien toque su mmap. No guarda nada: los bytes salen siempre del mmap, así que si falla o se
    para solo se pierde velocidad. Lo que ya está en la caché no se vuelve a leer. `tramos`:
    (fichero de `Safetensors`, desde, hasta), en el orden en que se van a usar."""

    def __init__(self, tramos):
        self._cv = threading.Condition()
        self._cola = collections.OrderedDict()
        for st, a, b in tramos:
            for k in range(a // TROZO, -(-b // TROZO)):
                self._cola[st, k] = None
        self._ahora, self.leidos, self.saltados = None, 0, 0
        self._hilo = threading.Thread(target=self._lee, name="osir-adelanto", daemon=True)
        self._hilo.start()

    def _lee(self):
        tampon = memoryview(mmap.mmap(-1, TROZO))
        while True:
            with self._cv:
                self._ahora = None
                self._cv.notify_all()
                if not self._cola:
                    return
                self._ahora = st, k = self._cola.popitem(last=False)[0]
            desde = k * TROZO
            n = min(TROZO, st.bytes - desde)
            try:
                if _en_memoria(st, (desde + n - 1, *range(desde, desde + n, 1 << 20))):
                    self.saltados += 1
                    continue
                while n > 0 and (r := os.preadv(st.fd, [tampon[:n]], desde)) > 0:
                    desde, n = desde + r, n - r
                self.leidos += 1
            except (OSError, ValueError):  # El mmap lo leerá y dirá qué pasa.
                with self._cv:
                    self._cola.clear()

    def espera(self, st, a, b):
        """Pone por delante [a, b) y vuelve cuando no quede nada de ese tramo por leer."""
        suyos = [(st, k) for k in range(a // TROZO, -(-b // TROZO))]
        with self._cv:
            for t in reversed(suyos):
                if t in self._cola:
                    self._cola.move_to_end(t, last=False)
            self._cv.wait_for(lambda: self._ahora not in suyos and not any(t in self._cola for t in suyos))

    def para(self):
        """Deja lo que falte por leer y espera al trozo que esté a medias."""
        with self._cv:
            self._cola.clear()
        self._hilo.join()

# --- safetensors -------------------------------------------------------------------------

_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U64": np.uint64, "U32": np.uint32, "U16": np.uint16, "U8": np.uint8, "BOOL": np.bool_,
}


class Safetensors:
    """Un fichero .safetensors: cabecera JSON y tensores como vistas del mmap."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.fd, self.bytes = self._f.fileno(), len(self._mm)
        self.direccion = np.frombuffer(self._mm, np.uint8).ctypes.data
        (n,) = struct.unpack_from("<Q", self._mm, 0)
        if n > len(self._mm) - 8:
            raise ValueError(f"{path}: cabecera de {n} bytes en un fichero de {len(self._mm)}")
        head = json.loads(bytes(self._mm[8:8 + n]))
        self.metadata = head.pop("__metadata__", {})
        self._base = 8 + n
        self._info = head

    def names(self):
        return list(self._info)

    def dtype(self, name):
        """Tipo tal como lo escribe el fichero ("BF16", "F32", ...)."""
        return self._info[name]["dtype"]

    def shape(self, name):
        return tuple(self._info[name]["shape"])

    def tramo(self, name):
        """Dónde está en el fichero: [desde, hasta)."""
        a, b = self._info[name]["data_offsets"]
        return self._base + a, self._base + b

    def tensor(self, name):
        """Vista de solo lectura; bf16 sale como uint16."""
        e = self._info[name]
        dt = np.dtype(_ST_DTYPES[e["dtype"]])
        a, b = e["data_offsets"]
        count = int(np.prod(e["shape"], dtype=np.int64))
        if b - a != count * dt.itemsize:
            raise ValueError(f"{name}: {b - a} bytes para {count} elementos {e['dtype']}")
        v = np.frombuffer(self._mm, dtype=dt, count=count, offset=self._base + a)
        return v.reshape(e["shape"])


def escribe_safetensors(path, tensores, metadata=None):
    """tensores: nombre → array. Los uint16 se guardan como BF16, que es como los lee
    `Safetensors`."""
    nombres = {np.dtype(v): k for k, v in _ST_DTYPES.items() if k != "U16"}
    cabecera, desde = {"__metadata__": metadata or {}}, 0
    for n, a in tensores.items():
        cabecera[n] = {"dtype": nombres[a.dtype], "shape": list(a.shape), "data_offsets": [desde, desde + a.nbytes]}
        desde += a.nbytes
    cab = json.dumps(cabecera).encode()
    cab += b" " * (-len(cab) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cab)) + cab)
        for a in tensores.values():
            f.write(np.ascontiguousarray(a).tobytes())


class Checkpoint:
    """Un modelo de Hugging Face: un .safetensors o varios con model.safetensors.index.json."""

    def __init__(self, directory):
        self.dir = directory
        idx = os.path.join(directory, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                weight_map = json.load(f)["weight_map"]
            files = sorted(set(weight_map.values()))
        else:
            files = sorted(p for p in os.listdir(directory) if p.endswith(".safetensors"))
            weight_map = None
        # Con índice, cada fichero se abre al pedir el primero de sus tensores: así basta con
        # bajar los fragmentos que se usan (p. ej. el texto de un modelo con visión).
        self._files = {} if weight_map is not None else {p: Safetensors(os.path.join(directory, p)) for p in files}
        if weight_map is None:
            weight_map = {n: p for p, st in self._files.items() for n in st.names()}
        self._where = weight_map
        self._adelanto, self._adelantados = None, frozenset()
        cfg = os.path.join(directory, "config.json")
        self.config = json.load(open(cfg)) if os.path.exists(cfg) else {}

    def names(self):
        return list(self._where)

    def ficheros(self):
        return [os.path.join(self.dir, p) for p in set(self._where.values())]

    def _st(self, name):
        p = self._where[name]
        if p not in self._files:
            self._files[p] = Safetensors(os.path.join(self.dir, p))
        return self._files[p]

    def dtype(self, name):
        return self._st(name).dtype(name)

    def shape(self, name):
        return self._st(name).shape(name)

    def adelanta(self, sirve=lambda nombre: True):
        """Empieza a leer los tensores cuyo nombre `sirve`, que se van a usar enteros, por orden de capa. Desde
        entonces `tensor` espera a que el que se pide esté leído. No hace nada si ya están en la caché del
        sistema, ni si ocupan más de media RAM: los primeros saldrían de la caché antes de usarse.
        `OSIR_ADELANTA=0` lo quita y `=1` lo pone fuera del Mac, donde no está medido."""
        modo = os.environ.get("OSIR_ADELANTA", "1" if sys.platform == "darwin" else "0")
        if modo == "0" or self._adelanto is not None or not hasattr(os, "preadv"):
            return
        # Los números, como números: la capa 2 va antes que la 10.
        nombres = sorted(filter(sirve, self._where), key=lambda n: [int(p) if p.isdigit() else -1 for p in re.split(r"(\d+)", n)])
        tramos = [(self._st(n), *self._st(n).tramo(n)) for n in nombres]
        total = sum(b - a for _, a, b in tramos)
        if not 0 < total <= _memoria() // 2:
            return
        # Con 32 páginas repartidas basta para saber si ya está todo: si falta algo suelto, lo trae el mmap.
        paso, sigue = max(1, total // 32), 0
        for st, a, b in tramos:
            if not _en_memoria(st, range(a + sigue, b, paso)):
                self._adelantados = frozenset(nombres)
                self._adelanto = Adelanto(tramos)
                return
            sigue = (sigue - (b - a)) % paso

    def tensor(self, name):
        if name in self._adelantados:
            self._adelanto.espera(self._st(name), *self._st(name).tramo(name))
        return self._st(name).tensor(name)


# --- GGUF --------------------------------------------------------------------------------

# Tipos de ggml: nombre, elementos por bloque, bytes por bloque.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}
_PLAIN = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F64": np.float64,
          "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64}

# Tipos de valor de los metadatos.
_KV_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
              10: "<Q", 11: "<q", 12: "<d"}
_KV_STRING, _KV_ARRAY = 8, 9


class GGUFTensor:
    def __init__(self, name, shape, ggml_type, offset):
        self.name, self.shape, self.ggml_type, self.offset = name, shape, ggml_type, offset
        self.type_name, self.block, self.block_bytes = GGML_TYPES[ggml_type]

    @property
    def nbytes(self):
        n = int(np.prod(self.shape, dtype=np.int64))
        if n % self.block:
            raise ValueError(f"{self.name}: {n} elementos no son múltiplo de {self.block}")
        return n // self.block * self.block_bytes


class GGUF:
    """Un fichero .gguf: metadatos (dict) y tensores como vistas del mmap."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        if self._mm[:4] != b"GGUF":
            raise ValueError(f"{path}: no es GGUF")
        self._pos = 4
        self.version = self._u32()
        if self.version not in (2, 3):
            raise ValueError(f"{path}: versión de GGUF {self.version} no soportada")
        n_tensors, n_kv = self._u64(), self._u64()
        self.metadata = {}
        for _ in range(n_kv):
            key = self._str()
            self.metadata[key] = self._value(self._u32())
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            nd = self._u32()
            dims = [self._u64() for _ in range(nd)]
            t = self._u32()
            off = self._u64()
            if t not in GGML_TYPES:
                raise ValueError(f"{name}: tipo de ggml {t} desconocido")
            infos.append(GGUFTensor(name, tuple(reversed(dims)), t, off))
        align = int(self.metadata.get("general.alignment", 32))
        self._data = (self._pos + align - 1) // align * align
        self.tensors = {t.name: t for t in infos}
        for t in infos:
            if self._data + t.offset + t.nbytes > len(self._mm):
                raise ValueError(f"{t.name}: se sale del fichero")

    # Lectura de la cabecera.
    def _take(self, fmt):
        v = struct.unpack_from(fmt, self._mm, self._pos)[0]
        self._pos += struct.calcsize(fmt)
        return v

    def _u32(self):
        return self._take("<I")

    def _u64(self):
        return self._take("<Q")

    def _str(self):
        n = self._u64()
        s = bytes(self._mm[self._pos:self._pos + n]).decode("utf-8", errors="replace")
        self._pos += n
        return s

    def _value(self, t):
        if t in _KV_SCALAR:
            return self._take(_KV_SCALAR[t])
        if t == _KV_STRING:
            return self._str()
        if t == _KV_ARRAY:
            et, n = self._u32(), self._u64()
            if et in _KV_SCALAR and et != 7:
                fmt = _KV_SCALAR[et]
                a = np.frombuffer(self._mm, dtype=np.dtype(fmt), count=n, offset=self._pos)
                self._pos += n * a.itemsize
                return a
            return [self._value(et) for _ in range(n)]
        raise ValueError(f"tipo de metadato {t} desconocido")

    def names(self):
        return list(self.tensors)

    def tensor(self, name):
        """Vista de solo lectura. Tipos simples: con su forma (bf16 como uint16).
        Cuantizados: uint8 de forma (filas, bytes por fila)."""
        t = self.tensors[name]
        off = self._data + t.offset
        if t.type_name in _PLAIN:
            dt = np.dtype(_PLAIN[t.type_name])
            n = int(np.prod(t.shape, dtype=np.int64))
            return np.frombuffer(self._mm, dtype=dt, count=n, offset=off).reshape(t.shape)
        cols = t.shape[-1]
        if cols % t.block:
            raise ValueError(f"{name}: fila de {cols} no es múltiplo del bloque {t.block}")
        rows = t.nbytes // (cols // t.block * t.block_bytes)
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=t.nbytes, offset=off)
        return raw.reshape(rows, cols // t.block * t.block_bytes)


def open_weights(path):
    """Abre un directorio de Hugging Face, un .safetensors o un .gguf."""
    if os.path.isdir(path):
        return Checkpoint(path)
    if path.endswith(".gguf"):
        return GGUF(path)
    return Safetensors(path)
