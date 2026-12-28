"""Lo común de los motores con el recorrido en OSIR (paso_glimmer.py y paso_qwen35.py): la memoria de los pesos, de las
conversaciones y de trabajo, y repetir en la CPU lo que la GPU no pueda hacer. Plan: docs/41.

Los pesos van juntos por tipo, y las matrices del modelo pasan a mirar esa copia: las demás formas de ejecutarlo la
comparten. El estado de todas las conversaciones sale de reservas de direcciones, así que para OSIR cada una es una sola
región; cada conversación se registra en la GPU y se suelta por separado, y solo ocupa memoria lo que se abre.
"""

import ctypes
import mmap
import os
import sys
import weakref

import numpy as np

try:
    from . import mma_gpu
    from .bloque_gpu import zona
    from .lote_gpu import CompiladorLote
except ImportError:
    import mma_gpu
    from bloque_gpu import zona
    from lote_gpu import CompiladorLote

_VP, _I64, _U64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
BITS_TENSOR = {"productos": 16, "doce": 32, "atencion": 64, "unidas": 256, "ocho": 512}  # Los de `que` en `gl_sitio` (lib/llm/paso_glimmer.osir).
CONVERSACIONES = 256  # Para cuántas del contexto entero se reservan direcciones. No ocupan memoria.


class Direcciones:
    """Direcciones seguidas de las que se piden cachés. La memoria la pone el sistema al escribir en ellas. Lo que no se
    ha escrito puede traer lo de una caché anterior: nadie lo lee."""

    def __init__(self, cuantos):
        pagina = mmap.PAGESIZE
        self.bytes = -(-cuantos // pagina) * pagina
        sin_reserva = 0 if sys.platform == "darwin" else 0x4000  # MAP_NORESERVE: Linux no cuenta lo que no se toca.
        self.mapa = mmap.mmap(-1, self.bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON | sin_reserva)
        self.base = np.frombuffer(self.mapa, np.uint8, 1).ctypes.data
        self.libres = [(0, self.bytes)]  # (dónde, cuántos), en orden y sin dos seguidos.

    def pide(self, forma, tipo=np.float16):
        """Un array en páginas propias. Vuelven al morir él."""
        n = int(np.prod(forma))
        largo = max(-(-np.dtype(tipo).itemsize * n // mmap.PAGESIZE), 1) * mmap.PAGESIZE
        for i, (de, hay) in enumerate(self.libres):
            if hay >= largo:
                break
        else:
            raise MemoryError("no quedan direcciones para otra conversación")
        self.libres[i:i + 1] = [(de + largo, hay - largo)] if hay > largo else []
        a = np.frombuffer(self.mapa, tipo, n, de)
        # El primero en apuntarse es el último en llamarse: antes se da de baja en la GPU (`suelta_al_morir`).
        weakref.finalize(a, self._vuelve, de, largo).atexit = False
        return a.reshape(forma)

    def _vuelve(self, de, largo):
        self.mapa.madvise(mmap.MADV_FREE if sys.platform == "darwin" else mmap.MADV_DONTNEED, de, largo)
        juntas = []
        for x, n in sorted([*self.libres, (de, largo)]):
            if juntas and sum(juntas[-1]) == x:
                juntas[-1] = juntas[-1][0], juntas[-1][1] + n
            else:
                juntas.append((x, n))
        self.libres = juntas

    def tiene(self, a):
        return self.base <= a.ctypes.data < self.base + self.bytes

    def donde(self, a):
        """En qué elemento empieza un array de los que ha dado."""
        return (a.ctypes.data - self.base) // a.itemsize

    def arg(self, tipo=np.float16):
        """La reserva entera, como la recibe OSIR."""
        return _VP(self.base), _I64(self.bytes // np.dtype(tipo).itemsize)


def _raiz(a):
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


class Vectores:
    """Vectores f32 que van seguidos en una zona, cada uno en una línea propia. `pon` da dónde empieza."""

    def __init__(self):
        self.todos, self.n = [], 0

    def pon(self, a):
        a, de = np.ascontiguousarray(a, np.float32).reshape(-1), self.n
        self.todos.append((de, a))
        self.n += (a.size + 63) // 64 * 64
        return de

    def zona(self):
        z = zona(self.n)
        for de, a in self.todos:
            z[de:de + a.size] = a
        return z


def recorrido(lib, admite, simbolo):
    """¿Va el recorrido en OSIR? `OSIR_PASO` manda: `osir` o `python`. Si no dice nada, va donde se ha medido que no pierde, que por ahora
    es el Mac (docs/07 §5.160 y §5.177), si puede con el modelo: `admite` dice por qué no, o None."""
    pide = os.environ.get("OSIR_PASO", "")
    if pide not in ("", "osir", "python"):
        raise ValueError(f"OSIR_PASO={pide}: osir o python")
    if pide:
        return pide == "osir"
    return sys.platform == "darwin" and not admite and hasattr(ctypes.CDLL(os.path.abspath(lib)), simbolo)  # Una biblioteca de antes no lo trae.


class LoteOsir(CompiladorLote):
    """Un `CompiladorLote` con otro recorrido: los mismos argumentos, los mismos métodos y los mismos bits. Sin ediciones de pesos, y con
    núcleos tensor solo si lo dice quien hereda (`CON_TENSOR`). Quien hereda pone los pesos (`_pon_pesos`), las tablas y `_ejecuta_filas`."""

    _DE_CONVERSACION = (*CompiladorLote._DE_CONVERSACION, "_tabla")
    CON_TENSOR = False
    pesos, pv, _mesas, _listo, _tabla, bits_tensor = (), None, (), False, {}, 0

    def _pon_pesos(self, zonas, antes, pv, sitio, medidas):
        """`zonas`, las de los pesos. `antes`: dónde estaban los del modelo, para saber si ya venían juntos. `pv`: las normas y demás vectores.
        `sitio`: la función que reparte la memoria de trabajo, y `medidas`, qué números de su tabla dicen cuánto mide cada mesa."""
        self.pesos, self.pv, self._reparte, self._medidas, self._listo = zonas, pv, sitio, medidas, True
        if self.usa_gpu:
            rechaza = CompiladorLote._residente_si_nuevo(self, *zonas)
            if rechaza and zonas[0] is not antes:  # Si ya estaban juntos, los registró otro motor del mismo modelo.
                raise RuntimeError("los pesos solapan con otra zona registrada en la GPU")
            self.registra([pv])

    # --- la memoria -------------------------------------------------------------------------

    def _de_conversacion(self, a):
        """¿Es memoria de las reservas de las conversaciones?"""
        raise NotImplementedError

    def _es_peso(self, a):
        return any(z.ctypes.data <= a.ctypes.data < z.ctypes.data + z.nbytes for z in self.pesos)

    def _residente_si_nuevo(self, *arrays):
        # Los pesos ya están con sus zonas, y de lo que prepara `CompiladorLote` al construirse solo se usa el estado de la conversación.
        return super()._residente_si_nuevo(*(a for a in arrays if a is not None and a.nbytes and not self._es_peso(a)
                                             and (self._listo or self._de_conversacion(a))))

    def _suelta_lista(self, arrays):
        super()._suelta_lista([a for a in arrays if not self._es_peso(a)])

    def cierra(self, pesos=False):
        super().cierra(pesos)
        super()._suelta_lista([*self._mesas, self.pv, *(self.pesos if pesos else ())])

    def bytes_gpu(self):
        return sum(z.nbytes for z in (*self.pesos, self.pv, *self._mesas, *self.bf.values(), *self._zonas_bloque, *self._residentes))

    def reinicia(self, monta=True):
        self._tabla = {}
        return super().reinicia(monta)

    def _zonas_de_filas(self, filas, con_logits):
        """Lo que entra y sale de una pasada, por nombre. Anota en la tabla cuántas filas son."""
        raise NotImplementedError

    def prepara_filas(self, filas, con_logits=None):
        self._suelta_lista(self.bf.values())
        self.filas = int(filas)
        self.filas_logits = min(self.filas, max(int(con_logits or filas), 1))
        self.bf = self._zonas_de_filas(self.filas, self.filas_logits)
        self.registra(self.bf.values())
        self._pon_mesas()

    def _pon_mesas(self):
        super()._suelta_lista(self._mesas)
        sitio = np.zeros(self._medidas.stop, np.uint64)
        self._reparte.argtypes, self._reparte.restype = [_U64] * self.CON_TENSOR + [_VP, _I64] * 2, None
        self._reparte(*[self.bits_tensor] * self.CON_TENSOR, *self._arg_arr(self.tabla), *self._arg_arr(sitio))
        self._sitio, self._mesas = sitio, [zona(int(m)) for m in sitio[self._medidas][:4]]
        self.registra(self._mesas)

    def registra(self, zonas):
        if self.usa_gpu:
            super().registra(zonas)

    # --- la pasada --------------------------------------------------------------------------

    def _plan(self, target):
        return None  # Los planes de Python no se usan.

    def pon_ediciones(self, ediciones):
        if ediciones:
            raise ValueError("el paso en OSIR no edita pesos: con OSIR_PASO=python")

    def pon_tensor(self, que=()):
        """El reparto de la atención es el de `mma_gpu.PARTE`, sin variantes."""
        que, variantes = mma_gpu.separa(que)
        if que and not self.CON_TENSOR or variantes.get("atencion", mma_gpu.PARTE) != mma_gpu.PARTE:
            raise ValueError(f"los núcleos tensor{' con otro reparto' * self.CON_TENSOR} van con el recorrido en Python: con OSIR_PASO=python")
        if que and not self.lote_cuda:
            raise RuntimeError("los núcleos tensor piden el modo lote de CUDA")
        if que != self.tensor:
            self.tensor, self.bits_tensor = que, sum(b for n, b in BITS_TENSOR.items() if n in que)
            if self.bf:
                self._pon_mesas()

    @property
    def vuelta_osir(self):
        """¿Puede ir en OSIR la vuelta entera del servidor? Con CUDA los logits habría que traerlos enteros: hasta probarlo, no."""
        return self.usa_gpu and self._lote_inicio is not None and not self.lote_cuda
