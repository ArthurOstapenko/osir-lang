"""El borrador DFlash con el recorrido en OSIR: cada bloque de huecos es una llamada a `df_red` y cada tanda de tokens
aceptados, una a `df_anota` (lib/llm/paso_dflash.osir).

Es un `DFlashGPU` (engine/dflash_gpu.py) y da los mismos bits. Va con el motor de paso_glimmer.py, y como él junta los
pesos por tipo y saca las cachés de una reserva de direcciones. Plan: docs/41.
"""

import ctypes

import numpy as np

from bloque_gpu import zona
from cuantiza import Q4F
from dflash_gpu import DFlashGPU
from lote_gpu import TROZO
from paso_glimmer import CONVERSACIONES, Direcciones, Vectores, _raiz, junta_pesos
from vuelta import Caches

_VP, _I64, _U64, _F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
CABECERA, POR_CAPA, POR_VIA = 32, 32, 16
BF16 = 1 << 63  # En el sitio de una matriz: está en `pw`.


class DFlashOsir(DFlashGPU):
    """Los mismos argumentos y los mismos métodos que `DFlashGPU`."""

    def _cache(self, n):
        return self._direcciones.pide((n,))

    def _matrices(self):
        """Dónde está cada matriz: (el dict o el objeto que la tiene, su clave). En el orden en que las lee `DFlash`: en un fichero
        preparado ya están seguidas."""
        for L in self.capas:
            yield from ((L, n) for n in ("q", "kv", "o", "gu", "down"))
        yield self.__dict__, "fc"
        if self.v2:
            for L in self.capas:
                yield from ((L, n) for n in ("attention", "mlp"))
            yield self.__dict__, "proyeccion"

    def _junta(self):
        """Los pesos juntos por tipo. Da el sitio de cada matriz."""
        def lee(d, n):
            return d[n][1] if isinstance(d[n], tuple) else d[n]
        mats = [lee(d, n) for d, n in self._matrices()]
        (self.pq, self.ps, self.pz), donde = junta_pesos([m for m in mats if isinstance(m, Q4F)])
        densas = [m for m in mats if not isinstance(m, Q4F)]
        self.pw, i, n = _raiz(densas[0]) if densas else None, 0, sum(m.size for m in densas)
        sitios = [m.ctypes.data for m in densas]
        juntas = densas and self.pw.dtype == np.uint16 and self.pw.size == n and sitios == [self.pw.ctypes.data + 2 * sum(m.size for m in densas[:k]) for k in range(len(densas))]
        if not juntas:
            self.pw = zona(n, np.uint16)
        for d, n in self._matrices():
            m = lee(d, n)
            if isinstance(m, Q4F):
                continue
            hueco = self.pw[i:i + m.size].reshape(m.shape)
            if not juntas:
                hueco[:] = m
            d[n] = (d[n][0], hueco) if isinstance(d[n], tuple) else hueco  # Y la del fichero ya no hace falta.
            donde[id(hueco)] = BF16 | i
            i += m.size
        return lambda m: donde[id(m)]

    def _prepara(self, T1, T, J, claves):
        o, D, V, L = self.motor, self.dim, self.motor.lm_head.shape[0], self.capas[0]
        if len({(L["gu"].shape, L["down"].shape) for L in self.capas}) > 1:
            raise ValueError("las capas del borrador tienen que ser iguales: con OSIR_PASO=python")
        if any(isinstance(m, Q4F) and m.shape[1] % 256 for L in self.capas for m in (*(L[n] for n in ("q", "kv", "o", "gu", "down")), self.fc)):
            raise ValueError("los pesos Q4F del borrador tienen que tener columnas múltiplo de 256: con OSIR_PASO=python")
        sitio, v = self._junta(), Vectores()
        c = self.tabla = np.zeros(CABECERA + POR_CAPA * self.nl, np.uint64)
        vias, filas = max(self.tandas, 1), max(self.filas, T)
        c[:16] = [self.nl, D, L["down"].shape[1], self.h, self.hkv, self.dh, o.chunk, V, o.tabla[8], v.pon(self.norma), v.pon(self.norma_contexto),
                  filas, vias, claves, T1, TROZO]
        c[16:18] = sitio(self.fc), J
        if self.v2:
            c[18:24] = 1, self.nucleo, self.grupo, self.nd, sitio(self.proyeccion), self.proyeccion.shape[0]
        tablas = v.pon(self.cos), v.pon(self.sin)
        for i, L in enumerate(self.capas):
            z = c[CABECERA + POR_CAPA * i:]
            z[0], z[2] = v.pon(L["n1"]), v.pon(L["n2"])
            z[3:8] = [sitio(L[n]) for n in ("q", "kv", "o", "gu", "down")]
            z[8:16] = (v.pon(L["qn"]), v.pon(L["kn"]), *tablas, self.dh // 2, self.dh, self.ventana[i] or 0, bool(self.causal[i]))
            if self.v2:
                z[16:20] = [x for lado in ("attention", "mlp") for x in (v.pon(L[lado][0]), sitio(L[lado][1]))]
        self.pv = v.zona()
        self._sitio, self._ancla = np.zeros(POR_VIA * (vias + 1), np.uint64), T * D
        self.b = {}
        self._pon_mesas()
        self.b |= {"j": zona(self.filas * J * D), "h": zona(T * D), "z": zona(T * V), "pm": zona(T * self.nc),
                  "ph": zona(T * self.proyeccion.shape[0] if self.v2 else 1)}
        self._anota_fn, self._red_fn = self._firma("df_anota", [_U64] * 3 + [_F32], 16), self._firma("df_red", [_U64] * 2 + [_F32] * 2, 21)
        self._direcciones = Direcciones(CONVERSACIONES * (4 * self.nl * (self.contexto + 64) * self.hkv * self.dh + 65536))
        self._caches = Caches(o, self._direcciones, [max(self.ventana) if self.vista is not None else 0] * self.nl, self.hkv * self.dh, o.chunk, mira=False)
        self._pesos = [self.pq, self.ps, self.pz, self.pw]
        if o._residente_si_nuevo(*self._pesos):
            raise RuntimeError("los pesos del borrador solapan con otra zona registrada en la GPU")
        self._zonas = [z for n, z in self.b.items() if n != "x"] + [*self._mesas, self.pv]

    def _pon_mesas(self):
        """La memoria de trabajo, con lo que pidan los núcleos tensor que tenga ahora el motor."""
        self.tabla[24] = self.motor.bits_tensor
        self._firma("df_sitio", [], 2)(*self.motor._arg_arr(self.tabla), *self.motor._arg_arr(self._sitio))
        self._mesas = [zona(int(n)) for n in self._sitio[12:16]]
        self.b["x"] = self._mesas[2][:self._ancla]

    def _al_dia(self):
        if self.tabla[24] != self.motor.bits_tensor:
            antes = self._mesas
            self.motor._suelta_lista(antes)
            self._pon_mesas()
            self._zonas = [z for z in self._zonas if not any(z is m for m in antes)] + self._mesas
            self.motor.registra(self._mesas)

    def _firma(self, nombre, numeros, zonas):
        if not hasattr(self.motor.lib, nombre):
            raise RuntimeError(f"la biblioteca no tiene {nombre}: hay que volver a construirla")
        f = getattr(self.motor.lib, nombre)
        f.argtypes, f.restype = numeros + [_VP, _I64] * zonas, None
        return f

    def bytes_gpu(self):
        return sum(a.nbytes for a in self._zonas + self._pesos)

    def cierra(self):
        self.motor._suelta_lista(self._zonas + self._pesos)
        self._zonas, self._pesos = [], []

    def _donde(self, contextos):
        """Como `LoteGlimmer._donde_cache`, para cada contexto."""
        base, n = self._direcciones.base, self.hkv * self.dh
        return np.array([((z[i].ctypes.data - base) // 2 - c.base * n) % 2**64 if z is not None else c.base
                         for c in contextos for i in range(self.nl) for z in (c.kc, c.vc, None)], np.uint64)

    def _caben(self, c):
        return np.full(self.nl, len(c.kc[0]), np.uint64)

    def _haz_sitio(self, c, n):
        if c.pos + n - c.base > len(c.kc[0]):
            cac = self._donde([c])
            self._caches.cabe(cac, self._caben(c), np.array([c.pos, n], np.uint64))
            c.base = int(cac[2])

    def copia_de(self, c, otro):
        copia = self._caches.prefijo(self._donde([c]), self._caben(c), self._donde([otro]), otro.pos, self.contexto)
        c.base, c.pos = otro.base, otro.pos
        return [copia]

    def _argumentos(self, *tablas):
        a = self.motor._arg_arr
        return [x for z in tablas for x in a(z)], (_VP(self._direcciones.base), _I64(self._direcciones.bytes // 2))

    def _observa(self, segmentos, datos, filas):
        if segmentos:
            self._guarda_vistos(segmentos, datos, filas)

    def _anotadas(self, segmentos):
        self._guarda_vistos([(c, 0, n) for c, n in segmentos], self.b["j"][:0], 0)

    def _guarda_vistos(self, segmentos, datos, filas):
        self._al_dia()
        for c, _, n in segmentos:
            self._haz_sitio(c, n)
        seg = np.array([x for c, fila, n in segmentos for x in (fila, n, c.pos)], np.uint64)
        T = sum(n for _, _, n in segmentos)
        donde = self._donde([c for c, _, _ in segmentos])  # Con nombre: OSIR recibe la dirección, y la tabla tiene que seguir ahí.
        antes, kv = self._argumentos(self.tabla, self._sitio, seg, donde, datos, *self._pesos, self.pv)
        despues, _ = self._argumentos(self.b["j"], *self._mesas)
        self.motor.lanza(lambda: self._anota_fn(len(segmentos), T, filas, self.eps, *antes, *kv, *despues))
        for c, _, n in segmentos:
            c.pos += n

    def _calcula(self, contextos, k, h):
        self._al_dia()
        o, b = self.motor, self.b
        ctx = np.array([c.pos for c in contextos], np.uint64)
        donde = self._donde(contextos)
        antes, kv = self._argumentos(self.tabla, self._sitio, ctx, donde, *self._pesos, o.pq, o.ps, o.pz, self.pv)
        despues, _ = self._argumentos(b["h"], *self._mesas, b["z"], b["pm"], b["ph"])
        o.lanza(lambda: self._red_fn(len(contextos), k, self.eps, self.dh ** -0.5, *antes, *kv, *despues), (h,))
