"""El motor de Glimmer con el recorrido en OSIR: cada pasada, de una o de varias filas y conversaciones, es una sola
llamada a `gl_pasada` (lib/llm/paso_glimmer.osir).

Es un `CompiladorLote` (engine/lote_gpu.py) y da los mismos bits: quien lo usa no nota la diferencia. Aquí queda juntar
los pesos, repartir la memoria (lote_osir.py) y decir qué filas entran. Plan: docs/41.
"""

import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from .bloque_gpu import zona
    from .cuantiza import Q4F, dequant_q4f
    from .lote_gpu import TROZO, CapaAtencion, CompiladorLote, detecta_capas
    from .lote_osir import CONVERSACIONES, Direcciones, LoteOsir, Vectores, _raiz, recorrido
    from .vuelta import Caches, firma
except ImportError:
    from bloque_gpu import zona
    from cuantiza import Q4F, dequant_q4f
    from lote_gpu import TROZO, CapaAtencion, CompiladorLote, detecta_capas
    from lote_osir import CONVERSACIONES, Direcciones, LoteOsir, Vectores, _raiz, recorrido
    from vuelta import Caches, firma

_VP, _I64, _U64, _F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
CABECERA, POR_CAPA, SITIOS = 16, 16, 23
ABRE, JUNTA, ULTIMA, MAXIMOS = 1, 2, 4, 8  # Los bits de `que` en `gl_pasada`.


HILOS_COPIA = 4  # Los de rendimiento del M4.


def junta_pesos(mats):
    """Las matrices `Q4F`, seguidas: los códigos en `pq`, y las escalas y los ceros en el mismo orden en `ps` y `pz`. Pasan
    a mirar ahí. Devuelve las tres zonas y la palabra de `pq` en la que empieza cada una. Si ya están así, no copia."""
    mats, donde, palabras = list({id(m): m for m in mats}.values()), {}, 0
    if not mats:
        return [zona(1, t) for t in (np.uint32, np.float16, np.float16)], donde
    for m in mats:
        donde[id(m)] = palabras
        palabras += m.shape[0] * m.shape[1] // 8
    zonas = []
    for campo, tipo, entre in (("qs", np.uint32, 1), ("sc", np.float16, 32), ("zp", np.float16, 32)):  # Palabras por elemento.
        z, n = _raiz(getattr(mats[0], campo)), palabras // entre
        if z.dtype != tipo or z.size != n or any(getattr(m, campo).ctypes.data != z.ctypes.data + donde[id(m)] // entre * z.itemsize for m in mats):
            z = zona(n, tipo)
            with ThreadPoolExecutor(HILOS_COPIA) as hilos:  # numpy suelta el GIL al copiar.
                for m in mats:  # De una en una, para no tener los pesos dos veces.
                    a = getattr(m, campo)
                    hueco = z[donde[id(m)] // entre:][:a.nbytes // z.itemsize].view(a.dtype).reshape(a.shape)
                    paso = -(-len(a) // HILOS_COPIA)
                    list(hilos.map(lambda i: np.copyto(hueco[i:i + paso], a[i:i + paso]), range(0, len(a), paso)))
                    setattr(m, campo, hueco)
        zonas.append(z)
    return zonas, donde


def elige(lib, cfg, capas, lm_head):
    """La clase del motor de Glimmer (`lote_osir.recorrido`)."""
    return LoteGlimmer if recorrido(lib, LoteGlimmer.admite(cfg, capas, lm_head), "gl_recoge") else CompiladorLote


class LoteGlimmer(LoteOsir):
    CON_TENSOR = True

    @staticmethod
    def admite(cfg, capas, lm_head):
        """Por qué no puede con este modelo, o None."""
        c = cfg.get("text_config", cfg)
        capas = detecta_capas(c, capas)
        if not capas or not all(isinstance(L, CapaAtencion) for L in capas):
            return "solo sabe de capas de atención"
        if any(L.interleaved_gate or not L.has_gate or L.n_post_attn is None or L.n_post_ff is None for L in capas):
            return "espera q, k, v y la puerta seguidas, y una norma detrás de cada bloque"
        if len({(L.h, L.hkv, L.dh, L.eps, L.post_eps, L.qk_scale, L.gu.shape, L.down.shape) for L in capas}) > 1:
            return "las capas tienen que ser iguales"
        if not all(isinstance(m, Q4F) and m.shape[1] % 256 == 0 for m in (lm_head, *(getattr(L, n) for L in capas for n in ("qkv", "o", "gu", "down")))):
            return "solo admite pesos Q4F con columnas múltiplo de 256"
        return None

    def __init__(self, lib_path, cfg, capas, norm_final, lm_head, cos, sin, contexto=4096, chunk=512, destino="auto",
                 gemv_helper=None, embed_norm=True, embed=None):
        falla = self.admite(cfg, capas, lm_head)
        if falla or not embed_norm:
            raise ValueError(f"el paso en OSIR es el de Glimmer: {falla or 'normaliza los embeddings'}")
        capas = detecta_capas(cfg.get("text_config", cfg), capas)
        antes = _raiz(lm_head.qs)
        zonas, donde = junta_pesos([lm_head, *(m for L in capas for m in (L.qkv, L.o, L.gu, L.down))])
        una = sum(4 * (int(contexto) * L.hkv * L.dh + mmap.PAGESIZE) for L in capas)
        self._direcciones = Direcciones(CONVERSACIONES * una)
        super().__init__(lib_path, cfg, capas, norm_final, lm_head, cos, sin, contexto=contexto, chunk=chunk, destino=destino,
                         gemv_helper=gemv_helper, embed_norm=True)
        for nombre in ("gl_sitio", "gl_pasada"):
            if not hasattr(self.lib, nombre):
                raise RuntimeError(f"la biblioteca no tiene {nombre}: hay que volver a construirla")
        self._caches = Caches(self, self._direcciones, [L.window or 0 for L in self.capas], self.capas[0].hkv * self.capas[0].dh)
        self._recoge, self._embed = firma(self.lib, "gl_recoge", [_U64], 7), embed  # Sin `embed`, no hay `avanza_tabla`.
        self._pasada = self.lib.gl_pasada
        self._pasada.argtypes, self._pasada.restype = [_U64] * 3 + [_F32] * 4 + [_VP, _I64] * 22, None
        L = self.capas[0]
        self._reales = (_F32(L.eps), _F32(L.post_eps), _F32(self.eps_final),
                        _F32(float(np.float32(L.dh ** -0.5) * np.float32(L.qk_scale))))
        self.pq, self.ps, self.pz = zonas
        self._pon_pesos(zonas, antes, self._prepara_tablas(donde, lm_head), self.lib.gl_sitio, slice(12, SITIOS))
        self.prepara_filas(1)

    def _prepara_tablas(self, donde, lm_head):
        vectores, L = Vectores(), self.capas[0]
        vector = vectores.pon
        cfg = self.tabla = np.zeros(CABECERA + POR_CAPA * len(self.capas), np.uint64)
        cfg[:11] = [len(self.capas), self.dim, L.down.shape[1], L.h, L.hkv, L.dh, self.chunk, lm_head.shape[0], donde[id(lm_head)],
                    vector(self.norm_final), vector(np.ones(self.dim, np.float32))]
        cfg[13], cfg[15] = self.contexto_max, TROZO
        unos, un, cero = vector(np.ones(L.dh, np.float32)), vector([1.0]), vector([0.0])
        giran = next((L for L in self.capas if L.rot), None)
        if giran and (self.cos is None or self.sin is None or min(len(self.cos), len(self.sin)) < self.contexto_max
                      or self.cos.shape != self.sin.shape or 2 * self.cos.shape[1] < max(L.rot for L in self.capas)):
            raise ValueError("las tablas de RoPE no llegan al contexto o a las dimensiones que giran")
        tablas = (vector(self.cos[:self.contexto_max]), vector(self.sin[:self.contexto_max])) if giran else None
        for i, L in enumerate(self.capas):
            c = cfg[CABECERA + POR_CAPA * i:][:POR_CAPA]
            c[:4] = [vector(a) for a in (L.n1, L.n_post_attn, L.n2, L.n_post_ff)]
            c[4:8] = [donde[id(m)] for m in (L.qkv, L.o, L.gu, L.down)]
            c[8:10] = [vector(a) if L.qk_norm else unos for a in (L.qn, L.kn)]
            c[10:14] = (*tablas, self.cos.shape[1], L.rot) if L.rot else (un, cero, 0, 2)  # Sin RoPE, la identidad.
            c[14] = L.window or 0
        return vectores.zona()

    # --- la memoria -------------------------------------------------------------------------

    def _cache(self, forma):
        return self._direcciones.pide(forma)

    def _de_conversacion(self, a):
        return self._direcciones.tiene(a)

    def _zonas_de_filas(self, n, J):
        V, d = self.lm_head.shape[0], self.dim
        vias = min(n, max(int(os.environ.get("OSIR_LOTE_VIAS", 1)), 1)) if self.usa_gpu else 1
        self.tabla[11], self.tabla[12], self.tabla[14] = n, vias, 0
        self.b["r1"] = r1 = zona(n)  # Para el borrador (dflash_gpu.py).
        return {"h": zona(n * d), "logits": zona(J * V), "maximos": zona(J * -(-V // TROZO)), "r1": r1,
                "qe": zona(n * d // 8, np.uint32), "se": zona(n * d // 256, np.float16), "ze": zona(n * d // 256, np.float16)}

    def _prepara_junta(self):
        self.tabla[14] = self.filas
        self._pon_mesas()

    # --- la pasada --------------------------------------------------------------------------

    @property
    def vuelta_osir(self):
        return isinstance(self._embed, Q4F) and super().vuelta_osir

    def _entran(self, ent):
        """Los embeddings de esos tokens."""
        T, m, b, a = len(ent), self._embed, self.bf, self._arg_arr
        suyos = [b[n][:T * k] for n, k in (("qe", self.dim // 8), ("se", self.dim // 256), ("ze", self.dim // 256))]
        self._recoge(self.dim, *a(ent), *a(m.qs.reshape(-1).view(np.uint32)), *a(m.sc), *a(m.zp), *(x for z in suyos for x in a(z)))
        if self.lote_cuda:
            for z in suyos:
                self._anuncia(z)
        self._abre = True

    def _entra(self, h):
        T = len(h)
        self._abre = isinstance(h, Q4F)
        if not self._abre:
            zona_h = self.bf["h"][:T * self.dim]
            self.escribe(zona_h, np.asarray(h, np.float32))
            return [], (zona_h,)
        for n, a in (("qe", np.ascontiguousarray(h.qs).view(np.uint32)), ("se", h.sc), ("ze", h.zp)):
            self.escribe(self.bf[n], a)
        return [], ()

    # Las cachés que se llenan y las copias entre conversaciones (lib/llm/vuelta.osir).

    def _caben(self, estado):
        """Cuántas posiciones caben en cada capa."""
        t = estado["_tabla"]
        if "caben" not in t:
            t["caben"] = np.array([len(estado["kc"][L.idx]) for L in self.capas], np.uint64)
        return t["caben"]

    def _pon_tabla(self, estado, tabla):
        """La conversación pasa a tener las cachés donde dice la tabla."""
        base = self._direcciones.base
        for L, (k, v, de) in zip(self.capas, tabla.astype(np.int64).tolist()):
            estado["_kc_ptr"][L.idx], estado["_vc_ptr"][L.idx] = base + 2 * k, base + 2 * v
            if L.idx in estado["_bases"]:
                estado["_bases"][L.idx] = de

    def hazles_sitio(self, estados, lin):
        """Que quepan las posiciones de `lin`, (desde, cuántas) por conversación. Da sus tablas, seguidas."""
        cac = np.array([self._donde_cache(e) for e in estados])
        if any(e["_bases"] for e in estados) and self._caches.cabe(cac, np.array([self._caben(e) for e in estados]), lin, estados[0]["_vuelve"] or 0):
            for e, t in zip(estados, cac):
                self._pon_tabla(e, t)
        return cac

    def _haz_sitio(self, estado, pos, n):
        self.hazles_sitio([estado], np.array([pos, n], np.uint64))

    def pon_paginas(self, vuelve):
        raise RuntimeError("el paso en OSIR (OSIR_PASO=osir) aún no sabe de páginas")

    def copia_de(self, estado, otra, pos):
        cac = self._donde_cache(estado).copy()
        copia = self._caches.prefijo(cac, self._caben(estado), self._donde_cache(otra), pos, estado["contexto"])
        self._pon_tabla(estado, cac)
        return [copia]

    def _donde_cache(self, estado):
        """La fila de una conversación en la tabla de cachés. Se rehace si alguna cambia de sitio (`_haz_sitio`)."""
        t = estado["_tabla"]
        if t.get("bases") != estado["_bases"]:
            base = self._direcciones.base
            t["bases"] = dict(estado["_bases"])
            t["filas"] = np.array([((estado["_kc_ptr"][L.idx] - base) // 2 % 2**64, (estado["_vc_ptr"][L.idx] - base) // 2 % 2**64,
                                    estado["_bases"].get(L.idx, 0)) for L in self.capas], np.uint64)
        return t["filas"]

    def _solo_ultimas(self, T, J, capas, junta):
        return self.usa_gpu and J < T and not junta and self.capas[-1].idx not in capas

    def _ejecuta_filas(self, filas, con_logits, capas=(), junta=False, maximos=False):
        self._llama(filas, list(con_logits), capas, junta, maximos, self._solo_ultimas(len(filas), len(con_logits), capas, junta))

    def _llama(self, filas, con_logits, capas=(), junta=False, maximos=False, recorta=False):
        T, J = len(filas), len(con_logits)
        que = ABRE * self._abre | JUNTA * junta | ULTIMA * recorta | MAXIMOS * maximos
        cual, tablas, fil = {}, [], []
        for estado, pos in filas:
            c = cual.setdefault(id(estado["kc"]), len(cual))
            if c == len(tablas):
                tablas.append(self._donde_cache(estado))
            fil.append((c, pos))
        if recorta:
            fil += [fil[i] for i in con_logits]
        fil, con, mira = (np.array(x, np.uint64).reshape(-1) for x in (fil, con_logits, tuple(capas)))
        cac = tablas[0].reshape(-1) if len(tablas) == 1 else np.concatenate(tablas).reshape(-1)
        a, b = self._arg_arr, self.bf
        self._pasada(T, J, que, *self._reales, *a(self.tabla), *a(self._sitio), *a(fil), *a(cac), *a(con), *a(mira),
                     *a(self.pq), *a(self.ps), *a(self.pz), *a(self.pv), *a(b["qe"]), *a(b["se"]), *a(b["ze"]),
                     *self._direcciones.arg(), *a(b["h"]),
                     *(x for z in self._mesas for x in a(z)), *a(self.estados), *a(b["logits"]), *a(b["maximos"]))

    def avanza_tabla(self, estados, T, J, fil, con, lin, ent, capas=(), maximos=False):
        """Como `avanza_filas`, con las filas ya en tablas (engine/vuelta.py): `fil`, (cuál de `estados`, posición) de cada una y, detrás, otra
        vez las que piden logits; `con`, cuáles son; `ent`, los tokens de todas. Da sus logits, seguidos y sin acabar, y con `maximos` el mayor
        de cada `TROZO`, o nada."""
        cac, V = self.hazles_sitio(estados, lin).reshape(-1), self.lm_head.shape[0]
        self._entran(ent)
        mira, a, b = np.array(capas, np.uint64), self._arg_arr, self.bf
        recorta = self._solo_ultimas(T, J, capas, False)
        que = ABRE * self._abre | ULTIMA * recorta | MAXIMOS * maximos
        salen = b["logits"][:J * V], b["maximos"][:J * -(-V // TROZO) * maximos]

        def encola():
            self._pasada(T, J, que, *self._reales, *a(self.tabla), *a(self._sitio), *a(fil), *a(cac), *a(con), *a(mira),
                         *a(self.pq), *a(self.ps), *a(self.pz), *a(self.pv), *a(b["qe"]), *a(b["se"]), *a(b["ze"]),
                         *self._direcciones.arg(), *a(b["h"]),
                         *(x for z in self._mesas for x in a(z)), *a(self.estados), *a(b["logits"]), *a(b["maximos"]))
        if capas:
            self.lanza(encola, (), T)
            self.tandas += 1
            return salen
        if self._abre_lote(T) == 0:
            encola()
            ok = self._lote_fin() == 0
            self.tandas += T > 1
            self.repetidos += not ok
            if ok:
                return salen
        # La GPU no pudo con la tanda: cada fila como si estuviera sola, para que su resultado no dependa de las demás.
        activa, z, piden = self.conversacion(), np.empty(J * V, np.float32), {f: j for j, f in enumerate(con.tolist())}
        h = dequant_q4f(self._embed.filas(ent))
        try:
            for i, (c, pos) in enumerate(fil[:2 * T].reshape(-1, 2).tolist()):
                self.activa_conversacion(estados[c])
                self.b["h"][:] = h[i]
                self.ejecuta_paso(pos, logits=i in piden)
                if i in piden:
                    z[piden[i] * V:][:V] = b["logits"][:V]
        finally:
            self.activa_conversacion(activa)
        return z, z[:0]

    def ejecuta_paso(self, pos, logits=True):
        """Un token de la conversación activa, con su embedding en `b["h"]`."""
        if not 0 <= pos < self.contexto:
            raise ValueError(f"posición {pos} fuera de rango [0, {self.contexto})")
        fila, con, ok = [(self.conversacion(), pos)], [0] if logits else [], False
        self._entra(self.b["h"][None])
        if self.usa_gpu and self._lote_inicio is not None and self._abre_lote(1) == 0:
            self._llama(fila, con, recorta=not logits)
            ok = self._lote_fin() == 0
            if not ok:
                self.repetidos += 1
                self._entra(self.b["h"][None])
        if not ok:  # En la CPU, la última capa entera, como en Python: el producto recortado no promete los mismos bits.
            with self._solo_cpu():
                self._llama(fila, con)
        if not logits:
            return None
        lg = self.bf["logits"][:self.lm_head.shape[0]]
        if ok:
            self.trae(lg)
        return self._acaba_logits(lg)

    def resumen(self):
        n = sum(L.window is not None for L in self.capas)
        return f"[paso_glimmer] {len(self.capas)} Atención ({n} sliding, {len(self.capas) - n} full) | pesos: q4f | el recorrido, en OSIR"
