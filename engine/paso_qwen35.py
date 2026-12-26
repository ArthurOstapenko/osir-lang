"""El motor de Qwen3.5 con el recorrido en OSIR: cada pasada, de una o de varias conversaciones, es una sola llamada a
`q35_pasada` (lib/llm/paso_qwen35.osir), de los números de los tokens a los logits.

Es un `CompiladorLote` (engine/lote_gpu.py) y da los mismos bits: quien lo usa no nota la diferencia. Aquí queda juntar los
pesos, repartir la memoria (lote_osir.py) y abrir y cerrar los lotes de la GPU. Plan: docs/41.

Los pesos van en cinco zonas seguidas: `pq` los códigos de 4 bits, `ps` las escalas, `pz` los ceros empaquetados y `pv` las
normas y demás vectores. `tabla` dice dónde empieza cada uno (está explicada en el fichero .osir).
"""

import ctypes
import mmap
import os
import sys

import numpy as np

try:
    from .bloque_gpu import zona
    from .cuantiza import Q4B
    from .lote_gpu import TROZO, CapaAtencion, CapaDeltaNet, CompiladorLote, detecta_capas, pack_zp4
    from .lote_osir import CONVERSACIONES, Direcciones, LoteOsir, Vectores, _raiz, recorrido
except ImportError:
    from bloque_gpu import zona
    from cuantiza import Q4B
    from lote_gpu import TROZO, CapaAtencion, CapaDeltaNet, CompiladorLote, detecta_capas, pack_zp4
    from lote_osir import CONVERSACIONES, Direcciones, LoteOsir, Vectores, _raiz, recorrido

_VP, _I64, _U64, _F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
CABECERA, POR_CAPA, SITIOS = 32, 16, 22
TOKENS, EN_CPU, ULTIMA, MAXIMOS = 1, 2, 4, 8  # Los bits de `que` en `q35_pasada`.
# En las casillas 23 y 27 de `cfg`: las de los bits finos, y las de los cambios de pesos, están puestas.
FINO, EDITA = (int.from_bytes(x, "little") for x in (b"FINO", b"EDIT"))


def junta_pesos(mats):
    """Las matrices Q4B, seguidas: los códigos en `pq`, y las escalas y los ceros, de dos en dos por byte, en el mismo orden en `ps` y
    `pz`. Detrás de los códigos, en `pq`, los bits finos de las que los llevan. Pasan a mirar ahí. Devuelve las tres zonas, la palabra de `pq` en la
    que empieza cada una y la de sus bits finos, o 0. Si ya están así, no copia."""
    mats, donde, finos, palabras = list({id(m): m for m in mats}.values()), {}, {}, 0
    for m in mats:
        donde[id(m)] = palabras
        palabras += m.shape[0] * m.shape[1] // 8
    todas = palabras
    for m in mats:
        finos[id(m)] = 0 if m.finos is None else todas
        todas += 0 if m.finos is None else m.finos.size // 4
    zonas = [_raiz(a) for a in (mats[0].qs, mats[0].sc, getattr(mats[0], "zp4", mats[0].qs))]
    if [(a.dtype, a.size) for a in zonas] == [(np.uint32, todas), (np.float32, palabras // 4), (np.uint8, palabras // 8)] and all(
            hasattr(m, "zp4") and [a.ctypes.data for a in (m.qs, m.sc, m.zp4)] == [zonas[0].ctypes.data + 4 * q, zonas[1].ctypes.data + q, zonas[2].ctypes.data + q // 8]
            for m in mats for q in [donde[id(m)]]) and all(m.finos is None or m.finos.ctypes.data == zonas[0].ctypes.data + 4 * finos[id(m)] for m in mats):
        return zonas, donde, finos
    pq, ps, pz = zonas = [zona(todas, np.uint32), zona(palabras // 4), zona(palabras // 8, np.uint8)]
    pb = pq.view(np.uint8)
    for i, m in enumerate(mats):  # De una en una, para no tener los pesos dos veces.
        if sys.platform == "darwin" and i % 16 == 0:  # `malloc` se guarda lo que va quedando libre si no se le pide.
            ctypes.CDLL(None).malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
        (n, k), q = m.shape, donde[id(m)]
        ceros = m.zp4 if hasattr(m, "zp4") else pack_zp4(-m.zp.astype(np.float32) if m.zp.dtype == np.uint8 else m.zp)
        for campo, z, de, ancho, a in (("qs", pb, 4 * q, k // 2, m.qs), ("sc", ps, q // 4, k // 32, m.sc), ("zp4", pz, q // 8, k // 64, ceros)):
            hueco = z[de:de + n * ancho].reshape(n, ancho)
            hueco[...] = a.reshape(n, ancho)
            setattr(m, campo, hueco)
        if m.finos is not None:
            hueco = pb[4 * finos[id(m)]:][:m.finos.size].reshape(m.finos.shape)
            hueco[...] = m.finos
            m.finos = hueco
    return zonas, donde, finos


def _matrices(L):
    return (L.gu, L.down, *((L.qkvzba, L.out) if isinstance(L, CapaDeltaNet) else (L.qkv, L.o)))


def elige(lib, cfg, capas, lm_head, embed):
    """La clase del motor de Qwen3.5 (`lote_osir.recorrido`). Los bits finos solo los usa el recorrido en OSIR: con ellos va siempre ese."""
    if any(getattr(m, "finos", None) is not None for m in (lm_head, embed)) and os.environ.get("OSIR_PASO") != "python":
        return LoteQwen35
    return LoteQwen35 if recorrido(lib, LoteQwen35.admite(cfg, capas, lm_head, embed), "q35_pasada") else CompiladorLote


class LoteQwen35(LoteOsir):
    """`embed`: el embedding de 4 bits, para que entren números de tokens."""

    CON_FINOS = True
    # Las filas de una conversación, todas en una tanda (`q35_tandas`). El servidor en OSIR lo hace, y antes guarda su estado por si la GPU
    # falla; aquí no se guarda, así que solo lo ponen las pruebas.
    junta = 0

    @staticmethod
    def admite(cfg, capas, lm_head, embed):
        """Por qué no puede con este modelo, o None."""
        c = cfg.get("text_config", cfg)
        capas = detecta_capas(c, capas)
        deltas, atenciones = ([L for L in capas if isinstance(L, t)] for t in (CapaDeltaNet, CapaAtencion))
        if not deltas or not atenciones or len(deltas) + len(atenciones) < len(capas):
            return "espera capas DeltaNet y de atención"
        if any(L.gate_act != "silu" for L in deltas) or any(not L.interleaved_gate or not L.has_gate or not L.qk_norm or L.qn is None or L.kn is None
                                                            or L.window is not None or not L.rot or L.qk_scale != 1 for L in atenciones):
            return "espera la puerta silu en la DeltaNet y, en la atención, la puerta junto a las consultas y sin ventana"
        if any(L.n_post_attn is not None or L.n_post_ff is not None for L in capas):
            return "espera las capas sin normas detrás de cada bloque"
        if (len({(L.nk, L.nv, L.dk, L.dv) for L in deltas}) > 1 or len({(L.h, L.hkv, L.dh, L.rot) for L in atenciones}) > 1
                or len({(L.eps, L.gu.shape, L.down.shape) for L in capas}) > 1):
            return "las capas de cada tipo tienen que ser iguales"
        for m in (lm_head, embed, *(m for L in capas for m in _matrices(L))):
            if not isinstance(m, Q4B) or m.shape[1] % 64:
                return "solo admite pesos Q4B con un número de columnas múltiplo de 64"
        return None

    def __init__(self, lib_path, cfg, capas, norm_final, lm_head, cos, sin, contexto=4096, chunk=512, destino="auto", gemv_helper=None, *, embed):
        falla = self.admite(cfg, capas, lm_head, embed)
        if falla:
            raise ValueError(f"el paso en OSIR es el de Qwen3.5: {falla}")
        capas = detecta_capas(cfg.get("text_config", cfg), capas)
        self._deltas, self._atenciones = ([L for L in capas if isinstance(L, t)] for t in (CapaDeltaNet, CapaAtencion))
        D, A, contexto = self._deltas[0], self._atenciones[0], int(contexto)
        if min(len(cos), len(sin)) < contexto:
            raise ValueError(f"las tablas de RoPE llegan a {min(len(cos), len(sin))} posiciones y se piden {contexto}")
        antes = _raiz(lm_head.qs)
        zonas, donde, finos = junta_pesos([embed, lm_head, *(m for L in capas for m in _matrices(L))])
        self._mide = {"sa": (len(self._deltas), D.nv, D.dv, D.dk), "an": (len(self._deltas), 4, D.cdim)}
        hueco = lambda n: Direcciones(CONVERSACIONES * (4 * int(n) + mmap.PAGESIZE))  # noqa: E731
        self._pozos = {"sa": hueco(np.prod(self._mide["sa"])), "sb": hueco(np.prod(self._mide["sa"])), "an": hueco(np.prod(self._mide["an"])),
                       "kv": hueco(len(self._atenciones) * contexto * A.hkv * A.dh)}
        super().__init__(lib_path, cfg, capas, norm_final, lm_head, cos, sin, contexto=contexto, chunk=chunk, destino=destino, gemv_helper=gemv_helper)
        for nombre in ("q35_pasada_sitio", "q35_pasada", "q35_tandas"):
            if not hasattr(self.lib, nombre):
                raise RuntimeError(f"la biblioteca no tiene {nombre}: hay que volver a construirla")
        self._pasada, self._tandas = self.lib.q35_pasada, self.lib.q35_tandas
        self._pasada.argtypes, self._pasada.restype = [_U64] * 3 + [_F32] * 3 + [_VP, _I64] * 25, None
        self._tandas.argtypes, self._tandas.restype = [_U64] * 3 + [_VP, _I64] * 8, None
        self._reales = _F32(self.eps_final), _F32(1.0 / np.sqrt(D.dk)), _F32(float(np.float32(A.dh ** -0.5)))
        self.vocabulario = embed.shape[0]
        self.pq, self.ps, self.pz = zonas
        self._pon_pesos(zonas, antes, self._prepara_tablas(donde, finos, lm_head, embed), self.lib.q35_pasada_sitio, slice(16, SITIOS))
        self._sin_cambios = self.tabla, self.pv
        # Los tres de detrás de `pz` solo se usan con las matrices de un GGUF, que aquí van por `CompiladorLote`.
        self._sobran = zonas[0].view(np.uint16), zonas[0].view(np.float16), np.zeros(1, np.uint32)
        self._pon_antes()
        self.prepara_filas(1)

    def _pon_antes(self):
        """Los argumentos de la pasada que no cambian de una a otra: los pesos y las reservas de las conversaciones."""
        z = self.pesos
        self._antes = sum((self._arg_arr(a) for a in (z[0], z[0].view(np.uint8), *z[1:], *self._sobran, self.pv)), ()) + sum(
            (self._pozos[n].arg(t) for n, t in (("sa", np.float32), ("sb", np.float32), ("an", np.float32), ("kv", np.float16))), ())

    def pon_ediciones(self, ediciones):
        """Como en `CompiladorLote`: (matriz, primera fila, filas, A, Bᵀ) por cambio, o ninguno. Van detrás de los vectores, con su lista en
        la tabla, como las deja parche.osir, y las suma la propia pasada."""
        if ediciones and not hasattr(self.lib, "llm_lowrank_suma_filas"):
            raise ValueError("la biblioteca no suma cambios de pesos: hay que volver a construirla")
        cual = {id(m): 4 * i + j for i, L in enumerate(self.capas) for j, m in enumerate(_matrices(L))} | {id(self.lm_head.raw): 4 * len(self.capas)}
        # La última capa calcula aparte las claves y los valores de casi todas las filas: un cambio que también toque las consultas va en dos.
        corte = {id(L.qkv): 2 * L.h * L.dh for L in self._atenciones}
        tabla, pv = self._sin_cambios
        lista, trozos, sitio = [], [pv], pv.size
        for mat, off, filas, a, bt in ediciones:
            if id(mat) not in cual:
                raise KeyError("la matriz editada no está en el plan")
            a, bt = (np.ascontiguousarray(x, np.float32) for x in (a, bt))
            r, medio = a.shape[1], min(max(corte.get(id(mat), 0) - off, 0), filas)
            if a.shape != (filas, r) or bt.shape != (r, mat.shape[1]) or not 0 <= off <= mat.shape[0] - filas:
                raise ValueError(f"el cambio no mide lo que la matriz: {a.shape} y {bt.shape} en {mat.shape}, desde la fila {off}")
            for de, n in ((0, medio), (medio, filas - medio)):
                if n:
                    lista += [cual[id(mat)], 0, off + de, n, r, sitio + de * r, sitio + a.size, 0]
            trozos += [a.reshape(-1), bt.reshape(-1)]
            sitio += a.size + bt.size
        if lista:
            tabla, pv, vieja = np.concatenate([tabla, np.array(lista, np.uint64)]), zona(sitio), tabla
            np.concatenate(trozos, out=pv)
            tabla[26:31] = vieja.size, EDITA, len(lista) // 8, max(lista[4::8]), 4 * len(self.capas) in lista[::8]
            self.registra([pv])
        if self.pv is not self._sin_cambios[1]:
            self._suelta_lista([self.pv])
        tabla[19] = self.filas
        self.tabla, self.pv, self._edicion = tabla, pv, self._edicion + 1
        self._pon_antes()
        self._pon_mesas()

    def _prepara_tablas(self, donde, finos, lm_head, embed):
        vectores, D, A = Vectores(), self._deltas[0], self._atenciones[0]
        vector = vectores.pon
        cfg = self.tabla = np.zeros(CABECERA + POR_CAPA * len(self.capas), np.uint64)
        # Las tablas de RoPE pueden traer más dimensiones de las que giran: la pasada las quiere justas.
        cfg[:21] = [len(self.capas), self.dim, self.capas[0].down.shape[1], D.nk, D.nv, D.dk, D.dv, A.h, A.hkv, A.dh, A.rot,
                    self.contexto_max, self.chunk, lm_head.shape[0], donde[id(embed)], donde[id(lm_head)], vector(self.norm_final),
                    *(vector(t[:self.contexto_max, :A.rot // 2]) for t in (self.cos, self.sin)), 1, TROZO]
        cfg[21:24] = finos[id(embed)], finos[id(lm_head)], FINO
        cuantas = [0, 0]
        for i, L in enumerate(self.capas):
            c, atencion = cfg[CABECERA + POR_CAPA * i:][:POR_CAPA], isinstance(L, CapaAtencion)
            c[:4] = atencion, cuantas[atencion], vector(L.n1), vector(L.n2)
            c[4:8] = [donde[id(m)] for m in _matrices(L)]
            cuantas[atencion] += 1
            suyos = (L.qn, L.kn) if atencion else (L.conv, L.A, L.dt, L.norm)
            c[8:8 + len(suyos)] = [vector(a) for a in suyos]
            c[12:16] = [finos[id(m)] for m in _matrices(L)]
        return vectores.zona()

    # --- la memoria -------------------------------------------------------------------------

    def _de_conversacion(self, a):
        return any(p.tiene(a) for p in self._pozos.values())

    def reinicia(self, monta=True):
        """El estado de cada conversación, en cuatro zonas: el de la DeltaNet dos veces, los anillos y las cachés."""
        if self._residentes:
            self._suelta_lista(self._residentes)
        A, pide = self._atenciones[0], self._pozos
        sa, sb = (pide[n].pide(self._mide["sa"], np.float32) for n in ("sa", "sb"))
        an = pide["an"].pide(self._mide["an"], np.float32)
        kv = pide["kv"].pide((2, len(self._atenciones), self.contexto, A.hkv, A.dh))
        # `sb` y las cachés se escriben antes de leerse. Estas, no, y pueden traer lo de una conversación anterior.
        sa[...], an[...] = 0, 0
        self._S0, self._S1, self.anillo = ({L.idx: z[i] for i, L in enumerate(self._deltas)} for z in (sa, sb, an))
        self.kc, self.vc = ({L.idx: z[i] for i, L in enumerate(self._atenciones)} for z in kv)
        self._kc_ptr, self._vc_ptr = ({i: a.ctypes.data for i, a in d.items()} for d in (self.kc, self.vc))
        self.S, self.S2, self._delta_filas, self._bases, self._planes = self._S0, self._S1, {}, {}, {}
        fila = [pide[n].donde(z) for n, z in (("sa", sa), ("sb", sb), ("an", an), ("kv", kv[0]), ("kv", kv[1]))]
        self._tabla = {"fila": np.array([*fila, self.contexto, 0, 0], np.uint64)}
        self._residentes = [sa, sb, an, kv]
        return self._residente_si_nuevo(*self._residentes) if self.usa_gpu else 0

    def _zonas_de_filas(self, n, J):
        V = self.lm_head.shape[0]
        self.tabla[19] = n
        self._reparto = [np.zeros(4 * n, np.uint64), np.zeros(n, np.uint64), np.zeros((n, 2), np.uint64), np.zeros(2, np.uint64)]
        return {"h": zona(n * self.dim), "ent": zona(n, np.uint32), "logits": zona(J * V), "maximos": zona(J * -(-V // TROZO))}

    # --- la pasada --------------------------------------------------------------------------

    def _entra(self, h):
        h = np.asarray(h, np.float32)
        zona_h = self.bf["h"][:h.size]
        self.escribe(zona_h, h)
        return [], (zona_h,)

    def _ultima(self, T, J):
        """¿Va la última capa solo con las filas que piden logits? En la CPU no: el producto recortado no promete los mismos bits."""
        return self.usa_gpu and J < T and isinstance(self.capas[-1], CapaAtencion)

    def _solo_ultimas(self, T, J, capas, junta):
        return self._ultima(T, J)

    def _llama(self, T, J, que, fil, don, con, ent, de=0):
        """Una pasada. Sus logits quedan en `logits` desde la fila `de`."""
        a, b, V = self._arg_arr, self.bf, self.lm_head.shape[0]
        self._pasada(T, J, que, *self._reales, *a(self.tabla), *a(self._sitio), *a(fil), *a(don), *a(con), *a(ent), *self._antes, *a(b["h"]),
                     *(x for z in self._mesas for x in a(z)), *a(b["logits"][de * V:]), *a(b["maximos"]))

    def _ejecuta_filas(self, filas, con_logits, capas=(), junta=False, maximos=False):
        if capas or junta:
            raise ValueError("Qwen3.5 no lleva borrador")
        T, con = len(filas), list(con_logits)
        recorta = self._solo_ultimas(T, len(con), capas, junta)
        fil = [(i, pos) for i, (_, pos) in enumerate(filas)]
        fil = np.array(fil + [fil[i] for i in con] * recorta, np.uint64).reshape(-1)
        don = np.concatenate([estado["_tabla"]["fila"] for estado, _ in filas])
        self._llama(T, len(con), ULTIMA * recorta | MAXIMOS * maximos, fil, don, np.array(con, np.uint64), self.bf["ent"])

    def _una(self, pos, don, logits, h=None, de=0, gpu=True):
        """Una fila sola, con su embedding o con el token que ya está en `ent`: en la GPU y, si no puede, en la CPU. True si ha ido en la GPU."""
        que = TOKENS if h is None else 0
        fil, con, ent = np.array([0, pos] * 2, np.uint64), np.zeros(int(logits), np.uint64), self.bf["ent"]
        if gpu and self.usa_gpu and self._lote_inicio is not None and self._abre_lote(1) == 0:
            self._llama(1, len(con), que | ULTIMA * self._ultima(1, len(con)), fil, don, con, ent, de)
            if self._lote_fin() == 0:
                return True
            self.repetidos += 1
            if h is not None:
                self._entra(h)
        with self._solo_cpu():
            self._llama(1, len(con), que | EN_CPU, fil, don, con, ent, de)
        return False

    def _en(self, pos, logits, h=None):
        """Un token de la conversación activa."""
        if not 0 <= pos < self.contexto:
            raise ValueError(f"posición {pos} fuera de rango [0, {self.contexto})")
        if h is not None:
            self._entra(h)
        ok = self._una(pos, self._tabla["fila"], logits, h)
        self.S, self.S2 = (self._S0, self._S1)[::1 if pos & 1 else -1]
        if not logits:
            return None
        lg = self.bf["logits"][:self.lm_head.shape[0]]
        if ok:
            self.trae(lg)
        return self._acaba_logits(lg)

    def ejecuta_paso(self, pos, logits=True):
        """Un token de la conversación activa, con su embedding en `b["h"]`."""
        return self._en(pos, logits, self.b["h"])

    def paso_token(self, token, pos, logits=True):
        """Lo mismo, con el número del token."""
        if not 0 <= token < self.vocabulario:  # Los pesos van seguidos: leería la matriz de al lado.
            raise IndexError(f"el token {token} no está en el vocabulario")
        self.escribe(self.bf["ent"], np.array([token], np.uint32))
        return self._en(pos, logits)

    def lee(self, tokens, pos, piden=0):
        """Unos tokens seguidos de la conversación activa, desde `pos` y todos en una pasada: los mismos bits que de uno en uno. Da los logits de
        los `piden` últimos, o None. Caben `filas`, y `filas_logits` con logits (`prepara_filas`)."""
        T, J, ent = len(tokens), int(piden), np.array(tokens, np.int64)
        if not (0 < T <= self.filas and 0 <= J <= min(T, self.filas_logits) and 0 <= pos <= self.contexto - T):
            raise ValueError(f"{T} tokens desde {pos}, {J} con logits: caben {self.filas} y {self.filas_logits}, y el contexto es de {self.contexto}")
        if ent.min() < 0 or ent.max() >= self.vocabulario:  # Los pesos van seguidos: leería la matriz de al lado.
            raise IndexError(f"hay tokens que no están en el vocabulario, que va de 0 a {self.vocabulario - 1}")
        ultimo, V, z = pos + T - 1, self.lm_head.shape[0], self.bf["logits"]
        if T > 1 and self.usa_gpu and self._lote_inicio is not None:
            # La pasada escribe encima del estado del que parte. Las claves y los valores no: repetirla escribe lo mismo en el mismo sitio.
            suyas = [*(self._S1 if pos & 1 else self._S0).values(), *self.anillo.values()]
            for a in suyas:
                self.trae(a)
            antes = [a.copy() for a in suyas]
            self.escribe(self.bf["ent"], ent.astype(np.uint32))
            if self._abre_lote(T) == 0:
                fil = [(0, pos + i) for i in (*range(T), *range(T - J, T))]
                self._llama(T, J, TOKENS | ULTIMA * self._ultima(T, J), np.array(fil, np.uint64).reshape(-1), self._tabla["fila"],
                            np.arange(T - J, T, dtype=np.uint64), self.bf["ent"])
                if self._lote_fin() == 0:
                    self.tandas += 1
                    self.S, self.S2 = (self._S0, self._S1)[::1 if ultimo & 1 else -1]
                    if not J:
                        return None
                    self.trae(z[:J * V])
                    return np.stack([self._acaba_logits(z[j * V:(j + 1) * V]) for j in range(J)])
                self.repetidos += 1
            for a, x in zip(suyas, antes):
                self.escribe(a.reshape(-1), x)
        salen = [self.paso_token(t, pos + i, i >= T - J) for i, t in enumerate(ent.tolist())]
        return np.stack(salen[T - J:]) if J else None

    def avanza_tabla(self, estados, T, J, fil, con, lin, ent, capas=(), maximos=False):
        """Como `avanza_filas`, con las filas ya en tablas (engine/vuelta.py): `fil`, (cuál de `estados`, posición) de cada una, y `ent`, sus
        tokens; `con`, cuáles piden logits. Da sus logits, seguidos y sin acabar, y con `maximos` el mayor de cada `TROZO`, o nada."""
        a, V, (fit, cot, tan, res), suyos = self._arg_arr, self.lm_head.shape[0], self._reparto, self.bf["ent"]
        self._tandas(T, J, self.junta, *a(fil[:2 * T]), *a(con), *a(ent), *a(fit), *a(suyos), *a(cot), *a(tan), *a(res))
        cuantas, falla = res.tolist()
        if falla:
            raise ValueError("piden logits filas que no son la última de su conversación")
        if self.lote_cuda:
            self._anuncia(suyos)
        don = np.concatenate([e["_tabla"]["fila"] for e in estados])
        for ini, n in tan[:cuantas][::-1].tolist():
            j = J if ini + n == T else 0
            que = TOKENS | ULTIMA * self._ultima(n, j) | MAXIMOS * bool(maximos and j)
            ok = self._abre_lote(n) == 0
            if ok:
                self._llama(n, j, que, fit[2 * ini:2 * (ini + n + j)], don, cot[:j], suyos[ini:])
                ok = self._lote_fin() == 0
                self.tandas += n > 1
                self.repetidos += not ok
            if not ok:  # La GPU no pudo con la tanda: cada fila como si estuviera sola, para que su resultado no dependa de las demás.
                maximos, piden, juntas = False, {f: i for i, f in enumerate(cot[:j].tolist())}, suyos[ini:ini + n].copy()
                for i, (c, pos) in enumerate(fit[2 * ini:2 * (ini + n)].reshape(-1, 2).tolist()):
                    self.escribe(suyos[:1], juntas[i:i + 1])
                    self._una(pos, estados[c]["_tabla"]["fila"], i in piden, de=piden.get(i, 0), gpu=n > 1)
        return self.bf["logits"][:J * V], self.bf["maximos"][:J * -(-V // TROZO) * bool(maximos)]

    def resumen(self):
        return f"[paso_qwen35] {len(self._deltas)} DeltaNet, {len(self._atenciones)} Atención | pesos: q4b_zp4 | el recorrido, en OSIR"
