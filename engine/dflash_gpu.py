"""El borrador DFlash o DFlash-2 en la GPU, junto al modelo completo (glimmer_gpu.py).

Los estados del modelo completo no salen de la GPU: `observa` los lee de donde los dejó
`avanza_bloque`. Por pasada solo cruzan los máximos de los logits por trozos de 64 y los trozos que
pueden tener un candidato: con 15 huecos y 202.048 tokens, 0,25 MB en vez de 12. La elección entre
los candidatos sigue en la CPU, en OSIR (borrador.py): son 16 productos de 256 por hueco.

    from glimmer_gpu import GlimmerGPU
    m = GlimmerGPU(dir); B = dflash.abre(dir_borrador, m)
"""

import numpy as np

from bloque_gpu import F32, U64, Atencion, Estados, arg, propia, zona
from borrador import selector
from dflash import DFlash, bf16
from lote_gpu import TROZO, detecta_peso


class Contexto:
    """Lo que el borrador sabe de una conversación: las claves y los valores de las posiciones [base, pos)."""

    def __init__(self, red, filas):
        n = red.nl * filas * red.hkv * red.dh
        self.zona = red._cache(2 * n)
        self.kc, self.vc = (z.reshape(red.nl, filas, red.hkv, red.dh) for z in (self.zona[:n], self.zona[n:]))
        self.pos = self.base = 0

    @property
    def cero(self):
        """La posición de la primera fila de `kc` y `vc`."""
        return self.base

    def salta(self, base, pos):
        """Sabe lo de [base, pos), y nada más."""
        self.base, self.pos = base, pos

    def vista(self, desde, hasta):
        """Las claves de cada capa y luego los valores, de esas posiciones."""
        return [z[desde - self.cero:hasta - self.cero] for z in (*self.kc, *self.vc)]


class EnAnillos(Contexto):
    """Lo mismo, con la memoria de la GPU por páginas (paginas_gpu.py): la posición p y la p + `vuelta` caen en el mismo sitio."""
    cero = 0

    def __init__(self, red, paginas, vuelta):
        self.vuelta, self.trozo, self.anillos = vuelta, red.motor.chunk, paginas.anillos(2 * red.nl, 2 * red.hkv * red.dh, vuelta)
        zonas = [z.reshape(-1, red.hkv, red.dh) for z in self.anillos]
        self.kc, self.vc = zonas[:red.nl], zonas[red.nl:]
        self.salta(0, 0)

    def salta(self, base, pos):
        self.base, self.pos, self.tope = base, pos, pos  # `tope`: hasta dónde se ha escrito.

    def vista(self, desde, hasta):
        cero = desde // self.vuelta * self.vuelta
        return [z[desde - cero:hasta - cero] for z in (*self.kc, *self.vc)]

    def primera(self, hasta):
        """La primera posición que sabrá cuando haya escrito hasta `hasta`. Siempre donde empieza un trozo de la atención: si no, lo que propone
        dependería de lo que hubiera antes."""
        return max(self.base, -((self.vuelta - max(self.tope, hasta)) // self.trozo) * self.trozo)

    def escribe(self, n, visto):
        """Antes de escribir `n` posiciones más, viendo desde `visto`."""
        self.tope, self.base = max(self.tope, self.pos + n), self.primera(self.pos + n)
        self.cero = max(self.base, visto) // self.vuelta * self.vuelta


class DFlashGPU(DFlash):
    """Con `tandas`, para esas conversaciones a la vez (`abre_contexto`, `propone_tanda`, `observa_tanda`) y hasta `huecos`
    tokens cada una: los pesos se leen una vez para todas, y cada una da los mismos bits que sola. Sin `tandas`, para una,
    que es el propio objeto."""

    # Cuántos conviene proponer: con el ancla, las 4 filas que comparten pesos en una tesela. Medido en una
    # L4 con 3, 7 y 15 (docs/07 §5.104); con 15 va más despacio que sin borrador.
    huecos = 3
    vuelta = 0  # Con `pon_paginas`, las posiciones de un anillo.

    cero = Contexto.cero  # Sin tandas, el borrador es también el contexto de su única conversación.

    def __init__(self, directorio, m, filas=32, tandas=0, huecos=None):
        super().__init__(directorio, m.g, m.embebe, m.cabeza, m.contexto)
        o = self.motor = m.motor
        if self.dim != o.dim:
            raise ValueError(f"el borrador tiene {self.dim} columnas y el modelo {o.dim}")
        if huecos is not None:
            if not 1 <= huecos <= self.k:
                raise ValueError(f"este borrador propone de 1 a {self.k} tokens")
            self.huecos = huecos
        T1 = (self.huecos if tandas else self.k) + 1  # filas de una conversación en la red
        T, D = max(tandas, 1) * T1, self.dim
        if o.filas < max(filas, T) or not o.bf:
            m.prepara_bloque(max(filas, T), self.capas_maestro)
        self.filas, self.tandas = filas, tandas
        J, V = len(self.capas_maestro), o.lm_head.shape[0]
        if V < TROZO or T > o.filas:
            raise ValueError(f"vocabulario de {V} y bloques de {T}: hacen falta {TROZO} tokens y caben {o.filas} filas")
        self.kv = None  # la caché de la CPU no se usa
        C = o.chunk
        claves = max(self.contexto if w is None else min(w, self.contexto) for w in self.ventana)
        # Con ventana en todas las capas basta con guardar lo que se ve. Al llenarse, lo que aún se ve pasa al principio, y con el
        # doble de sitio nunca se pisa: se puede repetir si la GPU falla a medias.
        self.vista = None if None in self.ventana else claves + C
        self.caben = self.contexto + 64 if self.vista is None else min(self.contexto + 64, 2 * self.vista + max(filas, T1))
        self.nc = -(-V // TROZO)
        self.nd = 2 * self.nucleo * (D // self.grupo) if self.v2 else 0  # Núcleos de las dos convoluciones de una capa.
        t = self.top if self.v2 else 1
        elige = {"ini": zona(T * t, np.uint32), "cand": zona(T * t * TROZO)}
        self._zonas = []
        self._prepara(T1, T, J, claves)
        self.b |= elige
        self._zonas += elige.values()
        self._selector = selector(self, max(tandas, 1), T1 - 1) if self.v2 else None
        if not tandas:
            c = Contexto(self, self.contexto + 64)
            self.kc, self.vc, self.base = c.kc, c.vc, 0
            self._zonas.append(c.zona)
        o.registra(self._zonas)

    def _cache(self, n):
        return zona(n, np.float16)

    def _prepara(self, T1, T, J, claves):
        """Los pesos y la memoria de trabajo, para bloques de `T1` filas y `T` entre todas. `J`: estados por token. `claves`: las que ve una fila."""
        o, D, V, filas = self.motor, self.dim, self.motor.lm_head.shape[0], self.filas
        self.cos, self.sin, self.norma, self.norma_contexto = map(propia, (self.cos, self.sin, self.norma, self.norma_contexto))
        # Cada conversación, con su memoria de trabajo: con OSIR_CUDA_GRAFOS=ramas van a la vez.
        self.ats = [Atencion(o, T1, self.h, self.hkv, self.dh, claves, trozos=True) for _ in range(max(self.tandas, 1))]
        self.pesos, fijos = {}, [self.norma, self.norma_contexto, self.cos, self.sin]
        for i, L in enumerate(self.capas):
            for n in ("q", "kv", "o", "gu", "down"):
                self._peso(L[n])
            for n in ("qn", "kn", "n1", "n2"):
                L[n] = propia(L[n])
                fijos.append(L[n])
            for lado in ("attention", "mlp") if self.v2 else ():
                L[lado] = propia(L[lado][0]), L[lado][1]
                self._peso(L[lado][1])
                fijos.append(L[lado][0])
        self._peso(self.fc)
        ff = max(L["gu"].shape[0] for L in self.capas)
        b = {"j": filas * J * D, "h": T * D, "h2": T * D, "x": T * D, "x2": T * D, "y": T * D, "r": T * ff, "act": T * ff // 2,
             "z": T * V, "pm": T * self.nc, "a": T * self.h * self.dh, "q": T * self.h * self.dh, "nq": T * self.h,
             "kv": max(filas, T) * 2 * self.hkv * self.dh, "nk": max(filas, T) * 2 * self.hkv, "c": filas * D, "cx": filas * D}
        if self.v2:
            self._peso(self.proyeccion)
            b |= {"din": T * self.nd, "ph": T * self.proyeccion.shape[0]}
        self.b = {n: zona(v) for n, v in b.items()}
        self._planes, self._planes_de = {}, (None, None)
        o.pon_pesos_de_fuera(self.pesos.values())
        o._residente_si_nuevo(*(a for p in self.pesos.values() for a in p.arrays))
        self._zonas = [*self.b.values(), *(z for at in self.ats for z in at.b.values()), *fijos]

    # --- conversaciones ------------------------------------------------------------------------

    def pon_paginas(self):
        """Los contextos que se abran desde ahora toman la memoria de la reserva del motor. RuntimeError si no puede ser o no compensa."""
        p, fila = self.motor.paginas, 2 * self.hkv * self.dh
        if self.vista is None:
            raise RuntimeError("el borrador lo guarda todo")
        vuelta = p.da_la_vuelta(fila, self.vista + max(self.filas, self.huecos + 1))
        if vuelta > 2 * self.caben:
            raise RuntimeError(f"las páginas son de {p.grano >> 10} KiB, demasiado para la caché de este borrador")
        self.vuelta = vuelta

    def pide(self):
        """Las páginas de un contexto."""
        return 2 * self.nl * self.vuelta * 2 * self.hkv * self.dh // self.motor.paginas.grano

    def abre_contexto(self):
        if self.vuelta:
            return EnAnillos(self, self.motor.paginas, self.vuelta)
        c = Contexto(self, self.caben)
        self.motor.registra([c.zona])
        if not self.motor.sube([c.zona], ceros=True):
            self.cierra_contexto(c)
            raise RuntimeError("no cabe en la GPU lo que el borrador guarda de otra conversación")
        return c

    def cierra_contexto(self, c):
        if self.vuelta:
            return self.motor.paginas.devuelve(c.anillos)
        self.motor.olvida([c.zona])

    def _desde(self, pos):
        """La primera posición que ve la red al proponer desde `pos`."""
        C = self.motor.chunk
        return 0 if self.vista is None else max(0, pos + 1 - max(self.ventana)) // C * C

    def sigue(self, c, pos, hasta):
        """La conversación `c` está en `pos` y va a leer hasta `hasta`. Lo que no llegará a verse no hace falta observarlo: `c.pos`
        queda en la primera posición que hay que darle."""
        c.pos = min(c.pos, pos)
        if c.pos < pos or c.pos < c.base or c.pos < self._desde(hasta):
            C = self.motor.chunk
            desde = -(-max(self._desde(hasta), pos) // C) * C
            c.salta(desde, desde)

    def recuerda(self, c, n, mas=0):
        """Tras `mas` posiciones más, ¿seguirá lo que ahora sabe de antes de `n` y se ve desde ahí?"""
        if self.vuelta:
            return c.primera(c.pos + mas) <= max(c.base, self._desde(n))
        return c.pos + mas - c.base <= len(c.kc[0]) or self._desde(c.pos) <= max(c.base, self._desde(n))

    def foto(self, c, pos=None):
        """Una copia de lo que sabe de una conversación, o de sus `pos` primeras posiciones, para empezar otras desde ahí con `pon_foto`."""
        zonas = c.vista(c.base, max(c.base, c.pos if pos is None else min(c.pos, pos)))
        for z in zonas:
            self.motor.trae(z)
        return {"base": np.array(c.base), "kc": np.stack(zonas[:self.nl]), "vc": np.stack(zonas[self.nl:])}

    def pon_foto(self, c, foto):
        kc, vc, n, caben = foto["kc"], foto["vc"], foto["kc"].shape[1], self.vuelta or len(c.kc[0])
        if kc.shape != vc.shape or kc.shape != (self.nl, n, *c.kc[0].shape[1:]) or not kc.dtype == vc.dtype == c.kc[0].dtype or n > caben and not self.vuelta:
            raise ValueError("la foto es de otro borrador")
        pos = int(foto["base"]) + n
        c.salta(pos - min(n, caben), pos)  # De una foto más larga que el anillo, el final.
        for z, y in zip(c.vista(c.base, pos), (*kc, *vc)):
            self.motor.escribe(z.reshape(-1), y[n - min(n, caben):])

    def copia_de(self, c, otro):
        """Las llamadas que hacen lo que `pon_foto` con lo que sabe de otra conversación abierta, sin pasar por el host."""
        c.salta(otro.base, otro.pos)
        de, a = (x.vista(otro.base, otro.pos) for x in (otro, c))
        return [self.motor.llama_copia(x.reshape(-1), y.reshape(-1)) for x, y in zip(de, a)] if c.pos > c.base else []

    def _haz_sitio(self, c, n):
        """Que quepan `n` posiciones más en la caché de `c`."""
        if self.vuelta:
            return c.escribe(n, self._desde(c.pos))
        if c.pos + n - c.base <= len(c.kc[0]):
            return
        base, calls = self._desde(c.pos), []
        for z in (*c.kc, *c.vc):
            a, b, m = ((v - c.base) * self.hkv * self.dh // 2 for v in (base, c.pos, c.base + c.pos - base))
            z = z.reshape(-1).view(np.float32)
            calls.append((self.motor._req_fn("q35_copy"), arg(z[a:b]) + arg(z[:m])))
        if c.pos > base:
            self._lanza(calls)
        c.base = base

    def _peso(self, m):
        self.pesos[id(m)] = detecta_peso(m)

    def zonas(self):
        """Lo que ocupa en la GPU además de los pesos."""
        return self._zonas

    def bytes_gpu(self):
        return sum(a.nbytes for a in self._zonas) + sum(a.nbytes for p in self.pesos.values() for a in p.arrays)

    def cierra(self):
        self.motor._suelta_lista(self._zonas + [a for p in self.pesos.values() for a in p.arrays])
        self._zonas = []

    def _lin(self, calls, x, m, y, T):
        self.motor._call_lin(calls, x, self.pesos[id(m)], y, "gpu", T)

    def _lanza(self, calls, entra=()):
        def encola():
            for fn, args in calls:
                fn(*args)
        self.motor.lanza(encola, entra)

    def observa(self, tokens, ocultos):
        n, o, d = len(ocultos), self.motor, self.dim
        if self.pos + n > self.contexto:
            raise ValueError("contexto lleno")
        if isinstance(ocultos, Estados) and ocultos.m is o:
            return self.observa_tanda([(self, 0, n)], ocultos.datos, ocultos.filas)
        for i in range(0, n, self.filas):
            T = min(self.filas, n - i)
            o.escribe(self.b["j"][:T * self.fc.shape[1]], np.asarray(ocultos[i:i + T], np.float32))
            self._anotadas([(self, T)])

    def observa_tanda(self, segmentos, datos, filas):
        """Añade a cada contexto los estados de unos tokens ya aceptados: `segmentos` son (contexto, primera fila, cuántas) y
        `datos`, los estados (capas_maestro, filas, D) que dejó en la GPU la última pasada del modelo."""
        if sum(n for _, _, n in segmentos) > self.filas:
            raise ValueError(f"{sum(n for _, _, n in segmentos)} tokens y hay sitio para {self.filas}")
        self._observa(segmentos, datos, filas)

    def _observa(self, segmentos, datos, filas):
        calls, i, d, J = [], 0, self.dim, len(self.capas_maestro)
        for _, fila, n in segmentos:
            calls.append((self.motor._req_fn("llm_bloque_junta"), arg(datos[fila * d:]) + arg(self.b["j"][i * J * d:(i + n) * J * d])
                          + (U64(d), U64(filas), U64(J))))
            i += n
        if i:
            self._anota(calls, [(c, n) for c, _, n in segmentos])

    def _anotadas(self, segmentos):
        self._anota([], segmentos)

    def _anota(self, calls, segmentos):
        """Las claves y los valores de los estados que hay en `j`, unos segmentos detrás de otros: (contexto, cuántos)."""
        o, b, d, ancho = self.motor, self.b, self.dim, 2 * self.hkv * self.dh
        T = sum(n for _, n in segmentos)
        for c, n in segmentos:
            self._haz_sitio(c, n)
        x, y, cx = b["j"][:T * self.fc.shape[1]], b["c"][:T * d], b["cx"][:T * d]
        kv, nk = b["kv"][:T * ancho], b["nk"][:T * 2 * self.hkv]
        self._lin(calls, x, self.fc, y, T)
        o._call_rms(calls, y, self.norma_contexto, cx, self.eps, T)
        for j, L in enumerate(self.capas):
            self._lin(calls, cx, L["kv"], kv, T)
            self._normas(calls, kv, nk)
            i = 0
            for c, n in segmentos:
                self._guarda(calls, j, c, kv[i * ancho:(i + n) * ancho], nk[i * 2 * self.hkv:(i + n) * 2 * self.hkv])
                i += n
        self._lanza(calls)
        for c, n in segmentos:
            c.pos += n

    def _normas(self, calls, x, r):
        calls.append((self.motor._req_fn("q35_row_inv"), arg(x) + arg(r) + (U64(self.dh), U64(self.dh), F32(self.dh), F32(self.eps))))

    def _guarda(self, calls, i, c, kv, nk):
        self.ats[0].guarda(calls, kv, 2 * self.hkv * self.dh, self.eps, self.capas[i]["kn"], (self.cos, self.sin, self.dh), c.pos,
                           c.kc[i], c.vc[i], c.cero, nk)

    def _entre(self, calls, i, lado, x, n, T1, f):
        """`f(x, y)` entre las dos convoluciones de DFlash-2. Da dónde queda el resultado."""
        b, o, T, D = self.b, self.motor, n * T1, self.dim
        x2, y = b["x2"][:T * D], b["y"][:T * D]
        if not self.v2:
            f(x, y)
            return y
        base, proy = self.capas[i][lado]
        din = b["din"][:T * self.nd]
        self._lin(calls, x, proy, din, T)

        def conv(entra, sale, cual):
            for c in range(n):  # Causal dentro del bloque de cada una.
                filas = slice(c * T1 * D, (c + 1) * T1 * D)
                calls.append((o._req_fn("llm_bloque_conv"), arg(entra[filas]) + arg(base[cual])
                              + arg(din[c * T1 * self.nd + cual * self.nd // 2:(c + 1) * T1 * self.nd]) + arg(sale[filas])
                              + (U64(D), U64(self.nucleo), U64(self.grupo), U64(self.nd))))
        conv(x, x2, 0)
        f(x2, y)
        conv(y, x2, 1)
        return x2

    def _plan(self, n, k):
        """Las llamadas de los estados y los logits de `n` bloques de `k` huecos. Donde va la atención, que depende de las
        posiciones, el índice de la capa."""
        o = self.motor
        if self._planes_de[0] is not o.bf or self._planes_de[1:] != (o._edicion,):  # Nombran memoria del motor.
            self._planes, self._planes_de = {}, (o.bf, o._edicion)
        if (n, k) in self._planes:
            return self._planes[n, k]
        b, T1, d, calls = self.b, k + 1, self.dim, []
        T = n * T1
        h, h2, x = (b[z][:T * d] for z in ("h", "h2", "x"))
        q, kv, a, nq, nk = (b[z][:T * w] for z, w in (("q", self.h * self.dh), ("kv", 2 * self.hkv * self.dh), ("a", self.h * self.dh),
                                                      ("nq", self.h), ("nk", 2 * self.hkv)))

        def suma(p, s, y):
            calls.append((o._req_fn("q35_add"), arg(p) + arg(s) + arg(y)))
        for i, L in enumerate(self.capas):
            def atiende(e, s, i=i, L=L):
                self._lin(calls, e, L["q"], q, T)
                self._lin(calls, e, L["kv"], kv, T)
                self._normas(calls, q, nq)
                self._normas(calls, kv, nk)
                calls.append(i)
                self._lin(calls, a, L["o"], s, T)

            def mlp(e, s, L=L):
                f = L["gu"].shape[0] // 2
                gu, act = b["r"][:T * 2 * f], b["act"][:T * f]
                self._lin(calls, e, L["gu"], gu, T)
                calls.append((o._req_fn("llm_swiglu_filas"), arg(gu) + arg(act) + (U64(f),)))
                self._lin(calls, act, L["down"], s, T)
            o._call_rms(calls, h, L["n1"], x, self.eps, T)
            suma(h, self._entre(calls, i, "attention", x, n, T1, atiende), h2)
            o._call_rms(calls, h2, L["n2"], x, self.eps, T)
            suma(h2, self._entre(calls, i, "mlp", x, n, T1, mlp), h)
        for c in range(n):  # Los huecos de todas, seguidos; el ancla no hace falta.
            o._call_rms(calls, h[(c * T1 + 1) * d:(c + 1) * T1 * d], self.norma, x[c * k * d:(c + 1) * k * d], self.eps, k)
        F, V = n * k, o.lm_head.shape[0]
        z, pm = b["z"][:F * V], b["pm"][:F * self.nc]
        o._call_lin(calls, x[:F * d], o.lm_head, z, "gpu", F)
        calls.append((o._req_fn("llm_attn_chunk_max"), arg(z) + arg(pm) + (U64(V), U64(TROZO), U64(self.nc))))
        if self.v2:
            self._lin(calls, x[:F * d], self.proyeccion, b["ph"][:F * self.proyeccion.shape[0]], F)
        self._planes[n, k] = calls
        return calls

    def _red(self, contextos, anclas, k):
        """Calcula los estados y los logits de los k huecos que siguen a cada ancla."""
        for c in contextos:
            self._haz_sitio(c, k + 1)
        h = self.b["h"][:len(contextos) * (k + 1) * self.dim]
        self.motor.escribe(h, self.embebe([t for a in anclas for t in [int(a)] + [self.hueco] * k]) * self.escala_entrada)
        self._calcula(contextos, k, h)

    def _calcula(self, contextos, k, h):
        n, T1, b = len(contextos), k + 1, self.b
        anchos = {"q": self.h * self.dh, "a": self.h * self.dh, "nq": self.h, "kv": 2 * self.hkv * self.dh, "nk": 2 * self.hkv}
        calls = []
        for z in self._plan(n, k):
            if not isinstance(z, int):
                calls.append(z)
                continue
            for j, c in enumerate(contextos):
                q, a, nq, kv, nk = (b[y][j * T1 * w:(j + 1) * T1 * w] for y, w in anchos.items())
                self._guarda(calls, z, c, kv, nk)
                self.ats[j].atiende(calls, q, self.h * self.dh, self.eps, self.capas[z]["qn"], (self.cos, self.sin, self.dh), c.pos,
                                    c.kc[z], c.vc[z], a, self.dh ** -0.5, self.ventana[z], self.causal[z], c.base, nq, c.cero)
        self._lanza(calls, (h,))

    def bloque(self, ancla, k):
        self._red([self], [ancla], k)
        x = self.b["x"][:k * self.dim]
        self.motor.trae(x)
        return x.reshape(k, -1).copy()

    def _mejores(self, k, top):
        """Los `top` mayores logits de cada uno de los k huecos: (candidatos, valores)."""
        o, b, V = self.motor, self.b, self.motor.lm_head.shape[0]
        pm = b["pm"][:k * self.nc]
        o.trae(pm)
        # Los `top` mayores están en los `top` trozos de máximo mayor.
        t = min(top, self.nc)
        trozo = np.argpartition(-pm.reshape(k, -1), t - 1, axis=1)[:, :t]
        # El último trozo puede ser corto: se toma entero desde más atrás.
        ini = np.minimum(trozo * TROZO, V - TROZO)
        o.escribe(b["ini"], (ini + np.arange(k)[:, None] * V).astype(np.uint32))
        cand = b["cand"][:k * t * TROZO]
        self._lanza([(o._req_fn("llm_bloque_toma"), arg(b["z"][:k * V]) + arg(b["ini"][:k * t]) + arg(cand) + (U64(TROZO),))])
        o.trae(cand)
        ids = (ini[:, :, None] + np.arange(TROZO)).reshape(k, -1)
        z = cand.reshape(k, -1).copy()
        if V % TROZO:  # y sus repetidos no cuentan dos veces
            repe = (ids < (V // TROZO) * TROZO) & np.repeat(trozo == self.nc - 1, TROZO, 1)
            z[repe] = -np.inf
        j = np.argpartition(-z, top - 1, axis=1)[:, :top]
        return np.take_along_axis(ids, j, 1), np.take_along_axis(z, j, 1)

    def _toma(self, ini):
        """Los trozos de los logits que empiezan en `ini`, seguidos, de la GPU al host."""
        o, b = self.motor, self.b
        o.escribe(b["ini"], ini)
        cand = b["cand"][:len(ini) * TROZO]
        self._lanza([(o._req_fn("llm_bloque_toma"), arg(b["z"]) + arg(b["ini"][:len(ini)]) + arg(cand) + (U64(TROZO),))])
        o.trae(cand)
        return cand

    def _ajusta(self, z):
        z = z * self.escala_logits
        return np.tanh(z / self.tope) * self.tope if self.tope > 0 else z

    def propone(self, ancla, k, muestreo=None):
        return self.propone_tanda([(self, ancla, muestreo)], k)[0]

    def propone_tanda(self, piden, k):
        """`propone` para varias conversaciones, (contexto, ancla, muestreo) cada una: [(tokens, reparto)]."""
        n, o, b, V = len(piden), self.motor, self.b, self.motor.lm_head.shape[0]
        tope = self.huecos if self.tandas else self.k
        if not 1 <= k <= tope or not 1 <= n <= max(self.tandas, 1):
            raise ValueError(f"este borrador propone de 1 a {tope} tokens para hasta {max(self.tandas, 1)} conversaciones")
        self._red([c for c, _, _ in piden], [a for _, a, _ in piden], k)
        F, suyas = n * k, [slice(i * k, (i + 1) * k) for i in range(n)]
        if self._selector:
            pm, ph, z = b["pm"][:F * self.nc], b["ph"][:F * self.proyeccion.shape[0]], b["z"][:F * V]
            o.trae(pm)
            o.trae(ph)
            return self._selector([(a, m) for _, a, m in piden], k, pm, z, ph, self.corta, self._toma if o.lote_cuda else None)
        if self.v2:
            cand, z = self._mejores(F, self.top)
            ph = b["ph"][:F * self.proyeccion.shape[0]]
            o.trae(ph)
            z, ph = self._ajusta(z), ph.reshape(F, -1)
            return [self.selecciona(a, cand[f], z[f], ph[f], m) for (_, a, m), f in zip(piden, suyas)]
        salen, mejor = [], None
        for (_, _, m), f in zip(piden, suyas):
            if not m or not m.t:
                mejor = self._mejores(F, 1)[0][:, 0] if mejor is None else mejor
                salen.append((mejor[f].tolist(), None))
                continue
            z = b["z"][f.start * V:f.stop * V]
            o.trae(z)
            reparto = [m.reparto(x, vistos=False) for x in self._ajusta(z.reshape(k, V))]
            salen.append(([int(c[m.rng.choice(len(c), p=q)]) for c, q in reparto], reparto))
        return salen


def abre(directorio, m, *a, **k):
    """El borrador en la GPU, con el recorrido en OSIR si el modelo completo va así."""
    from paso_glimmer import LoteGlimmer
    if isinstance(m.motor, LoteGlimmer):
        from paso_dflash import DFlashOsir
        return DFlashOsir(directorio, m, *a, **k)
    return DFlashGPU(directorio, m, *a, **k)
