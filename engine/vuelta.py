"""La vuelta del servidor en OSIR (lib/llm/vuelta.osir y lib/llm/elige.osir): qué filas entran, el sitio en las cachés, elegir los
tokens y qué queda de cada conversación.

La usa `Motor` (sirve.py) cuando el recorrido también va en OSIR (paso_glimmer.py y paso_qwen35.py). Entre vueltas manda Python: cada una empieza
por copiar aquí lo que haya cambiado y acaba por dejarlo como lo habría dejado el recorrido en Python, que es la referencia y sirve para
lo que esto no sabe hacer: elegir con una función cualquiera. Plan: docs/41.
"""

import ctypes as C

import numpy as np

try:
    from . import elige
    from .muestreo import Muestreo
except ImportError:
    import elige
    from muestreo import Muestreo

_P, _L, _U = C.c_void_p, C.c_int64, C.c_uint64
EOS = 16  # Cuántos tokens pueden acabar una respuesta.
NO_SABE = 1 << 62  # El borrador no sabe nada de esa conversación.


def firma(lib, nombre, numeros, zonas):
    f = getattr(lib, nombre, None)
    if f is None:
        raise RuntimeError(f"la biblioteca no tiene {nombre}: hay que volver a construirla")
    f.argtypes, f.restype = [*numeros, *[_P, _L] * zonas], None
    return f


def zonas(*arrays):
    return [x for a in arrays for x in (_P(a.ctypes.data), _L(a.size))]


class Caches:
    """Las cachés de varias conversaciones en una reserva de direcciones (`paso_glimmer.Direcciones`). Una tabla de `capas` × 3 por
    conversación: dónde estaría la posición 0 de las claves y la de los valores, y la primera que guarda. `ventanas`: la de cada
    capa, o 0. `fila`: cuánto ocupa una posición. `trozo`: la primera que se guarda es múltiplo suyo."""

    def __init__(self, motor, direcciones, ventanas, fila, trozo=1, mira=True):
        self.motor, self.direcciones, self.trozo, self.fila, self.mira = motor, direcciones, trozo, fila, mira
        self.ven, self.res = np.array(ventanas, np.uint64), np.zeros(2, np.uint64)
        self._cabe = firma(motor.lib, "vu_cabe", [_U] * 5 + [C.c_bool], 6)
        self._prefijo = firma(motor.lib, "vu_prefijo", [_U] * 4 + [C.c_bool], 6)
        self._mueve = firma(motor.lib, "vu_mueve", [_U], 2)

    def cabe(self, cac, caben, lin, vuelve=0):
        """Que quepan las posiciones de `lin`, (desde, cuántas) por conversación. Si hay que mover algo, lo mueve, cambia `cac` y da True."""
        n, L = lin.size // 2, len(self.ven)
        mov = np.empty(6 * n * L, np.uint64)
        self._cabe(n, L, vuelve, self.trozo, self.fila, self.mira, *zonas(lin, self.ven, caben, cac, mov, self.res))
        copias, falla = self.res.tolist()
        if falla:
            raise ValueError(("la conversación ya no guarda lo que se ve desde ahí", "la tanda no cabe en la caché: `prepara_filas` va antes de "
                              "abrir conversaciones")[falla - 1])
        if copias:
            self.motor.lanza(lambda: self._mueve(*self._copias(copias, mov)))
        return bool(copias)

    def _copias(self, n, mov):
        return n, *zonas(mov), _P(self.direcciones.base), _L(self.direcciones.bytes // 2)

    def prefijo(self, cac, caben, otra, pos, contexto):
        """`cac`, la tabla de una recién abierta, pasa a ser como `otra`, que ha leído `pos` posiciones. Da la llamada que hace las copias."""
        mov = np.empty(6 * len(self.ven), np.uint64)
        self._prefijo(len(self.ven), pos, contexto, self.fila, self.mira, *zonas(otra, self.ven, caben, cac, mov, self.res))
        if self.res[1]:
            raise ValueError(("la foto no tiene el principio y esta conversación lo necesita", "la foto es de otro modelo o de otras opciones")[int(self.res[1]) - 1])
        n = int(self.res[0])
        return lambda: self._mueve(*self._copias(n, mov)), ()  # `mov` tiene que seguir ahí cuando se haga.


def abre(modelo, paralelo, lote, hasta=None):
    """La vuelta en OSIR para ese modelo, o None si va en Python. `hasta`: los tokens que se pueden proponer a una conversación (por defecto,
    los del borrador)."""
    motor, hasta = getattr(modelo, "motor", None), getattr(modelo, "huecos", 0) if hasta is None else hasta
    filas = min(lote, paralelo * (1 + hasta))
    if not getattr(motor, "vuelta_osir", False) or motor.filas < lote or motor.filas_logits < filas or paralelo > 1024:
        return None
    return Vuelta(modelo, paralelo, lote, hasta)


class Vuelta:
    def __init__(self, modelo, paralelo, lote, hasta):
        self.m, self.motor, self.paralelo, self.lote = modelo, modelo.motor, paralelo, lote
        n, h, c, o = paralelo, hasta, modelo.contexto, modelo.motor
        self.contexto, u = c, np.uint64
        self.ficha, self.va, self.queda = (np.zeros((n, k), u) for k in (16, 4, 8))
        self.real, self.rea = np.zeros((n, 3)), np.zeros((n, 3))
        self.tok, self.vis = np.zeros((n, c), np.uint32), np.zeros((n, c), np.uint32)
        self.eos = np.zeros((n, EOS), np.uint32)
        self.fil, self.ent, self.con = np.zeros(2 * (lote + n * (1 + h)), u), np.zeros(lote, np.uint32), np.zeros(n * (1 + h), u)
        self.pide, self.lin, self.res, self.ele = np.zeros((n, 12), u), np.zeros((n, 2), u), np.zeros(5, u), np.zeros((n, 4), u)
        self.sale, self.azar = np.zeros(n * (1 + h), np.uint32), np.zeros(n * (1 + h))
        self.prop, self.dq = np.zeros(max(n * h, 1), np.uint32), np.zeros((max(n * h, 1), 2), u)
        self.duenos = [(None, 0, 0)] * n  # De cada hueco: la petición, cuántos tokens suyos hay en `tok` y cuántos en `vis`.
        self.elector = elige.Elector(o.lib, o.lm_head.shape[0], o.output_multiplier, o.final_logit_softcapping)
        self._antes = firma(o.lib, "vu_antes", [_U] * 3, 12)
        self._despues = firma(o.lib, "vu_despues", [_U] * 3, 8)

    @staticmethod
    def sabe(p):
        """¿Se puede elegir aquí como pide `p`?"""
        return (elige.voraz(p.elige) or type(p.elige) is Muestreo) and len(p.eos) <= EOS

    def _hueco(self, p, de):
        """El de la petición, con sus tokens y los que ya escribió al día."""
        h = de.get(id(p))
        if h is None:
            h = next(i for i in range(self.paralelo) if i not in de.values())
            de[id(p)], self.duenos[h] = h, (p, 0, 0)
            self.eos[h, :len(p.eos)] = sorted(p.eos)
        _, hay, vistos = self.duenos[h]
        n = len(p.ids) + len(p.salida)
        if hay < n:
            if hay < len(p.ids):
                self.tok[h, hay:len(p.ids)] = p.ids[hay:]
            hay = max(hay, len(p.ids))
            self.tok[h, hay:n] = p.salida[hay - len(p.ids):]
        if type(p.elige) is Muestreo and p.elige.pres and len(p.elige.vistos) != vistos:
            vistos = len(p.elige.vistos)
            self.vis[h, :vistos] = list(p.elige.vistos)
        self.duenos[h] = p, n, vistos
        return h, n, vistos

    def __call__(self, marcha, van, propuestas):
        """Una vuelta de las conversaciones `van`, de las que hay en marcha, con lo que propuso el borrador. Da cuántas filas han ido y, por
        cada una que elige, (petición, tokens nuevos que valen, por qué acaba o None)."""
        n, a = len(van), zonas
        de = {id(p): h for h, (p, _, _) in enumerate(self.duenos) if p is not None and any(p is q for q in marcha)}
        op, cq, q, nq, fichas, mayor = 0, [], [], 0, [], False
        for c, p in enumerate(van):
            t, r = propuestas.get(id(p), ((), None))
            e = p.elige if type(p.elige) is Muestreo else None
            h, conoce, vistos = self._hueco(p, de)
            azar = bool(e and e.t)
            mayor |= not (e and (e.t or e.pres))
            self.prop[op:op + len(t)] = t
            if azar and r is not None:
                for j, (ci, qi) in enumerate(r):
                    self.dq[op + j] = nq, len(ci)
                    cq.append(ci)
                    q.append(qi)
                    nq += len(ci)
            sabe = p.s.sabe.pos if p.s.sabe else NO_SABE
            fichas.append((p.s.pos, conoce, p.limite, p.escritos, p.para, p.turno, e.k if e else 0,
                           bool(e and e.pres) | (azar and r is not None) << 1 | azar << 2, len(t), op, h, len(p.eos), vistos, sabe, 0, 0))
            self.real[c] = (e.t, e.p, e.pres) if e else (0, 1, 0)
            op += len(t)
        self.ficha[:n] = fichas
        self._antes(n, self.lote, self.contexto, *a(self.ficha, self.tok, self.prop, self.real, self.va, self.fil, self.ent, self.con, self.pide, self.rea,
                                                    self.lin, self.res))
        T, J, nf, _, falla = self.res.tolist()
        if falla:
            raise ValueError(("contexto lleno", f"no caben en {self.lote} filas")[falla - 1])
        z, maximos = self.motor.avanza_tabla([p.s.estado for p in van], T, J, self.fil[:2 * (T + J)], self.con[:J], self.lin[:n],
                                    self.ent[:T], self.m.capas, mayor)
        va, pide = self.va[:n].tolist(), self.pide[:nf].tolist()
        for (_, _, cual, _), p in zip(va, van):
            if cual and type(p.elige) is Muestreo and p.elige.t:
                b, m = pide[cual - 1], p.elige
                self.azar[b[6]:b[6] + b[1] + 1] = m.rng.random(b[1] + 1)
        junta = lambda xs, tipo: np.concatenate(xs).astype(tipo, copy=False) if xs else np.empty(0, tipo)  # noqa: E731
        if nf:
            self.elector.llama(nf, self.pide, self.rea, z, maximos, self.prop, self.dq, junta(cq, np.uint32), junta(q, np.float64), self.azar, self.vis, self.sale, self.ele)
        self._despues(n, self.contexto, EOS, *a(self.ficha, self.va, self.pide, self.ele, self.sale, self.eos, self.tok, self.queda))
        hechas, self.vistas = [], []
        for p, (lee, _, cual, _), (pos, por, valen, gasta, vistos, fila, cuantas, _) in zip(van, va, self.queda[:n].tolist()):
            for _ in range(lee):
                p.cola.popleft()
            p.s.pos = pos
            self.vistas.append((p.s, fila, cuantas))
            if not cual:
                continue
            b = pide[cual - 1]
            suyos = self.sale[b[7]:b[7] + int(self.ele[cual - 1, 0])].tolist()
            if type(p.elige) is Muestreo:
                if p.elige.t:
                    p.elige.rng.bit_generator.advance(gasta - b[1] - 1)
                p.elige.vistos.update(suyos)
            h = self.ficha[len(self.vistas) - 1, 10]
            self.duenos[int(h)] = p, len(p.ids) + len(p.salida) + valen - (por == 1), vistos
            hechas.append((p, suyos[:valen], (None, "stop", "length", "error")[por]))
        hechas.sort(key=lambda x: x[0].turno)  # Si acaban varias a la vez, se guardan en ese orden, y se olvida antes la primera.
        return T, hechas

    def observa(self):
        """El borrador aprende de las filas que valen de cada conversación que siga abierta."""
        segmentos = [(s.sabe, fila, n) for s, fila, n in self.vistas if s.sabe and n]
        self.m.red.observa_tanda(segmentos, self.motor.estados, int(self.res[0]))
