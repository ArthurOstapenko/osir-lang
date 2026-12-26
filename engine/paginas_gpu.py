"""La memoria de las conversaciones en una GPU con la suya propia, por páginas (`osir_rt_residente_paginas`).

Reservar de entrada el contexto entero de cada conversación deja sitio para pocas. Aquí, con los mismos bits:
- las cachés que lo guardan todo piden cada página al llegar a ella;
- las que empiezan igual ven las mismas páginas del principio, y solo se copia el trozo que no llena una;
- las de las capas con ventana son un anillo: la posición p y la p + vuelta caen en la misma memoria, que se ve dos veces seguidas. Lo
  que se lee va siempre seguido, y no hace falta el doble de sitio para no pisarlo.

Las páginas se piden todas al empezar. Quien abre una conversación dice hasta qué posición puede llegar, y se le guardan las que
le faltan: a mitad de una respuesta no puede faltar memoria. Si no las hay, `SinSitio`, sin haber cambiado nada.
"""

import ctypes
import mmap
import os
import tempfile

import numpy as np

try:
    from .nucleos import suelta_al_morir
except ImportError:
    from nucleos import suelta_al_morir

_VP, _U64 = ctypes.c_void_p, ctypes.c_uint64


class SinSitio(RuntimeError):
    """No hay páginas para lo que se pide, y no se ha cambiado nada. `faltan`: cuántas más harían falta."""

    def __init__(self, faltan):
        super().__init__(f"no cabe en la GPU: faltan {faltan} páginas")
        self.faltan = faltan


def zona_doble(n):
    """`n` elementos f16, dos veces seguidas en las direcciones y una en la memoria. `n` llena páginas enteras."""
    largo = 2 * n
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("osir-anillo")
    else:
        with tempfile.TemporaryFile() as f:
            fd = os.dup(f.fileno())
    try:
        os.ftruncate(fd, largo)
        m = mmap.mmap(-1, 2 * largo)
        a = np.frombuffer(m, np.float16)
        pon = ctypes.CDLL(None, use_errno=True).mmap
        pon.argtypes, pon.restype = [_VP, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64], _VP
        for i in range(2):
            de = a.ctypes.data + i * largo
            if pon(de, largo, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | 0x10, fd, 0) != de:  # MAP_FIXED
                raise OSError(ctypes.get_errno(), "mmap de un anillo")
    finally:
        os.close(fd)
    return a


class Paginas:
    """La reserva de páginas de una GPU y lo que ya está prometido de ella."""

    def __init__(self, lib):
        """Aún sin ninguna. RuntimeError si no puede ser: sin CUDA, o con un driver sin memoria virtual."""
        self.lib = lib
        for n, args, sale in (("paginas", [_U64, ctypes.POINTER(_U64), ctypes.POINTER(_U64)], _U64), ("residente_paginas", [_VP, _U64, _U64], ctypes.c_int),
                              ("residente_ocupa", [_VP, _U64], ctypes.c_int), ("residente_comparte", [_VP, _VP, _U64], ctypes.c_int64),
                              ("residente_olvida", [_VP], None), ("residente_suelta", [_VP], None)):
            f = getattr(lib, "osir_rt_" + n, None)
            if f is None:
                raise RuntimeError(f"la biblioteca no tiene osir_rt_{n}: hay que volver a construirla")
            f.argtypes, f.restype = args, sale
        self.grano = self._mira()[1]
        if not self.grano:
            raise RuntimeError("esta GPU no reparte su memoria por páginas")
        self.total = self.ajenas = 0  # `ajenas`: las libres que son de otro motor de la misma biblioteca.
        self.prometidas = 0  # De las libres, las que ya son de alguien.
        self.guardados = {}  # Bytes de una vuelta -> anillos de conversaciones cerradas, con sus páginas puestas.

    def reserva(self, cuantos):
        """Pide `cuantos` bytes a la GPU, o los que queden. No se devuelven hasta que acaba el proceso."""
        pide = max(int(cuantos), 0) // self.grano
        libres = self._mira(pide * self.grano)[2]
        self.total = min(pide, libres)
        self.ajenas = libres - self.total

    doble = staticmethod(zona_doble)

    def _mira(self, cuantos=0):
        grano, libres = _U64(), _U64()
        n = self.lib.osir_rt_paginas(cuantos, ctypes.byref(grano), ctypes.byref(libres))
        return n, grano.value, libres.value

    def libres(self):
        """Las que no son de nadie, ni prometidas."""
        return self._mira()[2] - self.ajenas - self.prometidas

    def guardadas(self):
        """Las de los anillos que esperan a otra conversación."""
        return sum(vuelta // self.grano * len(zs) for vuelta, zs in self.guardados.items())

    def aparta(self, n):
        """Que queden `n` libres."""
        if (faltan := n - self.libres() - self.guardadas()) > 0:
            raise SinSitio(faltan)
        while self.libres() < n:
            self.suelta(next(zs for zs in self.guardados.values() if zs).pop())

    def zona(self, a, vuelta=0):
        """Registra `a`, sin páginas todavía. `vuelta`: los bytes del anillo, o 0."""
        if self.lib.osir_rt_residente_paginas(a.ctypes.data, a.nbytes, vuelta):
            raise RuntimeError("no se puede repartir por páginas la memoria de una conversación")
        suelta_al_morir(a, self.lib)
        return a

    def ocupa(self, a, desde, hasta):
        """Que `a` tenga suyas las páginas de los bytes [desde, hasta)."""
        if hasta > desde and self.lib.osir_rt_residente_ocupa(a.ctypes.data + desde, hasta - desde):
            raise SinSitio(1)

    def olvida(self, a):
        self.lib.osir_rt_residente_olvida(a.ctypes.data)

    def suelta(self, a):
        self.olvida(a)
        self.lib.osir_rt_residente_suelta(a.ctypes.data)

    def da_la_vuelta(self, fila, hacen_falta):
        """Las posiciones de un anillo en el que quepan `hacen_falta`, de `fila` bytes cada una."""
        n = np.lcm(fila, self.grano) // fila
        return int(-(-hacen_falta // n) * n)

    def anillos(self, cuantos, fila, posiciones):
        """Con todas sus páginas. Lo que traen es de otra conversación: nadie lo lee."""
        vuelta = fila * posiciones
        hechos, salen = self.guardados.setdefault(vuelta, []), []
        try:
            while len(salen) < cuantos:
                if hechos:
                    salen.append(hechos.pop())
                    continue
                self.aparta(vuelta // self.grano)
                a = self.zona(self.doble(vuelta // 2), vuelta)
                try:
                    self.ocupa(a, 0, vuelta)
                except Exception:
                    self.suelta(a)
                    raise
                salen.append(a)
        except Exception:
            hechos += salen
            raise
        return salen

    def devuelve(self, anillos):
        for a in anillos:
            self.olvida(a)
            self.guardados.setdefault(a.nbytes // 2, []).append(a)


class Libro:
    """Las cachés de una conversación: `seguidas`, que lo guardan todo, y `anillos`, en los que caben `vuelta` posiciones. Una posición
    ocupa `fila` bytes en cada una."""

    def __init__(self, paginas, contexto, fila, seguidas, anillos, vuelta, hasta, comunes=0):
        """Puede llegar hasta la posición `hasta`, y va a compartir (`comparte`) las primeras `comunes`."""
        self.p, self.fila, self.vuelta, self.contexto = paginas, fila, vuelta, contexto
        self.comunes = self.puestas = self.prometidas = 0  # De cada caché seguida: las páginas compartidas y las que hay, desde el principio.
        self.sabe = self.tope = 0  # De los anillos: la primera posición que se ha sabido, y hasta dónde se ha escrito.
        self.seguidas, self.anillos, self.hasta = [], [], 0
        self.cuantas = seguidas
        try:
            self.anillos = paginas.anillos(anillos, fila, vuelta) if anillos else []
            self.promete(0, hasta, self._enteras(comunes))
            self.seguidas = [paginas.zona(np.frombuffer(mmap.mmap(-1, max(contexto * fila, 1)), np.float16)) for _ in range(seguidas)]
        except Exception:
            self.cierra()
            raise

    @staticmethod
    def pide(paginas, fila, seguidas, anillos, vuelta, hasta, comunes=0):
        """Las páginas que hay que tener libres para abrir una así, sin contar los anillos guardados."""
        g = paginas.grano
        return anillos * (vuelta * fila // g) + seguidas * max(0, -(-hasta * fila // g) - comunes * fila // g)

    def _hojas(self, pos):
        return -(-pos * self.fila // self.p.grano)

    def _enteras(self, pos):
        return pos * self.fila // self.p.grano

    def falta(self, pos, hasta, comunes=0):
        """Las páginas que necesita para escribir desde `pos` hasta `hasta`. `comunes`: las primeras que va a compartir."""
        return self.cuantas * (max(0, self._hojas(hasta) - max(self.puestas, comunes)) + max(0, self.comunes - self._enteras(pos)))

    def ocupadas(self):
        """Las que quedarían libres al cerrarla."""
        return self.prometidas + self.cuantas * (self.puestas - self.comunes) + len(self.anillos) * (self.vuelta * self.fila // self.p.grano)

    def promete(self, pos, hasta, comunes=0):
        """Le guarda las que necesita para eso, y ninguna más."""
        n = self.falta(pos, hasta, comunes)
        if n > self.prometidas:
            self.p.aparta(n - self.prometidas)
        self.p.prometidas += n - self.prometidas
        self.prometidas, self.hasta = n, hasta

    def _gasta(self, desde, hasta):
        """Pone las páginas [desde, hasta) de cada caché seguida."""
        g, n = self.p.grano, self.cuantas * (hasta - desde)
        if n > self.prometidas:
            self.p.aparta(n - self.prometidas)
        for a in self.seguidas:
            self.p.ocupa(a, desde * g, min(hasta * g, a.nbytes))
        gasta = min(n, self.prometidas)
        self.prometidas -= gasta
        self.p.prometidas -= gasta

    def escribe(self, pos, n):
        """Antes de escribir las posiciones [pos, pos + n)."""
        fin = pos + n
        if fin > self.hasta:  # Más de lo que se dijo al abrirla.
            self.promete(pos, fin)
        if (de := self._enteras(pos)) < self.comunes:  # Vuelve atrás, a lo que también ven otras.
            self._gasta(de, self.comunes)
            self.comunes = de
        if (hojas := self._hojas(fin)) > self.puestas:
            self._gasta(self.puestas, hojas)
            self.puestas = hojas
        self.tope = max(self.tope, fin)

    def primera(self, pos=None):
        """La primera posición que guardan los anillos, tras escribir hasta `pos`."""
        return max(self.sabe, max(self.tope, pos or 0) - self.vuelta) if self.anillos else 0

    def comparte(self, otro, pos):
        """Pasa a ver las páginas de `otro` con sus primeras `pos` posiciones. Da cuántos elementos comparten en cada caché seguida:
        el resto hay que copiarlo, y ya tiene dónde."""
        n, g = self._enteras(pos), self.p.grano
        for a, b in zip(self.seguidas, otro.seguidas, strict=True):
            if n and self.p.lib.osir_rt_residente_comparte(a.ctypes.data, b.ctypes.data, n * g) != n * g:
                raise RuntimeError("no se pueden compartir las páginas de otra conversación")
        self.comunes, self.puestas = max(self.comunes, n), max(self.puestas, n)
        otro.comunes = max(otro.comunes, n)
        self.promete(max(pos, 0), max(self.hasta, pos))
        self.llega(pos)
        return n * g // 2

    def llega(self, pos):
        """Que haya sitio para las primeras `pos`."""
        if (hojas := self._hojas(pos)) > self.puestas:
            self._gasta(self.puestas, hojas)
            self.puestas = hojas

    def salta(self, desde, pos):
        """Los anillos tienen ahora las posiciones [desde, pos)."""
        self.sabe, self.tope = desde, pos

    def cierra(self):
        for a in self.seguidas:
            self.p.suelta(a)
        self.p.devuelve(self.anillos)
        self.p.prometidas -= self.prometidas
        self.seguidas, self.anillos, self.prometidas = [], [], 0
