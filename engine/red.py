"""El servidor HTTP en OSIR (lib/red/http.osir y lib/llm/api.osir) sobre el motor de sirve.py: las mismas respuestas que con `http.server`, con un solo
hilo para todos los clientes, aparte del que calcula. Duerme en `io.poll` hasta que alguien escribe o el motor acaba una vuelta; una llamada manda los
tokens nuevos, lee lo que haya llegado y devuelve las peticiones ya en tokens.

Aquí queda el puente: la memoria, dar cada petición al motor y, si la plantilla de chat no es de las que hay en OSIR, pedírsela a `transformers`.
"""

import contextlib
import ctypes as C
import json
import mmap
import os
import socket
import sys
import time
from collections import deque

import numpy as np

from muestreo import Muestreo

CAMPOS, AVISOS, AVISO = 32, 5, 64
SITIO, E, SALE = 1 << 16, 1 << 16, 1 << 16  # Lo que cabe en ty, y por conexión lo que llega y lo que sale.
GRANDES = 4
ORDEN = ("f", "en", "sa", "ids", "num", "b", "t", "m", "rec", "nom", "j", "tx", "ty", "tk")
FIRMAS = {"api_abre": 13, "api_deja": 4, "api_sigue": 33, "api_falla": 33, "api_vuelta": 36}


def sirve(tok):
    """Si con este tokenizador se puede: hace falta el de OSIR y su biblioteca, y que ningún token ocupe demasiado."""
    lib = getattr(tok, "lib", None)
    if lib is None or not all(hasattr(lib, f) for f in FIRMAS):
        return False
    t = tok.t[64:64 + 2*tok.nt].reshape(-1, 2)
    return int(((t[:, 1] & 0x7fffffff).astype(np.int64) - t[:, 0]).max(initial=0)) <= 6000


def _reserva(n, tipo):
    """Memoria a cero que no ocupa nada hasta que se usa."""
    n = max(int(n), 1)
    return np.frombuffer(mmap.mmap(-1, n*np.dtype(tipo).itemsize, mmap.MAP_PRIVATE | mmap.MAP_ANON), tipo)


class _Buzon:
    """Lo que el motor deja para una petición, en vez de una cola: lo recoge el hilo de la red."""

    def __init__(self, red, c, p):
        self.red, self.c, self.p = red, c, p

    def put(self, evento):
        self.red.buzon.append((self.c, self.p, *evento))


class Red:
    """El servidor. `atiende` es una llamada, y `corre`, el bucle. El motor va en su hilo; todo lo demás, en el que llama."""

    def __init__(self, motor, tok, eos, nombre, peticion, host="127.0.0.1", port=0, conexiones=None, cuerpo=16 << 20, plazo=60.0, lector=None):
        self.motor, self.tok, self.eos, self.peticion, self.lector = motor, tok, eos, peticion, lector
        # Cuántas se admiten, contando las que están en marcha. El límite lo pone la red, que contesta 503.
        self.cola, motor.entran.maxsize = motor.entran.maxsize + motor.paralelo, 0
        n = self.n = conexiones or max(256, 4*self.cola)
        ctx, voc = motor.m.contexto, motor.m.vocabulario
        ge = E + cuerpo
        self.z = _reserva(n*CAMPOS + AVISO + 8*n + 64, np.uint64)
        self.f = np.zeros(25, np.uint64)
        self.en, self.sa = _reserva(n*(E + 16) + GRANDES*(ge + 16), np.uint8), _reserva(n*SALE, np.uint8)
        self.ids, self.num = _reserva(n*ctx, np.uint32), np.zeros(4*n, np.float64)
        self.b, self.t, self.m, self.rec = tok.b, tok.t, tok.m, tok.recuerda
        self.nom = np.frombuffer(json.dumps(nombre, ensure_ascii=False).encode(), np.uint8)
        if self.nom.size > 8000:
            raise ValueError("el nombre del modelo es demasiado largo")
        self.j, self.tx = _reserva(cuerpo + 4, np.uint64), _reserva(38*cuerpo + 4096, np.uint8)
        self.ty, self.tk = np.zeros(SITIO, np.uint8), _reserva(6*cuerpo + 4096, np.uint32)
        self.tb, self.res = np.zeros(n + 2, np.uint64), np.zeros(2, np.uint64)
        self.f[:9] = n, E, GRANDES, ge, SALE, ctx, voc, tok.numero, cuerpo
        self.f[23] = tok.canales
        self.oye, self.avisa = socket.socketpair()
        self.avisa.setblocking(False)
        self.f[21], self.f[22] = int(plazo*1e9), self.oye.fileno()
        self.de, self.vivas, self.buzon = [None]*n, 0, deque()
        motor.al_acabar = self.despierta
        self.g = n*CAMPOS
        lib = self.lib = tok.lib
        for f, k in FIRMAS.items():
            getattr(lib, f).argtypes, getattr(lib, f).restype = [C.c_uint64]*k, None
        a = lambda x: (x.ctypes.data, x.size)  # noqa: E731
        self.todo = (*a(self.z), *(v for x in ORDEN for v in a(getattr(self, x))))
        dire = int.from_bytes(socket.inet_aton(socket.gethostbyname(host)), "big")
        lib.api_abre(*a(self.z), *a(self.f), *a(self.t), dire, port, time.time_ns(), *(int.from_bytes(os.urandom(8), "big") for _ in range(2)), *a(self.res))
        if self.res[0]:
            raise OSError(int(self.res[0]), os.strerror(int(self.res[0])), f"{host}:{port}")
        self.server_port = int(self.res[1])

    def despierta(self):
        """La llama el motor al acabar cada vuelta."""
        if self.buzon:
            with contextlib.suppress(BlockingIOError):  # Si no cabe un aviso más es que hay muchos sin leer.
                self.avisa.send(b"x")

    def recoge(self):
        """Lo que ha dejado el motor: los avisos para OSIR y los errores. Lo de quien ya se ha ido se tira."""
        nov, fallan = [], []
        while self.buzon:  # De uno en uno: el motor puede estar dejando más.
            c, p, clase, v = self.buzon.popleft()
            if self.de[c] is not p:
                continue
            if clase == "token":
                nov.append(c | 1 << 16 | v << 32)
                continue
            self.suelta(c)
            if clase == "fin":
                nov += (c | 3 << 16 | p.cache << 32, c | 2 << 16 | (1 if v == "stop" else 2) << 32)
            else:
                fallan.append((c, v))
        return np.array(nov, np.uint64), fallan

    def suelta(self, c):
        self.de[c] = None
        self.vivas -= 1

    def atiende(self, plazo):
        """Manda lo nuevo, espera hasta `plazo` segundos si no hay nada que hacer y pasa al motor lo que haya llegado. Dice cuántas peticiones."""
        mo, f, z = self.motor, self.f, self.z
        nov, fallan = self.recoge()
        f[9], f[10] = mo.aprende, bool(mo.conserva or mo.base)
        f[11], f[12], f[13], f[14] = max(0, self.cola - self.vivas), mo.is_alive(), len(mo.marcha), mo.entran.qsize() + bool(mo.primera)
        f[24] = int(time.strftime("%Y%m%d"))
        f[15:21] = mo.hasta, mo.pasadas, mo.aceptados, bool(mo.base), len(mo.base[0]) if mo.base else 0, mo.con_base
        for c, texto in fallan:
            self.falla(c, 500, texto)
        self.lib.api_vuelta(nov.ctypes.data, nov.size, nov.size, self.tb.ctypes.data, self.tb.size, int(plazo*1e9), *self.todo)
        n = int(z[self.g + AVISOS])
        if not n:
            return 0
        nuevas = {}
        for que, c in z[self.g + AVISO:self.g + AVISO + 2*n].reshape(-1, 2).tolist():
            if que != 3:
                nuevas[c] = que
            elif nuevas.pop(c, None) is None and self.de[c] is not None:
                self.de[c].cancelada = True
                self.suelta(c)
        for c, que in nuevas.items():
            if que == 2:
                self.plantilla(c)
            else:
                self.entra(c)
        return len(nuevas)

    def entra(self, c):
        """La petición de la conexión c, al motor."""
        r = self.z[c*CAMPOS:(c + 1)*CAMPOS].tolist()
        t, top_p, pres, _ = self.num[4*c:4*c + 4].tolist()
        i = c*self.motor.m.contexto
        elige = Muestreo(t, top_p, r[21], pres, r[22] if r[24] & 1 else None) if t or pres else np.argmax
        p = self.peticion(self.ids[i:i + r[9]].tolist(), r[20], () if r[24] & 2 else self.eos, elige)
        p.repetidas = p.repetidas and not r[24] & 4
        p.sistema, p.eventos, self.de[c] = r[23], _Buzon(self, c, p), p
        self.vivas += 1
        self.motor.pide(p)

    def plantilla(self, c):
        """Los tokens de un chat que la plantilla de OSIR no sabe escribir."""
        r = self.z[c*CAMPOS:(c + 1)*CAMPOS].tolist()
        try:
            d = json.loads(self.en[r[25]:r[25] + r[4]].tobytes())
            ids = self.lector.ids(d, True)
            sis = self.lector.sistema(d, ids) if self.motor.aprende else 0
        except Exception as e:
            return self.falla(c, 400, str(e))
        if len(ids) > self.tk.size:
            return self.falla(c, 400, "el prompt es demasiado largo")
        self.tk[:len(ids)] = ids
        self.lib.api_sigue(c, len(ids), sis, *self.todo)
        if int(self.z[c*CAMPOS]) == 4:
            self.entra(c)

    def falla(self, c, cod, texto):
        """Contesta con un error."""
        d = texto.encode("utf-8", "replace")[:4000].decode("utf-8", "ignore").encode()
        self.tx[:len(d) + 8] = np.frombuffer(d + bytes(8), np.uint8)
        self.lib.api_falla(c, len(d), cod, *self.todo)

    def corre(self, sigue=lambda: True, espera=0.5):
        """Atiende mientras `sigue()`, que se mira al menos cada `espera` segundos."""
        while sigue():
            self.atiende(espera)

    def cierra(self):
        if self.lib:
            self.lib.api_deja(self.z.ctypes.data, self.z.size, self.f.ctypes.data, self.f.size)
            self.lib = None
            self.motor.al_acabar = lambda: None
            self.oye.close()
            self.avisa.close()
