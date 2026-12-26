"""Servidor de OSIR: varias peticiones a la vez, con la API de OpenAI.

    osir-llm-py qwen3.5 --sirve --port 8000
    python3 engine/sirve.py --modelo ~/modelos/qwen35-08b-osir --port 8000
    curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"messages": [{"role": "user", "content": "Hola"}], "max_tokens": 64, "stream": true}'

Un solo hilo calcula, por vueltas (lote continuo). En cada una entran un token por respuesta en
marcha y, con las filas que sobran hasta `--filas`, trozos del prompt que se está leyendo. Los
pesos se leen de memoria una vez por vuelta, no una por conversación. Las peticiones entran y
salen entre vueltas, sin esperar a las demás. Cada respuesta tiene los mismos bits que si se
generase sola.

Atiende `--paralelo` conversaciones a la vez; las siguientes esperan en una cola de `--cola`, y
con la cola llena responde 503. Si el cliente se va, su conversación se para.

Con `--conserva N`, las conversaciones terminadas se quedan en memoria y el turno siguiente solo lee lo nuevo, con los mismos
bits. Solo con Glimmer: el estado de una DeltaNet (Qwen3.5) no permite volver atrás.

Si las conversaciones nuevas empiezan igual, como con unas instrucciones de sistema, el servidor se da cuenta y no lo relee: las demás
parten de una copia, también con los mismos bits y con los dos modelos (`--comparte`). El primer mensaje de sistema lo lee solo la primera
conversación. Lo que se descubre después, como otras instrucciones, lo leen dos como mucho, y se conservan hasta cuatro principios.

Con `--prefijo FICHERO`, las instrucciones de sistema ya están leídas: se calculan al compilar, con la misma orden y `--precalcula`, y quedan
en FICHERO.prefijo. El servidor solo lo carga, y las conversaciones nuevas que empiezan por ellas parten de ahí, con los mismos bits. Vale
para los dos modelos (engine/prefijo.py).
Se puede repetir con otras instrucciones. Sin él, valen los textos de la carpeta `instrucciones` del modelo.

Con `--borrador DIR` (Glimmer con `--gpu`), un DFlash propone `--huecos` tokens por conversación y la vuelta los comprueba todos: salen
varios tokens por vuelta. Sin temperatura son los mismos que sin borrador; con ella siguen la misma distribución (engine/especula.py).

Con `--ngramas CARPETA` (Glimmer; experimental y apagado si no se pide) propone sin red, con tablas de n-gramas por tema: java.npz, sql.npz…
(engine/ngramas.py). La petición elige las suyas con `"tema": "java"` o `"tema": ["java", "sql"]`; si no lo dice, la marca de cada bloque de código.
Con `"ngramas": false`, esa petición va sin ellas.

Con `--repetidas` (Glimmer; experimental y apagado si no se pide), si lo que escribe una respuesta ya había salido, propone de golpe lo que venía
detrás (engine/repetidas.py); si no, propone el borrador. Con `"repetidas": false`, esa petición ni copia ni se copia de ella, y con temperatura y
semilla tampoco: su respuesta no puede depender de las demás.

Con Qwen3.5 los pesos van en paneles en la CPU (engine/varias.py). Con Glimmer van en la CPU o,
con bibliotecas `--target=auto`, los productos en la GPU. `--gpu` lleva el token entero a la GPU
(engine/lote_gpu.py), con todas las filas de la vuelta en una tanda. En Metal gana poco (docs/07
§5.101); en CUDA cada producto lee los pesos una vez para varias filas. En Metal, un paso con
subnormales se repite en la CPU y ahí los últimos bits pueden variar, también con una sola.

La red también va en OSIR (engine/red.py): un solo hilo para todos los clientes, que manda y lee mientras el motor calcula. Con un tokenizador
que no esté en OSIR, o con `--http python`, un hilo por conexión con `http.server`. Las respuestas son las mismas.

Rutas: POST /v1/completions y /v1/chat/completions (con o sin `stream`), GET /v1/models y
/health. Sin `temperature` elige el token más probable, como el resto del motor. No hay
autenticación: por defecto solo escucha en este equipo.
"""

import argparse
from collections import deque
import json
import os
import queue
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import uuid

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elige as eligen  # noqa: E402
import mma_gpu  # noqa: E402
import ngramas  # noqa: E402
import prefijo  # noqa: E402
import red  # noqa: E402
import repetidas  # noqa: E402
import texto  # noqa: E402
import varias  # noqa: E402
import vuelta  # noqa: E402
from especula import comprueba  # noqa: E402
from muestreo import Muestreo  # noqa: E402
from paginas_gpu import SinSitio  # noqa: E402

EXT = ".dylib" if sys.platform == "darwin" else ".so"
CUERPO_MAX = 16 << 20
# Lo que cambiaría la respuesta y no se hace: se rechaza en vez de ignorarlo.
SIN_HACER = {"n": 1, "best_of": 1, "stop": None, "logprobs": False, "top_logprobs": 0, "echo": False, "suffix": None,
             "frequency_penalty": 0, "repetition_penalty": 1, "min_p": 0, "logit_bias": {}, "tools": [],
             "response_format": {"type": "text"}}


# --- modelos ------------------------------------------------------------------------------


class EnCPU:
    """Las filas de todas las conversaciones van juntas en cada producto."""

    puede = staticmethod(lambda s, pos: True)

    def __init__(self, m, secuencia, avanza, recortable=False):
        self.contexto, self.vocabulario, self.recortable = m.contexto, m.embed.shape[0], recortable
        self.lib = getattr(getattr(m, "d", None), "lib", None)
        self.abre, self.avanza = (lambda contexto: secuencia(m, contexto)), lambda entradas, con, mayores=(): avanza(entradas, con)

    def recuerda(self, s, n, mas=0):
        """¿Se puede copiar lo que sabía al leer `n` tokens? ¿Y tras una vuelta que lea hasta `mas` más?"""
        return s.pos >= n if self.recortable else s.pos == n and not mas

    def cierra(self, s):
        pass

    def foto(self, s, pos=None):
        """Una copia de lo que sabe la conversación, o de lo que sabía al leer `pos` tokens, para empezar otras desde ahí con `pega`."""
        pos = s.pos if pos is None else pos
        return {n: (z[:pos] if por_posiciones else z).copy() for n, z, por_posiciones in s.zonas()}

    def pega(self, s, foto, pos):
        """Deja una conversación recién abierta como si hubiera leído los `pos` tokens de `foto`."""
        zonas = {n: z[:pos] if por_posiciones else z for n, z, por_posiciones in s.zonas()}
        if {n: (z.dtype, z.shape) for n, z in zonas.items()} != {n: (z.dtype, z.shape) for n, z in foto.items()}:
            raise ValueError("la foto es de otro modelo o de otras opciones")
        for n, z in zonas.items():
            z[...] = foto[n]
        s.pos = pos


class EnGPU:
    """El token entero en la GPU, con todas las filas de la vuelta en una tanda. Con un `borrador` (el directorio de un DFlash), cada
    conversación lleva también lo que él sabe de ella, y propone `huecos` tokens a hasta `paralelo` a la vez."""

    huecos = 0
    abiertas = 0
    dejada = fuera = None  # (foto, conversación con ella en la GPU), y (foto, posición) si se quitó por falta de sitio.
    ajenas = 0  # Cuántas veces seguidas se ha partido de otra foto, que hay que subir.
    paginas = None  # Con `pon_paginas`, la reserva de la que salen las conversaciones.
    GRAFOS = 704 << 20  # Lo que se deja fuera de ella: los grafos de CUDA de las tandas de Glimmer llegaron a 678 MiB (docs/07 §5.170).

    def __init__(self, m, lote, borrador=None, paralelo=1, huecos=None, atras=None, con_logits=None):
        from lote_gpu import CapaAtencion
        self.contexto, self.vocabulario = m.contexto, m.embed.shape[0]
        self.motor, self.entrada, self.atras = m.motor, m.entrada, atras
        # Con la caché por posiciones, volver atrás es mover `pos`. Una DeltaNet no puede olvidar tokens.
        self.recortable = all(isinstance(c, CapaAtencion) for c in m.motor.capas)
        self.motor.cierra_conversacion(self.motor.conversacion())  # La del constructor reserva el contexto entero y no se usa.
        self.motor.prepara_filas(lote, con_logits)
        self.red, self.capas = None, ()
        if borrador:
            import dflash_gpu
            self.red = dflash_gpu.abre(borrador, m, lote, paralelo, huecos)
            self.huecos, self.capas = self.red.huecos, self.red.capas_maestro
            self.motor.prepara_bloque(lote, self.capas, junta=False)
        if self.motor.lote_cuda:  # Los pesos se suben al usarlos: que estén ya, para saber si cabe cada conversación que se abra.
            s = self.abre(min(self.contexto, 64))
            self.avanza([(s, 0)] * 2, [1], [0])
            if self.red:
                self.observa([s])
                self.propone([(s, 0, None)])
            self.cierra(s)
            if self.red and not self.motor.sube(self.red.zonas()):
                raise RuntimeError("el borrador no cabe en la GPU")

    def pon_paginas(self, cuantos=None):
        """Las conversaciones que se abran desde ahora piden la memoria de la tarjeta según escriben, y comparten la de lo que tienen en común
        (paginas_gpu.py): caben más, con los mismos bits. Se reservan `cuantos` bytes; si no se dice, lo libre menos `GRAFOS`. RuntimeError, sin
        haber cambiado nada, si la tarjeta no puede o no compensa. MemoryError si da bastante menos de lo que decía tener: eso ya no vuelve."""
        o = self.motor
        if self.atras is None or self.abiertas or self.dejada:
            raise RuntimeError("las páginas van con --atras, y antes de abrir ninguna conversación")
        try:
            o.pon_paginas(self.atras)
            if self.red:
                self.red.pon_paginas()
            if cuantos is None:
                import automatico
                g = automatico.gpu(o.lib)
                cuantos = g.libre - self.GRAFOS if g else 0
            una = self._pide(self.contexto)
            if cuantos // o.paginas.grano < una:
                raise RuntimeError(f"hacen falta {una} páginas de {o.paginas.grano >> 10} KiB para una conversación y caben {max(cuantos, 0) // o.paginas.grano}")
            o.paginas.reserva(cuantos)
            if o.paginas.total < una:
                raise MemoryError(f"la tarjeta solo da {o.paginas.total} páginas y una conversación pide {una}. Con OSIR_PAGINAS=0 no se usan")
        except RuntimeError:
            o.paginas = None
            if self.red:
                self.red.vuelta = 0
            raise
        self.paginas = o.paginas

    def _pide(self, hasta, comunes=0):
        """Las páginas de una conversación, con lo del borrador."""
        return self.motor.pide(hasta, comunes) + (self.red.pide() if self.red else 0)

    def _comunes(self, foto):
        """Las posiciones que una conversación que parta de `foto` compartirá con la de la tarjeta."""
        return self.dejada[1].pos if foto is not None and self.dejada and self.dejada[0] is foto else 0

    # Lo que sigue, hasta `abre`, solo con páginas.

    def cabe(self, hasta, foto=None):
        """¿Hay páginas para otra conversación que llegue a la posición `hasta`, si parte de `foto`?"""
        return self._pide(hasta, self._comunes(foto)) <= self.paginas.libres() + self.paginas.guardadas()

    def promete(self, s, pos, hasta):
        """La conversación va a seguir desde `pos` hasta `hasta`: que tenga con qué. Si no puede ser, `SinSitio`."""
        s.estado["_libro"].promete(pos, hasta)

    def descansa(self, s):
        """La conversación no va a escribir más de momento: lo que tenía apartado puede ser para otras."""
        self.promete(s, s.pos, s.pos)

    def ocupa(self, s):
        """Las páginas que quedarían al cerrarla, por lo menos."""
        return s.estado["_libro"].ocupadas() + (self.red.pide() if self.red else 0)

    def aparta(self):
        """Quita de la tarjeta lo que comparten las conversaciones, si está. False si no había nada que quitar."""
        if not self.dejada:
            return False
        self.fuera = self.dejada[0], self.dejada[1].pos
        self._avisa()
        self.quita()
        return True

    def abre(self, contexto, hasta=None, foto=None):
        """Otra conversación, vacía. Con páginas, `hasta` es la posición a la que puede llegar (si no se dice, `contexto`), y `foto`, de cuál va a
        partir con `pega`: lo que comparta con ella no cuenta. Si no hay sitio, `SinSitio`: qué se cierra lo decide quien la abre."""
        if self.paginas:
            s = self._abre(contexto, hasta, self._comunes(foto))
            self.abiertas += 1
            return s
        try:
            s = self._abre(contexto)
        except RuntimeError:
            if not self.aparta():  # Antes una conversación más que la foto, que se puede copiar desde el host.
                raise
            s = self._abre(contexto)
        self.abiertas += 1
        return s

    def _abre(self, contexto, hasta=None, comunes=0):
        if self.paginas:  # Las dos partes a la vez, para no abrir la primera en balde.
            faltan = self._pide(contexto if hasta is None else hasta, comunes) - self.paginas.libres() - self.paginas.guardadas()
            if faltan > 0:
                raise SinSitio(faltan)
        s = SimpleNamespace(pos=0, contexto=contexto, estado=self.motor.abre_conversacion(contexto, self.atras, hasta, comunes), sabe=None)
        if self.red:
            try:
                s.sabe = self.red.abre_contexto()
            except Exception:
                self._cierra(s)
                raise
        return s

    def cierra(self, s):
        self._cierra(s)
        self.abiertas -= 1
        if not self.abiertas and self.fuera:  # Ahora sí hay sitio, y nadie espera.
            self.deja(*self.fuera)

    def _cierra(self, s):
        self.motor.cierra_conversacion(s.estado)
        if s.sabe:
            self.red.cierra_contexto(s.sabe)
            s.sabe = None

    def deja(self, foto, pos):
        """Deja `foto` en la memoria de la tarjeta, si cabe: `pega` la copia allí, sin volver a subirla. Con memoria unificada no hace
        falta."""
        self.quita()
        self.fuera = None
        if not self.motor.lote_cuda:
            return
        try:
            s = self._abre(pos)
        except RuntimeError:
            return
        self._pon(s, foto, pos)
        if self.paginas or self.motor.sube(s.estado["_residentes"] + ([s.sabe.zona] if s.sabe else [])):
            self.dejada = foto, s
        else:
            self._cierra(s)

    def copia(self, s, pos):
        """Como `foto`. Si cabe, se hace en la tarjeta y no pasa por el host: con 5.000 tokens, bajarla y volver a subirla pararía a todas unos
        0,3 s. Entonces es un dict vacío, que se llena al quitarla de allí."""
        foto = {}
        return foto if self.motor.lote_cuda and self._deja_como(foto, s, pos) else self.foto(s, pos)

    def _deja_como(self, foto, s, pos):
        """Deja en la tarjeta lo que sabía `s` en `pos`, que es `foto`. False si no cabe."""
        self.quita()
        self.fuera, self.ajenas = None, 0
        try:
            otra = self._abre(pos, pos, pos)
        except RuntimeError:
            self._avisa()
            return False
        try:
            self._copia_de(otra, s, pos)
        except Exception:
            self._cierra(otra)
            raise
        if otra.sabe and otra.sabe.base <= pos:
            otra.sabe.pos = min(otra.sabe.pos, pos)
        self.dejada = foto, otra
        return True

    def _avisa(self):
        print("[sirve] lo que comparten las conversaciones no cabe en la tarjeta: cada una lo subirá al empezar. Con menos --paralelo o menos "
              "--contexto cabría", file=sys.stderr, flush=True)

    def quita(self):
        if self.dejada:
            (foto, s), self.dejada = self.dejada, None
            try:
                if not foto:  # Hecha con `copia`: hasta ahora no hacía falta en el host.
                    foto.update(self.foto(s))
            finally:
                self._cierra(s)

    def puede(self, s, pos):
        """¿Se puede seguir desde `pos`, más atrás de donde está?"""
        return self.motor.puede_volver(s.estado, pos)

    def recuerda(self, s, n, mas=0):
        """Como en `EnCPU`. Las capas con ventana olvidan lo de muy atrás, y el borrador también."""
        if s.pos < n or not self.recortable:
            return s.pos == n and not mas
        return self.motor.recuerda(s.estado, n, s.pos, mas) and (not s.sabe or self.red.recuerda(s.sabe, n, mas))

    def foto(self, s, pos=None):
        """Como en `EnCPU`, y con lo que sabe el borrador: si no, no propondría hasta el siguiente trozo de la caché."""
        suyo = {"borrador." + n: z for n, z in self.red.foto(s.sabe, pos).items()} if s.sabe else {}
        return self.motor.foto(s.estado, s.pos if pos is None else pos) | suyo

    def pega(self, s, foto, pos, solo_borrador=False):
        """Como en `EnCPU`. `solo_borrador`: la conversación ya tiene lo del modelo hasta `pos`, y solo falta lo que sabe el borrador."""
        if self.dejada and self.dejada[0] is foto:
            self._copia_de(s, self.dejada[1], pos, solo_borrador)
            self.ajenas = 0
            return
        self._pon(s, foto, pos, solo_borrador)
        self.ajenas += 1
        if self.dejada and self.ajenas > 1 and not solo_borrador:  # El sitio de la tarjeta, para la que se usa.
            self._deja_como(foto, s, pos)

    def _copia_de(self, s, de, pos, solo_borrador=False):
        """Deja `s` como `de`, que ha leído `pos` tokens, sin pasar por el host."""
        calls = [] if solo_borrador else self.motor.copia_de(s.estado, de.estado, pos)
        if s.sabe:
            calls += self.red.copia_de(s.sabe, de.sabe)

        def copia():
            for fn, args in calls:
                fn(*args)
        self.motor.lanza(copia)
        s.pos = pos

    def _pon(self, s, foto, pos, solo_borrador=False):
        suyo = {n: z for n, z in foto.items() if n.startswith("borrador.")}
        if not solo_borrador:
            self.motor.pon_foto(s.estado, {n: z for n, z in foto.items() if n not in suyo}, pos)
        if s.sabe:
            self.red.pon_foto(s.sabe, {n.removeprefix("borrador."): z for n, z in suyo.items()})
        s.pos = pos

    def avanza(self, entradas, con_logits, mayores=()):
        """Los logits de las filas `con_logits`. De las que van en `mayores` (índices de `con_logits`), solo el token del mayor."""
        self.filas = varias.coloca(entradas)
        filas = [(s.estado, pos) for s, pos in self.filas]
        return self.motor.avanza_filas(filas, self.entrada([t for _, t in entradas]), con_logits, self.capas, mayores)

    # Lo que sigue, solo con borrador.

    def sigue(self, s, hasta):
        """La conversación va a leer desde donde está hasta `hasta`."""
        self.red.sigue(s.sabe, s.pos, hasta)

    def aprende(self, s):
        """La primera posición que le falta al borrador. Si es posterior a donde va la conversación, no propone hasta llegar a ella."""
        return s.sabe.pos

    def al_dia(self, s):
        return s.sabe.pos == s.pos

    def propone(self, piden, k=None):
        """Los `k` tokens (por defecto, `huecos`) que siguen al último de cada (conversación, token, cómo se elige): [(tokens, reparto)]."""
        return self.red.propone_tanda([(s.sabe, t, elige if getattr(elige, "t", 0) else None) for s, t, elige in piden], k or self.huecos)

    def observa(self, abiertas):
        """Tras `avanza` y con `pos` en su sitio, el borrador aprende de las filas que valen de cada conversación."""
        segmentos = []
        for s in abiertas:
            valen = [i for i, (x, pos) in enumerate(self.filas) if x is s and s.sabe.pos <= pos < s.pos]
            if valen:
                segmentos.append((s.sabe, valen[0], len(valen)))
        self.red.observa_tanda(segmentos, self.motor.estados, len(self.filas))


def abre_modelo(arquitectura, modelo, gemv, decode, contexto, gpu=False, lib=None, lote=1, borrador=None, paralelo=1, huecos=None, atras=None,
                con_logits=None):
    """`con_logits`: con `gpu`, las filas de una vuelta que pueden pedir sus logits; si no se dice, las `lote`."""
    if atras is not None and (arquitectura != "glimmer" or not gpu or atras < (huecos or 0)):
        raise ValueError("guardar solo parte de la caché (--atras) va con Glimmer y --gpu, y al menos con los huecos del borrador")
    if borrador and (arquitectura != "glimmer" or not gpu):
        raise ValueError("el borrador solo va con Glimmer y --gpu")
    if arquitectura == "qwen3.5":
        if gpu:
            from qwen35_gpu import Qwen35GPU
            m = Qwen35GPU(modelo, lib, contexto=contexto)
            return EnGPU(m, lote, con_logits=con_logits)
        from qwen35 import Qwen35
        m = Qwen35(modelo, gemv, decode, contexto=contexto, paneles=True)
        return EnCPU(m, varias.Secuencia, lambda entradas, con: varias.avanza(m, entradas, con))
    if arquitectura == "glimmer":
        if gpu:
            from glimmer_gpu import GlimmerGPU
            m = GlimmerGPU(modelo, lib, contexto=contexto)
            return EnGPU(m, lote, borrador, paralelo, huecos, atras, con_logits)
        from glimmer import Glimmer, Secuencia
        m = Glimmer(modelo, gemv, decode, contexto=contexto)
        return EnCPU(m, Secuencia, m.avanza, recortable=True)
    raise ValueError(f"el servidor no atiende todavía {arquitectura!r}: solo qwen3.5 y glimmer")


# --- el hilo que calcula ------------------------------------------------------------------


class Peticion:
    """Una respuesta pedida. El motor deja en `eventos` ("token", t), ("fin", motivo) o
    ("error", texto); los dos últimos cierran. Quien la pidió puede poner `cancelada`."""

    def __init__(self, ids, limite, eos=(), elige=np.argmax):
        voraz = elige is np.argmax or isinstance(elige, Muestreo) and not elige.t and not elige.pres
        self.ids, self.limite, self.eos, self.elige = ids, limite, frozenset(eos), mayor if voraz else elige
        # Con temperatura y semilla, la respuesta no puede depender de quién más haya, y proponer o no gasta los números al azar de otra forma.
        self.repite = bool(getattr(elige, "t", 0) and getattr(elige, "repite", False))
        self.eventos, self.cancelada = queue.SimpleQueue(), False
        self.cola, self.s, self.escritos = deque(ids), None, 0
        self.salida, self.cache = [], 0  # Los tokens elegidos, y cuántos de la entrada ya estaban leídos.
        self.foto = 0  # Hasta dónde copiar su estado, para que otras partan de ahí.
        self.para = 0  # Lo mismo, si hay que hacerlo justo al llegar, porque luego no se puede volver atrás.
        self.sistema = 0  # Cuántos de los primeros tokens son las instrucciones de sistema, si se sabe.
        self.ngramas = None  # Lo que propone para ella sin red (ngramas.PorLenguaje), que ya ha visto `ids`.
        self.repetidas = not self.repite  # Si copia lo ya escrito, suyo o de otras, y las demás pueden copiar lo suyo.
        self.copia = None  # Lo que puede copiar (repetidas.Conversacion).


def mayor(z):
    """El token de mayor logit, si no lo ha elegido ya el modelo."""
    return z if isinstance(z, int) else int(np.argmax(z))


mayor.voraz = True


class Motor(threading.Thread):
    """El único hilo que toca el modelo.

    `conserva`: cuántas conversaciones puede haber en memoria, contando las que están en marcha. Las terminadas se
    guardan, y una petición que empieza igual que una de ellas sigue desde lo común en vez de leerlo otra vez; los bits son
    los mismos. Cada una ocupa el contexto entero, para que quepa el turno siguiente. Con 0 no se guarda ninguna.

    Si el modelo reparte la memoria por páginas (`EnGPU.pon_paginas`), cada una ocupa solo lo que ha escrito, y a las que están en marcha se les
    asegura lo que les falta hasta su límite. `conserva` es entonces un máximo: si no hay sitio para una nueva, se cierran las guardadas, de la
    más antigua a la más nueva, y si aun así no lo hay, espera a que acabe otra. Las que llegaron después esperan detrás de ella.

    `base`: los tokens de un principio ya leído y su foto (engine/prefijo.py). Las conversaciones nuevas que empiezan por todo él
    parten de una copia, también con los mismos bits.

    `comparte`: si las conversaciones nuevas empiezan por al menos esos tokens iguales, el motor hace él mismo la foto, y es una `base` más.
    Guardar las terminadas no basta: las capas con ventana ya no saben el principio, y habría que releerlo. Con 0 no se hace. La que se
    copia no espera por ello: se hace cuando ya ha contestado, salvo que corra prisa (`_copia_comun`).

    `prisa`: qué hacen las que ya escriben mientras hay más prompt por leer del que cabe en una vuelta. Con 1 van sin borrador, y sus
    filas son para leer (menos las que piden repetirse con una semilla: `Peticion.repite`). Con N, además, solo avanzan una vuelta de
    cada N. Con 0, como si no hubiera nada por leer. Los bits, los mismos.

    `niveles`: cuántos tokens propone el borrador según las peticiones en marcha, como los da `por_nivel`. Se decide en cada vuelta. Las que
    tienen que repetirse con su semilla llevan siempre los del último tramo, y las que vayan con ellas también: los números al azar que gastan
    dependen de cuántos se proponen.

    Lo que hace que los bits sean los mismos: una foto es lo que sabe el modelo tras leer sus tokens, y no depende de nada más, ni de en
    cuántas vueltas se leyeron. Nadie escribe en ella, y solo parten de ella las que empiezan por todos esos tokens."""

    VISTAS = 16  # Las últimas conversaciones nuevas, para saber qué comparten.
    BASES = 4  # Una en la tarjeta y las demás en el host: subirlas es mucho menos que releerlas.
    OTRA = 256  # Tokens que tiene que ahorrar otra base cuando ya hay una, porque la de la tarjeta baja al host.

    def __init__(self, modelo, paralelo=8, lote=32, cola=64, conserva=0, base=None, comparte=64, prisa=1, temas=None, repetidas=None, niveles=()):
        if not 1 <= paralelo <= lote or cola < 1:
            raise ValueError("hacen falta 1 ≤ paralelo ≤ lote y una cola de al menos 1")
        if prisa < 0:
            raise ValueError("la prisa por leer no puede ser negativa")
        if conserva and (conserva < paralelo or not modelo.recortable):
            raise ValueError("para guardar conversaciones hacen falta tantas como `paralelo` y un modelo con toda la caché por posiciones")
        self.con_red = getattr(modelo, "huecos", 0)  # Los tokens que propone su borrador, si lo tiene.
        if temas and (self.con_red or not modelo.recortable):
            raise ValueError("los n-gramas van sin otro borrador y con un modelo que pueda olvidar lo último que ha leído")
        if temas and temas.tope >= modelo.vocabulario:  # Haría caer el motor, con todas las conversaciones.
            raise ValueError(f"las tablas de n-gramas proponen el token {temas.tope} y el modelo solo tiene {modelo.vocabulario}: son de otro modelo")
        self.temas, self.huecos = temas, temas.k if temas else self.con_red
        if repetidas and (temas or not modelo.recortable):
            raise ValueError("copiar lo ya escrito va sin n-gramas y con un modelo que pueda olvidar lo último que ha leído")
        self.repetidas, self.hasta = repetidas, max(self.huecos, repetidas.hasta if repetidas else 0)  # Los que se pueden proponer a una.
        if repetidas and getattr(modelo, "atras", None) is not None and modelo.atras < self.hasta:
            raise ValueError(f"copiando se proponen hasta {self.hasta} tokens, y solo se guardan {modelo.atras} posiciones de más")
        self.niveles = tuple(niveles) or ((None, self.huecos),)
        if niveles and max(h for _, h in niveles) != self.con_red:
            raise ValueError(f"los huecos por nivel van con un borrador que proponga hasta el mayor, y este propone {self.con_red}")
        if (hacen := filas_para(self.niveles, paralelo)) > lote:
            raise ValueError(f"con {escribe_niveles(self.niveles)} huecos y {paralelo} conversaciones hacen falta {hacen} filas")
        self.pasadas = self.aceptados = 0  # De las vueltas con propuestas: cuántas respuestas avanzaron y con cuántos tokens.
        self.conserva, self.guardadas = conserva, []  # (tokens leídos, cuántos eran de entrada, estado), por antigüedad.
        self.bases, self.con_base = [base] if base else [], 0  # De la usada hace más a la última, y cuántas conversaciones han partido de ellas.
        self.comparte, self.vistas, self.quiere = comparte if hasattr(modelo, "foto") else 0, deque(maxlen=self.VISTAS), None
        self.acaban = []  # Las que han contestado en esta vuelta y aún hay que copiar: (estado, si además se guarda).
        super().__init__(daemon=True, name="motor")
        self.al_acabar = lambda: None  # Lo que haya que hacer tras cada vuelta.
        self.m, self.paralelo, self.lote = modelo, paralelo, lote
        self.entran, self.marcha, self.leidos = queue.Queue(cola), [], 0
        self.en_osir = None if temas else vuelta.abre(modelo, paralelo, lote, self.hasta)  # La vuelta entera, si el modelo la tiene.
        self.elector = eligen.abre(modelo)  # Y si no, solo elegir los tokens.
        self.prisa, self.espera = prisa, 0  # `espera`: las vueltas seguidas que llevan paradas las que escriben.
        self.paginas = getattr(modelo, "paginas", None)
        self.primera, self.novedad = None, True  # La petición que espera sitio, y si ha acabado alguna desde que lo intentó.

    def pide(self, p):
        """Pone la petición en la cola. Lanza queue.Full si no cabe."""
        if not p.ids or p.limite < 1 or len(p.ids) + p.limite > self.m.contexto:
            raise ValueError(f"{len(p.ids)} tokens de entrada y {p.limite} de salida no caben en {self.m.contexto}")
        self.entran.put_nowait(p)

    def run(self):
        while True:
            self.vuelta()
            self.al_acabar()

    def vuelta(self):
        """Admite lo que quepa, espera si no hay nada y avanza todas las conversaciones."""
        for p in [p for p in self.marcha if p.cancelada]:
            self._cierra(p)
        while len(self.marcha) < self.paralelo and (not self.primera or self.novedad or self.primera.cancelada):
            try:
                p, self.primera = self.primera or self.entran.get(block=not self.marcha), None
            except queue.Empty:
                break
            if p.cancelada:
                continue
            try:
                try:
                    p.s = self._abre(p)
                except SinSitio:
                    if not self.marcha:
                        raise
                    self.primera, self.novedad = p, False
                    break
                if self.con_red:
                    self._pon_al_dia(p)
                if self.repetidas and p.repetidas:
                    p.copia = self.repetidas.abre(p.ids, p.limite)
                p.turno = self.leidos + len(p.cola)
            except Exception as e:  # Por ejemplo, sin memoria: falla esa, no las demás.
                p.eventos.put(("error", f"no se pudo abrir la conversación: {e}"))
                continue
            self.marcha.append(p)
            self._busca_comun(p)
        self._copia_comun()
        if not self.marcha:
            return
        self.huecos = next(h for hasta, h in self.niveles if hasta is None or len(self.marcha) <= hasta)
        try:
            prisa = self._corre_prisa()
            self.espera = (self.espera + 1) % self.prisa if prisa else 0
            van = [p for p in self.marcha if not (self.espera and p.escritos)]
            propuestas = self._propone([p for p in van if not prisa or p.repite]) if self.hasta else {}
            # Lee primero el prompt al que menos le quedaba al llegar, y no el primero que llegó: la primera palabra tarda menos de media.
            # Lo leído desde entonces cuenta a favor de los que esperan, así que ninguno espera sin fin.
            if self.en_osir and all(map(self.en_osir.sabe, van)):
                filas, hechas = self.en_osir(self.marcha, van, propuestas)
                self.leidos += filas
                return self._acaba_vuelta(hechas, propuestas, self.en_osir.observa)
            orden = sorted(van, key=lambda p: p.turno)
            entradas, fin, con_logits = varias.reparte(orden, self.lote, {i: t for i, (t, _) in propuestas.items()})
            self.leidos += len(entradas)
            # De las respuestas sin azar basta con el token: traer los logits de la GPU y acabarlos cuesta varios ms por vuelta.
            tocan = [(p, 1 + len(propuestas.get(id(p), ((), None))[0])) for p in fin]
            de = [p for p, n in tocan for _ in range(n)]
            logits = self.m.avanza(entradas, con_logits, [j for j, p in enumerate(de) if p.elige is mayor])
        except Exception as e:
            return self._fallo(e)
        abiertas, hechas = [p.s for p in self.marcha], []
        for p, nuevos in zip(fin, self._elige(fin, propuestas, logits)):
            if isinstance(nuevos, Exception):
                hechas.append((p, [str(nuevos)], "error"))
                continue
            motivo = None
            for i, t in enumerate(nuevos):  # El i-ésimo sale de la fila i, que vale porque los de antes se aceptaron.
                motivo = "stop" if t in p.eos else "length" if p.escritos + i + 1 >= p.limite else None
                if motivo:
                    nuevos = nuevos[:i + 1]
                    break
            p.s.pos -= 1 + len(propuestas.get(id(p), ((), None))[0]) - len(nuevos)
            hechas.append((p, nuevos, motivo))
        self._acaba_vuelta(hechas, propuestas, lambda: self.m.observa([s for s in abiertas if s.sabe]))  # Sin las que se acaban de cerrar.

    def _elige(self, fin, propuestas, logits):
        """Los tokens que elige cada petición de `fin`, o la excepción si no se puede. Un token de más, si sale uno que la acaba, no importa."""
        filas = []
        for p in fin:
            t, r = propuestas.get(id(p), ((), None))
            filas.append((p, t, r, logits[:1 + len(t)]))
            logits = logits[1 + len(t):]
        juntas = [x for x in filas if type(x[0].elige) is Muestreo] if self.elector else []
        salen = {}
        if juntas:
            nuevos = self.elector(np.concatenate([z for *_, zs in juntas for z in zs]), [(p.elige, tuple(t), r) for p, t, r, _ in juntas])
            salen = {id(p): ValueError("los logits no valen") if x is None else x for (p, *_), x in zip(juntas, nuevos)}
        for p, t, r, z in filas:
            if id(p) not in salen:
                try:
                    salen[id(p)] = comprueba(t, r, z, p.elige) if t else [int(p.elige(z[0]))]
                except Exception as e:
                    salen[id(p)] = e
        return [salen[id(p)] for p in fin]

    def _acaba_vuelta(self, hechas, propuestas, observa):
        """Lo que ha elegido cada una, a quien lo espera: `hechas` son (petición, tokens que valen, por qué acaba o None)."""
        for p, valen, motivo in hechas:
            if motivo == "error":
                self._cierra(p, "error", f"no se pudo elegir el token: {valen[0] if valen else 'los logits no valen'}")
                continue
            for t in valen[:-1] if motivo == "stop" else valen:
                p.escritos += 1
                p.salida.append(t)
                p.eventos.put(("token", t))
            if p.ngramas and not motivo:
                p.ngramas.observa([*p.salida[-1 - len(valen):-len(valen)], *valen[:-1]])  # El último lo verá al leerlo el modelo.
            if p.copia and valen:
                p.copia.observa(valen)
            if id(p) in propuestas:
                self.pasadas, self.aceptados = self.pasadas + 1, self.aceptados + len(valen)
            if motivo:
                self._cierra(p, "fin", motivo)
            else:
                p.cola.append(valen[-1])
        if self.con_red:
            try:
                observa()
            except Exception as e:
                return self._fallo(e)
        self._copia_comun()

    def _fallo(self, e):
        """Los estados quedan a medias: no se puede seguir con ninguna."""
        print(f"[sirve] fallo del motor: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        for p in list(self.marcha):
            self._cierra(p, "error", "fallo del motor")
        acaban, self.acaban = self.acaban, []
        for s, guardada in acaban:
            if not guardada:
                self.m.cierra(s)

    def _corre_prisa(self):
        """¿Hay alguna escribiendo y más por leer de lo que cabe en esta vuelta con ellas? Si cabe todo, nadie estorba a nadie."""
        escriben = sum(p.escritos > 0 for p in self.marcha)
        return self.prisa and 0 < escriben < len(self.marcha) and sum(len(p.cola) for p in self.marcha) + escriben*self.huecos > self.lote

    def _propone(self, van):
        """Lo que propone el borrador para las respuestas de `van` ya empezadas, si conoce todo lo de antes: {id: (tokens, reparto)}. No más de
        los que caben en la respuesta, porque de la vuelta sale además uno del modelo."""
        if self.temas:
            salen = {id(p): p.ngramas.propone(p.cola[0], n, p.elige if getattr(p.elige, "t", 0) else None) for p in van
                     if p.escritos and p.ngramas and (n := min(self.huecos, p.limite - p.escritos - 1)) > 0}
            return {i: x for i, x in salen.items() if x[0]}
        copian = self._copia(van) if self.repetidas else {}
        piden = [p for p in van if self.con_red and p.escritos and id(p) not in copian and p.limite - p.escritos > 1 and self.m.al_dia(p.s)]
        k = self.niveles[-1][1] if any(p.repite for p in piden) else self.huecos
        salen = self.m.propone([(p.s, p.cola[0], p.elige) for p in piden], k) if piden else ()
        return copian | {id(p): (t[:n], r and r[:n]) for p, (t, r) in zip(piden, salen) for n in [min(k, p.limite - p.escritos - 1)]}

    def _copia(self, van):
        """Las que siguen algo ya escrito: van sin borrador, con más tokens. Los que pasan de sus huecos solo usan las filas que sobran, para no
        retrasar a las que leen su prompt."""
        copian, escriben = {}, [p for p in van if p.escritos]
        sobran = max(0, self.lote - sum(len(p.cola) for p in self.marcha) - self.huecos*len(escriben))
        for p in escriben:
            if p.copia and (t := p.copia.propone(min(self.hasta, self.huecos + sobran, p.limite - p.escritos - 1))):
                # Con temperatura hay que decir que se propone con probabilidad 1: si no, se aceptaría de más y la respuesta saldría sesgada.
                copian[id(p)] = t, [(np.array([x]), np.ones(1)) for x in t] if getattr(p.elige, "t", 0) else None
                sobran -= max(0, len(t) - self.huecos)
        return copian

    def _con_sitio(self, hace, menos=None):
        """`hace()`. Con páginas, si no hay sitio cierra guardadas (no `menos`) y, si no queda nadie en marcha, quita también lo que comparten.
        Mientras haya alguien en marcha no cierra ninguna en balde: si con todas no basta, `SinSitio`."""
        while True:
            try:
                return hace()
            except SinSitio as e:
                otras = [g for g in self.guardadas if g[2] is not menos]
                if self.marcha and sum(self.m.ocupa(s) for _, _, s in otras) < e.faltan or not otras and (self.marcha or not self.m.aparta()):
                    raise
                if otras:
                    self.guardadas = [g for g in self.guardadas if g is not otras[0]]
                    self.m.cierra(otras[0][2])

    def _abre(self, p):
        """Un estado para `p`: el guardado que más comparte con ella, desde lo común, o uno nuevo."""
        hasta = len(p.ids) + p.limite
        if not self.conserva:
            return self._con_sitio(lambda: self._nueva(p, hasta))
        desde = lambda n: min(n, len(p.ids) - 1)  # noqa: E731 — Los logits piden avanzar al menos el último.
        comunes = [n if n and self.m.puede(s, desde(n)) else 0 for n, s in ((varias.comun(t, p.ids), s) for t, _, s in self.guardadas)]
        n = max(comunes, default=0)
        mejor = self.guardadas[comunes.index(n)] if n else None

        def sigue(g):
            if self.paginas:
                try:
                    self._con_sitio(lambda: self.m.promete(g[2], desde(n), hasta), g[2])
                except SinSitio:
                    if self.marcha:
                        raise
                    self.guardadas.clear()  # Solo queda esa, y volver atrás podría pedir más que empezar de nuevo.
                    self.m.cierra(g[2])
                    return self._con_sitio(lambda: self._nueva(p, self.m.contexto))
            self.guardadas = [x for x in self.guardadas if x is not g]
            s = g[2]
            s.pos = p.cache = desde(n)
            p.cola = deque(p.ids[p.cache:])
            return s

        # Seguir en una guardada borra el resto. Si hay sitio para otra, solo si es su turno anterior: comparte casi toda su
        # entrada, y no solo las instrucciones del principio. Una nueva ya sabe lo que haya en `base`.
        if n and n >= self._sabe(p) and (not self._cabe_otra(p) or n >= .9*mejor[1]):
            return sigue(mejor)
        while True:
            if len(self.marcha) + len(self.guardadas) < self.conserva:
                try:
                    return self._con_sitio(lambda: self._nueva(p, self.m.contexto))
                except SinSitio:
                    raise
                except Exception:  # Sin memoria antes de lo previsto.
                    if any(g is mejor for g in self.guardadas):  # Al hacer sitio se ha podido cerrar.
                        return sigue(mejor)
                    if not self.guardadas:
                        raise
            self.m.cierra(self.guardadas.pop(0)[2])

    @property
    def base(self):
        """La última que se ha usado."""
        return self.bases[-1] if self.bases else None

    @base.setter
    def base(self, b):
        self.bases = [b] if b else []

    @property
    def aprende(self):
        """¿Sirve saber dónde acaban las instrucciones de sistema? Solo sin ninguna base: si cada conversación trajera otras, guardar las de
        todas les costaría a todas y no ahorraría nada. Desde la primera manda lo que se repite."""
        return bool(self.comparte) and not self.bases

    def _base_de(self, ids):
        """La base más larga por la que empieza `ids` entera, o None. Queda al menos un token por leer."""
        return max((b for b in self.bases if len(b[0]) < len(ids) and ids[:len(b[0])] == b[0]), key=lambda b: len(b[0]), default=None)

    def _sabe(self, p):
        """Cuántos tokens de `p` están en alguna base."""
        b = self._base_de(p.ids)
        return len(b[0]) if b else 0

    def _busca_comun(self, p):
        """`p` acaba de entrar: si es nueva, ¿qué principio ahorraría más lectura en las últimas, contando lo que ya ahorran las
        bases? Cuándo se copia lo decide `_copia_comun`."""
        if not self.comparte or p.s.pos != (sabe := self._sabe(p)):  # Sigue en una guardada.
            return
        self.vistas.append(p.ids)
        if not any(q.foto for q in self.marcha):  # Si no, ya hay uno por copiar.
            comunes = [(min(varias.comun(p.ids, v), len(p.ids) - 1), v) for v in list(self.vistas)[:-1]]
            comunes = [(c, len(b[0]) if (b := self._base_de(v)) else 0) for c, v in comunes if c >= sabe + self.comparte]
            ahorra = lambda n: sum(max(0, n - b) for c, b in comunes if c >= n)  # noqa: E731
            n = max((c for c, _ in comunes), key=ahorra, default=0)
            if not n and self.aprende and self.OTRA <= p.sistema < len(p.ids):  # Ya en la primera lectura.
                n = p.sistema
                self.quiere = p.ids[:n]
            else:
                self.quiere = p.ids[:n] if n and ahorra(n) >= (self.OTRA if self.bases else 1) else None
        self._marca_foto()

    def _marca_foto(self):
        """De cuáles se puede copiar `quiere`: de las que lo van a leer y de las que aún lo recuerdan."""
        n = len(self.quiere or ())
        for p in self.marcha:
            foto = n if n and n < len(p.ids) and p.ids[:n] == self.quiere and (p.s.pos < n or self.m.recuerda(p.s, n)) else 0
            if foto != p.foto:
                p.foto, p.para = foto, 0 if self.m.recortable else foto
                if self.con_red and p.s.pos < (foto or len(p.ids)):  # El borrador también tiene que saber lo de antes de la foto, y no solo lo del final.
                    self.m.sigue(p.s, (foto or len(p.ids)) - 1)

    def _copia_comun(self):
        """Al abrir conversaciones y al final de cada vuelta: ¿toca copiar lo que comparten? Copiarlo hace esperar, y con unas instrucciones
        cortas costaría más que leerlas. Así que se hace cuando la que lo ha leído ya ha contestado. Antes, solo si otras se ahorran así al
        menos una vuelta entera, o si en la siguiente se olvidaría."""
        acaban, self.acaban = self.acaban, []
        if n := len(self.quiere or ()):
            de = [s for s, _ in acaban if self.m.recuerda(s, n)]
            if not de:
                de = [p.s for p in self.marcha if p.foto and self.m.recuerda(p.s, n)]
                ahorran = sum(max(0, n - p.s.pos) for p in self.marcha if p.foto)
                if ahorran < self.lote and any(self.m.recuerda(s, n, self.lote) for s in de):
                    de = []
                elif ahorran >= self.lote:
                    de += [s for t, _, s in self.guardadas if t[:n] == self.quiere and self.m.recuerda(s, n)]
            if de:
                self._guarda_comun(de[0], n)
        for s, guardada in acaban:
            if not guardada:
                self.m.cierra(s)

    def _guarda_comun(self, s, n):
        """La copia de lo que sabía `s` al leer lo que comparten es otra base, y las que aún no han llegado saltan a ella."""
        ids, self.quiere = self.quiere, None
        try:
            foto = getattr(self.m, "copia", self.m.foto)(s, n)
        except Exception as e:  # Sin memoria: se sigue como si no compartieran nada.
            print(f"[sirve] no se guarda el principio común: {e}", file=sys.stderr, flush=True)
            return self._marca_foto()
        self.bases = [*self.bases, (ids, foto)][-self.BASES:]
        print(f"[sirve] las conversaciones nuevas parten de {n} tokens que comparten" + (", copiados en la tarjeta" if getattr(self.m, "dejada", None)
                                                                                         else ""), file=sys.stderr, flush=True)
        for q in list(self.marcha):
            habia, q.foto, q.para, salta = q.foto, 0, 0, n - q.s.pos
            try:
                if salta > 0 and (b := self._base_de(q.ids)) and b[0] is ids:
                    self.m.pega(q.s, foto, n)
                    q.cola, q.turno, self.con_base = deque(q.ids[n:]), q.turno - salta, self.con_base + 1
                    q.cache += salta
                    if self.con_red:
                        cache = q.cache
                        self._pon_al_dia(q)
                        q.cache = cache
                elif habia and self.con_red and q.s.pos < len(q.ids):
                    self.m.sigue(q.s, len(q.ids) - 1)
            except Exception as e:
                self._cierra(q, "error", f"no se pudo copiar el principio común: {e}")

    def _nueva(self, p, contexto):
        b = self._base_de(p.ids)
        s = self.m.abre(contexto, len(p.ids) + p.limite, b and b[1]) if self.paginas else self.m.abre(contexto)
        if b:
            n, self.bases = len(b[0]), [*(x for x in self.bases if x is not b), b]
            try:
                self.m.pega(s, b[1], n)
            except Exception:  # Las siguientes no parten de ella: la leen, y se vuelve a guardar.
                self.bases = [x for x in self.bases if x is not b]
                self.m.cierra(s)
                raise
            p.cache, p.cola, self.con_base = n, deque(p.ids[n:]), self.con_base + 1
        return s

    def _pon_al_dia(self, p):
        """El borrador sigue desde donde empieza `p`. En una conversación guardada puede no recordar ya lo de tan atrás, y aprende desde el
        principio de un trozo: con una pregunta corta, la respuesta empezaría a escribirse sin él. Si lo que falta está en `base`, se
        vuelve a ella, si lo que hay que releer no pasa de lo que se escribiría así. En una respuesta de uno o dos tokens no se propone nada."""
        self.m.sigue(p.s, len(p.ids) - 1)
        sin, n = min(self.m.aprende(p.s) - len(p.ids), p.limite - 2), self._sabe(p)
        if n and sin > 0 and 0 <= p.s.pos - n <= sin and self.m.puede(p.s, n):
            if self.paginas:
                try:
                    self.m.promete(p.s, n, len(p.ids) + p.limite)
                except SinSitio:  # Volver a unas páginas que ven otras pide una copia. Escribirá sin borrador hasta que aprenda.
                    return
            self.m.pega(p.s, self._base_de(p.ids)[1], n, True)
            p.cache, p.cola = n, deque(p.ids[n:])
            self.m.sigue(p.s, len(p.ids) - 1)

    def _cabe_otra(self, p):
        """¿Hay sitio para una nueva sin cerrar ninguna guardada?"""
        b = self._base_de(p.ids)
        return len(self.marcha) + len(self.guardadas) < self.conserva and (not self.paginas or self.m.cabe(len(p.ids) + p.limite, b and b[1]))

    def _cierra(self, p, *evento):
        self.marcha.remove(p)
        if p.copia and evento[:1] == ("fin",):
            self.repetidas.acaba(p.copia, p.salida)
        s, p.s, p.copia, self.novedad = p.s, None, None, True
        guardada, copia = self.conserva and evento[:1] != ("error",), p.foto and evento[:1] == ("fin",)
        if guardada:  # Tras un error, el estado puede estar a medias.
            self.guardadas.append(((p.ids + p.salida)[:s.pos], min(s.pos, len(p.ids)), s))
            if self.paginas:
                self.m.descansa(s)
        if copia:
            self.acaban.append((s, guardada))  # Se cierra al final de la vuelta, tras copiarla.
        elif not guardada:
            self.m.cierra(s)
        if evento:
            p.eventos.put(evento)


# --- HTTP ---------------------------------------------------------------------------------


def _numero(d, clave, defecto, minimo, maximo, entero=False):
    v = d.get(clave)
    if v is None:
        return defecto
    if isinstance(v, bool) or not isinstance(v, int if entero else (int, float)) or not minimo <= v <= maximo:
        raise ValueError(f"{clave}: se espera un {'entero' if entero else 'número'} entre {minimo} y {maximo}")
    return v


class Lector:
    """Convierte el JSON de una petición en una `Peticion`."""

    def __init__(self, tok, modelo, eos, temas=None):
        self.tok = tok if hasattr(tok, "codifica") else texto.DeTransformers(tok)
        self.modelo, self.eos, self.temas = modelo, eos, temas

    def ids(self, d, chat):
        if chat:
            mensajes = d.get("messages")
            if not isinstance(mensajes, list) or not mensajes or not all(isinstance(m, dict) for m in mensajes):
                raise ValueError("messages: se espera una lista de mensajes")
            opciones = d.get("chat_template_kwargs") or {}
            if not isinstance(opciones, dict):
                raise ValueError("chat_template_kwargs: se espera un objeto")
            if d.get("reasoning_effort") is not None and self.tok.canales:  # Como lo mandan los clientes de OpenAI; mandan las opciones de la plantilla.
                opciones = {"reasoning_effort": d["reasoning_effort"], **opciones}
            try:
                return self.tok.chat(mensajes, **{"enable_thinking": False, **opciones})
            except Exception as e:  # Con otra plantilla, la ejecuta Jinja con datos del cliente.
                raise ValueError(f"messages: la plantilla de chat los rechaza: {e}") from None
        p = d.get("prompt")
        if isinstance(p, str):
            return self.tok.codifica(p)
        # Un token fuera del vocabulario haría atrapar a un núcleo y pararía el proceso.
        if isinstance(p, list) and all(type(t) is int and 0 <= t < self.modelo.vocabulario for t in p):
            return p
        raise ValueError("prompt: se espera un texto o una lista de tokens del vocabulario")

    def sistema(self, d, ids):
        """Cuántos de los primeros tokens de un chat son sus instrucciones de sistema: los que no cambian con lo que escriba el usuario."""
        n = next((i for i, m in enumerate(d["messages"]) if m.get("role") not in ("system", "developer")), 0)
        otros = [self.ids({**d, "messages": [*d["messages"][:n], {"role": "user", "content": u}]}, True) for u in prefijo.USUARIOS[:3]] if n else [[]]
        return min(varias.comun(ids, o) for o in otros)

    def __call__(self, d, chat):
        if not isinstance(d, dict):
            raise ValueError("se espera un objeto JSON")
        for clave, neutro in SIN_HACER.items():
            if d.get(clave) not in (None, neutro, [], {}):
                raise ValueError(f"{clave}: este servidor no lo atiende")
        ids = self.ids(d, chat)
        if not ids:
            raise ValueError("el prompt está vacío")
        libres = self.modelo.contexto - len(ids)
        if libres < 1:
            raise ValueError(f"el prompt tiene {len(ids)} tokens y el contexto es de {self.modelo.contexto}")
        clave = "max_completion_tokens" if d.get("max_completion_tokens") is not None else "max_tokens"
        limite = _numero(d, clave, libres if chat else min(16, libres), 1, libres, entero=True)
        elige = np.argmax
        muestra = Muestreo(_numero(d, "temperature", 0, 0, 100), _numero(d, "top_p", 1, 1e-6, 1),
                           max(0, _numero(d, "top_k", 0, -1, 1 << 31, entero=True)),
                           _numero(d, "presence_penalty", 0, -2, 2), _numero(d, "seed", None, 0, (1 << 63) - 1, entero=True))
        if muestra.t or muestra.pres:
            elige = muestra
        tema, con, copia = d.get("tema"), d.get("ngramas"), d.get("repetidas")
        if not (tema is None or isinstance(tema, str) or isinstance(tema, list) and all(isinstance(x, str) for x in tema)):
            raise ValueError("tema: se espera un texto o una lista de textos")
        if con is not None and not isinstance(con, bool):
            raise ValueError("ngramas: se espera true o false")
        p = Peticion(ids, limite, () if d.get("ignore_eos") else self.eos, elige)
        p.repetidas = p.repetidas and (copia is None or bool(copia))  # Como en lib/llm/api.osir.
        if self.temas and con is not False:
            p.ngramas = self.temas.borrador(ids, tema)
        return p


class Pagina(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 60  # Un cliente que ni manda ni lee no se queda con el hilo.
    motor = lector = nombre = None

    def log_message(self, *a):
        pass  # Ni textos ni direcciones.

    def responde(self, estado, d, **cabeceras):
        b = json.dumps(d, ensure_ascii=False).encode()
        self.send_response(estado)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        for k, v in cabeceras.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(b)

    def error(self, estado, texto, **cabeceras):
        self.close_connection = True  # Puede quedar cuerpo sin leer.
        self.responde(estado, {"error": {"message": texto, "code": estado}}, Connection="close", **cabeceras)

    def do_GET(self):
        if self.path == "/health":
            vivo = self.motor.is_alive()
            borrador = {"borrador": {"pasadas": self.motor.pasadas, "tokens": self.motor.aceptados}} if self.motor.hasta else {}
            if self.motor.temas:
                borrador["temas"] = sorted(self.motor.temas.tablas)
            base = {"prefijo": {"tokens": len(self.motor.base[0]), "usos": self.motor.con_base}} if self.motor.base else {}
            return self.responde(200 if vivo else 503, {"listo": vivo, "en_marcha": len(self.motor.marcha),
                                                        "esperan": self.motor.entran.qsize(), **borrador, **base})
        if self.path == "/v1/models":
            return self.responde(200, {"object": "list", "data": [{"id": self.nombre, "object": "model", "owned_by": "osir"}]})
        self.error(404, "ruta desconocida")

    def do_POST(self):
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            return self.error(404, "ruta desconocida")
        # Exigir JSON impide además que una página web cualquiera lance peticiones desde el navegador.
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "usa Content-Type: application/json")
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.error(411, "falta Content-Length")
        if not 0 < n <= CUERPO_MAX:
            return self.error(413, f"el cuerpo tiene que ocupar entre 1 y {CUERPO_MAX} bytes")
        chat = self.path == "/v1/chat/completions"
        try:
            d = json.loads(self.rfile.read(n))
        except (ValueError, RecursionError):
            return self.error(400, "el cuerpo no es JSON válido")  # Como lib/llm/api.osir.
        try:
            p = self.lector(d, chat)
            if chat and self.motor.aprende:
                p.sistema = self.lector.sistema(d, p.ids)
            self.motor.pide(p)
        except (ValueError, RecursionError) as e:
            return self.error(400, str(e))
        except queue.Full:
            return self.error(503, "demasiadas peticiones en espera", Retry_After="1")
        try:
            self.contesta(p, d, chat)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        finally:
            p.cancelada = True  # Si ya terminó, no cambia nada.

    def se_fue(self):
        s = select.poll()
        s.register(self.connection, select.POLLIN)
        return bool(s.poll(0)) and self.connection.recv(1, socket.MSG_PEEK) == b""

    def llegan(self, p):
        """Itera (tokens nuevos, motivo del fin, error); junta los que ya estén esperando."""
        while True:
            lote = []
            try:
                lote.append(p.eventos.get(timeout=1))
                while True:
                    lote.append(p.eventos.get_nowait())
            except queue.Empty:
                pass
            if self.se_fue():
                raise ConnectionResetError
            if lote:
                clase, valor = lote[-1]
                yield ([v for c, v in lote if c == "token"], valor if clase == "fin" else None,
                       valor if clase == "error" else None)
                if clase != "token":
                    return

    def contesta(self, p, d, chat):
        base = {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex, "created": int(time.time()), "model": self.nombre}
        tok, gen = self.lector.tok, []
        # Con Glimmer, lo que piensa va aparte.
        reparte = texto.Reparto(tok) if chat and getattr(tok, "canales", 0) else lambda tokens, fin: [(2, tokens, fin)]

        def uso():
            return {"prompt_tokens": len(p.ids), "completion_tokens": len(gen), "total_tokens": len(p.ids) + len(gen),
                    **({"prompt_tokens_details": {"cached_tokens": p.cache}} if self.motor.conserva or self.motor.base else {})}

        if not d.get("stream"):
            for tokens, fin, error in self.llegan(p):
                gen += tokens
            if error:
                return self.error(500, error)
            dichos = [(canal, tok.texto(x)) for canal, x, _ in reparte(gen, True)]
            piensa, dice = ("".join(x for canal, x in dichos if canal == k) for k in (1, 2))
            forma = {"message": {"role": "assistant", **({"reasoning_content": piensa} if piensa else {}), "content": dice}} if chat else {"text": dice}
            return self.responde(200, {**base, "object": "chat.completion" if chat else "text_completion",
                                       "choices": [{"index": 0, **forma, "finish_reason": fin}], "usage": uso()})

        opciones = d.get("stream_options") or {}
        seguido = bool(opciones.get("continuous_usage_stats"))
        base["object"] = "chat.completion.chunk" if chat else "text_completion"
        self.close_connection = True
        self.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()

        def manda(x):
            self.wfile.write(b"data: " + (x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()) + b"\n\n")

        trozos, dicho, tramo = tok.trozos(), "", []
        if chat:
            manda({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        for tokens, fin, error in self.llegan(p):
            if error:
                manda({"error": {"message": error, "code": 500}})
                break
            gen += tokens
            tramos = reparte(tokens, bool(fin))
            for i, (canal, van, acaba) in enumerate(tramos):
                nuevo = trozos(van)
                dicho += nuevo
                tramo += van
                if acaba:  # Un carácter a medias al cortar por longitud, como lo da la respuesta entera.
                    todo = tok.texto(tramo)
                    nuevo += todo[len(dicho):] if todo.startswith(dicho) else ""
                    trozos, dicho, tramo = tok.trozos(), "", []
                forma = {"delta": {"reasoning_content" if canal == 1 else "content": nuevo}} if chat else {"text": nuevo}
                manda({**base, "choices": [{"index": 0, **forma, "finish_reason": fin if i == len(tramos) - 1 else None}], **({"usage": uso()} if seguido else {})})
        else:
            if opciones.get("include_usage"):
                manda({**base, "choices": [], "usage": uso()})
        manda(b"[DONE]")


class Servidor(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # El de la biblioteca es 5: rechaza una ráfaga.


def servidor(motor, tok, eos, nombre, host="127.0.0.1", port=0):
    """El servidor HTTP sobre un motor ya en marcha."""
    pagina = type("PaginaDe" + nombre, (Pagina,), {"motor": motor, "lector": Lector(tok, motor.m, eos, motor.temas), "nombre": nombre})
    return Servidor((host, port), pagina)


def fin_de_texto(modelo):
    """Los tokens de fin, de generation_config.json."""
    with open(os.path.join(modelo, "generation_config.json")) as f:
        eos = json.load(f).get("eos_token_id", [])
    return eos if isinstance(eos, list) else [eos]


def por_nivel(texto):
    """Un ajuste que depende de las peticiones en marcha. «4:5,3» es 5 con hasta 4 y 3 con más: ((4, 5), (None, 3)). «3», siempre 3."""
    *tramos, resto = texto.split(",")
    trozos = [z.split(":") for z in tramos] + [["", resto]]
    if not all(len(z) == 2 and all(x.isascii() and x.isdigit() for x in (z if z[0] or z is not trozos[-1] else z[1:])) for z in trozos):
        raise argparse.ArgumentTypeError(f"«{texto}» no es un número ni unos tramos como 4:5,3 (5 con hasta 4 peticiones en marcha y 3 con más)")
    salen = tuple((int(a) if a else None, int(b)) for a, b in trozos)
    topes = [0, *(a for a, _ in salen[:-1])]
    if len(salen) > 1 and (any(a >= b for a, b in zip(topes, topes[1:])) or min(b for _, b in salen) < 1 or len(salen) > 4 or topes[-1] > 255):
        raise argparse.ArgumentTypeError(f"«{texto}»: hasta cuatro tramos, de menos a más peticiones (255 como mucho), y cada valor es al menos 1")
    return salen


def escribe_niveles(niveles):
    return ",".join(f"{a}:{b}" if a else str(b) for a, b in niveles)


def filas_para(niveles, paralelo, mas=1):
    """Las filas de una vuelta en la que escriben todas las que puede haber, con lo que se propone en ese tramo y `mas` por conversación."""
    return max((mas + h)*min(paralelo, hasta or paralelo) for hasta, h in niveles)


def _los_dos_tensor():
    return mma_gpu.separa(mma_gpu.pedidas())[0] >= {"productos", "atencion"}


def huecos_de_serie(tensor, paralelo, filas=None, atras=None):
    """Lo que propone el borrador si no se pide: 3 y, con los dos núcleos tensor de una GPU de NVIDIA (`tensor`), 5 con una petición en marcha y 4 con dos a cinco, que allí
    cuestan casi lo mismo (docs/07 §5.255). Si no cabe en las filas o en el `atras` que se piden, 3. Lo mismo que `sv_huecos_de_serie` en lib/llm/servidor.osir."""
    niveles = (1, 5), (5, 4), (None, 3)
    cabe = (not filas or filas_para(niveles, paralelo) <= filas) and (not atras or atras >= 5)
    return niveles if tensor and cabe else ((None, 3),)


def por_vuelta(arquitectura, gpu, paralelo, niveles=((None, 0),)):
    """Las filas por vuelta si no se piden. Glimmer con los núcleos tensor lee un prompt más deprisa cuantas más van (docs/07 §5.140).
    Con borrador, las de lo que propone a cada conversación y otra para el prompt. Con 256, el primer token llega un 15 % antes que con 128 (§5.195)."""
    if not gpu:
        return max(32, filas_para(niveles, paralelo))
    return max(256 if _los_dos_tensor() and arquitectura == "glimmer" else 0, filas_para(niveles, paralelo, 2))


def main(argv=None):
    from osir_llm import arquitectura_de, busca
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="directorio del modelo, en el formato del ejecutor")
    ap.add_argument("--arquitectura", help="qwen3.5 o glimmer; por defecto, la de config.json")
    ap.add_argument("--gemv", default=f"build/libllm_gemv{EXT}")
    ap.add_argument("--decode", default=f"build/libllm_decode{EXT}")
    ap.add_argument("--gpu", action="store_true", help="el token entero en la GPU")
    ap.add_argument("--lote", default=f"build/libllm_lote{EXT}", help="con --gpu: la biblioteca de lote_gpu.py")
    ap.add_argument("--texto", default=texto.LIB, help="la biblioteca de texto.py: el tokenizador y la plantilla de chat sin transformers. Si falta o "
                    "el modelo pide algo que no hace, con transformers")
    ap.add_argument("--http", choices=("osir", "python"), default="osir", help="quién atiende la red (por defecto OSIR, si puede con el tokenizador)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--paralelo", type=int, default=8, help="conversaciones a la vez")
    ap.add_argument("--filas", type=int, help="filas por vuelta: más lee antes los prompts y retrasa más a las demás "
                    "(por defecto 32; con --gpu, donde cada fila cuesta un token entero, el doble de --paralelo, y 256 en Glimmer con OSIR_TENSOR=productos,atencion)")
    ap.add_argument("--cola", type=int, default=64, help="peticiones en espera antes de responder 503")
    ap.add_argument("--conserva", type=int, default=0, help="conversaciones en memoria, contando las que están en marcha: las terminadas se "
                    "guardan y el turno siguiente no relee lo común; cada una ocupa el --contexto entero, salvo con páginas (--atras) (por defecto, ninguna; no con Qwen3.5)")
    ap.add_argument("--prefijo", metavar="FICHERO", action="append", help="instrucciones de sistema ya calculadas en FICHERO.prefijo: las conversaciones que "
                    "empiezan por ellas no las leen (texto, o .json con el cuerpo de una petición). El servidor no las calcula; si faltan, lo dice y arranca sin "
                    f"ellas. Se puede repetir, hasta {Motor.BASES} (por defecto, las de la carpeta {prefijo.CARPETA} del modelo)")
    ap.add_argument("--precalcula", action="store_true", help="el paso de la compilación: calcula esas instrucciones con estas mismas opciones, "
                    "mide si compensa, las guarda y sale")
    ap.add_argument("--contexto", type=int, default=4096, help="máximo de entrada más salida de una petición")
    ap.add_argument("--borrador", help="directorio de un DFlash para Glimmer con --gpu: varios tokens por vuelta y conversación")
    ap.add_argument("--comparte", type=int, default=64, help="si las conversaciones nuevas empiezan por al menos estos tokens iguales, como unas "
                    "instrucciones de sistema, los leen una o dos y las demás parten de una copia, sin --prefijo (por defecto, 64; con 0, no)")
    ap.add_argument("--atras", type=int, help="con Glimmer y --gpu: las capas con ventana guardan solo la ventana y estas posiciones más. Con "
                    "--conserva, un turno que cambie algo más atrás relee la conversación entera, así que tiene que caber la respuesta más larga "
                    "(por defecto se guarda todo; con 1024 y 30.000 de contexto, 0,66 GB por conversación en vez de 1,6). Con CUDA, además, la memoria va por "
                    "páginas: cada conversación ocupa lo que lleva escrito, y lo que empieza igual se guarda una vez. Si una no cabe, espera, "
                    "aunque no se haya llegado a --paralelo (con OSIR_PAGINAS=0, sin páginas)")
    ap.add_argument("--prisa", type=int, default=1, metavar="N", help="mientras hay más prompt por leer del que cabe en una vuelta, las que ya escriben "
                    "van sin borrador y avanzan una vuelta de cada N: con más, el primer token llega antes y las demás se paran más (por defecto, 1: no se paran; "
                    "con 0, leer no tiene prioridad)")
    ap.add_argument("--huecos", type=por_nivel, metavar="N|HASTA:N,…,N", help="tokens que propone el borrador por vuelta y conversación (por defecto, 3 y, con los dos "
                    "núcleos tensor, 1:5,5:4,3; con --ngramas, hasta 7). Puede depender de las peticiones en marcha: con 4:5,3 son 5 con hasta 4 y 3 con más. No cambia el texto")
    ap.add_argument("--ngramas", metavar="CARPETA", help="experimental, y apagado si no se pide: con Glimmer y sin --borrador, propone los tokens que suelen "
                    "seguir según las tablas de esa carpeta, una por tema (java.npz, de engine/ngramas.py). Cada petición elige con `tema` y lo apaga con "
                    "`\"ngramas\": false`. No cambia el texto. En la CPU va más despacio; en la GPU está sin medir. La red va en Python, como con --http python")
    ap.add_argument("--repetidas", type=int, nargs="?", const=repetidas.GUARDA, metavar="N", help="experimental, puede desaparecer, y apagado si no se pide: con Glimmer, "
                    "con o sin --borrador. Si lo último que escribe una respuesta ya había salido, en su conversación o en otra respuesta, propone de golpe lo que "
                    f"venía detrás, hasta {repetidas.HASTA} tokens. Recuerda los últimos N de las respuestas acabadas (por defecto, {repetidas.GUARDA}; con 0, solo copia de su "
                    "conversación). No cambia el texto. En la L4, 3,1 veces más rápido si se repite la pregunta y un 2–5 %% más lento en texto nuevo. "
                    "Lo que tarda puede delatar que otro ya lo había pedido: con clientes que no se fían entre sí, 0. Una petición lo apaga con `\"repetidas\": false`")
    ap.add_argument("--corta", type=float, default=0.0, metavar="P", help="no comprueba los tokens propuestos a los que el borrador da menos de esta "
                    "probabilidad de valer, contando los de antes (de 0 a 1; por defecto 0: los comprueba todos). No cambia el texto")
    a = ap.parse_args(argv)
    modelo = os.path.abspath(os.path.expanduser(a.modelo))
    arquitectura = busca(a.arquitectura) if a.arquitectura else arquitectura_de(modelo)
    if arquitectura is None:
        ap.error(f"no sé qué arquitectura es {modelo}")
    textos = a.prefijo or prefijo.del_modelo(modelo)
    if len(textos) > Motor.BASES:
        ap.error(f"hay {len(textos)} instrucciones y caben {Motor.BASES}")
    if a.precalcula and not textos:
        ap.error(f"--precalcula: no hay instrucciones: van en {os.path.join(modelo, prefijo.CARPETA)} o con --prefijo")
    tok = texto.abre(modelo, a.texto)
    try:
        if a.ngramas and (a.borrador or arquitectura.nombre != "glimmer"):
            raise ValueError("--ngramas va con Glimmer y sin --borrador")
        huecos = max(h for _, h in a.huecos) if a.huecos else 0
        if a.huecos and len(a.huecos) > 1 and not a.borrador:
            raise ValueError("--huecos por tramos va con --borrador")
        temas = ngramas.Temas(a.ngramas, os.path.join(modelo, "tokenizer.json"), tok.codifica, huecos or 7) if a.ngramas else None
        niveles = (a.huecos if huecos else huecos_de_serie(a.gpu and _los_dos_tensor(), a.paralelo, a.filas, a.atras)) if a.borrador else ((None, temas.k if temas else 0),)
        huecos = max(h for _, h in niveles)
        if a.repetidas is not None and (temas or arquitectura.nombre != "glimmer"):
            raise ValueError("--repetidas va con Glimmer y sin --ngramas")
        copian = None if a.repetidas is None else repetidas.Repetidas(a.repetidas)
        hasta = max(huecos, copian.hasta if copian else 0)
        # Las mismas filas que sin copiar, y al menos las que hacen falta para que una copie a gusto: lo que se copia usa las que sobran.
        filas = a.filas or max(por_vuelta(arquitectura.nombre, a.gpu, a.paralelo, niveles), hasta - huecos + filas_para(niveles, a.paralelo))
        borrador = a.borrador and os.path.abspath(os.path.expanduser(a.borrador))
        if a.gpu and arquitectura.nombre == "glimmer":  # En una GPU de NVIDIA, a la vez lo que no depende entre sí: los mismos bits, y antes.
            os.environ.setdefault("OSIR_CUDA_GRAFOS", "ramas")
            os.environ.setdefault("OSIR_LOTE_VIAS", "8")
        # Los logits de una fila son 0,8 MB en Glimmer, y las de los prompts no los piden.
        m = abre_modelo(arquitectura.nombre, modelo, a.gemv, a.decode, a.contexto, a.gpu, a.lote, filas, borrador, a.paralelo, huecos, a.atras,
                        a.paralelo * (1 + hasta))
        if a.borrador:
            m.red.corta = a.corta
        if a.gpu and a.atras is not None and m.motor.lote_cuda and not a.precalcula and os.environ.get("OSIR_PAGINAS") != "0":
            try:
                m.pon_paginas()
                print(f"[sirve] la memoria de las conversaciones va por páginas: {m.paginas.total} de {m.paginas.grano >> 10} KiB, y una con el contexto "
                      f"entero pide {m._pide(a.contexto)}", file=sys.stderr, flush=True)
            except RuntimeError as e:
                print(f"[sirve] cada conversación reserva de entrada toda su memoria: {e}", file=sys.stderr, flush=True)
        bases, faltan = [], 0
        for f in reversed(textos):  # El primero, el último: es el que se queda en la tarjeta.
            ids = prefijo.tokens(Lector(tok, m, ()), f)
            clave = prefijo.clave(ids, modelo, [a.lote] if a.gpu else [a.gemv, a.decode], arquitectura=arquitectura.nombre, gpu=a.gpu,
                                  filas=filas, contexto=a.contexto, atras=a.atras, borrador=borrador and prefijo.pesos(borrador))
            if a.precalcula:
                faltan += not prefijo.precalcula(m, ids, filas, f + prefijo.FIN, clave)
            elif base := prefijo.prepara(m, ids, filas, f + prefijo.FIN, clave, calcula=False):
                bases.append(base)
        if a.precalcula:
            print(f"[sirve] instrucciones calculadas: {len(textos) - faltan} de {len(textos)}", file=sys.stderr, flush=True)
            return 1 if faltan else 0
        motor = Motor(m, a.paralelo, filas, a.cola, a.conserva, None, a.comparte, a.prisa, temas, copian, niveles if len(niveles) > 1 else ())
        motor.bases = bases
    except (ValueError, ImportError, OSError, RuntimeError) as e:
        ap.error(str(e))
    if temas:
        print(f"[sirve] n-gramas (experimental) de: {', '.join(temas.tablas)}", file=sys.stderr, flush=True)
    if a.http == "osir" and not temas and red.sirve(tok):
        eos = fin_de_texto(modelo)
        r = red.Red(motor, tok, eos, arquitectura.nombre, Peticion, a.host, a.port, lector=Lector(tok, m, eos))
        print(f"[sirve] {arquitectura.nombre} en http://{a.host}:{r.server_port}, hasta {a.paralelo} conversaciones a la vez", file=sys.stderr, flush=True)
        motor.start()
        try:
            r.corre()
        except KeyboardInterrupt:
            return 130
        finally:
            r.cierra()
    motor.start()
    with servidor(motor, tok, fin_de_texto(modelo), arquitectura.nombre, a.host, a.port) as http:
        print(f"[sirve] {arquitectura.nombre} en http://{a.host}:{http.server_port}, hasta {a.paralelo} conversaciones a la vez",
              file=sys.stderr, flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    sys.exit(main())
