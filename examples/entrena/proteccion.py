"""Cooperación con el servicio sin importar ni cambiar el ejecutor de inferencia."""
import gc
import json
import math
import os
from pathlib import Path
import resource
import sys
import time



def opciones_proteccion(p):
    p.add_argument("--senal-inferencia", type=Path, help="estado JSON publicado por el servicio o monitor")
    p.add_argument("--pid-inferencia", type=int, help="vigilar actividad CPU del proceso de inferencia local")
    p.add_argument("--latencia-ms", type=float, default=0, help="pausar al superar el p95 del servicio")
    p.add_argument("--reserva-mib", type=int, default=0, help="memoria disponible mínima del sistema")
    p.add_argument("--limite-mib", type=int, default=0, help="límite de RSS por proceso entre pasos")
    p.add_argument("--ocupacion", type=float, default=.25, help="fracción de tiempo al detectar peticiones")


def valida_proteccion(p, a):
    if not (0 <= a.ocupacion <= 1 and 0 <= a.latencia_ms < math.inf and
            min(a.reserva_mib, a.limite_mib) >= 0 and (a.pid_inferencia is None or a.pid_inferencia > 0)):
        p.error("límites de protección inválidos")
    if a.latencia_ms and not a.senal_inferencia:
        p.error("--latencia-ms requiere --senal-inferencia")
    if (a.reserva_mib or a.limite_mib) and not a.checkpoint:
        p.error("la liberación por memoria requiere --checkpoint")
    if a.senal_inferencia and any(r and r.resolve() == a.senal_inferencia.resolve()
                                 for r in (a.checkpoint, a.salida)):
        p.error("la señal debe ser distinta de la salida y el checkpoint")


def pico_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def estado(ruta, umbral):
    dato = json.loads(ruta.read_text())
    activas = dato.get("activas", 0)
    latencia = dato["p95_ms"] if umbral else 0
    if (type(activas) != int or activas < 0 or not 0 <= latencia < math.inf
            or any(type(dato.get(k, False)) != bool for k in ("pausa", "liberar"))):
        raise ValueError("señal de inferencia inválida")
    if dato.get("liberar"):
        return 3
    if dato.get("pausa") or (umbral and latencia > umbral):
        return 2
    return int(activas > 0)


class Cedido(Exception):
    """El supervisor local volverá a lanzar el trabajo."""


class Liberar(Exception):
    pass


class Guardia:
    def __init__(self, a):
        self.a = a
        self.aviso = os.environ.get("OSIR_ENTRENA_CESION")
        self.activa = bool(a.senal_inferencia or a.pid_inferencia or a.reserva_mib or a.limite_mib)
        if a.pid_inferencia or a.reserva_mib or a.limite_mib:
            import psutil
            self.sistema = psutil
            if a.pid_inferencia:
                self.servidor = psutil.Process(a.pid_inferencia)
                self.servidor.cpu_percent(interval=.05)
        self.adicional = 0
        self.ultimo = 0.
        self.duracion = 0.

    def presion(self, cargado):
        a = self.a
        nivel = estado(a.senal_inferencia, a.latencia_ms) if a.senal_inferencia else 0
        if a.pid_inferencia and self.servidor.cpu_percent() >= 5:
            nivel = max(nivel, 1)
        if a.reserva_mib:
            libre = self.sistema.virtual_memory().available
            if not cargado:
                self.inicial = libre
            if libre < a.reserva_mib*2**20 + (0 if cargado else self.adicional):
                nivel = 3
        if cargado and a.limite_mib and self.sistema.Process().memory_info().rss > a.limite_mib*2**20:
            return 4
        return 2 if nivel == 1 and not a.ocupacion else nivel

    def espera(self, eq, sesion=None):
        if not self.activa:
            return
        import numpy as np
        inicio = time.monotonic()
        duracion = inicio-self.ultimo if self.ultimo else 0
        deuda = duracion*(1/self.a.ocupacion-1) if self.a.ocupacion else 0.
        previo = -1
        while True:
            nivel = self.presion(sesion is not None)
            pausa = deuda if nivel == 1 else 0.
            nivel, pausa = eq.todos(np.array([nivel, pausa], np.float64)).max(axis=0)
            if nivel != previo and nivel and not eq.yo:
                print(json.dumps(dict(proteccion=["libre", "reducir", "pausa", "liberar", "limite"][int(nivel)])),
                      flush=True)
            previo = nivel
            if nivel < 2:
                if pausa:
                    time.sleep(min(pausa, 1.))
                    deuda = max(0., deuda-min(pausa, 1.))
                    if pausa > 1:
                        continue
                break
            if self.aviso and nivel in (2, 3) and self.a.checkpoint:
                if sesion is not None and sesion.paso:
                    sesion.guarda()
                if not eq.yo:
                    Path(self.aviso).touch()
                raise Cedido
            if nivel >= 3 and sesion is not None and self.a.checkpoint:
                if sesion.paso:
                    sesion.guarda()
                if nivel == 4:
                    raise MemoryError("RSS superior a --limite-mib. Reduce el modelo o el lote")
                if self.a.reserva_mib:
                    # Evitar ciclos de carga y descarga si la reserva solo se
                    # satisface porque acabamos de liberar el propio modelo.
                    self.adicional = max(self.adicional, self.inicial-self.sistema.virtual_memory().available)
                raise Liberar(bool(sesion.paso))
            time.sleep(.5)
            deuda = max(0., deuda-.5)
        self.ultimo = time.monotonic()
        self.duracion += self.ultimo-inicio


def protegido(a, eq, trabajo):
    """Descartar referencias al modelo al salir de la llamada, luego esperar sin pesos."""
    guardia = Guardia(a)
    eq.acuerdo(bytes([guardia.activa, bool(a.checkpoint)]))
    while True:
        try:
            guardia.espera(eq)
            return trabajo(guardia)
        except Cedido:
            return
        except Liberar as e:
            if e.args[0]:
                if hasattr(a, "reanudar"):
                    a.reanudar = a.checkpoint
                else:
                    a.recuperar = True
        gc.collect()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        guardia.ultimo = 0.
        time.sleep(.5)
