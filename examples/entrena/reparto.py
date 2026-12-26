"""Reparto de hojas enteras. Gloo solo se carga si se lanza con torchrun."""
from datetime import timedelta
from hashlib import sha256
import os
from time import perf_counter_ns

import numpy as np


def distribuye(total, velocidades):
    """Una unidad por nodo y el resto según cuota, con desempate por puesto."""
    n = len(velocidades)
    if n > total or not np.isfinite(velocidades).all() or min(velocidades) <= 0:
        raise ValueError("hace falta al menos una unidad por nodo y velocidades positivas")
    cuota = np.array(velocidades, np.float64) * (total / sum(velocidades))
    asignadas = np.maximum(1, np.floor(cuota).astype(int))
    while sum(asignadas) < total:
        asignadas[np.argmax(cuota-asignadas)] += 1
    while sum(asignadas) > total:
        asignadas[np.argmax(np.where(asignadas > 1, asignadas-cuota, -np.inf))] -= 1
    return [int(i) for i in asignadas]


class Equipo:
    def __init__(self, individual=False):
        self.n = 1 if individual else int(os.getenv("WORLD_SIZE", "1"))
        self.yo = 0
        self.ids = list(range(self.n))
        self.grupo = None
        self.bytes = self.red_ns = self.colectivas = 0
        if self.n > 1:
            import torch
            self.torch = torch
            self.dist = torch.distributed
            espera = timedelta(seconds=120)
            intento = os.getenv("TORCHELASTIC_RESTART_COUNT")
            if intento is not None:
                # Un agente persistente puede conservar claves de Gloo del grupo caído.
                # Aislar el registro de pares de cada generación del trabajo.
                self.encuentro = self.dist.rendezvous("env://", timeout=espera)
                store, rank, n = next(self.encuentro)
                prefijo = self.dist.PrefixStore(f"osir/{intento}", store)
                self.dist.init_process_group("gloo", store=prefijo, rank=rank, world_size=n, timeout=espera)
            else:
                self.dist.init_process_group("gloo", timeout=espera)
            self.yo = self.dist.get_rank()

    def cierra(self):
        if hasattr(self, "dist"):
            self.dist.destroy_process_group()

    def todos(self, a):
        if self.n == 1:
            return a[None]
        t = self.torch.from_numpy(a)
        v = [self.torch.empty_like(t) for _ in range(self.n)]
        inicio = perf_counter_ns()
        self.dist.all_gather(v, t, group=self.grupo)
        self.colectivas += 1
        self.red_ns += perf_counter_ns()-inicio
        self.bytes += a.nbytes*(self.n-1)
        return np.stack([x.numpy() for x in v])

    def acuerdo(self, *datos):
        if self.n > 1:
            h = sha256()
            for dato in datos:
                h.update(dato)
            firmas = self.todos(np.frombuffer(h.digest(), np.uint8).copy())
            if not (firmas == firmas[0]).all():
                raise ValueError("los nodos discrepan en configuración, datos o estado")

    def selecciona(self, ids, cargas):
        if ids != self.ids:
            self.grupo = self.dist.new_group(ids)
            self.ids = ids
            self.n = len(ids)
            if self.yo not in ids:
                return False
            self.yo = ids.index(self.yo)
        self.prepara(sum(cargas))
        self.cargas = cargas
        return True

    def prepara(self, total):
        self.velocidades = np.ones(self.n)
        self.cargas = distribuye(total, self.velocidades)
        self.tiempos = []

    def limites(self):
        inicio = sum(self.cargas[:self.yo])
        return inicio, inicio+self.cargas[self.yo]

    def reune(self, hojas, cargas=None):
        # Cada banda se escribe una vez. No hay sumas cuyo orden dependa del transporte.
        if self.n > 1:
            inicio = 0
            for i, carga in enumerate(cargas or self.cargas):
                banda = hojas[inicio:inicio+carga]
                t = perf_counter_ns()
                self.dist.broadcast(self.torch.from_numpy(banda), src=self.ids[i], group=self.grupo)
                self.red_ns += perf_counter_ns()-t
                if i == self.yo:
                    self.bytes += banda.nbytes*(self.n-1)
                inicio += carga

    def migra(self, anteriores, momentos):
        """Mover únicamente el estado de los grupos que cambian de propietario."""
        de, hasta = self.limites()
        antes = sum(anteriores[:self.yo])
        nuevos = np.empty((hasta-de, *momentos.shape[1:]), momentos.dtype)
        for j, (origen, destino) in enumerate(zip(np.repeat(self.ids, anteriores),
                                                  np.repeat(self.ids, self.cargas), strict=True)):
            yo = self.ids[self.yo]
            t = perf_counter_ns()
            if origen == destino:
                if yo == origen:
                    nuevos[j-de] = momentos[j-antes]
                continue
            if yo == origen:
                fila = momentos[j-antes]
                self.dist.send(self.torch.from_numpy(fila), int(destino))
                self.bytes += fila.nbytes
            elif yo == destino:
                self.dist.recv(self.torch.from_numpy(nuevos[j-de]), int(origen))
            self.red_ns += perf_counter_ns()-t
        return nuevos

    def calibra(self, ns, intervalo):
        if not intervalo or self.n == 1:
            return
        self.tiempos.append(max(1, ns))
        if len(self.tiempos) == intervalo:
            us = np.median(self.tiempos)
            tasas = self.todos(np.array([self.cargas[self.yo]/us]))[:, 0]
            tasas /= tasas.mean()
            self.velocidades = .5*(self.velocidades+tasas)
            self.cargas = distribuye(sum(self.cargas), self.velocidades)
            self.tiempos.clear()
