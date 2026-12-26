"""Lotes globales, paso por etapas y AdamW con un dueño por factor."""
import json
import math
from time import perf_counter

import numpy as np
import torch

from etapas import transfiere, ventana
from factores import Intercambio, propietarios
from fragmentos import Archivo, firma, guardar
from lotes import Plan
from proteccion import pico_mib
from sesion import atomico, serializa


def mapas(eq, dato):
    """Metadatos de longitud variable sin deserializar objetos Python remotos."""
    buf = serializa(dato)
    largos = eq.todos(np.array([len(buf)], np.int64)).flatten()
    filas = eq.todos(np.frombuffer(buf.ljust(int(max(largos))), np.uint8).copy())
    return [json.loads(v[:n].tobytes()) for n, v in zip(largos, filas)]


class Ajuste:
    def __init__(self, a, eq, etapa, datos, config, tasa, semilla, guardia=None):
        self.a, self.eq, self.etapa, self.datos = a, eq, etapa, datos
        self.config = dict(config, tasa=tasa, semilla=semilla)
        self.guardia = guardia
        self.inicio = perf_counter()
        self.paso = self.elegido = 0
        self.minimo = None
        self.mejor = {}
        etapa.reinicia(semilla)
        self.param = etapa.factores
        if a.por_capas:
            formas = mapas(eq, {k: list(p.shape) for k, p in self.param.items()})
            self.dueno = {k: i for i, d in enumerate(formas) for k in d}
        else:
            self.dueno = propietarios(self.param, eq.n, a.equilibrar)
            self.intercambio = Intercambio(eq, self.param, self.dueno, a.agrupar_factores)
        self.plan = Plan(a, eq, etapa)
        self.propios = {k: p for k, p in self.param.items() if self.dueno[k] == eq.yo}
        self.adam = (torch.optim.AdamW(self.propios.values(), lr=tasa, weight_decay=a.adamw,
                                      foreach=False) if self.propios else None)
        self.controles = None
        if "controles" in datos:
            self.controles = self.evalua("controles")[1]
        if a.recuperar:
            existe = a.checkpoint.exists()
            eq.acuerdo(firma(a.checkpoint) if existe else b"")
            if existe:
                self.reanuda()
        eq.acuerdo(serializa([self.config, self.paso, self.minimo, self.elegido]))

    def lotes(self, corpus, indices, entrenar=False):
        for grupo in self.plan.grupos(corpus, indices, entrenar):
            yield list(corpus.carga(grupo))

    def suma(self, *valores):
        return self.eq.todos(np.array(valores, np.float64)).sum(axis=0)

    @torch.no_grad()
    def evalua(self, nombre):
        corpus = self.datos[nombre]
        perdida = n = 0
        primeros = []
        for muestras in self.lotes(corpus, range(len(corpus.indice))):
            valor, pred = ventana(self.etapa, self.eq, [muestras], 0)
            perdida += valor
            primeros.extend(pred)
            if self.etapa.ultima:
                n += sum(len(meta) for _, meta in muestras)
        valor, tokens = self.suma(perdida, n)
        if not math.isfinite(valor):
            raise ValueError("evaluación no finita")
        return float(valor/max(1, tokens)), primeros

    @torch.no_grad()
    def actualiza(self):
        eq = self.eq
        reducidos = {} if self.a.por_capas else self.intercambio.gradientes()
        gradientes = (reducidos[k] if k in reducidos else p.grad.detach().cpu()
                      for k, p in self.propios.items())
        cuadrados = sum(g.double().square().sum().item() for g in gradientes)
        norma = math.sqrt(self.suma(cuadrados)[0])
        if not math.isfinite(norma):
            raise ValueError("gradiente no finito")
        if self.adam:
            if self.a.clip and norma > self.a.clip:
                for p in self.propios.values():
                    p.grad.mul_(self.a.clip/norma)
            self.adam.step()
            finitos = [torch.isfinite(x).all() for p in self.propios.values()
                       for x in (p, self.adam.state[p]["exp_avg"], self.adam.state[p]["exp_avg_sq"])]
            if not torch.stack(finitos).all() or not all(
                    torch.isfinite(self.adam.state[p]["step"]) for p in self.propios.values()):
                raise ValueError("estado no finito")
        if not self.a.por_capas:
            self.intercambio.publica()
        return norma

    def retropropaga(self, lotes, total):
        n = self.a.en_vuelo
        return sum(ventana(self.etapa, self.eq, lotes[i:i+n], total)[0]
                   for i in range(0, len(lotes), n))

    def paso_global(self):
        a, corpus = self.a, self.datos["ajuste"]
        indices = corpus.muestra(self.paso, a.microlote*a.acumular, self.config["semilla"])
        t = perf_counter()
        aciertos = self.etapa.aciertos
        lotes = list(self.lotes(corpus, indices, True))
        lectura = perf_counter()-t
        locales = sum(len(meta) for lote in lotes for _, meta in lote) if self.etapa.ultima else 0
        total = int(self.suma(locales)[0])
        for p in self.param.values():
            p.grad = None
        t = perf_counter()
        perdida = self.retropropaga(lotes, total)
        calculo = perf_counter()-t
        valor = float(self.suma(perdida)[0]/total)
        if not math.isfinite(valor):
            raise ValueError("pérdida no finita")
        t = perf_counter()
        norma = self.actualiza()
        if a.telemetria:
            largos = [[len(x)+len(y)-1 for x, y in lote] for lote in lotes]
            self.metricas = dict(lectura_ms=lectura*1000, pasada_ms=calculo*1000,
                                 colectivas_paso=self.eq.colectivas,
                                 actualiza_ms=(perf_counter()-t)*1000, microlotes=len(lotes),
                                 objetivos_locales=locales, utiles=sum(map(sum, largos)),
                                 posiciones=sum(len(v)*max(v) for v in largos),
                                 aciertos=self.etapa.aciertos-aciertos)
        self.paso += 1
        return dict(paso=self.paso, objetivos=total, perdida=valor, norma=norma)

    def ejecuta(self):
        a = self.a
        while self.paso < a.hasta:
            if self.guardia:
                self.guardia.espera(self.eq, self)
            self.eq.bytes = self.eq.red_ns = self.eq.colectivas = 0
            inicio = perf_counter()
            fila = self.paso_global()
            fila["paso_ms"] = (perf_counter()-inicio)*1000
            inicio_eval = perf_counter()
            if self.paso % a.evaluar_cada == 0 or self.paso == a.pasos:
                valor, _ = self.evalua("validacion")
                cambios = 0
                if self.controles is not None:
                    _, pred = self.evalua("controles")
                    cambios = int(self.suma(sum(i != j for i, j in zip(self.controles, pred, strict=True)))[0])
                if cambios == 0 and (self.minimo is None or valor < self.minimo):
                    self.minimo, self.elegido = valor, self.paso
                    self.mejor = {k: p.detach().cpu().clone() for k, p in self.propios.items()}
                fila.update(validacion=valor, cambios=cambios, elegido=self.elegido)
            inicio_guardado = perf_counter()
            if a.checkpoint and (self.paso % a.guardar_cada == 0 or self.paso == a.hasta):
                self.guarda()
            if a.telemetria:
                fin = perf_counter()
                self.metricas.update(puesto=self.eq.yo, paso_ms=fila["paso_ms"],
                                     evaluacion_ms=(inicio_guardado-inicio_eval)*1000,
                                     guardado_ms=(fin-inicio_guardado)*1000,
                                     total_ms=(fin-inicio)*1000, red_ms=self.eq.red_ns/1e6,
                                     bytes_logicos=self.eq.bytes, pico_rss_mib=pico_mib(),
                                     espera_s=self.guardia.duracion if self.guardia else 0.)
                device = self.etapa.device
                if device.type == "cuda":
                    self.metricas["pico_cuda_mib"] = torch.cuda.max_memory_allocated(device)/2**20
                if device.type == "mps":
                    self.metricas["mps_mib"] = torch.mps.current_allocated_memory()/2**20
                puestos = mapas(self.eq, self.metricas)
                fila.update(puestos=puestos, tiempo_s=fin-self.inicio,
                            objetivos_s=fila["objetivos"]*1000/max(v["total_ms"] for v in puestos))
            if not self.eq.yo:
                print(json.dumps(dict(**fila, tasa=self.config["tasa"], semilla=self.config["semilla"])), flush=True)
        if a.hasta < a.pasos or self.minimo is None:
            return None
        return self.reune(self.mejor)

    def reune(self, local):
        """Cada factor viaja una vez a cero. No se envían los pesos congelados."""
        eq = self.eq
        resultado = {k: v.detach().cpu().clone() for k, v in local.items()} if not eq.yo else {}
        if eq.n > 1:
            for i, formas in enumerate(mapas(eq, {k: list(v.shape) for k, v in local.items()})):
                if not i:
                    continue
                for k, forma in formas.items():
                    if eq.yo == i:
                        transfiere(eq, local[k].detach().cpu().contiguous(), 0, True)
                    elif not eq.yo:
                        resultado[k] = torch.empty(forma)
                        transfiere(eq, resultado[k], i, False)
        return resultado

    def guarda(self):
        datos = dict(config=self.config, paso=self.paso, elegido=self.elegido, minimo=self.minimo)
        if self.plan.activo:
            datos["reparto"] = self.plan.estado()
        meta = serializa(datos)
        self.eq.acuerdo(meta)
        local = {}
        for k, p in self.propios.items():
            local[k] = p
            for nombre in ("exp_avg", "exp_avg_sq"):
                local[nombre+k] = self.adam.state[p][nombre]
            if self.elegido:
                local["mejor"+k] = self.mejor[k]
        if self.a.fragmentar:
            guardar(self.eq, self.a.checkpoint, meta, local)
        else:
            estado = self.reune(local)
        if not self.a.fragmentar and not self.eq.yo:
            atomico(self.a.checkpoint, lambda f: np.savez(f, meta=meta, **estado))
        if self.eq.n > 1:
            self.eq.dist.barrier()

    @torch.no_grad()
    def reanuda(self):
        with Archivo(self.a.checkpoint, self.eq) as f:
            meta = f.meta
            self.plan.restaura(meta.get("reparto", {}))
            self.paso, self.elegido, self.minimo = meta["paso"], meta["elegido"], meta["minimo"]
            if (self.config != meta["config"] or type(self.paso) != int or type(self.elegido) != int
                    or not 1 <= self.paso <= self.a.hasta or not 0 <= self.elegido <= self.paso
                    or bool(self.elegido) != (self.minimo is not None)
                    or self.minimo is not None and not math.isfinite(self.minimo)):
                raise ValueError("checkpoint incompatible")
            prefijos = ["", "exp_avg", "exp_avg_sq"] + (["mejor"] if self.elegido else [])
            if set(f.archivos) != {pref+k for k in self.dueno for pref in prefijos}:
                raise ValueError("factores incompletos en el checkpoint")
            for k, p in self.param.items():
                def lee(nombre):
                    x = f[nombre+k]
                    if (x.shape != tuple(p.shape) or x.dtype != np.float32 or not np.isfinite(x).all()
                            or nombre == "exp_avg_sq" and (x < 0).any()):
                        raise ValueError("estado de Adam o factor inválido")
                    return torch.from_numpy(x)
                p.copy_(lee(""))
                if k in self.propios:
                    self.adam.state[p] = dict(step=torch.tensor(float(self.paso)),
                                              exp_avg=lee("exp_avg").to(p.device),
                                              exp_avg_sq=lee("exp_avg_sq").to(p.device))
                    if self.elegido:
                        self.mejor[k] = lee("mejor")
