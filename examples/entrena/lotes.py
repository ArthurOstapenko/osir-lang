"""Planificar un paso sin modificar sus ejemplos ni el divisor del gradiente."""
import math
from statistics import median
from time import perf_counter

import numpy as np


def cortes(total, capacidades):
    if not capacidades or len(capacidades) > total or not all(0 < c < math.inf for c in capacidades):
        raise ValueError("capacidades o número de etapas inválidos")
    bordes = [0]
    for i in range(1, len(capacidades)):
        objetivo = round(total*sum(capacidades[:i])/sum(capacidades))
        bordes.append(min(total-len(capacidades)+i, max(bordes[-1]+1, objetivo)))
    return bordes+[total]


def reparte(indices, largos, maximo, velocidades, tokens=0, limites=None, agrupar=True, atencion=0):
    """Coste por dispositivo en segundos por posición y por elemento de atención."""
    n = len(velocidades)
    bandas, costes = [[] for _ in range(n)], [0.]*n
    orden = sorted(indices, key=largos.__getitem__, reverse=True) if agrupar else list(indices)
    j = 0
    while j < len(orden):
        opciones = []
        for i, (lineal, cuadratico) in enumerate(velocidades):
            largo, b = 0, 0
            for k in orden[j:j+maximo]:
                t = max(largo, largos[k])
                if tokens and b and (b+1)*t > tokens:
                    break
                if atencion and (b+1)*t*t > atencion:
                    break
                if limites and (b+1)*t > limites[i]:
                    break
                largo, b = t, b+1
            if b:
                unidad = largo*(lineal+largo*cuadratico)
                opciones.append((costes[i]+b*unidad, i, b))
        if not opciones:
            raise ValueError("ningún puesto admite la secuencia completa con los límites de posiciones y atención")
        fin, i, b = min(opciones)
        costes[i] = fin
        bandas[i].append(orden[j:j+b])
        j += b
    return bandas


def calibra(etapa, eq, limite):
    """Medir dos longitudes, sin conservar activaciones ni modificar el optimizador."""
    import torch

    largo = min(64, etapa.config.max_position_embeddings, limite or 64)
    corto = max(1, largo//4)
    tasas = []
    with torch.no_grad():
        for t in (corto, largo):
            muestras = [[0]*t]
            tiempos = []
            for _ in range(4):
                inicio = perf_counter()
                x = etapa.adelante(muestras, guardar=False)
                etapa.logits(x, [(muestras[0], [0])])[0, 0].item()
                tiempos.append((perf_counter()-inicio)/t)
            tasas.append(median(tiempos[1:]))
    q = max(0., (tasas[1]-tasas[0])/max(1, largo-corto))
    return eq.todos(np.array([max(tasas[0]*.1, tasas[0]-q*corto), q])).tolist()


class Plan:
    def __init__(self, a, eq, etapa):
        self.a, self.eq = a, eq
        self.atencion = a.atencion_mib*2**20//(4*etapa.config.num_attention_heads)
        self.activo = bool(self.atencion or a.agrupar or a.tokens or a.capacidades or a.calibrar or a.limites)
        n = 1 if a.por_capas else eq.n
        self.limites = [min(a.limites)] if a.por_capas and a.limites else a.limites
        self.costes = [(1., 0.)]*n
        if a.calibrar:
            limite = min(a.limites) if a.limites else a.tokens
            if self.atencion:
                limite = min(limite or 64, math.isqrt(self.atencion))
            self.costes = calibra(etapa, eq, limite)
        elif a.capacidades and not a.por_capas:
            self.costes = [(1./v, 0.) for v in a.capacidades]

    def estado(self):
        return dict(puestos=self.eq.n, por_capas=self.a.por_capas, limites=self.a.limites,
                    capacidades=self.a.capacidades, costes=self.costes)

    def restaura(self, anterior):
        # Con otra topología se aplica la nueva calibración. Con la misma,
        # elegir los mismos microlotes aunque el equipo tenga hoy otra carga.
        if (anterior.get("puestos") != self.eq.n or anterior["por_capas"] != self.a.por_capas):
            return
        if anterior["limites"] != self.a.limites or anterior["capacidades"] != self.a.capacidades:
            raise ValueError("el reparto es incompatible con el checkpoint")
        if self.a.calibrar:
            costes = np.asarray(anterior["costes"], dtype=np.float64)
            if (costes.shape != (self.eq.n, 2) or not np.isfinite(costes).all()
                    or (costes[:, 0] <= 0).any() or (costes[:, 1] < 0).any()):
                raise ValueError("calibración guardada inválida")
            self.costes = costes.tolist()

    def grupos(self, corpus, indices, entrenar):
        a, eq = self.a, self.eq
        if entrenar and self.activo:
            s = reparte(indices, corpus.longitudes, a.microlote, self.costes,
                        a.tokens, self.limites, a.agrupar or a.calibrar, self.atencion)
            yield from s[0 if a.por_capas else eq.yo]
            return
        # Reparto fijo y acotado también al medir controles. La asignación no
        # depende de la calibración, y un puesto pequeño puede recibir cero filas.
        if not entrenar and (a.tokens or self.limites or self.atencion):
            n = 1 if a.por_capas else eq.n
            tam = n*a.microlote
            for i in range(0, len(indices), tam):
                s = reparte(indices[i:i+tam], corpus.longitudes, a.microlote, [(1., 0.)]*n,
                            a.tokens, self.limites, False, self.atencion)
                yield from s[0 if a.por_capas else eq.yo]
            return
        if not a.por_capas:
            indices = indices[eq.yo::eq.n]
        for i in range(0, len(indices), a.microlote):
            yield indices[i:i+a.microlote]
