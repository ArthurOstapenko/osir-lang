"""Planificar intervalos contiguos por tiempo y contrastar aportes sin cambiar Adam."""
import math
from time import monotonic


def coste(lote):
    return len(lote)*max(len(x)+len(y)-1 for x, y in lote)


def bandas(red, pares, lotes, inicio, fin):
    if not getattr(red.a, "adaptar", False):
        return [inicio+(fin-inicio)*i//(len(pares)+1) for i in range(len(pares)+2)]
    # Mantener una muestra por participante. Usar segundos por posición con relleno.
    tasas = getattr(red, "tasas", {})
    base = tasas.get(None, 1.)
    pesos = [1.] + [min(8., max(.125, base/tasas.get(k, base))) for k, _ in pares]
    acumulado = [0]
    for i in range(inicio, fin):
        acumulado.append(acumulado[-1]+coste(lotes[i]))
    bordes = [inicio]
    for i in range(1, len(pesos)):
        meta = acumulado[-1]*sum(pesos[:i])/sum(pesos)
        opciones = range(bordes[-1]+1, fin-(len(pesos)-i)+1)
        bordes.append(min(opciones, key=lambda j: abs(acumulado[j-inicio]-meta)))
    return bordes+[fin]


def mide(red, clave, comienzo, lotes):
    if not getattr(red.a, "adaptar", False):
        return
    if not hasattr(red, "tasas"):
        red.tasas = {}
    t = max(1e-8, monotonic()-comienzo)/sum(map(coste, lotes))
    red.tasas[clave] = .7*red.tasas.get(clave, t)+.3*t


def contrasta(e, local, de, hasta, valor, gradiente):
    import numpy as np
    # Aislar el gradiente de referencia. El resultado que se acumula es siempre el local.
    anteriores = [p.grad for p in e.factores.values()]
    for p in e.factores.values():
        p.grad = None
    referencia = local(de, hasta)
    valido = math.isclose(valor, referencia, rel_tol=2e-5, abs_tol=2e-6)
    i = 0
    for p, anterior in zip(e.factores.values(), anteriores):
        j = i+p.numel()
        valido &= np.allclose(p.grad.detach().cpu().numpy().reshape(-1), gradiente[i:j],
                              atol=2e-6, rtol=2e-5)
        anterior.add_(p.grad)
        p.grad = anterior
        i = j
    return referencia, valido


def seleccion(red, pares, lotes, inicio, fin, paso):
    """Compara el nodo local con prefijos rápidos. Conserva el orden y el divisor."""
    if not getattr(red.a,"adaptar",False) or not pares:
        return pares, bandas(red,pares,lotes,inicio,fin)
    tasas = getattr(red,"tasas",{})
    base = tasas.get(None)
    if base is None or any(k not in tasas for k,_ in pares) or paso % 32 == 31:
        muestra = pares[:fin-inicio-1]
        return muestra, bandas(red,muestra,lotes,inicio,fin)
    from bisect import bisect_left
    acumulado = [0]
    for lote in lotes[inicio:fin]:
        acumulado.append(acumulado[-1]+coste(lote))
    menor = min(b-a for a,b in zip(acumulado,acumulado[1:]))
    mejor = base*acumulado[-1]
    elegidos, cortes = [], [inicio,fin]
    orden = sorted(pares,key=lambda p:tasas[p[0]])[:fin-inicio-1]
    velocidades = [1/base]
    for n,(clave,_) in enumerate(orden,1):
        # La medida remota incluye ida, cálculo y vuelta de cada banda.
        if tasas[clave]*menor >= mejor:
            break
        velocidades.append(1/tasas[clave])
        unidad = acumulado[-1]/sum(velocidades)
        objetivo = 0.
        bordes = [0]
        for j,v in enumerate(velocidades[:-1]):
            objetivo += unidad*v
            lo,hi = bordes[-1]+1,fin-inicio-n+j
            k = min(hi,bisect_left(acumulado,objetivo,lo,hi))
            if k>lo and objetivo-acumulado[k-1] < acumulado[k]-objetivo:
                k -= 1
            bordes.append(k)
        bordes.append(fin-inicio)
        previsto = max((acumulado[b]-acumulado[a])/v for a,b,v in zip(bordes,bordes[1:],velocidades))
        if previsto < mejor:
            mejor,elegidos,cortes = previsto,orden[:n],[inicio+i for i in bordes]
    return elegidos,cortes


def agrupa(lotes,limite):
    """Fusiona ejemplos consecutivos de longitud similar hasta el presupuesto de posiciones."""
    bloque = []
    largo = 0
    for lote in lotes:
        nuevo = max(len(x)+len(y)-1 for x,y in lote)
        if bloque and (max(nuevo,largo)*(len(bloque)+len(lote))>limite
                       or max(largo,nuevo)>1.25*min(largo,nuevo)):
            yield bloque
            bloque,largo = [],0
        bloque.extend(lote)
        largo = max(largo,nuevo)
    if bloque:
        yield bloque


def pasos_locales(e,eq,lotes,total,h,tasa):
    """SGD local experimental. El Adam global consume gradientes ponderados por tokens."""
    import torch
    from etapas import ventana
    parametros = list(e.factores.values())
    original = [p.detach().clone() for p in parametros]
    suma = [p.grad for p in parametros]
    perdida = 0.
    try:
        for i,lote in enumerate(lotes):
            for p in parametros:
                p.grad = None
            n = sum(len(y) for _,y in lote)
            perdida += ventana(e,eq,[lote],n)[0]
            with torch.no_grad():
                for j,p in enumerate(parametros):
                    if suma[j] is None:
                        suma[j] = torch.zeros_like(p)
                    suma[j].add_(p.grad,alpha=n/total)
                    if (i+1)%h:
                        p.add_(p.grad,alpha=-tasa)
                    else:
                        p.copy_(original[j])
    finally:
        with torch.no_grad():
            for p,v,g in zip(parametros,original,suma):
                p.copy_(v)
                p.grad = g
    return perdida
