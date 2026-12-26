"""Entrenar adaptadores internos sobre un modelo local Safetensors con torchrun."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from ajuste import Ajuste, mapas
from capas import Etapa
from datos import Corpus
from reparto import Equipo
from proteccion import opciones_proteccion, protegido, valida_proteccion
from sesion import serializa


def opciones(argv=None, colaborador=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modelo", type=Path)
    p.add_argument("ajuste", type=Path)
    p.add_argument("--validacion", required=not colaborador, type=Path)
    p.add_argument("--prueba", type=Path)
    p.add_argument("--controles", type=Path)
    p.add_argument("--salida", type=Path, required=not colaborador, help="directorio nuevo para el adaptador PEFT")
    p.add_argument("--capas", nargs="+", type=int, required=True)
    p.add_argument("--proyecciones", nargs="+", default=["q_proj", "v_proj", "down_proj"],
                   choices=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--rango", type=int, default=4)
    p.add_argument("--atencion-mib", type=int, default=0, help="límite por matriz densa de atención")
    p.add_argument("--cache-mib", type=int, default=64)
    p.add_argument("--dispositivos", default="cpu", help="cpu,mps,cuda:0 por puesto global")
    p.add_argument("--por-capas", action="store_true")
    p.add_argument("--hilos", type=int, default=2)
    p.add_argument("--pasos", type=int, required=True)
    p.add_argument("--hasta", type=int)
    p.add_argument("--microlote", type=int, default=1)
    p.add_argument("--acumular", type=int, default=4)
    p.add_argument("--tasa", type=float, nargs="+", default=[.0003])
    p.add_argument("--semilla", type=int, nargs="+", default=[1])
    p.add_argument("--adamw", type=float, default=.01)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--evaluar-cada", type=int, default=1)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--guardar-cada", type=int, default=10)
    p.add_argument("--recuperar", action="store_true")
    p.add_argument("--agrupar", action="store_true", help="ordenar por longitud dentro del paso")
    p.add_argument("--tokens", type=int, default=0, help="objetivo de posiciones por microlote")
    p.add_argument("--limites", type=int, nargs="+", help="máximo estricto de posiciones por puesto")
    p.add_argument("--capacidades", type=float, nargs="+", help="velocidades relativas por puesto")
    p.add_argument("--calibrar", action="store_true", help="medir coste por forma antes de repartir")
    p.add_argument("--agrupar-factores", action="store_true")
    p.add_argument("--equilibrar", action="store_true", help="repartir Adam por número de parámetros")
    p.add_argument("--cache-individual", action="store_true")
    p.add_argument("--sdpa", action="store_true")
    p.add_argument("--recomputar", action="store_true")
    p.add_argument("--en-vuelo", type=int, default=1, help="ventana de microlotes por etapas")
    p.add_argument("--fragmentar", action="store_true", help="checkpoint por propietario")
    p.set_defaults(qlora=False)
    p.add_argument("--modelo-compartido", action="store_true", help="verificar pesos comunes por fragmentos")
    p.add_argument("--telemetria", action="store_true")
    opciones_proteccion(p)
    a = p.parse_args(argv)
    valida_proteccion(p, a)
    if a.atencion_mib < 0 or a.tokens < 0 or a.en_vuelo < 1 or any(n <= 0 for n in a.limites or []):
        p.error("límites de posiciones o de microlotes inválidos")
    if a.capacidades and not all(0 < x < math.inf for x in a.capacidades):
        p.error("capacidades inválidas")
    if a.calibrar and (a.capacidades or a.por_capas):
        p.error("--calibrar estima el reparto por datos sin capacidades explícitas")
    if a.en_vuelo > 1 and not a.por_capas:
        p.error("--en-vuelo necesita --por-capas")
    if a.por_capas and (a.agrupar_factores or a.equilibrar):
        p.error("en etapas los factores ya pertenecen a la capa local")
    if a.fragmentar and not a.checkpoint:
        p.error("--fragmentar requiere --checkpoint")
    if a.cache_individual and not a.cache_mib:
        p.error("--cache-individual necesita caché")
    if a.hasta is None:
        a.hasta = a.pasos
    if not (1 <= a.hasta <= a.pasos and 1 <= a.rango <= 256 and 0 <= a.cache_mib
            and min(a.microlote, a.acumular, a.hilos, a.evaluar_cada, a.guardar_cada) > 0
            and all(0 < t <= 1 for t in a.tasa) and 0 <= a.adamw < 1 and 0 <= a.clip < math.inf):
        p.error("parámetros de entrenamiento inválidos")
    if len(set(a.capas)) != len(a.capas) or len(set(a.proyecciones)) != len(a.proyecciones):
        p.error("capas o proyecciones repetidas")
    a.ensayos = list(itertools.product(a.tasa, a.semilla))
    if len(a.ensayos) > 1 and (a.capacidades or a.limites):
        p.error("la búsqueda ejecuta cada ensayo en un puesto sin reparto de lotes")
    if len(a.ensayos) > 1 and (a.por_capas or a.checkpoint):
        p.error("la búsqueda reparte ensayos independientes sin --por-capas ni --checkpoint")
    if (a.hasta < a.pasos or a.recuperar) and not a.checkpoint:
        p.error("la pausa y la recuperación requieren --checkpoint")
    entradas = [x.resolve() for x in (a.ajuste, a.validacion, a.prueba, a.controles) if x]
    if len(set(entradas)) != len(entradas):
        p.error("usa conjuntos separados")
    if colaborador and any((a.checkpoint, a.salida, a.validacion, a.controles, a.prueba)):
        p.error("el colaborador solo necesita el modelo y los datos de ajuste")
    if a.salida and (a.salida.exists() or a.checkpoint and a.salida.resolve() == a.checkpoint.resolve()):
        p.error("elige una carpeta de salida nueva y distinta del checkpoint")
    for ruta in (a.salida, a.checkpoint):
        if ruta and (ruta.resolve() in entradas or ruta.resolve().is_relative_to(a.modelo.resolve())):
            p.error("guarda los resultados fuera del modelo y los datos")
    return a


def exporta(a, factores, informe):
    config = dict(base_model_name_or_path=str(a.modelo.resolve()), peft_type="LORA",
                  task_type="CAUSAL_LM", inference_mode=True, r=a.rango, lora_alpha=a.rango,
                  bias="none", lora_dropout=0., target_modules=a.proyecciones,
                  layers_to_transform=a.capas, layers_pattern="layers")
    a.salida.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=a.salida.parent) as d:
        save_file(factores, Path(d)/"adapter_model.safetensors", metadata={"format": "pt"})
        for nombre, obj in (("adapter_config", config), ("entrenamiento", informe)):
            (Path(d)/(nombre+".json")).write_bytes(serializa(obj))
        os.rename(d, a.salida)
    print(serializa(informe).decode(), flush=True)


@torch.no_grad()
def selecciona(s):
    for k, p in s.param.items():
        v = s.mejor[k] if k in s.propios else torch.empty(p.shape)
        if not s.a.por_capas and s.eq.n > 1:
            s.eq.dist.broadcast(v, s.dueno[k])
        p.copy_(v)


def entrena(a, eq):
    torch.set_num_threads(a.hilos)
    for lista in (a.capacidades, a.limites):
        if lista and len(lista) != eq.n:
            raise ValueError("indica un valor de capacidad o límite por puesto")
    eq.acuerdo(serializa([a.atencion_mib, a.modelo_compartido, a.telemetria, a.agrupar_factores, a.equilibrar,
                          a.fragmentar, a.en_vuelo, a.capacidades, a.limites, a.calibrar]))
    return protegido(a, eq, lambda guardia: entrenamiento(a, eq, guardia))


def entrenamiento(a, eq, guardia, clase=Ajuste):
    inicio = perf_counter()
    dispositivos = a.dispositivos.split(",")
    if len(dispositivos) not in (1, eq.n):
        raise ValueError("usa un dispositivo común o uno por puesto")
    dispositivo = dispositivos[eq.yo % len(dispositivos)]
    if dispositivo == "cuda":
        dispositivo += ":"+os.getenv("LOCAL_RANK", "0")
    if torch.device(dispositivo).type not in ("cpu", "cuda", "mps"):
        raise ValueError("elige cpu, cuda o mps")
    e = Etapa(a, eq.yo if a.por_capas else 0, eq.n if a.por_capas else 1, dispositivo, eq)
    tokenizer = Tokenizer.from_file(str(a.modelo/"tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    vistos, datos = {}, {}
    # Solo se indexan los prefijos reservados. El ajuste se comprueba en una pasada.
    for nombre in ("validacion", "controles", "prueba", "ajuste"):
        ruta = getattr(a, nombre)
        if ruta:
            datos[nombre] = Corpus(ruta, tokenizer, e.config.max_position_embeddings, vistos,
                                    nombre == "controles", registrar=nombre != "ajuste")
    del vistos
    config = dict(formato="OSIR-CAPAS/1", modelo=e.huella, datos={k: v.huella for k, v in datos.items()},
                  **{k: getattr(a, k) for k in ("capas", "proyecciones", "rango", "qlora", "adamw",
                                               "clip", "microlote", "acumular", "evaluar_cada", "pasos")})
    for k in ("agrupar", "tokens", "atencion_mib", "cache_individual", "sdpa", "recomputar", "calibrar", "equilibrar"):
        if getattr(a, k):
            config[k] = getattr(a, k)
    eq.acuerdo(serializa([config, a.ensayos, a.por_capas, a.hasta, bool(a.checkpoint),
                          a.recuperar, a.guardar_cada]))
    busca = len(a.ensayos) > 1
    grupo = Equipo(individual=True) if busca else eq
    mejor, candidatos = None, []
    for i, (tasa, semilla) in enumerate(a.ensayos):
        if busca and i % eq.n != eq.yo:
            continue
        s = clase(a, grupo, e, datos, config, tasa, semilla, guardia)
        if a.telemetria:
            preparacion = mapas(grupo, dict(puesto=eq.yo, dispositivo=str(e.device),
                                 capas=[e.inicio, e.fin], parametros_adam=sum(p.numel() for p in s.propios.values()),
                                 preparacion_s=perf_counter()-inicio))
            if not grupo.yo:
                print(json.dumps(dict(preparacion=preparacion, costes=s.plan.costes)), flush=True)
        factores = s.ejecuta()
        if a.hasta < a.pasos:
            return
        if s.minimo is not None:
            candidatos.append((s.minimo, i))
            if mejor is None or candidatos[-1] < mejor[0]:
                mejor = candidatos[-1], s, factores
    if busca:
        candidatos = [tuple(x) for fila in mapas(eq, candidatos) for x in fila]
    if not candidatos:
        raise ValueError("ningún adaptador conserva los controles")
    ganador = min(candidatos)
    if mejor is None or mejor[0] != ganador:
        return
    _, s, factores = mejor
    selecciona(s)
    informe = dict(config=s.config, paso=s.elegido, validacion=s.minimo,
                   ensayos=[dict(tasa=a.ensayos[i][0], semilla=a.ensayos[i][1], validacion=v)
                            for v, i in sorted(candidatos)])
    if "prueba" in datos:
        informe["prueba"] = s.evalua("prueba")[0]
    if a.telemetria:
        informe["tiempo_s"] = perf_counter()-inicio
    if not grupo.yo:
        exporta(a, factores, informe)


if __name__ == "__main__":
    args = opciones()
    equipo = Equipo()
    try:
        entrena(args, equipo)
    finally:
        equipo.cierra()
