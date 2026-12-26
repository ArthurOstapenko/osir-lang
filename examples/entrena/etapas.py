"""Pasadas por etapas con una ventana limitada de grafos pendientes."""
from time import perf_counter_ns

import torch
from torch.nn import functional as F


def transfiere(eq, tensor, otro, enviar):
    inicio = perf_counter_ns()
    if enviar:
        eq.dist.send(tensor, otro)
    else:
        eq.dist.recv(tensor, otro)
    eq.red_ns += perf_counter_ns()-inicio
    eq.bytes += tensor.numel()*tensor.element_size()


def ventana(e, eq, lotes, total):
    """Primero adelantar los microlotes. Retropropagar en orden de llegada."""
    pendientes, perdidas, primeros = [], [], []
    for muestras in lotes:
        entradas = [ids+meta[:-1] for ids, meta in muestras]
        entrada = None
        if not e.primera:
            cpu = torch.empty(len(entradas), max(map(len, entradas)), e.config.hidden_size)
            transfiere(eq, cpu, eq.yo-1, False)
            entrada = cpu.to(e.device).requires_grad_(bool(total and e.inicio > e.corte))
        x = e.adelante(entradas, entrada)
        if not e.ultima:
            transfiere(eq, x.detach().cpu().contiguous(), eq.yo+1, True)
            if total and e.fin > e.corte:
                pendientes.append((x, entrada))
        else:
            z = e.logits(x, muestras)
            objetivos = [t for _, meta in muestras for t in meta]
            if objetivos:
                y = torch.tensor(objetivos, device=e.device)
                loss = F.cross_entropy(z, y, reduction="sum")
                perdidas.append(loss.detach())
                if total:
                    pendientes.append((loss/total, entrada))
            else:
                if not torch.isfinite(z).all():
                    raise ValueError("control no finito")
                primeros.extend(z.argmax(dim=1).tolist())
    for salida, entrada in pendientes:
        if e.ultima:
            salida.backward()
        else:
            dy = torch.empty(salida.shape)
            transfiere(eq, dy, eq.yo+1, False)
            salida.backward(dy.to(e.device))
        if entrada is not None and entrada.requires_grad:
            transfiere(eq, entrada.grad.cpu().contiguous(), eq.yo-1, True)
    return sum(p.item() for p in perdidas), primeros
