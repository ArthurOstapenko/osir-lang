"""Transporte de factores LoRA en CPU/Gloo, con un buffer reutilizable por dueño."""
from time import perf_counter_ns

import torch


def propietarios(param, n, equilibrar):
    if not equilibrar:
        return {k: i % n for i, k in enumerate(param)}
    cargas, reparto = [0]*n, {}
    for k in sorted(param, key=lambda k: -param[k].numel()):
        i = min(range(n), key=cargas.__getitem__)
        cargas[i] += param[k].numel()
        reparto[k] = i
    return reparto


class Intercambio:
    def __init__(self, eq, param, dueno, agrupar):
        self.eq, self.param, self.dueno = eq, param, dueno
        self.paquetes = []
        if eq.n > 1 and agrupar:
            for i in range(eq.n):
                claves = [k for k in param if dueno[k] == i]
                if not claves:
                    continue
                longitudes = [param[k].numel() for k in claves]
                buf = torch.empty(sum(longitudes), device="cpu", dtype=torch.float32)
                vistas = {k: t.view(param[k].shape) for k, t in zip(claves, buf.split(longitudes))}
                self.paquetes.append((i, buf, vistas))

    def comunica(self, operacion, t, i):
        eq = self.eq
        inicio = perf_counter_ns()
        operacion(t, i)
        eq.colectivas += 1
        eq.red_ns += perf_counter_ns()-inicio
        eq.bytes += t.numel()*t.element_size()

    def gradientes(self):
        eq = self.eq
        if eq.n == 1:
            return {}
        reducidos = {}
        if self.paquetes:
            for i, buf, vistas in self.paquetes:
                for k, v in vistas.items():
                    g = self.param[k].grad
                    if g is None:
                        v.zero_()
                    else:
                        v.copy_(g)
                self.comunica(eq.dist.reduce, buf, i)
                if i == eq.yo:
                    reducidos.update(vistas)
        else:
            for k, p in self.param.items():
                g = torch.zeros(p.shape) if p.grad is None else p.grad.cpu().contiguous()
                self.comunica(eq.dist.reduce, g, self.dueno[k])
                if self.dueno[k] == eq.yo:
                    reducidos[k] = g
        for k, g in reducidos.items():
            p = self.param[k]
            p.grad = g.to(p.device)
        return reducidos

    def publica(self):
        eq = self.eq
        if eq.n == 1:
            return
        if self.paquetes:
            for i, buf, vistas in self.paquetes:
                if i == eq.yo:
                    for k, v in vistas.items():
                        v.copy_(self.param[k])
                self.comunica(eq.dist.broadcast, buf, i)
                if i != eq.yo:
                    for k, v in vistas.items():
                        self.param[k].copy_(v)
        else:
            for k, p in self.param.items():
                v = p.detach().cpu()
                self.comunica(eq.dist.broadcast, v, self.dueno[k])
                p.copy_(v)
