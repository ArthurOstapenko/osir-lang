"""Intervenciones opcionales de CPU. Instalar antes del primer token, sobre un modelo nuevo."""
import numpy as np


def _valida_mlp(capa, gate, up, down, router, dim):
    gate = np.asarray(gate, np.float32)
    up = np.asarray(up, np.float32)
    down = np.asarray(down, np.float32)
    router = np.asarray(router, np.float32) if router is not None else None
    if isinstance(capa, np.integer):
        capa = int(capa)
    if type(capa) is not int or capa < 0:
        raise ValueError("capa debe ser un entero no negativo")
    if (gate.ndim != 2 or not gate.size or gate.shape[1] != dim or up.shape != gate.shape
            or down.shape != gate.T.shape or not all(np.isfinite(a).all() for a in (gate, up, down))):
        raise ValueError(f"se esperan gate y up [r,{dim}], down [{dim},r] finitas")
    if router is not None and (router.shape != (dim,) or not np.isfinite(router).all()):
        raise ValueError(f"router debe ser un vector finito de longitud {dim}")
    return capa, gate, up, down, router


def carga_mlp(path, dim):
    """Bloque SwiGLU de ancho libre, con vector de enrutamiento opcional (ruta .npz o tupla)."""
    if isinstance(path, (tuple, list)):
        if len(path) == 4:
            capa, gate, up, down = path
            router = None
        elif len(path) == 5:
            capa, gate, up, down, router = path
        else:
            raise ValueError("se espera tupla (capa, gate, up, down[, router])")
        return _valida_mlp(capa, gate, up, down, router, dim)
    with np.load(path, allow_pickle=False) as z:
        capa = z["capa"].item()
        gate, up, down = (np.asarray(z[k], np.float32) for k in ("gate", "up", "down"))
        router = np.asarray(z["router"], np.float32) if "router" in z else None
    return _valida_mlp(capa, gate, up, down, router, dim)


def amplia(m, path):
    """Añade canales a una sola MLP Q4B (ruta .npz o tupla (capa, gate, up, down))."""
    from cuantiza import Q4B, quantize_q4b, q4b_cero_u8

    i, gate, up, down, router = carga_mlp(path, m.dim)
    if router is not None or len(gate) % 64 or i >= len(m.capas):
        raise ValueError("ampliación Q4B sin router, capa válida y ancho múltiplo de 64")
    if m.pos or "lin" in vars(m):
        raise ValueError("amplía antes de instalar ganchos o procesar tokens")
    capa = m.capas[i]

    def anexa(base, extra, gu):
        if base.finos is not None:
            raise ValueError("no se amplían matrices con bits finos")
        nuevo = quantize_q4b(extra)
        if not np.isfinite(nuevo.sc).all():
            raise ValueError("escala Q4B no finita")
        if base.zp.dtype == np.uint8:
            nuevo = q4b_cero_u8(nuevo)

        def une(a, b):
            if gu:
                g, u = np.split(a, 2)
                return np.concatenate([g, b[:len(gate)], u, b[len(gate):]])
            return np.concatenate([a, b], axis=1)

        return Q4B(*(une(getattr(base, k), getattr(nuevo, k)) for k in ("qs", "sc", "zp")))

    capa.update(gu=anexa(capa["gu"], np.vstack([gate, up]), True),
                down=anexa(capa["down"], down, False))


def expertos(m, archivos=(), cambios=(), destinos=(), observa=None):
    """Instala una variante de MoE solo al pedirla. Los ids añadidos empiezan en m.ne."""
    from qwen4 import sigmoid, silu

    if m.pos or "moe" in vars(m):
        raise ValueError("instala los expertos una vez, antes del primer token")
    nuevos, funciones, rutas = {}, {}, {}
    activaciones = {"silu": silu, "relu": lambda x: np.maximum(x, 0), "tanh": np.tanh}
    for path in archivos:
        i, gate, up, down, router = carga_mlp(path, m.dim)
        if i >= len(m.capas) or router is None:
            raise ValueError("el experto necesita una capa válida y router")
        nuevos.setdefault(i, []).append((gate, up, down, router))

    def valida(i, e):
        if not (0 <= i < len(m.capas) and 0 <= e < m.ne + len(nuevos.get(i, ()))):
            raise ValueError(f"capa o experto inexistente {i}:{e}")

    for arg in cambios:
        capa, experto, nombre = arg.split(":")
        i, e = int(capa), int(experto)
        valida(i, e)
        if nombre not in activaciones or (i, e) in funciones:
            raise ValueError(f"activación desconocida o repetida {arg}")
        funciones[i, e] = activaciones[nombre]
    for arg in destinos:
        i, origen, destino = map(int, arg.split(":"))
        valida(i, origen)
        valida(i, destino)
        if (i, origen) in rutas:
            raise ValueError(f"destino repetido {arg}")
        rutas[i, origen] = destino

    original = m.moe
    afectadas = set(nuevos) | {i for i, _ in funciones} | {i for i, _ in rutas}

    def moe(i, x):
        if i not in afectadas and observa is None:
            return original(i, x)
        capa, g = m.capas[i], m.g
        r = g.linear_bf16(x, capa["router"])
        extra = nuevos.get(i, ())
        logits = np.concatenate([r[:m.ne], np.array([a[3] @ x for a in extra], np.float32)])
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        sel = np.argsort(-pr, kind="stable")[:m.topk]
        w = pr[sel] / pr[sel].sum()
        ids = np.array([rutas.get((i, e), e) for e in sel], np.uint32)
        if observa is not None:
            observa(i, sel.copy(), ids.copy(), w.copy())
        dn = np.empty((len(ids), m.dim), np.float32)
        base = np.flatnonzero(ids < m.ne)
        if len(base):
            elegidos = ids[base]
            gu = g.linear_q4f_sel(x, capa["gu"], elegidos, 2 * m.fe)
            h = silu(gu[:, :m.fe])
            for j, e in enumerate(elegidos):
                if (i, e) in funciones:
                    h[j] = funciones[i, e](gu[j, :m.fe])
            h *= gu[:, m.fe:]
            dn[base] = g.linear_q4f_sel(np.ascontiguousarray(h), capa["dn"], elegidos, m.dim)
        for j in np.flatnonzero(ids >= m.ne):
            e = int(ids[j])
            gate, up, down, _ = extra[e - m.ne]
            # Accelerate puede emitir avisos espurios en matmul. Comprobar la salida.
            with np.errstate(all="ignore"):
                dn[j] = down @ (funciones.get((i, e), silu)(gate @ x) * (up @ x))
            if not np.isfinite(dn[j]).all():
                raise FloatingPointError(f"salida no finita del experto {i}:{e}")
        gu = g.linear_q4f(x, capa["sgu"])
        hs = np.ascontiguousarray(silu(gu[:m.fe]) * gu[m.fe:], np.float32)
        return w @ dn + sigmoid(r[m.ne]) * g.linear_q4f(hs, capa["sdn"])

    m.moe = moe
