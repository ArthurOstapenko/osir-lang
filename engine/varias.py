"""Varias respuestas a la vez en la CPU con los pesos en paneles (`Qwen35(paneles=True)`).

Cada secuencia lleva su estado y su posición. En cada vuelta entran juntas filas de los
prompts que se están leyendo y una por cada respuesta en marcha, así que los pesos se leen de
memoria una vez por vuelta y no por token. Los bits son los mismos que al generar cada
respuesta sola.
"""
from collections import Counter, deque
import copy

import numpy as np

from cuantiza import dequant_q4b
from qwen35 import rms, sigmoid, silu

EOS = (248044, 248046)


class Secuencia:
    """Estado de una respuesta: DeltaNet, anillo de la convolución y caché KV."""
    def __init__(self, m, contexto):
        self.pos, self.contexto = 0, contexto
        self.S, self.S2, self.cs, self.kc, self.vc = {}, {}, {}, {}, {}
        for i, tipo in enumerate(m.tipos):
            if tipo == "linear_attention":
                self.S[i], self.S2[i] = (np.zeros((m.nv, m.dv, m.dk), np.float32) for _ in range(2))
                self.cs[i] = np.zeros((3, 2*m.nk*m.dk + m.nv*m.dv), np.float32)
            else:
                self.kc[i], self.vc[i] = (np.zeros((contexto, m.hkv, m.dh), np.float16) for _ in range(2))

    def copia(self):
        s = copy.copy(self)
        for nombre in ("S", "S2", "cs", "kc", "vc"):
            setattr(s, nombre, {i: v.copy() for i, v in getattr(self, nombre).items()})
        return s

    def zonas(self):
        """Lo que sabe: (nombre, zona, si va por posiciones). `S2` no: solo es donde se escribe el estado siguiente."""
        return [(f"{n}{i}", z, n in ("kc", "vc")) for n in ("S", "cs", "kc", "vc") for i, z in getattr(self, n).items()]


def coloca(entradas):
    """Da a cada (secuencia, token) su posición y avanza las secuencias: [(secuencia, posición)]."""
    cuantos = Counter(id(s) for s, _ in entradas)
    if any(s.pos + cuantos[id(s)] > s.contexto for s, _ in entradas):
        raise ValueError("contexto lleno")  # Antes de mover ninguna.
    filas = []
    for s, _ in entradas:
        filas.append((s, s.pos))
        s.pos += 1
    return filas


def comun(a, b):
    """Con cuántos tokens iguales empiezan los dos."""
    n, fin = 0, min(len(a), len(b))
    while n < fin and a[n:n + 256] == b[n:n + 256]:  # A trozos es cuatro veces más rápido, y el servidor lo hace con cada conversación nueva.
        n += 256
    return next((i for i in range(n, fin) if a[i] != b[i]), fin)


def reparte(marcha, lote, propuestos={}):
    """Las filas de una vuelta: una para cada respuesta y las que sobran para la primera con más
    tokens por leer. Saca los tokens de `r.cola`. Devuelve las entradas de `avanza`, las
    respuestas que se quedan sin nada por leer y la fila de cada una de ellas. `propuestos`: por id de
    respuesta, los tokens de un borrador que van detrás del suyo, cada uno en otra fila con logits. Con `r.para`, no pasa de esa
    posición en esta vuelta, para poder copiar ahí su estado."""
    libres = lote - len(marcha) - sum(map(len, propuestos.values()))
    entradas, fin, con_logits = [], [], []
    for r in marcha:
        n = min(len(r.cola), 1 + libres)
        if para := getattr(r, "para", 0):
            n = min(n, para - r.s.pos)
        libres -= n - 1
        entradas += [(r.s, r.cola.popleft()) for _ in range(n)]
        if not r.cola:
            fin.append(r)
            extra = propuestos.get(id(r), ())
            con_logits += range(len(entradas) - 1, len(entradas) + len(extra))
            entradas += [(r.s, t) for t in extra]
    return entradas, fin, con_logits


def _delta(m, i, x, filas):
    L = m.capas[i]
    r = m.lin(x, L["qkvzba"])
    y = np.empty((len(filas), m.nv*m.dv), np.float32)
    for t, (s, pos) in enumerate(filas):
        cs, hueco = s.cs[i], pos % 3
        y[t] = m.d.deltanet(cs, hueco, r[t], L["conv"], L["A"], L["dt"], L["norm"],
                            s.S[i], s.S2[i], m.nk, m.dk)
        cs[hueco] = r[t, :cs.shape[1]]
        s.S[i], s.S2[i] = s.S2[i], s.S[i]
    return m.lin(y, L["out"])


def _atencion(m, i, x, filas):
    L, n = m.capas[i], len(filas)
    corte = m.h * 2 * m.dh
    r = m.lin(x, L["qkv"])
    qg = r[:, :corte].reshape(n, m.h, 2*m.dh)
    kv = r[:, corte:].reshape(n, 2, m.hkv, m.dh)
    q, k = rms(qg[..., :m.dh]) * L["qn"], rms(kv[:, 0]) * L["kn"]
    y = np.empty((n, m.h*m.dh), np.float32)
    for t, (s, pos) in enumerate(filas):
        for v in (q[t], k[t]):
            v[:, :m.rot] = m.d.rope(np.ascontiguousarray(v[None, :, :m.rot]), m.cos[pos:pos+1], m.sin[pos:pos+1])[0]
        s.kc[i][pos], s.vc[i][pos] = k[t], kv[t, 1]
        y[t] = m.d.attention(np.ascontiguousarray(q[t], np.float32), s.kc[i][:pos+1], s.vc[i][:pos+1],
                             scale=m.dh**-.5).reshape(-1)
    return m.lin(y * sigmoid(qg[..., m.dh:].reshape(n, -1)), L["o"])


def avanza(m, entradas, con_logits, mira=None):
    """Una fila por (secuencia, token). Las de una misma secuencia van en el orden del texto.

    Devuelve los logits de las filas `con_logits`. `mira(capa, h)` recibe el estado residual
    de todas las filas al salir de cada capa.
    """
    filas = coloca(entradas)
    ts = [t for _, t in entradas]
    h = m.embebe(ts) if hasattr(m, "embebe") else dequant_q4b(m.embed, ts)
    for i, L in enumerate(m.capas):
        x = rms(h) * L["n1"]
        h = h + (_delta if m.tipos[i] == "linear_attention" else _atencion)(m, i, x, filas)
        gu = m.lin(rms(h) * L["n2"], L["gu"])
        mitad = gu.shape[1] // 2
        h = h + m.lin(silu(gu[:, :mitad]) * gu[:, mitad:], L["down"])
        if mira is not None:
            mira(i, h)
    return m.lin(rms(h[con_logits]) * m.norm, m.lm_head) if con_logits else None


class _Marcha:
    """Una respuesta en curso: lo que le falta por leer y lo que lleva escrito."""
    def __init__(self, clave, s, cola, elige):
        self.clave, self.s, self.elige = clave, s, elige
        self.cola, self.gen = deque(cola), []


def genera(m, prompts, limite, elige=None, fuerza=None, mira=None, copias=1, paralelo=16, lote=32, eos=EOS):
    """Itera (pregunta, copia, tokens, terminó) según acaba cada respuesta.

    `elige(j, c)` da la función que escoge cada token de la copia c de la pregunta j a partir
    de los logits. Sin ella, el más probable. Las copias comparten la lectura de la pregunta.
    `fuerza(tokens)` se consulta tras cada token y devuelve los que hay que escribir a
    continuación, si los hay. Cuentan para el límite. `mira(capa, h, claves)` recibe el estado
    residual de las respuestas que van a escribir un token y su (pregunta, copia).
    """
    if not m.gdn_osir:
        raise ValueError("hace falta Qwen35(paneles=True)")
    if limite < 1 or copias < 1 or not copias <= paralelo <= lote:
        raise ValueError("hacen falta límite y copias positivos, y una fila por respuesta en el lote")
    pendientes = deque(enumerate(prompts))
    marcha = []
    while pendientes or marcha:
        # Una pregunta a medio leer ya ocupa el sitio de sus copias.
        ocupadas = sum(copias if r.clave[1] is None else 1 for r in marcha)
        while pendientes and ocupadas + copias <= paralelo:
            ocupadas += copias
            j, p = pendientes.popleft()
            if not p or len(p) + limite > m.contexto:
                raise ValueError(f"la pregunta {j} no cabe en el contexto")
            marcha.append(_Marcha((j, None), Secuencia(m, len(p) + limite), p, None))
        entradas, fin, con_logits = reparte(marcha, lote)
        observa = None
        if mira is not None and fin:
            claves = [r.clave for r in fin]

            def observa(i, h):
                mira(i, h[con_logits], claves)
        logits = avanza(m, entradas, con_logits, observa)
        for r, z in zip(fin, logits if fin else ()):
            grupo = [r]
            if r.clave[1] is None:  # La pregunta está leída: una respuesta por copia.
                j, k = r.clave[0], marcha.index(r)
                estados = [r.s, *(r.s.copia() for _ in range(copias - 1))]
                grupo = [_Marcha((j, c), s, (), elige(j, c) if elige else np.argmax) for c, s in enumerate(estados)]
                marcha[k:k+1] = grupo
            for g in grupo:
                t = int(g.elige(z))
                if t in eos:
                    marcha.remove(g)
                    yield *g.clave, g.gen, True
                    continue
                nuevos = [t, *((fuerza(g.gen + [t]) or ()) if fuerza else ())]
                g.gen += nuevos[:limite - len(g.gen)]
                g.cola.extend(nuevos)
                if len(g.gen) >= limite:
                    marcha.remove(g)
                    yield *g.clave, g.gen, False
