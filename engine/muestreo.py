"""Muestreo de tokens (opcional; sin él, los ejecutores eligen el argmax).

Temperatura, top-k, top-p y penalización de presencia como en vLLM: la penalización resta
`presencia` al logit de cada token que ya apareció en la salida (no en el prompt). Con
`temperatura` 0 es el argmax. Cada generación lleva su propio generador con semilla, así que
dos ejecuciones con la misma semilla y los mismos logits eligen los mismos tokens: es lo que
permite comparar dos modelos de forma pareada.
"""

import numpy as np


def mayores(lg, k, tramo=64):
    """Los k primeros de `argsort(-lg, kind="stable")` sin ordenar el vocabulario entero."""
    maximos = lg[:len(lg)//tramo*tramo].reshape(-1, tramo).max(1)
    if len(maximos) >= k:
        # Hay k tramos cuyo máximo llega a la cota, así que los k mayores también.
        cota = np.partition(maximos, len(maximos)-k)[len(maximos)-k]
        cand = np.flatnonzero(lg >= cota)
        if len(cand) >= k:
            return cand[np.argsort(-lg[cand], kind="stable")[:k]]
    return np.argsort(-lg, kind="stable")[:k]


def _todos(lg, t, p, u):
    """Sin top-k, el token que sale de ordenar el vocabulario entero, ordenando solo el principio.
    Basta con tener ordenados los tokens que suman la probabilidad que decide `u`. Devuelve None
    si no bastan los primeros miles o si el redondeo de la suma podría cambiar la elección."""
    pr = np.exp((lg - lg.max()) / t)
    total = pr.sum()
    if not np.isfinite(total):
        return None
    for k in (64, 4096):
        if k >= len(lg):
            break
        cand = mayores(lg, k)
        ac = np.cumsum(pr[cand]) / total
        corte = 1.0
        if p < 1:
            n = int(np.searchsorted(ac, p))
            if n >= k:
                continue
            if np.abs(ac[max(n-1, 0):n+1] - p).min() < 1e-9:
                return None
            corte = ac[n]
        j = int(np.searchsorted(ac, u * corte, side="right"))
        if j < k:
            cerca = np.abs(ac[max(j-1, 0):j+1] - u * corte).min() < 1e-9
            return None if cerca else int(cand[j])
    return None


class Muestreo:
    def __init__(self, temperatura=0.0, top_p=1.0, top_k=0, presencia=0.0, semilla=0):
        if temperatura < 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError("temperatura ≥ 0, 0 < top_p ≤ 1, top_k ≥ 0")
        self.t, self.p, self.k, self.pres = float(temperatura), float(top_p), int(top_k), float(presencia)
        self.rng, self.repite = np.random.default_rng(semilla), semilla is not None
        self.vistos = set()

    def _penaliza(self, logits):
        lg = np.asarray(logits, np.float64)
        if self.pres and self.vistos:
            lg = lg.copy()
            lg[list(self.vistos)] -= self.pres
        return lg

    def reparto(self, logits, vistos=True):
        """Los tokens posibles y su probabilidad (temperatura > 0)."""
        lg = self._penaliza(logits) if vistos else np.asarray(logits, np.float64)
        cand = mayores(lg, self.k) if self.k else np.argsort(-lg, kind="stable")
        z = lg[cand] / self.t
        pr = np.exp(z - z.max())
        pr /= pr.sum()
        if self.p < 1:
            n = int(np.searchsorted(np.cumsum(pr), self.p) + 1)
            cand, pr = cand[:n], pr[:n] / pr[:n].sum()
        return cand, pr

    def __call__(self, logits):
        lg, sig = self._penaliza(logits), None
        if self.t == 0:
            sig = int(np.argmax(lg))
        elif not self.k:
            estado = self.rng.bit_generator.state
            sig = _todos(lg, self.t, self.p, self.rng.random())
            if sig is None:  # Elige con el mismo número al azar.
                self.rng.bit_generator.state = estado
        if sig is None:
            cand, pr = self.reparto(lg, vistos=False)
            sig = int(cand[self.rng.choice(len(cand), p=pr)])
        self.vistos.add(sig)
        return sig


def genera(m, ids, n, muestreo=None, eos=(248044, 248046)):
    """Prompt `ids` y hasta n tokens. Devuelve (tokens generados, ¿terminó antes de n?)."""
    m.reinicia()
    for t in ids:
        lg = m.paso(t)
    gen = []
    for _ in range(n):
        sig = muestreo(lg) if muestreo else int(np.argmax(lg))
        gen.append(sig)
        if sig in eos:
            return gen, True
        lg = m.paso(sig)
    return gen, False
