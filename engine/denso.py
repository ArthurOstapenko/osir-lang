"""Transformer corriente (Qwen3: QK-Norm, RoPE, SwiGLU) con los núcleos de OSIR.

Ejecuta los `Qwen3ForCausalLM` en bf16 o INT4 de Meta. Su uso aquí son los modelos pequeños
que salen de destila_modelo.py, solos o como borrador (`ModeloMenor` en especula.py). Sus
capas son también las de DFlash (dflash.py).
"""

import numpy as np

from cuantiza import Q4F, dequant_q4f
from nucleos import GEMV
from pesos import Checkpoint
import preparado


def bf16(a):
    return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)) * w


class Capas:
    """Las capas y su caché de claves y valores, sin embedding ni cabeza."""

    def __init__(self, directorio, gemv, contexto, prefijo="", margen=0):
        self.g, self.contexto = gemv, contexto
        c = self.lee(directorio, lambda originales: preparado.abre(directorio, gemv.lib, originales), prefijo)
        self.pre.espera()
        r = c.get("rope_parameters") or c
        if r.get("rope_type", "default") != "default":
            raise ValueError(f"RoPE {r['rope_type']} no está")
        largo = contexto + margen
        f = np.arange(largo)[:, None] * r["rope_theta"] ** (-np.arange(0, self.dh, 2) / self.dh)[None]
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)
        self.kv = [np.empty((2, self.hkv, largo, self.dh), np.float32) for _ in range(self.nl)]
        self.pos = 0

    def lee(self, directorio, abre, prefijo=""):
        """Las medidas y los pesos. `abre(ficheros originales)` dice de dónde salen los tensores (preparado.py)."""
        self.ck = Checkpoint(directorio)
        self.pre = abre(self.ck.ficheros())
        if isinstance(self.pre, preparado.DelModelo):
            self.ck.adelanta(lambda n: not n.endswith("_codebook"))  # De las tablas del selector solo se leen filas sueltas.
        c = self.ck.config
        self.h, self.hkv, self.dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps, self.dim, self.nl = c["rms_norm_eps"], c["hidden_size"], c["num_hidden_layers"]
        if c.get("attention_bias"):
            raise ValueError("no se admiten sesgos en la atención")
        tipos = c.get("layer_types") or ["full_attention"] * self.nl
        self.ventana = [c["sliding_window"] if t == "sliding_attention" else None for t in tipos]
        self.causal = [True] * self.nl
        self.norma = self.vec(prefijo + "norm")
        self.capas = []
        for i in range(self.nl):
            p = f"{prefijo}layers.{i}."
            a, f = p + "self_attn.", p + "mlp."
            self.capas.append({
                "q": self.mat(a + "q_proj"), "kv": self.mat(a + "k_proj", a + "v_proj"), "o": self.mat(a + "o_proj"),
                "gu": self.mat(f + "gate_proj", f + "up_proj"), "down": self.mat(f + "down_proj"),
                "qn": self.vec(a + "q_norm"), "kn": self.vec(a + "k_norm"),
                "n1": self.vec(p + "input_layernorm"), "n2": self.vec(p + "post_attention_layernorm")})
        return c

    def tiene(self, nombre):
        return nombre in self.ck._where

    def mat(self, *nombres):
        """Una o varias matrices que leen lo mismo, juntas por filas."""
        def carga(n):
            if self.tiene(n + ".weight_packed"):
                return Q4F(*(self.ck.tensor(f"{n}.weight_{p}") for p in ("packed", "scale", "offset")))
            if self.tiene(n + ".weight_scale") or self.ck.dtype(n + ".weight") != "BF16":
                raise ValueError(f"{n}: solo bf16 o el INT4 de Meta (NVFP4 no)")
            return self.ck.tensor(n + ".weight")
        return self.pre("+".join(nombres), lambda: [carga(n) for n in nombres])

    def vec(self, nombre):
        return self.pre(nombre, lambda: [bf16(self.ck.tensor(nombre + ".weight"))])

    def lin(self, x, m):
        x = np.ascontiguousarray(x, np.float32)
        return self.g.linear_q4f(x, m) if isinstance(m, Q4F) else self.g.linear_bf16(x, m)

    def reinicia(self):
        self.pos = 0

    def recorta(self, pos):
        if not 0 <= pos <= self.pos:
            raise ValueError(f"no se puede volver de {self.pos} a {pos}")
        self.pos = pos

    def gira(self, x, pos):
        """RoPE de x (T, cabezas, dh) en las posiciones pos, pos + 1, ..."""
        cs, sn = (np.concatenate([m[pos:pos + len(x)]] * 2, 1)[:, None] for m in (self.cos, self.sin))
        a, b = np.split(x, 2, -1)
        return x * cs + np.concatenate([-b, a], -1) * sn

    def guarda_kv(self, i, x):
        """Escribe en la caché las claves y los valores de x (T, D) desde self.pos."""
        k, v = np.split(self.lin(x, self.capas[i]["kv"]).reshape(len(x), 2 * self.hkv, self.dh), 2, 1)
        k = self.gira(rms(k, self.capas[i]["kn"], self.eps), self.pos)
        self.kv[i][:, :, self.pos:self.pos + len(x)] = np.stack([k, v]).transpose(0, 2, 1, 3)

    def atencion(self, i, x):
        """Los T de x ven la caché y se ven entre sí. Quedan en la caché desde self.pos, y si
        self.pos no avanza la siguiente llamada escribe encima."""
        L, T, p, w = self.capas[i], len(x), self.pos, self.ventana[i]
        self.guarda_kv(i, x)
        q = self.gira(rms(self.lin(x, L["q"]).reshape(T, self.h, self.dh), L["qn"], self.eps), p).transpose(1, 0, 2)
        desde = 0 if w is None else max(0, p + 1 - w)
        k, v = self.kv[i][:, :, desde:p + T]
        lejos = np.arange(p, p + T)[:, None] - np.arange(desde, p + T)[None]  # consulta − clave
        fuera = (lejos < 0) & self.causal[i]
        if w is not None:
            fuera |= abs(lejos) >= w
        s = q.reshape(self.hkv, -1, self.dh) @ k.transpose(0, 2, 1) * np.float32(self.dh ** -0.5)
        s = s.reshape(self.h, T, -1)
        s[:, fuera] = -np.inf
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        a = (s.reshape(self.hkv, -1, s.shape[-1]) @ v).reshape(self.h, T, self.dh)
        return self.lin(a.transpose(1, 0, 2).reshape(T, -1), L["o"])

    def mlp(self, i, x):
        g, u = np.split(self.lin(x, self.capas[i]["gu"]), 2, 1)
        return self.lin(g / (1 + np.exp(-g)) * u, self.capas[i]["down"])


class Denso(Capas):
    def __init__(self, directorio, gemv, decode=None, contexto=4096):
        super().__init__(directorio, gemv if isinstance(gemv, GEMV) else GEMV(gemv), contexto, "model.")
        c = self.ck.config
        if c["architectures"][0] != "Qwen3ForCausalLM":
            raise ValueError(f"{c['architectures'][0]} no está")
        self.embed = self.mat("model.embed_tokens")
        self.lm_head = self.embed if c.get("tie_word_embeddings") else self.mat("lm_head")
        # Vocabulario reducido al destilar: los tokens que conoce, y de los demás no sabe nada.
        self.vocabulario, conoce = c["vocab_size"], c.get("osir_tokens")
        self.conoce = None if conoce is None else np.asarray(conoce)
        if conoce is not None:
            self.fila = np.full(self.vocabulario, -1, np.int64)
            self.fila[self.conoce] = np.arange(len(conoce))

    def embebe(self, tokens):
        t = np.asarray(tokens)
        f = t if self.conoce is None else self.fila[t]
        m = self.embed
        x = dequant_q4f(Q4F(m.qs[f], m.sc[f], m.zp[f])) if isinstance(m, Q4F) else bf16(m[f])
        return x * (f >= 0)[:, None]

    def cabeza(self, h):
        z = self.lin(h, self.lm_head)
        if self.conoce is None:
            return z
        todos = np.full((len(h), self.vocabulario), -1e9, np.float32)
        todos[:, self.conoce] = z
        return todos

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        """T tokens seguidos: logits (T, vocabulario), solo los del último con
        logits="ultimo" o None con False, y los estados a la salida de `capas`."""
        if self.pos + len(tokens) > self.contexto:
            raise ValueError("contexto lleno")
        ocultos = np.empty((len(tokens), len(capas), self.dim), np.float32)
        with np.errstate(all="ignore"):  # Accelerate marca avisos falsos en matmul
            h = self.embebe(tokens)
            for i, L in enumerate(self.capas):
                h = h + self.atencion(i, rms(h, L["n1"], self.eps))
                h = h + self.mlp(i, rms(h, L["n2"], self.eps))
                for j, c in enumerate(capas):
                    if c == i:
                        ocultos[:, j] = h
            self.pos += len(tokens)
            if not logits:
                return None, ocultos
            return self.cabeza(rms(h[-1:] if logits == "ultimo" else h, self.norma, self.eps)), ocultos

    def paso(self, token):
        return self.bloque([token])[0][0]
