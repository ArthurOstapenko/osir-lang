"""Qwen3.5 (texto) con los núcleos de OSIR. Los pesos: los mismos de 4 bits que ONNX Runtime (la exportación de
onnx-community, sacada a .npy por engine/qwen35_extrae.py), un GGUF o los safetensors de Hugging Face (fuente.py).

    osirc build-lib --threads=N lib/llm/gemv.osir -o build/libllm_gemv.dylib
    osirc build-lib --threads=N lib/llm/decode.osir -o build/libllm_decode.dylib
    python3 engine/qwen35.py "¿Cuál es la capital de Alemania?"

Con --lote (la biblioteca de engine/glimmer_gpu.py --construye; osir-llm instalado la pone solo)
mide la primera vez el token completo en la GPU, en la CPU y en la CPU con paneles, y se queda
con lo más rápido (engine/automatico.py). --modo elige una forma a mano.

La arquitectura, tal como la calcula el ONNX:
- 24 capas, 3 de cada 4 Gated DeltaNet (convolución causal de 4, regla delta con
  decaimiento, 16 cabezas de clave y 16 de valor de 128) y la cuarta de atención completa
  (GQA 8/2 de 256, QK-Norm, RoPE en 64 de las 256 dimensiones, θ = 10⁷, salida por la
  sigmoide de una puerta);
- MLP SwiGLU de 3584 en todas; RMSNorm final y lm_head (cuantizado aparte del embedding);
- los pesos de las RMSNorm de capa, de QK-Norm y la final ya llevan el +1 dentro; la norma
  de la DeltaNet usa silu(z) como puerta.

Con texto, las tres posiciones de M-RoPE son iguales y M-RoPE es RoPE. Activaciones en f32,
caché KV en f16 y estado de la DeltaNet en f32.
"""

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import Q4B, filas_f32  # noqa: E402
import fuente  # noqa: E402
from nucleos import GEMV, Decode, vecmat  # noqa: E402
import preparado  # noqa: E402
import texto  # noqa: E402

EXT = ".dylib" if sys.platform == "darwin" else ".so"


def sigmoid(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)).astype(np.float32)


def silu(x):
    return (x * sigmoid(x)).astype(np.float32)


def rms(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))


class Qwen35:
    def __init__(self, modelo, gemv_lib, decode_lib, contexto=4096, paneles=False):
        self.g = GEMV(gemv_lib)
        self.d = Decode(decode_lib)
        # Con paneles, la DeltaNet también va en OSIR: el estado se guarda como (nv, dv, dk) en
        # dos buffers y las entradas de la convolución, en un anillo. No da los mismos bits que
        # numpy (suma en otro orden).
        self.gdn_osir = paneles
        t0 = time.time()
        c = self.lee(modelo, lambda originales: preparado.abre(modelo, decode_lib, originales), self._en_paneles if paneles else None)
        self.pre.espera()
        if paneles:
            self.lm_head = self._en_paneles({"": self.lm_head})[""]
        # En una máquina con GPU NVIDIA (bibliotecas --target=auto), los pesos se quedan en
        # su memoria entre llamadas; en otro caso no hace nada.
        mats = [m for L in [{"": self.lm_head}, *self.capas] for m in L.values() if isinstance(m, Q4B)]  # Los de un fichero, en su mmap.
        self.residente = self.g.residente(*mats)
        print(f"[qwen35] {self.nl} capas en {time.time() - t0:.1f} s"
              f"{', residentes en la GPU' if self.residente else ''}", file=sys.stderr)
        self.base_rope = c["rope_parameters"]["rope_theta"]
        self.pon_contexto(contexto)
        self.reinicia()

    def pon_contexto(self, contexto):
        """Las tablas de posiciones para ese contexto. Detrás hay que llamar a `reinicia`."""
        inv = 1.0 / (self.base_rope ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot))
        f = np.arange(contexto, dtype=np.float64)[:, None] * inv[None, :]
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)
        self.contexto = contexto

    def lee(self, modelo, abre, cambia=None):
        """Las medidas y los pesos. `abre(ficheros originales)` dice de dónde salen los tensores (preparado.py). `cambia` recibe cada capa
        según se lee, para no tenerlas todas dos veces."""
        with open(os.path.join(modelo, "config.json")) as archivo:
            c = json.load(archivo)
        self.cfg = c = c.get("text_config", c)
        self.dir = modelo
        self.fuente = fuente.abre(modelo)
        self.pre = abre([f.path for f in os.scandir(modelo) if f.name.endswith(".npy")])
        self.nl = c["num_hidden_layers"]
        self.tipos = c["layer_types"]
        self.dim = c["hidden_size"]
        self.h, self.hkv, self.dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.rot = int(self.dh * c["rope_parameters"]["partial_rotary_factor"])
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.embed = self.q("embed_tokens")
        self.lm_head = self.q("lm_head")
        a, b = self.embed, self.lm_head
        if (c.get("tie_word_embeddings") and isinstance(a, Q4B) and isinstance(b, Q4B)
                and all(np.array_equal(getattr(a, x), getattr(b, x)) for x in ("qs", "sc", "zp", "finos"))):
            self.embed = b  # Es la misma matriz, y en el fichero está dos veces.
        self.norm = self.t(f"layers.{self.nl}.final_norm_layernorm.weight")
        self.capas = []
        for i in range(self.nl):
            p = f"layers.{i}."
            # Las matrices que leen la misma entrada, juntas por filas: una llamada en vez de
            # varias (las filas son independientes, así que el resultado no cambia).
            L = {"n1": self.t(p + "input_layernorm.weight"), "n2": self.t(p + "post_attention_layernorm.weight"),
                 "gu": self.junta([p + "mlp.gate_proj", p + "mlp.up_proj"]), "down": self.q(p + "mlp.down_proj")}
            if self.tipos[i] == "linear_attention":
                a = p + "gdn."
                L.update(qkvzba=self.junta([a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"]),
                         out=self.q(a + "out_proj"),
                         conv=self.t(a + "conv1d.weight", lambda x: np.ascontiguousarray(x.T)),  # (4, canales)
                         A=self.t(a + "A_neg_exp"), dt=self.t(a + "dt_bias"), norm=self.t(a + "norm.weight"))
            else:
                a = p + "attn."
                L.update(qkv=self.junta([a + "q_proj", a + "k_proj", a + "v_proj"]), o=self.q(a + "o_proj"), qn=self.t(a + "q_norm.layernorm.weight"),
                         kn=self.t(a + "k_norm.layernorm.weight"))
            if cambia:
                self.pre.espera()
            self.capas.append(cambia(L) if cambia else L)
        return c

    def _en_paneles(self, L):
        return {c: self.g.paneles(m) if isinstance(m, Q4B) else m for c, m in L.items()}

    def con_paneles(self):
        """El mismo modelo con los pesos en paneles, como con `paneles=True`."""
        o = Qwen35.__new__(Qwen35)
        o.__dict__.update(self.__dict__)
        o.gdn_osir, o.residente = True, False
        o.capas, o.lm_head = [self._en_paneles(L) for L in self.capas], self._en_paneles({"": self.lm_head})[""]
        o.reinicia()
        return o

    def q(self, nombre):
        return self.junta([nombre])

    def junta(self, nombres):
        if self.fuente:
            return self.fuente.junta(nombres)
        return self.pre("+".join(nombres), lambda: [Q4B(*(np.load(f"{os.path.join(self.dir, n)}.{c}.npy") for c in ("qs", "sc", "zp"))) for n in nombres])

    def t(self, nombre, cambia=lambda x: x):
        if self.fuente:
            return cambia(self.fuente.vector(nombre))
        return self.pre(nombre, lambda: [cambia(np.load(os.path.join(self.dir, "model." + nombre + ".npy")).astype(np.float32))])

    def reinicia(self):
        self.pos = 0
        self._foto = None
        self.kc, self.vc, self.S, self.S2, self.cs = {}, {}, {}, {}, {}
        for i in range(self.nl):
            if self.tipos[i] == "linear_attention":
                if self.gdn_osir:
                    self.S[i], self.S2[i] = (np.zeros((self.nv, self.dv, self.dk), np.float32) for _ in range(2))
                else:
                    self.S[i] = np.zeros((self.nv, self.dk, self.dv), np.float32)
                self.cs[i] = np.zeros((3, 2 * self.nk * self.dk + self.nv * self.dv), np.float32)
            else:
                self.kc[i] = np.zeros((self.contexto, self.hkv, self.dh), np.float16)
                self.vc[i] = np.zeros((self.contexto, self.hkv, self.dh), np.float16)

    def embebe(self, tokens):
        return filas_f32(self.embed, tokens)

    def lin(self, x, m):
        return self.g.linear(np.ascontiguousarray(x, np.float32), m)

    def _delta_net_osir(self, i, x):
        """Uno (D,) o varios tokens (T, D), con `llm_gdn_paso` token a token: los mismos bits
        en un lote que de uno en uno."""
        L, cs, y = self.capas[i], self.cs[i], []
        for t, r in enumerate(np.atleast_2d(self.lin(x, L["qkvzba"]))):
            slot = (self.pos + t) % 3  # cs es un anillo: aquí está la entrada de hace 3 tokens
            y.append(self.d.deltanet(cs, slot, r, L["conv"], L["A"], L["dt"], L["norm"],
                                     self.S[i], self.S2[i], self.nk, self.dk))
            cs[slot] = r[:cs.shape[1]]
            self.S[i], self.S2[i] = self.S2[i], self.S[i]
        return self.lin(np.stack(y) if x.ndim == 2 else y[0], L["out"])

    def delta_net(self, i, x):
        if self.gdn_osir:
            return self._delta_net_osir(i, x)
        L = self.capas[i]
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        cdim = 2 * nk * dk + nv * dv
        r = self.lin(x, L["qkvzba"])
        qkv, z = r[:cdim], r[cdim:cdim + nv * dv]
        b, a = r[cdim + nv * dv:cdim + nv * dv + nv], r[cdim + nv * dv + nv:]
        ventana = np.concatenate([self.cs[i], qkv[None]])
        self.cs[i] = ventana[1:]
        y = silu((ventana * L["conv"]).sum(axis=0))
        q = y[:nk * dk].reshape(nk, dk)
        k = y[nk * dk:2 * nk * dk].reshape(nk, dk)
        v = y[2 * nk * dk:].reshape(nv, dv)
        rep = nv // nk
        if rep > 1:
            q, k = np.repeat(q, rep, axis=0), np.repeat(k, rep, axis=0)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6)) / np.float32(np.sqrt(dk))
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
        beta = sigmoid(b)
        decae = np.exp(L["A"] * np.logaddexp(0, a + L["dt"])).astype(np.float32)
        S = self.S[i]
        S *= decae[:, None, None]
        kv = vecmat(k, S)
        delta = (v - kv) * beta[:, None]
        S += k[:, :, None] * delta[:, None, :]
        o = vecmat(q, S)
        o = rms(o) * silu(z.reshape(nv, dv)) * L["norm"]
        return self.lin(o.reshape(-1), L["out"])

    def atencion(self, i, x, pos):
        L, d = self.capas[i], self.d
        H, HKV, DH, R = self.h, self.hkv, self.dh, self.rot
        r = self.lin(x, L["qkv"])
        qg = r[:H * 2 * DH].reshape(H, 2 * DH)
        q, gate = qg[:, :DH], qg[:, DH:].reshape(-1)
        k = r[H * 2 * DH:H * 2 * DH + HKV * DH].reshape(HKV, DH)
        v = r[H * 2 * DH + HKV * DH:].reshape(HKV, DH)
        q = rms(q) * L["qn"]
        k = rms(k) * L["kn"]
        cs, sn = self.cos[pos:pos + 1], self.sin[pos:pos + 1]
        q[:, :R] = d.rope(np.ascontiguousarray(q[None, :, :R]), cs, sn)[0]
        k[:, :R] = d.rope(np.ascontiguousarray(k[None, :, :R]), cs, sn)[0]
        self.kc[i][pos] = k
        self.vc[i][pos] = v
        a = d.attention(np.ascontiguousarray(q, np.float32), self.kc[i][:pos + 1], self.vc[i][:pos + 1], scale=DH ** -0.5)
        return self.lin(a.reshape(-1) * sigmoid(gate), L["o"])

    def prefill(self, tokens, lote=32):
        """Lee `tokens` sin calcular logits. Deja el mismo estado, bit a bit, que un `paso` por
        token (engine/test_q4b_paneles.py), pero cada producto recibe un lote de vectores: con
        pesos en paneles, cada panel se lee de memoria una vez por lote y no por token."""
        if self.pos + len(tokens) > self.contexto:
            raise ValueError("contexto lleno")
        self._foto = None
        for i in range(0, len(tokens), lote):
            self._prefill([int(t) for t in tokens[i:i + lote]])

    def entrada_cabeza(self, h):
        return rms(h) * self.norm

    def cabeza(self, h):
        return self.lin(h, self.lm_head)

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        """T tokens seguidos (engine/especula.py): logits (T, vocabulario), solo los del último
        con logits="ultimo" o None con False, y los estados a la salida de `capas`,
        (T, len(capas), D). Con `reversible` se puede volver atrás con `recorta`."""
        if self.pos + len(tokens) > self.contexto:
            raise ValueError("contexto lleno")
        tokens = [int(t) for t in tokens]
        # El estado de la DeltaNet acumula: para quitar tokens hay que guardar el de antes.
        if reversible:
            self._foto = (self.pos, [], {i: a.copy() for i, a in self.S.items()}, {i: a.copy() for i, a in self.cs.items()})
        if self._foto:
            self._foto[1].extend(tokens)
        ocultos = np.empty((len(tokens), len(capas), self.dim), np.float32)
        h = self._prefill(tokens, {c: ocultos[:, j] for j, c in enumerate(capas)})
        if not logits:
            return None, ocultos
        return self.cabeza(self.entrada_cabeza(h[-1:] if logits == "ultimo" else h)), ocultos

    def recorta(self, pos):
        """Olvida los tokens desde `pos`, hasta donde empezó el último `bloque` reversible. Repite
        los que quedan desde ahí: con la DeltaNet, volver atrás cuesta otra pasada."""
        if pos == self.pos:
            return
        if self._foto is None or not self._foto[0] <= pos < self.pos:
            raise ValueError(f"no se puede volver de {self.pos} a {pos}")
        self.pos, tokens, S, cs = self._foto
        self._foto = None
        for i, s in S.items():
            self.S[i][...] = s
        self.cs.update(cs)
        if pos > self.pos:
            self._prefill(tokens[:pos - self.pos])

    def _prefill(self, tokens, guarda=()):
        T = len(tokens)
        h = self.embebe(tokens)
        for i, L in enumerate(self.capas):
            x = rms(h) * L["n1"]
            h = h + (self._delta_net_lote(i, x) if self.tipos[i] == "linear_attention" else self._atencion_lote(i, x))
            x = rms(h) * L["n2"]
            gu = self.lin(x, L["gu"])
            f = gu.shape[1] // 2
            h = h + self.salida_mlp(h, silu(gu[:, :f]) * gu[:, f:], L["down"])
            if i in guarda:
                guarda[i][...] = h
        self.pos += T
        return h

    def _delta_net_lote(self, i, x):
        if self.gdn_osir:
            return self._delta_net_osir(i, x)
        L, T = self.capas[i], len(x)
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        cdim = 2 * nk * dk + nv * dv
        r = self.lin(x, L["qkvzba"])
        z, b, a = r[:, cdim:cdim + nv * dv], r[:, cdim + nv * dv:cdim + nv * dv + nv], r[:, cdim + nv * dv + nv:]
        filas = np.concatenate([self.cs[i], r[:, :cdim]])
        self.cs[i] = filas[-3:].copy()
        w = L["conv"]
        y = silu(((filas[:T] * w[0] + filas[1:T + 1] * w[1]) + filas[2:T + 2] * w[2]) + filas[3:] * w[3])
        q, k = y[:, :nk * dk].reshape(T, nk, dk), y[:, nk * dk:2 * nk * dk].reshape(T, nk, dk)
        v = y[:, 2 * nk * dk:].reshape(T, nv, dv)
        rep = nv // nk
        if rep > 1:
            q, k = np.repeat(q, rep, axis=1), np.repeat(k, rep, axis=1)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6)) / np.float32(np.sqrt(dk))
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
        beta = sigmoid(b)
        decae = np.exp(L["A"] * np.logaddexp(0, a + L["dt"])).astype(np.float32)
        S, o = self.S[i], np.empty((T, nv, dv), np.float32)
        for t in range(T):  # el estado va de token en token
            S *= decae[t][:, None, None]
            delta = (v[t] - vecmat(k[t], S)) * beta[t][:, None]
            S += k[t][:, :, None] * delta[:, None, :]
            o[t] = vecmat(q[t], S)
        o = rms(o) * silu(z.reshape(T, nv, dv)) * L["norm"]
        return self.lin(o.reshape(T, -1), L["out"])

    def _atencion_lote(self, i, x):
        L, d, T = self.capas[i], self.d, len(x)
        H, HKV, DH, R = self.h, self.hkv, self.dh, self.rot
        r = self.lin(x, L["qkv"])
        qg = r[:, :H * 2 * DH].reshape(T, H, 2 * DH)
        gate = qg[..., DH:].reshape(T, -1)
        kv = r[:, H * 2 * DH:].reshape(T, 2, HKV, DH)
        q, k, v = rms(qg[..., :DH]) * L["qn"], rms(kv[:, 0]) * L["kn"], kv[:, 1]
        a = np.empty((T, H * DH), np.float32)
        for t in range(T):
            pos = self.pos + t
            cs, sn = self.cos[pos:pos + 1], self.sin[pos:pos + 1]
            for m in (q[t], k[t]):
                m[:, :R] = d.rope(np.ascontiguousarray(m[None, :, :R]), cs, sn)[0]
            self.kc[i][pos], self.vc[i][pos] = k[t], v[t]
            a[t] = d.attention(np.ascontiguousarray(q[t], np.float32), self.kc[i][:pos + 1], self.vc[i][:pos + 1], scale=DH ** -0.5).reshape(-1)
        return self.lin(a * sigmoid(gate), L["o"])

    def norma_bloque(self, x, peso):
        return rms(x) * peso

    def salida_mlp(self, residual, x, peso):
        return self.lin(x, peso)

    def activa_mlp(self, i, gate):
        return silu(gate)

    def paso(self, token, logits=True):
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        self._foto = None
        h = self.embebe([int(token)])[0]
        for i in range(self.nl):
            L = self.capas[i]
            x = self.norma_bloque(h, L["n1"])
            h = h + (self.delta_net(i, x) if self.tipos[i] == "linear_attention" else self.atencion(i, x, self.pos))
            x = self.norma_bloque(h, L["n2"])
            gu = self.lin(x, L["gu"])
            f = gu.shape[0] // 2
            h = h + self.salida_mlp(h, self.activa_mlp(i, gu[:f]) * gu[f:], L["down"])
        self.pos += 1
        return self.lin(self.entrada_cabeza(h), self.lm_head) if logits else None


def abre(modelo, gemv, decode, lote, modo="auto", remide=False, contexto=4096):
    """El modelo en la forma pedida: "gpu", "cpu" (la de siempre, con `gemv` y `decode`), "paneles"
    o "auto", la más rápida de las tres."""
    if modo in ("cpu", "paneles"):
        return Qwen35(modelo, gemv, decode, contexto, paneles=modo == "paneles")
    import automatico
    from qwen35_gpu import Qwen35GPU
    if modo == "gpu":
        return Qwen35GPU(modelo, lote, contexto=contexto, destino="gpu")
    g = automatico.gpu(ctypes.CDLL(lote))
    # Los pesos se leen una vez: las demás formas son el mismo modelo con otros núcleos.
    m = Qwen35(modelo, gemv, decode, contexto)

    def entero():
        e = Qwen35GPU.desde(m, lote)
        falta = e.motor.bytes_gpu()
        if not automatico.cabe(falta, g):
            raise automatico.NoCabe(falta)
        return e

    formas = {} if g is None else {"gpu": entero}
    formas["productos" if g and automatico.reparte(gemv) else "cpu"] = lambda: m
    if hasattr(m.g.lib, "llm_linear_q4b32p") and hasattr(m.d.lib, "llm_gdn_paso"):
        formas["paneles"] = m.con_paneles
    return automatico.abre(formas, g, (lote, gemv, decode), modelo, remide, contexto=contexto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    ap.add_argument("--gemv", default=f"build/libllm_gemv{EXT}")
    ap.add_argument("--decode", default=f"build/libllm_decode{EXT}")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--crudo", action="store_true", help="sin plantilla de chat")
    ap.add_argument("--paneles", action="store_true",
                    help="pesos en paneles de 64 filas y prompt por lotes: más rápido en una CPU con SME2 (Apple M4)")
    ap.add_argument("--texto", default=texto.LIB, help="la biblioteca de texto.py: el tokenizador sin transformers")
    ap.add_argument("--lote", help="biblioteca del token entero en la GPU (glimmer_gpu.py --construye): con ella, "
                    "--modo es auto si no se dice otra cosa")
    ap.add_argument("--modo", choices=("auto", "gpu", "cpu", "paneles"),
                    help="auto: la forma más rápida, medida; gpu: el token entero en la GPU; cpu; paneles: como --paneles")
    ap.add_argument("--remide", action="store_true", help="con --modo auto, vuelve a medir aunque haya una medida guardada")
    ap.add_argument("--compara", help="npz de engine/bench/ort_qwen35.py --guarda: mismos tokens y comparar logits")
    # Memoria por activaciones (engine/memoria.py): desactivada salvo con --memoria. Sin ella
    # no se importa nada más ni cambia el camino de cada token.
    g = ap.add_argument_group("memoria por activaciones (opcional)")
    g.add_argument("--memoria", metavar="DIR", help="activa la memoria guardada en DIR")
    g.add_argument("--memoria-lib", default=f"build/libllm_memoria{EXT}", help="lib/llm/memoria.osir compilada")
    g.add_argument("--memoria-capa", type=int, default=8, help="capa cuyo estado de entrada es la clave")
    g.add_argument("--memoria-umbral", type=float, default=0.9, help="similitud del coseno mínima para usarla")
    g.add_argument("--recuerda", metavar="SOLUCION", help="guarda SOLUCION (el método, no el resultado) para esta pregunta antes de responder")
    g.add_argument("--aprende", action="store_true", help="guarda la respuesta generada como solución")
    g.add_argument("--piensa", action="store_true", help="modo de pensamiento de Qwen3.5: razona antes de responder "
                   "(pensamiento.py da la cadena aparte y le pone un presupuesto)")
    # Edición de pesos (engine/edicion.py) y muestreo (engine/muestreo.py): desactivados salvo
    # con sus opciones. Sin ellas no se importa nada más ni cambia el camino de cada token.
    e = ap.add_argument_group("edición de pesos y muestreo (opcional)")
    e.add_argument("--amplia", action="append", metavar="NPZ", help="añade canales Q4B a una MLP")
    e.add_argument("--sonda", metavar="MATRIZ:FILA", help="muestra la mayor contribución por paso en stderr")
    e.add_argument("--edicion", metavar="NPZ", action="append", help="aplica la edición de rango bajo (se puede repetir)")
    e.add_argument("--parche", metavar="NPZ", action="append", help="aplica un parche de pesos (rango bajo, filas, vectores, etiquetas; repetible)")
    e.add_argument("--edicion-lib", default=f"build/libllm_edicion{EXT}", help="lib/llm/edicion.osir compilada")
    e.add_argument("--temperatura", type=float, default=0.0, help="0: argmax (por defecto)")
    e.add_argument("--top-p", type=float, default=1.0)
    e.add_argument("--top-k", type=int, default=0)
    e.add_argument("--presencia", type=float, default=0.0, help="penalización de presencia")
    e.add_argument("--semilla", type=int, default=0)
    g2 = ap.add_argument_group("calculadora (opcional)")
    g2.add_argument("--calculadora", action="store_true",
                    help="tras «expresión =» escribe el resultado exacto (engine/calculadora.py)")
    a = ap.parse_args()
    if (a.recuerda or a.aprende) and not a.memoria:
        ap.error("--recuerda y --aprende necesitan --memoria")
    if a.calculadora and a.compara:
        ap.error("--calculadora cambia los tokens: no va con --compara")
    if a.memoria and (a.crudo or a.compara):
        ap.error("--memoria va con la plantilla de chat, sin --crudo ni --compara")
    # Lo que cambia los pesos o mira dentro del cálculo va en la forma de siempre.
    fija = a.memoria or a.amplia or a.sonda or a.edicion or a.parche
    modo = a.modo or ("paneles" if a.paneles else "auto" if a.lote and not fija else "cpu")
    if modo in ("auto", "gpu"):
        if a.paneles or fija:
            ap.error(f"--modo {modo} no va con --paneles, --memoria, --amplia, --sonda, --edicion ni --parche")
        if not a.lote:
            ap.error(f"--modo {modo} necesita --lote")
    a.paneles = modo == "paneles"
    if a.paneles and (a.memoria or a.amplia or a.sonda):
        ap.error("--paneles no va con --memoria, --amplia ni --sonda: leen los pesos por filas "
                 "o están calibradas con los núcleos de siempre")
    parche_total = None
    if a.parche:
        from parche import aplica_parche, carga_tokenizador, combina_parches
        parche_total = combina_parches(a.parche)
        tok = texto.DeTransformers(carga_tokenizador(a.modelo, parche_total))
    else:
        tok = texto.abre(a.modelo, a.texto)
    m = abre(a.modelo, a.gemv, a.decode, a.lote, modo, a.remide)
    ref = np.load(a.compara) if a.compara else None
    if a.amplia:
        from intervencion import amplia
        for path in a.amplia:
            amplia(m, path)
    if parche_total is not None:
        aplica_parche(m, parche_total, a.edicion_lib)
        print("[parche] " + "; ".join(parche_total.resumen().splitlines()), file=sys.stderr)
    if a.edicion or a.sonda:
        from edicion import Edicion, Ganchos, Nucleos, mapa_qwen35
        g = Ganchos(m, mapa_qwen35(m), Nucleos(a.edicion_lib) if a.edicion else None)
        for p in a.edicion or ():
            ed = Edicion.carga(p)
            g.edita(ed)
            print(f"[edicion] {p}: " + "; ".join(ed.resumen().splitlines()), file=sys.stderr)
        if a.sonda:
            def muestra(x, w, salida):
                j = int(np.argmax(np.abs(x * w)))
                print(f"[sonda] {a.sonda} salida={salida:.7g} columna={j} x={x[j]:.7g} "
                      f"w={w[j]:.7g} producto={x[j] * w[j]:.7g}", file=sys.stderr, flush=True)

            try:
                nombre, fila = a.sonda.rsplit(":", 1)
                g.observa(nombre, int(fila), muestra)
            except (ValueError, KeyError) as error:
                ap.error(f"--sonda MATRIZ:FILA: {error}")
    elige = None
    if a.temperatura or a.presencia or a.top_k or a.top_p < 1:
        from muestreo import Muestreo
        elige = Muestreo(a.temperatura, a.top_p, a.top_k, a.presencia, a.semilla)
    mem = clave_pregunta = None
    mensajes = [{"role": "user", "content": a.prompt}]
    if a.memoria:
        from memoria import PLANTILLA, Memoria, clave
        mem = Memoria(a.memoria, a.memoria_lib, a.memoria_capa, m.dim, modelo=os.path.basename(a.modelo.rstrip("/")))
        tc = time.perf_counter()
        clave_pregunta = clave(m, tok.codifica(a.prompt), a.memoria_capa)
        tc = 1000 * (time.perf_counter() - tc)
        if a.recuerda:
            mem.añade(clave_pregunta, a.prompt, a.recuerda, "usuario")
        hallada, sim, us = mem.busca(clave_pregunta, a.memoria_umbral)
        print(f"[memoria] {len(mem)} entradas; clave en {tc:.1f} ms (capas 0..{a.memoria_capa - 1}), "
              f"búsqueda en {us:.0f} µs; más parecida {sim:.3f} (umbral {a.memoria_umbral})"
              + (f": usa «{hallada['pregunta']}»" if hallada else ": no se usa"), file=sys.stderr)
        if hallada:
            mensajes.insert(0, {"role": "system", "content": PLANTILLA.format(**hallada)})
    if ref is not None:
        ids, forzados = [int(t) for t in ref["prompt"]], [int(t) for t in ref["gen"]]
    elif a.crudo:
        ids, forzados = tok.codifica(a.prompt), None
    else:
        ids, forzados = tok.chat(mensajes, enable_thinking=a.piensa), None
    eos = {248044, 248046}
    t0 = time.perf_counter()
    if m.gdn_osir:  # en paneles: el prompt, por lotes
        m.prefill(ids[:-1])
        ids_paso = ids[-1:]
    else:
        ids_paso = ids
    for idx, t in enumerate(ids_paso):
        lg = m.paso(t, logits=(idx == len(ids_paso) - 1))
    t1 = time.perf_counter()
    salida, gen, pasos = [lg], [], []
    n = len(forzados) if forzados is not None else a.tokens
    calc = None
    if a.calculadora:
        # Bucle aparte para no tocar el de siempre: tras cada token con «=», la calculadora
        # puede escribir el resultado exacto de la cuenta que lo precede (engine/calculadora.py).
        from calculadora import Calculadora
        calc = Calculadora()
        while len(gen) < n:
            sig = elige(lg) if elige else int(np.argmax(lg))
            gen.append(sig)
            if sig in eos:
                break
            tp = time.perf_counter()
            lg = m.paso(sig)
            pasos.append(time.perf_counter() - tp)
            extra = calc.tras(tok.texto(gen)) if "=" in tok.texto([sig], False) else None
            for t in tok.codifica(extra) if extra else []:
                if len(gen) >= n:
                    break
                gen.append(t)
                lg = m.paso(t)
    for j in range(0 if calc is not None else n):
        sig = forzados[j] if forzados is not None else (elige(lg) if elige else int(np.argmax(lg)))
        gen.append(sig)
        if sig in eos:
            break
        tp = time.perf_counter()
        lg = m.paso(sig)
        pasos.append(time.perf_counter() - tp)
        salida.append(lg)
    t2 = time.perf_counter()
    if calc is not None:
        print(f"[calculadora] {calc.usos} cuentas: " + "; ".join(f"{e} = {r}" for e, r in calc.correcciones[:8]),
              file=sys.stderr)
    dice = tok.texto(gen)
    print(dice)
    if a.aprende and not a.recuerda:
        mem.añade(clave_pregunta, a.prompt, dice.strip(), "modelo")
        print(f"[memoria] respuesta guardada; {len(mem)} entradas", file=sys.stderr)
    print(f"[qwen35] prompt {len(ids)} tokens en {t1 - t0:.2f} s; {len(gen)} generados en {t2 - t1:.2f} s "
          f"({len(gen) / (t2 - t1):.2f} tokens/s, {1000 * (t2 - t1) / len(gen):.1f} ms/token; "
          f"mediana de un paso {1000 * float(np.median(pasos)):.1f} ms)")
    if ref is not None:
        r = ref["logits"]
        k = min(len(r), len(salida))
        o = np.array(salida[:k])
        err = np.abs(o - r[:k]).max(axis=1) / np.abs(r[:k]).max(axis=1)
        iguales = (o.argmax(1) == r[:k].argmax(1)).sum()
        top5 = np.mean([len(set(np.argsort(-o[j])[:5]) & set(np.argsort(-r[j])[:5])) for j in range(k)])
        print(f"[compara] {k} posiciones: argmax igual en {iguales}, top-5 en común {top5:.1f} de 5, "
              f"error relativo máximo {err.max():.2e} (mediana {np.median(err):.2e})")


if __name__ == "__main__":
    main()
