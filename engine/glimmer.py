"""Muse Glimmer 1.5 (texto) con los núcleos de OSIR, desde el INT4 oficial de Meta.

    osirc build-lib --threads=N --target=auto lib/llm/gemv.osir -o build/libllm_gemv.so
    osirc build-lib --threads=N --target=auto lib/llm/decode.osir -o build/libllm_decode.so
    python3 engine/glimmer_gpu.py --construye --hilos N      # opcional: el token entero en la GPU
    python3 engine/glimmer.py --modelo ~/modelos/glimmer-int4 "¿Qué es un compilador?"

Con la segunda biblioteca (--lote), la primera vez mide el token completo de cada forma (el
token entero en la GPU, si el modelo cabe; solo los productos; y todo en la CPU, si --gemv y
--decode son para la CPU, como las de osir-llm instalado) y se queda con la más rápida
(engine/automatico.py). --modo elige una a mano.

Los pesos (`meta-models/Muse-Glimmer-1.5-30B-INT4`, fragmentos 1 a 3) se leen con mmap tal
como vienen: códigos de 4 bits con escala y cero fraccionario en f16 por grupo de 256
(llm_linear_q4f). Con --target=auto y una GPU NVIDIA quedan residentes en la VRAM.

La arquitectura sigue a transformers (models/muse_glimmer/modeling_muse_glimmer.py):
- embedding con RMSNorm sin peso;
- 52 capas: 39 con ventana deslizante de 2048 y RoPE (θ = 5·10⁵), 13 globales sin RoPE
  (3, 7, 11...);
- en cada capa, cuatro RMSNorm con ganancia 1 + w (eps 1e-5 antes, 1e-8 después);
- atención GQA 32/2 de 128, con QK-Norm sin peso, q·3,87 y escala 1/√128, y la salida
  multiplicada por sigmoide(gate_proj(x)) antes de o_proj;
- MLP SwiGLU 6656 → 19968;
- RMSNorm final con peso, lm_head y 20·tanh(logits·0,196/20).

Las activaciones van en f32 y la caché KV en f16: es lo que hace la referencia (en bf16),
no el entrenamiento QAT con activaciones int8 y caché int4 en las capas globales.
"""

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import Q4F, dequant_q4f  # noqa: E402
from nucleos import GEMV, Decode  # noqa: E402
from pesos import Checkpoint  # noqa: E402
import preparado  # noqa: E402
from varias import coloca  # noqa: E402

LM = "model.language_model."


def bf16(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


class Glimmer:
    def __init__(self, modelo, gemv_lib, decode_lib, capas=None, residente=True, contexto=4096):
        self.g = GEMV(gemv_lib)
        self.d = Decode(decode_lib)
        t0 = time.time()
        c = self.lee(modelo, lambda originales: preparado.abre(modelo, decode_lib, originales), capas)
        self.unos = np.ones(self.dh, np.float32)
        self.unos_dim = np.ones(self.dim, np.float32)
        self.pre.espera()
        self.residente = False
        if residente:
            self.residente = self.g.residente(*self.matrices())
        print(f"[glimmer] {self.nl} capas cargadas en {time.time() - t0:.1f} s"
              f"{', residentes en la GPU' if self.residente else ''}", file=sys.stderr)

        # RoPE: inv_freq de transformers; cos y sin de la mitad (rotate_half repite las dos).
        # Los redondeos a 32 bits son los suyos, pero la potencia y los cosenos salen de los de 64: los de 32 de NumPy fallan en el último bit y
        # cambian con la máquina. Así son los mismos que en lib/llm/servidor.osir.
        g = (float(c["rope_parameters"]["rope_theta"]) ** (np.arange(0, self.dh, 2, dtype=np.float32) / np.float32(self.dh)).astype(np.float64)).astype(np.float32)
        f = (np.arange(contexto, dtype=np.float32)[:, None] * (np.float32(1) / g)[None, :]).astype(np.float64)
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)
        self.contexto = contexto
        self.reinicia()

    def lee(self, modelo, abre, capas=None):
        """Las medidas y los pesos. `abre(ficheros originales)` dice de dónde salen los tensores (preparado.py)."""
        with open(os.path.join(modelo, "config.json")) as f:
            cfg = json.load(f)
        self.cfg = c = cfg.get("text_config", cfg)
        self.ck = Checkpoint(modelo)
        self.pre = pre = abre(self.ck.ficheros())
        self.nl = c["num_hidden_layers"] if capas is None else capas
        self.h, self.hkv, self.dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.dim = c["hidden_size"]
        self.eps, self.post_eps = c["rms_norm_eps"], c["post_norm_eps"]
        self.ventana = c["sliding_window"]
        self.local = [t == "sliding_attention" for t in c["layer_types"]]
        self.theta = c["layer_rope_theta"]
        capas_mias = tuple(f"{LM}layers.{i}." for i in range(self.nl))
        if isinstance(pre, preparado.DelModelo):
            self.ck.adelanta(lambda n: n.startswith(("lm_head.", LM + "norm.", *capas_mias)))  # Del embedding solo se leen filas.
        self.embed = self.q4f(LM + "embed_tokens", aparte=True)
        self.lm_head = self.q4f("lm_head")
        self.norm = pre(LM + "norm", lambda: [bf16(self.ck.tensor(LM + "norm.weight"))])
        self.capas = []
        for i in range(self.nl):
            p = f"{LM}layers.{i}."
            gain = lambda n, p=p: pre(p + n, lambda: [(1.0 + bf16(self.ck.tensor(p + n + ".weight"))).astype(np.float32)])  # noqa: E731
            self.capas.append({
                "attn_in": self.junta([p + "self_attn." + n for n in ("q_proj", "k_proj", "v_proj", "gate_proj")]),
                "o": self.q4f(p + "self_attn.o_proj"),
                "mlp_in": self.junta([p + "mlp.gate_proj", p + "mlp.up_proj"]),
                "down": self.q4f(p + "mlp.down_proj"),
                "n_in": gain("input_layernorm"),
                "n_post_attn": gain("post_attention_layernorm"),
                "n_pre_ff": gain("pre_feedforward_layernorm"),
                "n_post_ff": gain("post_feedforward_layernorm"),
            })
        return c

    def matrices(self):
        """Los pesos que se dejan en la GPU."""
        return [self.lm_head] + [c[k] for c in self.capas for k in ("attn_in", "o", "mlp_in", "down")]

    def con(self, gemv_lib, decode_lib, residente=False):
        """El mismo modelo, con los pesos ya cargados y los núcleos de otras bibliotecas."""
        m = Glimmer.__new__(Glimmer)
        m.__dict__.update(self.__dict__)
        m.g, m.d = GEMV(gemv_lib), Decode(decode_lib)
        m.residente = residente and m.g.residente(*m.matrices(), repetidos=True)
        m.reinicia()
        return m

    def cierra(self, pesos=False):
        """Libera la GPU, si `pesos`: es lo único que esta forma tiene en ella."""
        if pesos and self.residente:
            self.g.suelta(*self.matrices())

    def q4f(self, nombre, aparte=False):
        return self.junta([nombre], aparte)

    def junta(self, nombres, aparte=False):
        """Varias proyecciones del mismo x en una sola matriz (una llamada en vez de varias)."""
        return self.pre("+".join(nombres), lambda: [Q4F(*(self.ck.tensor(f"{n}.weight_{p}") for p in ("packed", "scale", "offset"))) for n in nombres], aparte)

    def reinicia(self):
        shape = (self.contexto, self.hkv, self.dh)
        self.kc = [np.zeros(shape, np.float16) for _ in range(self.nl)]
        self.vc = [np.zeros(shape, np.float16) for _ in range(self.nl)]
        self.pos = 0

    def embed_row(self, token):
        m = self.embed
        fila = Q4F(qs=m.qs[token:token + 1], sc=m.sc[token:token + 1], zp=m.zp[token:token + 1])
        return dequant_q4f(fila)[0]

    def capa(self, i, h, pos):
        c, d, g = self.capas[i], self.d, self.g
        H, HKV, DH = self.h, self.hkv, self.dh
        x = d.rmsnorm(h, c["n_in"], self.eps)
        p = g.linear_q4f(x, c["attn_in"])
        q, k, v, gate = np.split(p, np.cumsum([H * DH, HKV * DH, HKV * DH]))
        q = d.rmsnorm(np.ascontiguousarray(q.reshape(H, DH)), self.unos, self.eps) * np.float32(self.cfg["qk_scale_factor"])
        k = d.rmsnorm(np.ascontiguousarray(k.reshape(HKV, DH)), self.unos, self.eps)
        if self.theta[i]:
            cs, sn = self.cos[pos:pos + 1], self.sin[pos:pos + 1]
            q = d.rope(q[None], cs, sn)[0]
            k = d.rope(k[None], cs, sn)[0]
        self.kc[i][pos] = k
        self.vc[i][pos] = v.reshape(HKV, DH)
        lo = max(0, pos + 1 - self.ventana) if self.local[i] else 0
        a = d.attention(np.ascontiguousarray(q, np.float32), self.kc[i][lo:pos + 1], self.vc[i][lo:pos + 1],
                        scale=DH ** -0.5)
        a = a.reshape(H * DH) * (1.0 / (1.0 + np.exp(-gate)))
        o = g.linear_q4f(np.ascontiguousarray(a, np.float32), c["o"])
        h = h + d.rmsnorm(o, c["n_post_attn"], self.post_eps)
        x = d.rmsnorm(h, c["n_pre_ff"], self.eps)
        gu = g.linear_q4f(x, c["mlp_in"])
        gg, uu = np.split(gu, 2)
        m = d.swiglu(np.ascontiguousarray(gg), np.ascontiguousarray(uu))
        dn = g.linear_q4f(m, c["down"])
        return (h + d.rmsnorm(dn, c["n_post_ff"], self.post_eps)).astype(np.float32)

    def paso(self, token, traza=None, logits=True):
        """Un token en la posición actual: devuelve los logits (vocabulario,). Con `traza`
        (una lista), añade el estado tras el embedding y tras cada capa."""
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        h = self.d.rmsnorm(self.embed_row(token), self.unos_dim, self.eps)
        if traza is not None:
            traza.append(h)
        for i in range(self.nl):
            h = self.capa(i, h, self.pos)
            if traza is not None:
                traza.append(h)
        self.pos += 1
        if not logits:
            return None
        h = self.d.rmsnorm(h, self.norm, self.eps)
        z = self.g.linear_q4f(h, self.lm_head) * np.float32(self.cfg["output_multiplier"])
        t = np.float32(self.cfg["final_logit_softcapping"])
        return np.tanh(z / t) * t

    def _capa_lote(self, i, h, filas):
        """`capa` con una fila por (secuencia, posición): los productos leen los pesos una vez
        por lote; la atención va fila a fila, porque cada una mira la caché de su secuencia."""
        c, d, g, T = self.capas[i], self.d, self.g, len(filas)
        H, HKV, DH = self.h, self.hkv, self.dh
        p = g.linear_q4f(d.rmsnorm(h, c["n_in"], self.eps), c["attn_in"])
        q, k, v, gate = np.split(p, np.cumsum([H * DH, HKV * DH, HKV * DH]), axis=1)
        q = d.rmsnorm(np.ascontiguousarray(q.reshape(T * H, DH)), self.unos, self.eps) * np.float32(self.cfg["qk_scale_factor"])
        k = d.rmsnorm(np.ascontiguousarray(k.reshape(T * HKV, DH)), self.unos, self.eps)
        q, k, v = q.reshape(T, H, DH), k.reshape(T, HKV, DH), v.reshape(T, HKV, DH)
        if self.theta[i]:
            pos = [p for _, p in filas]
            q, k = (d.rope(a, self.cos[pos], self.sin[pos]) for a in (q, k))
        a = np.empty((T, H, DH), np.float32)
        for t, (s, pos) in enumerate(filas):
            s.kc[i][pos], s.vc[i][pos] = k[t], v[t]
            lo = max(0, pos + 1 - self.ventana) if self.local[i] else 0
            a[t] = d.attention(q[t], s.kc[i][lo:pos + 1], s.vc[i][lo:pos + 1], scale=DH ** -0.5)
        a = a.reshape(T, H * DH) * (1.0 / (1.0 + np.exp(-gate)))
        h = h + d.rmsnorm(g.linear_q4f(np.ascontiguousarray(a, np.float32), c["o"]), c["n_post_attn"], self.post_eps)
        gu = g.linear_q4f(d.rmsnorm(h, c["n_pre_ff"], self.eps), c["mlp_in"])
        gg, uu = np.split(gu, 2, axis=1)
        dn = g.linear_q4f(d.swiglu(np.ascontiguousarray(gg), np.ascontiguousarray(uu)), c["down"])
        return (h + d.rmsnorm(dn, c["n_post_ff"], self.post_eps)).astype(np.float32)

    def avanza(self, entradas, con_logits):
        """Una fila por (`Secuencia`, token), de una o de varias conversaciones; las de una misma
        van en el orden del texto. Devuelve los logits de las filas `con_logits`, con los mismos
        bits que `paso`."""
        filas = coloca(entradas)
        h = self.d.rmsnorm(np.stack([self.embed_row(t) for _, t in entradas]), self.unos_dim, self.eps)
        for i in range(self.nl):
            h = self._capa_lote(i, h, filas)
        if not con_logits:
            return None
        h = self.d.rmsnorm(np.ascontiguousarray(h[con_logits]), self.norm, self.eps)
        z = self.g.linear_q4f(h, self.lm_head) * np.float32(self.cfg["output_multiplier"])
        t = np.float32(self.cfg["final_logit_softcapping"])
        return np.tanh(z / t) * t

    # --- Varios tokens de una vez (engine/especula.py) ---

    def embebe(self, tokens):
        """Filas del embedding sin la RMSNorm: lo que recibe el borrador DFlash."""
        m = self.embed
        t = np.asarray(tokens)
        return dequant_q4f(Q4F(qs=m.qs[t], sc=m.sc[t], zp=m.zp[t]))

    def cabeza(self, h):
        """lm_head sin escala ni tope."""
        return self.g.linear_q4f(np.ascontiguousarray(h, np.float32), self.lm_head)

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        """T tokens seguidos: los mismos logits que T llamadas a `paso`, (T, vocabulario),
        solo los del último con logits="ultimo" o None con False, y los estados a la salida
        de `capas`, (T, len(capas), D)."""
        T = len(tokens)
        if self.pos + T > self.contexto:
            raise ValueError("contexto lleno")
        h = self.d.rmsnorm(self.embebe(tokens), self.unos_dim, self.eps)
        ocultos = np.empty((T, len(capas), self.dim), np.float32)
        filas = [(self, self.pos + t) for t in range(T)]
        for i in range(self.nl):
            h = self._capa_lote(i, h, filas)
            for j, c in enumerate(capas):
                if c == i:
                    ocultos[:, j] = h
        self.pos += T
        if not logits:
            return None, ocultos
        h = h[-1:] if logits == "ultimo" else h
        t = np.float32(self.cfg["final_logit_softcapping"])
        z = self.cabeza(self.d.rmsnorm(np.ascontiguousarray(h), self.norm, self.eps)) * np.float32(self.cfg["output_multiplier"])
        return np.tanh(z / t) * t, ocultos

    def recorta(self, pos):
        """Olvida los tokens desde `pos`; la caché KV se vuelve a escribir encima."""
        if not 0 <= pos <= self.pos:
            raise ValueError(f"no se puede volver de {self.pos} a {pos}")
        self.pos = pos


class Secuencia:
    """La caché KV y la posición de una conversación, para `Glimmer.avanza`."""

    def __init__(self, m, contexto):
        if contexto > m.contexto:
            raise ValueError(f"se piden {contexto} posiciones y hay {m.contexto}")
        self.pos, self.contexto = 0, contexto
        self.kc, self.vc = ([np.zeros((contexto, m.hkv, m.dh), np.float16) for _ in range(m.nl)] for _ in range(2))

    def zonas(self):
        """Lo que sabe: (nombre, zona, si va por posiciones)."""
        return [(f"{n}{i}", z, True) for n, zs in (("k", self.kc), ("v", self.vc)) for i, z in enumerate(zs)]


def plantilla(modelo, mensajes):
    """La plantilla de chat del modelo, con transformers (usa extensiones de Jinja suyas,
    como `{% generation %}`)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(modelo)
    return tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)


def abre(modelo, gemv, decode, lote, modo="auto", remide=False, contexto=4096):
    """El modelo en la forma pedida. `gemv` y `decode` pueden ser solo para la CPU; `lote` es la
    biblioteca del token entero en la GPU. Sin ella no hay nada que elegir."""
    if not os.path.exists(lote):
        if modo == "gpu":
            raise SystemExit(f"glimmer: falta {lote}: python3 engine/glimmer_gpu.py --construye")
        return Glimmer(modelo, gemv, decode, contexto=contexto)
    import automatico
    from glimmer_gpu import GlimmerGPU
    solo_cpu = os.path.exists(gemv) and os.path.exists(decode) and not automatico.reparte(gemv)
    if modo == "cpu" and not solo_cpu:
        raise SystemExit(f"glimmer: --modo cpu pide {gemv} y {decode} compiladas con --target=cpu")
    if modo == "gpu":
        return GlimmerGPU(modelo, lote, contexto=contexto)
    if modo != "auto":
        libs = (gemv, decode) if modo == "cpu" else (lote, lote)
        return Glimmer(modelo, *libs, contexto=contexto)
    g = automatico.gpu(ctypes.CDLL(lote))
    # Los pesos se leen una vez: las demás formas son el mismo modelo con otros núcleos.
    m = Glimmer(modelo, *((gemv, decode) if solo_cpu else (lote, lote)), contexto=contexto, residente=False)

    def entero():
        e = GlimmerGPU.desde(m, lote)
        falta = e.motor.bytes_gpu()
        if not automatico.cabe(falta, g):
            raise automatico.NoCabe(falta)
        return e

    formas = {}
    if g is not None:
        formas = {"gpu": entero, "productos": lambda: m.con(lote, lote, residente=True)}
    if solo_cpu or g is None:
        formas["cpu"] = lambda: m
    libs = (lote, gemv, decode) if solo_cpu else (lote,)
    return automatico.abre(formas, g, libs, modelo, remide, contexto=contexto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/glimmer-int4"))
    ap.add_argument("--gemv", default="build/libllm_gemv.so")
    ap.add_argument("--decode", default="build/libllm_decode.so")
    ap.add_argument("--lote", default="build/libllm_lote" + (".dylib" if sys.platform == "darwin" else ".so"),
                    help="biblioteca del token entero en la GPU (glimmer_gpu.py --construye)")
    ap.add_argument("--modo", choices=("auto", "gpu", "productos", "cpu"), default="auto",
                    help="auto: la forma más rápida, medida; gpu: el token entero; productos: solo los productos de matrices")
    ap.add_argument("--remide", action="store_true", help="con --modo auto, vuelve a medir aunque haya una medida guardada")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--borrador", help="directorio de un borrador DFlash (bf16 o INT4): decodificación especulativa")
    ap.add_argument("--huecos", type=int, help="tokens que propone el borrador en cada pasada; 0, sin borrador. "
                    "Por defecto, 3 con el token entero en la GPU y, si no, el bloque entero")
    ap.add_argument("--crudo", action="store_true", help="sin plantilla de chat")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.modelo, "tokenizer.json"))
    texto = a.prompt if a.crudo else plantilla(a.modelo, [{"role": "user", "content": a.prompt}])
    ids = tok.encode(texto, add_special_tokens=False).ids
    gen = json.load(open(os.path.join(a.modelo, "generation_config.json")))
    eos = gen.get("eos_token_id", [])
    eos = set(eos if isinstance(eos, list) else [eos])
    m = abre(a.modelo, a.gemv, a.decode, a.lote, a.modo, a.remide)
    if a.borrador:
        import dflash
        from especula import especula
        b = dflash.abre(a.borrador, m)
        t0 = time.time()
        k = getattr(b, "huecos", None) if a.huecos is None else a.huecos
        salida, med = especula(m, b, ids, a.tokens, eos=eos, k=k)
        s = time.time() - t0
        print(tok.decode([t for t in salida if t not in eos]))
        print(f"[glimmer] prompt {len(ids)} y {len(salida)} generados en {s:.2f} s con borrador; "
              f"{np.mean(med['aceptados'] or [0]):.2f} tokens por pasada", file=sys.stderr)
        return
    t0 = time.time()
    for idx, t in enumerate(ids):
        logits = m.paso(t, logits=(idx == len(ids) - 1))
    t1 = time.time()
    salida = []
    for _ in range(a.tokens):
        t = int(np.argmax(logits))
        if t in eos:
            break
        salida.append(t)
        print(tok.decode([t]), end="", flush=True)
        logits = m.paso(t)
    t2 = time.time()
    print(file=sys.stderr)
    print(f"[glimmer] prompt {len(ids)} tokens en {t1 - t0:.2f} s; {len(salida)} generados en {t2 - t1:.2f} s"
          f" ({len(salida) / max(t2 - t1, 1e-9):.2f} tokens/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
