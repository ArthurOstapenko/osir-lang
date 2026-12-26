"""Qwen4-35B-A3B (texto) con los núcleos de OSIR, desde los pesos cuantizados por
engine/qwen4_cuantiza.py.

    osirc build-lib --threads=N --target=auto lib/llm/gemv.osir -o build/libllm_gemv.so
    osirc build-lib --threads=N --target=auto lib/llm/decode.osir -o build/libllm_decode.so
    python3 engine/qwen4_cuantiza.py --modelo ~/modelos/qwen4 --salida ~/modelos/qwen4-q4f
    python3 engine/qwen4.py "¿Qué es un compilador?"

La arquitectura sigue a transformers (models/qwen4_moe/modeling_qwen4_moe.py):
- 4 corrientes residuales (conexiones hiper, hc_count = 4): el embedding se repite en las 4;
  antes de cada bloque, Qwen4MoeTextGatedResidual mezcla las 4 en una entrada y da cuánto
  de la salida vuelve a cada corriente; al final, otra mezcla sin vuelta y lm_head (no hay
  RMSNorm final aparte);
- 40 capas: 30 Gated DeltaNet (atención lineal: convolución causal de 4, regla delta con
  decaimiento, 16 cabezas de clave y 32 de valor de 128) y 10 de atención completa (3, 7,
  ...: GQA 16/2 de 256, QK-Norm, RoPE en la cuarta parte de cada cabeza, θ = 10⁷, salida
  por sigmoide de una puerta);
- MoE en todas: 256 expertos de 512, 8 por token con los pesos del softmax renormalizados,
  más un experto compartido con puerta sigmoide;
- PLE en la capa 1: embeddings de bigramas y trigramas por hash (16 tablas de ~10⁷ filas)
  que entran en las 4 corrientes con una puerta y una convolución dilatada.

Con texto, las tres posiciones de M-RoPE son iguales y M-RoPE es RoPE. El indexador QSA de
la atención completa elige 2048 tokens por bloques de 4 más el bloque incompleto: con 2051
tokens o menos los elige todos, y la atención es la causal completa. Por eso el contexto
llega a 2048 y el indexador no se calcula.

Activaciones en f32, caché KV en f16 y estado de la DeltaNet en f32.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import Q4F, dequant_q4f  # noqa: E402
from nucleos import GEMV, Decode, vecmat  # noqa: E402
from pesos import Checkpoint  # noqa: E402

LM = "model.language_model."
CONTEXTO_EXACTO = 2051  # hasta aquí el indexador elige todos los tokens


def bf16(a):
    return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)


def sigmoid(x):
    # Sin desbordar exp: e^-|x| ≤ 1.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)).astype(np.float32)


def silu(x):
    return (x * sigmoid(x)).astype(np.float32)


def rms(x, eps):
    """RMSNorm sin peso por filas (la última dimensión)."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))


def peso_efectivo(ck, q4f, nombre):
    """Un tensor del checkpoint tal como lo usa OSIR, en float32: las partes de una matriz
    Q4F, descuantizadas; el resto, de bf16 (o tal cual si no es bf16). Para la referencia de
    compara_qwen4.py."""
    global _PARTES
    if _PARTES is None or _PARTES[0] != q4f:
        man = json.load(open(os.path.join(q4f, "q4f.json")))["matrices"]
        _PARTES = (q4f, {p: (m, partes) for m, partes in man for p in partes})
    forma = ck.shape(nombre)
    if nombre in _PARTES[1]:
        m, partes = _PARTES[1][nombre]
        o = 0
        for p in partes:
            filas = int(np.prod(ck.shape(p)[:-1]))
            if p == nombre:
                b = os.path.join(q4f, m)
                r = slice(o, o + filas)
                mq = Q4F(qs=np.load(b + ".qs.npy", mmap_mode="r")[r], sc=np.load(b + ".sc.npy", mmap_mode="r")[r],
                         zp=np.load(b + ".zp.npy", mmap_mode="r")[r])
                return dequant_q4f(mq).reshape(forma)
            o += filas
    t = ck.tensor(nombre)
    return bf16(t).reshape(forma) if ck.dtype(nombre) == "BF16" else np.array(t)


_PARTES = None


class Qwen4:
    def __init__(self, modelo, q4f, gemv_lib, decode_lib, capas=None, residente=True, contexto=2048):
        cfg = json.load(open(os.path.join(modelo, "config.json")))
        self.cfg = c = cfg.get("text_config", cfg)
        if contexto > CONTEXTO_EXACTO:
            raise ValueError(f"sin indexador QSA, el contexto exacto llega a {CONTEXTO_EXACTO}")
        self.ck = Checkpoint(modelo)
        self.dir = q4f
        self.partes = {n: p for n, p in json.load(open(os.path.join(q4f, "q4f.json")))["matrices"]}
        self.g = GEMV(gemv_lib)
        self.d = Decode(decode_lib)
        self.nl = c["num_hidden_layers"] if capas is None else capas
        self.tipos = c["layer_types"]
        self.dim, self.hc = c["hidden_size"], c["hc_count"]
        self.eps = c["rms_norm_eps"]
        self.h, self.hkv, self.dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.rot = int(self.dh * c["partial_rotary_factor"])
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.ne, self.topk = c["num_experts"], c["num_experts_per_tok"]
        self.fe = c["moe_intermediate_size"]
        self.eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]

        t0 = time.time()
        self.embed = self.ck.tensor(LM + "embed_tokens.weight")
        self.lm_head = self.q("lm_head")
        self.mezcla = self.hyper(LM + "hyper_connection_mixer.", inyecta=False)
        self.capas = []
        q4f_res = [self.lm_head, self.mezcla["down"], self.mezcla["up"]]
        bf_res = []
        for i in range(self.nl):
            p = f"{LM}layers.{i}."
            L = {"ah": self.hyper(p + "attn_hyper_connection."), "mh": self.hyper(p + "mlp_hyper_connection.")}
            if self.tipos[i] == "linear_attention":
                a = p + "linear_attn."
                L.update(qkvz=self.q(a + "in_proj_qkvz"), out=self.q(a + "out_proj"),
                         ba=self.bfm([a + "in_proj_b.weight", a + "in_proj_a.weight"]),
                         conv=bf16(self.ck.tensor(a + "conv1d.weight"))[:, 0, :].T.copy(),
                         A=-np.exp(bf16(self.ck.tensor(a + "A_log"))), dt=bf16(self.ck.tensor(a + "dt_bias")),
                         norm=bf16(self.ck.tensor(a + "norm.weight")))
                q4f_res += [L["qkvz"], L["out"]]
                bf_res.append(L["ba"])
            else:
                a = p + "self_attn."
                L.update(qkv=self.q(a + "qkv"), o=self.q(a + "o_proj"),
                         qn=1 + bf16(self.ck.tensor(a + "q_norm.weight")), kn=1 + bf16(self.ck.tensor(a + "k_norm.weight")))
                q4f_res += [L["qkv"], L["o"]]
            m = p + "mlp."
            L.update(router=self.bfm([m + "gate.weight", m + "shared_expert_gate.weight"]),
                     gu=self.q(m + "experts.gate_up_proj"), dn=self.q(m + "experts.down_proj"),
                     sgu=self.q(m + "shared_expert.gate_up"), sdn=self.q(m + "shared_expert.down_proj"))
            q4f_res += [L["gu"], L["dn"], L["sgu"], L["sdn"]]
            bf_res.append(L["router"])
            if i + 1 in c["ple_layer_ids"]:
                e = p + "ple."
                pe = e + "ple_embedding."
                L["ple"] = {
                    "kv": self.q(e + "key_value_proj"),
                    "nk": (1 + bf16(self.ck.tensor(e + "norm_key.weight"))).reshape(self.hc, self.dim),
                    "nq": (1 + bf16(self.ck.tensor(e + "norm_query.weight"))).reshape(self.hc, self.dim),
                    "nc": (1 + bf16(self.ck.tensor(e + "norm_conv.weight"))).reshape(self.hc, self.dim),
                    "conv": bf16(self.ck.tensor(e + "conv1d.weight"))[:, 0, :].T.copy(),  # (4, hc·dim)
                    "mult": [int(v) for v in self.ck.tensor(pe + "layer_multipliers")],
                    "vs": [int(v) for v in self.ck.tensor(pe + "ngram_heads_vocab_sizes")],
                    "off": [int(v) for v in self.ck.tensor(pe + "ngram_heads_offsets")],
                    "tablas": [self.ck.tensor(f"{pe}ngram_embedding.shard_{s}.weight") for s in range(c["split_ngram_parts"])],
                }
                q4f_res.append(L["ple"]["kv"])
            self.capas.append(L)
            for h in ("ah", "mh"):
                q4f_res += [L[h]["down"], L[h]["up"]]
        self.residente = False
        if residente:
            self.residente = self.g.residente(*q4f_res, *bf_res)
        print(f"[qwen4] {self.nl} capas en {time.time() - t0:.1f} s"
              f"{', residentes en la GPU' if self.residente else ''}", file=sys.stderr)

        inv = 1.0 / (c["rope_parameters"]["rope_theta"] ** (np.arange(0, self.rot, 2, dtype=np.float32) / self.rot))
        f = np.arange(contexto, dtype=np.float32)[:, None] * inv[None, :]
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)
        self.contexto = contexto
        self.reinicia()

    # --- pesos ---

    def q(self, nombre):
        b = os.path.join(self.dir, nombre)
        return Q4F(qs=np.load(b + ".qs.npy", mmap_mode="r"), sc=np.load(b + ".sc.npy", mmap_mode="r"),
                   zp=np.load(b + ".zp.npy", mmap_mode="r"))

    def bfm(self, nombres):
        """Matrices bf16 (bits en uint16) juntas por filas, para llm_linear_bf16."""
        return np.ascontiguousarray(np.concatenate([np.asarray(self.ck.tensor(n)) for n in nombres]))

    def hyper(self, p, inyecta=True):
        h = {"n": (1 + bf16(self.ck.tensor(p + "hc_norm.weight"))).reshape(self.hc, self.dim),
             "down": self.q(p + "input_mix_weight_down"), "up": self.q(p + "input_mix_weight_up")}
        if inyecta:
            h["iny"] = bf16(self.ck.tensor(p + "block_inject_weight.weight"))
        return h

    def peso(self, nombre):
        return peso_efectivo(self.ck, self.dir, nombre)

    # --- estado ---

    def reinicia(self):
        self.pos = 0
        self.tokens = []
        self.kc, self.vc, self.S, self.cs = {}, {}, {}, {}
        for i in range(self.nl):
            if self.tipos[i] == "linear_attention":
                self.S[i] = np.zeros((self.nv, self.dk, self.dv), np.float32)
                self.cs[i] = np.zeros((3, 2 * self.nk * self.dk + self.nv * self.dv), np.float32)
            else:
                self.kc[i] = np.zeros((self.contexto, self.hkv, self.dh), np.float16)
                self.vc[i] = np.zeros((self.contexto, self.hkv, self.dh), np.float16)
        self.ple_cs = np.zeros((9, self.hc * self.dim), np.float32)  # entradas t-9 .. t-1 de la conv. dilatada

    # --- bloques ---

    def mezcla_hiper(self, H, w):
        """Qwen4MoeTextGatedResidual: (entrada del bloque, H, pesos de vuelta o None)."""
        hn = rms(H, self.eps) * w["n"]
        x = hn.reshape(-1)
        d = self.g.linear_q4f(x, w["down"])
        u = sigmoid(self.g.linear_q4f(silu(d / np.float32(self.hc)), w["up"])).reshape(self.hc, self.dim)
        m = np.ascontiguousarray((u * hn).mean(axis=0), np.float32)
        if "iny" not in w:
            return m, H, None
        return m, H, 2 * sigmoid((w["iny"] @ x) / np.float32(self.hc))

    def delta_net(self, i, x):
        L, g = self.capas[i], self.g
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        qkvz = g.linear_q4f(x, L["qkvz"])
        cdim = 2 * nk * dk + nv * dv
        qkv, z = qkvz[:cdim], qkvz[cdim:]
        ba = g.linear_bf16(x, L["ba"])
        b, a = ba[:nv], ba[nv:]
        ventana = np.concatenate([self.cs[i], qkv[None]])  # x[t-3], .., x[t]
        self.cs[i] = ventana[1:]
        y = silu((ventana * L["conv"]).sum(axis=0))
        q = y[:nk * dk].reshape(nk, dk)
        k = y[nk * dk:2 * nk * dk].reshape(nk, dk)
        v = y[2 * nk * dk:].reshape(nv, dv)
        rep = nv // nk
        q = np.repeat(q, rep, axis=0)
        k = np.repeat(k, rep, axis=0)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6)) / np.float32(np.sqrt(dk))
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
        beta = sigmoid(b)
        sp = np.logaddexp(0, a + L["dt"]).astype(np.float32)  # softplus
        decae = np.exp(L["A"] * sp).astype(np.float32)
        S = self.S[i]
        S *= decae[:, None, None]
        kv = vecmat(k, S)
        delta = (v - kv) * beta[:, None]
        S += k[:, :, None] * delta[:, None, :]
        o = vecmat(q, S)
        o = rms(o, self.eps) * L["norm"] * sigmoid(z.reshape(nv, dv))
        return g.linear_q4f(np.ascontiguousarray(o.reshape(-1), np.float32), L["out"])

    def atencion(self, i, x, pos):
        L, g, d = self.capas[i], self.g, self.d
        H, HKV, DH, R = self.h, self.hkv, self.dh, self.rot
        p = g.linear_q4f(x, L["qkv"])
        qg = p[:H * 2 * DH].reshape(H, 2 * DH)
        q, gate = qg[:, :DH], qg[:, DH:].reshape(-1)
        k = p[H * 2 * DH:H * 2 * DH + HKV * DH].reshape(HKV, DH)
        v = p[H * 2 * DH + HKV * DH:].reshape(HKV, DH)
        q = rms(q, self.eps) * L["qn"]
        k = rms(k, self.eps) * L["kn"]
        cs, sn = self.cos[pos:pos + 1], self.sin[pos:pos + 1]
        q[:, :R] = d.rope(np.ascontiguousarray(q[None, :, :R]), cs, sn)[0]
        k[:, :R] = d.rope(np.ascontiguousarray(k[None, :, :R]), cs, sn)[0]
        self.kc[i][pos] = k
        self.vc[i][pos] = v
        a = d.attention(np.ascontiguousarray(q, np.float32), self.kc[i][:pos + 1], self.vc[i][:pos + 1],
                        scale=DH ** -0.5)
        a = a.reshape(-1) * sigmoid(gate)
        return g.linear_q4f(np.ascontiguousarray(a, np.float32), L["o"])

    def moe(self, i, x):
        L, g = self.capas[i], self.g
        r = g.linear_bf16(x, L["router"])
        lg, sg = r[:self.ne], r[self.ne]
        pr = np.exp(lg - lg.max())
        pr /= pr.sum()
        sel = np.argsort(-pr, kind="stable")[:self.topk]
        w = pr[sel] / pr[sel].sum()
        sel = sel.astype(np.uint32)
        gu = g.linear_q4f_sel(x, L["gu"], sel, 2 * self.fe)
        h = np.ascontiguousarray(silu(gu[:, :self.fe]) * gu[:, self.fe:], np.float32)
        dn = g.linear_q4f_sel(h, L["dn"], sel, self.dim)
        out = w.astype(np.float32) @ dn
        sgu = g.linear_q4f(x, L["sgu"])
        hs = np.ascontiguousarray(silu(sgu[:self.fe]) * sgu[self.fe:], np.float32)
        return out + sigmoid(sg) * g.linear_q4f(hs, L["sdn"])

    def ngramas(self, P):
        """Los 16 índices de n-gramas del token actual (bigramas y trigramas por hash)."""
        t = self.tokens
        n = len(t)
        # El token en la posición p - s vale si no hay un eos en [p - s, p - 1]; antes del
        # principio y tras un eos, cuenta como eos.
        s1 = t[n - 2] if n >= 2 and t[n - 2] != self.eos else self.eos
        s2 = t[n - 3] if n >= 3 and s1 != self.eos and t[n - 3] != self.eos else self.eos
        m = P["mult"]
        big = (t[-1] * m[0]) ^ (s1 * m[1])
        tri = big ^ (s2 * m[2])
        hpn = self.cfg["heads_per_ngram"]
        ids = [big % P["vs"][h] + P["off"][h] for h in range(hpn)]
        ids += [tri % P["vs"][h] + P["off"][h] for h in range(hpn, 2 * hpn)]
        return ids

    def ple(self, P, H):
        filas = P["tablas"][0].shape[0]
        emb = np.concatenate([bf16(P["tablas"][j // filas][j % filas]) for j in self.ngramas(P)])
        kv = self.g.linear_q4f(np.ascontiguousarray(emb, np.float32), P["kv"])
        hcd = self.hc * self.dim
        key = rms(kv[:hcd].reshape(self.hc, self.dim), self.eps) * P["nk"]
        val = kv[hcd:]
        qn = rms(H, self.eps) * P["nq"]
        gate = (key * qn).sum(-1) / np.float32(np.sqrt(self.dim))
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = sigmoid(gate)[:, None] * val[None, :]
        gvn = (rms(gv, self.eps) * P["nc"]).reshape(-1)
        # Conv. causal con dilatación 3: x[t-9], x[t-6], x[t-3], x[t].
        ventana = np.concatenate([self.ple_cs, gvn[None]])
        self.ple_cs = ventana[1:]
        conv = silu((ventana[[0, 3, 6, 9]] * P["conv"]).sum(axis=0))
        return H + (gv.reshape(-1) + conv).reshape(self.hc, self.dim)

    def paso(self, token, traza=None, logits=True):
        """Un token en la posición actual: devuelve los logits (vocabulario,). Con `traza`
        (una lista), añade las 4 corrientes tras el embedding y tras cada capa."""
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        self.tokens.append(int(token))
        H = np.tile(bf16(self.embed[token]), (self.hc, 1)).astype(np.float32)
        if traza is not None:
            traza.append(H.reshape(-1).copy())
        for i in range(self.nl):
            L = self.capas[i]
            if "ple" in L:
                H = self.ple(L["ple"], H)
            x, H0, iny = self.mezcla_hiper(H, L["ah"])
            o = self.delta_net(i, x) if self.tipos[i] == "linear_attention" else self.atencion(i, x, self.pos)
            H = H0 + iny[:, None] * o[None, :]
            x, H0, iny = self.mezcla_hiper(H, L["mh"])
            H = H0 + iny[:, None] * self.moe(i, x)[None, :]
            H = H.astype(np.float32)
            if traza is not None:
                traza.append(H.reshape(-1).copy())
        self.pos += 1
        if not logits:
            return None
        x, _, _ = self.mezcla_hiper(H, self.mezcla)
        return self.g.linear_q4f(x, self.lm_head)


def tokenizador(modelo):
    """El tokenizador de `tokenizer-compat/` (tokenizer.json y la plantilla Jinja), que no
    pide ejecutar el código del repositorio."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(modelo, "tokenizer-compat"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen4"))
    ap.add_argument("--q4f", default=os.path.expanduser("~/modelos/qwen4-q4f"))
    ap.add_argument("--gemv", default="build/libllm_gemv.so")
    ap.add_argument("--decode", default="build/libllm_decode.so")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--crudo", action="store_true", help="sin plantilla de chat")
    ap.add_argument("--piensa", action="store_true", help="deja que la plantilla abra el razonamiento")
    ap.add_argument("--experto", action="append", default=[], metavar="NPZ")
    ap.add_argument("--activacion", action="append", default=[], metavar="CAPA:ID:silu|relu|tanh")
    ap.add_argument("--redirige", action="append", default=[], metavar="CAPA:ORIGEN:DESTINO")
    ap.add_argument("--ver-expertos", action="store_true")
    ap.add_argument("--parche", action="append", default=[], metavar="NPZ",
                    help="aplica un parche universal (expertos, activaciones, redirecciones; repetible)")
    ap.add_argument("--edicion-lib", default=f"build/libllm_edicion{'.dylib' if sys.platform == 'darwin' else '.so'}")
    a = ap.parse_args()
    tok = tokenizador(a.modelo)
    if a.crudo:
        texto = a.prompt
    else:
        texto = tok.apply_chat_template([{"role": "user", "content": a.prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=a.piensa)
    ids = tok.encode(texto, add_special_tokens=False)
    gen = json.load(open(os.path.join(a.modelo, "generation_config.json")))
    eos = gen.get("eos_token_id", [])
    eos = set(eos if isinstance(eos, list) else [eos])
    m = Qwen4(a.modelo, a.q4f, a.gemv, a.decode)
    muestra = None
    if a.ver_expertos:
        def muestra(i, sel, ids, w):
            print(f"[expertos] capa={i} selección={sel} destino={ids} pesos={w}", file=sys.stderr)
    if a.parche:
        from parche import aplica_parche, combina_parches
        total = combina_parches(a.parche)
        if a.experto or a.activacion or a.redirige:
            from intervencion import carga_mlp
            for ruta in a.experto:
                capa, gate, up, down, router = carga_mlp(ruta, m.dim)
                if router is None:
                    raise ValueError(f"{ruta}: el experto necesita router")
                total.añade_experto(capa, gate, up, down, router)
            for spec in a.activacion:
                c, eid, act = spec.split(":")
                total.pon_activacion(int(c), int(eid), act)
            for spec in a.redirige:
                c, orig, dest = map(int, spec.split(":"))
                total.pon_redireccion(c, orig, dest)
        aplica_parche(m, total, lib=a.edicion_lib, observa_expertos=muestra)
        print("[parche] " + "; ".join(total.resumen().splitlines()), file=sys.stderr)
    elif a.experto or a.activacion or a.redirige or a.ver_expertos:
        from intervencion import expertos
        expertos(m, a.experto, a.activacion, a.redirige, muestra)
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
    print(f"[qwen4] prompt {len(ids)} tokens en {t1 - t0:.2f} s; {len(salida)} generados en {t2 - t1:.2f} s"
          f" ({len(salida) / max(t2 - t1, 1e-9):.2f} tokens/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
