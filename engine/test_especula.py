"""Decodificación especulativa y borradores DFlash, con modelos pequeños al azar.

    osirc build-lib --threads=N lib/llm/gemv.osir -o build/libllm_gemv.dylib
    osirc build-lib --threads=N lib/llm/decode.osir -o build/libllm_decode.dylib
    python3 engine/test_especula.py [--modelo ~/modelos/qwen35-08b-osir]

La red del borrador se compara con otra escrita aparte en torch, que no usa caché: en cada
pasada recalcula todo el contexto. Con `--modelo` comprueba también Qwen3.5 de verdad.
"""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import dequant_q4f, quantize_q4f  # noqa: E402
from dflash import DFlash, bf16  # noqa: E402
from especula import Copia, ModeloMenor, especula  # noqa: E402
from glimmer import LM, Glimmer  # noqa: E402
from muestreo import Muestreo, genera  # noqa: E402
from pesos import escribe_safetensors  # noqa: E402

RNG = np.random.default_rng(23)
V, D = 512, 256  # vocabulario y ancho


def a_bf16(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def azar(*forma, escala=1.0):
    return (RNG.standard_normal(forma) * escala / np.sqrt(forma[-1])).astype(np.float32)


def guarda(directorio, cfg, matrices, vectores, q4):
    """Un modelo en disco: matrices en INT4 de Meta o en bf16, y vectores en bf16."""
    t = {n: a_bf16(v) for n, v in vectores.items()}
    for n, m in matrices.items():
        if q4:
            q = quantize_q4f(m)
            t |= {n + ".weight_packed": q.qs, n + ".weight_scale": q.sc, n + ".weight_offset": q.zp}
        else:
            t[n + ".weight"] = a_bf16(m)
    os.makedirs(directorio, exist_ok=True)
    escribe_safetensors(os.path.join(directorio, "model.safetensors"), t)
    with open(os.path.join(directorio, "config.json"), "w") as f:
        json.dump(cfg, f)


def glimmer(directorio, libs, capas=4, ventana=6, forma=(4, 2, 64)):
    h, hkv, dh = forma
    c = {"num_hidden_layers": capas, "num_attention_heads": h, "num_key_value_heads": hkv, "head_dim": dh, "hidden_size": D,
         "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "sliding_window": ventana, "qk_scale_factor": 3.87,
         "layer_types": ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(capas)],
         "layer_rope_theta": [0 if i % 4 == 3 else 5e5 for i in range(capas)], "rope_parameters": {"rope_theta": 5e5},
         "output_multiplier": 1.5, "final_logit_softcapping": 20.0}
    ms = {LM + "embed_tokens": azar(V, D, escala=4), "lm_head": azar(V, D, escala=4)}
    vs = {LM + "norm.weight": 1 + azar(D)}
    for i in range(capas):
        p = f"{LM}layers.{i}."
        ms |= {p + "self_attn." + n: azar(k * dh, D) for n, k in (("q_proj", h), ("k_proj", hkv), ("v_proj", hkv), ("gate_proj", h))}
        ms |= {p + "self_attn.o_proj": azar(D, h * dh), p + "mlp.gate_proj": azar(2 * D, D), p + "mlp.up_proj": azar(2 * D, D),
               p + "mlp.down_proj": azar(D, 2 * D)}
        vs |= {f"{p}{n}_layernorm.weight": azar(D) for n in ("input", "post_attention", "pre_feedforward", "post_feedforward")}
    guarda(directorio, {"text_config": c}, ms, vs, True)
    return Glimmer(directorio, *libs, contexto=256)


def borrador(directorio, m, v2=True, q4=True, capas=2, ventana=7, bloque=6, forma=(4, 2, 64), rango=8, top=5, **extra):
    (h, hkv, dh), grupo, nucleo = forma, 16, 2
    fuentes = [0, 2]
    d = {"block_size": bloque, "mask_token_id": V - 1, "target_layer_ids": fuentes, **extra}
    if v2:
        d |= {"conv_kernel_size": nucleo, "conv_group_size": grupo, "selector_rank": rango, "selector_top_k": top}
    c = {"architectures": ["DFlash2DraftModel" if v2 else "DFlashDraftModel"], "num_hidden_layers": capas, "num_attention_heads": h,
         "num_key_value_heads": hkv, "head_dim": dh, "hidden_size": D, "rms_norm_eps": 1e-5, "is_causal": False,
         "layer_types": ["sliding_attention"] * (capas - 1) + ["full_attention"], "sliding_window": ventana,
         "rope_parameters": {"rope_theta": 5e5}, "dflash_config": d}
    ms, otras = {"fc": azar(D, len(fuentes) * D)}, {}
    vs = {"hidden_norm.weight": 1 + azar(D), "norm.weight": 1 + azar(D)}
    for i in range(capas):
        p = f"layers.{i}."
        ms |= {p + "self_attn." + n: azar(k * dh, D) for n, k in (("q_proj", h), ("k_proj", hkv), ("v_proj", hkv))}
        ms |= {p + "self_attn.o_proj": azar(D, h * dh), p + "mlp.gate_proj": azar(2 * D, D), p + "mlp.up_proj": azar(2 * D, D),
               p + "mlp.down_proj": azar(D, 2 * D)}
        vs |= {p + "self_attn.q_norm.weight": 1 + azar(dh), p + "self_attn.k_norm.weight": 1 + azar(dh),
               p + "input_layernorm.weight": 1 + azar(D), p + "post_attention_layernorm.weight": 1 + azar(D)}
        for lado in ("attention", "mlp") if v2 else ():
            vs[f"{p}{lado}_conv.base_kernel"] = azar(2, nucleo, D, escala=8)
            otras[f"{p}{lado}_conv.kernel_projection.weight"] = azar(2 * nucleo * D // grupo, D)
    if v2:
        otras |= {"candidate_selector.hidden_projection.weight": azar(rango, D, escala=3),
                  "candidate_selector.predecessor_codebook": azar(V, rango, escala=3),
                  "candidate_selector.successor_codebook": azar(V, rango, escala=3)}
    guarda(directorio, c, ms, vs | otras, q4)
    return DFlash(directorio, m.g, m.embebe, m.cabeza, m.contexto), c


def pon(directorio, **claves):
    """Cambia el config.json de un modelo ya escrito."""
    ruta = os.path.join(directorio, "config.json")
    with open(ruta) as f:
        c = json.load(f)
    with open(ruta, "w") as f:
        json.dump(c | claves, f)


def referencia(b, c, m, ocultos, ancla, k):
    """Los k tokens del borrador, sin caché y en torch: todo el contexto en cada llamada."""
    import torch
    F = torch.nn.functional
    d = c["dflash_config"]
    H, G, DH, n0 = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], len(ocultos)
    cruda = lambda n: torch.from_numpy(bf16(b.ck.tensor(n)).copy())  # noqa: E731

    def w(n):
        if n + ".weight_packed" in b.ck.names():
            from cuantiza import Q4F
            return torch.from_numpy(dequant_q4f(Q4F(*(b.ck.tensor(f"{n}.weight_{p}") for p in ("packed", "scale", "offset")))))
        return cruda(n + ".weight")

    def norma(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + c["rms_norm_eps"]) * g
    pos = torch.arange(n0 + k + 1, dtype=torch.float32)
    ang = torch.outer(pos, c["rope_parameters"]["rope_theta"] ** (-torch.arange(0, DH, 2).float() / DH))
    giro = torch.polar(torch.ones_like(ang), ang)

    def rope(x, desde):  # (T, cabezas, DH), como números complejos
        z = torch.complex(x[..., :DH // 2], x[..., DH // 2:]) * giro[desde:desde + len(x), None]
        return torch.cat([z.real, z.imag], -1)

    def conv(x, p, lado, din):
        y, base = torch.zeros_like(x), cruda(p + "_conv.base_kernel")[lado]
        for t in range(len(x)):
            for o in range(len(base)):
                if t >= o:
                    y[t] += (base[o] + din[t, lado, o].repeat_interleave(d["conv_group_size"])) * x[t - o]
        return y

    def rodea(x, p, f):
        if "conv_kernel_size" not in d:
            return f(x)
        din = (x @ w(p + "_conv.kernel_projection").T).view(len(x), 2, d["conv_kernel_size"], -1)
        return conv(f(conv(x, p, 0, din)), p, 1, din)
    ctx = norma(torch.from_numpy(ocultos.reshape(n0, -1).copy()) @ w("fc").T, w("hidden_norm"))
    h = torch.from_numpy(m.embebe([ancla] + [d["mask_token_id"]] * k)) * d.get("input_embedding_scale", 1.0)
    for i in range(c["num_hidden_layers"]):
        p = f"layers.{i}."

        def atencion(x):
            todo = torch.cat([ctx, x])
            q = rope(norma((x @ w(p + "self_attn.q_proj").T).view(-1, H, DH), w(p + "self_attn.q_norm")), n0)
            kk = rope(norma((todo @ w(p + "self_attn.k_proj").T).view(-1, G, DH), w(p + "self_attn.k_norm")), 0)
            v = (todo @ w(p + "self_attn.v_proj").T).view(-1, G, DH)
            ve = torch.ones(k + 1, n0 + k + 1, dtype=torch.bool)
            if c["layer_types"][i] == "sliding_attention":
                ve = (torch.arange(n0, n0 + k + 1)[:, None] - torch.arange(n0 + k + 1)[None]).abs() < c["sliding_window"]
            kk, v = (a.repeat_interleave(H // G, 1).transpose(0, 1) for a in (kk, v))
            a = F.scaled_dot_product_attention(q.transpose(0, 1), kk, v, attn_mask=ve[None])
            return a.transpose(0, 1).reshape(k + 1, -1) @ w(p + "self_attn.o_proj").T
        h = h + rodea(norma(h, w(p + "input_layernorm")), p + "attention", atencion)
        h = h + rodea(norma(h, w(p + "post_attention_layernorm")), p + "mlp", lambda x: (
            F.silu(x @ w(p + "mlp.gate_proj").T) * (x @ w(p + "mlp.up_proj").T)) @ w(p + "mlp.down_proj").T)
    h = norma(h, w("norm"))[1:]
    z = h @ torch.from_numpy(dequant_q4f(m.lm_head)).T * d.get("output_multiplier", 1.0)
    if d.get("final_logit_softcapping"):
        z = torch.tanh(z / d["final_logit_softcapping"]) * d["final_logit_softcapping"]
    if "selector_top_k" not in d:
        return h.numpy(), z.argmax(-1).tolist()
    hp, tokens = h @ w("candidate_selector.hidden_projection").T, []
    antes, despues = cruda("candidate_selector.predecessor_codebook"), cruda("candidate_selector.successor_codebook")
    for t in range(k):
        s = torch.full((z.shape[1],), -torch.inf)
        cand = z[t].topk(d["selector_top_k"]).indices
        s[cand] = z[t, cand] + despues[cand] @ (antes[tokens[-1] if tokens else ancla] * hp[t])
        tokens.append(int(s.argmax()))
    return h.numpy(), tokens


def prueba_glimmer(libs, tmp):
    m = glimmer(os.path.join(tmp, "g"), libs)
    ids = RNG.integers(0, V, 40).tolist()
    trazas = []
    logits = []
    for t in ids:
        trazas.append([])
        logits.append(m.paso(t, trazas[-1]))
    logits, trazas = np.stack(logits), np.stack([np.stack(t) for t in trazas])
    capas = (2, 0, 3)
    for trozos in ([40], [1, 7, 32], [13, 13, 14]):
        m.reinicia()
        zs, os_, i = [], [], 0
        for n in trozos:
            # Tokens de más que se olvidan: no dejan rastro.
            m.bloque(RNG.integers(0, V, 5).tolist())
            m.recorta(i)
            z, o = m.bloque(ids[i:i + n], capas)
            zs.append(z)
            os_.append(o)
            i += n
        assert np.array_equal(np.concatenate(zs), logits), trozos
        assert np.array_equal(np.concatenate(os_), trazas[:, [c + 1 for c in capas]]), trozos
    m.reinicia()
    assert np.array_equal(m.bloque(ids, logits="ultimo")[0], logits[-1:])
    print("Glimmer por bloques: los mismos bits que token a token")
    return m


def prueba_borradores(m, tmp):
    ids = RNG.integers(0, V, 30).tolist()
    peor = 0
    casos = [dict(v2=v2, q4=q4) for v2 in (True, False) for q4 in (True, False)]
    casos += [dict(output_multiplier=0.7, final_logit_softcapping=3.0, input_embedding_scale=2.0), dict(ventana=3, bloque=9)]
    for j, caso in enumerate(casos):
        b, c = borrador(os.path.join(tmp, f"b{j}"), m, **caso)
        m.reinicia()
        o = m.bloque(ids, b.capas_maestro, logits=False)[1]
        n = 0
        for trozo in (1, 4, 11, 14):
            b.observa(ids[n:n + trozo], o[n:n + trozo])
            n += trozo
            for k in (1, b.k):
                h, tokens = referencia(b, c, m, o[:n], ids[n % 30], k)
                peor = max(peor, np.abs(b.bloque(ids[n % 30], k) - h).max() / np.abs(h).max())
                assert b.propone(ids[n % 30], k)[0] == tokens, (caso, n, k)
    assert peor < 2e-5, peor
    print(f"DFlash y DFlash-2 frente a torch: mismos tokens, error relativo máximo {peor:.1e}")
    return b


def prueba_voraz(m, tmp, libs):
    b = borrador(os.path.join(tmp, "v"), m)[0]
    menor = ModeloMenor(glimmer(os.path.join(tmp, "m"), libs, capas=1), 3)
    igual = ModeloMenor(Glimmer(os.path.join(tmp, "g"), *libs, contexto=256), 5)  # el mismo modelo: acierta siempre
    for largo, n in ((1, 40), (33, 60), (70, 1), (5, 0)):
        ids = RNG.integers(0, V, largo).tolist()
        solo = genera(m, ids, n, eos=())[0]
        for nombre, x in (("dflash", b), ("menor", menor), ("copia", Copia()), ("igual", igual)):
            for k in (None, 0, 2):
                salida, med = especula(m, x, ids, n, k=k)
                assert salida == solo, (nombre, largo, n, k)
                assert sum(med["aceptados"]) == max(n - 1, 0)
        if n > 10:
            assert med["pasadas"] == -(-(n - 1) // 3), "el modelo igual tiene que acertar siempre"
            eos = (solo[7],)
            assert especula(m, igual, ids, n, eos=eos)[0] == solo[:solo.index(eos[0]) + 1]
    c = Copia(4)
    c.reinicia()
    c.observa([1, 2, 3, 4, 5, 9, 2, 3], None)
    assert c.propone(4, 4)[0] == [5, 9, 2, 3] and c.propone(4, 1)[0] == [5] and c.propone(8, 4)[0] == []
    # Hasta llenar el contexto.
    ids = RNG.integers(0, V, 240).tolist()
    solo = genera(m, ids, 16, eos=())[0]
    assert especula(m, b, ids, 16)[0] == solo
    print("Sin temperatura: los mismos tokens que el modelo solo, con cualquier borrador")


class Tabla:
    """Modelo de juguete: los logits dependen de los dos últimos tokens."""

    contexto, capas_maestro = 1 << 20, ()

    def __init__(self, z, k=3, tapa=None):
        self.z, self.k, self.tapa = z, k, tapa

    def reinicia(self):
        self.pos, self.t = 0, []

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        n = len(self.t)
        self.t += tokens
        self.pos = len(self.t)
        return np.stack([self.z[self.t[i - 1], self.t[i]] for i in range(n, self.pos)]), np.empty((len(tokens), 0, 1))

    def recorta(self, pos):
        self.t, self.pos = self.t[:pos], pos

    def observa(self, tokens, ocultos):
        self.t += tokens

    def propone(self, ancla, k, muestreo):
        t, reparto = self.t[-1:] + [ancla], []
        for _ in range(k):
            c, q = muestreo.reparto(self.z[t[-2] if len(t) > 1 else 0, t[-1]], vistos=False)
            c, q = c[:self.tapa], q[:self.tapa] / q[:self.tapa].sum()  # candidatos que faltan, como en DFlash-2
            reparto.append((c, q))
            t.append(int(c[muestreo.rng.choice(len(c), p=q)]))
        return t[-k:], reparto


class Selector(DFlash):
    """El selector de DFlash-2 con estados al azar, que acaba donde duda."""

    capas_maestro = ()

    def __init__(self, v, k, corta):
        self.k, self.corta, self.largos = k, corta, Counter()
        self.anterior, self.siguiente = a_bf16(RNG.standard_normal((v, 3))), a_bf16(RNG.standard_normal((v, 3)))
        self.cand, self.z, self.ph = np.tile(np.arange(v), (k, 1)), 1.5 * RNG.standard_normal((v, k, v)), RNG.standard_normal((v, k, 3))

    def reinicia(self):
        self.pos = 0

    def observa(self, tokens, ocultos):
        self.pos += len(tokens)

    def propone(self, ancla, k, muestreo):
        salen = self.selecciona(ancla, self.cand[:k], self.z[ancla, :k], self.ph[ancla, :k], muestreo)
        self.largos[k, len(salen[0])] += 1
        return salen


def prueba_muestreo():
    """La distribución de las secuencias, contada, frente a la exacta."""
    v, largo, veces = 4, 4, 20000
    z = RNG.standard_normal((v, v, v)) * 1.5
    # Uno que, según la ancla, proponga dos tokens, uno o ninguno.
    corta = next(s for s in (Selector(v, 3, 0.4) for _ in range(1000)) if {len(s.propone(a, 2, Muestreo(0.9, semilla=1))[0]) for a in range(v)} == {0, 1, 2})
    for caso in (dict(), dict(top_k=3), dict(top_p=0.8), dict(presencia=1.0), dict(top_p=1.0)):
        borr = corta if caso.get("top_p") == 1 else Copia(3, 1) if caso.get("top_k") else Tabla(z + RNG.standard_normal(z.shape), tapa=2 if not caso else None)
        exacta = {}

        def expande(sec, p):
            if len(sec) == largo + 2:
                exacta[tuple(sec[2:])] = p
                return
            s = Muestreo(0.9, **caso)
            s.vistos = set(sec[2:])
            for c, q in zip(*s.reparto(z[sec[-2], sec[-1]])):
                expande(sec + [int(c)], p * q)
        expande([1, 2], 1.0)
        s, m, cuenta = Muestreo(0.9, semilla=5, **caso), Tabla(z), Counter()
        aceptados = []
        for _ in range(veces):
            s.vistos = set()
            r, med = especula(m, borr, [1, 2], largo, s)
            cuenta[tuple(r)] += 1
            aceptados += med["aceptados"]
        assert set(cuenta) <= set(exacta), "un token imposible"
        # Ji cuadrado con las secuencias de al menos 5 apariciones esperadas.
        fre = [k for k, p in exacta.items() if p * veces >= 5]
        chi = sum((cuenta[k] - exacta[k] * veces) ** 2 / (exacta[k] * veces) for k in fre)
        gl = len(fre) - 1
        assert chi < gl + 4 * np.sqrt(2 * gl), (caso, chi, gl)
        assert 1 < np.mean(aceptados) < 3
    assert min(corta.largos[2, n] for n in range(3)) > veces // 100, corta.largos
    print("Con temperatura: la misma distribución que el modelo solo")


def prueba_qwen(modelo, libs):
    from qwen35 import Qwen35
    m = Qwen35(modelo, *libs, contexto=256, paneles=True)
    ids = RNG.integers(0, 50000, 24).tolist()
    solo = genera(m, ids, 24, eos=())[0]
    m.reinicia()
    z = np.stack([m.paso(t) for t in ids])
    for paneles in (True, False):
        m.gdn_osir = paneles
        m.reinicia()
        ref = np.stack([m.paso(t) for t in ids])
        m.reinicia()
        a = m.bloque(ids[:9], (3, 7))[0]
        m.bloque(ids[9:12] + [5, 6, 7], reversible=True)
        m.recorta(12)
        b = m.bloque(ids[12:], (3, 7))[0]
        assert np.array_equal(np.concatenate([a, b]), ref[np.r_[:9, 12:24]]), paneles
    m.gdn_osir = True
    assert np.array_equal(ref.argmax(1), z.argmax(1))
    igual = ModeloMenor(Qwen35(modelo, *libs, contexto=256, paneles=True), 3)
    salida, med = especula(m, igual, ids, 24)
    assert salida == solo and med["pasadas"] == 6, med
    print("Qwen3.5: bloques, vuelta atrás y especulación, los mismos bits y tokens")


def prueba_borrador_real(directorio, libs):
    """Un borrador publicado, con sus pesos y su configuración, frente a la referencia. Los
    estados, el embedding y la cabeza son al azar: el modelo completo no hace falta."""
    import time
    from types import SimpleNamespace
    from cuantiza import Q4F
    from nucleos import GEMV
    with open(os.path.join(directorio, "config.json")) as f:
        c = json.load(f)
    c.setdefault("rope_parameters", {"rope_theta": c.get("rope_theta")})
    ancho, voc, g = c["hidden_size"], 4096, GEMV(libs[0])
    e, cab = (quantize_q4f(azar(voc, ancho, escala=x)) for x in (1, 8))

    def embebe(x):  # el hueco cae fuera de este vocabulario reducido
        x = np.asarray(x) % voc
        return dequant_q4f(Q4F(qs=e.qs[x], sc=e.sc[x], zp=e.zp[x]))
    m = SimpleNamespace(embebe=embebe, lm_head=cab)
    b = DFlash(directorio, g, embebe, lambda h: g.linear_q4f(h, cab), 256)
    n, peor = 24, 0
    o = azar(n, len(b.capas_maestro), ancho, escala=ancho ** 0.5)
    b.observa(list(range(n)), o)
    for ancla, k in ((7, b.k), (1234, 3)):
        h, tokens = referencia(b, c, m, o, ancla, k)
        t = time.perf_counter()
        mio = b.propone(ancla, k)[0]
        t = time.perf_counter() - t
        peor = max(peor, np.abs(b.bloque(ancla, k) - h).max() / np.abs(h).max())
        assert mio == tokens, (mio, tokens)
        print(f"  {k} tokens en {t:.2f} s: {mio}")
    assert peor < 5e-5, peor
    print(f"{c['architectures'][0]} publicado frente a torch: mismos tokens, error relativo máximo {peor:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ext = "dylib" if sys.platform == "darwin" else "so"
    ap.add_argument("--gemv", default=f"build/libllm_gemv.{ext}")
    ap.add_argument("--decode", default=f"build/libllm_decode.{ext}")
    ap.add_argument("--modelo", help="Qwen3.5 convertido")
    ap.add_argument("--borrador", help="borrador DFlash publicado: solo compara ese, sin el modelo completo")
    a = ap.parse_args()
    libs = a.gemv, a.decode
    if a.borrador:
        prueba_borrador_real(a.borrador, libs)
        sys.exit()
    with tempfile.TemporaryDirectory() as tmp:
        m = prueba_glimmer(libs, tmp)
        prueba_borradores(m, tmp)
        prueba_voraz(m, tmp, libs)
    prueba_muestreo()
    if a.modelo:
        prueba_qwen(a.modelo, libs)
