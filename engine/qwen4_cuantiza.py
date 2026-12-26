"""Cuantiza Qwen4-35B-A3B (bf16) al formato de llm_linear_q4f: 4 bits por peso con escala y
cero fraccionario en f16 por grupo de 256 (el de Muse Glimmer INT4).

    python3 engine/qwen4_cuantiza.py --modelo ~/modelos/qwen4 --salida ~/modelos/qwen4-q4f

Se cuantizan las matrices grandes (expertos, proyecciones, conexiones hiper, lm_head) y se
juntan las que leen la misma entrada (q, k, v; qkv y z; gate y up). Quedan en bf16 las
pequeñas que deciden algo (router, a y b de la Gated DeltaNet, pesos de inyección), los
vectores y las tablas que solo se leen por fila (embed_tokens, n-gramas del PLE).

Por grupo, el rango [lo, hi] sale de probar varios recortes del rango mínimo-máximo y quedarse
con el de menor error cuadrático; después, dos pasos de mínimos cuadrados reajustan escala y
cero con los códigos elegidos. Corre en la GPU con torch si la hay.

Cada matriz queda en <salida>/<nombre>.{qs,sc,zp}.npy; `MATRICES` dice cuáles y de qué.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from pesos import Checkpoint  # noqa: E402

LM = "model.language_model."
GRUPO = 256


def matrices(cfg):
    """[(nombre, [tensores que se juntan por filas])] de todo lo que va en Q4F."""
    out = [("lm_head", ["lm_head.weight"])]
    hc = LM + "hyper_connection_mixer."
    out += [(hc + "input_mix_weight_down", [hc + "input_mix_weight_down.weight"]),
            (hc + "input_mix_weight_up", [hc + "input_mix_weight_up.weight"])]
    for i, t in enumerate(cfg["layer_types"]):
        p = f"{LM}layers.{i}."
        if t == "linear_attention":
            a = p + "linear_attn."
            out += [(a + "in_proj_qkvz", [a + "in_proj_qkv.weight", a + "in_proj_z.weight"]),
                    (a + "out_proj", [a + "out_proj.weight"])]
        else:
            a = p + "self_attn."
            out += [(a + "qkv", [a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"]),
                    (a + "o_proj", [a + "o_proj.weight"])]
        for h in ("attn_hyper_connection.", "mlp_hyper_connection."):
            out += [(p + h + "input_mix_weight_down", [p + h + "input_mix_weight_down.weight"]),
                    (p + h + "input_mix_weight_up", [p + h + "input_mix_weight_up.weight"])]
        m = p + "mlp."
        out += [(m + "experts.gate_up_proj", [m + "experts.gate_up_proj"]),
                (m + "experts.down_proj", [m + "experts.down_proj"]),
                (m + "shared_expert.gate_up", [m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight"]),
                (m + "shared_expert.down_proj", [m + "shared_expert.down_proj.weight"])]
        if i + 1 in cfg["ple_layer_ids"]:
            e = p + "ple."
            out += [(e + "key_value_proj", [e + "key_proj.weight", e + "value_proj.weight"])]
    return out


def cuantiza(w):
    """w float32 (N, K) en torch → (qs uint8 (N, K/2), sc f16 (N, K/256), zp f16), con
    w ≈ (q + zp)·sc por grupo."""
    n, k = w.shape
    g = w.reshape(n, k // GRUPO, GRUPO)
    mn, mx = g.amin(-1), g.amax(-1)

    def codigos(sc, zp):
        sc = sc.half().float()
        zp = zp.half().float()
        q = torch.clamp(torch.round(g / sc[..., None] - zp[..., None]), 0, 15)
        err = ((q + zp[..., None]) * sc[..., None] - g).square().sum(-1)
        return q, sc, zp, err

    mejor = None
    for r in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        lo, hi = mn * r, mx * r
        sc = torch.clamp((hi - lo) / 15, min=1e-8)
        cand = codigos(sc, lo / sc)
        if mejor is None:
            mejor = cand
        else:
            m = cand[3] < mejor[3]
            mejor = tuple(torch.where(m[..., None] if a.dim() == 3 else m, a, b) for a, b in zip(cand, mejor))
    for _ in range(2):
        # Mínimos cuadrados de w ≈ s·q + b con los códigos de ahora.
        q = mejor[0]
        qm, wm = q.mean(-1), g.mean(-1)
        var = (q - qm[..., None]).square().sum(-1)
        s = ((q - qm[..., None]) * (g - wm[..., None])).sum(-1) / torch.clamp(var, min=1e-12)
        ok = (var > 0) & (s > 1e-8)
        s = torch.where(ok, s, mejor[1])
        b = torch.where(ok, wm - s * qm, mejor[2] * mejor[1])
        cand = codigos(s, b / s)
        m = cand[3] < mejor[3]
        mejor = tuple(torch.where(m[..., None] if a.dim() == 3 else m, a, b2) for a, b2 in zip(cand, mejor))
    q = mejor[0].to(torch.uint8).reshape(n, k)
    qs = q[:, 0::2] | (q[:, 1::2] << 4)
    return qs.cpu().numpy(), mejor[1].half().cpu().numpy(), mejor[2].half().cpu().numpy()


def bf16_t(a, dev):
    t = torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).to(dev)
    return t.view(torch.bfloat16).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen4"))
    ap.add_argument("--salida", default=os.path.expanduser("~/modelos/qwen4-q4f"))
    ap.add_argument("--filas", type=int, default=65536, help="filas por trozo en la GPU")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.modelo, "config.json")))
    cfg = cfg.get("text_config", cfg)
    ck = Checkpoint(a.modelo)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.salida, exist_ok=True)
    lista = matrices(cfg)
    t0 = time.time()
    hecho = 0
    for idx, (nombre, partes) in enumerate(lista):
        base = os.path.join(a.salida, nombre)
        if os.path.exists(base + ".zp.npy"):
            continue
        k = ck.shape(partes[0])[-1]
        filas = [int(np.prod(ck.shape(p)[:-1])) for p in partes]
        n = sum(filas)
        qs = np.lib.format.open_memmap(base + ".qs.tmp.npy", "w+", np.uint8, (n, k // 2))
        sc = np.empty((n, k // GRUPO), np.float16)
        zp = np.empty((n, k // GRUPO), np.float16)
        o = 0
        for p, f in zip(partes, filas):
            w = ck.tensor(p).reshape(f, k)
            for s in range(0, f, a.filas):
                e = min(f, s + a.filas)
                r = cuantiza(bf16_t(w[s:e], dev))
                qs[o + s:o + e], sc[o + s:o + e], zp[o + s:o + e] = r
            o += f
        qs.flush()
        del qs
        np.save(base + ".sc.npy", sc)
        os.replace(base + ".qs.tmp.npy", base + ".qs.npy")
        np.save(base + ".zp.npy", zp)
        hecho += n * k * 2
        dt = time.time() - t0
        print(f"[{idx + 1}/{len(lista)}] {nombre} ({n}×{k}) — {hecho / 1e9:.1f} GB en {dt:.0f} s",
              file=sys.stderr, flush=True)
    json.dump({"grupo": GRUPO, "matrices": lista}, open(os.path.join(a.salida, "q4f.json"), "w"), indent=1)
    print(f"listo en {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
