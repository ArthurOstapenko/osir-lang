"""Saca los pesos de la exportación de 4 bits de onnx-community de Qwen3.5-0.8B a ficheros
.npy que lee engine/qwen35.py: los mismos códigos, escalas y ceros que usa ONNX Runtime. Se ejecuta una vez y necesita el paquete `onnx`.

    python3 engine/qwen35_extrae.py --onnx ~/modelos/qwen35-08b-onnx --salida ~/modelos/qwen35-08b-osir

Cada MatMulNBits (y el GatherBlockQuantized de los embeddings) queda en
`<nombre>.{qs,sc,zp}.npy`: qs uint8 (N, K/2) con los mismos códigos en el orden de Q4B
(engine/cuantiza.py: el que vectoriza llm_linear_q4b32), sc float32 (N, K/32) y zp float32
(N, K/32), que es −(cero entero de 4 bits). Los demás inicializadores en float32 se guardan tal cual.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import onnx_a_q4b  # noqa: E402


def ceros(zp, bloques):
    """El cero de 4 bits de cada bloque, desempaquetado (nibble bajo = bloque par)."""
    z = np.empty((zp.shape[0], 2 * zp.shape[1]), np.uint8)
    z[:, 0::2] = zp & 0x0F
    z[:, 1::2] = zp >> 4
    return z[:, :bloques]


def main():
    import onnx
    from onnx import numpy_helper as nh

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=os.path.expanduser("~/modelos/qwen35-08b-onnx"))
    ap.add_argument("--variante", default="q4")
    ap.add_argument("--salida", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    d = os.path.join(a.onnx, "onnx")
    man = {"matrices": {}, "tensores": []}

    def guarda_q4(nombre, q, s, z, k, n, bs):
        if bs != 32:
            raise ValueError(f"{nombre}: block_size {bs}, solo se admite 32")
        nb = k // bs
        qs = onnx_a_q4b(q.reshape(n, nb * bs // 2))
        sc = np.ascontiguousarray(s.reshape(n, nb), np.float32)
        zp = (-ceros(z.reshape(n, -1), nb).astype(np.float32)) if z is not None else np.full((n, nb), -8, np.float32)
        b = os.path.join(a.salida, nombre)
        np.save(b + ".qs.npy", qs)
        np.save(b + ".sc.npy", sc)
        np.save(b + ".zp.npy", np.ascontiguousarray(zp))
        man["matrices"][nombre] = [n, k]

    for fichero, op in ((f"embed_tokens_{a.variante}.onnx", "GatherBlockQuantized"),
                        (f"decoder_model_merged_{a.variante}.onnx", "MatMulNBits")):
        m = onnx.load(os.path.join(d, fichero))
        ini = {t.name: t for t in m.graph.initializer}
        usados = set()
        for nodo in m.graph.node:
            if nodo.op_type != op:
                continue
            at = {x.name: onnx.helper.get_attribute_value(x) for x in nodo.attribute}
            if at.get("bits", 4) != 4:
                raise ValueError(f"{nodo.name}: {at['bits']} bits")
            if op == "MatMulNBits":
                qn, sn = nodo.input[1], nodo.input[2]
                zn = nodo.input[3] if len(nodo.input) > 3 and nodo.input[3] else None
                # /model/layers.0/gdn/in_proj_qkv/MatMul_Quant -> layers.0.gdn.in_proj_qkv
                nombre = ".".join(nodo.name.strip("/").split("/")[:-1]).replace("model.", "", 1)
                k, n, bs = at["K"], at["N"], at["block_size"]
            else:
                qn, sn, zn = nodo.input[0], nodo.input[2], nodo.input[3]
                nombre = "embed_tokens"
                n, k = ini[qn].dims[0], ini[qn].dims[1] * 2
                bs = at["block_size"]
            q = nh.to_array(ini[qn])
            s = nh.to_array(ini[sn]).astype(np.float32)
            z = nh.to_array(ini[zn]) if zn else None
            guarda_q4(nombre, q, s, z, k, n, bs)
            usados |= {qn, sn, zn}
        if op == "MatMulNBits":
            for nombre, t in ini.items():
                if nombre in usados or t.data_type != onnx.TensorProto.FLOAT or not nombre.startswith("model."):
                    continue
                np.save(os.path.join(a.salida, nombre + ".npy"), nh.to_array(t))
                man["tensores"].append(nombre)
    json.dump(man, open(os.path.join(a.salida, "manifiesto.json"), "w"), indent=1)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(a.onnx, f)):
            with open(os.path.join(a.onnx, f), "rb") as r, open(os.path.join(a.salida, f), "wb") as w:
                w.write(r.read())
    print(f"{len(man['matrices'])} matrices y {len(man['tensores'])} tensores en {a.salida}")


if __name__ == "__main__":
    main()
