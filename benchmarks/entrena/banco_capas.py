"""Contraste local de las rutas por datos y por etapas. Usar un directorio nuevo."""
import contextlib
import io
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"examples/entrena"))
from reparto import Equipo
from transformer import entrena, opciones


def prepara(d):
    from transformers import LlamaConfig, LlamaForCausalLM
    from tokenizers import Tokenizer, models, pre_tokenizers
    torch.set_num_threads(1)
    torch.manual_seed(47)
    c = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                    num_key_value_heads=2, vocab_size=128, max_position_embeddings=2048, tie_word_embeddings=True)
    LlamaForCausalLM(c).save_pretrained(d/"modelo", max_shard_size="320KB")
    t = Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token="0"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.save(str(d/"modelo/tokenizer.json"))
    for nombre, largos in [("train", [12, 135, 14, 243, 21, 28, 103, 9, 65, 56, 11, 166, 19, 311, 5, 199, 61, 72, 17]),
                           ("val", [22, 18]), ("test", [10, 20])]:
        inicio = {"train": 1, "val": 33, "test": 39}[nombre]
        with (d/nombre).open("w") as f:
            for i, largo in enumerate(largos):
                print(json.dumps(dict(texto=" ".join([str(inicio+i)]*largo),
                                      respuesta="1 2" if i % 2 else "2")), file=f)


def prueba(d, eq, nombre, extras, ck=None):
    salida = d/nombre
    args = [d/"modelo", d/"train", "--validacion", d/"val", "--prueba", d/"test", "--pasos", 6,
            "--microlote", 4, "--acumular", 4, "--hilos", 1, "--capas", 1, 3,
            "--salida", salida, "--telemetria", *extras]
    if ck:
        args += ["--checkpoint", ck]
    a = opciones(list(map(str, args)))
    texto = io.StringIO()
    inicio = perf_counter()
    with contextlib.redirect_stdout(texto):
        entrena(a, eq)
    tiempo = eq.todos(np.array([perf_counter()-inicio])).max()
    if not eq.yo:
        filas = [json.loads(x) for x in texto.getvalue().splitlines() if x.startswith("{")]
        pasos = [v for v in filas if "puestos" in v]
        llamadas = {p["colectivas_paso"] for v in pasos for p in v["puestos"]}
        if eq.n == 2 and not a.por_capas:
            assert llamadas == ({7} if a.agrupar_factores else {27}), llamadas
        coste = sum(max(p["paso_ms"] for p in v["puestos"]) for v in pasos)
        posiciones = sum(p["posiciones"] for v in pasos for p in v["puestos"])
        print(nombre, "s", round(tiempo, 4), "pasos_ms", round(coste, 3),
              "posiciones", posiciones, "colectivas", llamadas, flush=True)
        return coste, tiempo


def contrasta(x, y):
    with np.load(x) as a, np.load(y) as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            if k != "meta":
                assert a[k].tobytes() == b[k].tobytes(), k


def banco(d, eq):
    if not eq.yo:
        d.mkdir()
        prepara(d)
    if eq.n > 1:
        eq.dist.barrier()
    prueba(d, eq, "normal", [], d/"normal.npz")
    if eq.n > 1:
        prueba(d, eq, "paquetes", ["--agrupar-factores"], d/"paquetes.npz")
        if not eq.yo:
            contrasta(d/"normal.npz", d/"paquetes.npz")
        # Solo el segundo puesto observa presión. Ambos deben liberar y recuperar.
        niveles = iter([0, 0, 3 if eq.yo == 1 else 0])
        with patch("proteccion.Guardia.presion", side_effect=lambda _: next(niveles, 0)):
            prueba(d, eq, "protegido", ["--senal-inferencia", d/"senal"], d/"protegido.npz")
        if not eq.yo:
            contrasta(d/"normal.npz", d/"protegido.npz")
        prueba(d, eq, "serie", ["--por-capas"], d/"serie.npz")
        prueba(d, eq, "ventanas", ["--por-capas", "--en-vuelo", 2], d/"ventanas.npz")
        if not eq.yo:
            contrasta(d/"serie.npz", d/"ventanas.npz")
        prueba(d, eq, "parte", ["--por-capas", "--en-vuelo", 2, "--fragmentar", "--hasta", 2,
                                 "--modelo-compartido"], d/"estado")
        if not eq.yo:
            solo = Equipo(individual=True)
            prueba(d, solo, "recuperado", ["--modelo-compartido", "--recuperar"], d/"estado")
            contrasta(d/"serie.npz", d/"estado")
        eq.dist.barrier()
        prueba(d, eq, "calibra", ["--calibrar", "--equilibrar", "--agrupar-factores", "--tokens", 512,
                                  "--limites", *([512]*eq.n)])
    for modo, flags in [("recomputar", ["--recomputar"]), ("sdpa", ["--sdpa"]),
                        ("individual", ["--cache-individual"]),
                        ("memoria", ["--sdpa", "--recomputar", "--cache-individual"])]:
        prueba(d, eq, modo, flags, d/(modo+".npz"))
        if not eq.yo:
            if modo == "recomputar":
                contrasta(d/"normal.npz", d/(modo+".npz"))
            else:
                # Las otras variantes cambian el orden aritmético. Registrar también
                # los rechazos del contraste de todos los parámetros del último paso.
                with np.load(d/"normal.npz") as a, np.load(d/(modo+".npz")) as b:
                    errores = [np.max(np.abs(a[k]-b[k])) for k in a if k != "meta"]
                    assert np.isfinite(errores).all()
                    fallos = [k for k in a if k != "meta" and
                              not np.allclose(a[k], b[k], atol=2e-6, rtol=2e-5)]
                    print(modo, "error máximo", max(errores), "fuera de tolerancia", fallos, flush=True)
                    for k in a:
                        if k.startswith("mejor"):
                            np.testing.assert_allclose(a[k], b[k], atol=2e-6, rtol=2e-5)
                ref, valor = [json.loads((d/n/"entrenamiento.json").read_text()) for n in ("normal", modo)]
                assert ref["paso"] == valor["paso"]
                for k in ("validacion", "prueba"):
                    np.testing.assert_allclose(ref[k], valor[k], atol=2e-6, rtol=2e-5)
    series = [[], []]
    for i in range(7):
        for j in (i % 2, 1-i % 2):
            flags = ["--agrupar", "--tokens", 512] if j else []
            if j and eq.n > 1:
                flags += ["--agrupar-factores"]
            valor = prueba(d, eq, f"v{i}-{j}", flags)
            if i and not eq.yo:
                series[j].append(valor)
        if not eq.yo:
            informes = [json.loads((d/f"v{i}-{j}"/"entrenamiento.json").read_text()) for j in (0, 1)]
            for k in ("validacion", "prueba"):
                np.testing.assert_allclose(informes[0][k], informes[1][k], atol=2e-6, rtol=2e-5)
    if not eq.yo:
        for j, valores in enumerate(series):
            print("variante", j, "mediana y p95 de pasos en ms y comando en s",
                  [(statistics.median(v), max(v)) for v in zip(*valores)])


if __name__ == "__main__":
    equipo = Equipo()
    try:
        banco(Path(sys.argv[1]), equipo)
    finally:
        equipo.cierra()
