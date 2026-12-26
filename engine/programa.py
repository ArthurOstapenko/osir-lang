"""Compila un programa de engine/osir.json, como `osirc install`: junta sus fuentes y saca un ejecutable.

    python3 engine/programa.py osir-llm build/osir-llm
    python3 engine/programa.py osir-llm-cluster build/osir-llm-cluster    # el de engine/cluster/osir.json
    python3 engine/programa.py osir-llm-neural build/osir-llm-neural      # el de engine/neural/osir.json
"""

import json
import os
import re
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def busca(nombre):
    """El programa en su manifiesto, y la carpeta desde la que van sus rutas."""
    for d in ("engine", os.path.join("engine", "cluster"), os.path.join("engine", "neural")):
        with open(os.path.join(RAIZ, d, "osir.json"), encoding="utf-8") as f:
            for p in json.load(f)["programs"]:
                if p["name"] == nombre:
                    return p, os.path.join(RAIZ, d)
    raise SystemExit(f"no hay ningún programa «{nombre}»")


def construye(nombre, exe, osirc=None, hilos=2, cambia=lambda t: t):
    """`cambia`: lo que una prueba quiera cambiar en el programa ya junto."""
    p, base = busca(nombre)

    def lee(x):
        with open(os.path.join(base, x), encoding="utf-8") as f:
            return f.read()
    partes, otras = [lee(x) for x in p["osir"]], [lee(x) for x in p.get("overrides", ())]
    modulo = re.search(r"^module .*$", partes[-1], re.M).group()
    # Como `override_functions` en crates/osirc/src/instalar.rs: la función que se sustituye pasa a llamarse antes_NOMBRE.
    nuevas = {n for x in otras for n in re.findall(r"^fn (\w+)[<(]", x, re.M)}
    partes = [re.sub(r"^fn (\w+)(?=[<(])", lambda m: f"fn antes_{m[1]}" if m[1] in nuevas else m[0], x, flags=re.M) for x in partes] + otras
    exe = os.path.abspath(exe)
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    with open(exe + ".osir", "w", encoding="utf-8") as f:
        f.write(cambia(modulo + "\n" + "\n".join(re.sub(r"^module .*$", "", x, flags=re.M) for x in partes)))
    osirc = osirc or os.environ.get("OSIRC") or os.path.join(RAIZ, "target", "debug", "osirc")
    subprocess.run([osirc, "build-exe", "--advice=off", f"--threads={hilos}", "--target=auto", exe + ".osir", "-o", exe], check=True, stdout=subprocess.DEVNULL)
    return exe


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(construye(*sys.argv[1:]))
