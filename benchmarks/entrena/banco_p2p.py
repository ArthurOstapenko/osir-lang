"""Tres procesos locales. Fallo de una hoja, caída de la raíz y vuelta desde la réplica."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

ENTRENA = Path(__file__).resolve().parents[2]/"examples/entrena"
sys.path.insert(0, str(ENTRENA))
from p2p_red import crear


def puerto():
    with socket.create_server(("127.0.0.1", 0)) as s:
        return "127.0.0.1:"+str(s.getsockname()[1])


def trabajador():
    import p2p
    import sesion
    # Caída abrupta dentro de una petición ya asignada, antes de responder.
    calcula = p2p.calcula
    def fallo(red, e, eq, lotes, paso, inicio, fin, total):
        if paso == 4:
            os._exit(37)
        return calcula(red, e, eq, lotes, paso, inicio, fin, total)

    def alta(red, e, eq, lotes, paso, inicio, fin, total):
        # Solo el banco pone esta barrera para reproducir el alta tras el primer paso.
        if paso == 1:
            red.a.esperar = 1
            red.espera()
        return calcula(red, e, eq, lotes, paso, inicio, fin, total)

    atomico = sesion.atomico
    def corte(ruta, escribe):
        atomico(ruta, escribe)
        if ruta.name == "replica.npz":
            with np.load(ruta) as f:
                paso = json.loads(f["meta"].item())["paso"]
            if paso == 4:
                os._exit(38)

    if sys.argv[1] == "hoja":
        p2p.calcula = fallo
    if sys.argv[1] == "raiz":
        p2p.calcula = alta
        sesion.atomico = corte
    p2p.main(sys.argv[2:])


def banco(d):
    from banco_capas import prepara
    d.mkdir()
    prepara(d)
    for nombre in ("a", "b", "c", "d"):
        crear(d/nombre)
    for padre, hijo in [("a", "b"), ("b", "c"), ("d", "b")]:
        shutil.copyfile(d/hijo/"publico.pem", d/padre/"admitidos"/(hijo+".pem"))
    comun = [d/"modelo", d/"train", "--pasos", 6, "--microlote", 4, "--acumular", 4,
             "--hilos", 1, "--capas", 1, 3]
    solo = ["--validacion", d/"val", "--prueba", d/"test", "--guardar-cada", 1]
    subprocess.run(list(map(str, [sys.executable, ENTRENA/"transformer.py", *comun, *solo, "--salida",
                                  d/"control", "--checkpoint", d/"control.npz"])), check=True)
    a, b = puerto(), puerto()
    while a == b:
        b = puerto()
    relevo = puerto()
    while relevo in (a, b):
        relevo = puerto()
    raiz = ["--replica", d/"replica.npz",
            "--", *comun, *solo, "--salida", d/"salida"]
    procesos = []

    def lanza(nombre, *args):
        with (d/(nombre+".log")).open("w") as f:
            p = subprocess.Popen(list(map(str, [sys.executable, __file__, nombre, *args])),
                                 stdout=f, stderr=subprocess.STDOUT)
        procesos.append(p)
        return p

    def comprueba(p, codigo):
        if p.wait(timeout=180) != codigo:
            raise RuntimeError(f"falló {p.args[2]}, revisa {d}")

    def eventos(nombre, tipo):
        lineas = (d/(nombre+".log")).read_text().splitlines()
        return [json.loads(l) for l in lineas if l.startswith("{") and json.loads(l).get("p2p") == tipo]

    try:
        # El sustituto espera el bloqueo en otra dirección y usa otra identidad y otro disco.
        t = lanza("relevo", "iniciar", d/"d", "--escuchar", relevo, "--relevo", "--esperar", 1, *raiz,
                  "--checkpoint", d/"recuperado.npz")
        p = lanza("raiz", "iniciar", d/"a", "--escuchar", a, *raiz, "--checkpoint", d/"primario.npz")
        plazo = time.monotonic()+120
        while not (d/"primario.npz").exists():
            if p.poll() is not None or time.monotonic() > plazo:
                raise RuntimeError(f"no se publicó el paso uno, revisa {d}")
            time.sleep(.1)
        q = lanza("medio", "unir", d/"b", "--conectar", a, d/"a/publico.pem",
                  "--conectar", relevo, d/"d/publico.pem", "--escuchar", b,
                  "--esperar", 1, "--", *comun)
        r = lanza("hoja", "unir", d/"c", "--conectar", b, d/"b/publico.pem", "--", *comun)
        comprueba(r, 37)
        comprueba(p, 38)
        comprueba(t, 0)
        comprueba(q, 0)
    finally:
        for proceso in procesos:
            if proceso.poll() is None:
                proceso.kill()
            proceso.wait()
    assert eventos("raiz", "aporte")[0]["paso"] == 3
    assert eventos("medio", "aporte")[0]["paso"] == 3
    assert [v["paso"] for v in eventos("medio", "recalculo")] == [5]
    assert eventos("medio", "reconexion") and eventos("relevo", "recuperado_de_replica")
    assert eventos("relevo", "aporte")[0]["paso"] == 5
    assert (d/"recuperado.npz").read_bytes() == (d/"replica.npz").read_bytes()
    with np.load(d/"control.npz") as ref, np.load(d/"recuperado.npz") as estado:
        assert set(ref.files) == set(estado.files)
        mr, ma = [json.loads(x["meta"].item()) for x in (ref, estado)]
        np.testing.assert_allclose(mr.pop("minimo"), ma.pop("minimo"), atol=2e-6, rtol=2e-5)
        assert mr == ma
        mayor = 0.
        for k in ref.files:
            if k != "meta":
                mayor = max(mayor, float(np.max(np.abs(ref[k]-estado[k]))))
                np.testing.assert_allclose(ref[k], estado[k], atol=2e-6, rtol=2e-5)
    print("Estado recuperado, paso", ma["paso"], "error absoluto máximo", mayor)
    for nombre in ("validacion", "prueba"):
        vals = [json.loads((d/n/"entrenamiento.json").read_text())[nombre] for n in ("control", "salida")]
        np.testing.assert_allclose(*vals, atol=2e-6, rtol=2e-5)
        print(nombre, vals)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        trabajador()
    else:
        banco(Path(sys.argv[1]))
