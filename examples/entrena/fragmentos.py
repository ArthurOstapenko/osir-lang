"""Guardado distribuido. El manifiesto solo se publica al completar todos los NPZ."""
from contextlib import ExitStack
from hashlib import sha256
import json
import re
import uuid

import numpy as np

from sesion import atomico, serializa


def firma(ruta):
    h = sha256()
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    return h.digest()


def guardar(eq, ruta, meta, local):
    carpeta = ruta.with_name(ruta.name+".partes")
    carpeta.mkdir(exist_ok=True, mode=0o700)
    nombre = uuid.uuid4().hex+".npz"
    parte = carpeta/nombre
    atomico(parte, lambda f: np.savez(f, **{k: p.detach().cpu().numpy() for k, p in local.items()}))
    sello = bytes.fromhex(nombre[:-4])+firma(parte)
    sellos = eq.todos(np.frombuffer(sello, np.uint8).copy())
    if not eq.yo:
        partes = []
        for fila in sellos:
            archivo = fila[:16].tobytes().hex()+".npz"
            if not (carpeta/archivo).is_file():
                raise ValueError("se necesita una carpeta de checkpoints compartida")
            partes.append([archivo, fila[16:].tobytes().hex()])
        manifiesto = dict(formato="OSIR-PARTES/1", meta=json.loads(meta), partes=partes)
        atomico(ruta, lambda f: f.write(serializa(manifiesto)))


class Archivo(ExitStack):
    """Índice sin cargar todos los momentos. Permite cambiar de reparto al recuperar."""
    def __init__(self, ruta, eq):
        super().__init__()
        self.ruta, self.eq = ruta, eq
        self.archivos = {}

    def __enter__(self):
        try:
            self.abre()
            return self
        except BaseException:
            self.close()
            raise

    def abre(self):
        with self.ruta.open("rb") as f:
            if f.read(1) != b"{":
                self.parte(self.ruta)
                self.meta = json.loads(self.archivos.pop("meta")["meta"].item())
                return
        doc = json.loads(self.ruta.read_bytes())
        if doc["formato"] != "OSIR-PARTES/1" or not doc["partes"]:
            raise ValueError("manifiesto de recuperación inválido")
        self.meta = doc["meta"]
        carpeta = self.ruta.with_name(self.ruta.name+".partes")
        for i, (nombre, sello) in enumerate(doc["partes"]):
            if not re.fullmatch(r"[a-f0-9]{32}\.npz", nombre):
                raise ValueError("nombre de fragmento inválido")
            ruta = carpeta/nombre
            if ruta.is_symlink() or (i % self.eq.n == self.eq.yo and firma(ruta).hex() != sello):
                raise ValueError("fragmento corrupto")
            self.parte(ruta)

    def parte(self, ruta):
        f = self.enter_context(np.load(ruta, allow_pickle=False))
        for k in f.files:
            if k in self.archivos:
                raise ValueError("factor duplicado")
            self.archivos[k] = f

    def __getitem__(self, k):
        return self.archivos[k][k]
