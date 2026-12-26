"""Índice de documentos JSONL. Solo se tokenizan en memoria los registros del lote."""
from hashlib import sha256
import json
import random


def prefijos(ids, meta):
    """Una firma incremental por contexto que llega a la proyección de salida."""
    h = sha256(b"tokens")
    for t in ids:
        h.update(t.to_bytes(4, "little"))
    yield h.digest()
    for t in meta[:-1]:
        h.update(t.to_bytes(4, "little"))
        yield h.digest()


class Corpus:
    def __init__(self, ruta, tokenizer, limite, vistos, controles=False, registrar=True, contar=False):
        self.ruta, self.tokenizer, self.limite = ruta, tokenizer, limite
        self.controles = controles
        self.indice = []
        self.longitudes = []
        self.objetivos = [] if contar else None
        h = sha256()
        with ruta.open("rb") as f:
            while True:
                pos = f.tell()
                linea = f.readline()
                if not linea:
                    break
                h.update(linea)
                try:
                    obj = json.loads(linea)
                    ids, meta = self.lee(obj)
                    doc = obj.get("documento")
                    firmas = prefijos(ids, meta)
                    if doc is not None:
                        if not isinstance(doc, str) or not doc.strip():
                            raise ValueError("documento inválido")
                        firma = sha256(("doc:"+doc.strip()).encode()).digest()
                        if vistos.get(firma, ruta) != ruta:
                            raise ValueError("documento compartido entre conjuntos")
                        if registrar:
                            vistos[firma] = ruta
                    for firma in firmas:
                        if vistos.get(firma, ruta) != ruta:
                            raise ValueError("prefijo de predicción compartido entre conjuntos")
                        if registrar:
                            vistos[firma] = ruta
                except (ValueError, KeyError, TypeError) as e:
                    raise ValueError(f"{ruta}, línea {len(self.indice)+1}, {e}") from e
                self.longitudes.append(len(ids)+max(0, len(meta)-1))
                if contar:
                    self.objetivos.append(len(meta))
                self.indice.append((pos, sha256(linea).digest()))
        if not self.indice:
            raise ValueError(f"conjunto vacío en {ruta}")
        self.huella = h.hexdigest()
        self.epoca = None

    def lee(self, obj):
        if not isinstance(obj, dict):
            raise ValueError("se espera un objeto JSON")
        def tokens(campo):
            texto = obj[campo]
            if not isinstance(texto, str) or not texto.strip():
                raise ValueError(f"{campo} vacío")
            ids = self.tokenizer.encode(texto, add_special_tokens=False).ids
            if not ids:
                raise ValueError(f"{campo} sin tokens")
            return ids
        ids = tokens("texto")
        meta = [] if self.controles else tokens("respuesta")
        if len(ids)+len(meta) > self.limite:
            raise ValueError("el ejemplo supera el contexto")
        return ids, meta

    def muestra(self, paso, lote, semilla):
        epoca, j = divmod(paso, (len(self.indice)+lote-1)//lote)
        if self.epoca != (semilla, epoca):
            self.orden = list(range(len(self.indice)))
            random.Random(f"{semilla}/{epoca}").shuffle(self.orden)
            self.epoca = semilla, epoca
        return self.orden[j*lote:(j+1)*lote]

    def carga(self, indices):
        with self.ruta.open("rb") as f:
            for i in indices:
                pos, firma = self.indice[i]
                f.seek(pos)
                linea = f.readline()
                if sha256(linea).digest() != firma:
                    raise ValueError(f"cambio durante el entrenamiento en {self.ruta}")
                yield self.lee(json.loads(linea))
