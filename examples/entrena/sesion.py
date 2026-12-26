"""Escritura de checkpoints y metadatos de entrenamiento."""
import json
import os
from pathlib import Path
import tempfile


def serializa(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def atomico(ruta, escribe):
    ruta = Path(ruta)
    with tempfile.NamedTemporaryFile(dir=ruta.parent, delete=False) as f:
        try:
            escribe(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, ruta)
        finally:
            Path(f.name).unlink(missing_ok=True)
