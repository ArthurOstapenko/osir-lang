"""Qwen3.5-0.8B usando el motor genérico por tipo de capa (`engine/lote_gpu.py`):
todos los núcleos de un paso se encolan en la GPU (modo lote) o se ejecutan con los
planes optimizados de CPU (`--cpu`), detectando automáticamente los tipos de capa
(Gated DeltaNet, atención GQA) y los formatos de peso (`Q4B -> zp4` sin pérdida).

    python3 engine/qwen35_gpu.py --construye                         # build/q35/libqwen35_gpu.dylib (--target=auto)
    python3 engine/qwen35_gpu.py --construye --target=cpu --lib build/q35_cpu/libqwen35_cpu.dylib
    python3 engine/qwen35_gpu.py "¿Cuál es la capital de Alemania?"
    python3 engine/qwen35_gpu.py --osir "¿Cuál es la capital de Alemania?"   # una llamada por token, no una por núcleo
    python3 engine/qwen35_gpu.py --cpu --lib build/q35_cpu/libqwen35_cpu.dylib "¿Cuál es la capital de Alemania?"

La biblioteca junta lib/llm/gemv.osir, decode.osir y qwen35.osir en un solo módulo.
Si un token falla en la GPU (trampa o subnormal), se repite con los planes de CPU
optimizados desde el estado anterior: el estado de la DeltaNet va en dos buffers y
la caché KV y el anillo de la convolución solo se escriben en el hueco del token.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from lote_gpu import LIB, CompiladorLote, construye_lib_llm, pack_zp4  # noqa: E402
from nucleos import GEMV, Decode  # noqa: E402
import paso_qwen35  # noqa: E402
from qwen35 import Qwen35  # noqa: E402


def construye(hilos=6, lib=LIB, osirc=None, target="auto"):
    """Junta gemv, decode y qwen35 en un solo módulo y lo compila con --target=target."""
    return construye_lib_llm(hilos=hilos, lib=lib, target=target, osirc=osirc)


class Qwen35GPU(Qwen35):
    tanda = 128  # Tokens que lee la GPU de una vez con `bloque`.

    def __init__(self, modelo, lib=LIB, contexto=4096, chunk=512, destino=None, plan=False):
        """`plan`: el recorrido, en Python, para mirarlo núcleo a núcleo (engine/rendimiento.py)."""
        if destino is None:
            destino = os.environ.get("OSIR_DISPOSITIVO", "auto")
        os.environ.setdefault("OSIR_Q4B", "gpu" if destino != "cpu" else "cpu")
        super().__init__(modelo, lib, lib, contexto)
        self._pon_motor(lib, chunk, destino, plan)

    @classmethod
    def desde(cls, m, lib=LIB, chunk=512, destino="auto", contexto=None):
        """El token entero en la GPU con los pesos que `m` ya tiene cargados, que sigue sirviendo: los dos miran a los mismos."""
        o = cls.__new__(cls)
        o.__dict__.update(m.__dict__)
        o.__dict__.pop("lin", None)  # Los ganchos de `m` son suyos.
        if contexto:
            o.pon_contexto(contexto)
        o.g, o.d = GEMV(lib, q4b_gpu=True), Decode(lib)
        o._pon_motor(lib, chunk, destino)
        o.reinicia()
        return o

    def _pon_motor(self, lib, chunk, destino, plan=False):
        clase = CompiladorLote if plan else paso_qwen35.elige(lib, self.cfg, self.capas, self.lm_head, self.embed)
        suyo = {"embed": self.embed} if clase is paso_qwen35.LoteQwen35 else {}
        self.motor = clase(
            lib_path=lib,
            cfg=self.cfg,
            capas=self.capas,
            norm_final=self.norm,
            lm_head=self.lm_head,
            cos=self.cos,
            sin=self.sin,
            contexto=self.contexto,
            chunk=chunk,
            destino=destino,
            gemv_helper=self.g,
            **suyo,
        )
        # Mantener referencias directas compatibles con código/pruebas existentes.
        self.lib = self.motor.lib
        self.b = self.motor.b
        self.chunk = self.motor.chunk
        self.lote = self.motor.usa_gpu
        self.use_zp4 = self.motor.allow_zp4
        self.S = self.motor.S
        self.S2 = self.motor.S2
        self.anillo = self.motor.anillo
        self.kc = self.motor.kc
        self.vc = self.motor.vc
        print(self.motor.resumen(), file=sys.stderr)

    def cierra(self, pesos=False):
        self.motor.cierra(pesos)

    @property
    def repetidos(self):
        return self.motor.repetidos

    def reinicia(self):
        super().reinicia()
        if hasattr(self, "motor"):
            self.motor.reinicia()
            self.S = self.motor.S
            self.S2 = self.motor.S2
            self.anillo = self.motor.anillo
            self.kc = self.motor.kc
            self.vc = self.motor.vc

    def entrada(self, tokens):
        """Los embeddings de esos tokens, como los pide `avanza_filas`."""
        return self.embebe(tokens)

    def paso(self, token, logits=True):
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        if isinstance(self.motor, paso_qwen35.LoteQwen35):
            lg = self.motor.paso_token(int(token), self.pos, logits)
        else:
            self.b["h"][:] = self.embebe([int(token)])[0]
            lg = self.motor.ejecuta_paso(self.pos, logits=logits)
        self.S = self.motor.S
        self.S2 = self.motor.S2
        self.pos += 1
        return lg

    def bloque(self, tokens, capas=(), logits=True, reversible=False):
        """Como en la CPU, `tanda` tokens en cada pasada y con los mismos bits que de uno en uno. Aquí no da los estados de dentro ni vuelve
        atrás. Con el recorrido en Python van de uno en uno."""
        if capas or reversible:
            raise ValueError("la GPU no da los estados de dentro ni puede volver atrás")
        if self.pos + len(tokens) > self.contexto:
            raise ValueError("contexto lleno")
        n = len(tokens)
        sin = n - (1 if logits == "ultimo" else n if logits else 0)  # Los que no piden logits.
        if not isinstance(self.motor, paso_qwen35.LoteQwen35):
            salen = [self.paso(t, logits=i >= sin) for i, t in enumerate(tokens)][sin:]
            return np.stack(salen) if salen else None, None
        J = min(n - sin, 32)
        if n > 1 and (self.motor.filas < self.tanda or self.motor.filas_logits < J):
            self.motor.prepara_filas(self.tanda, max(J, self.motor.filas_logits))
        salen = []
        for de, hasta, caben in (0, sin, self.motor.filas), (sin, n, self.motor.filas_logits):
            for i in range(de, hasta, caben):
                suyos = tokens[i:min(i + caben, hasta)]
                z = self.motor.lee(suyos, self.pos, len(suyos) if i >= sin else 0)
                salen += [] if z is None else [z]
                self.pos += len(suyos)
        self.S, self.S2 = self.motor.S, self.motor.S2
        return np.concatenate(salen) if salen else None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--construye", action="store_true", help="compila la biblioteca unificada")
    ap.add_argument("--target", choices=("auto", "cpu"), default="auto", help="destino al usar --construye")
    ap.add_argument("--cpu", action="store_true", help="ejecuta con los planes optimizados de CPU")
    ap.add_argument("--osir", action="store_true", help="el recorrido de las capas en OSIR (engine/paso_qwen35.py), que en el Mac es lo normal: los mismos bits")
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--modelo", default=os.path.expanduser("~/modelos/qwen35-08b-osir"))
    ap.add_argument("--lib", default=LIB)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--crudo", action="store_true", help="sin plantilla de chat")
    ap.add_argument("--compara", help="npz de engine/bench/ort_qwen35.py --guarda: mismos tokens y comparar logits")
    a = ap.parse_args()
    if a.construye:
        construye(a.hilos, a.lib, target=a.target)
        if not a.prompt:
            return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.modelo)
    destino = "cpu" if a.cpu else None
    if a.osir:
        os.environ["OSIR_PASO"] = "osir"
    m = Qwen35GPU(a.modelo, a.lib, destino=destino)
    ref = np.load(a.compara) if a.compara else None
    if ref is not None:
        ids, forzados = [int(t) for t in ref["prompt"]], [int(t) for t in ref["gen"]]
    elif a.crudo:
        ids, forzados = tok(a.prompt)["input_ids"], None
    else:
        ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True,
                                      enable_thinking=False)
        ids, forzados = list(ids["input_ids"] if hasattr(ids, "keys") else ids), None
    eos = {248044, 248046}
    t0 = time.perf_counter()
    for idx, t in enumerate(ids):
        lg = m.paso(t, logits=(idx == len(ids) - 1))
    t1 = time.perf_counter()
    salida, gen, pasos = [lg], [], []
    n = len(forzados) if forzados is not None else a.tokens
    for j in range(n):
        sig = forzados[j] if forzados is not None else int(np.argmax(lg))
        gen.append(sig)
        if sig in eos:
            break
        tp = time.perf_counter()
        lg = m.paso(sig, logits=True)
        pasos.append(time.perf_counter() - tp)
        salida.append(lg)
    t2 = time.perf_counter()
    print(tok.decode(gen, skip_special_tokens=True))
    med = 1000 * float(np.median(pasos)) if pasos else 0.0
    p95 = 1000 * float(np.percentile(pasos, 95)) if pasos else 0.0
    etq = "qwen35-cpu" if a.cpu else "qwen35-gpu"
    print(f"[{etq}] prompt {len(ids)} tokens en {t1 - t0:.2f} s; {len(gen)} generados en {t2 - t1:.2f} s "
          f"({len(gen) / (t2 - t1):.2f} tokens/s, {1000 * (t2 - t1) / len(gen):.1f} ms/token; "
          f"mediana de un paso {med:.1f} ms, p95 {p95:.1f} ms); "
          f"{m.repetidos} pasos repetidos sin lote")
    if ref is not None:
        r = ref["logits"]
        k = min(len(r), len(salida))
        o = np.array(salida[:k])
        err = np.abs(o - r[:k]).max(axis=1) / np.abs(r[:k]).max(axis=1)
        iguales = (o.argmax(1) == r[:k].argmax(1)).sum()
        top5 = np.mean([len(set(np.argsort(-o[j])[:5]) & set(np.argsort(-r[j])[:5])) for j in range(k)])
        print(f"[compara] {k} posiciones: argmax igual en {iguales}, top-5 en común {top5:.1f} de 5, "
              f"error relativo máximo {err.max():.2e} (mediana {np.median(err):.2e})")


if __name__ == "__main__":
    main()
