"""Los kernels CUDA de un módulo OSIR, ejecutados en la CPU (sin GPU).

`osirc emit-gpu --target=ptx` da CUDA C; compilado con `-DOSIR_CUDA_EMU` es C++ normal
en el que cada kernel calcula un hilo de la rejilla. Esta clase hace de host: tiene la
misma interfaz que la biblioteca de CPU (`ctypes.CDLL` de `osirc build-lib`, las slices
como puntero y longitud, los escalares como u64) y por debajo lanza los kernels de la
función hilo a hilo, como haría el runtime en la GPU.

Sirve para comprobar sin GPU que la traducción a CUDA de los núcleos del LLM da lo
mismo que la CPU (engine/test_cuda_emu.py). La rejilla la recorre
engine/cuda_emu_lanza.cpp; los kernels con un warp por fila usan 32 hilos del sistema.

Solo sabe hacer de host para funciones cuyo nivel superior son `par_for`/`par_map`,
parámetros `u64` o `f32`, y escalares `u64` o `u32` calculados con `shr`, `shl`, `min`,
`max`, `add`, `sub`, `mul`, `div` o convertidos a `u32` o `f32`.
"""

import ctypes
import os
import re
import subprocess

import numpy as np

_OPS = {
    "shr": lambda a, b: a >> b,
    "shl": lambda a, b: a << b,
    "min": min,
    "max": max,
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a // b,
}
_TIPOS = {"u64": np.uint64, "u32": np.uint32, "f32": np.float32}


def _escalar(tipo, v):
    """`v` con el tipo de OSIR; los enteros, módulo 2^bits como en `wrap`."""
    return np.float32(v) if tipo == "f32" else _TIPOS[tipo](int(v) & (2 ** int(tipo[1:]) - 1))


def build(osirc, module, out_dir, cambia=None, **entorno):
    """Emite el CUDA C de `module`, con esas variables de entorno, y lo compila para la CPU. Devuelve (ruta .cu, ruta .so).
    `cambia(texto)`: el CUDA C con un error puesto a propósito."""
    cu = f"{out_dir}/{module.rsplit('/', 1)[-1].removesuffix('.osir')}.cu"
    so = cu.removesuffix(".cu") + "_emu.so"
    subprocess.run([osirc, "emit-gpu", "--target=ptx", module, "-o", cu], check=True, env=os.environ | entorno)
    if cambia:
        with open(cu, encoding="utf-8") as f:
            texto = cambia(f.read())
        with open(cu, "w", encoding="utf-8") as f:
            f.write(texto)
    lanza = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_emu_lanza.cpp")
    subprocess.run(["clang++", "-std=c++20", "-O2", "-DOSIR_CUDA_EMU", "-ffp-contract=off", "-fPIC",
                    "-pthread", "-shared", "-x", "c++", cu, lanza, "-o", so], check=True)
    return cu, so


class _Fn:
    def __init__(self, params, host, kernels):
        self.params = params    # [(nombre, "slice" | "u64" | "f32" ...)] sin los tokens de estado
        self.host = host        # [(nombre, tipo, op o None, a, b)] escalares del nivel superior
        self.kernels = kernels  # [(nombre, [descripción de cada buffer], hilos por fila)]


def _parse_module(osir_src, cu_src):
    fns = {}
    for m in re.finditer(r"^fn (\w+)<[^>]*>\((.*?)\)\s*->.*?\{(.*?)^\}", osir_src, re.S | re.M):
        name, params_src, body = m.groups()
        params = []
        for p in re.finditer(r"(\w+):\s*(slice|u64|i64|u32|f32|st)\b", params_src):
            if p.group(2) != "st":
                params.append((p.group(1), p.group(2)))
        host = []
        top = re.split(r"= par_", body, maxsplit=1)[0]  # lo de antes del primer bucle
        for h in re.finditer(r"^\s*(%\w+) = (?:(u64|u32)\.(\w+)<wrap>\((\S+?), (\S+?)\)"
                             r"|cast<(u32|f32)<(?:wrap|ieee754)>>\((\S+?)\))\s*$", top, re.M):
            var, tipo, op, a, b, cast, src = h.groups()
            host.append((var, tipo, op, a, b) if op else (var, cast, None, src, None))
        fns[name] = _Fn(params, host, [])
    for m in re.finditer(r"// Buffers: (.*)\nextern \"C\" __global__ void (\w+)\(", cu_src):
        bufs = [b.split("=", 1)[1] for b in m.group(1).split(", ")]
        kname = m.group(2)
        end = cu_src.find("\n}\n", m.end())
        text = cu_src[m.end():end]
        # Hilos por elemento, y elementos por cada tanda de hilos si va por teselas (`osir-tile`).
        tile = re.search(r"// osir-tile (\d+)", text)
        lanes = (32 if tile or "// osir-lanes 32" in text else 1, int(tile.group(1)) if tile else 1)
        fn = re.match(r"(.*)_par_(?:for|map)_\d+$", kname)
        if not fn or fn.group(1) not in fns:
            raise ValueError(f"no sé lanzar {kname}")
        fns[fn.group(1)].kernels.append((kname, bufs, lanes))
    return fns


class EmuLib:
    """Como `ctypes.CDLL(biblioteca de CPU)`, con los kernels CUDA en la CPU."""

    def __init__(self, so_path, osir_path, cu_path):
        self.so = ctypes.CDLL(so_path)
        self.so.osir_emu_lanza.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                           ctypes.c_size_t, ctypes.c_uint, ctypes.c_uint]
        with open(osir_path) as f, open(cu_path) as g:
            self.fns = _parse_module(f.read(), g.read())
        for name in self.fns:
            setattr(self, name, self._caller(name))

    def _caller(self, name):
        fn = self.fns[name]

        def call(*args):
            env, it = {}, iter(args)
            for pname, kind in fn.params:
                if kind == "slice":
                    ptr, n = next(it), next(it)
                    env[pname] = (ctypes.c_void_p(ptr.value), int(n.value))
                elif kind == "f32":
                    env[pname] = np.float32(next(it).value)
                else:
                    env[pname] = _escalar("u32" if kind == "u32" else "u64", next(it).value)
            for var, tipo, op, a, b in fn.host:
                val = lambda s: env[s] if s in env else int(s.split(":")[0])  # noqa: E731
                env[var] = _escalar(tipo, _OPS[op](int(val(a)), int(val(b))) if op else val(a))
            for kname, bufs, lanes in fn.kernels:
                self._launch(kname, bufs, env, lanes)

        return call

    def _launch(self, kname, bufs, env, lanes):
        out = next(b for b in bufs if b.endswith("(escrito)"))
        threads = env[out.split("`")[1]][1]
        keep, ptrs = [], []
        trap = np.zeros(4, np.uint32)
        for b in bufs:
            if b == "n":
                a = np.array([threads], np.uint32)
            elif b == "trap":
                a = trap
            elif b.startswith("len(`"):
                a = np.array([env[b[5:-2]][1]], np.uint64)
            elif b.startswith("`"):
                v = env[b.split("`")[1]]
                if isinstance(v, tuple):
                    ptrs.append(v[0])
                    continue
                a = np.array([v])  # con el tipo de `_escalar`
            else:
                raise ValueError(f"{kname}: buffer {b}")
            keep.append(a)
            ptrs.append(ctypes.c_void_p(a.ctypes.data))
        lanes, tile = lanes
        threads = (threads + tile - 1) // tile
        fn = ctypes.cast(getattr(self.so, kname), ctypes.c_void_p)
        if self.so.osir_emu_lanza(fn, (ctypes.c_void_p * len(ptrs))(*ptrs), len(ptrs), threads, lanes):
            raise ValueError(f"{kname}: {len(ptrs)} argumentos no se admiten")
        if trap[0]:
            raise RuntimeError(f"{kname}: trap {trap[0]:#x}")
