"""El fichero de pesos preparado (preparado.py y lib/llm/pesos.osir): los mismos pesos y los mismos tokens que con los originales, y
rechazo de lo que está cortado, estropeado o es de otra versión.

    python3 engine/test_preparado.py --lib build/libllm_lote.dylib

Con modelos pequeños al azar, sin descargar nada. Con los de verdad, benchmarks/ejecutor/arranque_pesos.py.
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

# Fuera del lote, el reparto entre CPU y GPU cambia en cada llamada y con él el orden de las sumas.
os.environ["OSIR_GPU_PERCENT"] = "0"
os.environ["OSIR_PASO"] = "osir"
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dflash_gpu  # noqa: E402
import preparado as pr  # noqa: E402
import test_especula as te  # noqa: E402
from cuantiza import Q4B, Q4F, q4b_empaqueta  # noqa: E402
from glimmer import Glimmer  # noqa: E402
from glimmer_gpu import GlimmerGPU  # noqa: E402
from qwen35_gpu import Qwen35GPU  # noqa: E402
from qwen35 import Qwen35  # noqa: E402

RNG = np.random.default_rng(4)
CALLA = contextlib.redirect_stderr


def igual(a, b, donde):
    """El mismo contenido, tipo y forma, sea un tensor, una matriz de 4 bits o un dict de ellos."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), donde
        for k in a:
            igual(a[k], b[k], f"{donde}.{k}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), donde
        for i, (x, y) in enumerate(zip(a, b)):
            igual(x, y, f"{donde}[{i}]")
    elif isinstance(a, (Q4F, Q4B)):
        assert type(a) is type(b), donde
        igual([a.qs, a.sc, a.zp], [b.qs, b.sc, b.zp], donde)
    elif isinstance(a, np.ndarray):
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes()), f"{donde}: otro tensor"
    else:
        assert a == b, donde


def del_fichero(pre, *zonas):
    """¿Son esas zonas las del fichero, sin copiar?"""
    suyas = {(z.ctypes.data, z.nbytes) for z in pre.zonas}
    return all((z.ctypes.data, z.nbytes) in suyas for z in zonas)


def dos(abre, directorio, lib):
    """El modelo con los originales y con el fichero preparado."""
    with mock.patch.dict(os.environ, OSIR_PREPARADO="0"):
        a = abre()
    ruta, n = pr.prepara(directorio, lib)
    assert os.path.getsize(ruta) == n and os.listdir(directorio).count(pr.NOMBRE) == 1 and not [f for f in os.listdir(directorio) if f.endswith(".tmp")]
    pr.comprueba(ruta, lib)
    b = abre()
    assert isinstance(a.pre, pr.DelModelo) and isinstance(b.pre, pr.Preparado)
    return a, b


def glimmer_y_borrador(tmp, lib):
    d = os.path.join(tmp, "m")
    te.glimmer(d, (lib, lib))
    a, b = dos(lambda: Glimmer(d, lib, lib, contexto=256, residente=False), d, lib)
    igual([a.embed, a.lm_head, a.norm, a.capas], [b.embed, b.lm_head, b.norm, b.capas], "glimmer")
    ga, gb = GlimmerGPU.desde(a, lib), GlimmerGPU.desde(b, lib)
    assert del_fichero(b.pre, gb.motor.pq, gb.motor.ps, gb.motor.pz), "los pesos de Glimmer se han copiado"
    tokens = RNG.integers(0, te.V, 40)
    for t in tokens:
        assert ga.paso(int(t)).tobytes() == gb.paso(int(t)).tobytes(), "otros logits"
    print("ok: Glimmer, mismos pesos y mismos bits en 40 tokens, sin copiar los pesos")
    for v2, q4 in ((True, True), (True, False), (False, True)):
        e = os.path.join(tmp, f"b{v2:d}{q4:d}")
        with mock.patch.dict(os.environ, OSIR_PREPARADO="0"):
            te.borrador(e, a, v2=v2, q4=q4)
        x, y = dos(lambda: dflash_gpu.DFlash(e, ga.g, ga.embebe, ga.cabeza, 256), e, lib)
        igual([x.fc, x.norma_contexto, x.norma, x.capas], [y.fc, y.norma_contexto, y.norma, y.capas], "borrador")
        if v2:
            igual([x.proyeccion, x.anterior, x.siguiente], [y.proyeccion, y.anterior, y.siguiente], "selector")
        salen = []
        for g, vale in ((ga, "0"), (gb, "1")):
            with mock.patch.dict(os.environ, OSIR_PREPARADO=vale):
                z = dflash_gpu.abre(e, g)
            g.reinicia()
            _, oc = g.bloque(tokens[:12], z.capas_maestro)
            z.observa(tokens[:12], oc)
            salen.append(z.propone(int(tokens[12]), z.k)[0])
            if vale == "1":
                pesos = [w for w, hay in zip(z._pesos, (q4, q4, q4, v2 or not q4)) if hay]
                assert del_fichero(z.pre, *pesos), "los pesos del borrador se han copiado"
            z.cierra()
        assert salen[0] == salen[1], f"otros tokens: {salen}"
        print(f"ok: borrador DFlash{'-2' * v2} {'INT4' if q4 else 'bf16'}, mismos pesos y {len(salen[0])} tokens iguales, sin copiar los pesos")
    ga.cierra(True)
    gb.cierra(True)


def qwen(d, capas=4, V=192):
    """Un Qwen3.5 pequeño en disco, como lo deja qwen35_extrae.py."""
    os.makedirs(d)
    D = 128
    c = {"num_hidden_layers": capas, "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(capas)], "hidden_size": D,
         "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e4},
         "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "rms_norm_eps": 1e-6,
         "vocab_size": V}
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"text_config": c}, f)

    def pon(nombre, a):
        np.save(os.path.join(d, nombre + ".npy"), a)

    def mat(nombre, o, k):
        pon(nombre + ".qs", q4b_empaqueta(RNG.integers(0, 16, (o, k), np.uint8)))
        pon(nombre + ".sc", (RNG.uniform(0.5, 1, (o, k // 32)) * 0.25 / np.sqrt(k)).astype(np.float32))
        pon(nombre + ".zp", -RNG.integers(6, 10, (o, k // 32)).astype(np.float32))

    def vec(nombre, *forma, media=1.0):
        pon("model." + nombre, (media + 0.1 * RNG.standard_normal(forma)).astype(np.float32))
    mat("embed_tokens", V, D)
    mat("lm_head", V, D)
    vec(f"layers.{capas}.final_norm_layernorm.weight", D)
    for i, t in enumerate(c["layer_types"]):
        p = f"layers.{i}."
        vec(p + "input_layernorm.weight", D)
        vec(p + "post_attention_layernorm.weight", D)
        for n, o, k in (("gate_proj", 256, D), ("up_proj", 256, D), ("down_proj", D, 256)):
            mat(p + "mlp." + n, o, k)
        if t == "full_attention":
            for n, o, k in (("q_proj", 256, D), ("k_proj", 64, D), ("v_proj", 64, D), ("o_proj", D, 128)):
                mat(p + "attn." + n, o, k)
            vec(p + "attn.q_norm.layernorm.weight", 64)
            vec(p + "attn.k_norm.layernorm.weight", 64)
        else:
            for n, o, k in (("in_proj_qkv", 192, D), ("in_proj_z", 64, D), ("in_proj_b", 2, D), ("in_proj_a", 2, D), ("out_proj", D, 64)):
                mat(p + "gdn." + n, o, k)
            vec(p + "gdn.conv1d.weight", 192, 4, media=0.2)
            vec(p + "gdn.A_neg_exp", 2, media=-1.0)
            vec(p + "gdn.dt_bias", 2, media=0.0)
            vec(p + "gdn.norm.weight", 32)


def qwen35(tmp, lib):
    d = os.path.join(tmp, "q")
    qwen(d)
    a, b = dos(lambda: Qwen35(d, lib, lib, contexto=32), d, lib)
    igual([a.embed, a.lm_head, a.norm, a.capas], [b.embed, b.lm_head, b.norm, b.capas], "qwen3.5")
    with mock.patch.dict(os.environ, OSIR_PASO="osir"):
        ma, mb = (Qwen35GPU.desde(m, lib, chunk=8) for m in (a, b))
    pa, pb = ma.motor, mb.motor
    igual([pa.pq, pa.ps, pa.pz, pa.pv], [pb.pq, pb.ps, pb.pz, pb.pv], "zonas")
    assert del_fichero(b.pre, pb.pq, pb.ps, pb.pz) and not del_fichero(b.pre, pa.pq), "los pesos de Qwen3.5 se han copiado"
    for t in RNG.integers(0, 192, 20):
        assert ma.paso(int(t)).tobytes() == mb.paso(int(t)).tobytes(), "otros logits"
    with mock.patch.dict(os.environ, OSIR_PREPARADO="0"):
        c = Qwen35(d, lib, lib, contexto=32, paneles=True)
    e = Qwen35(d, lib, lib, contexto=32, paneles=True)
    for t in RNG.integers(0, 192, 8):
        assert c.paso(int(t)).tobytes() == e.paso(int(t)).tobytes(), "otros logits con paneles"
    print("ok: Qwen3.5, mismos pesos y mismos bits en 20 tokens, sin copiar los pesos, y 8 con paneles")


def fallo(ruta, lib, original=0):
    """Con qué número lo rechaza OSIR, o 0."""
    with open(ruta, "rb") as f:
        return pr._llama(pr._funciones(lib).pe_mira, f.fileno(), original)[0]


def rotos(tmp, lib):
    """Lo que se rechaza al abrir y al leerlo entero."""
    ruta, L = os.path.join(tmp, "roto.pesos"), pr._funciones(lib)
    q4f = Q4F(RNG.integers(0, 256, (6, 256), np.uint8), RNG.random((6, 2)).astype(np.float16), RNG.random((6, 2)).astype(np.float16))
    q4b = Q4B(RNG.integers(0, 256, (8, 64), np.uint8), RNG.random((8, 4)).astype(np.float32), RNG.integers(0, 16, (8, 4), np.uint8))
    ts = {"m": [q4f, q4f.filas(slice(0, 3))], "m2": [q4f], "ñandú": [q4b], "q2": [q4b], "w": [RNG.integers(0, 65536, (3, 7), np.uint16)], "v": [np.arange(24, dtype=np.float32).reshape(2, 3, 4)],
          "s": [np.arange(5, dtype=np.float32)], "aparte": [np.arange(70000, dtype=np.float32)]}
    total = pr.guarda(ruta, [(n, lambda v=v: v, n == "aparte") for n, v in ts.items()], lib, original=77, modelo=9)
    p = pr.Preparado(ruta, lib, 77)
    for n, v in ts.items():
        igual(pr.une(v), p(n), n)
    assert p.juntos == p.zonas[-1].ctypes.data - p.zonas[0].ctypes.data + 65536 and p("aparte").ctypes.data == p.zonas[-1].ctypes.data
    assert p.modelo == 9 and len({p.fichas[n][1] for n in ("v", "s", "aparte")}) == 2
    igual(p("ñandú").zp4, pr._ceros4(q4b), "zp4")
    try:
        p("otro")
        raise AssertionError("da un tensor que no está")
    except ValueError as e:
        assert "otro" in str(e)
    bueno = open(ruta, "rb").read()
    assert total == len(bueno) and fallo(ruta, lib) == fallo(ruta, lib, 77) == 0 and fallo(ruta, lib, 78) == 7
    cab, np_ = int(np.frombuffer(bueno, np.uint64, 4)[3]), 16
    nz, nt = (int(x) for x in np.frombuffer(bueno, np.uint64, 13)[10:12])

    def con(cambia, suma=False):
        """El fichero con ese cambio en las palabras de la cabecera, con su suma bien puesta si `suma`."""
        w = np.frombuffer(bueno, np.uint8).copy()
        c = w[:cab].view(np.uint64)
        cambia(c)
        if suma:
            c[7] = L.pe_tramo(c.ctypes.data, len(c), 8, len(c) - 8)
        with open(ruta, "wb") as f:
            f.write(w.tobytes())
        return fallo(ruta, lib)

    def pon(i, v):
        return lambda c: c.__setitem__(i, v)

    # Cortado por cualquier sitio, o con algo de más.
    for n in (0, 1, 7, 8, 511, 65535, 65536, 65537, cab, total - 65536, total - 1, total + 1, total + 65536):
        with open(ruta, "wb") as f:
            f.write((bueno + bytes(65536))[:n])
        assert fallo(ruta, lib) == 4, f"{n} bytes de {total}: {fallo(ruta, lib)}"
    assert con(pon(0, 1)) == 2 and con(pon(1, 2)) == 3 and con(pon(1, 0)) == 3 and con(pon(2, total + 65536)) == 4
    assert [con(pon(3, v)) for v in (0, 1, cab + 8, total + 65536, 2**64 - 65536)] == [5] * 5
    # Un bit cualquiera de la cabecera.
    usadas = 16 + 8 * (nz + nt) + 8
    for i in range(7, usadas):
        for bit in (0, 31, 32, 63):
            assert con(lambda c: c.__setitem__(i, c[i] ^ np.uint64(1 << bit))) == 5, f"palabra {i}, bit {bit}"
    assert con(pon(cab // 8 - 1, 1)) == 5
    # Con la suma bien puesta, un índice que se sale o se pisa. Nada de esto puede leer fuera del fichero.
    z, t, enorme = np_, np_ + 8 * nz, 2**64 - 1
    c0 = np.frombuffer(bueno, np.uint64, cab // 8)
    malos = [(10, 65), (10, enorme), (11, 2**20 + 1), (11, enorme), (11, cab // 64), (12, 2**30 + 1), (12, enorme), (12, cab)]
    for k in range(nz):
        a, n = (int(x) for x in c0[z + 8 * k:][:2])
        malos += [(z + 8 * k, v) for v in (0, a + 1, a - 65536 if a > cab else 0, total + 65536, enorme - 65535)]
        malos += [(z + 8 * k + 1, v) for v in (total, enorme, 2**63)] + [(z + 8 * k + 2, v) for v in (0, 1, 2, 3, 4, 5, 6, enorme) if v != c0[z + 8 * k + 2]
                                                                                       and not (k == 5 and v == 4)] + [(z + 8 * k + 4, 2)]  # Los ceros de un Q4B pueden ser u8 o f32.
        if k + 1 < nz:
            malos.append((z + 8 * k + 1, n + 65536))
    for k in range(nt):
        i, cl = t + 8 * k, int(c0[t + 8 * k])
        malos += [(i, 0), (i, 5), (i, 1 + cl % 4), (i + 1, nz), (i + 1, enorme), (i + 2, 2**60), (i + 2, enorme), (i + 2, int(c0[i + 2]) + (2**20 & ~255)),
                  (i + 3, 2**20 - 1), (i + 3, enorme), (i + 4, 2**20 - 256), (i + 4, enorme), (i + 5, cab), (i + 5, enorme), (i + 6, cab), (i + 6, enorme), (i + 7, 2**19)]
        if cl < 3:
            malos += [(i + 1, int(c0[i + 1]) + 1), (i + 2, int(c0[i + 2]) + 1), (i + 4, int(c0[i + 4]) + 1), (i + 7, 1)]
    for i, v in malos:
        assert con(pon(i, v), suma=True) == 6, f"palabra {i} = {v}: {con(pon(i, v), suma=True)}"
    # Los pesos: abrir no los lee, comprobar sí. El primer byte, el último y una página a cero de cada zona.
    zonas = [(int(a), int(n)) for a, n in c0[z:z + 8 * nz].reshape(nz, 8)[:, :2]]
    for k, (a, n) in enumerate(zonas):
        for de, cuantos in ((a, 1), (a + n - 1, 1), (a, min(n, 16384))):
            w = bytearray(bueno)
            w[de:de + cuantos] = bytes(cuantos) if cuantos > 1 else bytes([w[de] ^ 128])
            with open(ruta, "wb") as f:
                f.write(w)
            assert fallo(ruta, lib) == 0
            try:
                pr.comprueba(ruta, lib)
                raise AssertionError(f"zona {k}: no ve {cuantos} bytes cambiados en {de}")
            except ValueError as e:
                assert f"zona {k}" in str(e), e
    with open(ruta, "wb") as f:
        f.write(bueno)
    pr.comprueba(ruta, lib)
    # Con una sola zona, un tensor que dice estar en la siguiente, que no existe.
    pr.guarda(ruta, [("v", lambda: ts["v"], False)], lib)
    bueno = open(ruta, "rb").read()
    assert con(lambda c: None, suma=True) == 0 and con(pon(16 + 8 + 1, 1), suma=True) == 6
    print(f"ok: 13 cortes, {4 * (usadas - 7)} bits de la cabecera, {len(malos)} índices que no cuadran y {3 * nz} daños en los pesos, rechazados")
    # La suma por partes es la misma que de una vez.
    for n in (0, 1, 2, 255, 256, 257, 5000):
        x = RNG.integers(0, 2**63, n, np.uint64)
        assert L.pe_suma(x.ctypes.data, n) == L.pe_tramo(x.ctypes.data, n, 0, n), n


def se_apana(tmp, lib):
    """Qué hace el modelo cuando el fichero no vale: lo dice y usa los originales; sin originales, falla."""
    d = os.path.join(tmp, "a")
    te.glimmer(d, (lib, lib))
    st, ruta = os.path.join(d, "model.safetensors"), os.path.join(d, pr.NOMBRE)
    abre = lambda: Glimmer(d, lib, lib, contexto=32, residente=False)  # noqa: E731

    def aviso():
        with CALLA(io.StringIO()) as e:
            m = abre()
        return type(m.pre), e.getvalue()
    pr.prepara(d, lib)
    assert aviso()[0] is pr.Preparado
    s = os.stat(st)
    os.utime(st, ns=(s.st_atime_ns, s.st_mtime_ns + 1))
    clase, texto = aviso()
    assert clase is pr.DelModelo and pr.FALLOS[7] in texto, texto
    pr.prepara(d, lib)
    assert aviso()[0] is pr.Preparado
    os.truncate(ruta, os.path.getsize(ruta) - 65536)
    clase, texto = aviso()
    assert clase is pr.DelModelo and pr.FALLOS[4] in texto, texto
    pr.prepara(d, lib)
    # Se puede volver a preparar mientras otro lo usa: el suyo no cambia.
    m = abre()
    antes = m.lm_head.qs.tobytes()
    te.glimmer(d, (lib, lib))
    pr.prepara(d, lib)
    assert m.lm_head.qs.tobytes() == antes and abre().lm_head.qs.tobytes() != antes
    os.remove(st)  # Sin los originales sigue valiendo.
    assert aviso()[0] is pr.Preparado
    os.truncate(ruta, 65536)
    try:
        abre()
        raise AssertionError("abre un fichero cortado sin tener los originales")
    except ValueError as e:
        assert pr.FALLOS[4] in str(e)
    # Un fallo a mitad no deja nada ni toca el que había.
    te.glimmer(d, (lib, lib))
    pr.prepara(d, lib)
    antes = open(ruta, "rb").read()
    for que in (dict(target=pr.os, attribute="fsync"), dict(target=pr.np, attribute="array_equal", return_value=False), dict(target=pr.shutil, attribute="disk_usage", return_value=mock.Mock(free=1000))):
        if "return_value" not in que:
            que["side_effect"] = OSError("disco")
        with mock.patch.object(**que):
            try:
                pr.prepara(d, lib)
                raise AssertionError(f"no falla con {que}")
            except OSError:
                pass
        assert open(ruta, "rb").read() == antes and not [f for f in os.listdir(d) if f.endswith(".tmp")]
    print("ok: si no vale, lo dice y usa los originales; sin originales, falla; un fallo al preparar no deja nada a medias")


def adelanta(tmp, lib):
    """La lectura por delante lee lo que falta, y solo eso."""
    ruta, L = os.path.join(tmp, "largo.bin"), pr._funciones(lib)
    with open(ruta, "wb") as f:
        f.write(RNG.bytes(20 << 20))
    v = np.zeros(1, np.uint8)
    with open(ruta, "rb") as f:
        lee = lambda de, hasta: L.pe_adelanta(f.fileno(), de, hasta, v.ctypes.data, 1)  # noqa: E731
        assert lee(0, 20 << 20) == 0, "vuelve a leer lo que está en memoria"
        assert lee(5, 5) == lee(9 << 20, 3) == 0
        if te.sys.platform == "darwin":
            assert enfria(ruta) == 0
            assert lee(9 << 20, 1 << 40) == 12 << 20, "del segundo trozo al final"
            assert lee(0, 20 << 20) == 8 << 20, "solo faltaba el primero"
            enfria(ruta)
            os.pread(f.fileno(), 1 << 20, 0)
            leidos = lee(0, 8 << 20)
            assert 0 < leidos <= 7 << 20 and leidos % (1 << 20) == 0, f"de ese trozo faltaba todo menos el principio: {leidos}"
            assert lee(0, 8 << 20) == 0
    print("ok: la lectura por delante lee lo que falta, y solo eso")


def enfria(ruta):
    """Echa el fichero de la caché del sistema (macOS) y da la parte que sigue en ella."""
    import ctypes as C
    c, P, Z = C.CDLL(None), C.c_void_p, C.c_size_t
    c.mmap.restype, c.mmap.argtypes = P, [P, Z, C.c_int, C.c_int, C.c_int, C.c_int64]
    c.msync.argtypes, c.munmap.argtypes, c.mincore.argtypes = [P, Z, C.c_int], [P, Z], [P, Z, P]
    with open(ruta, "rb") as f:
        n = os.path.getsize(ruta)
        m, v = c.mmap(None, n, 1, 1, f.fileno(), 0), np.zeros(-(-n // os.sysconf("SC_PAGE_SIZE")), np.uint8)
        c.msync(m, n, 2)  # MS_INVALIDATE
        c.mincore(m, n, v.ctypes.data)
        c.munmap(m, n)
    return (v & 1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    lib = os.path.abspath(ap.parse_args().lib)
    tmp = tempfile.mkdtemp()
    try:
        for prueba in (rotos, adelanta, se_apana, qwen35, glimmer_y_borrador):
            with CALLA(io.StringIO()) as e:
                try:
                    prueba(tmp, lib)
                except BaseException:
                    sys.__stderr__.write(e.getvalue()[-2000:])
                    raise
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
