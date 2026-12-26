"""Comprueba los programas de consola y la biblioteca de texto contra Python.

    python3 examples/consola/pruebas.py DIR_PROGRAMAS LIBTEXTO

DIR_PROGRAMAS: donde están suma, lineas, numeros, dialogo y avance (examples/consola/compila.sh).
LIBTEXTO: lib/texto/texto.osir compilada con `osirc build-lib`.
"""
import ctypes as C
import os
import pty
import random
import re
import select
import subprocess
import sys

M = 2**64
BLOQUE = 1 << 20


def corre(prog, datos, *args, tuberia=False):
    if tuberia:  # Trozos pequeños y desiguales: las lecturas cortas no son el final.
        r, w = os.pipe()
        p = subprocess.Popen([prog, *args], stdin=r, stdout=subprocess.PIPE)
        os.close(r)
        i, azar = 0, random.Random(len(datos))
        while i < len(datos):
            n = azar.choice((1, 7, 4096, 65536, 300000))
            os.write(w, datos[i:i + n]) if n <= 4096 else _todo(w, datos[i:i + n])
            i += n
        os.close(w)
        out = p.stdout.read()
        assert p.wait() == 0
        return out
    with open(os.path.join(os.environ.get("TMPDIR", "/tmp"), f"consola{os.getpid()}"), "w+b") as f:
        os.unlink(f.name)
        f.write(datos)
        f.flush()
        f.seek(0)
        return subprocess.run([prog, *args], stdin=f, stdout=subprocess.PIPE, check=True).stdout


def _todo(fd, datos):
    while datos:
        datos = datos[os.write(fd, datos):]


def suma(datos):
    return b"%d\n" % (sum(int(x) for x in re.findall(rb"[0-9]+", datos)) % M)


def pega(a, b, en):
    """Relleno para que el trozo b quede partido en la posición `en`."""
    return a + b" " * (en - len(a) - len(b) // 2) + b


def programas(d):
    s, l, n = (os.path.join(d, x) for x in ("suma", "lineas", "numeros"))
    azar = random.Random(1)
    muchos = b"\n".join(b"%d" % azar.randrange(10**azar.randrange(1, 20)) for _ in range(400_000))
    casos = [b"", b"\n", b"0", b"7", b"007\n", b"18446744073709551615", b"18446744073709551615\n1\n", b"abc", b"1a2b3",
             b"12 abc 34,5x\n6", b"\xff\x001\xb02\x003\x80", b"99999999 100000000 9999999999999999 10000000000000000",
             pega(b"5 ", b"1234567890123456789", BLOQUE) + b" 3", pega(b"", b"1234567890123456789", 2 * BLOQUE) + b"\n8",
             b" " * (BLOQUE - 1) + b"4", b" " * BLOQUE + b"4", b" " * (BLOQUE - 3) + b"123", b"1" * 40, b"9 " * BLOQUE, muchos, muchos + b"\n"]
    for c in casos:
        for tub in (False, True):
            r = corre(s, c, tuberia=tub)
            assert r == suma(c), (c[:40], len(c), tub, r, suma(c))
            r = corre(l, c, tuberia=tub)
            assert r == b"%d\n" % c.count(b"\n"), (c[:40], len(c), tub, r)
    for k in (0, 1, 2, 10, 65535, 65536, 65537, 131072, 196608, 196609, 1_200_001):
        r = subprocess.run([n, str(k)], stdout=subprocess.PIPE, check=True).stdout
        assert r == b"".join(b"%d\n" % i for i in range(k)), k


def dialogo(prog):
    """En un terminal de verdad: cada respuesta llega sin esperar a la línea siguiente."""
    lineas = [(b"1 2 3", 6), (b"", 0), (b"7" * 19, int(b"7" * 19)), (b"x4y5", 9)]
    amo, esclavo = pty.openpty()
    p = subprocess.Popen([prog], stdin=esclavo, stdout=subprocess.PIPE)
    os.close(esclavo)

    def lee(n):
        listo, _, _ = select.select([p.stdout], [], [], 20)
        assert listo, "el programa no contesta"
        r = b""
        while len(r) < n:
            c = os.read(p.stdout.fileno(), n - len(r))
            assert c, "el programa ha acabado antes de tiempo"
            r += c
        return r
    for texto, total in lineas:
        assert lee(2) == b"> "
        os.write(amo, texto + b"\n")
        esperado = b"= %d\n" % total
        assert lee(len(esperado)) == esperado
    assert lee(2) == b"> "
    os.write(amo, b"\x04")
    assert lee(1) == b"\n" and p.wait(20) == 0
    os.close(amo)
    # Con ficheros y tuberías, también líneas más largas que el búfer y sin salto final.
    datos = b"5 5\n" + b"1 " * 512 + b"\n" + b"1 " * 700 + b"\n8"
    trozos = [b"5 5", b"1 " * 512, b"", b"1 " * 512, b"1 " * 188, b"8"]
    esperado = b"".join(b"> = " + suma(t) for t in trozos) + b"> \n"
    for tub in (False, True):
        assert corre(prog, datos, tuberia=tub) == esperado


def avance(prog):
    """Con la consola sin leer, el cálculo acaba igual. Lo que cupo sale después, entero y en orden."""
    for salida in (os.pipe(), pty.openpty()):
        p = subprocess.Popen([prog], stdout=salida[1], stderr=subprocess.PIPE)
        os.close(salida[1])
        listo, _, _ = select.select([p.stderr], [], [], 20)
        assert listo, "se ha quedado esperando a la consola"
        perdidas = int(p.stderr.readline().split()[0])
        assert p.poll() is None and perdidas > 0
        datos = b""
        while True:
            try:
                c = os.read(salida[0], 1 << 16)
            except OSError:  # Linux contesta EIO cuando el otro lado del terminal se cierra.
                break
            if not c:
                break
            datos += c
        assert p.wait(20) == 0
        os.close(salida[0])
        lineas = [int(x) for x in datos.split()]
        assert perdidas + len(lineas) == 300_000 and lineas == sorted(set(lineas)), (perdidas, len(lineas))


def biblioteca(ruta):
    lib = C.CDLL(ruta)
    P8, P64, N = C.POINTER(C.c_uint8), C.POINTER(C.c_uint64), C.c_uint64

    def f(nombre, *tipos):
        g = getattr(lib, nombre)
        g.restype, g.argtypes = N, tipos
        return g
    lee = f("texto_lee_u64s", P8, N, N, P64, N, P64, N)
    cierra = f("texto_cierra_u64", P64, N, P64, N)
    pon = f("texto_pon_u64s", P64, N, N, C.c_uint8, P8, N, N)
    cuenta = f("texto_cuenta", P8, N, N, C.c_uint8)
    busca = f("texto_busca", P8, N, N, N, C.c_uint8)
    posiciones = f("texto_posiciones", P8, N, C.c_uint8, P64, N)
    azar = random.Random(2)

    # Escribir y volver a leer, con las fronteras de cada número de cifras.
    vals = [0, 1, 9, 10, 99, 100, M - 1, M - 2]
    for k in range(1, 20):
        vals += [10**k - 1, 10**k, 10**k + 1]
    vals += [azar.randrange(2**azar.randrange(1, 65)) for _ in range(20000)]
    xs = (N * len(vals))(*vals)
    out = (C.c_uint8 * (21 * len(vals) + 8))()
    fin = pon(xs, len(vals), len(vals), 32, out, len(out), 0)
    texto = bytes(out[:fin])
    assert texto == b"".join(b"%d " % v for v in vals)

    # Tandas de cualquier número de enteros y desde cualquier sitio. Fuera de lo suyo no se toca nada.
    for n in (1, 11, 47, 48, 49, 60, 63, 64, 65, 76, 95, 96, 97, 140, 500):
        for p in (0, 1, 23, 24, 25, 99):
            for cifras in ((1, 1), (1, 8), (7, 9), (1, 16), (16, 17), (1, 20)):
                v = [min(M - 1, azar.randrange(10**azar.randint(*cifras))) for _ in range(n)]
                bien = b"".join(b"%d," % k for k in v)
                fondo = azar.randbytes(p + 21 * n + 8 + 64)
                y = (C.c_uint8 * len(fondo)).from_buffer_copy(fondo)
                fin = pon((N * n)(*v), n, n, 44, C.cast(C.byref(y, 32), P8), p + 21 * n + 8, p)
                y = bytes(y)
                assert y[:32 + fin] == fondo[:32 + p] + bien and y[-32:] == fondo[-32:], (n, p, cifras)

    # Leer el mismo texto por bloques de cualquier tamaño, con basura en el margen.
    for paso in (1, 2, 3, 7, 8, 9, 64, 1000, 10**9):
        t = texto if paso > 9 else texto[:4000]
        dst, est = (N * (len(t) // 2 + 4))(), (N * 3)()
        for i in range(0, len(t), paso):
            trozo = t[i:i + paso]
            x = (C.c_uint8 * (len(trozo) + 8)).from_buffer_copy(trozo + b"77777777")
            lee(x, len(x), len(trozo), dst, len(dst), est, 3)
        n = cierra(dst, len(dst), est, 3)
        assert list(dst[:n]) == [int(v) for v in t.split()], paso

    # Bytes: contar, buscar y localizar, con x acabando a ras del margen.
    for largo in (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 5000):
        for alfabeto in (b"\n", b"a\n", bytes(range(256)), b"abcdefghijklmnopqrstuvwxyz\x0b\x09\x8a"):
            d = bytes(azar.choice(alfabeto) for _ in range(largo))
            x = (C.c_uint8 * (largo + 8)).from_buffer_copy(d + b"\n" * 8)
            assert cuenta(x, len(x), largo, 10) == d.count(b"\n")
            for desde in {0, 1, largo // 2, largo, largo + 5}:
                q = d.find(b"\n", desde)
                esperado = q if q >= 0 else largo
                assert busca(x, len(x), desde, largo, 10) == esperado, (largo, desde)
            if largo:
                pos = (N * largo)()
                k = posiciones(x, largo, 10, pos, largo)
                assert list(pos[:k]) == [i for i, c in enumerate(d) if c == 10]
    # Localizar cambia de forma según las que va encontrando: zonas llenas, vacías y mezcladas,
    # con el sitio justo o de sobra y sin tocar lo que hay detrás.
    for _ in range(80):
        d = bytearray()
        while len(d) < 9000:
            cada = azar.choice((1, 2, 5, 12, 40, 300, 5000))
            d += bytes(10 if azar.randrange(cada) == 0 else 97 for _ in range(azar.randrange(1, 3000)))
        esperado = [i for i, c in enumerate(d) if c == 10]
        sitio = len(esperado) + azar.choice((0, 1, 63, 72, 300))
        pos = (N * (sitio + 8))(*[7] * (sitio + 8))
        k = posiciones((C.c_uint8 * len(d)).from_buffer_copy(d), len(d), 10, pos, sitio)
        assert list(pos[:k]) == esperado and pos[sitio:] == [7] * 8


if __name__ == "__main__":
    programas(sys.argv[1])
    dialogo(os.path.join(sys.argv[1], "dialogo"))
    avance(os.path.join(sys.argv[1], "avance"))
    biblioteca(sys.argv[2])
    print("OK")
