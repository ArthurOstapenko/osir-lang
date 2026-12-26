#!/usr/bin/env python3
"""Prueba examples/red/eco.osir ya compilado contra clientes de verdad: muchos a la vez, uno que
se va a medias, uno que no lee y más clientes que puestos.

    pruebas.py ECO
"""
import os
import random
import resource
import select
import socket
import struct
import subprocess
import sys
import threading
import time


def lee(s, n):
    d = b""
    while len(d) < n:
        c = s.recv(n - len(d))
        assert c, f"cerrado tras {len(d)} de {n} bytes"
        d += c
    return d


class Eco:
    def __init__(self, programa):
        self.p = subprocess.Popen([programa], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        linea = self.p.stdout.readline().split()
        assert linea[0] == b"puerto", linea
        self.puerto = int(linea[1])

    def cliente(self):
        s = socket.create_connection(("127.0.0.1", self.puerto), timeout=20)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def cpu(self):
        """Segundos de CPU gastados hasta ahora."""
        r = subprocess.run(["ps", "-o", "time=", "-p", str(self.p.pid)], capture_output=True, text=True, check=True)
        t = 0.0
        for parte in r.stdout.strip().replace("-", ":").split(":"):
            t = t * 60 + float(parte)
        return t

    def acaba(self):
        self.p.stdin.close()
        linea = self.p.stdout.read()
        assert self.p.wait(10) == 0, (self.p.returncode, linea)
        return int(linea.split(b":")[1].split(b",")[0])


def uno(eco, semilla, fallos):
    try:
        r = random.Random(semilla)
        with eco.cliente() as s:
            for _ in range(20):
                d = r.randbytes(r.choice([1, 7, 100, 4096, 4097, 30000]))
                t = threading.Thread(target=s.sendall, args=(d,))
                t.start()
                assert lee(s, len(d)) == d
                t.join()
    except Exception as e:  # noqa: BLE001 - se cuenta y se enseña al final
        fallos.append((semilla, repr(e)))


def main():
    programa = sys.argv[1]
    eco = Eco(programa)

    # Uno que manda sin leer: el servidor deja de leerle, y los demás siguen.
    sordo = eco.cliente()
    sordo.setblocking(False)
    lleno = 0
    while select.select([], [sordo], [], 0.3)[1]:
        lleno += sordo.send(b"x" * 65536)
    # Uno que se va con un RST a medias.
    for _ in range(5):
        s = eco.cliente()
        s.sendall(b"y" * 200000)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()

    fallos = []
    hilos = [threading.Thread(target=uno, args=(eco, k, fallos)) for k in range(100)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert not fallos, fallos[:3]
    print(f"ok 100 clientes en 64 puestos, con uno que no lee ({lleno} bytes atascados) y cinco cortados")

    # Sin nada que hacer, no gasta CPU.
    # Tampoco con los puestos llenos y gente en la cola.
    varios = [eco.cliente() for _ in range(70)]
    time.sleep(0.3)
    antes = eco.cpu()
    time.sleep(1)
    assert eco.cpu() - antes < 0.05
    for s in varios:  # Al irse los primeros entran los que esperaban.
        s.sendall(b"hola")
        assert lee(s, 4) == b"hola"
        s.close()
    time.sleep(0.3)
    antes = eco.cpu()
    time.sleep(1)
    assert eco.cpu() - antes < 0.05
    print("ok parado no gasta CPU, ni con los puestos llenos")

    # El que no leía recibe lo suyo entero cuando por fin lee.
    sordo.setblocking(True)
    assert lee(sordo, lleno) == b"x" * lleno
    sordo.close()
    atendidos = eco.acaba()
    assert atendidos == 176, atendidos
    print("ok el que no leía recibe todo, y al cerrar la entrada acaba con código 0")

    # Con la consola cerrada, el servidor sigue atendiendo: perderla no lo tira.
    eco = Eco(programa)
    eco.p.stdout.close()
    with eco.cliente() as s:
        s.sendall(b"hola")
        assert lee(s, 4) == b"hola"
    eco.p.stdin.close()
    assert eco.p.wait(10) == 1, eco.p.returncode
    print("ok con la consola cerrada atiende, y lo dice en el código de salida")


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    main()
