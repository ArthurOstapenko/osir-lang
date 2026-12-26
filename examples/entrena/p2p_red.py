"""Conexiones persistentes entre pares admitidos por certificado. Sin objetos remotos."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
import socket
import ssl
import threading
import time


def evento(tipo, **datos):
    print(json.dumps(dict(p2p=tipo, **datos)), flush=True)


def crear(carpeta):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as ser
    from cryptography.hazmat.primitives.asymmetric import ec

    carpeta.mkdir(mode=0o700, parents=True)
    (carpeta/"admitidos").mkdir(mode=0o700)
    (carpeta/".gitignore").write_text("*\n")
    clave = ec.generate_private_key(ec.SECP256R1())
    nombre = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, os.urandom(16).hex())])
    ahora = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(nombre).issuer_name(nombre)
            .public_key(clave.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(ahora-timedelta(minutes=5)).not_valid_after(ahora+timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(clave, hashes.SHA256()))
    with os.fdopen(os.open(carpeta/"clave.pem", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(clave.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    (carpeta/"publico.pem").write_bytes(cert.public_bytes(ser.Encoding.PEM))
    evento("identidad", sha256=cert.fingerprint(hashes.SHA256()).hex())


def huella(ruta):
    return sha256(ssl.PEM_cert_to_DER_cert(ruta.read_text())).digest()


def contexto(identidad, certificados, servidor):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if servidor else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    # El identificador es el certificado concreto, independiente de la IP del equipo.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    ctx.load_cert_chain(identidad/"publico.pem", identidad/"clave.pem")
    for ruta in certificados:
        ctx.load_verify_locations(cafile=str(ruta))
    return ctx


def direccion(valor):
    host, _, puerto = valor.rpartition(":")
    if not host or not puerto.isdecimal() or not 1 <= int(puerto) <= 65535:
        raise ValueError("usa HOST:PUERTO")
    return host, int(puerto)


def lee(s, n, fin):
    """El tiempo de una transferencia no se reinicia al recibir un fragmento."""
    buf = bytearray(n)
    vista = memoryview(buf)
    while vista:
        restante = fin-time.monotonic()
        if restante <= 0:
            raise TimeoutError("tiempo agotado")
        s.settimeout(restante)
        cantidad = s.recv_into(vista)
        if not cantidad:
            raise ConnectionError("desconexión")
        vista = vista[cantidad:]
    return buf


def conecta(identidad, destino, certificado, trabajo, plazo):
    ctx = contexto(identidad, [certificado], False)
    with socket.create_connection(destino, timeout=plazo) as tcp:
        tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s = ctx.wrap_socket(tcp)
    try:
        if sha256(s.getpeercert(binary_form=True)).digest() != huella(certificado):
            raise ValueError("certificado inesperado")
        s.sendall(trabajo)
        if lee(s, 1, time.monotonic()+plazo) != b"+":
            raise ValueError("modelo, datos u opciones incompatibles")
        return s
    except BaseException:
        s.close()
        raise


class Vecinos:
    """Aceptar altas en segundo plano. Cambiar el reparto solo entre pasos."""
    def __init__(self, a, trabajo):
        self.a, self.trabajo = a, trabajo
        self.pendientes, self.activos = {}, {}
        self.lock = threading.Lock()
        self.cierre = threading.Event()
        self.turno = 0
        self.verificados = set()

    def __enter__(self):
        if self.a.escuchar:
            self.sock = socket.create_server(self.a.escuchar, backlog=16)
            self.sock.settimeout(.2)
            self.hilo = threading.Thread(target=self.acepta, daemon=True)
            self.hilo.start()
            evento("escuchando", direccion=self.sock.getsockname())
        self.pool = ThreadPoolExecutor(max_workers=self.a.max_pares)
        return self

    def certificados(self):
        admitidos = {}
        for ruta in (self.a.identidad/"admitidos").glob("*.pem"):
            try:
                admitidos[huella(ruta)] = ruta
            except (OSError, ValueError):
                evento("certificado_invalido", archivo=ruta.name)
        return admitidos

    def acepta(self):
        while not self.cierre.is_set():
            try:
                tcp, _ = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            s = None
            try:
                with tcp:
                    permitidos = self.certificados()
                    tcp.settimeout(min(5., self.a.plazo))
                    tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s = contexto(self.a.identidad, permitidos.values(), True).wrap_socket(tcp, server_side=True)
                clave = sha256(s.getpeercert(binary_form=True)).digest()
                if clave not in permitidos or clave == huella(self.a.identidad/"publico.pem"):
                    raise ValueError("par no admitido")
                if lee(s, len(self.trabajo), time.monotonic()+5) != self.trabajo:
                    s.sendall(b"-")
                    raise ValueError("trabajo incompatible")
                with self.lock:
                    if len(set(self.pendientes) | set(self.activos) | {clave}) > self.a.max_pares:
                        raise ValueError("sin plazas")
                    s.sendall(b"+")
                    if clave in self.pendientes:
                        self.pendientes[clave].close()
                    self.pendientes[clave] = s
                    s = None
                evento("alta", par=clave.hex()[:16])
            except (OSError, ValueError) as e:
                evento("rechazo", motivo=str(e))
            finally:
                if s is not None:
                    s.close()

    def retira(self, clave):
        with self.lock:
            self.activos.pop(clave).close()

    def elige(self, maximo):
        with self.lock:
            for clave, s in self.pendientes.items():
                if clave in self.activos:
                    self.activos[clave].close()
                self.activos[clave] = s
            self.pendientes.clear()
        if not self.activos:
            return []
        autorizados = self.certificados()
        for clave in list(self.activos):
            if clave not in autorizados:
                self.retira(clave)
                evento("baja", par=clave.hex()[:16])
        pares = list(self.activos.items())
        i = self.turno % max(1, len(pares))
        self.turno += min(len(pares), maximo)
        return (pares[i:]+pares[:i])[:maximo]

    def espera(self):
        fin = time.monotonic()+self.a.plazo
        while len(self.activos) < self.a.esperar:
            self.elige(0)
            if len(self.activos) >= self.a.esperar:
                return
            if time.monotonic() >= fin:
                evento("espera_agotada", disponibles=len(self.activos))
                return
            time.sleep(.1)

    def __exit__(self, tipo, valor, traza):
        self.cierre.set()
        if self.a.escuchar:
            self.sock.close()
            self.hilo.join()
        self.pool.shutdown()
        for s in [*self.activos.values(), *self.pendientes.values()]:
            with s:
                if tipo is None:
                    try:
                        s.settimeout(.5)
                        s.sendall(b"F")
                    except OSError:
                        pass
