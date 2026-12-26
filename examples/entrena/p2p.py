"""Entrenamiento LoRA en árbol con altas en caliente y recuperación de microlotes."""
import os

if __name__=="__main__" and os.environ.get("OSIR_EXCLUSIVO_LLM")=="1":
    print("Equipo reservado para inferencia. Clúster desactivado.")
    raise SystemExit(0)

import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import math
import secrets
from pathlib import Path
import shutil
import struct
import time

from p2p_red import Vecinos, conecta, crear, direccion, evento, lee
from plan_p2p import seleccion, contrasta, coste, mide

# Un paso solo acepta la respuesta a su petición, incluso después de volver a un checkpoint.
PETICION = struct.Struct("!16sQQQQ")
RESULTADO = struct.Struct("!dQ")


def argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    comandos = p.add_subparsers(dest="modo", required=True)
    comandos.add_parser("crear").add_argument("identidad", type=Path)
    for modo in ("iniciar", "unir"):
        q = comandos.add_parser(modo, allow_abbrev=False)
        q.add_argument("identidad", type=Path)
        q.add_argument("--escuchar", type=direccion, required=modo == "iniciar")
        q.add_argument("--max-pares", type=int, default=8)
        q.add_argument("--adaptar", action="store_true", help="repartir por tiempo observado por posición")
        q.add_argument("--comprobar-cada", type=int, default=0, help="repetir el primer aporte y una muestra de 1/N")
        q.add_argument("--fusion-local",type=int,default=0,help="máximo de posiciones por fusión local")
        q.add_argument("--pasos-locales",type=int,default=1,help="SGD local experimental entre sincronizaciones")
        q.add_argument("--comprimir",action="store_true",help="comprimir tensores sin pérdida")
        q.add_argument("--experimento",choices=("q4","q8","asincrono","asincrono-q8"),
                       help="un par privado de confianza, modifica la trayectoria de Adam")
        q.add_argument("--planos",action="store_true",help="separar los cuatro planos de bytes de cada f32 antes de zlib")
        q.add_argument("--anticipar",action="store_true",help="recuperar bandas que superan la previsión")
        q.add_argument("--plazo", type=float, default=120, help="segundos por envío y respuesta")
        q.add_argument("--esperar", type=int, default=0, help="esperar este número de conexiones hasta el plazo")
        if modo == "unir":
            q.add_argument("--conectar", nargs=2, action="append", required=True,
                           metavar=("HOST:PUERTO", "CERTIFICADO"))
            q.add_argument("--reintentos", type=int, default=60)
        else:
            q.add_argument("--replica", type=Path)
            q.add_argument("--relevo", action="store_true", help="esperar el checkpoint y el bloqueo exclusivo")
    import sys
    argv = sys.argv[1:] if argv is None else argv
    corte = argv.index("--") if "--" in argv else len(argv)
    red = p.parse_args(argv[:corte])
    if red.modo == "crear":
        if corte != len(argv):
            p.error("crear solo admite la carpeta de identidad")
        return red, None
    if not (0 <= red.esperar <= red.max_pares <= 64 and red.max_pares and 0 < red.plazo <= 86400
            and red.comprobar_cada >= 0):
        p.error("revisa el plazo y el número de pares")
    if red.planos:
        red.comprimir = "planos"
    if red.esperar and not red.escuchar:
        p.error("--esperar requiere --escuchar")
    if corte == len(argv):
        p.error("añade -- y los argumentos de transformer.py")
    if red.modo == "unir":
        red.conectar = [(direccion(host), Path(cert)) for host, cert in red.conectar]
        if red.reintentos < 0:
            p.error("reintentos negativos")
    from transformer import opciones
    args = argv[corte+1:]
    if red.modo == "iniciar" and red.relevo:
        args = [*args, "--recuperar"]
    a = opciones(args, colaborador=red.modo == "unir")
    if (len(a.ensayos) != 1 or a.por_capas or a.fragmentar or a.modelo_compartido or a.calibrar
            or a.capacidades or a.agrupar_factores or a.equilibrar or "," in a.dispositivos
            or a.limites and len(a.limites) != 1 or int(os.getenv("WORLD_SIZE", "1")) != 1):
        p.error("usa un ensayo por datos, un dispositivo local y un único límite, sin torchrun")
    if not 1<=red.pasos_locales<=16 or not 0<=red.fusion_local<=1048576 or (red.fusion_local and red.pasos_locales>1):
        p.error("elige fusión local o entre 1 y 16 pasos locales")
    if red.experimento:
        if (red.fusion_local or red.pasos_locales!=1 or a.acumular<2 or red.esperar>1 or
                (red.modo=="unir" and red.escuchar)):
            p.error("el experimento requiere dos microlotes o más y un par directo sin fusión")
        red.max_pares = 1
        red.gradiente_bits = 4 if red.experimento=="q4" else 8 if "q8" in red.experimento else 32
        red.asincrono = red.experimento.startswith("asincrono")
        a.experimento = red.experimento
    a.pasos_locales = red.pasos_locales
    red.tasa_local = a.tasa[0]
    if red.modo == "iniciar":
        if not a.checkpoint:
            p.error("el coordinador necesita --checkpoint")
        rutas = [a.checkpoint, a.salida, red.replica, bloqueo(red, a), a.ajuste, a.validacion, a.controles, a.prueba,
                 a.senal_inferencia]
        unicas = [r.resolve() for r in rutas if r]
        if len(set(unicas)) != len(unicas):
            p.error("las rutas de datos, señal, salida, checkpoint y réplica deben ser distintas")
        for r in (a.checkpoint, red.replica):
            if r and (r.resolve().is_relative_to(a.modelo.resolve()) or
                      r.resolve().is_relative_to(red.identidad.resolve()) or
                      r.exists() and not a.recuperar):
                p.error("usa rutas de estado nuevas fuera del modelo y la identidad, o --recuperar")
    return red, a


def bloqueo(red, a):
    estado = (red.replica or a.checkpoint).resolve()
    return estado.with_name(estado.name+".lock")


@contextmanager
def titular(red, a):
    """Un único escritor. Los dos coordinadores deben ver el mismo bloqueo POSIX."""
    import fcntl
    ruta = bloqueo(red, a)
    if red.relevo:
        evento("esperando_relevo")
        while not (red.replica or a.checkpoint).is_file() and not a.salida.exists():
            time.sleep(.25)
    else:
        ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("ab") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if red.relevo else fcntl.LOCK_NB))
        except BlockingIOError as e:
            raise RuntimeError("ya hay un coordinador activo para este estado") from e
        if a.salida.exists():
            if not red.relevo:
                raise ValueError("la salida ya existe")
            evento("ya_finalizado")
            yield False
            return
        if not a.recuperar and (a.checkpoint.exists() or red.replica and red.replica.exists()):
            raise ValueError("ya hay estado guardado, usa --recuperar")
        if red.relevo and red.replica and a.checkpoint.exists():
            raise ValueError("para el relevo desde réplica usa una ruta de checkpoint local nueva")
        evento("coordinador", relevo=red.relevo)
        yield True


def contrato(a, e, corpus):
    from sesion import serializa
    opciones = {k: getattr(a, k) for k in (
        "capas", "proyecciones", "rango", "qlora", "microlote", "acumular", "pasos", "semilla",
        "agrupar", "tokens", "limites", "atencion_mib", "cache_individual", "sdpa", "recomputar")}
    if getattr(a,"pasos_locales",1)>1:
        opciones.update(pasos_locales=a.pasos_locales,tasa_local=a.tasa[0])
    if getattr(a,"experimento",None):
        opciones["experimento"] = a.experimento
    formas = [(k, list(p.shape)) for k, p in e.factores.items()]
    if os.getenv("OSIR_P2P_GENERACION"):
        opciones["generacion"] = os.environ["OSIR_P2P_GENERACION"]
    return sha256(serializa(["OSIR-P2P/1", e.huella, corpus.huella, opciones, formas])).digest()


def empaqueta(e, gradiente=False):
    import numpy as np
    v = [p.grad if gradiente else p.detach() for p in e.factores.values()]
    return np.concatenate([p.cpu().numpy().reshape(-1) for p in v]).astype("<f4", copy=False)


def envia(s,v,comprimir):
    if not comprimir:
        return s.sendall(v)
    import zlib
    datos = v
    if comprimir=="planos":
        import numpy as np
        datos = v.view(np.uint8).reshape(-1,4).T.copy()
    bloque = zlib.compress(datos,1)
    if len(bloque) >= v.nbytes:
        s.sendall(struct.pack("!I",0))
        s.sendall(v)
    else:
        s.sendall(struct.pack("!I",len(bloque))+bloque)


def recibe(s, e, fin, comprimido=False):
    import numpy as np
    n = sum(p.numel() for p in e.factores.values())
    tam = struct.unpack("!I",lee(s,4,fin))[0] if comprimido else 0
    if tam:
        import zlib
        if tam >= n*4:
            raise ValueError("bloque demasiado grande")
        d = zlib.decompressobj()
        try:
            raw = d.decompress(lee(s,tam,fin),n*4+1)
        except zlib.error as exc:
            raise ValueError("compresión inválida") from exc
        if len(raw)!=n*4 or not d.eof or d.unused_data:
            raise ValueError("tensor incompleto")
        if comprimido=="planos":
            raw = np.frombuffer(raw,np.uint8).reshape(4,n).T.copy()
        else:
            raw = bytearray(raw)
    else:
        raw = lee(s,n*4,fin)
    v = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(v).all():
        raise ValueError("valores no finitos")
    return v


def aplica(e, v, sumar=False):
    import torch
    with torch.no_grad():
        i = 0
        for p in e.factores.values():
            j = i+p.numel()
            x = torch.from_numpy(v[i:j].astype("=f4", copy=False)).view_as(p)
            if sumar:
                p.grad.add_(x.to(p.device))
            else:
                p.grad = None
                p.copy_(x)
            i = j


def objetivos(lotes):
    return sum(len(meta) for lote in lotes for _, meta in lote)


def solicita(s, e, pesos, paso, inicio, fin, total, tokens, plazo, comprimir=False, bits=32):
    limite = time.monotonic()+plazo
    pedido = PETICION.pack(os.urandom(16), paso, inicio, fin, total)
    s.settimeout(plazo)
    s.sendall((b"B" if comprimir=="planos" else b"Z" if comprimir else b"T")+pedido)
    s.settimeout(max(.001, limite-time.monotonic()))
    envia(s,pesos,comprimir)
    if lee(s, len(pedido), limite) != pedido:
        raise ValueError("respuesta de otro paso o intervalo")
    perdida, n = RESULTADO.unpack(lee(s, RESULTADO.size, limite))
    if n != tokens or not 0 <= perdida < math.inf:
        raise ValueError("respuesta inválida")
    if bits!=32:
        from gradientes_p2p import recibe_gradiente
        return perdida,recibe_gradiente(s,e,limite,bits)
    return perdida, recibe(s, e, limite, comprimir)


def calcula(red, e, eq, lotes, paso, inicio, fin, total):
    """Cada rama calcula una banda disjunta. Solo una respuesta completa modifica el gradiente."""
    from etapas import ventana
    candidatos = red.elige(red.a.max_pares if getattr(red.a,"adaptar",False) else fin-inicio-1)
    auditor = None
    if len(candidatos)>1 and getattr(red.a,"comprobar_cada",0)==1:
        auditor = next((p for p in candidatos if (red.a.identidad/"auditores"/p[0].hex()).is_file()),None)
        if auditor:
            candidatos.remove(auditor)
    h = getattr(red.a,"pasos_locales",1)
    if h>1:
        grupos = [sum(lotes[i:min(i+h,fin)],[]) for i in range(inicio,fin,h)]
        candidatos = candidatos[:len(grupos)-1]
        pares,cortes = seleccion(red,candidatos,grupos,0,len(grupos),paso)
        bordes = [min(fin,inicio+j*h) for j in cortes]
    else:
        pares,bordes = seleccion(red,candidatos,lotes,inicio,fin,paso)
    control = None
    if getattr(red.a,"adaptar",False) and os.getenv("OSIR_P2P_GENERACION"):
        if not hasattr(red,"omitidos"):
            red.omitidos = {}
        activos = {k for k,_ in pares}
        for k,_ in candidatos:
            red.omitidos[k] = 0 if k in activos else red.omitidos.get(k,0)+1
            if red.omitidos[k]==8:
                evento("ocioso",par=k.hex())
    pendientes = []
    inicio_paso = time.monotonic()
    muestra = getattr(red.a, "comprobar_cada", 0)
    if pares:
        pesos = empaqueta(e)
        def peticion(s, de, hasta):
            inicio_red = time.monotonic()
            opciones = {"comprimir":red.a.comprimir} if getattr(red.a,"comprimir",False) else {}
            resultado = solicita(s, e, pesos, paso, de, hasta, total, objetivos(lotes[de:hasta]), red.a.plazo, **opciones)
            return resultado, time.monotonic()-inicio_red
        for i, (clave, s) in enumerate(pares, 1):
            de, hasta = bordes[i:i+2]
            futuro = red.pool.submit(peticion, s, de, hasta)
            pendientes.append((clave, de, hasta, futuro))
            if auditor and i==1:
                control = red.pool.submit(peticion,auditor[1],de,hasta)

    def local(de, hasta):
        from plan_p2p import agrupa, pasos_locales
        if h>1:
            return pasos_locales(e,eq,lotes[de:hasta],total,h,red.a.tasa_local)
        fusion = getattr(red.a,"fusion_local",0)
        bloques = agrupa(lotes[de:hasta],fusion) if fusion else lotes[de:hasta]
        return sum(ventana(e, eq, [lote], total)[0] for lote in bloques)

    inicio_local = time.monotonic()
    perdida = local(inicio, bordes[1])
    mide(red, None, inicio_local, lotes[inicio:bordes[1]])
    for clave, de, hasta, futuro in pendientes:
        referencia = None
        if control is not None:
            try:
                referencia,duracion = control.result()
                if not (red.a.identidad/"auditores"/auditor[0].hex()).is_file():
                    referencia = None
            except (OSError,ValueError):
                red.retira(auditor[0])
            control = None
        try:
            plazo = None
            if getattr(red.a,"anticipar",False) and clave in getattr(red,"tasas",{}):
                estimado = sum(map(coste,lotes[de:hasta]))*red.tasas[clave]
                plazo = max(0.,inicio_paso+max(.25,2.5*estimado)-time.monotonic())
            (valor, g), segundos = futuro.result(timeout=plazo)
        except (OSError, ValueError) as error:
            red.retira(clave)
            evento("recalculo", paso=paso+1, par=clave.hex(), banda=[de, hasta], tokens=objetivos(lotes[de:hasta]), motivo=str(error))
            perdida += local(de, hasta)
        else:
            mide(red, clave, time.monotonic()-segundos, lotes[de:hasta])
            # Solo el gestor puede conceder el muestreo a una identidad concreta.
            autorizado = (red.a.identidad/"confianza"/clave.hex()).is_file()
            cada = 10 if autorizado and muestra==1 else muestra
            comprobar = bool(cada and (clave not in red.verificados or not secrets.randbelow(cada)))
            externo = False
            if referencia is not None:
                import numpy as np
                ref,grad = referencia
                externo = (math.isclose(valor,ref,rel_tol=2e-5,abs_tol=2e-6) and
                           np.allclose(g,grad,atol=2e-6,rtol=2e-5))
                comprobar = True
                if externo:
                    aplica(e,grad,sumar=True)
                    valor = ref
                    evento("auditoria",paso=paso+1,par=auditor[0].hex(),banda=[de,hasta],
                           tokens=objetivos(lotes[de:hasta]),segundos=duracion)
            if comprobar and not externo:
                valor, valido = contrasta(e, local, de, hasta, valor, g)
                if referencia is not None and valido:
                    red.retira(auditor[0])
                    evento("discrepancia",paso=paso+1,par=auditor[0].hex(),banda=[de,hasta])
                if not valido:
                    red.retira(clave)
                    evento("discrepancia", paso=paso+1, par=clave.hex(), banda=[de, hasta], tokens=objetivos(lotes[de:hasta]))
                    perdida += valor
                    continue
                red.verificados.add(clave)
            elif not externo:
                aplica(e, g, sumar=True)
            perdida += valor
            evento("aporte", paso=paso+1, par=clave.hex(), banda=[de, hasta],
                   tokens=objetivos(lotes[de:hasta]), segundos=segundos, comprobado=comprobar, externo=bool(externo))
    return perdida


def colabora(red, a, eq, guardia):
    from tokenizers import Tokenizer
    from capas import Etapa
    from datos import Corpus
    from lotes import Plan

    e = Etapa(a, 0, 1, a.dispositivos)
    tokenizer = Tokenizer.from_file(str(a.modelo/"tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    corpus = Corpus(a.ajuste, tokenizer, e.config.max_position_embeddings, {}, registrar=False, contar=True)
    plan = Plan(a, eq, e)
    trabajo = contrato(a, e, corpus)
    with Vecinos(red, trabajo) as vecinos:
        vecinos.espera()
        fallos = turno = 0
        while True:
            guardia.espera(eq)
            destino, cert = red.conectar[turno % len(red.conectar)]
            turno += 1
            try:
                with conecta(red.identidad, destino, cert, trabajo, min(10., red.plazo)) as s:
                    evento("conectado", destino=destino, dispositivo=str(e.device))
                    while True:
                        tipo = lee(s, 1, time.monotonic()+max(30., 2*red.plazo))
                        if tipo == b"F":
                            return
                        codec = {b"T":False,b"Z":True,b"B":"planos"}.get(bytes(tipo))
                        if (codec is None or (codec and not red.comprimir)
                                or (codec=="planos" and not red.planos)):
                            raise ValueError("mensaje inesperado")
                        limite = time.monotonic()+red.plazo
                        pedido = lee(s, PETICION.size, limite)
                        _, paso, de, hasta, total = PETICION.unpack(pedido)
                        if paso >= a.pasos:
                            raise ValueError("paso fuera del trabajo")
                        pesos = recibe(s, e, limite, codec)
                        guardia.espera(eq)
                        indices = corpus.muestra(paso, a.microlote*a.acumular, a.semilla[0])
                        grupos = list(plan.grupos(corpus, indices, True))
                        if not 0 <= de < hasta <= len(grupos) or sum(corpus.objetivos[i] for i in indices) != total:
                            raise ValueError("lote o divisor incompatible")
                        lotes = [None]*de + [list(corpus.carga(g)) for g in grupos[de:hasta]]
                        aplica(e, pesos)
                        perdida = calcula(vecinos, e, eq, lotes, paso, de, hasta, total)
                        s.settimeout(red.plazo)
                        s.sendall(pedido+RESULTADO.pack(perdida, objetivos(lotes[de:hasta])))
                        if getattr(red,"gradiente_bits",32)!=32:
                            from gradientes_p2p import codifica
                            s.sendall(codifica(empaqueta(e,True),red.gradiente_bits))
                        else:
                            envia(s,empaqueta(e,True),codec)
                        fallos = 0
                        evento("enviado", paso=paso+1, banda=[de, hasta])
            except OSError as error:
                if fallos >= red.reintentos:
                    raise
                fallos += 1
                evento("reconexion", intento=fallos, motivo=str(error))
                time.sleep(min(5., .5*fallos))


def inicia(red, a, eq, guardia):
    from ajuste import Ajuste
    from sesion import atomico
    from transformer import entrenamiento

    class Distribuido(Ajuste):
        def __init__(self,a,eq,etapa,datos,config,*args):
            if red.experimento:
                config = dict(config,experimento=red.experimento)
                self.pendiente = None
            if a.pasos_locales>1:
                config.update(pasos_locales=a.pasos_locales)
            super().__init__(a,eq,etapa,datos,config,*args)

        def ejecuta(self):
            with Vecinos(red, contrato(a, self.etapa, self.datos["ajuste"])) as self.vecinos:
                if self.paso < a.hasta:
                    self.vecinos.espera()
                return super().ejecuta()

        def retropropaga(self, lotes, total):
            if red.experimento:
                from gradientes_p2p import paso_experimental
                return paso_experimental(self,lotes,total,super().retropropaga)
            return calcula(self.vecinos, self.etapa, self.eq, lotes, self.paso, 0, len(lotes), total)

        def guarda(self):
            super().guarda()
            if red.replica:
                with a.checkpoint.open("rb") as f:
                    atomico(red.replica, lambda destino: shutil.copyfileobj(f, destino))
            evento("guardado", paso=self.paso, replica=bool(red.replica))

    a.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if red.replica:
        red.replica.parent.mkdir(parents=True, exist_ok=True)
    if a.recuperar and not a.checkpoint.exists():
        if not red.replica or not red.replica.is_file():
            raise ValueError("no existe ningún checkpoint para continuar")
        with red.replica.open("rb") as f:
            atomico(a.checkpoint, lambda destino: shutil.copyfileobj(f, destino))
        evento("recuperado_de_replica")
    return entrenamiento(a, eq, guardia, Distribuido)


def main(argv=None):
    if "OSIR_P2P_PADRE" in os.environ:
        import threading
        padre = int(os.environ["OSIR_P2P_PADRE"])
        def vigila():
            while os.getppid() == padre:
                time.sleep(.25)
            os._exit(72)
        threading.Thread(target=vigila, daemon=True).start()
        if os.getenv("OSIR_P2P_ENSAYO") == "1":
            from transformer import opciones, entrena
            from reparto import Equipo
            return entrena(opciones(argv), Equipo(individual=True))
    red, a = argumentos(argv)
    if red.modo == "crear":
        return crear(red.identidad)
    import torch
    from reparto import Equipo
    from proteccion import protegido
    torch.set_num_threads(a.hilos)
    eq = Equipo(individual=True)
    if red.modo == "unir":
        return protegido(a, eq, partial(colabora, red, a, eq))
    with titular(red, a) as activo:
        if activo:
            return protegido(a, eq, partial(inicia, red, a, eq))


if __name__ == "__main__":
    main()
