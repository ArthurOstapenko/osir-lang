"""Códec de gradientes y ejecución experimental con un único par de confianza."""
import time
import math
import secrets
import numpy as np

from p2p_red import evento,lee

BLOQUE = 128


def longitud(n,bits):
    if bits not in (4,8) or n<1:
        raise ValueError("forma de gradiente inválida")
    return ((n+BLOQUE-1)//BLOQUE)*(4+BLOQUE*bits//8)


def codifica(v,bits):
    n = len(v)
    longitud(n,bits)
    if v.ndim!=1 or v.dtype!=np.dtype("<f4") or not np.isfinite(v).all():
        raise ValueError("gradiente f32 inválido")
    x = np.pad(v,(0,-n%BLOQUE)).reshape(-1,BLOQUE)
    maximo = np.abs(x).max(axis=1,keepdims=True)
    tope = (1<<(bits-1))-1
    # Guardar el máximo evita perder el bloque cuando la escala es subnormal.
    codigos = np.rint(x/np.where(maximo>0,maximo,1)*tope).astype(np.int16)+tope
    q = codigos.astype(np.uint8)
    if bits==4:
        q = q[:,::2] | (q[:,1::2]<<4)
    return maximo.astype("<f4",copy=False).tobytes()+q.tobytes()


def decodifica(b,n,bits):
    if len(b)!=longitud(n,bits):
        raise ValueError("gradiente incompleto")
    bloques = (n+BLOQUE-1)//BLOQUE
    m = np.frombuffer(b,dtype="<f4",count=bloques)
    codigos = np.frombuffer(b,dtype=np.uint8,offset=bloques*4)
    if bits==4:
        codigos = np.column_stack((codigos&15,codigos>>4)).reshape(-1)
    tope = (1<<(bits-1))-1
    if not np.isfinite(m).all() or (m<0).any() or (codigos>2*tope).any() or (codigos[n:]!=tope).any():
        raise ValueError("bloque cuantizado inválido")
    x = (codigos.astype(np.float32).reshape(-1,BLOQUE)-tope)/tope
    return (x*m[:,None]).reshape(-1)[:n]


def recibe_gradiente(s,e,fin,bits):
    n = sum(p.numel() for p in e.factores.values())
    return decodifica(lee(s,longitud(n,bits),fin),n,bits)


def envia_banda(s,e,pesos,paso,desde,lotes,total,op):
    from p2p import solicita,objetivos
    inicio = time.monotonic()
    valor,g = solicita(s,e,pesos,paso,desde,len(lotes),total,objetivos(lotes[desde:]),
                       op.plazo,op.comprimir,op.gradiente_bits)
    return valor,g,time.monotonic()-inicio


def programa(s,paso,lotes,total,local):
    from p2p import empaqueta
    red = s.vecinos
    pares = red.elige(1)
    corte = (len(lotes)+1)//2
    if not pares or corte==len(lotes):
        return None
    clave,sock = pares[0]
    futuro = red.pool.submit(envia_banda,sock,s.etapa,empaqueta(s.etapa),paso,corte,lotes,total,red.a)
    referencia = None
    if clave not in red.verificados or not secrets.randbelow(red.a.comprobar_cada or 1):
        # Auditar con los mismos pesos que el par, antes de que Adam avance.
        anteriores = [p.grad for p in s.etapa.factores.values()]
        try:
            for p in s.etapa.factores.values():
                p.grad = None
            referencia = local(lotes[corte:],total),empaqueta(s.etapa,True)
        finally:
            for p,g in zip(s.etapa.factores.values(),anteriores):
                p.grad = g
    return paso,lotes,total,corte,clave,futuro,referencia


def paso_experimental(s,lotes,total,local):
    from p2p import aplica,objetivos
    red = s.vecinos
    op = red.a
    pendiente = s.pendiente if op.asincrono else programa(s,s.paso,lotes,total,local)
    s.pendiente = None
    if pendiente is None:
        perdida = local(lotes,total)
    else:
        paso,muestras,divisor,corte,clave,futuro,ref = pendiente
        if paso!=s.paso or divisor!=total or muestras!=lotes:
            raise ValueError("respuesta desfasada o de otra muestra")
        perdida = local(lotes[:corte],total)
        datos = dict(paso=paso+1,par=clave.hex(),banda=[corte,len(lotes)],tokens=objetivos(lotes[corte:]))
        try:
            valor,g,duracion = futuro.result()
            if clave not in red.certificados():
                raise ValueError("permiso retirado")
            if ref is not None:
                exacto,esperado = ref
                if op.gradiente_bits!=32:
                    esperado = decodifica(codifica(esperado,op.gradiente_bits),len(esperado),op.gradiente_bits)
                if (not math.isclose(valor,exacto,abs_tol=2e-6,rel_tol=2e-5) or
                        not np.allclose(g,esperado,atol=2e-6,rtol=2e-5)):
                    evento("discrepancia",**datos)
                    raise ValueError("aporte incompatible")
                valor,g = exacto,esperado
                red.verificados.add(clave)
        except (ValueError,OSError) as exc:
            red.retira(clave)
            evento("recalculo",motivo=str(exc),**datos)
            perdida += local(lotes[corte:],total)
        else:
            aplica(s.etapa,g,sumar=True)
            perdida += valor
            evento("aporte",**datos,segundos=duracion,comprobado=ref is not None,
                   desfase=int(op.asincrono),bits=op.gradiente_bits)
    if op.asincrono and s.paso+1<s.a.hasta:
        corpus = s.datos["ajuste"]
        ids = corpus.muestra(s.paso+1,s.a.microlote*s.a.acumular,s.config["semilla"])
        siguientes = list(s.lotes(corpus,ids,True))
        s.pendiente = programa(s,s.paso+1,siguientes,objetivos(siguientes),local)
    return perdida
