"""Los productos de 4 bits y la atención con los núcleos tensor de una GPU NVIDIA, como opción de engine/lote_gpu.py.

    OSIR_TENSOR=productos,atencion python3 engine/glimmer_gpu.py --compara ref.npz

`productos`: los de pesos Q4F, con la entrada redondeada a enteros de 16 bits por grupo de 256 columnas y la suma exacta en
enteros. `atencion`: la de 32 cabezas de 128 con dos de claves (Glimmer), con las claves y los valores leídos una vez para las 16
consultas que los comparten. Los dos redondean distinto que los productos y la atención de siempre, y por eso están apagados. En la L4, con
ocho conversaciones a 20.000 posiciones y OSIR_CUDA_GRAFOS=ramas, 2,04× el token entero; cambia uno de cada 900 tokens
(docs/07 §5.133).

Los núcleos los escribe `osirc` para lib/llm/gemv_e16.osir y lib/llm/pasada.osir (docs/44), y van en la misma biblioteca que los demás.
Hasta el 26-12-2026 eran CUDA a mano (engine/mma_gpu.cu, en el historial), y dan sus mismos bits. El tamaño de los trozos depende solo del
largo de la caché, y no de cuántas filas van en la tanda: cada conversación da los mismos bits sola que acompañada. Lo que la opción
no puede calcular, porque tiene otra forma, va por los núcleos de siempre.

En una tanda, la atención de las posiciones seguidas de una conversación (`tramos`) va en un lanzamiento por etapa, no en uno por fila:
leer un prompt cuesta los mismos lanzamientos con 8 filas por vuelta que con 128 (docs/07 §5.139). La atención va en lanzamientos de 16 filas que se
turnan 32 sitios (`atencion:SxP` pide otros, y `atencion:entera`, uno solo): lo que deja cada trozo cabe en la caché de la tarjeta (§5.170).

`doce`, con `productos`, redondea la entrada a 12 bits en vez de a 16. Es una cuarta parte menos de cálculo, y otro resultado.

`ocho`, con `productos`, la redondea a 8 bits en las pasadas de 32 filas o más, que son las de leer un prompt. Es la mitad de cálculo y bastante menos
precisa, y lo que da una fila depende de cuántas van en su pasada. En una L4 el primer token baja un tercio; en GSM8K acierta igual, 92 de 96. Como `unidas`, solo la
hace el recorrido en OSIR.

`unidas`, con `productos`, junta las cuentas de entre dos productos con el que las lee: los mismos bits con menos lanzamientos y menos
memoria, en las pasadas de 128 filas o más. Solo lo hace el recorrido en OSIR (`gl_capa`, lib/llm/paso_glimmer.osir); el de Python la acepta y va como siempre.

El borrador DFlash-2 (dflash_gpu.py) también los usa: su atención, que no mira solo hacia atrás, va en un lanzamiento por conversación y
capa (`Nucleos.bloque`), y con `productos` van también sus pesos en bf16.
"""

import ctypes
import os

import numpy as np

try:
    from .bloque_gpu import FORMA_BLOQUE, propia, zona
except ImportError:
    from bloque_gpu import FORMA_BLOQUE, propia, zona

# Cada opción y sus variantes, que dan los mismos bits: cómo se reparten las filas seguidas de una conversación en la atención.
# OSIR_TENSOR=productos,atencion:fila, una a una.
# La atención de un tramo largo, en lanzamientos de S filas que se turnan P sitios para lo que deja cada trozo. Con 256 filas a 20.000
# posiciones son 168 MB por cada capa sin ventana, y la caché de una L4 tiene 48: los escribe en su memoria y los vuelve a leer. Con pocas a la vez caben.
PARTES = {f"{s}x{p}": (s, p) for s, p in ((16, 32), (32, 32), (32, 64), (64, 64))}
GENERADOS = {"productos": ("llm_e16_entrada", "llm_linear_q4f_e16", "llm_linear_q4f_e12", "llm_linear_bf16_aprox"),
             "atencion": ("llm_pasada_filas", "llm_pasada_bloque", "llm_pasada_junta", "llm_pasada_junta_puerta")}
OPCIONES = {"productos": (), "atencion": ("fila", "entera", *PARTES), "doce": (), "unidas": (), "ocho": ()}
# Lo que gana en la L4 al leer prompts de 64 filas o más (1,03–1,05×), y con pocas filas da igual (docs/07 §5.170). `entera`: de una vez.
PARTE = "16x32"
FORMA = 32, 2, 128  # Cabezas, cabezas de claves y ancho.
# Trozos de 128 posiciones hasta CORTA y de 512 por encima: lo más rápido en la L4 (docs/07 §5.112).
CORTA, TROZOS = 4096, (128, 512)
LEJOS = 1 << 62  # sin ventana
TABLA = 132  # Los números de una fila de `llm_e16_entrada` y de las `llm_pasada_*`: 128 y cuatro más.
_U64 = ctypes.c_uint64


def pedidas():
    """Las opciones de OSIR_TENSOR."""
    return frozenset(z for z in os.environ.get("OSIR_TENSOR", "").split(",") if z)


def separa(que):
    """Las opciones sin su variante, y la variante de las que la llevan."""
    pares = [z.partition(":")[::2] for z in que]
    for op in ("doce", "unidas", "ocho"):
        if op in dict(pares) and "productos" not in dict(pares):
            raise ValueError(f"núcleos tensor: `{op}` es para los `productos`")
    for op, v in pares:
        if op not in OPCIONES or v and v not in OPCIONES[op]:
            raise ValueError(f"núcleos tensor: {op + ':' * bool(v) + v!r} no está entre {OPCIONES}")
    return frozenset(op for op, _ in pares), {op: v for op, v in pares if v}


def tramos(filas, ventana):
    """Los grupos de `filas` (conversación, posición) que van en un lanzamiento de la atención, como [primera, cuántas]: posiciones
    seguidas de una conversación con trozos del mismo tamaño."""
    salen, antes = [], None
    for i, (estado, pos) in enumerate(filas):
        t = trozos(min(pos + 1, ventana or LEJOS))[0]
        if antes == (id(estado), pos - 1, t):
            salen[-1][1] += 1
        else:
            salen.append([i, 1])
        antes = id(estado), pos, t
    return salen


def trozos(largo):
    """El tamaño de los trozos para una caché de `largo` posiciones y cuántos salen."""
    t = TROZOS[largo > CORTA]
    return t, -(-largo // t)


def trozos_max(contexto):
    """Los trozos que hay que reservar para cualquier largo hasta `contexto`."""
    return max(trozos(min(contexto, CORTA))[1], trozos(contexto)[1])


def alinea(peso, cambia=lambda a, b: None):
    """El núcleo lee de 16 en 16 bytes: copia las partes de `peso` que no empiecen en un múltiplo."""
    for i, a in enumerate(peso.arrays):
        if a.ctypes.data % 16:
            peso.arrays[i] = propia(a)
            cambia(a, peso.arrays[i])
    if peso.kind == "bf16":
        peso.extra = {"w": peso.arrays[0].reshape(-1)}
        return
    qs, sc, zp = peso.arrays
    peso.extra = {"qw": qs.reshape(-1).view(np.uint32), "sc": sc, "zp": zp}


def _todas(calls):
    for fn, args in calls:
        fn(*args)


class Nucleos:
    """Los de un motor (`CompiladorLote`), con la memoria de la entrada en enteros y la de la atención de una tanda."""

    def __init__(self, motor):
        if not motor.lote_cuda:
            raise RuntimeError("los núcleos tensor piden el modo lote de CUDA")
        self.motor, self.zonas = motor, []
        self.x, self.nrm = np.zeros(0, np.uint32), np.zeros(0, np.float32)
        # La memoria de la atención para tandas de `filas`: dónde empieza cada zona y cuántos bytes hay de una fila a la siguiente.
        self.filas, self.turnos, self.sitio = 0, 0, {}
        # El núcleo lee de 16 en 16 bytes, y lo que viene del fichero de pesos puede no estar alineado.
        for peso in filter(self.vale_peso, motor._pesos.values()):
            alinea(peso, motor.cambia_fijo)

    def prepara(self, filas):
        """Memoria para tandas de hasta `filas` filas, con las opciones que tenga el motor. La de antes se queda: la nombran planes ya hechos."""
        for que in self.motor.tensor & set(GENERADOS):
            if not set(GENERADOS[que]) <= set(self.motor._fn):
                raise RuntimeError("la biblioteca no tiene lib/llm/gemv_e16.osir y lib/llm/pasada.osir: hay que volver a construirla")
        nuevas, pesos = [], self.motor._pesos
        k = max((p.shape[1] for p in pesos.values() if self.vale_peso(p)), default=0) if "productos" in self.motor.tensor else 0
        k = max(k, self.motor.ancho_fuera) if k else 0
        if filas * k // 256 * TABLA > self.x.size:
            self.x = zona(filas * k // 256 * TABLA, np.uint32)
            nuevas.append(self.x)
        capas = [L for L in self.motor.capas if self.vale_tanda(L)]
        if capas and filas > 1:
            H, _, DH = FORMA
            normas = max(pesos[id(L.qkv)].shape[0] // DH for L in capas)
            (cada, turnos), pide = self.parte(), []
            turnos = filas if cada >= filas else turnos + cada  # Una parte suelta empieza en cualquiera, y no se corta.
            if filas > self.filas:
                self.filas = filas
                pide += [("nrm", filas, normas), ("q", filas, H * DH)]
            if turnos > self.turnos:
                self.turnos = turnos
                pide.append(("po", turnos, H * trozos_max(self.motor.contexto_max) * TABLA))
            for n, cuantas, v in pide:
                z = zona(cuantas * v)
                self.sitio[n] = z.ctypes.data, 4 * v
                nuevas.append(z)
                if n == "nrm":
                    self.nrm = z
        if nuevas:
            self.zonas += nuevas
            self.motor.registra(nuevas)

    def parte(self):
        """Las filas de cada lanzamiento de la atención de un tramo y los sitios que se turnan."""
        return PARTES.get(self.motor.variantes.get("atencion", PARTE), (LEJOS, LEJOS))

    def partes(self, i, n):
        """Las de un tramo de `n` filas desde la `i` de la tanda: (cuántas van antes, cuántas lleva, y dónde quedan sus trozos).

        Son siempre una potencia de dos, y sus sitios no dependen de `i`: con otro número de lanzamientos, u otras dependencias, el runtime
        tiene que grabar los grafos de toda la vuelta, unos 5 ms cada uno en la L4, y el último trozo de cada prompt trae un `n` distinto."""
        cada, turnos = self.parte()
        cuantas, junto = 1, 4 if cada >= 8 else 1  # Las cuatro filas de un bloque de warps, que leen las mismas claves, van juntas.
        while cuantas * cada < n:
            cuantas *= 2
        corta = [min(n, junto * (-(-n // junto) * k // cuantas)) for k in range(cuantas + 1)]
        for k, (j, sigue) in enumerate(zip(corta, corta[1:])):
            t = i % turnos if cuantas == 1 else k % (turnos // cada) * cada
            yield j, sigue - j, self.sitio["po"][0] + t * self.sitio["po"][1]

    @staticmethod
    def vale_peso(peso):
        n, k = peso.shape
        return peso.kind == "q4f" and n % 16 == 0 and k % 256 == 0

    @staticmethod
    def vale_bf16(peso):
        n, k = peso.shape
        return peso.kind == "bf16" and n % 16 == 0 and k % 32 == 0

    @staticmethod
    def vale_atencion(L):
        return (L.h, L.hkv, L.dh) == FORMA and not L.interleaved_gate

    def vale_tanda(self, L):
        """¿Va la atención de las filas seguidas de una conversación en un lanzamiento por etapa?"""
        m = self.motor
        return ("atencion" in m.tensor and m.variantes.get("atencion") != "fila" and hasattr(L, "qkv") and self.vale_atencion(L)
                and m._cos_stride == m._sin_stride and {"llm_bloque_q", "llm_bloque_k", "llm_bloque_v"} <= set(m._fn)
                and m._pesos[id(L.qkv)].shape[0] % L.dh == 0 and m._pesos[id(L.o)].shape[1] == L.h * L.dh)

    def producto(self, hoy, x, peso, y, filas):
        """La llamada del plan que calcula lo mismo que `hoy`, o `hoy` si la forma no vale."""
        n, k = peso.shape
        grupos, m = filas * k // 256, self.motor
        if not self.vale_peso(peso) or grupos * TABLA > self.x.size:
            return hoy
        bits = 12 if "doce" in m.tensor else 16
        xa, ea, ya, *pesos = (m._arg_arr(z) for z in (x[:filas * k], self.x[:grupos * TABLA], y[:filas * n], *(peso.extra[z] for z in ("qw", "sc", "zp"))))
        return _todas, (((m._fn["llm_e16_entrada"], xa + ea + (ctypes.c_uint32(bits),)),
                         (m._fn[f"llm_linear_q4f_e{bits}"], ea + sum(pesos, ()) + ya + (_U64(k), _U64(n)))),)

    def producto_bf16(self, hoy, x, peso, y):
        """Como `producto`, con los pesos en bf16."""
        if not self.vale_bf16(peso) or peso.extra["w"].ctypes.data % 16 or x.ctypes.data % 16:
            return hoy
        return self.motor._fn["llm_linear_bf16_aprox"], hoy[1]

    def bloque(self, k, v, q, tabla, sale, escala, filas, p0, izq, der):
        """La atención de las `filas` de un bloque que ven las mismas claves menos las que tape su sitio: la fila t, la posición j si
        p0 + t < j + izq y j < p0 + t + der. Con la forma FORMA_BLOQUE. Las filas van de 4 en 4: a `q` le siguen 3 que se puedan leer."""
        (H, HKV, DH), m = FORMA_BLOQUE, self.motor
        largo, lotes, t = k.size // (HKV * DH), -(-filas // 4), TROZOS[-1]
        nc = -(-largo // t)
        tabla = m._arg_arr(tabla[:nc * H * 4 * lotes * TABLA])
        return _todas, (((m._fn["llm_pasada_bloque"], sum(map(m._arg_arr, (k, v, q)), ()) + tabla
                          + (ctypes.c_float(escala), *map(_U64, (largo, filas, p0, izq, der, HKV, t)))),
                         (m._fn["llm_pasada_junta"], tabla + m._arg_arr(sale) + tuple(map(_U64, (H, HKV, lotes, 4, nc))))),)

    def atencion(self, k, v, q, puerta, sale, tabla, largo, escala, ventana=None, filas=1, salto=0, paso=None):
        """Lanza la atención de `filas` posiciones seguidas de una conversación, con las direcciones de cada zona (`puerta`, 0 si no
        hay). La primera ve `largo` posiciones desde `k` y `v`; las demás, una más cada una, hasta `ventana`. Las consultas van por
        cabezas, con `paso` filas en cada una, y de ellas se calculan las `filas` primeras; la puerta de cada fila, cada `salto` elementos, y la
        salida, una detrás de otra. Lo que deja cada trozo queda en `tabla`."""
        (H, HKV, DH), fn = FORMA, self.motor._fn
        paso, ventana = paso or filas, ventana or LEJOS
        t, nc = trozos(min(largo + filas - 1, ventana))
        assert t == trozos(min(largo, ventana))[0], "las filas de un lanzamiento llevan trozos del mismo tamaño"
        kv, nt = (largo + filas - 1) * HKV * DH, filas * H * nc * TABLA
        fn["llm_pasada_filas"](k, kv, v, kv, q, ((H - 1) * paso + filas) * DH, tabla, nt, escala, largo, ventana, filas, paso, HKV, t)
        n, junta = filas * H * DH, (H, HKV, filas, 1, nc)
        if puerta:
            fn["llm_pasada_junta_puerta"](tabla, nt, puerta, (filas - 1) * salto + H * DH, sale, n, *junta, salto)
        else:
            fn["llm_pasada_junta"](tabla, nt, sale, n, *junta)
