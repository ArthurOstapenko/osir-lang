"""Un principio de conversación ya leído, calculado al compilar: el servidor arranca con él y no lo lee nunca.

Se calcula con `sirve.py --prefijo FICHERO --precalcula`, con las instrucciones de sistema y las mismas opciones con las que se va a servir;
`osirc install PAQUETE -- osir-llm-py …` lo hace al acabar de compilar. Lo que sabe el modelo queda en FICHERO.prefijo. El servidor, con
`--prefijo FICHERO`, solo lo carga, y cada conversación nueva que empieza igual parte de una copia. Se copia un estado, no se vuelve atrás:
sirve también con una DeltaNet (Qwen3.5).

Sin `--prefijo`, valen los textos de la carpeta `instrucciones` del modelo (.txt o .json), hasta cuatro: se calculan y se cargan sin
nombrarlos.

Lo guardado solo vale con el mismo modelo, bibliotecas, motor y opciones (`clave`). Además se prueba siempre: falta por leer el último
token del prefijo, y sus logits tienen que ser, bit a bit, los que dio al guardarlo. Si algo no cuadra, al compilar se vuelve a leer; el
servidor no: lo dice y arranca sin él.

En una GPU con memoria propia, la copia de la que parten las conversaciones se queda en ella. Al compilar se mide también lo que cuesta
partir de la copia y lo que cuesta leer; con unas instrucciones tan cortas que no compense, no se usa (`compensa`).
"""

import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import zipfile

import numpy as np

from varias import comun

FORMATO = 3
FIN = ".prefijo"
CARPETA = "instrucciones"  # Del modelo: los textos que se dejan calculados.
DONDE = {"OSIR_HOME", "OSIR_MODELOS", "OSIR_PYTHON"}  # Dicen dónde están las cosas, no qué se calcula: `osirc install` aún no las tiene.
# Finales de mensaje distintos: lo que comparten todos es lo que no depende de lo que escriba el usuario.
USUARIOS = ("Hola", "1. a", "¿Qué?", "- x", "\"y\"", "def f():")


def del_modelo(modelo):
    """Los textos de la carpeta `instrucciones` del modelo, por orden."""
    d = os.path.join(modelo, CARPETA)
    return [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith((".txt", ".json")) and not n.startswith(".")] if os.path.isdir(d) else []


def tokens(lector, fichero):
    """Los tokens del prefijo. `fichero` es un texto con las instrucciones de sistema o, si acaba en .json, el cuerpo de una petición
    (`messages` sin el mensaje del usuario, y `chat_template_kwargs` si hacen falta; o `prompt`)."""
    with open(fichero, encoding="utf-8") as f:
        texto = f.read()
    d = json.loads(texto) if fichero.endswith(".json") else {"messages": [{"role": "system", "content": texto}]}
    if not isinstance(d, dict):
        raise ValueError(f"{fichero}: se espera un objeto JSON")
    if "messages" in d:
        if not isinstance(d["messages"], list):
            raise ValueError("messages: se espera una lista de mensajes")
        varios = [lector.ids({**d, "messages": [*d["messages"], {"role": "user", "content": u}]}, True) for u in USUARIOS]
    elif isinstance(d.get("prompt"), str):
        varios = [lector.ids({**d, "prompt": d["prompt"] + u}, False) for u in USUARIOS]
    else:
        varios = [lector.ids(d, False)]
    return list(varios[0][:min(comun(varios[0], v) for v in varios)])


def _huella(*partes):
    h = hashlib.sha256()
    for p in partes:
        h.update(hashlib.sha256(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True).encode()).digest())
    return h.hexdigest()[:24]


def _contenido(ficheros):
    for p in ficheros:
        with open(p, "rb") as f:
            yield f.read()


def pesos(modelo):
    """La huella de un modelo. Se miran el tamaño y la fecha, porque leer los pesos tardaría más que el prefijo."""
    hay = []
    for raiz, carpetas, nombres in os.walk(modelo):
        if raiz == modelo and CARPETA in carpetas:  # Cambiar un texto no cambia el modelo.
            carpetas.remove(CARPETA)
        for n in nombres:
            if FIN not in n:  # El prefijo puede estar junto al modelo.
                st = os.stat(os.path.join(raiz, n))
                hay.append([os.path.relpath(os.path.join(raiz, n), modelo), st.st_size, st.st_mtime_ns])
    return _huella(sorted(hay))


def clave(ids, modelo, libs, **opciones):
    """De qué depende lo guardado. De las variables de entorno solo se guarda la huella: alguna puede ser secreta."""
    aqui = os.path.dirname(os.path.abspath(__file__))
    return {"formato": FORMATO, "texto": _huella(ids), "modelo": pesos(modelo), "bibliotecas": _huella(*_contenido(libs)),
            "motor": _huella(np.__version__, *_contenido(sorted(os.path.join(aqui, n) for n in os.listdir(aqui) if n.endswith(".py")))),
            "equipo": _huella([platform.machine(), platform.processor(), os.cpu_count()]),
            "entorno": _huella(sorted((k, v) for k, v in os.environ.items() if k.startswith("OSIR_") and k not in DONDE)), "opciones": opciones}


def _lee(fichero, k):
    """(foto, testigo, tiempos de `compensa`), o por qué no sirve."""
    try:
        with np.load(fichero, allow_pickle=False) as z:
            suya = json.loads(str(z["clave"]))
            if suya != k:
                return f"ha cambiado: {', '.join(n for n in k if not isinstance(suya, dict) or suya.get(n) != k[n]) or 'el formato'}"
            copia, lee = z["tiempos"].tolist()
            return {n[2:]: z[n] for n in z.files if n.startswith("z.")}, z["testigo"], (copia, lee)
    except FileNotFoundError:
        return "no está calculado"
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as e:
        return f"no se puede leer {fichero}: {e}"


def _guarda(fichero, k, foto, testigo, tiempos):
    """Entero o nada: un fichero a medias no se queda con el nombre bueno."""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(fichero)), prefix=".", suffix=FIN)
        with os.fdopen(fd, "wb") as f:
            np.savez(f, clave=np.array(json.dumps(k)), testigo=testigo, tiempos=np.array(tiempos, np.float64), **{"z." + n: z for n, z in foto.items()})
        os.replace(tmp, fichero)
        return True
    except OSError as e:
        print(f"[prefijo] no se guarda: {e}", file=sys.stderr, flush=True)
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
        return False


def _avanza(m, s, tokens, con=()):
    """Lee unos tokens seguidos y da los logits de los `con`. El borrador, si lo hay, también aprende de ellos."""
    z = m.avanza([(s, t) for t in tokens], con)
    if getattr(m, "huecos", 0):
        m.observa([s])
    return z


def _comprueba(m, ids, foto, testigo):
    """Lee el último token partiendo de `foto`. Da el prefijo entero, o None si los logits no son los de `testigo`."""
    s = m.abre(len(ids))
    try:
        m.pega(s, foto, len(ids) - 1)
        z = _avanza(m, s, ids[-1:], [0])[0]
        return m.foto(s) if z.dtype == testigo.dtype and z.tobytes() == testigo.tobytes() else None
    except (KeyError, ValueError):  # No tiene la forma de este modelo.
        return None
    finally:
        m.cierra(s)


def compensa(m, ids, foto, lote, veces=3):
    """Segundos de partir de la copia y de leer, en el caso que menos ahorra: después solo falta un token, y de unas instrucciones largas
    se lee solo una vuelta. Más pregunta costaría lo mismo por los dos caminos. La primera vez no cuenta: prepara los planes."""
    leidos = min(len(ids), max(lote, 8))
    copia, lee = [], []
    for i in range(veces + 1):
        for tiempos, n, leen in ((copia, len(ids), ids[-1:]), (lee, 0, ids[:leidos] + ids[-1:])):
            s = m.abre(len(ids) + 1)
            try:
                t = time.perf_counter()
                if n:
                    m.pega(s, foto, n)
                if getattr(m, "huecos", 0):
                    m.sigue(s, n + len(leen) - 1)
                for j in range(0, len(leen), lote):
                    van = leen[j:j + lote]
                    _avanza(m, s, van, [len(van) - 1])
                if i:
                    tiempos.append(time.perf_counter() - t)
            finally:
                m.cierra(s)
        if i and 2 * min(copia) < min(lee):  # Está claro.
            break
    return min(copia), min(lee)


def prepara(m, ids, lote, fichero, k, calcula=True):
    """(tokens, foto) para `sirve.Motor`. Con `calcula`, al compilar: lo que falte se lee, se mide y se guarda en `fichero`. Sin él, en el
    servidor: solo se carga. None si no vale lo que hay, si leerlo dos veces no da lo mismo o si partir de la copia no ahorra tiempo."""
    n = len(ids)
    if not 2 <= n < m.contexto:
        raise ValueError(f"el prefijo tiene {n} tokens: hacen falta al menos 2 y que quepan en el contexto, de {m.contexto}")
    t0, hecho = time.perf_counter(), _lee(fichero, k)
    base = None if isinstance(hecho, str) else _comprueba(m, ids, *hecho[:2])
    if base is not None:
        (foto, testigo, tiempos), cargado = hecho, True
        print(f"[prefijo] {n} tokens cargados y comprobados en {time.perf_counter() - t0:.2f} s", file=sys.stderr, flush=True)
    else:
        motivo, cargado = hecho if isinstance(hecho, str) else "no da los mismos logits", False
        if not calcula:
            print(f"[prefijo] se arranca sin las instrucciones calculadas: {motivo}. Se calculan al compilar: la misma orden con --precalcula",
                  file=sys.stderr, flush=True)
            return None
        print(f"[prefijo] se leen {n} tokens: {motivo}", file=sys.stderr, flush=True)
        foto, testigo = _calcula(m, ids, lote)
        base = _comprueba(m, ids, foto, testigo)
        if base is None:
            print("[prefijo] no se usa: al repetirlo cambian los logits", file=sys.stderr, flush=True)
            return None
    deja = getattr(m, "deja", None)
    if calcula:
        if deja:
            deja(base, n)  # Se mide como se va a usar.
        antes, tiempos = tiempos if cargado else None, compensa(m, ids, base, lote)
        if (not antes or (antes[0] < antes[1]) != (tiempos[0] < tiempos[1])) and _guarda(fichero, k, foto, testigo, tiempos):
            print(f"[prefijo] {n} tokens calculados en {time.perf_counter() - t0:.2f} s y guardados en {fichero}", file=sys.stderr, flush=True)
    copia, lee = tiempos
    if copia < lee:
        if deja and not calcula:
            deja(base, n)
        return ids, base
    print(f"[prefijo] no se usa: partir de la copia cuesta {1e3 * copia:.1f} ms y leerlo, {1e3 * lee:.1f}", file=sys.stderr, flush=True)
    if deja and calcula:
        m.quita()
    return None


def _calcula(m, ids, lote):
    """Lo que sabe el modelo tras leer todo menos el último token, y los logits de ese."""
    s, n = m.abre(len(ids)), len(ids)
    try:
        if getattr(m, "huecos", 0):
            m.sigue(s, n - 1)
        for i in range(0, n - 1, lote):
            _avanza(m, s, ids[i:min(i + lote, n - 1)])
        return m.foto(s), np.array(_avanza(m, s, ids[-1:], [0])[0])
    finally:
        m.cierra(s)


def precalcula(m, ids, lote, fichero, k):
    """El paso de la compilación. ¿Queda en `fichero` algo que el servidor pueda cargar?"""
    prepara(m, ids, lote, fichero, k)
    motivo = _lee(fichero, k)
    if isinstance(motivo, str):
        print(f"[prefijo] no queda calculado: {motivo}", file=sys.stderr, flush=True)
        return False
    return True
