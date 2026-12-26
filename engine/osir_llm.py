"""osir-llm-py: los modelos de lenguaje de OSIR, desde Python. Para usarlos sin Python está `osir-llm` (lib/llm/servidor.osir y modelos.osir), que contesta lo
mismo; aquí queda lo que se investiga (memoria por activaciones, --paneles, borradores sin red) y la referencia de las pruebas.

    osir-llm-py --lista                          # modelos conocidos y cuáles están listos
    osir-llm-py qwen3.5 "¿Qué es un compilador?" # la primera vez descarga y prepara el modelo
    osir-llm-py qwen3.5 --prepara                # solo descargar y preparar
    osir-llm-py ~/modelos/qwen35-08b-osir "Hola" --arquitectura qwen3.5   # un directorio propio
    osir-llm-py qwen3.5 --sirve --port 8000      # servidor: varias peticiones a la vez (sirve.py)

Por debajo hay un ejecutor por arquitectura (qwen35.py, qwen4.py, glimmer.py); osir-llm-py
elige el que toca, le pasa el directorio del modelo y las bibliotecas de OSIR instaladas
(--gemv, --decode, --lote, --texto, que pone el lanzador de `osirc install`) y le deja el resto de
opciones (--tokens, --crudo…). Con --lote, Qwen3.5 y Glimmer miden la primera vez si van más
rápido en la GPU o en la CPU, y lo recuerdan (automatico.py).

Los modelos van a $OSIR_MODELOS o, si no está, a ~/.osir/modelos/<modelo>: compartidos
entre instalaciones y versiones. Nunca se bajan binarios: los núcleos se compilaron al
instalar, en este equipo, y aquí solo se bajan pesos de Hugging Face, fijados al commit
del repositorio que había al empezar, y se convierten con los guiones de engine/. Antes
de bajar nada se dice qué y cuánto, se comprueba el disco y la memoria, y por encima de
1 GB se pide confirmación (--si para no preguntar). Un modelo solo cuenta como listo
cuando todo terminó (`listo.json`); si algo falla, la siguiente vez sigue donde se quedó.
"""

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace

AQUI = os.path.dirname(os.path.abspath(__file__))
GB = 1e9
CONFIRMA_DESDE = 1 * GB


@dataclass
class Modelo:
    nombre: str
    alias: list
    repo: str
    incluir: list  # patrones de fnmatch sobre las rutas del repositorio
    ejecutor: str
    ram_gb: float  # memoria con la que tiene sentido ejecutarlo
    preparado_gb: float  # lo que ocupa además lo que deja la preparación
    nota: str = ""
    model_type: list = field(default_factory=list)  # para reconocer un directorio propio
    ejecutar: list = field(default_factory=list)  # paquetes de Python del ejecutor
    convertir: list = field(default_factory=list)  # y de la preparación
    lote: bool = False  # el ejecutor sabe llevar el token entero a la GPU (--lote)
    texto: bool = False  # y tratar el texto sin transformers (--texto)

    def argumentos(self, raiz):
        """Opciones del ejecutor con los directorios del modelo."""
        if self.nombre == "qwen3.5":
            return ["--modelo", os.path.join(raiz, "osir")]
        if self.nombre == "qwen4":
            return ["--modelo", os.path.join(raiz, "descarga"), "--q4f", os.path.join(raiz, "q4f")]
        return ["--modelo", os.path.join(raiz, "descarga")]

    def preparar(self, raiz):
        """Convierte lo descargado al formato del ejecutor: [(salida, orden)]."""
        py = sys.executable
        d = os.path.join(raiz, "descarga")
        if self.nombre == "qwen3.5":
            return [("osir", [py, os.path.join(AQUI, "qwen35_extrae.py"), "--onnx", d, "--salida", "{tmp}"])]
        if self.nombre == "qwen4":
            return [("q4f", [py, os.path.join(AQUI, "qwen4_cuantiza.py"), "--modelo", d, "--salida", "{tmp}"])]
        return []


CATALOGO = [
    Modelo("qwen3.5", ["qwen35", "qwen3.5-0.8b"], "onnx-community/Qwen3.5-0.8B-ONNX",
           ["onnx/decoder_model_merged_q4.onnx", "onnx/decoder_model_merged_q4.onnx_data",
            "onnx/embed_tokens_q4.onnx", "onnx/embed_tokens_q4.onnx_data", "*.json", "*.jinja"],
           "qwen35.py", ram_gb=2, preparado_gb=0.75,
           nota="Qwen3.5-0.8B de 4 bits (la exportación de ONNX Runtime)",
           model_type=["qwen3_5"], ejecutar=["numpy"], convertir=["onnx"], lote=True, texto=True),
    Modelo("glimmer", ["muse-glimmer", "glimmer-1.5"], "meta-models/Muse-Glimmer-1.5-30B-INT4",
           ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors", "*.json", "*.jinja"],
           "glimmer.py", ram_gb=32, preparado_gb=0,
           nota="Muse Glimmer 1.5 30B, INT4 oficial; solo texto (sin el fragmento de visión)",
           model_type=["muse_glimmer"], ejecutar=["numpy", "transformers", "tokenizers"], lote=True),
    Modelo("qwen4", ["qwen4-35b", "qwen4-35b-a3b"], "Qwen/Qwen4-35B-A3B", ["*"],
           "qwen4.py", ram_gb=30, preparado_gb=17,
           nota="Qwen4-35B-A3B en bf16, cuantizado aquí a Q4F (torch; ~11 min en una L4)",
           model_type=["qwen4", "qwen4_moe"], ejecutar=["numpy", "transformers"],
           convertir=["torch", "safetensors"]),
]


def busca(nombre):
    n = nombre.lower()
    for m in CATALOGO:
        if n == m.nombre or n in m.alias:
            return m
    return None


def directorio_modelos(opcion=None):
    if opcion:
        return os.path.expanduser(opcion)
    env = os.environ.get("OSIR_MODELOS")
    return os.path.expanduser(env) if env else os.path.join(os.path.expanduser("~"), ".osir", "modelos")


def arquitectura_de(directorio):
    """El modelo del catálogo cuyo model_type tiene el config.json de un directorio."""
    try:
        cfg = json.load(open(os.path.join(directorio, "config.json")))
    except (OSError, ValueError):
        return None
    tipos = {cfg.get("model_type"), cfg.get("text_config", {}).get("model_type")}
    for m in CATALOGO:
        if tipos & set(m.model_type):
            return m
    return None


def memoria_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
    except (ValueError, OSError, AttributeError):
        return None


def tam(n):
    return f"{n / GB:.1f} GB" if n >= 0.1 * GB else f"{n / 1e6:.0f} MB"


class Hub:
    """Hugging Face: lista de ficheros con tamaños y descarga de uno, fijada a un commit."""

    def __init__(self):
        try:
            import huggingface_hub
        except ImportError:
            raise SystemExit("osir-llm-py: hace falta huggingface_hub para descargar (pip install huggingface_hub)")
        self.hf = huggingface_hub

    def ficheros(self, repo):
        info = self.hf.HfApi().model_info(repo, files_metadata=True)
        return info.sha, [(s.rfilename, s.size or 0) for s in info.siblings]

    def baja(self, repo, fichero, commit, destino):
        self.hf.hf_hub_download(repo, fichero, revision=commit, local_dir=destino)


def elige(ficheros, patrones):
    return [(f, n) for f, n in ficheros if any(fnmatch.fnmatch(f, p) for p in patrones)]


def confirma(pregunta, si):
    if si:
        return True
    if not sys.stdin.isatty():
        raise SystemExit(f"osir-llm-py: {pregunta} Sin terminal no se puede preguntar: añade --si.")
    return input(f"{pregunta} [s/N] ").strip().lower() in ("s", "si", "sí", "y", "yes")


def faltan(paquetes):
    import importlib.util
    return [p for p in paquetes if importlib.util.find_spec(p) is None]


def comprueba_python(paquetes, para):
    """Antes de bajar nada: lo que falte se dice entero, con el intérprete que se usa."""
    f = faltan(paquetes)
    if f:
        raise SystemExit(f"osir-llm-py: para {para} faltan paquetes de Python en {sys.executable}: {', '.join(f)}\n"
                         f"  {sys.executable} -m pip install {' '.join(f)}   (u OSIR_PYTHON=otro intérprete)")


def listo(raiz):
    try:
        return json.load(open(os.path.join(raiz, "listo.json")))
    except (OSError, ValueError):
        return None


def prepara(m, raiz, si=False, hub=None, salida=sys.stderr):
    """Descarga lo que falte del modelo `m` en `raiz` y lo prepara. Devuelve listo.json."""
    hecho = listo(raiz)
    if hecho:
        return hecho
    pendiente = [s for s, _ in m.preparar(raiz) if not os.path.isdir(os.path.join(raiz, s))]
    comprueba_python(m.ejecutar + (m.convertir if pendiente else []) + ([] if hub else ["huggingface_hub"]),
                     f"preparar {m.nombre}")
    hub = hub or Hub()
    print(f"osir-llm-py: {m.nombre}: consultando {m.repo} en Hugging Face…", file=salida)
    commit, todos = hub.ficheros(m.repo)
    # Un intento anterior a medias sigue con el mismo commit.
    estado_p = os.path.join(raiz, "descarga.json")
    if os.path.exists(estado_p):
        commit = json.load(open(estado_p))["commit"]
    ficheros = elige(todos, m.incluir)
    if not ficheros:
        raise SystemExit(f"osir-llm-py: {m.repo} no tiene los ficheros esperados ({', '.join(m.incluir)})")
    descarga = os.path.join(raiz, "descarga")
    falta = [(f, n) for f, n in ficheros if not (os.path.exists(os.path.join(descarga, f))
                                                and os.path.getsize(os.path.join(descarga, f)) == n)]
    bajar = sum(n for _, n in falta)
    extra = m.preparado_gb * GB if not all(os.path.isdir(os.path.join(raiz, s)) for s, _ in m.preparar(raiz)) else 0
    os.makedirs(raiz, exist_ok=True)
    libre = shutil.disk_usage(raiz).free
    print(f"osir-llm-py: {m.nota}.\n  fuente: https://huggingface.co/{m.repo} (commit {commit[:10]})\n"
          f"  bajar: {len(falta)} de {len(ficheros)} ficheros, {tam(bajar)}; tras preparar ocupa "
          f"{tam(sum(n for _, n in ficheros) + m.preparado_gb * GB)}\n  en: {raiz} (libres {tam(libre)})", file=salida)
    if bajar + extra > libre:
        raise SystemExit(f"osir-llm-py: no cabe: hacen falta {tam(bajar + extra)} y quedan {tam(libre)} en {raiz}")
    ram = memoria_gb()
    if ram is not None and ram < m.ram_gb:
        print(f"osir-llm-py: aviso: este equipo tiene {ram:.0f} GB de memoria y {m.nombre} pide unos {m.ram_gb:.0f} GB;"
              " irá muy lento o no podrá ejecutarse.", file=salida)
        if not confirma("¿Seguir de todos modos?", si):
            raise SystemExit("osir-llm-py: cancelado")
    if bajar + extra >= CONFIRMA_DESDE and not confirma(f"¿Bajar {tam(bajar)} y preparar {m.nombre}?", si):
        raise SystemExit("osir-llm-py: cancelado")
    with open(estado_p, "w") as f:
        json.dump({"repo": m.repo, "commit": commit}, f)
    for i, (fichero, n) in enumerate(falta, 1):
        print(f"osir-llm-py: [{i}/{len(falta)}] {fichero} ({tam(n)})", file=salida)
        hub.baja(m.repo, fichero, commit, descarga)
        real = os.path.getsize(os.path.join(descarga, fichero))
        if real != n:
            raise SystemExit(f"osir-llm-py: {fichero} ocupa {real} bytes y el repositorio dice {n}")
    for sub, orden in m.preparar(raiz):
        final = os.path.join(raiz, sub)
        if os.path.isdir(final):
            continue
        tmp = final + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"osir-llm-py: preparando {sub} ({os.path.basename(orden[1])})…", file=salida)
        t0 = time.time()
        r = subprocess.run([a.replace("{tmp}", tmp) for a in orden])
        if r.returncode:
            raise SystemExit(f"osir-llm-py: falló la preparación de {m.nombre} ({os.path.basename(orden[1])}, código "
                             f"{r.returncode}); lo descargado se queda en {descarga} y la próxima vez se reintenta")
        os.rename(tmp, final)
        print(f"osir-llm-py: {sub} listo en {time.time() - t0:.0f} s", file=salida)
    if m.nombre == "qwen4":
        tokenizador_compat(descarga)
    hecho = {"modelo": m.nombre, "repo": m.repo, "commit": commit, "ficheros": [f for f, _ in ficheros],
             "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(raiz, "listo.json"), "w") as f:
        json.dump(hecho, f, indent=1)
    os.remove(estado_p)
    return hecho


def tokenizador_compat(descarga):
    """Qwen4 declara un tokenizador con código propio (auto_map). tokenizer-compat/ tiene
    tokenizer.json y la plantilla con una config sin auto_map, para AutoTokenizer sin
    trust_remote_code (tools/aws-gpu/README.md, punto 11)."""
    dst = os.path.join(descarga, "tokenizer-compat")
    if os.path.isdir(dst):
        return
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for f in ("tokenizer.json", "chat_template.jinja", "special_tokens_map.json"):
        if os.path.exists(os.path.join(descarga, f)):
            shutil.copy(os.path.join(descarga, f), tmp)
    cfg = {}
    if os.path.exists(os.path.join(descarga, "tokenizer_config.json")):
        cfg = json.load(open(os.path.join(descarga, "tokenizer_config.json")))
    cfg.pop("auto_map", None)
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    with open(os.path.join(tmp, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    os.rename(tmp, dst)


def servidor(m):
    """El modelo con el servidor como ejecutor. Se comprueba antes de descargar nada."""
    if m.nombre not in ("qwen3.5", "glimmer"):
        raise SystemExit(f"osir-llm-py: --sirve no atiende todavía {m.nombre}: solo qwen3.5 y glimmer")
    return replace(m, ejecutor="sirve.py", texto=True)


def lista(base, salida=sys.stdout):
    ram = memoria_gb()
    print(f"Modelos en {base} (memoria de este equipo: {ram:.0f} GB):" if ram else f"Modelos en {base}:", file=salida)
    for m in CATALOGO:
        hecho = listo(os.path.join(base, m.nombre))
        estado = f"listo (commit {hecho['commit'][:10]})" if hecho else "sin descargar"
        poca = " · necesita más memoria" if ram is not None and ram < m.ram_gb else ""
        print(f"  {m.nombre:9s} {estado:24s} {m.repo}{poca}\n            {m.nota}", file=salida)


def bibliotecas(gemv, decode, memoria, resto, edicion=None, lote=None, texto=None):
    """Las opciones con las bibliotecas compiladas. La de la memoria por activaciones y la de
    la edición de pesos, solo si el usuario las pide con --memoria o --edicion (solo las
    entiende qwen35.py)."""
    orden = []
    for opcion, valor in (("--gemv", gemv), ("--decode", decode), ("--lote", lote), ("--texto", texto)):
        if valor:
            orden += [opcion, valor]
    if memoria and any(r == "--memoria" or r.startswith("--memoria=") for r in resto):
        orden += ["--memoria-lib", memoria]
    if edicion and any(r in ("--edicion", "--parche") or r.startswith(("--edicion=", "--parche=")) for r in resto):
        orden += ["--edicion-lib", edicion]
    return orden


def orden_ejecutor(m, raiz, gemv, decode, resto, memoria=None, edicion=None, lote=None, texto=None):
    """La orden del ejecutor: lo de osir-llm-py primero; lo del usuario después, y manda."""
    orden = [sys.executable, os.path.join(AQUI, m.ejecutor)] + m.argumentos(raiz)
    return orden + bibliotecas(gemv, decode, memoria, resto, edicion, lote if m.lote else None, texto if m.texto else None) + resto


def main(argv=None):
    # Sin abreviaturas: las opciones que no son de osir-llm-py van al ejecutor tal cual (con
    # abreviaturas, --memoria del ejecutor se tomaría por --memoria-lib).
    ap = argparse.ArgumentParser(prog="osir-llm-py", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("modelo", nargs="?", help="nombre del catálogo (qwen3.5, glimmer, qwen4) o un directorio")
    ap.add_argument("--lista", action="store_true", help="modelos conocidos y su estado")
    ap.add_argument("--prepara", action="store_true", help="solo descargar y preparar el modelo")
    ap.add_argument("--sirve", action="store_true", help="arranca un servidor con la API de OpenAI (sirve.py)")
    ap.add_argument("--si", action="store_true", help="no preguntar antes de descargar")
    ap.add_argument("--arquitectura", help="el ejecutor de un directorio propio (qwen3.5, glimmer, qwen4)")
    ap.add_argument("--modelos", help="dónde van los modelos (por defecto $OSIR_MODELOS o ~/.osir/modelos)")
    ap.add_argument("--gemv", help=argparse.SUPPRESS)
    ap.add_argument("--decode", help=argparse.SUPPRESS)
    ap.add_argument("--lote", help=argparse.SUPPRESS)
    ap.add_argument("--texto", help=argparse.SUPPRESS)
    ap.add_argument("--memoria-lib", help=argparse.SUPPRESS)
    ap.add_argument("--edicion-lib", help=argparse.SUPPRESS)
    a, resto = ap.parse_known_args(argv)
    base = directorio_modelos(a.modelos)
    if a.lista or not a.modelo:
        lista(base)
        return 0
    if os.path.isdir(os.path.expanduser(a.modelo)):
        # Un directorio propio, ya en el formato del ejecutor: no se descarga nada.
        d = os.path.abspath(os.path.expanduser(a.modelo))
        m = busca(a.arquitectura) if a.arquitectura else arquitectura_de(d)
        if m is None:
            raise SystemExit(f"osir-llm-py: no sé qué arquitectura es {d}: usa --arquitectura "
                             f"({', '.join(x.nombre for x in CATALOGO)})")
        if a.sirve:
            m, resto = servidor(m), ["--arquitectura", m.nombre, *resto]
        comprueba_python(m.ejecutar, f"ejecutar {m.nombre}")
        orden = [sys.executable, os.path.join(AQUI, m.ejecutor), "--modelo", d]
        orden += bibliotecas(a.gemv, a.decode, a.memoria_lib, resto, a.edicion_lib, a.lote if m.lote else None,
                             a.texto if m.texto else None) + resto
    else:
        m = busca(a.modelo)
        if m is None:
            raise SystemExit(f"osir-llm-py: no conozco «{a.modelo}»: {', '.join(x.nombre for x in CATALOGO)} "
                             "o un directorio (osir-llm-py --lista)")
        if a.arquitectura and busca(a.arquitectura) is not m:
            raise SystemExit(f"osir-llm-py: --arquitectura={a.arquitectura} no es la de {m.nombre}")
        if a.sirve:
            m, resto = servidor(m), ["--arquitectura", m.nombre, *resto]
        raiz = os.path.join(base, m.nombre)
        prepara(m, raiz, si=a.si)
        if a.prepara:
            print(f"osir-llm-py: {m.nombre} listo en {raiz}", file=sys.stderr)
            return 0
        orden = orden_ejecutor(m, raiz, a.gemv, a.decode, resto, a.memoria_lib, a.edicion_lib, a.lote, a.texto)
    try:
        return subprocess.call(orden)
    except KeyboardInterrupt:  # Ctrl-C también le llega al ejecutor, que ya se cierra.
        return 130


if __name__ == "__main__":
    sys.exit(main())
