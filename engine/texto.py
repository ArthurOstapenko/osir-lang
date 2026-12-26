"""De texto a tokens, al revés, y la plantilla de chat, con las bibliotecas de OSIR en vez de `transformers` y `tokenizers`.

`abre(modelo, lib)` da algo con cuatro operaciones: `codifica`, `texto`, `trozos` y `chat`. Con `lib`, la biblioteca `llm_texto` de
osir.json (lib/texto/{json,unicode,tokens}.osir y lib/llm/plantilla.osir; dentro va también el servidor HTTP, engine/red.py), si sabe hacer lo que pide el `tokenizer.json` del modelo; si no,
lo mismo con `transformers`, que solo se importa entonces. Los tokens y los textos son los mismos.

La plantilla está escrita a mano para cada modelo (`PLANTILLAS`) y se reconoce por el texto de la que trae: con otra, la ejecuta
`transformers`. También un mensaje con algo que la de OSIR no escribe igual que Python, como un número de más de 15 cifras en los
argumentos de una herramienta.

    python3 engine/texto.py --construye                  # build/libllm_texto
    python3 engine/texto.py MODELO "Hola, ¿qué tal?"     # sus tokens
"""

import ctypes as C
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

EXT = ".dylib" if sys.platform == "darwin" else ".so"
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = f"build/libllm_texto{EXT}"
FUENTES = ("lib/texto/json.osir", "lib/texto/unicode.osir", "lib/texto/tokens.osir", "lib/llm/plantilla.osir", "lib/red/http.osir",
           "lib/llm/api.osir", "lib/llm/gguf_lee.osir", "lib/llm/safetensors_lee.osir", "lib/llm/pesos_lee.osir")
# De la huella del texto de una plantilla a la función que hace lo mismo. La segunda es la que llevan los GGUF de Qwen3.5: solo se
# distingue en una llamada cuyos argumentos no son un objeto. Esa plantilla los calla, y aquí se rechaza, como con la primera.
PLANTILLAS = {"273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80": "pl_qwen35",
              "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67": "pl_qwen35",
              # Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-INT4).
              "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3": "pl_glimmer"}
FALLA = {1: "no es un tokenizador", 2: "no es un BPE por bytes", 3: "parte el texto de otra manera", 4: "tiene tokens añadidos con reglas propias"}
MARGEN = 16


class NoSabe(ValueError):
    """El tokenizador del modelo pide algo que tokens.osir no hace."""


def construye(lib=LIB, osirc=None, fuentes=FUENTES, hilos=1):
    """Junta las fuentes y las compila."""
    lib = os.path.abspath(lib)
    os.makedirs(os.path.dirname(lib), exist_ok=True)
    partes = []
    for f in fuentes:
        with open(os.path.join(RAIZ, f), encoding="utf-8") as fp:
            # Con la marca, los errores y `osirc observe` dicen el fichero y la línea de verdad.
            partes.append(f";@file {f} 1\n" + "".join("\n" if x.startswith("module ") else x for x in fp))
    src = os.path.splitext(lib)[0] + ".osir"
    with open(src, "w", encoding="utf-8") as fp:
        fp.write("module osir.llm.texto v1\n\n" + "\n".join(partes))
    hechos = [os.path.join(RAIZ, "target", x, "osirc") for x in ("release", "debug")]
    osirc = osirc or os.environ.get("OSIRC") or next((x for x in hechos if os.path.exists(x)), "osirc")
    subprocess.run([osirc, "build-lib", f"--threads={hilos}", src, "-o", lib], check=True)
    return lib


def _a(z):
    return z.ctypes.data, z.size


def _con_margen(b):
    return np.frombuffer(b + bytes(MARGEN), np.uint8)


def plantilla_de(modelo):
    """El texto de la plantilla de chat de un modelo, o None: su fichero, y si no la de tokenizer_config.json."""
    try:
        with open(os.path.join(modelo, "chat_template.jinja"), encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        pass
    try:
        with open(os.path.join(modelo, "tokenizer_config.json"), encoding="utf-8") as f:
            t = json.load(f).get("chat_template")
    except FileNotFoundError:
        return None
    return t if isinstance(t, str) else None


class Texto:
    """El tokenizador y la plantilla de un modelo, en OSIR. Se puede usar desde varios hilos."""

    def __init__(self, modelo, lib=LIB):
        self.modelo, self.viejo, self.llave, self.una = modelo, None, threading.Lock(), threading.Lock()
        self.lib = C.CDLL(os.path.abspath(lib))
        for f, n, r in (("json_lee", 5, C.c_uint64), ("tk_mide", 6, None), ("tk_prepara", 12, C.c_uint64), ("tk_codifica", 13, C.c_uint64),
                        ("tk_descodifica", 10, C.c_uint64), ("tk_entrada", 13, C.c_uint64), ("pl_qwen35", 10, None), ("pl_glimmer", 12, None)):
            if not hasattr(self.lib, f):
                raise NoSabe(f"{lib} es de otra versión: se vuelve a hacer con python3 engine/texto.py --construye")
            getattr(self.lib, f).argtypes, getattr(self.lib, f).restype = [C.c_uint64]*n, r
        with open(os.path.join(modelo, "tokenizer.json"), "rb") as f:
            x, n, j = self._lee(f.read())
        if not n:
            raise NoSabe("tokenizer.json no es JSON válido")
        med = np.zeros(16, np.uint64)
        self.lib.tk_mide(*_a(x), *_a(j), *_a(med))
        falla, nt, ocupan, pares, *_ = (int(v) for v in med)
        if falla:
            raise NoSabe(f"tokenizer.json {FALLA[falla]}")
        self.b = np.zeros(2228224 + ocupan + MARGEN, np.uint8)
        self.t = np.zeros(320 + 2*nt + pares + 4*int(med[7]) + int(med[12]), np.uint32)
        self.m = np.zeros(16384 + (1 << max(10, (2*pares).bit_length())), np.uint64)
        self.recuerda = np.zeros(131072, np.uint64)
        if self.lib.tk_prepara(*_a(x), *_a(j), *_a(med), *_a(self.b), *_a(self.t), *_a(self.m)):
            raise NoSabe("tokenizer.json junta pares que no están en su vocabulario")
        self.nt, self.donde, self.bytes = nt, memoryview(self.t), memoryview(self.b)
        texto = plantilla_de(modelo)
        self.usa(PLANTILLAS.get(_huella(texto), ""))

    def usa(self, cual):
        """La plantilla de chat, por su nombre en lib/llm/plantilla.osir; "", ninguna."""
        self.canales = _canales(lambda x: self._tokens(_con_margen(x.encode()), len(x.encode()))) if cual == "pl_glimmer" else 0
        if cual == "pl_glimmer" and not self.canales:
            cual = ""
        self.cual, self.plantilla = cual, getattr(self.lib, cual) if cual else None
        # Como la llama lib/llm/api.osir.
        self.numero = {"": 0, "pl_qwen35": 1, "pl_glimmer": 2}[cual]

    def _lee(self, datos):
        """El JSON con su margen, cuántos valores tiene (0 si no vale) y su índice."""
        x, j = _con_margen(datos), np.empty(len(datos) + 4, np.uint64)
        n = self.lib.json_lee(*_a(x), len(datos), *_a(j))
        return x, n, j[:2*n]

    def reserva(self):
        """El mismo modelo con `transformers`, para lo que no se hace aquí."""
        with self.una:
            if self.viejo is None:
                self.viejo = de_transformers(self.modelo)
        return self.viejo

    def _tokens(self, x, n, suelto=False):
        sale = np.empty(3*n + 17, np.uint32)
        with self.llave:  # `recuerda` es de todos.
            k = (self.lib.tk_entrada if suelto else self.lib.tk_codifica)(*_a(x), n, *_a(self.b), *_a(self.t), *_a(self.m), *_a(self.recuerda), *_a(sale))
        return sale[:k].tolist()

    def codifica(self, texto):
        """Los tokens de un texto, con el que el modelo lleve siempre delante."""
        d = texto.encode()
        return self._tokens(_con_margen(d), len(d), True)

    def texto(self, ids, callados=True):
        """El texto de unos tokens, sin los especiales si `callados`."""
        i, sitio = np.asarray(ids, np.uint32), 16*len(ids) + 64
        while True:
            sale = np.empty(sitio, np.uint8)
            n = self.lib.tk_descodifica(*_a(i), len(i), *_a(self.b), *_a(self.t), int(callados), *_a(sale))
            if n + 8 <= sitio:
                return sale[:n].tobytes().decode("utf-8", "replace")
            sitio = n + 8

    def trozos(self):
        """Una función a la que se le dan los tokens según salen y devuelve el texto nuevo: un carácter a medias espera al resto."""
        queda = b""

        def mas(tokens):
            nonlocal queda
            t, b, dice = self.donde, self.bytes, []
            for i in tokens:
                fin = t[65 + 2*i] if i < self.nt else 1 << 31
                if fin < 1 << 31:  # Los especiales no se dicen.
                    queda += b[t[64 + 2*i]:fin]
                    s = queda.decode("utf-8", "replace")
                    if not s.endswith("\ufffd"):
                        dice.append(s)
                        queda = b""
            return "".join(dice)
        return mas

    def chat(self, mensajes, **opciones):
        """Los tokens de una conversación, con la plantilla del modelo y lista para que conteste."""
        if self.plantilla is None:
            return self.reserva().chat(mensajes, **{"enable_thinking": False, **opciones})
        return (self._glimmer if self.cual == "pl_glimmer" else self._qwen35)(mensajes, opciones)

    def _escribe(self, x, j, sitio, *mas):
        """Lo que escribe la plantilla: el texto con su margen y cuánto mide, y qué falla."""
        sale, res = np.empty(6*x.size + 32*j.size + sitio, np.uint8), np.zeros(3, np.uint64)
        self.plantilla(*_a(x), *_a(j), *mas, *_a(sale), *_a(res))
        k, falla, _ = (int(v) for v in res)
        sale[k:k + MARGEN] = 0
        return sale, k, falla

    def _qwen35(self, mensajes, opciones):
        piensa = opciones.pop("enable_thinking", False)
        if opciones:
            return self.reserva().chat(mensajes, enable_thinking=piensa, **opciones)
        x, n, j = self._lee(json.dumps(mensajes, ensure_ascii=False).encode())
        if not n:
            raise ValueError("hay un número que JSON no admite")
        sale, k, falla = self._escribe(x, j, 512, 0, int(piensa is True))
        if falla == 2:
            return self.reserva().chat(mensajes, enable_thinking=piensa)
        if falla:
            raise ValueError("tiene que haber una pregunta del usuario; el mensaje de sistema, solo el primero y sin imágenes; y los papeles son "
                             "system, user, assistant y tool, con su contenido en texto")
        return self._tokens(sale, k)

    def _glimmer(self, mensajes, opciones):
        x, n, j = self._lee(json.dumps([mensajes, opciones], ensure_ascii=False).encode())
        if not n:
            raise ValueError("hay un número que JSON no admite")
        sale, k, falla = self._escribe(x, j, 2048, 1, int(j[3]) >> 32, 0, int(time.strftime("%Y%m%d")))
        if falla == 2:
            return self.reserva().chat(mensajes, **opciones)
        if falla:
            raise ValueError("el contenido tiene que ser texto; los argumentos de una herramienta, un objeto; su respuesta tiene que decir de cuál es; y "
                             "reasoning_effort es low, medium, high o xhigh")
        return self._tokens(sale, k)


def _huella(plantilla):
    return hashlib.sha256((plantilla or "").encode()).hexdigest()


def _canales(codifica):
    """Los tokens con los que Glimmer separa cada trozo de lo que escribe, 21 bits cada uno, como los pide lib/llm/api.osir. 0 si no los hay."""
    v = codifica("<|start|><|message|><|eom|>")
    return v[0] | v[1] << 21 | v[2] << 42 if len(v) == 3 else 0


class Reparto:
    """A quién va cada token de una respuesta de Glimmer, como `api_rumbo` en lib/llm/api.osir. Cada trozo es «<|start|>assistant to=self<|message|>…<|eom|>»,
    y el primero empieza ya en « to=»."""

    def __init__(self, tok):
        self.tok, self.canal, self.cabeza = tok, 0, []
        self.abre, self.pone, self.corta = (tok.canales >> 21*i & 0x1fffff for i in range(3))

    def __call__(self, tokens, fin):
        """Los tramos que van al mismo sitio: (1, lo que piensa, o 2, lo que contesta; sus tokens; si ahí acaba el trozo). Con `fin`, al menos uno."""
        sale, va = [], []
        for t in tokens:
            if t in (self.abre, self.corta, self.pone):
                if self.canal:
                    sale.append((self.canal, va, True))
                va = []
                if t == self.pone:  # Repetido sin otra cabecera, sigue donde estaba.
                    self.canal = 1 if self.tok.texto(self.cabeza).endswith("to=self") else 2
                else:
                    self.canal, self.cabeza = 0, []
            elif self.canal:
                va.append(t)
            else:
                self.cabeza.append(t)
        if va or fin:
            sale.append((self.canal or 2, va, fin))
        return sale


class DeTransformers:
    """Las mismas operaciones con un tokenizador de `transformers`."""

    def __init__(self, tok):
        self.tok, self.rust = tok, tok.backend_tokenizer
        de_glimmer = PLANTILLAS.get(_huella(getattr(tok, "chat_template", None))) == "pl_glimmer"
        self.canales = _canales(lambda x: self.rust.encode(x, add_special_tokens=False).ids) if de_glimmer else 0

    def codifica(self, texto):
        return self.rust.encode(texto).ids

    def texto(self, ids, callados=True):
        return self.rust.decode(ids, skip_special_tokens=callados)

    def trozos(self):
        from tokenizers.decoders import DecodeStream
        s = DecodeStream(skip_special_tokens=True)
        return lambda tokens: "".join(s.step(self.rust, t) or "" for t in tokens)

    def chat(self, mensajes, **opciones):
        texto = self.tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True, **opciones)
        return self.rust.encode(texto, add_special_tokens=False).ids


def de_transformers(modelo):
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(f"hace falta transformers (pip install transformers): {e}") from None
    return DeTransformers(AutoTokenizer.from_pretrained(modelo))


def abre(modelo, lib=None):
    """El tokenizador de un modelo: en OSIR si está la biblioteca y sabe hacerlo, y si no con `transformers`, y lo dice."""
    if lib and os.path.exists(lib):
        try:
            return Texto(modelo, lib)
        except (NoSabe, FileNotFoundError) as e:
            print(f"[texto] con transformers: {e}", file=sys.stderr, flush=True)
    return de_transformers(modelo)


def main(argv):
    if argv[:1] == ["--construye"]:
        print(construye(*argv[1:2]))
        return 0
    if len(argv) != 2:
        sys.exit(__doc__)
    t = abre(os.path.expanduser(argv[0]), LIB)
    ids = t.codifica(argv[1])
    print(ids, [t.texto([i], False) for i in ids])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
