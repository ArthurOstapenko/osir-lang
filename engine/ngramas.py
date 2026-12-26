"""Borrador sin red: propone los tokens que suelen seguir a los últimos, según una tabla sacada de textos.

    python3 engine/ngramas.py --modelo ~/modelos/qwen35-08b-osir --salida tabla.npz respuestas.jsonl notas.md
    python3 engine/ngramas.py --modelo ~/modelos/qwen35-08b-osir --tabla tabla.npz --prueba otras.jsonl
    python3 engine/ngramas.py --modelo ~/modelos/qwen35-08b-osir --salida java.npz ~/proyecto/src --ext .java --frases engine/frases/java.txt
    python3 engine/ngramas.py --modelo ~/modelos/qwen35-08b-osir --codifica 'public static void main==>(String[] args) {'
    python3 engine/ngramas.py --modelo ~/modelos/qwen35-08b-osir --tabla java.npz --sigue 'public static void main'

La tabla guarda, para cada grupo de 1 a `orden` tokens que se repite en los textos, el que más veces lo sigue y con qué
frecuencia. `NGramas` mira primero el propio texto, como `Copia`, y luego la tabla, y deja de proponer cuando ya no espera
acertar: un rechazo obliga a repetir los tokens aceptados. Los mejores textos son respuestas del mismo modelo. Lo que se
genera no cambia: cada token lo sigue decidiendo el modelo (especula.py).

También se pueden meter frases a mano, una por línea, con `==>` donde la tabla tiene que empezar a proponer; los espacios cuentan
y `\\n` es un salto de línea. `--codifica` enseña cómo las parte en tokens el modelo. En el servidor, sirve.py --ngramas CARPETA, apagado si no se pide. Una tabla solo vale para el tokenizador con el que se hizo.
Con `PorLenguaje` hay una tabla por tema: la elige la petición o la marca del bloque de código (```java).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from especula import Copia

FORMATO = "OSIR-NGRAMAS/1"
MEZCLA = np.uint64(0x9E3779B97F4A7C15)
CORTE = "==>"
A_MANO = 255  # La frecuencia de las frases puestas a mano. Las de los textos no pasan de 254: `construye` nunca da por seguro un grupo.


def _claves(v, n):
    """Un número por cada grupo de n tokens seguidos de `v`: el del grupo que acaba en v[n-1], v[n], …"""
    h = np.full(len(v)-n+1, n*0xD6E8FEB86659FD93 & 2**64-1, np.uint64)  # de cada largo, una serie distinta
    with np.errstate(over="ignore"):
        for j in range(n):
            h = (h ^ v[j:len(v)-n+1+j].astype(np.uint64)) * MEZCLA
            h ^= h >> np.uint64(29)
    return h


def construye(textos, orden=5, minimo=2, seguro=0.3):
    """{claves, sigue, frecuencia} de unas listas de tokens. Solo quedan los grupos vistos `minimo` veces o más y con un
    siguiente que sale en `seguro` de ellas."""
    partes = []
    for n in range(1, orden+1):
        k = [np.stack((_claves(t, n)[:-1], t[n:].astype(np.uint64)), 1) for t in map(np.asarray, textos) if len(t) > n]
        if not k:
            break
        k = np.concatenate(k)
        k = k[np.lexsort((k[:, 1], k[:, 0]))]
        ini = np.flatnonzero(np.r_[True, (k[1:] != k[:-1]).any(1)])  # donde empieza cada pareja (grupo, siguiente)
        pareja, veces = k[ini], np.diff(np.r_[ini, len(k)])
        g = np.flatnonzero(np.r_[True, pareja[1:, 0] != pareja[:-1, 0]])
        total = np.add.reduceat(veces, g)
        de = np.repeat(np.arange(len(g)), np.diff(np.r_[g, len(pareja)]))
        mejor = np.lexsort((-veces, de))[g]  # la más vista de cada grupo; en un empate, el token menor
        f = veces[mejor]/(total+1.5)  # visto pocas veces, vale menos: 2 de 2 cuenta como el 57 %
        vale = (total >= minimo) & (f >= seguro)
        partes.append((pareja[mejor, 0][vale], pareja[mejor, 1][vale].astype(np.int32), np.minimum(np.floor(f[vale]*255), A_MANO-1).astype(np.uint8)))
    if not partes:
        raise ValueError("no hay textos")
    claves, sigue, frecuencia = (np.concatenate(x) for x in zip(*partes))
    o = np.argsort(claves, kind="stable")
    return dict(claves=claves[o], sigue=sigue[o], frecuencia=frecuencia[o], orden=np.int64(orden))


def huella_de(vocabulario):
    """De qué tokenizador es una tabla."""
    return hashlib.sha256(Path(vocabulario).read_bytes()).hexdigest()


def abre(fichero, huella=None):
    """La tabla guardada. ValueError si se hizo con otro tokenizador: los números de sus tokens serían otros."""
    with np.load(fichero, allow_pickle=False) as z:
        if str(z["formato"]) != FORMATO:
            raise ValueError("no es una tabla de n-gramas")
        if huella and "tokenizador" in z and str(z["tokenizador"]) != huella:
            raise ValueError(f"{fichero} se hizo con otro tokenizador: hay que volver a generarla con el de este modelo")
        return {n: z[n] for n in ("claves", "sigue", "frecuencia", "orden")}


def vacia(orden=5):
    return dict(claves=np.empty(0, np.uint64), sigue=np.empty(0, np.int32), frecuencia=np.empty(0, np.uint8), orden=np.int64(orden))


def codifica(frase, tok):
    """[(tokens, desde)] de una frase con `==>`: al empezar una línea y con un espacio delante, que para el tokenizador son distintos.
    `tokens[desde:]` es lo que se propone cuando ya está escrito lo de antes."""
    frase = re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t", "\\": "\\"}.get(m[1], m[0]), frase)
    antes, corte, despues = frase.partition(CORTE)
    if not corte or not antes.strip() or not despues:
        raise ValueError(f"falta {CORTE} entre lo que ya está escrito y lo que sigue: {frase!r}")
    r = []
    for delante in ("", " ") if not antes[0].isspace() else ("",):
        e = tok.encode(delante+antes+despues, add_special_tokens=False)
        # Si el corte cae dentro de un token, se propone el token entero.
        desde = next(i for i, (_, fin) in enumerate(e.offsets) if fin > len(delante+antes))
        if not desde:
            raise ValueError(f"hace falta al menos un token entero antes de {CORTE}: {frase!r}")
        r.append((list(e.ids), desde))
    return r


def lee_frases(fichero):
    """Las líneas de un fichero de frases, sin las vacías ni las que empiezan por `##`."""
    return [x for x in Path(fichero).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("##")]


def mete(tabla, frases):
    """La tabla con lo que da `codifica`. Cada token se busca por todos los de la frase que tiene delante, hasta `orden`, y manda sobre los
    textos, aunque ellos conozcan un grupo más largo."""
    orden, nuevas = int(tabla["orden"]), {}
    for t, desde in frases:
        for i in range(desde, len(t)):
            n = min(i, orden)
            h = int(_claves(np.array(t[i-n:i]), n)[0])
            if nuevas.setdefault(h, t[i]) != t[i]:
                raise ValueError(f"dos frases siguen de forma distinta a los mismos {n} tokens: {t[i-n:i]}")
    k = np.fromiter(nuevas, np.uint64, len(nuevas))
    queda = ~np.isin(tabla["claves"], k)
    claves = np.r_[tabla["claves"][queda], k]
    o = np.argsort(claves, kind="stable")
    return dict(claves=claves[o], sigue=np.r_[tabla["sigue"][queda], np.array(list(nuevas.values()), np.int32)][o],
                frecuencia=np.r_[tabla["frecuencia"][queda], np.full(len(k), A_MANO, np.uint8)][o], orden=np.int64(orden))


class NGramas(Copia):
    """`tabla`: lo que da `construye` o el fichero guardado; None deja solo el propio texto. Propone mientras espera acertar
    con probabilidad `seguro` o más, contando desde el principio de la propuesta."""

    def __init__(self, tabla=None, k=6, seguro=0.4, largo=8):
        super().__init__(k, largo)
        if isinstance(tabla, (str, Path)):
            tabla = abre(tabla)
        self.tabla, self.seguro, self.orden = tabla, seguro, int(tabla["orden"]) if tabla else 0
        # Cuánto acierta una coincidencia de n tokens en el propio texto. Empieza en lo normal y se corrige con lo que va pasando.
        self.normal = np.array([[0, 1]]+[[3*p, 3] for p in (.2, .35, .5, .65, .75, .8, .85, .9)][:largo], float)
        self.reinicia()

    def reinicia(self):
        super().reinicia()
        self.sitios, self.cuenta, self.probado = {}, self.normal.copy(), []

    def observa(self, tokens, ocultos=None):
        # Lo que se propuso para estos sitios, contra lo que ha salido.
        fin = len(self.t)+len(tokens)
        for n, i, x in self.probado:
            if i < fin:
                self.cuenta[n] += tokens[i-len(self.t)] == x, 1
        # El primer rechazo se sabe en la vuelta siguiente, cuando llega el token bueno. Los de detrás no cuentan.
        self.probado = [z for z in self.probado if z[1] == fin]
        for t in tokens:
            self.t.append(int(t))
            for n in range(1, min(self.largo, len(self.t)-1)+1):
                self.sitios[tuple(self.t[-n-1:-1])] = len(self.t)-1  # dónde está lo que siguió la última vez a ese grupo

    def _siguiente(self, t):
        """(token, probabilidad, tokens que coinciden en el propio texto o 0) de lo que puede seguir a `t`."""
        x, p, de = None, 0., 0
        for n in range(min(self.largo, len(t)), 0, -1):
            i = self.sitios.get(tuple(t[-n:]))
            if i is not None:
                a, b = self.cuenta[n]
                x, p, de = self.t[i], a/b, n
                break
        y, f = self._en_tablas(t)
        if y is not None and y == x:
            p = 1-(1-p)*(1-f)  # los dos dicen lo mismo
        elif f > p:
            x, p, de = y, f, 0
        return x, p, de

    def _en_tablas(self, t):
        """(token, frecuencia) según la tabla en uso: una frase puesta a mano o, si no, el grupo más largo. Si son varias tablas, la más segura."""
        tablas = self.tabla if isinstance(self.tabla, tuple) else () if self.tabla is None else (self.tabla,)
        y, f, ya = None, 0., []
        for n in range(min(self.orden, len(t)), 0, -1):
            if not tablas:
                break
            h = _claves(np.array(t[-n:]), n)[0]
            for tabla in tablas:
                i = int(np.searchsorted(tabla["claves"], h))
                if i < len(tabla["claves"]) and tabla["claves"][i] == h:
                    g = int(tabla["frecuencia"][i])
                    if g == A_MANO:
                        return int(tabla["sigue"][i]), .98
                    if g/255 > f and not any(z is tabla for z in ya):
                        y, f = int(tabla["sigue"][i]), g/255
                    ya.append(tabla)
        return y, f

    def propone(self, ancla, k, muestreo=None):
        t, sigue, junta = [*self.t[-max(self.largo, self.orden):], int(ancla)], [], 1.
        while len(sigue) < k:
            x, p, de = self._siguiente(t)
            junta *= p
            if x is None or junta < self.seguro:
                break
            if de:
                self.probado.append((de, len(self.t)+1+len(sigue), x))
            sigue.append(x)
            t.append(x)
        return sigue, [(np.array([x]), np.ones(1)) for x in sigue] if muestreo and muestreo.t else None


class PorLenguaje(NGramas):
    """`tablas`: {tema: tabla}, por ejemplo {"java": …, "soporte": …}. Con `tema` (lo que dice la petición: uno o una lista) usa la
    suya desde el primer token; si son varios, propone la tabla más segura en cada sitio. Un bloque de código cambia a la tabla de su marca (```java) mientras está abierto, si la hay; sin tema ni marca, no usa ninguna."""

    def __init__(self, tablas, tok, k=6, seguro=0.4, largo=8, tema=None):
        ids = tok if callable(tok) else lambda x: tok.encode(x, add_special_tokens=False).ids
        self.valla, self.tablas, self.fuera = ids("```"), {}, ()
        if len(self.valla) != 1:
            raise ValueError("con este tokenizador, ``` no es un solo token")
        temas = [tema] if isinstance(tema, str) else list(tema or ())
        if faltan := [x for x in temas if x not in tablas]:
            raise ValueError(f"no hay tabla de {', '.join(faltan)}; las hay de {', '.join(sorted(tablas))}")
        for marca, t in tablas.items():
            x = ids(f"```{marca}\n")
            self.tablas[tuple(x[1:-1])] = t = NGramas(t).tabla
            self.fuera += (t,)*(marca in temas)
        super().__init__(None, k, seguro, largo)
        self.orden = max([int(t["orden"]) for t in self.tablas.values()], default=0)

    def reinicia(self):
        super().reinicia()
        self.bloque, self.tabla = None, self.fuera

    def observa(self, tokens, ocultos=None):
        super().observa(tokens, ocultos)
        for t in tokens:
            if t == self.valla[0]:
                self.bloque, self.tabla = [] if self.bloque is None else None, self.fuera  # abre o cierra
            elif self.bloque is not None and len(self.bloque) < 8:
                self.bloque.append(int(t))
                self.tabla = self.tablas.get(tuple(self.bloque), self.tabla)


class Temas:
    """Las tablas de una carpeta para el servidor, una por tema: java.npz, sql.npz… `codifica` da los tokens de un texto."""

    def __init__(self, carpeta, vocabulario, codifica, k=7, seguro=0.4):
        ficheros = sorted(Path(carpeta).expanduser().glob("*.npz"))
        if not ficheros:
            raise ValueError(f"no hay tablas .npz en {carpeta}: se hacen con engine/ngramas.py --salida")
        huella = huella_de(vocabulario)
        self.tablas = {f.stem.lower(): abre(f, huella) for f in ficheros}
        self.tope = max((int(t["sigue"].max()) for t in self.tablas.values() if len(t["sigue"])), default=0)  # El mayor token que pueden proponer.
        sobran = len(codifica(""))  # El token de inicio, si el tokenizador lo pone.
        self.codifica, self.k, self.seguro = lambda x: codifica(x)[sobran:], k, seguro
        self.borrador([])  # Que falle ahora si con este tokenizador no se puede.

    def borrador(self, ids, tema=None):
        """El de una conversación que empieza por `ids`. De los temas de los que no hay tabla no dice nada: la respuesta es la misma."""
        temas = [x.strip().lower() for x in (tema.split(",") if isinstance(tema, str) else tema or ())]
        b = PorLenguaje(self.tablas, self.codifica, self.k, self.seguro, tema=[x for x in dict.fromkeys(temas) if x in self.tablas])
        b.observa(ids)
        return b


def simula(borrador, prompt, texto, k=None):
    """[(propuestos, aceptados)] de cada pasada si el modelo escribiera `texto`, sin ejecutarlo."""
    k, r, i = k or borrador.k, [], 0
    borrador.reinicia()
    borrador.observa(list(prompt), None)
    while i < len(texto)-1:
        prop = borrador.propone(texto[i], min(k, len(texto)-i-2))[0]
        n = next((j for j, x in enumerate(prop) if x != texto[i+1+j]), len(prop))
        borrador.observa(texto[i:i+n+1], None)
        i += n+1
        r.append((len(prop), n))
    return r


def ganancia(pasadas, coste, repite):
    """Cuántas veces más deprisa que token a token. `coste[t]`: una pasada de t tokens; `repite[t]`: volver atrás y releer t."""
    tokens = sum(n+1 for _, n in pasadas)
    return tokens*coste[1]/sum(coste[p+1]+(repite[n+1] if n < p else 0) for p, n in pasadas)


def busca(ruta, ext):
    """Los ficheros de una carpeta con esa extensión, sin los que no son del proyecto ni los generados enormes."""
    return sorted(p for p in Path(ruta).expanduser().rglob(f"*{ext}")
                  if not {"node_modules", ".git", "target", "site-packages"} & set(p.parts) and p.is_file() and p.stat().st_size < 100_000)


def lee_textos(ficheros, tok, campo="texto", ext=""):
    """Una lista de tokens por fila de los .jsonl, y una por cada fichero de otra clase. De las carpetas, los ficheros que acaban en `ext`."""
    r = []
    for f in (y for x in map(Path, ficheros) for y in (busca(x, ext) if x.is_dir() else [x])):
        s = f.read_text(encoding="utf-8", errors="ignore")
        r += [json.loads(x)[campo] for x in s.splitlines() if x.strip()] if f.suffix == ".jsonl" else [s]
    return [np.array(t.ids, np.int64) for t in tok.encode_batch(r, add_special_tokens=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ficheros", nargs="*")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida")
    ap.add_argument("--tabla")
    ap.add_argument("--prueba", nargs="+", default=[])
    ap.add_argument("--orden", type=int, default=5)
    ap.add_argument("--minimo", type=int, default=2, help="veces que tiene que salir un grupo para guardarlo")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seguro", type=float, default=.4)
    ap.add_argument("--ext", default="", help="de las carpetas, los ficheros que acaban así: .java")
    ap.add_argument("--frases", help="fichero con frases puestas a mano, una por línea")
    ap.add_argument("--codifica", nargs="+", default=[], metavar="FRASE", help="enseña los tokens de unas frases y no guarda nada")
    ap.add_argument("--sigue", metavar="TEXTO", help="lo que propone la tabla detrás de un texto")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    vocabulario = Path(a.modelo).expanduser()/"tokenizer.json"
    tok, huella = Tokenizer.from_file(str(vocabulario)), huella_de(vocabulario)
    for f in a.codifica:
        for (t, desde), donde in zip(codifica(f, tok), ("al empezar una línea", "con un espacio delante")):
            trozos = [f"{tok.decode([x], skip_special_tokens=False)!r}={x}" for x in t]
            print(f"{donde}:\n  ya escrito: {' '.join(trozos[:desde])}\n  propone:    {' '.join(trozos[desde:])}")
    try:
        tabla = a.tabla and abre(a.tabla, huella)
    except ValueError as e:
        ap.error(str(e))
    if a.ficheros or a.frases:
        if a.ficheros:
            tabla = construye(lee_textos(a.ficheros, tok, ext=a.ext), a.orden, a.minimo)
        if a.frases:
            tabla = mete(tabla or vacia(a.orden), [x for f in lee_frases(a.frases) for x in codifica(f, tok)])
        print(f"{len(tabla['claves'])} grupos, {sum(tabla[k].nbytes for k in ('claves', 'sigue', 'frecuencia'))/1e6:.1f} MB")
        if a.salida:
            origen = json.dumps(dict(ficheros=a.ficheros, ext=a.ext, frases=a.frases), ensure_ascii=False)
            np.savez_compressed(a.salida, formato=FORMATO, tokenizador=huella, origen=origen, **tabla)
    if a.sigue:
        b, t = NGramas(tabla, a.k, a.seguro), tok.encode(a.sigue, add_special_tokens=False).ids
        b.observa(t[:-1])
        print(repr(tok.decode(b.propone(t[-1], a.k)[0], skip_special_tokens=False)))
    if a.prueba:
        textos = lee_textos(a.prueba, tok)
        for nombre, b in (("copia", Copia(a.k)), ("propio texto", NGramas(None, a.k, a.seguro)), ("con la tabla", NGramas(tabla, a.k, a.seguro))):
            r = [x for t in textos for x in simula(b, (), t.tolist())]
            p, n = np.sum(r, 0)
            print(f"{nombre}: {1+n/len(r):.2f} tokens por pasada, {100*n/max(p, 1):.0f} % de lo propuesto acierta, {100*np.mean([y < x for x, y in r]):.0f} % de pasadas con rechazo")


if __name__ == "__main__":
    main()
