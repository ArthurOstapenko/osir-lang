"""Copiar lo que ya se ha escrito: si los últimos tokens de una respuesta ya habían salido seguidos, propone los que vinieron detrás.

Va junto a un borrador con red (DFlash): cuando hay algo que copiar propone muchos más tokens de golpe, y cuando no, propone la red.
Se mira en la propia conversación, que sirve para devolver un texto del prompt con cambios, y en las respuestas ya acabadas, que sirve
para lo que se pide más de una vez. Lo que se genera no cambia: cada token lo sigue decidiendo el modelo (especula.py).

Solo copia tras `IGUALES` tokens iguales, y no propone más de los que ya han coincidido. Con menos copia más a menudo, pero se equivoca, y
quita el sitio a la red. En el servidor, sirve.py --repetidas, apagado si no se pide. Medidas: engine/bench/copia_repetidas.py.

Candidata a eliminar: en la L4 solo gana si se repite la respuesta. Qué quitar y cuándo decidirlo, en docs/38, «Candidatas a eliminar».
"""
from collections import OrderedDict

import numpy as np

IGUALES = 12  # Cuántos tokens tienen que coincidir para empezar a copiar.
HASTA = 15  # Cuántos se proponen de una vez.
GUARDA = 1 << 20  # Cuántos tokens de respuestas acabadas se recuerdan: 12 bytes cada uno, y otros tantos de tabla.
FIN = 0xFFFFFFFF  # Donde acaba un texto.
M, K, B64 = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93, 2**64 - 1  # La clave de un grupo es un polinomio en M: la siguiente sale de la anterior.


class Visto:
    """Textos de tokens y dónde acaba cada grupo de `iguales` seguidos. Caben `cabe` tokens; cuando no quedan, se pisan los más antiguos.

    La tabla solo dice dónde mirar: lo que hay allí se compara, así que ni un choque ni un texto ya pisado dan un sitio falso."""

    def __init__(self, cabe, iguales=IGUALES):
        self.iguales, self.v, self.n = iguales, np.full(cabe, FIN, np.uint32), 0
        bits = max(8, (2*cabe - 1).bit_length())
        self.donde, self.baja = np.zeros(1 << bits, np.int64), 64 - bits

    def sigue(self, tokens):
        """El texto de ahora crece, con muchos tokens de golpe, que no se juntan con los de antes."""
        n, i, t = self.n, self.iguales, np.asarray(tokens, np.uint64)
        if n + len(t) > len(self.v):
            raise ValueError(f"no caben {n + len(t)} tokens en {len(self.v)}")
        self.v[n:n + len(t)], self.n = t, n + len(t)
        if len(t) < i:
            return
        with np.errstate(over="ignore"):
            h = np.zeros(len(t) - i + 1, np.uint64)
            for j in range(i):
                h = h*np.uint64(M) + t[j:len(t) - i + 1 + j]
            self.donde[h*np.uint64(K) >> np.uint64(self.baja)] = np.arange(n + i, self.n + 1)

    def pon(self, token, clave):
        """Lo mismo con uno solo. `clave`: la de los últimos con él, o None si no hay bastantes."""
        self.v[self.n] = token
        self.n += 1
        if clave is not None:
            self.donde[(clave*K & B64) >> self.baja] = self.n

    def entra(self, tokens):
        """Otro texto, entero. Da dónde empieza, o None si no cabe."""
        m = len(tokens) + 1
        if m > len(self.v):
            return None
        if self.n + m > len(self.v):
            self.v[self.n:], self.n = FIN, 0
        ini = self.n
        self.sigue(tokens)
        self.v[self.n], self.n = FIN, self.n + 1
        return ini

    def busca(self, ultimos, clave):
        """Dónde sigue lo que viene detrás de `ultimos`, que son `iguales` tokens, o None."""
        p = int(self.donde[(clave*K & B64) >> self.baja])
        return p if p >= self.iguales and self.v[p - self.iguales:p].tolist() == ultimos else None

    def lee(self, p, n):
        """Hasta `n` tokens desde `p`, sin pasar del final de su texto."""
        t = self.v[p:p + n].tolist()
        return t[:t.index(FIN)] if FIN in t else t


class Conversacion:
    """Lo que se puede copiar en una respuesta. `observa` recibe cada token que se escribe; `propone`, lo que vendría detrás del último."""

    def __init__(self, todas, ids, limite):
        self.todas, self.ids, i = todas, np.asarray(ids, np.uint32), todas.iguales
        self.suyo = Visto(len(ids) + limite + 1, i)
        self.suyo.sigue(self.ids)
        self.clave, self.ultimos, self.quita = 0, self.ids[-i:].tolist(), pow(M, i, 2**64)
        for t in self.ultimos:
            self.clave = (self.clave*M + t) & B64
        ini = todas.empieza(self.ids)
        self.de = None if ini is None else (todas.visto, ini)  # De dónde se copia, y qué token toca.
        self.van = todas.hasta  # Cuántos seguidos han coincidido: no se proponen más que esos.

    def observa(self, tokens):
        i, tokens = self.todas.iguales, list(tokens)
        if self.de and tokens:
            visto, p = self.de
            self.de = (visto, p + len(tokens)) if visto.v[p:p + len(tokens)].tolist() == tokens else None
            self.van += len(tokens)
        for j, t in enumerate(tokens):
            self.ultimos.append(t)
            sale = self.ultimos.pop(0) if len(self.ultimos) > i else 0
            self.clave = (self.clave*M + t - sale*self.quita) & B64
            hay = len(self.ultimos) == i
            if hay and not self.de and j == len(tokens) - 1:  # Se busca antes de apuntarlo: si no, se encontraría a sí mismo.
                for visto in (self.todas.visto, self.suyo):
                    if (p := visto.busca(self.ultimos, self.clave)) is not None:
                        self.de, self.van = (visto, p), i
                        break
            self.suyo.pon(t, self.clave if hay else None)

    def propone(self, n):
        return self.de[0].lee(self.de[1], min(n, self.van) if self.todas.crece else n) if self.de and n > 0 else []


class Repetidas:
    """Lo que recuerda un servidor de todas las respuestas que ha acabado: hasta `guarda` tokens, o nada con 0. No es de varios hilos."""

    PROMPTS = 1 << 14  # De cuántas preguntas se recuerda dónde empieza su respuesta.

    def __init__(self, guarda=GUARDA, hasta=HASTA, iguales=IGUALES, crece=True):  # Sin `crece`, propone siempre `hasta`.
        if guarda < 0 or hasta < 1 or iguales < 1:
            raise ValueError("hacen falta 0 tokens guardados o más, y al menos 1 propuesto y 1 igual")
        self.crece = crece
        self.hasta, self.iguales, self.visto, self.prompts = hasta, iguales, Visto(guarda, iguales), OrderedDict()

    def abre(self, ids, limite):
        return Conversacion(self, ids, limite)

    def empieza(self, ids):
        """Dónde empieza la respuesta a ese mismo prompt, si se contestó antes: así se copia desde el primer token."""
        return self.prompts.get(hash(ids.tobytes()))

    def acaba(self, c, salida):
        """Recuerda una respuesta. Si a la misma pregunta se contestó lo mismo, no ocupa más."""
        clave, salida = hash(c.ids.tobytes()), np.asarray(salida, np.uint32)
        p = self.prompts.pop(clave, None)
        if p is None or not np.array_equal(self.visto.v[p:p + len(salida)], salida):
            p = self.visto.entra(salida)
        if p is not None:
            self.prompts[clave] = p
            if len(self.prompts) > self.PROMPTS:
                self.prompts.popitem(last=False)
