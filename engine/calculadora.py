"""Calculadora exacta durante la generación (opcional; solo con `--calculadora`).

Cuando el modelo acaba de escribir `=` y lo que va justo antes es una expresión puramente
aritmética (`2 \\times 32 =`, `\\$465 - \\$150 =`, `\\frac{2}{3} \\times 3000 =`), se calcula
con fracciones exactas y se escribe el resultado como si lo hubiera generado el modelo; luego
el modelo sigue. No hace falta instrucción: se aprovecha cómo escribe ya las cuentas. Si la
expresión tiene variables, porcentajes o algo que no se entiende, no se toca nada.

El resultado se escribe en decimal si es exacto con hasta 6 decimales; si no, redondeado a 6.
"""

import ast
import operator
import re
from fractions import Fraction

import numpy as np

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_MAX = Fraction(10) ** 15


def _evalua(nodo):
    if isinstance(nodo, ast.Expression):
        return _evalua(nodo.body)
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)) and not isinstance(nodo.value, bool):
        return Fraction(str(nodo.value))
    if isinstance(nodo, ast.UnaryOp) and isinstance(nodo.op, (ast.USub, ast.UAdd)):
        v = _evalua(nodo.operand)
        return -v if isinstance(nodo.op, ast.USub) else v
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPS:
        a, b = _evalua(nodo.left), _evalua(nodo.right)
        if isinstance(nodo.op, ast.Div) and b == 0:
            raise ZeroDivisionError
        r = _OPS[type(nodo.op)](a, b)
        if abs(r) > _MAX:
            raise OverflowError
        return r
    raise ValueError("no es aritmética")


def _frac(s):
    """\\frac{A}{B} → ((A)/(B)), también anidadas y con \\dfrac/\\tfrac."""
    patron = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
    while True:
        n = patron.sub(r"((\1)/(\2))", s)
        if n == s:
            return s
        s = n


def normaliza(seg):
    """El tramo antes del `=` en una expresión de Python con solo números y + - * / ( )."""
    s = re.sub(r"\\text\{[^{}]*\}|\\mathrm\{[^{}]*\}", " ", seg)  # unidades
    s = _frac(s)
    for a, b in (("\\times", "*"), ("\\cdot", "*"), ("×", "*"), ("·", "*"), ("\\div", "/"), ("÷", "/"),
                 ("\\left", ""), ("\\right", ""), ("\\$", ""), ("$", ""), ("\\,", ""), ("\\ ", " "),
                 ("{", "("), ("}", ")"), ("−", "-"), ("–", "-")):
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # separador de miles
    return s


def expresion(texto):
    """La expresión aritmética que termina justo en el último `=` de `texto`, o None."""
    if not texto.rstrip(" ").endswith("="):
        return None
    antes = texto.rstrip(" ")[:-1]
    if antes.endswith(("=", "<", ">", "!")):
        return None
    linea = antes.split("\n")[-1]
    # Lo que va tras el último «=», «:» o «$$» de la línea (los pasos anteriores de la cuenta).
    for sep in ("=", ":", "$$", "\\[", "\\("):
        linea = linea.split(sep)[-1]
    s = normaliza(linea)
    m = re.search(r"[0-9.+\-*/() ]*$", s)
    e = m.group(0).strip()
    # Paréntesis de apertura sueltos al principio (de un texto que los abrió antes).
    while e.count("(") > e.count(")") and e.startswith("("):
        e = e[1:].strip()
    if e.count("(") != e.count(")"):
        return None
    if len(re.findall(r"\d+(?:\.\d+)?", e)) < 2 or not re.search(r"\d\s*\)*\s*[+\-*/]\s*\(*\s*-?\.?\d", e):
        return None
    # El tramo tiene que ser todo el final de la línea normalizada: si delante hay una letra
    # pegada (una variable como x2), no es una cuenta cerrada.
    resto = s[:len(s) - len(m.group(0))].rstrip()
    if resto and (resto[-1].isalnum() or resto[-1] in "_%^"):
        return None
    return e


def formatea(v):
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1:
        txt = f"{float(v):.6f}".rstrip("0").rstrip(".")
        if Fraction(txt) == v:
            return txt
    return f"{float(v):.6f}".rstrip("0").rstrip(".")


def calcula(texto):
    """El texto que hay que añadir tras el `=` final de `texto` (con su espacio), o None."""
    e = expresion(texto)
    if e is None:
        return None
    try:
        v = _evalua(ast.parse(e, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return ("" if texto.endswith(" ") else " ") + formatea(v)


class Calculadora:
    """Lleva la cuenta de lo insertado; `tras(texto)` se llama tras cada token generado."""

    def __init__(self):
        self.usos = 0
        self.correcciones = []  # (expresión, resultado) de cada uso

    def tras(self, texto):
        r = calcula(texto)
        if r is not None:
            self.usos += 1
            self.correcciones.append((expresion(texto), r.strip()))
        return r


def genera(m, tok, ids, maximo, eos, calc=None):
    """Prefill de `ids` y generación voraz. Con `calc`, tras cada token que deja un `=` al
    final se escribe el resultado exacto (sus tokens se pasan por el modelo como si los
    hubiera generado). Devuelve (tokens generados, logits del último paso)."""
    for t in ids:
        lg = m.paso(t)
    gen = []
    while len(gen) < maximo:
        sig = int(np.argmax(lg))
        if sig in eos:
            break
        gen.append(sig)
        lg = m.paso(sig)
        if calc is not None and "=" in tok.decode([sig]):
            extra = calc.tras(tok.decode(gen, skip_special_tokens=True))
            if extra:
                for t in tok.encode(extra, add_special_tokens=False):
                    if len(gen) >= maximo:
                        break
                    gen.append(t)
                    lg = m.paso(t)
    return gen, lg
