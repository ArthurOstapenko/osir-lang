//! Los cambios que quitan un error o siguen un consejo. Quien los ofrece comprueba antes que el
//! programa cambiado verifica: aquí solo se escriben.
use super::texto::{Texto, declaraciones};
use crate::consejos::Consejo;
use osir_core::parser::source::{Piece, PieceKind, pieces};
use osir_verify::Diagnostic;
use std::ops::Range;

pub struct Arreglo {
    pub titulo: String,
    pub cambios: Vec<(Range<usize>, String)>,
    /// El que casi siempre se quiere.
    pub preferido: bool,
}

impl Arreglo {
    pub fn aplica(&self, texto: &str) -> String {
        let mut out = texto.to_string();
        let mut cambios: Vec<_> = self.cambios.iter().collect();
        cambios.sort_by_key(|(r, _)| std::cmp::Reverse(r.start));
        for (r, nuevo) in cambios {
            out.replace_range(r.clone(), nuevo);
        }
        out
    }
}

/// Lo primero que hay entre `antes` y `después`.
fn entre<'a>(que: &'a str, antes: &str, despues: &str) -> Option<&'a str> {
    let (_, resto) = que.split_once(antes)?;
    resto.split_once(despues).map(|(d, _)| d)
}

/// Los arreglos de un diagnóstico, que ya está en posiciones del documento.
pub fn de_error(t: &Texto, d: &Diagnostic) -> Vec<Arreglo> {
    let p = pieces(&t.texto).0;
    let Some(i) = p.iter().position(|x| x.at == d.span) else { return vec![] };
    let fin = fin_operacion(&p, i);
    // Cambia un nombre por otro en la operación que falla.
    let cambia = |viejo: &str, nuevo: &str| {
        let sitios: Vec<_> = p[i..fin].iter().filter(|x| x.text == viejo && x.kind != PieceKind::Comment).map(|x| (x.start..x.end(), nuevo.to_string())).collect();
        (!sitios.is_empty()).then(|| Arreglo { titulo: format!("Cambiar `{viejo}` por `{nuevo}`"), cambios: sitios, preferido: true })
    };
    let mut out = Vec::new();
    let nombre = entre(&d.message, "`", "`").unwrap_or_default();
    if let Some(parecido) = entre(&d.expected, "Did you mean `", "`") {
        out.extend(cambia(nombre, parecido));
    }
    if let Some(vigente) = entre(&d.expected, "Use `", "`, the current token") {
        out.extend(cambia(nombre, vigente));
    }
    if let Some(donde) = entre(&d.expected, "Add `where ", "`") {
        out.extend(con_condicion(t, &p, i, donde, true));
    }
    // «Write `f<A, B>(...)`.»: la llamada con las regiones que son.
    if let Some(llamada) = entre(&d.expected, "Write `", ">(...)`")
        && let Some((f, regiones)) = llamada.split_once('<')
        && let Some(k) = (i..fin).find(|&k| p[k].is("call") && p.get(k + 1).is_some_and(|x| x.text == f)).map(|k| k + 1)
    {
        let hasta = match p.get(k + 1) {
            Some(x) if x.is("<") => (k + 1..fin).find(|&j| p[j].is(">")),
            _ => Some(k),
        };
        out.extend(hasta.map(|h| Arreglo { titulo: format!("Escribir `{f}<{regiones}>`"), cambios: vec![(p[k].end()..p[h].end(), format!("<{regiones}>"))], preferido: true }));
    }
    if d.code == "W201" {
        let nuevo = format!("%_{}", nombre.trim_start_matches('%'));
        if p[i].text == nombre {
            out.push(Arreglo { titulo: format!("Llamarlo `{nuevo}`: no se usa a propósito"), cambios: vec![(p[i].start..p[i].end(), nuevo)], preferido: false });
            out.push(Arreglo { titulo: format!("Quitar `{nombre}`"), cambios: vec![(linea_entera(t, p[i].start..p[fin - 1].end()), String::new())], preferido: true });
        }
    }
    out
}

/// La operación que recomienda un consejo, si se puede poner tal cual en su sitio.
pub fn de_consejo(t: &Texto, c: &Consejo) -> Option<Arreglo> {
    let nueva = c.operacion.as_deref()?;
    let p = pieces(&t.texto).0;
    let i = p.iter().position(|x| x.at == c.span)?;
    match c.codigo {
        "A101" | "A102" | "A103" | "A201" => {
            let fin = fin_operacion(&p, i);
            // Un comentario de dentro se perdería.
            if p[i..fin].iter().any(|x| x.kind == PieceKind::Comment) {
                return None;
            }
            let antes = &t.linea(p[i].at.line - 1)[..p[i].at.col - 1];
            let sangria = if antes.trim().is_empty() { antes } else { "" };
            let nueva = nueva.trim_end().replace('\n', &format!("\n{sangria}"));
            Some(Arreglo { titulo: format!("{}: {}", c.codigo, c.estrategia), cambios: vec![(p[i].start..p[fin - 1].end(), nueva)], preferido: false })
        }
        "A202" => con_condicion(t, &p, i, nueva.strip_prefix("where ")?, false),
        _ => None,
    }
}

/// Añade una condición a la cabecera de la función donde está el símbolo `i`.
fn con_condicion(t: &Texto, p: &[Piece], i: usize, condicion: &str, preferido: bool) -> Option<Arreglo> {
    let d = declaraciones(p).into_iter().find(|d| d.desde <= i && i < d.hasta)?;
    let desde = (d.desde..=i).rev().find(|&k| p[k].is("fn"))?;
    let llave = (desde..d.hasta).find(|&k| p[k].is("{"))?;
    let ultimo = (desde..llave).rev().find(|&k| p[k].kind != PieceKind::Comment)?;
    let nuevo = match (desde..llave).find(|&k| p[k].is("where")) {
        Some(_) if p[ultimo].at.line == p[desde].at.line => format!(", {condicion}"),
        Some(k) => {
            // Una por línea, a la altura de la primera.
            let col = p.get(k + 1).map_or(3, |x| x.at.col);
            format!(",\n{}{condicion}", " ".repeat(col - 1))
        }
        None if p[llave].at.line == p[ultimo].at.line => format!(" where {condicion}"),
        None => format!("\nwhere {condicion}"),
    };
    let fin = p[ultimo].end();
    debug_assert!(fin <= t.texto.len());
    Some(Arreglo { titulo: format!("Añadir `{condicion}`"), cambios: vec![(fin..fin, nuevo)], preferido })
}

/// Detrás del último símbolo de la operación que empieza en `i`.
pub fn fin_operacion(p: &[Piece], i: usize) -> usize {
    let mut dentro = 0i32;
    let cierra = |k: usize| {
        let mut n = 0;
        (k..p.len()).find(|&j| {
            n += i32::from(p[j].is("(")) - i32::from(p[j].is(")"));
            n == 0
        })
    };
    let es_igual = |k: usize| p.get(k).is_some_and(|x| x.is("="));
    let mut ultimo = i;
    let mut ha_empezado = false;
    let mut k = i;
    while k < p.len() {
        let x = &p[k];
        if dentro == 0 && k > i {
            let otra = match x.kind {
                PieceKind::Value => es_igual(k + 1),
                PieceKind::Word => ha_empezado && matches!(x.text, "yield" | "return" | "hint"),
                PieceKind::Symbol if x.text == "(" => cierra(k).is_some_and(|c| es_igual(c + 1)),
                PieceKind::Symbol => x.text == "}",
                _ => false,
            };
            if otra {
                break;
            }
        }
        match x.text {
            "(" | "{" | "[" if x.kind == PieceKind::Symbol => dentro += 1,
            ")" | "}" | "]" if x.kind == PieceKind::Symbol => dentro -= 1,
            _ => {}
        }
        ha_empezado |= x.is("=");
        if x.kind != PieceKind::Comment {
            ultimo = k;
        }
        k += 1;
    }
    ultimo + 1
}

/// Si no queda nada más en esas líneas, las líneas enteras.
fn linea_entera(t: &Texto, r: Range<usize>) -> Range<usize> {
    let desde = t.texto[..r.start].rfind('\n').map_or(0, |n| n + 1);
    let hasta = t.texto[r.end..].find('\n').map_or(t.texto.len(), |n| r.end + n + 1);
    let solo = t.texto[desde..r.start].trim().is_empty() && t.texto[r.end..hasta].trim().is_empty();
    if solo { desde..hasta } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hasta_donde_llega_una_operacion() {
        let src = "fn f() -> () {\n  %a = fold<+, u64<wrap>>(0..4, init=0) |%i| {\n    yield (%i) ; x\n  }\n  ; de b\n  (%b, %c) = call g(%a)\n  %d = u64.add<wrap>(%b, 1) %e = 2:u64<wrap>\n  hint.inline()\n  return (%e)\n}";
        let p = pieces(src).0;
        let de = |n: &str| {
            let i = p.iter().position(|x| x.text == n).unwrap();
            let i = if n == "%b" { i - 1 } else { i };
            &src[p[i].start..p[fin_operacion(&p, i) - 1].end()]
        };
        assert!(de("%a").ends_with("; x\n  }"));
        assert_eq!(de("%b"), "(%b, %c) = call g(%a)");
        assert_eq!(de("%d"), "%d = u64.add<wrap>(%b, 1)");
        assert_eq!(de("%e"), "%e = 2:u64<wrap>");
        assert_eq!(de("return"), "return (%e)");
    }

    #[test]
    fn condiciones_en_la_cabecera() {
        let con = |src: &str| {
            let t = Texto::nuevo(src.into());
            let p = pieces(&t.texto).0;
            con_condicion(&t, &p, p.len() - 1, "disjoint(A, B)", true).unwrap().aplica(src)
        };
        assert_eq!(con("fn f<A, B>() -> () { }"), "fn f<A, B>() -> () where disjoint(A, B) { }");
        assert_eq!(con("fn f<A, B>() -> ()\n{ }"), "fn f<A, B>() -> ()\nwhere disjoint(A, B)\n{ }");
        assert_eq!(con("fn f() -> () where len(x) == 4 { }"), "fn f() -> () where len(x) == 4, disjoint(A, B) { }");
        assert_eq!(con("fn f() -> ()\nwhere\n  len(x) == 4 ; ya\n{ }"), "fn f() -> ()\nwhere\n  len(x) == 4,\n  disjoint(A, B) ; ya\n{ }");
    }
}
