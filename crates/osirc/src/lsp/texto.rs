//! Un documento abierto: dónde está cada cosa para el editor (línea y carácter UTF-16, desde cero)
//! y para el compilador (línea y byte, desde uno), y qué declara.
use crate::observa::json::{J, obj};
use osir_core::Span;
use osir_core::parser::source::{DECLARATIONS, Piece, PieceKind};
use std::collections::HashMap;
use std::ops::Range;

pub struct Texto {
    pub texto: String,
    /// Dónde empieza cada línea.
    lineas: Vec<usize>,
}

impl Texto {
    pub fn nuevo(texto: String) -> Self {
        let lineas = std::iter::once(0).chain(texto.match_indices('\n').map(|(i, _)| i + 1)).collect();
        Self { texto, lineas }
    }

    pub fn linea(&self, n: usize) -> &str {
        let Some(&desde) = self.lineas.get(n) else { return "" };
        let hasta = self.lineas.get(n + 1).map_or(self.texto.len(), |h| h - 1);
        &self.texto[desde..hasta]
    }

    /// El byte de una posición del editor. Pasado el final de la línea, su final.
    pub fn byte(&self, linea: usize, caracter: usize) -> usize {
        let Some(&desde) = self.lineas.get(linea) else { return self.texto.len() };
        let (mut unidades, texto) = (0, self.linea(linea));
        for (i, c) in texto.char_indices() {
            if unidades >= caracter {
                return desde + i;
            }
            unidades += c.len_utf16();
        }
        desde + texto.len()
    }

    /// El byte de una posición del compilador.
    pub fn sitio(&self, s: Span) -> usize {
        let Some(&desde) = self.lineas.get(s.line.wrapping_sub(1)) else { return self.texto.len() };
        let mut b = (desde + s.col.saturating_sub(1)).min(self.texto.len());
        while !self.texto.is_char_boundary(b) {
            b -= 1;
        }
        b
    }

    /// La posición del compilador de un byte.
    pub fn span(&self, byte: usize) -> Span {
        let line = self.lineas.partition_point(|&l| l <= byte);
        Span { line, col: byte - self.lineas[line - 1] + 1 }
    }

    fn posicion(&self, byte: usize) -> J {
        let s = self.span(byte);
        let antes = &self.texto[self.lineas[s.line - 1]..byte];
        obj! {"line": s.line - 1, "character": antes.encode_utf16().count()}
    }

    pub fn rango(&self, r: Range<usize>) -> J {
        obj! {"start": self.posicion(r.start), "end": self.posicion(r.end)}
    }

    /// `{"line": …, "character": …}` del editor.
    pub fn donde(&self, j: &J) -> Option<usize> {
        Some(self.byte(j.num("line")? as usize, j.num("character")? as usize))
    }

    pub fn bytes(&self, j: &J) -> Option<Range<usize>> {
        let (a, b) = (self.donde(j.get("start")?)?, self.donde(j.get("end")?)?);
        Some(a.min(b)..a.max(b))
    }

    /// Un cambio de `didChange`: un trozo, o el documento entero.
    pub fn cambia(&mut self, cambio: &J) {
        let Some(nuevo) = cambio.txt("text") else { return };
        let texto = match cambio.get("range").and_then(|r| self.bytes(r)) {
            Some(r) => {
                let mut t = std::mem::take(&mut self.texto);
                t.replace_range(r, nuevo);
                t
            }
            None => nuevo.to_string(),
        };
        *self = Self::nuevo(texto);
    }
}

/// Una declaración del módulo, como posiciones en la lista de símbolos.
#[derive(Clone, Debug)]
pub struct Decl {
    pub clase: &'static str,
    /// El símbolo con su nombre. `optimize` no da ninguno.
    pub nombre: Option<usize>,
    pub desde: usize,
    /// Detrás de su último símbolo, sin los comentarios que sean de la siguiente.
    pub hasta: usize,
}

/// Las declaraciones de primer nivel. Con las llaves sin cerrar vuelve a empezar en la primera que
/// esté al principio de una línea.
pub fn declaraciones(p: &[Piece]) -> Vec<Decl> {
    let mut out: Vec<Decl> = Vec::new();
    let mut dentro = 0i32;
    let mut linea = 0;
    for (i, x) in p.iter().enumerate() {
        let empieza = std::mem::replace(&mut linea, x.at.line) < x.at.line;
        match x.kind {
            PieceKind::Comment => continue,
            PieceKind::Symbol if x.text == "{" => dentro += 1,
            PieceKind::Symbol if x.text == "}" => dentro = (dentro - 1).max(0),
            PieceKind::Word if empieza => {
                // Dentro de una plantilla también hay una función al principio de la línea.
                let plantilla = dentro == 1 && out.last().is_some_and(|d| d.clase == "template");
                if let Some(clase) = DECLARATIONS.iter().find(|d| **d == x.text)
                    && (dentro == 0 || x.at.col == 1 && !plantilla)
                    && p.get(i + 1).is_some_and(|s| matches!(s.kind, PieceKind::Word | PieceKind::Text))
                {
                    dentro = 0;
                    let desde = if *clase == "foreign" { i + 2 } else { i };
                    let nombre = (*clase != "optimize").then_some(desde + 1).filter(|&n| p.get(n).is_some_and(|x| x.kind == PieceKind::Word));
                    out.push(Decl { clase, nombre, desde: i, hasta: i + 1 });
                    continue;
                }
            }
            _ => {}
        }
        if let Some(d) = out.last_mut() {
            d.hasta = i + 1;
        }
    }
    out
}

/// El comentario que hay justo encima de una declaración, sin los `;`.
pub fn comentario(p: &[Piece], d: &Decl) -> String {
    let mut linea = p[d.desde].at.line;
    let mut out = Vec::new();
    for x in p[..d.desde].iter().rev() {
        if x.kind != PieceKind::Comment || x.at.line + 1 != linea || x.at.col != 1 {
            break;
        }
        linea = x.at.line;
        out.push(x.text.trim_start_matches(';').trim());
    }
    out.reverse();
    out.join("\n")
}

/// Un nombre `%valor` escrito en un sitio, y la operación o la cabecera que lo pone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Origen {
    /// El símbolo donde se le da nombre.
    pub nombre: usize,
    /// El primer símbolo de esa operación, o el de la función si es un parámetro.
    pub operacion: usize,
    /// Es de un bucle o de una función, y vale dentro de sus llaves.
    pub interior: bool,
}

/// De dónde sale cada `%valor`. Es una lectura del texto: vale también con errores.
pub fn origenes(p: &[Piece]) -> Vec<Option<Origen>> {
    let mut out = vec![None; p.len()];
    for d in declaraciones(p) {
        if matches!(d.clase, "fn" | "template" | "quantities") {
            de_funcion(p, d.desde..d.hasta, &mut out);
        }
    }
    out
}

/// Los nombres que se dan en cada par de llaves, y cuál lo contiene.
struct Ambitos<'a> {
    todos: Vec<(usize, HashMap<&'a str, Origen>)>,
    actual: usize,
}

impl<'a> Ambitos<'a> {
    fn da(&mut self, nombre: &'a str, o: Origen) -> Option<Origen> {
        self.todos[self.actual].1.insert(nombre, o);
        Some(o)
    }

    fn busca(&self, mut desde: usize, nombre: &str) -> Option<Origen> {
        loop {
            let (fuera, aqui) = &self.todos[desde];
            match aqui.get(nombre) {
                None if desde != *fuera => desde = *fuera,
                o => return o.copied(),
            }
        }
    }
}

fn de_funcion(p: &[Piece], r: Range<usize>, out: &mut [Option<Origen>]) {
    let siguiente = |i: usize| (i..r.end).find(|&k| p[k].kind != PieceKind::Comment);
    let mut ambitos = Ambitos { todos: vec![(0, HashMap::new())], actual: 0 };
    // Por cada llave abierta, cuántos paréntesis había: solo a esa altura empieza una operación.
    let (mut parentesis, mut llaves) = (0i32, Vec::<(i32, usize)>::new());
    let mut operacion = r.start;
    // Entre `|` y `|`, y los nombres que valdrán en las próximas llaves.
    let (mut nombrando, mut proximos) = (false, Vec::new());
    let mut sueltos = Vec::new();
    let mut i = r.start;
    while i < r.end {
        let x = &p[i];
        let suelto = llaves.last().is_some_and(|l| l.0 == parentesis);
        match (x.kind, x.text) {
            (PieceKind::Symbol, "{") => {
                ambitos.todos.push((ambitos.actual, HashMap::new()));
                ambitos.actual = ambitos.todos.len() - 1;
                for o in proximos.drain(..) {
                    let o: Origen = o;
                    ambitos.da(p[o.nombre].text, o);
                }
                llaves.push((parentesis, operacion));
            }
            (PieceKind::Symbol, "}") => {
                if let Some(l) = llaves.pop() {
                    (parentesis, operacion) = l;
                    ambitos.actual = ambitos.todos[ambitos.actual].0;
                }
            }
            (PieceKind::Symbol, "(") => {
                // `(%a, %b) = …`
                let fin = (i + 1..r.end).find(|&k| p[k].kind != PieceKind::Value && p[k].kind != PieceKind::Comment && !p[k].is(","));
                if suelto && let Some(fin) = fin && p[fin].is(")") && siguiente(fin + 1).is_some_and(|k| p[k].is("=")) {
                    operacion = i;
                    for k in (i + 1..fin).filter(|&k| p[k].kind == PieceKind::Value) {
                        out[k] = ambitos.da(p[k].text, Origen { nombre: k, operacion, interior: false });
                    }
                    i = fin + 1;
                    continue;
                }
                parentesis += 1;
            }
            (PieceKind::Symbol, ")") => parentesis -= 1,
            // `|%i, %acc| {`
            (PieceKind::Symbol, "|") => nombrando = !nombrando && {
                // En una condición, `|` es «o».
                let nombres = (i + 1..r.end).take_while(|&k| p[k].kind == PieceKind::Value || matches!(p[k].text, "," | "(" | ")"));
                nombres.last().is_some_and(|k| p.get(k + 1).is_some_and(|x| x.is("|")) && p.get(k + 2).is_some_and(|x| x.is("{")))
            },
            (PieceKind::Value, _) if nombrando => {
                let o = Origen { nombre: i, operacion, interior: true };
                out[i] = Some(o);
                proximos.push(o);
            }
            (PieceKind::Value, _) if suelto && siguiente(i + 1).is_some_and(|k| p[k].is("=")) => {
                operacion = i;
                out[i] = ambitos.da(x.text, Origen { nombre: i, operacion, interior: false });
            }
            (PieceKind::Value, _) => match ambitos.busca(ambitos.actual, x.text) {
                None => sueltos.push((i, ambitos.actual)),
                o => out[i] = o,
            },
            _ => {}
        }
        i += 1;
    }
    // El orden del texto no importa: un nombre se puede usar antes de darlo.
    for (k, ambito) in sueltos {
        out[k] = ambitos.busca(ambito, p[k].text);
    }
}

/// El símbolo que hay en ese byte. Entre dos pegados, el que tiene nombre.
pub fn pieza_en(p: &[Piece], byte: usize) -> Option<usize> {
    let i = p.partition_point(|x| x.end() < byte);
    let toca = |k: usize| p.get(k).is_some_and(|x| x.start <= byte && byte <= x.end());
    let con_nombre = |k: usize| toca(k) && matches!(p[k].kind, PieceKind::Word | PieceKind::Value | PieceKind::Number);
    [i, i + 1].into_iter().find(|&k| con_nombre(k)).or_else(|| toca(i).then_some(i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use osir_core::parser::source::pieces;

    #[test]
    fn posiciones_en_utf16() {
        let mut t = Texto::nuevo("a\n;ñ𝄞 fin\n%x".into());
        assert_eq!(t.byte(1, 4), 2 + ";ñ𝄞".len());
        assert_eq!(t.rango(t.byte(1, 4)..t.byte(9, 0)).to_string(), r#"{"start":{"line":1,"character":4},"end":{"line":2,"character":2}}"#);
        assert_eq!(t.byte(0, 99), 1);
        t.cambia(&J::leer(r#"{"range":{"start":{"line":1,"character":1},"end":{"line":1,"character":4}},"text":"é\nb"}"#).unwrap());
        assert_eq!(t.texto, "a\n;é\nb fin\n%x");
        assert_eq!(t.span(t.sitio(Span { line: 3, col: 3 })), Span { line: 3, col: 3 });
    }

    #[test]
    fn declara_aunque_falten_llaves() {
        let src = "module m v1\n; de f\nfn f() -> () {\n  %a = 1\nforeign \"C\" fn g() -> ()\ntemplate t(N) {\nfn result() -> () { }\n}\nschedule s { parallel(2) }\noptimize f using s\n";
        let p = pieces(src).0;
        let d = declaraciones(&p);
        let v: Vec<_> = d.iter().map(|d| (d.clase, d.nombre.map(|n| p[n].text))).collect();
        assert_eq!(v, [("fn", Some("f")), ("foreign", Some("g")), ("template", Some("t")), ("schedule", Some("s")), ("optimize", None)]);
        assert_eq!(comentario(&p, &d[0]), "de f");
        assert_eq!(p[d[2].hasta - 1].text, "}");
    }

    #[test]
    fn cada_valor_con_su_origen() {
        let src = "module m v1\nfn f() -> () {\n  %a = g(%z)\n  (%b, %c) = theta_seq(%a, init=(%a)) |%i, %acc| {\n    %a = h(%i, %acc)\n    yield (%a)\n  }\n  %z = k(%c, %a, %nada)\n  return (%b)\n}\n";
        let p = pieces(src).0;
        let o = origenes(&p);
        let v: Vec<_> = p.iter().zip(&o).filter(|(x, _)| x.kind == PieceKind::Value)
            .map(|(x, o)| (x.text, o.map(|o| (p[o.nombre].at.line, p[o.operacion].at.line, o.interior)))).collect();
        assert_eq!(v, [
            ("%a", Some((3, 3, false))), ("%z", Some((8, 8, false))),
            ("%b", Some((4, 4, false))), ("%c", Some((4, 4, false))), ("%a", Some((3, 3, false))), ("%a", Some((3, 3, false))),
            ("%i", Some((4, 4, true))), ("%acc", Some((4, 4, true))),
            ("%a", Some((5, 5, false))), ("%i", Some((4, 4, true))), ("%acc", Some((4, 4, true))), ("%a", Some((5, 5, false))),
            ("%z", Some((8, 8, false))), ("%c", Some((4, 4, false))), ("%a", Some((3, 3, false))), ("%nada", None),
            ("%b", Some((4, 4, false))),
        ]);
    }
}
