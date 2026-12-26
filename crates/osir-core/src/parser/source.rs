//! Los símbolos de un programa con su texto y su sitio, para las herramientas que lo editan
//! (`osirc fmt` y `osirc lsp`). Compilar no pasa por aquí: usa los mismos símbolos, sin el texto.
//!
//! Va todo con `#[inline]` para que el código se genere en quien lo usa: añadirlo a este crate
//! cambia cómo lo reparte `rustc`, y verificar costaba un 0,8 % más de instrucciones.
use super::*;

pub use recover::DECLARATIONS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    /// Palabra clave o nombre sin `%`.
    Word,
    /// `%nombre`.
    Value,
    Number,
    Text,
    Symbol,
    /// Desde `;` hasta el final de la línea, sin los espacios del final.
    Comment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece<'a> {
    pub kind: PieceKind,
    pub text: &'a str,
    /// Dónde empieza, en bytes desde el principio.
    pub start: usize,
    pub at: Span,
}

impl Piece<'_> {
    #[inline]
    pub fn end(&self) -> usize {
        self.start + self.text.len()
    }

    #[inline]
    pub fn is(&self, text: &str) -> bool {
        self.text == text && !matches!(self.kind, PieceKind::Comment | PieceKind::Text)
    }
}

/// Todos los símbolos y comentarios, en orden. Entre dos seguidos solo hay espacios, menos donde
/// hay un carácter que no es de ningún símbolo: entonces se salta y se devuelve el primer error.
#[inline]
pub fn pieces(src: &str) -> (Vec<Piece<'_>>, Option<ParseError>) {
    let (tokens, unknown) = recover::readable(src);
    let lines: Vec<usize> = std::iter::once(0).chain(src.match_indices('\n').map(|(i, _)| i + 1)).collect();
    let bytes = src.as_bytes();
    let mut out: Vec<Piece> = Vec::with_capacity(tokens.len());
    let offset = |s: Span| lines[s.line - 1] + s.col - 1;
    let mut from = 0;
    // Con demasiados caracteres sueltos no hay símbolos, y el del final no dice dónde acaba el texto.
    let end = |k: &TokKind, s: Span| if *k == TokKind::Eof { src.len() } else { offset(s) };
    for (i, t) in tokens.iter().enumerate() {
        let start = end(&t.kind, t.span);
        comments(src, from, start, &lines, &mut out);
        let kind = match t.kind {
            TokKind::Eof => break,
            TokKind::Ident(_) => PieceKind::Word,
            TokKind::SsaId(_) => PieceKind::Value,
            TokKind::UInt(_) | TokKind::Float(_) => PieceKind::Number,
            TokKind::Str(_) => PieceKind::Text,
            _ => PieceKind::Symbol,
        };
        let next = tokens.get(i + 1).map_or(src.len(), |n| end(&n.kind, n.span));
        let len = match kind {
            PieceKind::Text => text_len(&bytes[start..next]),
            // Un carácter suelto puede ir pegado a un nombre, y no es suyo.
            PieceKind::Word => bytes[start..next].iter().take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'')).count(),
            PieceKind::Value => 1 + bytes[start + 1..next].iter().take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'')).count(),
            PieceKind::Number => bytes[start..next].iter().take_while(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-')).count(),
            _ => t.kind.to_string().len() - 2,
        };
        out.push(Piece { kind, text: &src[start..start + len], start, at: t.span });
        from = start + len;
    }
    (out, unknown.into_iter().next())
}

#[inline]
fn text_len(b: &[u8]) -> usize {
    let mut i = 1;
    while i < b.len() && b[i] != b'"' {
        i += if b[i] == b'\\' { 2 } else { 1 };
    }
    (i + 1).min(b.len())
}

/// Los comentarios que hay entre dos símbolos.
#[inline]
fn comments<'a>(src: &'a str, from: usize, to: usize, lines: &[usize], out: &mut Vec<Piece<'a>>) {
    let mut at = from;
    while let Some(i) = src[at..to].find(';') {
        let start = at + i;
        let stop = src[start..to].find('\n').map_or(to, |n| start + n);
        let line = lines.partition_point(|&l| l <= start);
        out.push(Piece {
            kind: PieceKind::Comment,
            text: src[start..stop].trim_end(),
            start,
            at: Span { line, col: start - lines[line - 1] + 1 },
        });
        at = stop;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(src: &str) -> Vec<&str> {
        pieces(src).0.into_iter().map(|p| p.text).collect()
    }

    #[test]
    fn every_symbol_keeps_its_text_and_its_place() {
        let src = "module a.b v1 ; año\n%x' = f(\"a;\\\"b\", -1.50, 0..n)->w; fin";
        assert_eq!(
            texts(src),
            ["module", "a", ".", "b", "v1", "; año", "%x'", "=", "f", "(", "\"a;\\\"b\"", ",", "-1.50", ",", "0", "..", "n", ")", "->", "w", "; fin"]
        );
        for p in pieces(src).0 {
            assert_eq!(&src[p.start..p.end()], p.text);
            let line = src.lines().nth(p.at.line - 1).unwrap();
            assert!(line[p.at.col - 1..].starts_with(p.text), "{p:?}");
        }
    }

    #[test]
    fn a_stray_character_is_skipped_and_reported() {
        let (all, error) = pieces("fn f€g ¿ %a");
        assert_eq!(all.iter().map(|p| p.text).collect::<Vec<_>>(), ["fn", "f", "g", "%a"]);
        assert_eq!(error.unwrap().span, Span { line: 1, col: 5 });
        assert!(texts("").is_empty() && texts(" \n").is_empty());
        assert_eq!(texts("; solo"), ["; solo"]);
        assert_eq!(texts("\"abierto"), ["abierto"]);
    }
}
