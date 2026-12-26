//! Los demás errores de sintaxis de un programa que ya tiene uno (docs/47, fase 4).
//!
//! Solo se llama con un error en la mano: leer un programa correcto cuesta lo mismo que antes.
use super::*;

/// Con lo que empieza una declaración del módulo.
pub const DECLARATIONS: [&str; 19] = [
    "fn", "type", "foreign", "strategy", "workload", "stage", "operation", "approximate", "template", "specialize",
    "optimize", "schedule", "layout", "reduce_state", "rewrite", "law", "quantities", "tensor", "pipeline",
];

/// `first`, el error con el que se paró el lector, y los de las declaraciones siguientes, en el
/// orden del texto. El `bool` dice si el sitio es de `library` y no de `src`.
///
/// Solo se miran las que se leen por su cuenta (`fn`, `type` y `foreign`): una política o un grafo
/// dependen de lo anterior, y su error podría ser consecuencia del primero.
pub fn syntax_errors(src: &str, library: &str, units: UnitMode, first: ParseError) -> Vec<(bool, ParseError)> {
    let alone = |e: &ParseError| parse_with_units("module m v1\n", library, &Default::default(), units).is_err_and(|l| l == *e);
    let in_library = !library.is_empty() && alone(&first);
    let mut out: Vec<(bool, ParseError)> = [(true, library), (false, src)]
        .into_iter()
        .flat_map(|(lib, text)| each_declaration(text).into_iter().map(move |e| (lib, e)))
        .filter(|(lib, e)| *lib != in_library || e.span != first.span)
        .collect();
    out.push((in_library, first));
    out.sort_by_key(|(lib, e)| (!lib, e.span.line, e.span.col));
    out
}

/// Los símbolos del texto. Los caracteres que no son de ninguno se borran, y se devuelve su error.
pub(super) fn readable(text: &str) -> (Vec<Token>, Vec<ParseError>) {
    let mut text = text.to_string();
    let mut unknown = Vec::new();
    while unknown.len() < 50 {
        match Lexer::new(&text).tokenize() {
            Ok(tokens) => return (tokens, unknown),
            Err(e) => {
                let line: usize = text.split_inclusive('\n').take(e.span.line - 1).map(str::len).sum();
                let at = line + e.span.col - 1;
                let Some(c) = text.get(at..).and_then(|t| t.chars().next()) else { break };
                text.replace_range(at..at + c.len_utf8(), &" ".repeat(c.len_utf8()));
                unknown.push(e);
            }
        }
    }
    (vec![Token { kind: TokKind::Eof, span: Span::default() }], unknown)
}

/// Como mucho un error por declaración: tras él, lo que queda de ella no es de fiar.
fn each_declaration(text: &str) -> Vec<ParseError> {
    let (tokens, unknown) = readable(text);
    let mut p = Parser {
        cpu_graphs: None,
        choices: Default::default(),
        units: UnitMode::Off,
        reports: Vec::new(),
        tokens,
        pos: 0,
        recipes: Default::default(),
        module: Module::new(String::new(), 1),
    };
    // En qué línea empieza cada declaración, y su error.
    let mut read: Vec<(usize, Option<ParseError>)> = vec![(0, None)];
    // La cabecera, `module nombre v1`.
    while p.cur().kind != TokKind::Eof && !(p.pos > 0 && p.starts_line() && p.at_declaration()) {
        p.pos += 1;
    }
    while p.cur().kind != TokKind::Eof {
        let (start, col) = (p.pos, p.cur().span.col);
        read.push((p.cur().span.line, None));
        // Dentro de una plantilla hay funciones que no se leen solas: les faltan sus parámetros.
        if p.is_kw("template") {
            if !p.skip_block() {
                break;
            }
            continue;
        }
        let done = if p.is_kw("fn") {
            p.parse_fn_decl().map(|_| true)
        } else if p.is_kw("type") {
            p.parse_type_decl().map(|_| true)
        } else if p.is_kw("foreign") {
            p.parse_foreign_decl().map(|_| true)
        } else {
            Ok(false)
        };
        let error = match done {
            Ok(true) if p.cur().kind == TokKind::Eof || p.at_declaration() => continue,
            Ok(true) => Some(p.err(format!("expected a declaration, found {}", p.cur().kind))),
            Ok(false) => None,
            Err(e) => Some(e),
        };
        if let Some(last) = read.last_mut() {
            last.1 = error;
        }
        // Sigue en la próxima declaración escrita a la misma altura.
        p.pos = p.pos.max(start + 1).min(p.tokens.len() - 1);
        while p.cur().kind != TokKind::Eof && !(p.at_declaration() && p.starts_line() && p.cur().span.col == col) {
            p.pos += 1;
        }
    }
    let mut unknown = unknown.into_iter().peekable();
    let ends: Vec<usize> = read.iter().skip(1).map(|r| r.0).chain([usize::MAX]).collect();
    read.into_iter()
        .zip(ends)
        .filter_map(|((_, error), end)| {
            let first = unknown.next_if(|e| e.span.line < end);
            while unknown.next_if(|e| e.span.line < end).is_some() {}
            first.or(error)
        })
        .collect()
}

impl Parser {
    /// Salta hasta detrás del bloque `{…}` que empieza a continuación. `false` si sus llaves no
    /// cuadran, y entonces no se sabe qué es de dentro y qué de fuera.
    fn skip_block(&mut self) -> bool {
        let mut open = 0;
        while self.cur().kind != TokKind::Eof {
            match self.bump().kind {
                TokKind::LBrace => open += 1,
                TokKind::RBrace if open == 1 => return self.cur().kind == TokKind::Eof || self.at_declaration(),
                TokKind::RBrace => open -= 1,
                _ => {}
            }
        }
        false
    }

    fn at_declaration(&self) -> bool {
        matches!(&self.cur().kind, TokKind::Ident(s) if DECLARATIONS.contains(&s.as_str()))
    }

    fn starts_line(&self) -> bool {
        self.pos == 0 || self.tokens[self.pos - 1].span.line < self.cur().span.line
    }
}
