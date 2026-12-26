//! Parser determinista para la sintaxis canónica de OSIR-Core v1.

mod tensor;
pub use tensor::{GraphFamily, graph_family};
mod quantities;
pub use quantities::{Confidence, UnitMode, UnitReport};
mod recipes;
mod recover;
pub mod source;
mod stream;
pub use recover::syntax_errors;

use crate::ir::*;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "parse error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    SsaId(String),
    UInt(u64),
    Float(f64),
    Str(String),
    Slash,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Colon,
    Dot,
    DotDot,
    Eq,
    EqEq,
    BangEq,
    Le,
    Ge,
    Arrow,
    Pipe,
    Amp,
    Bang,
    Plus,
    Star,
    Eof,
}

/// Como se escribe en el programa.
impl fmt::Display for TokKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let symbol = match self {
            TokKind::Ident(s) => s,
            TokKind::SsaId(s) => s,
            TokKind::UInt(v) => return write!(f, "`{v}`"),
            TokKind::Float(v) => return write!(f, "`{v:?}`"),
            TokKind::Str(s) => return write!(f, "{s:?}"),
            TokKind::Eof => return f.write_str("the end of the file"),
            TokKind::Slash => "/",
            TokKind::LParen => "(",
            TokKind::RParen => ")",
            TokKind::LBrace => "{",
            TokKind::RBrace => "}",
            TokKind::LBracket => "[",
            TokKind::RBracket => "]",
            TokKind::LAngle => "<",
            TokKind::RAngle => ">",
            TokKind::Comma => ",",
            TokKind::Colon => ":",
            TokKind::Dot => ".",
            TokKind::DotDot => "..",
            TokKind::Eq => "=",
            TokKind::EqEq => "==",
            TokKind::BangEq => "!=",
            TokKind::Le => "<=",
            TokKind::Ge => ">=",
            TokKind::Arrow => "->",
            TokKind::Pipe => "|",
            TokKind::Amp => "&",
            TokKind::Bang => "!",
            TokKind::Plus => "+",
            TokKind::Star => "*",
        };
        write!(f, "`{symbol}`")
    }
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    span: Span,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek2(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b';') {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn tokenize(mut self) -> Result<Vec<Token>, ParseError> {
        let mut out = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let span = Span {
                line: self.line,
                col: self.col,
            };
            let Some(b) = self.peek() else {
                out.push(Token {
                    kind: TokKind::Eof,
                    span,
                });
                break;
            };

            let kind = match b {
                b'/' => {
                    self.bump();
                    TokKind::Slash
                }
                b'(' => {
                    self.bump();
                    TokKind::LParen
                }
                b')' => {
                    self.bump();
                    TokKind::RParen
                }
                b'{' => {
                    self.bump();
                    TokKind::LBrace
                }
                b'}' => {
                    self.bump();
                    TokKind::RBrace
                }
                b'[' => {
                    self.bump();
                    TokKind::LBracket
                }
                b']' => {
                    self.bump();
                    TokKind::RBracket
                }
                b',' => {
                    self.bump();
                    TokKind::Comma
                }
                b':' => {
                    self.bump();
                    TokKind::Colon
                }
                b'|' => {
                    self.bump();
                    TokKind::Pipe
                }
                b'&' => {
                    self.bump();
                    TokKind::Amp
                }
                b'+' => {
                    self.bump();
                    TokKind::Plus
                }
                b'*' => {
                    self.bump();
                    TokKind::Star
                }
                b'.' => {
                    self.bump();
                    if self.peek() == Some(b'.') {
                        self.bump();
                        TokKind::DotDot
                    } else {
                        TokKind::Dot
                    }
                }
                b'=' => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        TokKind::EqEq
                    } else {
                        TokKind::Eq
                    }
                }
                b'!' => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        TokKind::BangEq
                    } else {
                        TokKind::Bang
                    }
                }
                b'<' => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        TokKind::Le
                    } else {
                        TokKind::LAngle
                    }
                }
                b'>' => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        TokKind::Ge
                    } else {
                        TokKind::RAngle
                    }
                }
                b'-' => {
                    if self.peek2() == Some(b'>') {
                        self.bump();
                        self.bump();
                        TokKind::Arrow
                    } else if self.peek2().is_some_and(|c| c.is_ascii_digit()) {
                        self.read_number(span)?
                    } else {
                        return Err(ParseError {
                            message: "unexpected '-'".to_string(),
                            span,
                        });
                    }
                }
                b'"' => self.read_string(span)?,
                b'%' => self.read_ssa_id(span)?,
                c if c.is_ascii_digit() => self.read_number(span)?,
                c if c.is_ascii_alphabetic() || c == b'_' => self.read_ident(),
                _ => {
                    let c = String::from_utf8_lossy(&self.bytes[self.pos..(self.pos + 4).min(self.bytes.len())]);
                    return Err(ParseError {
                        message: format!("unexpected character '{}'", c.chars().next().unwrap_or_default()),
                        span,
                    });
                }
            };
            out.push(Token { kind, span });
        }
        Ok(out)
    }

    fn read_string(&mut self, span: Span) -> Result<TokKind, ParseError> {
        self.bump(); // opening "
        let mut s = Vec::new();
        while let Some(b) = self.bump() {
            // `\"` no cierra el texto. Las barras se quedan: las interpreta `region.bytes`.
            if b == b'"' && s.iter().rev().take_while(|&&c| c == b'\\').count() % 2 == 0 {
                return Ok(TokKind::Str(String::from_utf8_lossy(&s).into_owned()));
            }
            s.push(b);
        }
        Err(ParseError {
            message: "unterminated string literal".to_string(),
            span,
        })
    }

    fn read_ssa_id(&mut self, span: Span) -> Result<TokKind, ParseError> {
        let mut s = String::new();
        s.push(self.bump().unwrap() as char); // %
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'\'' {
                s.push(self.bump().unwrap() as char);
            } else {
                break;
            }
        }
        if s.len() == 1 {
            return Err(ParseError {
                message: "empty SSA identifier after '%'".to_string(),
                span,
            });
        }
        Ok(TokKind::SsaId(s))
    }

    fn read_ident(&mut self) -> TokKind {
        let mut s = String::new();
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'\'' {
                s.push(self.bump().unwrap() as char);
            } else {
                break;
            }
        }
        TokKind::Ident(s)
    }

    fn read_number(&mut self, span: Span) -> Result<TokKind, ParseError> {
        let mut s = String::new();
        if self.peek() == Some(b'-') {
            s.push(self.bump().unwrap() as char);
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                s.push(self.bump().unwrap() as char);
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek2().is_some_and(|c| c.is_ascii_digit()) {
            s.push(self.bump().unwrap() as char); // .
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    s.push(self.bump().unwrap() as char);
                } else {
                    break;
                }
            }
            let val: f64 = s.parse().map_err(|_| ParseError {
                message: format!("invalid float literal '{s}'"),
                span,
            })?;
            Ok(TokKind::Float(val))
        } else {
            let val: u64 = s.parse().map_err(|_| ParseError {
                message: format!("invalid uint literal '{s}'"),
                span,
            })?;
            Ok(TokKind::UInt(val))
        }
    }
}

/// Nombre de magnitud válido (`hint.volume(.., name = "n")` y las magnitudes de un
/// fichero `--config`): una letra o `_` seguida de letras, dígitos o `_`.
pub fn is_magnitude_name(s: &str) -> bool {
    let mut cs = s.chars();
    cs.next().is_some_and(|c| c.is_alphabetic() || c == '_') && cs.all(|c| c.is_alphanumeric() || c == '_')
}

pub fn parse_module(src: &str) -> Result<Module, ParseError> {
    parse_with_recipes(src, "")
}

/// Insert declarations after the module header. Tokenization is separate:
/// a trailing comment in one file cannot consume text from the other.
pub fn parse_with_recipes(src: &str, library: &str) -> Result<Module, ParseError> {
    parse_with_algorithms(src, library, &Default::default())
}

/// Re-expand only named graph policies. The caller cannot inject code or
/// select a schedule outside the declaration's explicit alternatives.
pub fn parse_with_algorithms(src: &str, library: &str, choices: &std::collections::BTreeMap<String,String>) -> Result<Module, ParseError> {
    parse_with_units(src, library, choices, UnitMode::Check).map(|(module, _)| module)
}

/// Unit reports belong to this expansion only. They never enter the executable IR.
pub fn parse_with_units(src: &str, library: &str, choices: &std::collections::BTreeMap<String,String>, units: UnitMode)
    -> Result<(Module, Vec<UnitReport>), ParseError>
{
    parse_expansion(src, library, choices, units, false)
}

/// Optimized CPU expansion, also used when replaying a calibrated choice.
/// Canonical Core, diagnostics and other targets keep the source policies.
pub fn parse_for_cpu(src: &str, library: &str, choices: &std::collections::BTreeMap<String,String>, units: UnitMode)
    -> Result<(Module, Vec<UnitReport>), ParseError>
{
    parse_expansion(src, library, choices, units, true)
}

fn parse_expansion(src: &str, library: &str, choices: &std::collections::BTreeMap<String,String>, units: UnitMode, cpu: bool)
    -> Result<(Module, Vec<UnitReport>), ParseError>
{
    let p = parse_sources(src, library, choices, units, cpu)?;
    Ok((p.module, p.reports))
}

fn parse_sources(src: &str, library: &str, choices: &std::collections::BTreeMap<String,String>, units: UnitMode, cpu: bool)
    -> Result<Parser, ParseError>
{
    let tokens = Lexer::new(src).tokenize()?;
    let mut p = Parser {
        cpu_graphs: cpu.then(Default::default),
        choices: choices.clone(),
        units,
        reports: Vec::new(),
        tokens,
        pos: 0,
        recipes: Default::default(),
        module: Module::new(String::new(), 1),
    };
    p.parse_module_inner(library)?;
    if !p.choices.is_empty() { return Err(p.err("unknown autotune target")); }
    Ok(p)
}

struct Parser {
    // When enabled, exclude graphs with an explicit post-declaration policy.
    cpu_graphs: Option<std::collections::HashSet<String>>,
    units: UnitMode,
    reports: Vec<UnitReport>,
    choices: std::collections::BTreeMap<String,String>,
    recipes: recipes::Recipes,
    tokens: Vec<Token>,
    pos: usize,
    module: Module,
}

impl Parser {
    fn expand_functions(&mut self, code: &str, span: Span) -> Result<(), ParseError> {
        // Los tokens generados se diagnostican en la declaración original.
        let mut tokens = Lexer::new(code).tokenize()?;
        for token in &mut tokens {
            token.span = span;
        }
        let saved = std::mem::replace(&mut self.tokens, tokens);
        let pos = std::mem::take(&mut self.pos);
        while self.cur().kind != TokKind::Eof {
            let decl = self.parse_fn_decl()?;
            self.module.functions.push(decl);
        }
        self.tokens = saved;
        self.pos = pos;
        Ok(())
    }

    fn cur(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_kind(&self, offset: usize) -> &TokKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokKind::Eof)
    }

    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError {
            message: msg.into(),
            span: self.cur().span,
        }
    }

    fn expect(&mut self, expected: TokKind) -> Result<Span, ParseError> {
        if self.cur().kind == expected {
            Ok(self.bump().span)
        } else {
            Err(self.err(format!("expected {expected}, found {}", self.cur().kind)))
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<Span, ParseError> {
        match &self.cur().kind {
            TokKind::Ident(s) if s == kw => Ok(self.bump().span),
            _ => Err(self.err(format!("expected keyword '{kw}', found {}", self.cur().kind))),
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.cur().kind, TokKind::Ident(s) if s == kw)
    }

    fn expect_ident(&mut self) -> Result<(String, Span), ParseError> {
        match &self.cur().kind {
            TokKind::Ident(_) => {
                let tok = self.bump();
                let TokKind::Ident(s) = tok.kind else { unreachable!() };
                Ok((s, tok.span))
            }
            _ => Err(self.err(format!("expected identifier, found {}", self.cur().kind))),
        }
    }

    fn expect_ssa_id(&mut self) -> Result<(String, Span), ParseError> {
        match &self.cur().kind {
            TokKind::SsaId(_) => {
                let tok = self.bump();
                let TokKind::SsaId(s) = tok.kind else { unreachable!() };
                Ok((s, tok.span))
            }
            _ => Err(self.err(format!("expected %ssa_id, found {}", self.cur().kind))),
        }
    }

    fn expect_string(&mut self) -> Result<String, ParseError> {
        match &self.cur().kind {
            TokKind::Str(_) => {
                let TokKind::Str(s) = self.bump().kind else { unreachable!() };
                Ok(s)
            }
            _ => Err(self.err(format!("expected string literal, found {}", self.cur().kind))),
        }
    }

    fn expect_uint(&mut self) -> Result<u64, ParseError> {
        match self.cur().kind {
            TokKind::UInt(v) => {
                self.bump();
                Ok(v)
            }
            _ => Err(self.err(format!("expected uint, found {}", self.cur().kind))),
        }
    }

    fn expect_float(&mut self) -> Result<f64, ParseError> {
        match self.cur().kind {
            TokKind::Float(v) => {
                self.bump();
                Ok(v)
            }
            _ => Err(self.err(format!("expected float, found {}", self.cur().kind))),
        }
    }

    fn parse_qname(&mut self) -> Result<String, ParseError> {
        let (mut name, _) = self.expect_ident()?;
        while self.cur().kind == TokKind::Dot {
            self.bump();
            let (part, _) = self.expect_ident()?;
            name.push('.');
            name.push_str(&part);
        }
        Ok(name)
    }

    fn parse_module_inner(&mut self, library: &str) -> Result<(), ParseError> {
        self.expect_kw("module")?;
        let name = self.parse_qname()?;
        let (v_ident, v_span) = self.expect_ident()?;
        let version: u32 = v_ident
            .strip_prefix('v')
            .and_then(|rest| rest.parse().ok())
            .ok_or_else(|| ParseError {
                message: format!("expected version like 'v1', found '{v_ident}'"),
                span: v_span,
            })?;
        self.module.name = name;
        self.module.version = version;
        let mut library_end = 0;
        if !library.is_empty() {
            let mut declarations = Lexer::new(library).tokenize()?;
            declarations.pop();
            library_end = self.pos + declarations.len();
            self.tokens.splice(self.pos..self.pos, declarations);
        }
        // Graphs expand as they are read. Reserve later "optimize f using …"
        // bindings before inferring any policy, including for specializations.
        if let Some(explicit) = &mut self.cpu_graphs {
            for t in self.tokens.windows(3) {
                if let (TokKind::Ident(op), TokKind::Ident(id), TokKind::Ident(using)) =
                    (&t[0].kind, &t[1].kind, &t[2].kind)
                    && op == "optimize" && using == "using"
                {
                    explicit.insert(id.clone());
                }
            }
        }
        let mut expanded_names = std::collections::HashSet::new();
        let mut layers = std::collections::HashMap::new();

        while self.cur().kind != TokKind::Eof {
            if library_end != 0 && self.pos >= library_end {
                library_end = 0;
                self.module.library_functions = self.module.functions.iter().map(|f| f.name.clone()).collect();
            }
            if self.is_kw("strategy") {
                self.strategy_decl()?;
            } else if self.is_kw("workload") {
                self.workload_decl()?;
            } else if self.is_kw("stage") {
                self.stage_decl(&layers)?;
            } else if self.is_kw("operation") {
                self.operation_decl(&layers)?;
            } else if self.is_kw("approximate") {
                self.approximate_decl(&layers)?;
            } else if self.is_kw("template") {
                self.template_decl()?;
            } else if self.is_kw("specialize") {
                let first = self.module.functions.len();
                self.specialization(&mut layers)?;
                for f in &self.module.functions[first..] {expanded_names.insert(f.name.clone());}
            } else if self.is_kw("optimize") {
                self.bump();
                let name = self.expect_ident()?.0;
                if self.module.find_function(&name).is_none() {
                    return Err(self.err("optimize requires a previous function"));
                }
                self.bind_schedule(&name)?;
                let policy = &self.module.schedules[&name];
                if policy.strategy.is_some() || !policy.substitutions.is_empty() || !policy.graph_rules.is_empty() || policy.reuse || policy.reuse_scalars || policy.reuse_buffers || !policy.shared_ops.is_empty() {
                    return Err(self.err("bind graph transformations before expansion with pipeline ... using"));
                }
            } else if self.is_kw("schedule") {
                self.schedule_decl()?;
            } else if self.is_kw("layout") || self.is_kw("reduce_state") || self.is_kw("rewrite") || self.is_kw("law") {
                let first = self.module.functions.len();
                self.recipe_decl()?;
                for f in &self.module.functions[first..] {expanded_names.insert(f.name.clone());}
            } else if self.is_kw("type") {
                let decl = self.parse_type_decl()?;
                self.module.types.push(decl);
            } else if self.is_kw("foreign") {
                let decl = self.parse_foreign_decl()?;
                self.module.foreigns.push(decl);
            } else if self.is_kw("quantities") {
                let first = self.module.functions.len();
                self.quantities_decl()?;
                for f in &self.module.functions[first..] {
                    expanded_names.insert(f.name.clone());
                }
            } else if self.is_kw("tensor") || self.is_kw("pipeline") {
                let first = self.module.functions.len();
                self.parse_tensor(&mut layers)?;
                for f in &self.module.functions[first..] {
                    expanded_names.insert(f.name.clone());
                }
            } else if self.is_kw("fn") {
                let decl = self.parse_fn_decl()?;
                self.module.functions.push(decl);
            } else {
                return Err(self.err(format!(
                    "expected 'type', 'foreign', 'tensor', 'quantities', or 'fn', found {}",
                    self.cur().kind
                )));
            }
        }
        if library_end != 0 {
            self.module.library_functions = self.module.functions.iter().map(|f| f.name.clone()).collect();
        }
        for (name, policy) in &self.module.schedules {
            let f = self.module.find_function(name).ok_or_else(||self.err("unknown schedule target"))?;
            if policy.sparse_width.is_some() && !self.recipes.specialized_csr.contains(name) {
                return Err(self.err("bind specialize(sparse,L) directly to a CSR tensor"));
            }
            if !matches!(policy.sample.target, SampleTarget::Csr(_) | SampleTarget::Dispatch { .. })
                && policy.algorithms.iter().any(|id| self.recipes.schedules.get(id).is_some_and(|p| p.sparse_width.is_some()))
            {
                return Err(self.err("specialize(sparse,L) alternatives require CSR calibration"));
            }
            if policy.workload.as_ref().is_some_and(|w| !w.sparse_rows.is_empty())
                && !matches!(policy.sample.target, SampleTarget::Csr(_))
            {
                return Err(self.err("sparse_rows requires CSR calibration"));
            }
            if !matches!(policy.sample.target, SampleTarget::RelativeAttention(_))
                && policy.algorithms.iter().any(|id| self.recipes.schedules.get(id).is_some_and(|s| s.tiled_attention))
            {
                return Err(self.err("tiled_attention alternatives require relative_attention"));
            }
            if !policy.algorithms.is_empty() && policy.sample_width == 0 {
                return Err(self.err("autotune algorithms requires a graph, relative attention, ELL, CSR, frozen preparation or integer scan"));
            }
            if policy.dependency_bytes.is_some() && !policy.dependency_graph {
                return Err(self.err("bind reuse(dependencies,N) directly to a graph"));
            }
            if matches!(policy.row_cache, Some((_, _, 0))) {
                return Err(self.err("bind the row cache directly to a graph"));
            }
            if policy.reuse_prepared && !self.module.prepared_caches.contains_key(&format!("{name}_prepare")) {
                return Err(self.err("bind reuse(prepared) directly to a frozen projection"));
            }
            if policy.cache_limit.is_some() && !self.module.memoized.contains_key(name) {
                return Err(self.err("bind reuse(last,limit) directly to a dense f32 contraction"));
            }
            if policy.tiled_attention && !self.module.relative_attention.contains_key(name) {
                return Err(self.err("tiled_attention requires a relative_attention pipeline"));
            }
            if !policy.widths.is_empty() && crate::row_kernel(&self.module, f).is_none() {
                return Err(self.err("autotune requires a tune-cpu row function"));
            }
        }
        // Preserve the existing hint validation and the generic bounds-safe lowering.
        for f in &self.module.functions {
            let Some((slice, distance)) = self.module.schedules.get(&f.name)
                .and_then(|p| p.prefetch.as_ref()) else { continue };
            let hints = &mut self.module.regions[f.body.0 as usize].hints;
            if hints.iter().any(|h| matches!(h, Hint::Prefetch { slice: s, .. } if s == slice)) {
                return Err(self.err("duplicate prefetch on slice"));
            }
            hints.push(Hint::Prefetch {
                slice: slice.clone(),
                distance: *distance,
                span: f.span,
            });
            self.module.row_demand.push(format!("{}: prefetch {slice} +{distance} elements", f.name));
        }
        if !expanded_names.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for (name, span) in self.module.functions.iter().map(|f| (&f.name, f.span))
                .chain(self.module.foreigns.iter().map(|f| (&f.name, f.span)))
            {
                if expanded_names.contains(name) && !seen.insert(name) {
                    return Err(ParseError {
                        message: format!("duplicate expanded symbol '{name}'"),
                        span,
                    });
                }
            }
        }
        Ok(())
    }

    fn parse_type_decl(&mut self) -> Result<TypeDecl, ParseError> {
        let span = self.expect_kw("type")?;
        let (name, _) = self.expect_ident()?;
        self.expect(TokKind::Eq)?;
        self.expect_kw("record")?;
        self.expect(TokKind::LAngle)?;
        let (mode_s, mode_span) = self.expect_ident()?;
        let layout = match mode_s.as_str() {
            "layout_free" => LayoutMode::LayoutFree,
            "repr_c" => LayoutMode::ReprC,
            _ => {
                return Err(ParseError {
                    message: format!("unknown layout mode '{mode_s}'"),
                    span: mode_span,
                })
            }
        };
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LBrace)?;
        let mut fields = Vec::new();
        while self.cur().kind != TokKind::RBrace {
            let (fname, _) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            let fty = self.parse_type_expr()?;
            fields.push((fname, fty));
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RBrace)?;
        Ok(TypeDecl {
            name,
            layout,
            fields,
            span,
        })
    }

    fn parse_foreign_decl(&mut self) -> Result<ForeignDecl, ParseError> {
        let span = self.expect_kw("foreign")?;
        let abi = self.expect_string()?;
        self.expect_kw("fn")?;
        let (name, _) = self.expect_ident()?;
        self.expect(TokKind::LParen)?;
        let mut params = Vec::new();
        while self.cur().kind != TokKind::RParen {
            let (pname, _) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            let pty = self.parse_type_expr()?;
            params.push((pname, pty));
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Arrow)?;
        self.expect(TokKind::LParen)?;
        let mut returns = Vec::new();
        while self.cur().kind != TokKind::RParen {
            returns.push(self.parse_type_expr()?);
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;
        Ok(ForeignDecl {
            abi,
            name,
            params,
            returns,
            span,
        })
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, ParseError> {
        let span = self.expect_kw("fn")?;
        let (name, _) = self.expect_ident()?;
        let mut region_params = Vec::new();
        if self.cur().kind == TokKind::LAngle {
            self.bump();
            while self.cur().kind != TokKind::RAngle {
                let (r, _) = self.expect_ident()?;
                region_params.push(r);
                if self.cur().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(TokKind::RAngle)?;
        }
        self.expect(TokKind::LParen)?;
        let mut params = Vec::new();
        while self.cur().kind != TokKind::RParen {
            let (pname, _) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            let pty = self.parse_type_expr()?;
            params.push((pname, pty));
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Arrow)?;
        self.expect(TokKind::LParen)?;
        let mut returns = Vec::new();
        while self.cur().kind != TokKind::RParen {
            if matches!(self.cur().kind, TokKind::Ident(_))
                && *self.peek_kind(1) == TokKind::Colon
            {
                let (rname, _) = self.expect_ident()?;
                self.bump(); // :
                let rty = self.parse_type_expr()?;
                returns.push((Some(rname), rty));
            } else {
                let rty = self.parse_type_expr()?;
                returns.push((None, rty));
            }
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;

        let mut where_clauses = Vec::new();
        if self.is_kw("where") {
            self.bump();
            loop {
                self.parse_where_clause(&mut where_clauses)?;
                if self.cur().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }

        let body = self.parse_region_block()?;
        Ok(FnDecl {
            name,
            region_params,
            params,
            returns,
            where_clauses,
            body,
            span,
        })
    }

    /// `disjoint(A, B, C)` son todas sus parejas; las demás cláusulas son una.
    fn parse_where_clause(&mut self, out: &mut Vec<WhereClause>) -> Result<(), ParseError> {
        if !self.is_kw("disjoint") {
            out.push(self.parse_single_where_clause()?);
            return Ok(());
        }
        self.bump();
        self.expect(TokKind::LParen)?;
        let mut regions = vec![self.expect_ident()?.0];
        while regions.len() < 2 || self.cur().kind == TokKind::Comma {
            self.expect(TokKind::Comma)?;
            regions.push(self.expect_ident()?.0);
        }
        self.expect(TokKind::RParen)?;
        for (i, a) in regions.iter().enumerate() {
            out.extend(regions[i + 1..].iter().map(|b| WhereClause::Disjoint(a.clone(), b.clone())));
        }
        Ok(())
    }

    fn parse_single_where_clause(&mut self) -> Result<WhereClause, ParseError> {
        if self.is_kw("subregion") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let (r1, _) = self.expect_ident()?;
            self.expect(TokKind::Comma)?;
            let (r2, _) = self.expect_ident()?;
            self.expect(TokKind::RParen)?;
            Ok(WhereClause::Subregion(r1, r2))
        } else if self.is_kw("compress") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let (region, _) = self.expect_ident()?;
            self.expect(TokKind::Comma)?;
            let (codec, _) = self.expect_ident()?;
            self.expect(TokKind::RParen)?;
            Ok(WhereClause::Compress { region, codec })
        } else if self.is_kw("len") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let (left, _) = self.expect_ident()?;
            self.expect(TokKind::RParen)?;
            let op = self.parse_cmp_op()?;
            let right = if self.is_kw("len") {
                self.bump();
                self.expect(TokKind::LParen)?;
                let (r, _) = self.expect_ident()?;
                self.expect(TokKind::RParen)?;
                LenExpr::LenOf(r)
            } else {
                LenExpr::Const(self.expect_uint()?)
            };
            Ok(WhereClause::LenCmp { left, op, right })
        } else {
            let (index, _) = self.expect_ident()?;
            match self.parse_cmp_op()? {
                CmpOp::Ne if self.expect_uint()? == 0 => Ok(WhereClause::Nonzero(index)),
                CmpOp::Lt if self.is_kw("len") => {
                    self.bump();
                    self.expect(TokKind::LParen)?;
                    let (slice, _) = self.expect_ident()?;
                    self.expect(TokKind::RParen)?;
                    Ok(WhereClause::Index { index, slice })
                }
                _ => Err(self.err("expected scalar != 0 or index < len(slice)")),
            }
        }
    }

    fn parse_type_expr(&mut self) -> Result<TypeExpr, ParseError> {
        let (ident, span) = self.expect_ident()?;
        match ident.as_str() {
            "unit" => Ok(TypeExpr::Unit),
            "bool" => Ok(TypeExpr::Bool),
            "i8" | "i16" | "i32" | "i64" | "i128" | "u8" | "u16" | "u32" | "u64" | "u128" => {
                let signed = ident.starts_with('i');
                let width = match &ident[1..] {
                    "8" => IntWidth::W8,
                    "16" => IntWidth::W16,
                    "32" => IntWidth::W32,
                    "64" => IntWidth::W64,
                    "128" => IntWidth::W128,
                    _ => unreachable!(),
                };
                self.expect(TokKind::LAngle)?;
                let sem = self.parse_int_sem()?;
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::Int { signed, width, sem })
            }
            "f16" | "f32" | "f64" => {
                let width = match ident.as_str() {
                    "f16" => FloatWidth::F16,
                    "f32" => FloatWidth::F32,
                    "f64" => FloatWidth::F64,
                    _ => unreachable!(),
                };
                self.expect(TokKind::LAngle)?;
                let sem = self.parse_float_sem()?;
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::Float { width, sem })
            }
            "slice" => {
                self.expect(TokKind::LAngle)?;
                let (region, _) = self.expect_ident()?;
                self.expect(TokKind::Comma)?;
                let cap = self.parse_cap_mode()?;
                self.expect(TokKind::Comma)?;
                let elem = Box::new(self.parse_type_expr()?);
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::Slice { region, cap, elem })
            }
            // `ref<R, cap, T>` se quitó del lenguaje (16-12-2026): un slice de longitud 1
            // hace lo mismo.
            "ref" if self.cur().kind == TokKind::LAngle => Err(ParseError {
                message: "`ref<R, cap, T>` was removed from the language; use `slice<R, cap, T>` of length 1".into(),
                span,
            }),
            "st" => {
                self.expect(TokKind::LAngle)?;
                let (region, _) = self.expect_ident()?;
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::StateToken(region))
            }
            "eff" => {
                self.expect(TokKind::LAngle)?;
                let (ek, espan) = self.expect_ident()?;
                let kind = match ek.as_str() {
                    "io" => EffKind::Io,
                    "atomic" => EffKind::Atomic,
                    "runtime" => EffKind::Runtime,
                    "unwind" => EffKind::Unwind,
                    "unsafe" => EffKind::Unsafe,
                    _ => {
                        return Err(ParseError {
                            message: format!("unknown effect kind '{ek}'"),
                            span: espan,
                        })
                    }
                };
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::EffectToken(kind))
            }
            "opaque" => {
                self.expect(TokKind::LAngle)?;
                let abi = self.expect_string()?;
                self.expect(TokKind::RAngle)?;
                Ok(TypeExpr::Opaque(abi))
            }
            _ => {
                let _ = span;
                Ok(TypeExpr::Named(ident))
            }
        }
    }

    fn parse_int_sem(&mut self) -> Result<IntSem, ParseError> {
        let (s, span) = self.expect_ident()?;
        match s.as_str() {
            "wrap" => Ok(IntSem::Wrap),
            "trap" => Ok(IntSem::Trap),
            "sat" => Ok(IntSem::Sat),
            _ => Err(ParseError {
                message: format!("expected wrap|trap|sat, found '{s}'"),
                span,
            }),
        }
    }

    fn parse_float_sem(&mut self) -> Result<FloatSem, ParseError> {
        let (s, span) = self.expect_ident()?;
        match s.as_str() {
            "ieee754" => Ok(FloatSem::Ieee754),
            "reassoc" => {
                self.expect(TokKind::LParen)?;
                self.expect_kw("ulp")?;
                self.expect(TokKind::Eq)?;
                let ulp = self.expect_uint()? as u32;
                self.expect(TokKind::RParen)?;
                Ok(FloatSem::Reassoc { ulp })
            }
            "approx" => {
                self.expect(TokKind::LParen)?;
                self.expect_kw("eps")?;
                self.expect(TokKind::Eq)?;
                let eps = self.expect_float()?;
                self.expect(TokKind::RParen)?;
                Ok(FloatSem::Approx { eps })
            }
            _ => Err(ParseError {
                message: format!("expected ieee754|reassoc|approx, found '{s}'"),
                span,
            }),
        }
    }

    fn parse_atomic_ord(&mut self) -> Result<AtomicOrd, ParseError> {
        let (ord_s, ospan) = self.expect_ident()?;
        Ok(match ord_s.as_str() {
            "relaxed" => AtomicOrd::Relaxed,
            "acq" => AtomicOrd::Acq,
            "rel" => AtomicOrd::Rel,
            "acq_rel" => AtomicOrd::AcqRel,
            "seq_cst" => AtomicOrd::SeqCst,
            _ => {
                return Err(ParseError {
                    message: format!("unknown atomic ordering '{ord_s}'"),
                    span: ospan,
                })
            }
        })
    }

    fn parse_cap_mode(&mut self) -> Result<CapMode, ParseError> {
        let (s, span) = self.expect_ident()?;
        match s.as_str() {
            "own" => Ok(CapMode::Own),
            "mut" => Ok(CapMode::Mut),
            "shr" => Ok(CapMode::Shr),
            "atomic" => {
                self.expect(TokKind::LParen)?;
                let ord = self.parse_atomic_ord()?;
                self.expect(TokKind::RParen)?;
                Ok(CapMode::Atomic(ord))
            }
            _ => Err(ParseError {
                message: format!("unknown capability '{s}'"),
                span,
            }),
        }
    }

    fn parse_region_block(&mut self) -> Result<RegionId, ParseError> {
        self.expect(TokKind::LBrace)?;
        let mut nodes = Vec::new();
        let mut hints = Vec::new();
        let term;

        let mut term_at;
        loop {
            term_at = self.cur().span;
            if self.is_kw("return") {
                self.bump();
                self.expect(TokKind::LParen)?;
                let mut exprs = Vec::new();
                while self.cur().kind != TokKind::RParen {
                    exprs.push(self.parse_expr()?);
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(TokKind::RParen)?;
                term = Terminator::Return(exprs);
                break;
            } else if self.is_kw("yield") {
                self.bump();
                let mut items = Vec::new();
                if self.cur().kind == TokKind::LParen {
                    self.bump();
                    while self.cur().kind != TokKind::RParen {
                        if matches!(self.cur().kind, TokKind::Ident(_))
                            && *self.peek_kind(1) == TokKind::Eq
                        {
                            let (k, _) = self.expect_ident()?;
                            self.bump(); // =
                            let e = self.parse_expr()?;
                            items.push((Some(k), e));
                        } else {
                            let e = self.parse_expr()?;
                            items.push((None, e));
                        }
                        if self.cur().kind == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(TokKind::RParen)?;
                } else {
                    items.push((None, self.parse_expr()?));
                }
                term = Terminator::Yield(items);
                break;
            } else if self.is_kw("hint") {
                hints.push(self.parse_hint()?);
            } else {
                let nid = self.parse_binding_stmt(&mut nodes)?;
                nodes.push(nid);
            }
        }

        self.expect(TokKind::RBrace)?;
        let rid = self.module.alloc_region(Region { nodes, hints, term, term_at: WrittenAt(term_at) });
        Ok(rid)
    }

    fn parse_hint(&mut self) -> Result<Hint, ParseError> {
        let span = self.expect_kw("hint")?;
        self.expect(TokKind::Dot)?;
        let (kind, kspan) = self.expect_ident()?;
        self.expect(TokKind::LParen)?;
        let hint = match kind.as_str() {
            "prefetch" => {
                let (slice, _) = self.expect_ident()?;
                self.expect(TokKind::Comma)?;
                let distance = self.expect_uint()?;
                if !(1..=u32::MAX as u64).contains(&distance) {
                    return Err(self.err("prefetch distance must be a positive u32"));
                }
                Hint::Prefetch { slice, distance: distance as u32, span }
            }
            "strategy" => {
                self.expect_kw("cpu")?;
                self.expect(TokKind::Eq)?;
                let (name, pos) = self.expect_ident()?;
                let strategy = match name.as_str() {
                    "default" => CpuStrategy::Default,
                    "serial" => CpuStrategy::Serial,
                    "split" => CpuStrategy::Split,
                    _ => return Err(ParseError {
                        message: "expected default, serial or split".into(),
                        span: pos,
                    }),
                };
                let mut size = |key| -> Result<u32, ParseError> {
                    self.expect(TokKind::Comma)?;
                    self.expect_kw(key)?;
                    self.expect(TokKind::Eq)?;
                    let value = self.expect_uint()?;
                    u32::try_from(value).ok().filter(|n| *n > 0).ok_or_else(|| ParseError {
                        message: format!("{key} must be a positive u32"),
                        span,
                    })
                };
                let rule = CpuRule { strategy, dim: size("dim")?, rows: size("rows")? };
                Hint::Strategy { rule, span }
            }
            "typical_range" => {
                let expr = self.parse_expr()?;
                self.expect(TokKind::Comma)?;
                let lo = self.expect_uint()?;
                self.expect(TokKind::DotDot)?;
                let hi = self.expect_uint()?;
                Hint::TypicalRange { expr, lo, hi, span }
            }
            "volume" => {
                let expr = self.parse_expr()?;
                self.expect(TokKind::Comma)?;
                let lo = self.expect_uint()?;
                self.expect(TokKind::DotDot)?;
                let hi = self.expect_uint()?;
                let (mut typical, mut name) = (None, None);
                while self.cur().kind == TokKind::Comma {
                    self.bump();
                    let (key, kspan) = self.expect_ident()?;
                    let repeated = match key.as_str() {
                        "typical" => typical.is_some(),
                        "name" => name.is_some(),
                        _ => {
                            return Err(ParseError {
                                message: format!("unknown hint.volume field '{key}' (expected 'typical' or 'name')"),
                                span: kspan,
                            });
                        }
                    };
                    if repeated {
                        return Err(ParseError { message: format!("repeated hint.volume field '{key}'"), span: kspan });
                    }
                    self.expect(TokKind::Eq)?;
                    if key == "typical" {
                        typical = Some(self.expect_uint()?);
                    } else {
                        let nspan = self.cur().span;
                        let n = self.expect_string()?;
                        if !is_magnitude_name(&n) {
                            return Err(ParseError {
                                message: format!(
                                    "hint.volume name \"{n}\" must be a letter or '_' followed by letters, digits or '_'"
                                ),
                                span: nspan,
                            });
                        }
                        name = Some(n);
                    }
                }
                if lo > hi || typical.is_some_and(|t| t < lo || t > hi) {
                    return Err(ParseError {
                        message: format!(
                            "hint.volume needs lo <= typical <= hi (got {lo}..{hi}, typical = {typical:?})"
                        ),
                        span,
                    });
                }
                Hint::Volume { expr, lo, hi, typical, name, span }
            }
            "selectivity" => {
                let (field, _) = self.expect_ident()?;
                self.expect(TokKind::Comma)?;
                let prob = self.expect_float()?;
                Hint::Selectivity { field, prob, span }
            }
            "likely" => {
                let expr = self.parse_expr()?;
                self.expect(TokKind::Comma)?;
                let prob = self.expect_float()?;
                Hint::Likely { expr, prob, span }
            }
            "inline" => Hint::Inline { span },
            _ => {
                return Err(ParseError {
                    message: format!("unknown hint kind 'hint.{kind}'"),
                    span: kspan,
                })
            }
        };
        self.expect(TokKind::RParen)?;
        Ok(hint)
    }

    fn parse_binding_stmt(&mut self, nodes: &mut Vec<NodeId>) -> Result<NodeId, ParseError> {
        let span = self.cur().span;
        let mut bindings = Vec::new();
        if self.cur().kind == TokKind::LParen {
            self.bump();
            while self.cur().kind != TokKind::RParen {
                let (id, _) = self.expect_ssa_id()?;
                bindings.push(id);
                if self.cur().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(TokKind::RParen)?;
        } else {
            let (id, _) = self.expect_ssa_id()?;
            bindings.push(id);
        }
        self.expect(TokKind::Eq)?;
        if self.is_kw("slice") && *self.peek_kind(1) == TokKind::Dot
            && matches!(self.peek_kind(2), TokKind::Ident(op) if op == "slack")
        {
            if bindings.len() != 2 {
                return Err(self.err("slice.slack binds (capacity, remaining)"));
            }
            self.bump();
            self.bump();
            self.bump();
            self.expect(TokKind::LParen)?;
            let slice = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let used = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            let capacity = bindings.remove(0);
            nodes.push(self.module.alloc_node(Node {
                bindings: vec![capacity.clone()],
                kind: NodeKind::SliceLen { slice },
                span,
            }));
            return Ok(self.module.alloc_node(Node {
                bindings,
                kind: NodeKind::PrimOp {
                    name: "u64.sub".into(),
                    sem: Some(OpSem::Int(IntSem::Sat)),
                    args: vec![Expr::Var(capacity), used],
                },
                span,
            }));
        }
        let kind = self.parse_node_expr()?;
        Ok(self.module.alloc_node(Node {
            bindings,
            kind,
            span,
        }))
    }

    // A qualified primitive ends in an argument list. A field projection
    // can instead be followed by the tuple of names of the next binding.
    fn starts_projection(&self) -> bool {
        if matches!(self.cur().kind, TokKind::SsaId(_)) {
            return true;
        }
        if !matches!(self.cur().kind, TokKind::Ident(_)) {
            return false;
        }
        let mut i = 1;
        while *self.peek_kind(i) == TokKind::Dot && matches!(self.peek_kind(i + 1), TokKind::Ident(_)) {
            i += 2;
        }
        match self.peek_kind(i) {
            TokKind::LBracket => true,
            TokKind::LAngle | TokKind::Str(_) => false,
            TokKind::LParen if i > 1 => {
                i += 1;
                while matches!(self.peek_kind(i), TokKind::SsaId(_)) {
                    i += 1;
                    if *self.peek_kind(i) == TokKind::RParen {
                        return *self.peek_kind(i + 1) == TokKind::Eq;
                    }
                    if *self.peek_kind(i) != TokKind::Comma {
                        break;
                    }
                    i += 1;
                }
                false
            }
            _ => i > 1,
        }
    }

    /// Las regiones de una llamada, `<R, S>`, si las lleva.
    fn parse_region_args(&mut self) -> Result<Vec<String>, ParseError> {
        let mut regions = Vec::new();
        if self.cur().kind == TokKind::LAngle {
            self.bump();
            while self.cur().kind != TokKind::RAngle {
                regions.push(self.expect_ident()?.0);
                if self.cur().kind != TokKind::Comma {
                    break;
                }
                self.bump();
            }
            self.expect(TokKind::RAngle)?;
        }
        Ok(regions)
    }

    /// Los tokens que presta una llamada, `lend(%s, ...)`, si los lleva.
    fn parse_lend(&mut self) -> Result<Vec<Expr>, ParseError> {
        if self.is_kw("lend") && *self.peek_kind(1) == TokKind::LParen {
            self.bump();
            return self.parse_paren_expr_list();
        }
        Ok(Vec::new())
    }

    fn parse_node_expr(&mut self) -> Result<NodeKind, ParseError> {
        if self.starts_projection() {
            let Expr::Field(base, field) = self.parse_expr()? else {
                return Err(self.err("expected a field projection"));
            };
            return Ok(NodeKind::FieldGet { base: *base, field });
        }
        if self.is_kw("foreign") {
            self.bump();
            self.expect(TokKind::Dot)?;
            self.expect_kw("call")?;
            let abi = self.expect_string()?;
            let (callee, _) = self.expect_ident()?;
            let region_args = self.parse_region_args()?;
            let args = self.parse_paren_expr_list()?;
            let lend = self.parse_lend()?;
            return Ok(NodeKind::ForeignCall { abi, callee, region_args, args, lend });
        }
        if self.is_kw("io") {
            self.bump();
            self.expect(TokKind::Dot)?;
            let (name, nspan) = self.expect_ident()?;
            let op = IoOp::from_name(&name)
                .ok_or_else(|| ParseError { message: format!("unknown I/O operation `io.{name}`"), span: nspan })?;
            let mut regions = Vec::new();
            if op.regions() > 0 {
                self.expect(TokKind::LAngle)?;
                regions.push(self.expect_ident()?.0);
                for _ in 1..op.regions() {
                    self.expect(if op == IoOp::Stream { TokKind::Comma } else { TokKind::Arrow })?;
                    regions.push(self.expect_ident()?.0);
                }
                while op == IoOp::Stream && regions.len() < 5 && matches!(self.cur().kind, TokKind::Comma) {
                    self.bump();
                    regions.push(self.expect_ident()?.0);
                }
                self.expect(TokKind::RAngle)?;
            }
            let args = self.parse_paren_expr_list()?;
            // `io.write` lleva, si se quiere, el token de la región del búfer.
            let with_token = op == IoOp::Write && args.len() == 4;
            let stream = op == IoOp::Stream && args.len() >= op.arity();
            if args.len() != op.arity() && !with_token && !stream {
                let least = if op == IoOp::Stream { "at least " } else { "" };
                return Err(ParseError {
                    message: format!("`io.{name}` takes {least}{} argument(s), got {}", op.arity(), args.len()),
                    span: nspan,
                });
            }
            return Ok(NodeKind::Io { op, regions, args });
        }
        if self.is_kw("contract") {
            return self.parse_contract();
        }
        if self.is_kw("alt") {
            return self.parse_alt();
        }
        if self.is_kw("variant") {
            return self.parse_variant();
        }
        if self.is_kw("gamma") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            self.expect_kw("then")?;
            self.expect(TokKind::Eq)?;
            let then_region = self.parse_region_block()?;
            self.expect(TokKind::Comma)?;
            self.expect_kw("else")?;
            self.expect(TokKind::Eq)?;
            let else_region = self.parse_region_block()?;
            self.expect(TokKind::RParen)?;
            return Ok(NodeKind::Gamma {
                cond,
                then_region,
                else_region,
            });
        }
        if self.is_kw("par_map_reduce") {
            return self.parse_par_map_reduce();
        }
        if self.is_kw("par_map") {
            return self.parse_par_map();
        }
        if self.is_kw("par_compact") {
            return self.parse_par_compact();
        }
        if self.is_kw("par_for") {
            return self.parse_par_for();
        }
        if self.is_kw("par_blocks") {
            return self.parse_par_blocks();
        }
        if self.is_kw("fold") {
            return self.parse_fold();
        }
        if self.is_kw("theta_seq") {
            return self.parse_theta_seq();
        }
        if self.is_kw("theta_while") {
            return self.parse_theta_while();
        }
        if self.is_kw("cast") {
            self.bump();
            self.expect(TokKind::LAngle)?;
            let target_ty = self.parse_type_expr()?;
            self.expect(TokKind::RAngle)?;
            self.expect(TokKind::LParen)?;
            let value = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            return Ok(NodeKind::Cast { target_ty, value });
        }
        if self.is_kw("load") {
            self.bump();
            self.expect(TokKind::LAngle)?;
            let (region, _) = self.expect_ident()?;
            self.expect(TokKind::RAngle)?;
            self.expect(TokKind::LParen)?;
            let slice = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let index = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let state = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            return Ok(NodeKind::Load {
                region,
                slice,
                index,
                state,
            });
        }
        if self.is_kw("store") {
            self.bump();
            self.expect(TokKind::LAngle)?;
            let (region, _) = self.expect_ident()?;
            self.expect(TokKind::RAngle)?;
            self.expect(TokKind::LParen)?;
            let slice = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let index = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let value = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let state = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            return Ok(NodeKind::Store {
                region,
                slice,
                index,
                value,
                state,
            });
        }
        if self.is_kw("atomic") && *self.peek_kind(1) == TokKind::Dot {
            self.bump();
            self.bump();
            let (sub, sspan) = self.expect_ident()?;
            let op = match sub.as_str() {
                "add" => Some(AtomicOp::Add),
                "min" => Some(AtomicOp::Min),
                "max" => Some(AtomicOp::Max),
                "xchg" => Some(AtomicOp::Xchg),
                "cas" => None,
                _ => {
                    return Err(ParseError {
                        message: format!("unknown atomic op 'atomic.{sub}'"),
                        span: sspan,
                    })
                }
            };
            self.expect(TokKind::LAngle)?;
            let (region, _) = self.expect_ident()?;
            self.expect(TokKind::Comma)?;
            let ord = self.parse_atomic_ord()?;
            self.expect(TokKind::RAngle)?;
            let mut args = self.parse_paren_expr_list()?;
            return match op {
                Some(op) => {
                    let [slice, index, value, state]: [Expr; 4] = args.try_into().map_err(|a: Vec<Expr>| ParseError {
                        message: format!("`atomic.{sub}` takes 4 operands (slice, index, value, state), got {}", a.len()),
                        span: sspan,
                    })?;
                    Ok(NodeKind::AtomicRmw { op, region, ord, slice, index, value, state })
                }
                None => {
                    if args.len() != 5 {
                        return Err(ParseError {
                            message: format!(
                                "`atomic.cas` takes 5 operands (slice, index, expected, new, state), got {}",
                                args.len()
                            ),
                            span: sspan,
                        });
                    }
                    let state = args.pop().unwrap();
                    let new = args.pop().unwrap();
                    let expected = args.pop().unwrap();
                    let index = args.pop().unwrap();
                    let slice = args.pop().unwrap();
                    Ok(NodeKind::AtomicCas { region, ord, slice, index, expected, new, state })
                }
            };
        }
        if self.is_kw("region") {
            self.bump();
            self.expect(TokKind::Dot)?;
            let (sub, sspan) = self.expect_ident()?;
            match sub.as_str() {
                "alloc" => {
                    self.expect(TokKind::LAngle)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let len = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let elem_ty = self.parse_type_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionAlloc {
                        region,
                        len,
                        elem_ty,
                    });
                }
                "split" => {
                    self.expect(TokKind::LAngle)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    let (left, _) = self.expect_ident()?;
                    self.expect(TokKind::Comma)?;
                    let (right, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let slice = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let at = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionSplit {
                        region,
                        left,
                        right,
                        slice,
                        at,
                        state,
                    });
                }
                "freeze" => {
                    self.expect(TokKind::LAngle)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    let (frozen, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let slice = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionFreeze {
                        region,
                        frozen,
                        slice,
                        state,
                    });
                }
                "bytes" => {
                    self.expect(TokKind::LAngle)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let span = self.cur().span;
                    let text = self.expect_string()?;
                    self.expect(TokKind::RParen)?;
                    let data = unescape(&text).map_err(|message| ParseError { message, span })?;
                    return Ok(NodeKind::RegionBytes { region, data });
                }
                "view" => {
                    self.expect(TokKind::LAngle)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    let (view, _) = self.expect_ident()?;
                    self.expect(TokKind::Comma)?;
                    let elem_ty = self.parse_type_expr()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let slice = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionView { region, view, elem_ty, slice, state });
                }
                "unview" => {
                    self.expect(TokKind::LAngle)?;
                    let (view, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionUnview { view, region, state });
                }
                "join" => {
                    self.expect(TokKind::LAngle)?;
                    let (left, _) = self.expect_ident()?;
                    self.expect(TokKind::Comma)?;
                    let (right, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    let (region, _) = self.expect_ident()?;
                    self.expect(TokKind::RAngle)?;
                    self.expect(TokKind::LParen)?;
                    let left_state = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let right_state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionJoin {
                        left,
                        right,
                        region,
                        left_state,
                        right_state,
                    });
                }
                "escape" => {
                    self.expect(TokKind::LParen)?;
                    let (from_region, _) = self.expect_ident()?;
                    self.expect(TokKind::Arrow)?;
                    self.expect_kw("world")?;
                    self.expect(TokKind::Comma)?;
                    let state = self.parse_expr()?;
                    self.expect(TokKind::Comma)?;
                    let world_state = self.parse_expr()?;
                    self.expect(TokKind::RParen)?;
                    return Ok(NodeKind::RegionEscape {
                        from_region,
                        state,
                        world_state,
                    });
                }
                _ => {
                    return Err(ParseError {
                        message: format!("unknown region op 'region.{sub}'"),
                        span: sspan,
                    })
                }
            }
        }
        if self.is_kw("call") {
            self.bump();
            let callee = self.parse_qname()?;
            let region_args = self.parse_region_args()?;
            let args = self.parse_paren_expr_list()?;
            let lend = self.parse_lend()?;
            return Ok(NodeKind::Call {
                callee,
                region_args,
                args,
                lend,
            });
        }
        if self.is_kw("slice") && *self.peek_kind(1) == TokKind::Dot {
            self.bump();
            self.bump();
            if self.is_kw("sub") {
                self.bump();
                self.expect(TokKind::LParen)?;
                let slice = self.parse_expr()?;
                self.expect(TokKind::Comma)?;
                let at = self.parse_expr()?;
                self.expect(TokKind::Comma)?;
                let len = self.parse_expr()?;
                self.expect(TokKind::RParen)?;
                return Ok(NodeKind::SliceSub { slice, at, len });
            }
            self.expect_kw("len")?;
            self.expect(TokKind::LParen)?;
            let slice = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            return Ok(NodeKind::SliceLen { slice });
        }

        // Const literal: `0.0:f64<ieee754>`
        if matches!(self.cur().kind, TokKind::UInt(_) | TokKind::Float(_))
            || self.is_kw("true")
            || self.is_kw("false")
        {
            let lit = self.parse_literal()?;
            self.expect(TokKind::Colon)?;
            let ty = self.parse_type_expr()?;
            return Ok(NodeKind::Const { lit, ty });
        }

        // PrimOp: `f64.mul<reassoc(ulp=4)>(%a, %b)` or `select(%c, %a, %b)`
        let name = self.parse_qname()?;
        let sem = if self.cur().kind == TokKind::LAngle {
            self.bump();
            let op_sem = if self.is_kw("wrap") || self.is_kw("trap") || self.is_kw("sat") {
                OpSem::Int(self.parse_int_sem()?)
            } else {
                OpSem::Float(self.parse_float_sem()?)
            };
            self.expect(TokKind::RAngle)?;
            Some(op_sem)
        } else {
            None
        };
        let args = self.parse_paren_expr_list()?;
        Ok(NodeKind::PrimOp { name, sem, args })
    }

    fn parse_contract(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("contract")?;
        self.expect(TokKind::LAngle)?;
        let (tag_s, span) = self.expect_ident()?;
        let tag = match tag_s.as_str() {
            "claim" => EpistemicTag::Claim,
            "guarded" => EpistemicTag::Guarded,
            "proven" => EpistemicTag::Proven,
            _ => {
                return Err(ParseError {
                    message: format!("unknown epistemic tag '{tag_s}'"),
                    span,
                })
            }
        };
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        self.expect_kw("pred")?;
        self.expect(TokKind::Eq)?;
        let pred = self.parse_pred_expr()?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("fast")?;
        self.expect(TokKind::Eq)?;
        let fast = self.parse_region_block()?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("fallback")?;
        self.expect(TokKind::Eq)?;
        let fallback = self.parse_region_block()?;
        let cert = if self.cur().kind == TokKind::Comma {
            self.bump();
            self.expect_kw("cert")?;
            self.expect(TokKind::Eq)?;
            Some(self.expect_string()?)
        } else {
            None
        };
        self.expect(TokKind::RParen)?;
        Ok(NodeKind::Contract {
            tag,
            pred,
            fast,
            fallback,
            cert,
        })
    }

    fn parse_alt(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("alt")?;
        self.expect(TokKind::LParen)?;
        let mut branches = Vec::new();
        loop {
            branches.push(self.parse_region_block()?);
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::Pipe)?;
        self.expect_kw("equiv")?;
        self.expect(TokKind::Eq)?;
        let (scheme_s, sspan) = self.expect_ident()?;
        let equiv = match scheme_s.as_str() {
            "layout_free_equiv" => EquivScheme::LayoutFreeEquiv,
            "loop_fusion" => EquivScheme::LoopFusion,
            "smt_cert" => {
                self.expect(TokKind::LParen)?;
                let c = self.expect_string()?;
                self.expect(TokKind::RParen)?;
                EquivScheme::SmtCert(c)
            }
            _ => {
                return Err(ParseError {
                    message: format!("unknown equiv scheme '{scheme_s}'"),
                    span: sspan,
                })
            }
        };
        let select = if self.cur().kind == TokKind::Comma {
            self.bump();
            self.expect_kw("select")?;
            self.expect(TokKind::Eq)?;
            Some(self.parse_alt_select()?)
        } else {
            None
        };
        self.expect(TokKind::RParen)?;
        Ok(NodeKind::Alt { branches, equiv, select })
    }

    /// `variant(when c => { ... }, ..., else => { ... } | select = once|per_call)`.
    fn parse_variant(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("variant")?;
        self.expect(TokKind::LParen)?;
        let mut arms = Vec::new();
        let otherwise = loop {
            if self.is_kw("else") {
                self.bump();
                self.expect_fat_arrow()?;
                break self.parse_region_block()?;
            }
            if !self.is_kw("when") {
                return Err(self.err(format!(
                    "expected `when <condition> => {{ ... }}` or `else => {{ ... }}` in `variant` (the `else` branch is required), found {:?}",
                    self.cur().kind
                )));
            }
            self.bump();
            let cond = self.parse_bool_expr()?;
            self.expect_fat_arrow()?;
            arms.push((cond, self.parse_region_block()?));
            self.expect(TokKind::Comma)?;
        };
        if arms.is_empty() {
            return Err(self.err("`variant` needs at least one `when` branch before `else`"));
        }
        self.expect(TokKind::Pipe)?;
        self.expect_kw("select")?;
        self.expect(TokKind::Eq)?;
        let (mode, span) = self.expect_ident()?;
        let once = match mode.as_str() {
            "once" => true,
            "per_call" => false,
            _ => {
                return Err(ParseError {
                    message: format!("unknown `variant` selection '{mode}' (expected once or per_call)"),
                    span,
                })
            }
        };
        self.expect(TokKind::RParen)?;
        Ok(NodeKind::Variant { arms, otherwise, once })
    }

    /// `=>` (el lexer da `=` y `>`).
    fn expect_fat_arrow(&mut self) -> Result<(), ParseError> {
        self.expect(TokKind::Eq)?;
        self.expect(TokKind::RAngle)?;
        Ok(())
    }

    /// `if c1 then i1 else if c2 then i2 else d`.
    fn parse_alt_select(&mut self) -> Result<AltSelect, ParseError> {
        let mut arms = Vec::new();
        loop {
            self.expect_kw("if")?;
            let cond = self.parse_bool_expr()?;
            self.expect_kw("then")?;
            let i = self.expect_uint()?;
            arms.push((cond, i as usize));
            self.expect_kw("else")?;
            if !self.is_kw("if") {
                let default = self.expect_uint()? as usize;
                return Ok(AltSelect { arms, default });
            }
        }
    }

    /// `par_compact<R_in, R_out>(in = (x, s), out = (o, t)) |%i, %v| { ... }`
    fn parse_par_compact(&mut self) -> Result<NodeKind, ParseError> {
        let NodeKind::ParMap {
            in_region,
            out_region,
            in_slice,
            in_state,
            out_slice,
            out_state,
            idx_var,
            elem_var,
            body,
        } = self.parse_map_like("par_compact")?
        else {
            unreachable!()
        };
        Ok(NodeKind::ParCompact {
            in_region,
            out_region,
            in_slice,
            in_state,
            out_slice,
            out_state,
            idx_var,
            elem_var,
            body,
        })
    }

    fn parse_par_map(&mut self) -> Result<NodeKind, ParseError> {
        self.parse_map_like("par_map")
    }

    /// Cabecera y cuerpo de `par_map` y `par_compact` (devuelve un `ParMap`).
    fn parse_map_like(&mut self, kw: &str) -> Result<NodeKind, ParseError> {
        self.expect_kw(kw)?;
        self.expect(TokKind::LAngle)?;
        let (in_region, _) = self.expect_ident()?;
        self.expect(TokKind::Comma)?;
        let (out_region, _) = self.expect_ident()?;
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        let (in_slice, in_state, out_slice, out_state) = self.parse_in_out_args()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Comma)?;
        let (elem_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ParMap {
            in_region,
            out_region,
            in_slice,
            in_state,
            out_slice,
            out_state,
            idx_var,
            elem_var,
            body,
        })
    }

    /// `par_for<R_out>(out = (slice, state)) |%i| { ... yield v }`
    fn parse_par_for(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("par_for")?;
        self.expect(TokKind::LAngle)?;
        let (out_region, _) = self.expect_ident()?;
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        self.expect_kw("out")?;
        self.expect(TokKind::Eq)?;
        self.expect(TokKind::LParen)?;
        let out_slice = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        let out_state = self.parse_expr()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ParFor {
            out_region,
            out_slice,
            out_state,
            idx_var,
            body,
        })
    }

    /// `par_blocks<R -> B, ...>(count = n, out = (slice, state, size)) |%b, (%yb, %tb)| { ... }`;
    /// con varias salidas, `out = ((y1, s1, w1), (y2, s2, w2))` y un par de nombres por cada una.
    fn parse_par_blocks(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("par_blocks")?;
        self.expect(TokKind::LAngle)?;
        let mut regions = Vec::new();
        loop {
            let (region, _) = self.expect_ident()?;
            self.expect(TokKind::Arrow)?;
            regions.push((region, self.expect_ident()?.0));
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        self.expect_kw("count")?;
        self.expect(TokKind::Eq)?;
        let count = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("out")?;
        self.expect(TokKind::Eq)?;
        let several = self.cur().kind == TokKind::LParen && *self.peek_kind(1) == TokKind::LParen;
        if several {
            self.bump();
        }
        let mut outs = Vec::new();
        for (k, (region, block)) in regions.into_iter().enumerate() {
            if k > 0 {
                self.expect(TokKind::Comma)?;
            }
            self.expect(TokKind::LParen)?;
            let slice = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let state = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let size = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            outs.push(BlockOut { region, block, slice, state, size, slice_var: String::new(), state_var: String::new() });
        }
        if several {
            self.expect(TokKind::RParen)?;
        }
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        for o in &mut outs {
            self.expect(TokKind::Comma)?;
            self.expect(TokKind::LParen)?;
            o.slice_var = self.expect_ssa_id()?.0;
            self.expect(TokKind::Comma)?;
            o.state_var = self.expect_ssa_id()?.0;
            self.expect(TokKind::RParen)?;
        }
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ParBlocks { count, outs, idx_var, body })
    }

    /// `fold<op, T>(start..end, init = e) |%d| { ... yield v }`, con `lend(%t, ...)` tras el
    /// paréntesis si el cuerpo lee regiones que la función también escribe.
    fn parse_fold(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("fold")?;
        self.expect(TokKind::LAngle)?;
        let op = self.parse_reduce_op()?;
        self.expect(TokKind::Comma)?;
        let acc_ty = self.parse_type_expr()?;
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        let start = self.parse_expr()?;
        self.expect(TokKind::DotDot)?;
        let end = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("init")?;
        self.expect(TokKind::Eq)?;
        let init = self.parse_expr()?;
        self.expect(TokKind::RParen)?;
        let lend = self.parse_lend()?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::Fold {
            op,
            acc_ty,
            start,
            end,
            init,
            idx_var,
            body,
            lend,
        })
    }

    fn parse_par_map_reduce(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("par_map_reduce")?;
        self.expect(TokKind::LAngle)?;
        let (in_region, _) = self.expect_ident()?;
        self.expect(TokKind::Comma)?;
        let (out_region, _) = self.expect_ident()?;
        self.expect(TokKind::Comma)?;
        let op = self.parse_reduce_op()?;
        self.expect(TokKind::Comma)?;
        let acc_ty = self.parse_type_expr()?;
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        let (in_slice, in_state, out_slice, out_state) = self.parse_in_out_args()?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("init")?;
        self.expect(TokKind::Eq)?;
        let init = self.parse_expr()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Comma)?;
        let (elem_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ParMapReduce {
            in_region,
            out_region,
            op,
            acc_ty,
            in_slice,
            in_state,
            out_slice,
            out_state,
            init,
            idx_var,
            elem_var,
            body,
        })
    }

    /// `init = e` o, con varios acumuladores, `init = (e_1, ..., e_k)`.
    fn parse_inits(&mut self) -> Result<Vec<Expr>, ParseError> {
        self.expect_kw("init")?;
        self.expect(TokKind::Eq)?;
        if self.cur().kind != TokKind::LParen {
            return Ok(vec![self.parse_expr()?]);
        }
        self.bump();
        let mut v = vec![self.parse_expr()?];
        while self.cur().kind == TokKind::Comma {
            self.bump();
            v.push(self.parse_expr()?);
        }
        self.expect(TokKind::RParen)?;
        Ok(v)
    }

    /// `%a` o `(%a_1, ..., %a_k)`, tantas variables como valores iniciales.
    fn parse_acc_vars(&mut self, what: &str, n: usize) -> Result<Vec<String>, ParseError> {
        let v = if self.cur().kind == TokKind::LParen {
            self.bump();
            let mut v = vec![self.expect_ssa_id()?.0];
            while self.cur().kind == TokKind::Comma {
                self.bump();
                v.push(self.expect_ssa_id()?.0);
            }
            self.expect(TokKind::RParen)?;
            v
        } else {
            vec![self.expect_ssa_id()?.0]
        };
        if v.len() != n {
            return Err(self.err(format!(
                "`{what}` has {n} initial value(s) but {} accumulator variable(s)",
                v.len()
            )));
        }
        Ok(v)
    }

    fn parse_theta_while(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("theta_while")?;
        self.expect(TokKind::LParen)?;
        self.expect_kw("max")?;
        self.expect(TokKind::Eq)?;
        let max = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        let inits = self.parse_inits()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Comma)?;
        let acc_vars = self.parse_acc_vars("theta_while", inits.len())?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body })
    }

    fn parse_theta_seq(&mut self) -> Result<NodeKind, ParseError> {
        self.expect_kw("theta_seq")?;
        self.expect(TokKind::LAngle)?;
        let (in_region, _) = self.expect_ident()?;
        self.expect(TokKind::Comma)?;
        let (out_region, _) = self.expect_ident()?;
        self.expect(TokKind::RAngle)?;
        self.expect(TokKind::LParen)?;
        let (in_slice, in_state, out_slice, out_state) = self.parse_in_out_args()?;
        self.expect(TokKind::Comma)?;
        // `spans = src`: cada vuelta escribe un tramo (copia de `src` y de lo ya escrito).
        let spans = if self.is_kw("spans") {
            self.expect_kw("spans")?;
            self.expect(TokKind::Eq)?;
            let e = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            Some(e)
        } else {
            None
        };
        // `segment = (L, %j)`: acumuladores reiniciados cada `L` elementos.
        let segment = if self.is_kw("segment") {
            self.expect_kw("segment")?;
            self.expect(TokKind::Eq)?;
            self.expect(TokKind::LParen)?;
            let len = self.parse_expr()?;
            self.expect(TokKind::Comma)?;
            let (j, _) = self.expect_ssa_id()?;
            self.expect(TokKind::RParen)?;
            self.expect(TokKind::Comma)?;
            Some((len, j))
        } else {
            None
        };
        let inits = self.parse_inits()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Pipe)?;
        let (idx_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Comma)?;
        let acc_vars = self.parse_acc_vars("theta_seq", inits.len())?;
        self.expect(TokKind::Comma)?;
        let (elem_var, _) = self.expect_ssa_id()?;
        self.expect(TokKind::Pipe)?;
        let body = self.parse_region_block()?;
        Ok(NodeKind::ThetaSeq {
            in_region,
            out_region,
            in_slice,
            in_state,
            out_slice,
            out_state,
            spans,
            segment,
            inits,
            idx_var,
            acc_vars,
            elem_var,
            body,
        })
    }

    fn parse_in_out_args(&mut self) -> Result<(Expr, Expr, Expr, Expr), ParseError> {
        self.expect_kw("in")?;
        self.expect(TokKind::Eq)?;
        self.expect(TokKind::LParen)?;
        let in_slice = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        let in_state = self.parse_expr()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Comma)?;
        self.expect_kw("out")?;
        self.expect(TokKind::Eq)?;
        self.expect(TokKind::LParen)?;
        let out_slice = self.parse_expr()?;
        self.expect(TokKind::Comma)?;
        let out_state = self.parse_expr()?;
        self.expect(TokKind::RParen)?;
        Ok((in_slice, in_state, out_slice, out_state))
    }

    fn parse_reduce_op(&mut self) -> Result<ReduceOp, ParseError> {
        match &self.cur().kind {
            TokKind::Plus => {
                self.bump();
                Ok(ReduceOp::Add)
            }
            TokKind::Star => {
                self.bump();
                Ok(ReduceOp::Mul)
            }
            TokKind::Ident(s) => {
                let op = match s.as_str() {
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "bitand" => ReduceOp::BitAnd,
                    "bitor" => ReduceOp::BitOr,
                    "bitxor" => ReduceOp::BitXor,
                    _ => return Err(self.err(format!("unknown reduce op '{s}'"))),
                };
                self.bump();
                Ok(op)
            }
            _ => Err(self.err("expected reduce operator (+, *, min, max, bitand, bitor, bitxor)")),
        }
    }

    fn parse_pred_expr(&mut self) -> Result<PredExpr, ParseError> {
        if self.is_kw("forall") {
            self.bump();
            let (var, _) = self.expect_ident()?;
            self.expect_kw("in")?;
            let start = self.parse_expr()?;
            self.expect(TokKind::DotDot)?;
            let end = self.parse_expr()?;
            self.expect(TokKind::Colon)?;
            let body = Box::new(self.parse_bool_expr()?);
            Ok(PredExpr::ForAll {
                var,
                start,
                end,
                body,
            })
        } else {
            Ok(PredExpr::Bool(self.parse_bool_expr()?))
        }
    }

    fn parse_bool_expr(&mut self) -> Result<BoolExpr, ParseError> {
        let mut lhs = self.parse_bool_term()?;
        loop {
            if self.cur().kind == TokKind::Amp {
                self.bump();
                let rhs = self.parse_bool_term()?;
                lhs = BoolExpr::And(Box::new(lhs), Box::new(rhs));
            } else if self.cur().kind == TokKind::Pipe {
                self.bump();
                let rhs = self.parse_bool_term()?;
                lhs = BoolExpr::Or(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_bool_term(&mut self) -> Result<BoolExpr, ParseError> {
        if self.cur().kind == TokKind::Bang {
            self.bump();
            return Ok(BoolExpr::Not(Box::new(self.parse_bool_term()?)));
        }
        if self.cur().kind == TokKind::LParen {
            self.bump();
            let inner = self.parse_bool_expr()?;
            self.expect(TokKind::RParen)?;
            return Ok(inner);
        }
        // Check if this is a primitive predicate call like `f64.is_finite(...)`
        if matches!(self.cur().kind, TokKind::Ident(_)) {
            let save = self.pos;
            if let Ok(name) = self.parse_qname() {
                // In guards these are exact classification tests. Normalize
                // explicit IEEE syntax without consuming a comparison like x < y.
                if self.cur().kind == TokKind::LAngle
                    && matches!(self.peek_kind(1), TokKind::Ident(s) if s == "ieee754")
                    && *self.peek_kind(2) == TokKind::RAngle
                    && *self.peek_kind(3) == TokKind::LParen
                {
                    self.bump();
                    self.bump();
                    self.bump();
                }
                if self.cur().kind == TokKind::LParen {
                    let args = self.parse_paren_expr_list()?;
                    return Ok(BoolExpr::Prim { name, args });
                }
            }
            self.pos = save;
        }
        let left = self.parse_expr()?;
        let op = self.parse_cmp_op()?;
        let right = self.parse_expr()?;
        Ok(BoolExpr::Cmp { left, op, right })
    }

    fn parse_cmp_op(&mut self) -> Result<CmpOp, ParseError> {
        let op = match self.cur().kind {
            TokKind::EqEq => CmpOp::Eq,
            TokKind::BangEq => CmpOp::Ne,
            TokKind::LAngle => CmpOp::Lt,
            TokKind::Le => CmpOp::Le,
            TokKind::RAngle => CmpOp::Gt,
            TokKind::Ge => CmpOp::Ge,
            _ => return Err(self.err(format!("expected comparison op, found {}", self.cur().kind))),
        };
        self.bump();
        Ok(op)
    }

    fn parse_paren_expr_list(&mut self) -> Result<Vec<Expr>, ParseError> {
        self.expect(TokKind::LParen)?;
        let mut args = Vec::new();
        while self.cur().kind != TokKind::RParen {
            args.push(self.parse_expr()?);
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;
        Ok(args)
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        let mut base = match &self.cur().kind {
            TokKind::SsaId(_) => {
                let (s, _) = self.expect_ssa_id()?;
                Expr::Var(s)
            }
            TokKind::Ident(s) if s == "true" || s == "false" => {
                let lit = self.parse_literal()?;
                let ty = if self.cur().kind == TokKind::Colon {
                    self.bump();
                    Some(self.parse_type_expr()?)
                } else {
                    None
                };
                Expr::Lit(lit, ty)
            }
            TokKind::Ident(_) => {
                let (s, _) = self.expect_ident()?;
                Expr::Var(s)
            }
            TokKind::UInt(_) | TokKind::Float(_) => {
                let lit = self.parse_literal()?;
                let ty = if self.cur().kind == TokKind::Colon {
                    self.bump();
                    Some(self.parse_type_expr()?)
                } else {
                    None
                };
                Expr::Lit(lit, ty)
            }
            _ => return Err(self.err(format!("expected expression, found {}", self.cur().kind))),
        };

        loop {
            if self.cur().kind == TokKind::LBracket {
                self.bump();
                let idx = self.parse_expr()?;
                self.expect(TokKind::RBracket)?;
                base = Expr::Index(Box::new(base), Box::new(idx));
            } else if self.cur().kind == TokKind::Dot {
                self.bump();
                let (field, _) = self.expect_ident()?;
                base = Expr::Field(Box::new(base), field);
            } else {
                break;
            }
        }
        Ok(base)
    }

    fn parse_literal(&mut self) -> Result<Literal, ParseError> {
        match &self.cur().kind {
            TokKind::UInt(v) => {
                let v = *v;
                self.bump();
                Ok(Literal::UInt(v))
            }
            TokKind::Float(v) => {
                let v = *v;
                self.bump();
                Ok(Literal::Float(v))
            }
            TokKind::Ident(s) if s == "true" => {
                self.bump();
                Ok(Literal::Bool(true))
            }
            TokKind::Ident(s) if s == "false" => {
                self.bump();
                Ok(Literal::Bool(false))
            }
            _ => Err(self.err("expected literal")),
        }
    }
}

/// Los bytes de un literal de `region.bytes`: `\n`, `\r`, `\t`, `\0`, `\\`, `\"` y `\xNN`.
fn unescape(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len());
    let mut it = text.bytes();
    while let Some(c) = it.next() {
        if c != b'\\' {
            out.push(c);
            continue;
        }
        out.push(match it.next() {
            Some(b'n') => b'\n',
            Some(b'r') => b'\r',
            Some(b't') => b'\t',
            Some(b'0') => 0,
            Some(q @ (b'\\' | b'"')) => q,
            Some(b'x') => {
                let mut digit = || it.next().and_then(|d| char::from(d).to_digit(16));
                match (digit(), digit()) {
                    (Some(h), Some(l)) => (h * 16 + l) as u8,
                    _ => return Err("`\\x` needs two hexadecimal digits".into()),
                }
            }
            _ => return Err("unknown escape: use `\\n`, `\\r`, `\\t`, `\\0`, `\\\\`, `\\\"` or `\\xNN`".into()),
        });
    }
    Ok(out)
}
