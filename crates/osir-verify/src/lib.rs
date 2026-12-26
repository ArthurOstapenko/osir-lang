//! `osir-verify`: verificador de tipos, regiones, linealidad de tokens y
//! disciplina epistémica de contratos (INV-1..INV-7 de `spec/verifier-invariants.md`).
//!
//! Reglas de tipado (INV-3, `E104`):
//! - La **representación** (flotante/entero/`bool`, ancho y signo) debe coincidir
//!   exactamente en toda operación, índice, escritura y llamada.
//! - La **semántica numérica** (`ieee754`/`reassoc`/`approx`, `wrap`/`trap`/`sat`)
//!   de un valor se comprueba estrictamente en los flujos de valores: `return`,
//!   argumentos de `call`/`foreign.call`, `init`/`accum`/`next_acc` de los bucles,
//!   brazos de `select` y ramas de `gamma`/`contract`/`alt` (`E502`).
//! - La semántica de una primitiva la fija su propia anotación
//!   (`f64.mul<reassoc(ulp=4)>`): relajar la semántica es explícito en la operación.
//!   Escribir en un slice solo exige la misma representación.
//! - Un literal sin tipo adopta el tipo esperado si su valor cabe en él.

mod cascades;
mod certificates;
mod declarations;
mod lints;
mod traps;

pub use cascades::Related;
use cascades::Reported;

use osir_core::facts::{
    child_regions, collect_bound_names, collect_expr_vars, count_var_uses, for_each_expr_in_kind,
    for_each_expr_in_pred, node_binders, terminator_exprs,
};
use osir_core::printer::fmt_type;
use osir_core::*;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub module: String,
    pub function: String,
    pub node_id: Option<u32>,
    pub span: Span,
    pub message: String,
    pub expected: String,
    /// Dónde más se nota el mismo fallo, o de dónde viene.
    pub related: Vec<Related>,
    /// Errores de tipo de la misma operación que ya cuenta este.
    pub merged: usize,
    /// En qué fichero está. El verificador no lo sabe: lo pone quien leyó el texto.
    pub file: Option<String>,
}

impl Diagnostic {
    /// Un error de sintaxis (`E001`), que no es de ninguna función.
    pub fn syntax(message: String, span: Span) -> Self {
        Self {
            code: "E001",
            severity: Severity::Error,
            module: String::new(),
            function: String::new(),
            node_id: None,
            span,
            message,
            expected: String::new(),
            related: Vec::new(),
            merged: 0,
            file: None,
        }
    }

    pub fn is_syntax(&self) -> bool {
        self.code == "E001"
    }

    pub fn to_json(&self) -> String {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        };
        let nid = match self.node_id {
            Some(id) => id.to_string(),
            None => "null".to_string(),
        };
        let nodes: Vec<String> = match self.related.is_empty() {
            true => Vec::new(),
            false => {
                let ids: BTreeSet<u32> = self.related.iter().filter_map(|r| r.node_id).chain(self.node_id).collect();
                ids.iter().map(u32::to_string).collect()
            }
        };
        let spans: Vec<String> = self
            .related
            .iter()
            .map(|r| format!("{{\"what\":\"{}\",\"line\":{},\"col\":{}}}", r.what, r.span.line, r.span.col))
            .collect();
        let file = self.file.as_ref().map(|f| format!("\"file\":\"{}\",", escape_json(f))).unwrap_or_default();
        format!(
            "{{\"code\":\"{}\",\"severity\":\"{}\",\"module\":\"{}\",\"function\":\"{}\",\"node_id\":{},{file}\"span\":{{\"line\":{},\"col\":{}}},\"message\":\"{}\",\"expected\":\"{}\",\"related_nodes\":[{}],\"related_spans\":[{}]}}",
            self.code,
            sev,
            escape_json(&self.module),
            escape_json(&self.function),
            nid,
            self.span.line,
            self.span.col,
            escape_json(&self.message),
            escape_json(&self.expected),
            nodes.join(","),
            spans.join(","),
        )
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[derive(Debug, Clone)]
pub struct VerifyOutput {
    pub module: Module,
    pub diagnostics: Vec<Diagnostic>,
    /// Los `W203`, que necesitan los tipos. Los da [`VerifyOutput::lints`] con los demás avisos.
    positional_yields: Vec<Diagnostic>,
}

impl VerifyOutput {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }
}

/// Verifica el módulo y aplica la disciplina epistémica (`claim` -> `proven` o `guarded`).
///
/// Además normaliza el orden de los nodos de cada región a un orden topológico de
/// sus dependencias (el orden del texto es solo de impresión; `E101` si hay ciclo),
/// de modo que las fases posteriores pueden recorrer `Region::nodes` en orden.
pub fn verify_module(module: Module) -> VerifyOutput {
    verify_functions(module, |_| true)
}

/// Como [`verify_module`], pero de las funciones que no se piden solo se mira la firma. Es para
/// quien enseña una parte del programa mientras se escribe: no vale para generar código.
pub fn verify_functions(mut module: Module, wanted: impl Fn(&FnDecl) -> bool) -> VerifyOutput {
    let mut diags = Vec::new();
    let mod_name = module.name.clone();

    // 1. Verificar declaraciones `foreign` (Regla LAYOUT-BOUNDARY: E301).
    let type_layouts: HashMap<String, LayoutMode> = module
        .types
        .iter()
        .map(|t| (t.name.clone(), t.layout))
        .collect();

    for f in &module.foreigns {
        for (pname, pty) in &f.params {
            if contains_layout_free(pty, &type_layouts) {
                diags.push(Diagnostic {
                    code: "E301",
                    severity: Severity::Error,
                    module: mod_name.clone(),
                    function: f.name.clone(),
                    node_id: None,
                    span: f.span,
                    message: format!(
                        "Foreign parameter `{pname}` uses a `record<layout_free>` type."
                    ),
                    expected: "Convert to `record<repr_c>` before crossing a foreign boundary."
                        .to_string(),
                    related: Vec::new(),
                    merged: 0,
                    file: None,
                });
            }
        }
        for rty in &f.returns {
            if contains_layout_free(rty, &type_layouts) {
                diags.push(Diagnostic {
                    code: "E301",
                    severity: Severity::Error,
                    module: mod_name.clone(),
                    function: f.name.clone(),
                    node_id: None,
                    span: f.span,
                    message: "Foreign return type uses a `record<layout_free>` type.".to_string(),
                    expected: "Use `record<repr_c>` at foreign ABI boundaries.".to_string(),
                    related: Vec::new(),
                    merged: 0,
                    file: None,
                });
            }
        }
    }

    // 2. Nombres repetidos y tipos imposibles (E106, E107).
    declarations::check(&module, &mut diags);

    // 3. Verificar cada función.
    let mut positional_yields = Vec::new();
    let fn_count = module.functions.len();
    for fi in 0..fn_count {
        if wanted(&module.functions[fi]) {
            verify_function(&mut module, fi, &type_layouts, &mut diags, &mut positional_yields, None);
        }
    }

    VerifyOutput {
        module,
        diagnostics: diags,
        positional_yields,
    }
}

/// Qué tipo tiene cada nombre en cada región de una función, sea suyo o de fuera.
pub type RegionTypes = HashMap<RegionId, HashMap<String, TypeExpr>>;

/// Los tipos de una función, aunque tenga errores. Donde no se saben no hay tipo.
pub fn function_types(module: &mut Module, name: &str) -> RegionTypes {
    let layouts = module.types.iter().map(|t| (t.name.clone(), t.layout)).collect();
    let mut types = RegionTypes::new();
    if let Some(fi) = module.functions.iter().position(|f| f.name == name) {
        verify_function(module, fi, &layouts, &mut Vec::new(), &mut Vec::new(), Some(&mut types));
    }
    for names in types.values_mut() {
        names.retain(|_, ty| !is_error(ty));
    }
    types
}

fn contains_layout_free(ty: &TypeExpr, layouts: &HashMap<String, LayoutMode>) -> bool {
    match ty {
        TypeExpr::Named(n) => layouts.get(n) == Some(&LayoutMode::LayoutFree),
        TypeExpr::Slice { elem, .. } => contains_layout_free(elem, layouts),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Utilidades de tipos
// ---------------------------------------------------------------------------

/// Tipo centinela tras un error ya diagnosticado: no genera errores en cascada.
const ERROR_TY: &str = "<error>";

fn error_ty() -> TypeExpr {
    TypeExpr::Opaque(ERROR_TY.to_string())
}

fn is_error(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Opaque(n) if n == ERROR_TY)
}

/// Lo que puede guardar un slice `atomic(...)`: enteros de 8 a 64 bits (los que todas
/// las CPU y `cmpxchg` admiten sin llamadas a biblioteca).
fn is_atomic_elem(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { width, .. } if *width != IntWidth::W128)
}

fn ty_str(t: &TypeExpr) -> String {
    if is_error(t) {
        "<error>".to_string()
    } else {
        fmt_type(t)
    }
}

fn is_int(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { .. })
}

fn is_scalar(t: &TypeExpr) -> bool {
    matches!(
        t,
        TypeExpr::Bool | TypeExpr::Int { .. } | TypeExpr::Float { .. }
    )
}

/// Misma representación (tipo, ancho y signo), ignorando la semántica numérica.
fn same_repr(a: &TypeExpr, b: &TypeExpr) -> bool {
    match (a, b) {
        (TypeExpr::Float { width: w1, .. }, TypeExpr::Float { width: w2, .. }) => w1 == w2,
        (
            TypeExpr::Int {
                signed: s1,
                width: w1,
                ..
            },
            TypeExpr::Int {
                signed: s2,
                width: w2,
                ..
            },
        ) => s1 == s2 && w1 == w2,
        _ => a == b,
    }
}

fn int_fits(v: u64, signed: bool, width: IntWidth) -> bool {
    let bits: u32 = match width {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    };
    let value_bits = if signed { bits - 1 } else { bits };
    value_bits >= 64 || v < (1u64 << value_bits)
}

/// Un literal cabe en un tipo si se representa exactamente en él.
fn literal_fits(lit: &Literal, ty: &TypeExpr) -> bool {
    match (lit, ty) {
        (Literal::Bool(_), TypeExpr::Bool) => true,
        (Literal::UInt(v), TypeExpr::Int { signed, width, .. }) => int_fits(*v, *signed, *width),
        (Literal::UInt(v), TypeExpr::Float { width, .. }) => {
            // Enteros exactamente representables en la mantisa.
            let mantissa = match width {
                FloatWidth::F16 => 11,
                FloatWidth::F32 => 24,
                FloatWidth::F64 => 53,
            };
            *v <= (1u64 << mantissa)
        }
        (Literal::Float(_), TypeExpr::Float { .. }) => true,
        _ => false,
    }
}

fn default_lit_type(lit: &Literal) -> TypeExpr {
    match lit {
        Literal::Bool(_) => TypeExpr::Bool,
        Literal::UInt(_) => TypeExpr::u64_wrap(),
        Literal::Float(_) => TypeExpr::f64_ieee(),
    }
}

fn fmt_lit(lit: &Literal) -> String {
    match lit {
        Literal::Bool(b) => b.to_string(),
        Literal::UInt(v) => v.to_string(),
        Literal::Float(v) => format!("{v:?}"),
    }
}

fn untyped_lit(e: &Expr) -> Option<&Literal> {
    match e {
        Expr::Lit(l, None) => Some(l),
        _ => None,
    }
}

/// Tipo escalar que designa el prefijo de una primitiva (`f64.add` -> `f64`).
fn prefix_scalar(prefix: &str) -> Option<TypeExpr> {
    let int = |signed: bool, width: IntWidth| TypeExpr::Int {
        signed,
        width,
        sem: IntSem::Wrap,
    };
    let float = |width: FloatWidth| TypeExpr::Float {
        width,
        sem: FloatSem::Ieee754,
    };
    Some(match prefix {
        "f16" => float(FloatWidth::F16),
        "f32" => float(FloatWidth::F32),
        "f64" => float(FloatWidth::F64),
        "i8" => int(true, IntWidth::W8),
        "i16" => int(true, IntWidth::W16),
        "i32" => int(true, IntWidth::W32),
        "i64" => int(true, IntWidth::W64),
        "i128" => int(true, IntWidth::W128),
        "u8" => int(false, IntWidth::W8),
        "u16" => int(false, IntWidth::W16),
        "u32" => int(false, IntWidth::W32),
        "u64" => int(false, IntWidth::W64),
        "u128" => int(false, IntWidth::W128),
        "bool" => TypeExpr::Bool,
        _ => return None,
    })
}

/// Ancho del entero sin signo con los bits de un flotante (`from_bits`/`to_bits`).
fn bits_int_width(w: FloatWidth) -> IntWidth {
    match w {
        FloatWidth::F16 => IntWidth::W16,
        FloatWidth::F32 => IntWidth::W32,
        FloatWidth::F64 => IntWidth::W64,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpClass {
    /// Aritmética/lógica: el resultado tiene el tipo del prefijo.
    Arith,
    /// Predicado o comparación: el resultado es `bool`.
    Test,
}

/// Aridad y clase de las primitivas conocidas.
fn classify_op(scalar: &TypeExpr, op: &str) -> Option<(usize, OpClass)> {
    use OpClass::*;
    let cmp = matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge");
    Some(match scalar {
        TypeExpr::Float { .. } => match op {
            "sqrt" | "neg" | "abs" | "floor" | "ceil" | "exp" | "log" => (1, Arith),
            "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "pow" => (2, Arith),
            "fma" => (3, Arith),
            "is_finite" | "is_nan" | "is_inf" => (1, Test),
            _ if cmp => (2, Test),
            _ => return None,
        },
        TypeExpr::Int { .. } => match op {
            "neg" | "abs" | "not" | "popcount" | "clz" | "ctz" => (1, Arith),
            "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "and" | "or" | "xor"
            | "shl" | "shr" => (2, Arith),
            _ if cmp => (2, Test),
            _ => return None,
        },
        TypeExpr::Bool => match op {
            "not" => (1, Arith),
            "and" | "or" | "xor" => (2, Arith),
            "eq" | "ne" => (2, Test),
            _ => return None,
        },
        _ => return None,
    })
}

/// Sustituye los nombres de región de un tipo (parámetros de región de una llamada).
fn subst_regions(ty: &TypeExpr, map: &HashMap<String, String>) -> TypeExpr {
    let r = |name: &String| map.get(name).cloned().unwrap_or_else(|| name.clone());
    match ty {
        TypeExpr::Slice { region, cap, elem } => TypeExpr::Slice {
            region: r(region),
            cap: *cap,
            elem: Box::new(subst_regions(elem, map)),
        },
        TypeExpr::StateToken(region) => TypeExpr::StateToken(r(region)),
        other => other.clone(),
    }
}

fn int_ty() -> TypeExpr {
    TypeExpr::u64_wrap()
}

/// Descriptor de `io.*`: `i32<wrap>`.
fn io_fd_ty() -> TypeExpr {
    TypeExpr::Int { signed: true, width: IntWidth::W32, sem: IntSem::Wrap }
}

/// Código de error de `io.*` (0 si fue bien) y banderas de `io.open`: `u32<wrap>`.
fn io_err_ty() -> TypeExpr {
    TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap }
}

fn byte_ty() -> TypeExpr {
    TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap }
}

fn is_byte_slice(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Slice { elem, .. } if **elem == byte_ty())
}

// ---------------------------------------------------------------------------
// Verificador por función
// ---------------------------------------------------------------------------

struct FnVerifier<'a> {
    function_body: RegionId,
    module: &'a mut Module,
    fn_name: String,
    mod_name: String,
    facts: RegionFacts,
    /// Regiones conocidas en el ámbito de la función (parámetros de región,
    /// regiones de los tipos de parámetros, `world` y regiones `region.alloc`).
    known_regions: Vec<String>,
    /// Origen de la longitud de una reserva, ya sea `slice.len(x)` o una
    /// constante entera. Se restaura al abandonar la región que lo demuestra.
    len_source: HashMap<String, LenExpr>,
    layouts: &'a HashMap<String, LayoutMode>,
    diags: &'a mut Vec<Diagnostic>,
    positional_yields: &'a mut Vec<Diagnostic>,
    /// Regiones que la función puede escribir (salidas de bucles, `store`,
    /// argumentos de región de `call`, `world` si hay `foreign.call`).
    written_regions: Vec<String>,
    /// Dentro del cuerpo de un `theta_seq`: su slice de salida y su región. Leerlo
    /// (`out[i - d]`) es leer lo que el bucle ya escribió (la comprobación es en
    /// tiempo de ejecución), así que no choca con su propia escritura (`E207`).
    out_read: Option<(String, String)>,
    /// Regiones creadas con `region.alloc` en la función: memoria nueva, disjunta de
    /// cualquier otra región aunque su nodo se verifique después de la lectura.
    local_regions: HashSet<String>,
    /// `region.split<R -> R1, R2>` de toda la función: cada subregión con su región
    /// madre (para saber qué regiones se solapan aunque el nodo se verifique después).
    split_parent: HashMap<String, String>,
    /// Primera parte (`R1`) de cada `region.split<R -> R1, R2>`.
    split_left: HashSet<String>,
    /// Valores que son tamaños, los únicos que puede leer la regla `select` de `alt`.
    size_values: HashSet<String>,
    /// Nodos `variant` dentro de un bucle (`E509`).
    variants_in_loops: HashSet<u32>,
    /// `true` mientras se verifica el predicado de un `contract`.
    in_pred: bool,
    /// Regiones pendientes de `io.write_start<P>`: `P -> R` del búfer.
    pending_of: HashMap<String, String>,
    /// Vistas de `region.view<R -> V>`: `V -> R`.
    view_of: HashMap<String, String>,
    /// Regiones que presta el `fold ... lend(%t)` que se está verificando: mientras dura nadie
    /// tiene su token, así que nadie las escribe.
    lent: Vec<String>,
    /// Dentro del cuerpo de un `par_blocks`.
    in_blocks: bool,
    /// Dentro de un `par_for` de un `par_blocks`: su salida, la región y el índice. Leer `y[%i]`
    /// es leer lo que esa vuelta va a pisar.
    in_place: Option<(String, String, String)>,
    region_params: Vec<String>,
    params: HashSet<String>,
    said: Reported,
    /// Los tipos de cada región, si alguien los pide.
    types: Option<&'a mut RegionTypes>,
}

type Env = HashMap<String, TypeExpr>;
type Linear = HashSet<String>;

impl<'a> FnVerifier<'a> {
    fn emit(
        &mut self,
        code: &'static str,
        severity: Severity,
        node_id: Option<u32>,
        span: Span,
        message: impl Into<String>,
        expected: impl Into<String>,
    ) {
        let d = self.diagnostic(code, severity, node_id, span, message, expected);
        self.report(d);
    }

    fn diagnostic(
        &self,
        code: &'static str,
        severity: Severity,
        node_id: Option<u32>,
        span: Span,
        message: impl Into<String>,
        expected: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic {
            code,
            severity,
            module: self.mod_name.clone(),
            function: self.fn_name.clone(),
            node_id,
            span,
            message: message.into(),
            expected: expected.into(),
            related: Vec::new(),
            merged: 0,
            file: None,
        }
    }

    fn type_error(
        &mut self,
        nid: Option<u32>,
        span: Span,
        message: impl Into<String>,
        expected: impl Into<String>,
    ) {
        self.emit("E104", Severity::Error, nid, span, message, expected);
    }

    /// Comprueba que un valor de tipo `actual` puede fluir a una posición de tipo
    /// `expected`: misma representación y, si `strict_sem`, misma semántica numérica.
    fn expect_flow(
        &mut self,
        actual: &TypeExpr,
        expected: &TypeExpr,
        strict_sem: bool,
        nid: Option<u32>,
        span: Span,
        what: &str,
    ) -> bool {
        if is_error(actual) || is_error(expected) {
            return true;
        }
        let ok = if strict_sem {
            actual == expected
        } else {
            same_repr(actual, expected)
        };
        if !ok {
            let hint = if same_repr(actual, expected) {
                format!("Insert an explicit `cast<{}>(...)`.", ty_str(expected))
            } else {
                format!("Provide a value of type `{}`.", ty_str(expected))
            };
            self.type_error(
                nid,
                span,
                format!(
                    "{what}: found `{}`, expected `{}`.",
                    ty_str(actual),
                    ty_str(expected)
                ),
                hint,
            );
        }
        ok
    }

    /// Ejecuta `f` con los hechos de regiones aislados y devuelve los hechos con los
    /// que terminó; el estado previo se restaura.
    fn scoped<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> (T, RegionFacts) {
        let facts = self.facts.clone();
        let known = self.known_regions.clone();
        let lens = self.len_source.clone();
        let out = f(self);
        let after = std::mem::replace(&mut self.facts, facts);
        self.known_regions = known;
        self.len_source = lens;
        (out, after)
    }

    // -- Orden topológico (E101) -------------------------------------------

    /// Variables libres de un nodo: operandos, predicado y usos dentro de sus
    /// subregiones que no se ligan en ellas.
    fn node_free_vars(&self, nid: NodeId) -> HashSet<String> {
        let node = self.module.node(nid);
        let mut vars = Vec::new();
        for_each_expr_in_kind(&node.kind, &mut |e| collect_expr_vars(e, &mut vars));
        let binders: HashSet<String> = node_binders(&node.kind).into_iter().collect();
        let mut free: HashSet<String> = vars.into_iter().filter(|v| !binders.contains(v)).collect();
        for child in child_regions(&node.kind) {
            let mut bound = HashSet::new();
            collect_bound_names(self.module, child, &mut bound);
            for v in count_var_uses(self.module, child).into_keys() {
                if !bound.contains(&v) && !binders.contains(&v) {
                    free.insert(v);
                }
            }
        }
        free
    }

    /// Orden topológico estable de los nodos de la región (respeta el orden textual
    /// cuando ya es válido). Si hay un ciclo emite `E101` y conserva el orden textual.
    fn region_order(&mut self, rid: RegionId, env: &mut Env) -> Vec<NodeId> {
        let nodes = self.module.region(rid).nodes.clone();
        let n = nodes.len();
        let mut def_at: HashMap<String, usize> = HashMap::new();
        for (k, &nid) in nodes.iter().enumerate() {
            for b in &self.module.node(nid).bindings {
                def_at.entry(b.clone()).or_insert(k);
            }
        }
        let mut indeg = vec![0usize; n];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut self_loop = vec![false; n];
        for (k, &nid) in nodes.iter().enumerate() {
            let mut deps = HashSet::new();
            for v in self.node_free_vars(nid) {
                if let Some(&d) = def_at.get(&v) {
                    if d == k {
                        self_loop[k] = true;
                    } else {
                        deps.insert(d);
                    }
                }
            }
            for d in deps {
                succs[d].push(k);
                indeg[k] += 1;
            }
        }
        let mut ready: BinaryHeap<Reverse<usize>> = (0..n)
            .filter(|&k| indeg[k] == 0 && !self_loop[k])
            .map(Reverse)
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(k)) = ready.pop() {
            order.push(k);
            for &s in &succs[k] {
                indeg[s] -= 1;
                if indeg[s] == 0 && !self_loop[s] {
                    ready.push(Reverse(s));
                }
            }
        }
        if order.len() < n {
            let emitted: HashSet<usize> = order.iter().copied().collect();
            let stuck: Vec<usize> = (0..n).filter(|k| !emitted.contains(k)).collect();
            self.report_cycle(&nodes, &stuck, &succs);
            // Lo que depende del ciclo no se puede ordenar, pero tampoco está sin definir.
            env.extend(stuck.iter().flat_map(|&k| &self.module.node(nodes[k]).bindings).map(|b| (b.clone(), error_ty())));
            return nodes;
        }
        let sorted: Vec<NodeId> = order.into_iter().map(|k| nodes[k]).collect();
        if sorted != nodes {
            self.module.region_mut(rid).nodes = sorted.clone();
        }
        sorted
    }

    // -- Regiones --------------------------------------------------------------

    /// Aparte, para que verificar no cueste más cuando nadie los pide.
    #[cold]
    #[inline(never)]
    fn keep_types(&mut self, rid: RegionId, env: &Env) {
        if let Some(types) = &mut self.types {
            types.insert(rid, env.clone());
        }
    }

    /// Verifica una región y devuelve los tipos de su terminador. `term_expect` da
    /// el tipo esperado por posición (para tipar literales sin anotación).
    fn verify_region(
        &mut self,
        rid: RegionId,
        env: &mut Env,
        linear_avail: &mut Linear,
        allow_effects: bool,
        term_expect: &[TypeExpr],
    ) -> Vec<TypeExpr> {
        let mut shapes = HashSet::new();
        let mut prefetch = HashSet::new();
        let mut inline = false;
        for hint in &self.module.region(rid).hints {
            if let Hint::Inline { span } = hint
                && (rid != self.function_body || std::mem::replace(&mut inline, true))
            {
                self.emit("E104", Severity::Error, None, *span,
                    "Invalid inline hint.",
                    "Use `hint.inline()` once, at the root of the function.");
                break;
            }
            if let Hint::Prefetch { slice, distance, span } = hint
                && (rid != self.function_body || *distance == 0 || !prefetch.insert(slice)
                    || !matches!(env.get(slice), Some(TypeExpr::Slice { cap: CapMode::Shr, .. })))
            {
                self.emit("E104", Severity::Error, None, *span,
                    "Invalid prefetch hint.",
                    "Use one positive distance per shared slice at the root of the function.");
                break;
            }
            if let Hint::Strategy { rule, span } = hint
                && (rid != self.function_body
                    || !shapes.insert((rule.dim, rule.rows))
                    || shapes.len() > 64
                    || !self.module.find_function(&self.fn_name).is_some_and(|f| row_kernel(self.module, f).is_some()))
            {
                let span = *span;
                self.emit("E104", Severity::Error, None, span,
                    "Invalid or duplicate CPU strategy for this region.",
                    "Use up to 64 distinct shapes at the top of a generic reassociable row function.");
                break;
            }
        }
        let node_ids = self.region_order(rid, env);
        let mut defined_here: HashSet<String> = HashSet::new();
        let mut created_tokens: Vec<(String, Span)> = Vec::new();

        for nid in node_ids {
            let node = self.module.node(nid).clone();
            for b in &node.bindings {
                if !defined_here.insert(b.clone()) {
                    self.emit(
                        "E103",
                        Severity::Error,
                        Some(nid.0),
                        node.span,
                        format!("Duplicate SSA binding `{b}` in the same region."),
                        "Use a unique `%id` per binding.",
                    );
                }
            }

            // El cuerpo de un bucle paralelo no puede leer la salida de un `theta_seq`
            // que lo contenga (sus vueltas no van en orden).
            let par = matches!(
                node.kind,
                NodeKind::ParMap { .. }
                    | NodeKind::ParCompact { .. }
                    | NodeKind::ParMapReduce { .. }
                    | NodeKind::ParFor { .. }
                    | NodeKind::ParBlocks { .. }
            );
            let outer_out = if par { self.out_read.take() } else { None };
            let mut out_tys = self.verify_node(nid, &node, env, linear_avail, allow_effects);
            if par {
                self.out_read = outer_out;
            }
            if matches!(&node.kind, NodeKind::Call { callee, .. }
                if callee == BATCH_DOT_F32 || callee == RELU_F32)
            {
                if !allow_effects {
                    self.emit(
                        "E401", Severity::Error, Some(nid.0), node.span,
                        "Neural operations write a whole slice inside a parallel body.",
                        "Move the operation outside the parallel loop.",
                    );
                }
                if node.bindings.len() != out_tys.len() {
                    self.emit(
                        "E104", Severity::Error, Some(nid.0), node.span,
                        "Incorrect number of results from neural operation.",
                        "Bind each returned state token exactly once.",
                    );
                }
            }

            if !out_tys.iter().any(is_error) && out_tys.len() != node.bindings.len() {
                self.type_error(
                    Some(nid.0),
                    node.span,
                    format!(
                        "Node produces {} value(s) but binds {}.",
                        out_tys.len(),
                        node.bindings.len()
                    ),
                    "Bind exactly one name per produced value.",
                );
            }

            self.distrust(nid, &mut out_tys);
            for (i, b) in node.bindings.iter().enumerate() {
                let ty = out_tys.get(i).cloned().unwrap_or_else(error_ty);
                if ty.is_linear() {
                    linear_avail.insert(b.clone());
                    created_tokens.push((b.clone(), node.span));
                }
                env.insert(b.clone(), ty);
            }
        }

        // Pistas de tamaño (EPI-HINT): deben tipar como entero sin signo. Nunca añaden
        // hechos: solo se comprueba que nombran un tamaño.
        for h in self.module.region(rid).hints.clone() {
            let (Hint::TypicalRange { expr, span, .. } | Hint::Volume { expr, span, .. }) = &h else {
                continue;
            };
            let ty = match expr {
                Expr::Var(v) => env.get(v).cloned(),
                _ => None,
            };
            if !matches!(ty, Some(TypeExpr::Int { signed: false, .. })) {
                self.emit(
                    "E505",
                    Severity::Error,
                    None,
                    *span,
                    "A size hint (`hint.volume`/`hint.typical_range`) must name an unsigned integer value defined before it.",
                    "Bind the size first, e.g. `%n = slice.len(x)`, and pass `%n` to the hint.",
                );
            }
        }

        if self.types.is_some() {
            self.keep_types(rid, env);
        }

        // Terminador: consume los tokens lineales devueltos.
        let term = self.module.region(rid).term.clone();
        let term_at = self.module.region(rid).term_at.0;
        let mut ret_tys = Vec::new();
        for (i, e) in terminator_exprs(&term).into_iter().enumerate() {
            let ty = self.type_of(
                e,
                env,
                linear_avail,
                None,
                term_at,
                true,
                term_expect.get(i),
            );
            // Un literal sin tipo que tomó el esperado (el de la otra rama) se anota.
            if untyped_lit(e).is_some() && term_expect.get(i) == Some(&ty) {
                self.annotate_lit(rid, i, ty.clone());
            }
            ret_tys.push(ty);
        }

        // LIN-DROP (E202) en cada región: un token creado aquí debe consumirse o
        // devolverse aquí; si no, se pierde al salir de la región.
        for (tok, span) in created_tokens {
            if linear_avail.remove(&tok) {
                self.emit(
                    "E202",
                    Severity::Error,
                    None,
                    span,
                    format!("Linear token `{tok}` was dropped without being consumed or returned."),
                    "Consume the token or return it in `return (...)`/`yield (...)`.",
                );
            }
        }

        ret_tys
    }

    /// Tipos unificados de dos ramas alternativas (un literal sin tipo adopta el
    /// tipo de la otra rama), o `None` si no coinciden.
    /// Tipos comunes de dos ramas. Un literal sin tipo en una rama toma el de la otra,
    /// y queda anotado en el módulo (`0.0` -> `0.0:f32<ieee754>`): así el backend y el
    /// intérprete lo bajan con ese tipo y no con el de defecto.
    fn unify_branches(
        &mut self,
        a_rid: RegionId,
        a: &[TypeExpr],
        b_rid: RegionId,
        b: &[TypeExpr],
    ) -> Option<Vec<TypeExpr>> {
        if a.len() != b.len() {
            return None;
        }
        let a_term = self.module.region(a_rid).term.clone();
        let b_term = self.module.region(b_rid).term.clone();
        let a_ex = terminator_exprs(&a_term);
        let b_ex = terminator_exprs(&b_term);
        let mut out = Vec::with_capacity(a.len());
        let mut annotate = Vec::new();
        for i in 0..a.len() {
            let (ta, tb) = (&a[i], &b[i]);
            if ta == tb || is_error(tb) {
                out.push(ta.clone());
            } else if is_error(ta) {
                out.push(tb.clone());
            } else if untyped_lit(a_ex[i]).is_some_and(|l| literal_fits(l, tb)) {
                annotate.push((a_rid, i, tb.clone()));
                out.push(tb.clone());
            } else if untyped_lit(b_ex[i]).is_some_and(|l| literal_fits(l, ta)) {
                annotate.push((b_rid, i, ta.clone()));
                out.push(ta.clone());
            } else {
                return None;
            }
        }
        for (rid, i, ty) in annotate {
            self.annotate_lit(rid, i, ty);
        }
        Some(out)
    }

    /// Escribe en el módulo el tipo del literal sin anotar `i` del terminador de `rid`.
    fn annotate_lit(&mut self, rid: RegionId, i: usize, ty: TypeExpr) {
        let e = match &mut self.module.region_mut(rid).term {
            Terminator::Return(es) => &mut es[i],
            Terminator::Yield(items) => &mut items[i].1,
        };
        if let Expr::Lit(_, ann @ None) = e {
            *ann = Some(ty);
        }
    }

    fn consume_linear(
        &mut self,
        var: &str,
        env: &Env,
        linear_avail: &mut Linear,
        nid: Option<u32>,
        span: Span,
    ) {
        if let Some(ty) = env.get(var)
            && ty.is_linear()
            && !linear_avail.remove(var)
        {
            // Si solo queda un token vigente de ese estado, es el que tocaba.
            let mut current: Vec<_> = linear_avail.iter().filter(|t| env.get(*t) == Some(ty)).cloned().collect();
            let expected = match (current.pop(), current.is_empty()) {
                (Some(token), true) => format!("Use `{token}`, the current token of that state."),
                _ => "Thread the updated token returned by the previous state/effect node.".into(),
            };
            let mut d = self.diagnostic(
                "E201",
                Severity::Error,
                nid,
                span,
                format!("Linear token `{var}` was already consumed."),
                expected,
            );
            d.related.extend(self.consumer(var, nid));
            self.report(d);
        }
    }

    // -- Expresiones -----------------------------------------------------------

    /// Tipo de una expresión. Un literal sin tipo adopta `expected` si cabe en él.
    #[allow(clippy::too_many_arguments)]
    fn type_of(
        &mut self,
        e: &Expr,
        env: &Env,
        linear_avail: &mut Linear,
        nid: Option<u32>,
        span: Span,
        consume: bool,
        expected: Option<&TypeExpr>,
    ) -> TypeExpr {
        match e {
            Expr::Var(name) => {
                if consume {
                    self.consume_linear(name, env, linear_avail, nid, span);
                }
                if let Some(ty) = env.get(name) {
                    ty.clone()
                } else {
                    self.undefined(name, env, nid, span);
                    error_ty()
                }
            }
            Expr::Lit(lit, Some(t)) => {
                if !literal_fits(lit, t) {
                    self.type_error(
                        nid,
                        span,
                        format!(
                            "Literal `{}` does not fit type `{}`.",
                            fmt_lit(lit),
                            ty_str(t)
                        ),
                        "Use a literal representable in the annotated type.",
                    );
                }
                t.clone()
            }
            Expr::Lit(lit, None) => match expected {
                Some(exp) if literal_fits(lit, exp) => exp.clone(),
                _ => default_lit_type(lit),
            },
            Expr::Index(base, idx) => {
                let bty = self.type_of(base, env, linear_avail, nid, span, consume, None);
                let own = matches!((base.as_ref(), idx.as_ref(), &self.in_place, &bty),
                    (Expr::Var(b), Expr::Var(i), Some((y, r, k)), TypeExpr::Slice { region, .. }) if b == y && i == k && region == r);
                if !own {
                    self.check_index_read(base, &bty, nid, span);
                }
                let ity = self.type_of(idx, env, linear_avail, nid, span, consume, Some(&int_ty()));
                if !is_error(&ity) && !is_int(&ity) {
                    self.type_error(
                        nid,
                        span,
                        format!(
                            "Slice index has type `{}`, expected an integer.",
                            ty_str(&ity)
                        ),
                        "Index with an integer value.",
                    );
                }
                self.check_index_width(&ity, nid, span);
                match bty {
                    TypeExpr::Slice { elem, .. } => *elem,
                    t if is_error(&t) => t,
                    t => {
                        self.type_error(
                            nid,
                            span,
                            format!(
                                "Indexing a value of type `{}`, which is not a slice.",
                                ty_str(&t)
                            ),
                            "Only slices can be indexed.",
                        );
                        error_ty()
                    }
                }
            }
            Expr::Field(base, field) => {
                let bty = self.type_of(base, env, linear_avail, nid, span, consume, None);
                self.field_type(&bty, field, nid, span)
            }
        }
    }

    /// Ningún destino tiene índices de 128 bits: sin esto, el error saldría al generar código.
    fn check_index_width(&mut self, ity: &TypeExpr, nid: Option<u32>, span: Span) {
        if let TypeExpr::Int { width: IntWidth::W128, .. } = ity {
            self.emit(
                "E107",
                Severity::Error,
                nid,
                span,
                format!("Slice index has type `{}`, wider than any slice.", ty_str(ity)),
                "Index with an integer of up to 64 bits.",
            );
        }
    }

    fn field_type(
        &mut self,
        bty: &TypeExpr,
        field: &str,
        nid: Option<u32>,
        span: Span,
    ) -> TypeExpr {
        match bty {
            t if is_error(t) => error_ty(),
            TypeExpr::Named(tname) => {
                let fty = self
                    .module
                    .find_type(tname)
                    .and_then(|td| td.fields.iter().find(|(n, _)| n == field))
                    .map(|(_, t)| t.clone());
                match fty {
                    Some(t) => t,
                    None => {
                        let fields: Vec<String> = self.module.find_type(tname).map(|t| t.fields.iter().map(|(n, _)| n.clone()).collect()).unwrap_or_default();
                        let hint = cascades::similar(field, &fields)
                            .map_or_else(|| format!("It has {}.", fields.iter().map(|f| format!("`{f}`")).collect::<Vec<_>>().join(", ")), |s| format!("Did you mean `{s}`?"));
                        self.type_error(nid, span, format!("Record `{tname}` has no field `{field}`."), hint);
                        error_ty()
                    }
                }
            }
            t => {
                self.type_error(
                    nid,
                    span,
                    format!(
                        "Field access `.{field}` on `{}`, which is not a record.",
                        ty_str(t)
                    ),
                    "Only records have fields.",
                );
                error_ty()
            }
        }
    }

    // -- Nodos -----------------------------------------------------------------

    fn verify_node(
        &mut self,
        nid: NodeId,
        node: &Node,
        env: &mut Env,
        linear_avail: &mut Linear,
        allow_effects: bool,
    ) -> Vec<TypeExpr> {
        let (id, span) = (Some(nid.0), node.span);
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                if !literal_fits(lit, ty) {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "Literal `{}` does not fit type `{}`.",
                            fmt_lit(lit),
                            ty_str(ty)
                        ),
                        "Use a literal representable in the annotated type.",
                    );
                }
                if let (Literal::UInt(n), Some(binding)) = (lit, node.bindings.first())
                    && is_int(ty)
                {
                    self.len_source.insert(binding.clone(), LenExpr::Const(*n));
                }
                vec![ty.clone()]
            }
            NodeKind::SliceLen { slice } => {
                let sty = self.type_of(slice, env, linear_avail, id, span, true, None);
                if !is_error(&sty) && !matches!(sty, TypeExpr::Slice { .. }) {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "`slice.len` applied to `{}`, which is not a slice.",
                            ty_str(&sty)
                        ),
                        "Pass a slice.",
                    );
                }
                if let (Expr::Var(src), Some(b)) = (slice, node.bindings.first()) {
                    self.len_source.insert(b.clone(), LenExpr::LenOf(src.clone()));
                }
                vec![TypeExpr::u64_wrap()]
            }
            NodeKind::SliceSub { slice, at, len } => {
                let sty = self.type_of(slice, env, linear_avail, id, span, true, None);
                for e in [at, len] {
                    let t = self.type_of(e, env, linear_avail, id, span, true, Some(&int_ty()));
                    if !is_error(&t) && !is_int(&t) {
                        self.type_error(
                            id,
                            span,
                            format!("`slice.sub` bound has type `{}`, expected an integer.", ty_str(&t)),
                            "Pass `slice.sub(x, start, count)` with integers.",
                        );
                    }
                }
                self.note_len(node.bindings.first(), len);
                vec![match sty {
                    // Un tramo no es dueño de la memoria.
                    TypeExpr::Slice { region, cap: CapMode::Own, elem } => TypeExpr::Slice { region, cap: CapMode::Mut, elem },
                    t @ TypeExpr::Slice { .. } => t,
                    t => {
                        if !is_error(&t) {
                            self.type_error(
                                id,
                                span,
                                format!("`slice.sub` applied to `{}`, which is not a slice.", ty_str(&t)),
                                "Pass a slice.",
                            );
                        }
                        error_ty()
                    }
                }]
            }
            NodeKind::FieldGet { base, field } => {
                let bty = self.type_of(base, env, linear_avail, id, span, true, None);
                vec![self.field_type(&bty, field, id, span)]
            }
            NodeKind::PrimOp { name, sem, args } => {
                vec![self.check_primop(id, span, name, sem.as_ref(), args, env, linear_avail)]
            }
            NodeKind::Cast { target_ty, value } => {
                let vty = self.type_of(value, env, linear_avail, id, span, true, None);
                let legal = is_error(&vty)
                    || vty == *target_ty
                    || matches!(
                        (&vty, target_ty),
                        (
                            TypeExpr::Int { .. } | TypeExpr::Float { .. },
                            TypeExpr::Int { .. } | TypeExpr::Float { .. }
                        ) | (TypeExpr::Bool, TypeExpr::Int { .. })
                    );
                if !legal {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "Invalid cast from `{}` to `{}`.",
                            ty_str(&vty),
                            ty_str(target_ty)
                        ),
                        "`cast` converts between numeric types (and `bool` -> integer).",
                    );
                }
                vec![target_ty.clone()]
            }
            NodeKind::Io { op, regions, args } => {
                self.verify_io(nid, node, *op, regions, args, env, linear_avail, allow_effects)
            }
            NodeKind::ForeignCall { callee, region_args, args, lend, .. } => {
                if !allow_effects {
                    self.emit(
                        "E401",
                        Severity::Error,
                        id,
                        span,
                        format!("Impure `foreign.call` to `{callee}` inside a parallel pure body."),
                        "Move foreign calls outside `par_map`/`par_map_reduce`.",
                    );
                }
                let fdecl = self.module.find_foreign(callee).cloned();
                if fdecl.is_none() {
                    self.emit(
                        "E102",
                        Severity::Error,
                        id,
                        span,
                        format!("Undefined foreign function `{callee}`."),
                        self.similar_function(callee, "Declare it with `foreign \"C\" fn ...`."),
                    );
                }
                if let Some(fd) = &fdecl
                    && fd.params.len() != args.len()
                {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "Foreign function `{callee}` takes {} argument(s), got {}.",
                            fd.params.len(),
                            args.len()
                        ),
                        "Match the foreign declaration.",
                    );
                }
                // `lend`: el código externo usa estas regiones mientras dura la llamada, que devuelve sus tokens.
                let mut lent: HashSet<String> = region_args.iter().cloned().collect();
                let tokens: Vec<_> = lend.iter().map(|e| self.type_of(e, env, linear_avail, id, span, true, None)).collect();
                if !tokens.iter().any(is_error)
                    && (tokens.len() != region_args.len()
                        || tokens.iter().zip(region_args).any(|(t, r)| r == "world" || *t != TypeExpr::StateToken(r.clone())))
                {
                    self.type_error(
                        id,
                        span,
                        format!("Foreign call `{callee}` must lend the state of each region in `<...>`, in the same order."),
                        "Write `f<R>(x, %w) lend(%s)`, where `%s : st<R>` and `R` is not `world`.",
                    );
                }
                for (k, a) in args.iter().enumerate() {
                    let expected = fdecl.as_ref().and_then(|fd| fd.params.get(k).cloned());
                    let aty = self.type_of(
                        a,
                        env,
                        linear_avail,
                        id,
                        span,
                        true,
                        expected.as_ref().map(|(_, t)| t),
                    );
                    if contains_layout_free(&aty, self.layouts) {
                        self.emit(
                            "E301",
                            Severity::Error,
                            id,
                            span,
                            format!("`layout_free` value passed to `foreign.call` `{callee}`."),
                            "Materialize to `record<repr_c>` first.",
                        );
                    }
                    if let TypeExpr::Slice { region, .. } = &aty
                        && region_args.contains(region)
                    {
                        lent.remove(region);
                    }
                    if let TypeExpr::StateToken(r) = &aty
                        && r != "world"
                    {
                        self.emit(
                                "E205",
                                Severity::Error,
                                id,
                                span,
                                format!("Region state token `st<{r}>` passed directly to foreign call `{callee}`."),
                                "Call `region.escape(R -> world, ...)` explicitly before passing to foreign code.",
                            );
                        continue;
                    }
                    // Un slice cruza como `slice<world, ...>` si su región es `world` o ya
                    // se cedió con `region.escape(R -> world)`: así todo acceso a `R`
                    // queda antes de la llamada en la cadena del token `world`.
                    if let (
                        Some((pname, TypeExpr::Slice { region: pr, cap: pc, elem: pe })),
                        TypeExpr::Slice { region: ar, cap: ac, elem: ae },
                    ) = (&expected, &aty)
                    {
                        let cap_ok = match pc {
                            CapMode::Shr => true,
                            CapMode::Mut => matches!(ac, CapMode::Mut | CapMode::Own),
                            CapMode::Own => *ac == CapMode::Own,
                            CapMode::Atomic(_) => ac == pc,
                        };
                        if pr != "world" || ae != pe || !cap_ok {
                            self.type_error(
                                id,
                                span,
                                format!(
                                    "Argument `{pname}` of foreign call `{callee}`: found `{}`, expected `{}`.",
                                    ty_str(&aty),
                                    ty_str(expected.as_ref().map(|(_, t)| t).unwrap())
                                ),
                                "A foreign slice parameter is `slice<world, cap, T>`; pass a slice with the same element type and at least that capability.",
                            );
                        } else if !self.facts.is_escaped(ar) && !region_args.contains(ar) {
                            self.emit(
                                "E205",
                                Severity::Error,
                                id,
                                span,
                                format!("Slice of region `{ar}` passed to foreign call `{callee}` before `region.escape({ar} -> world)`."),
                                "Call `region.escape(R -> world, ...)` before passing it to foreign code, or lend it for the call with `f<R>(...) lend(%s)`.",
                            );
                        }
                        continue;
                    }
                    if let Some((pname, pty)) = expected {
                        self.expect_flow(
                            &aty,
                            &pty,
                            true,
                            id,
                            span,
                            &format!("Argument `{pname}` of foreign call `{callee}`"),
                        );
                    }
                }
                if let Some(r) = region_args.iter().find(|r| lent.contains(*r)) {
                    self.type_error(
                        id,
                        span,
                        format!("Foreign call `{callee}` lends `{r}`, but receives no slice of that region."),
                        "Lend only the regions of the slices passed to the call.",
                    );
                }
                match fdecl {
                    Some(fd) => fd.returns.into_iter().chain(region_args.iter().cloned().map(TypeExpr::StateToken)).collect(),
                    None => vec![error_ty()],
                }
            }
            NodeKind::Call {
                callee,
                region_args,
                args,
                ..
            } if callee == RELU_F32 => {
                let actual: Vec<_> = args
                    .iter()
                    .map(|a| self.type_of(a, env, linear_avail, id, span, true, None))
                    .collect();
                let [r] = region_args.as_slice() else {
                    self.emit(
                        "E104",
                        Severity::Error,
                        id,
                        span,
                        "Expected one region for osir.relu_f32.",
                        "Use <R_out>.",
                    );
                    return vec![];
                };
                let buffer = TypeExpr::Slice {
                    region: r.clone(),
                    cap: CapMode::Mut,
                    elem: Box::new(TypeExpr::Float {
                        width: FloatWidth::F32,
                        sem: FloatSem::Ieee754,
                    }),
                };
                let state = TypeExpr::StateToken(r.clone());
                if actual != [buffer, state.clone()] {
                    self.emit(
                        "E104",
                        Severity::Error,
                        id,
                        span,
                        "Invalid signature for osir.relu_f32.",
                        "Expected a mutable f32 slice and its state.",
                    );
                }
                vec![state]
            }
            NodeKind::Call {
                callee,
                region_args,
                args,
                ..
            } if callee == BATCH_DOT_F32 => {
                let actual: Vec<_> = args
                    .iter()
                    .map(|a| self.type_of(a, env, linear_avail, id, span, true, None))
                    .collect();
                let [q, db, out] = region_args.as_slice() else {
                    self.emit(
                        "E104",
                        Severity::Error,
                        id,
                        span,
                        "Expected three regions for osir.batch_dot_f32.",
                        "Use <R_query, R_db, R_out>.",
                    );
                    return vec![];
                };
                let slice = |region: &String, cap| TypeExpr::Slice {
                    region: region.clone(),
                    cap,
                    elem: Box::new(TypeExpr::Float {
                        width: FloatWidth::F32,
                        sem: FloatSem::Ieee754,
                    }),
                };
                let tokens: Vec<_> = region_args
                    .iter()
                    .cloned()
                    .map(TypeExpr::StateToken)
                    .collect();
                let mut expected = vec![
                    // También se puede leer el resultado mutable de una capa anterior.
                    slice(
                        q,
                        if matches!(
                            actual.first(),
                            Some(TypeExpr::Slice {
                                cap: CapMode::Mut,
                                ..
                            })
                        ) {
                            CapMode::Mut
                        } else {
                            CapMode::Shr
                        },
                    ),
                    slice(db, CapMode::Shr),
                    slice(out, CapMode::Mut),
                    TypeExpr::u64_wrap(),
                    TypeExpr::u64_wrap(),
                ];
                expected.extend_from_slice(&tokens);
                if actual != expected {
                    self.emit("E104", Severity::Error, id, span,
                        "Invalid signature for osir.batch_dot_f32.",
                        "Expected query, db, scores (f32 slices), dim, m (u64), and three state tokens.");
                }
                if !self.facts.is_disjoint(q, out) || !self.facts.is_disjoint(db, out) {
                    self.emit(
                        "E203",
                        Severity::Error,
                        id,
                        span,
                        "Output of osir.batch_dot_f32 may alias its inputs.",
                        "Declare both input regions disjoint from the output.",
                    );
                }
                tokens
            }
            NodeKind::Call {
                callee,
                region_args,
                args,
                lend,
            } => self.check_call(id, span, callee, region_args, args, lend, env, linear_avail),
            NodeKind::ParMap {
                in_region,
                out_region,
                in_slice,
                in_state,
                out_slice,
                out_state,
                idx_var,
                elem_var,
                body,
            } => {
                let (in_elem, out_elem) = self.check_loop_header(
                    nid,
                    span,
                    "par_map",
                    true,
                    (in_region, in_slice, in_state),
                    (out_region, out_slice, out_state),
                    env,
                    linear_avail,
                );
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                body_env.insert(elem_var.clone(), in_elem);
                let (tys, after) = self.scoped(|v| {
                    let mut body_lin = HashSet::new();
                    v.verify_region(
                        *body,
                        &mut body_env,
                        &mut body_lin,
                        false,
                        std::slice::from_ref(&out_elem),
                    )
                });
                self.facts.intersect_disjoint(&after);
                if tys.len() != 1 {
                    self.type_error(
                        id,
                        span,
                        format!("`par_map` body yields {} value(s), expected 1.", tys.len()),
                        "Yield the element to write to the output slice.",
                    );
                } else {
                    self.expect_flow(
                        &tys[0],
                        &out_elem,
                        false,
                        id,
                        span,
                        "Value written by `par_map`",
                    );
                }
                vec![
                    TypeExpr::StateToken(in_region.clone()),
                    TypeExpr::StateToken(out_region.clone()),
                ]
            }
            NodeKind::ParCompact {
                in_region,
                out_region,
                in_slice,
                in_state,
                out_slice,
                out_state,
                idx_var,
                elem_var,
                body,
            } => {
                // Como `par_map`, pero sin `len(in) == len(out)`: la salida puede ser más
                // corta (si lo marcado no cabe, atrapa) o más larga.
                if !self.facts.is_disjoint(in_region, out_region) {
                    self.unproven_disjoint(
                        "E203",
                        vec![(in_region.clone(), out_region.clone())],
                        id,
                        span,
                        format!("Parallel loop requires `disjoint({in_region}, {out_region})`."),
                        "Use regions that do not overlap.",
                    );
                }
                let in_elem =
                    self.check_slice_side(nid, span, "par_compact", "input", in_region, in_slice, in_state, env, linear_avail);
                let out_elem = self.check_slice_side(
                    nid,
                    span,
                    "par_compact",
                    "output",
                    out_region,
                    out_slice,
                    out_state,
                    env,
                    linear_avail,
                );
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                body_env.insert(elem_var.clone(), in_elem);
                let hints = [TypeExpr::Bool, out_elem.clone()];
                let (tys, after) = self.scoped(|v| {
                    let mut body_lin = HashSet::new();
                    v.verify_region(*body, &mut body_env, &mut body_lin, false, &hints)
                });
                self.facts.intersect_disjoint(&after);
                let names = ["keep", "value"];
                if tys.len() != 2 {
                    self.type_error(
                        id,
                        span,
                        format!("`par_compact` body yields {} value(s), expected 2.", tys.len()),
                        "`yield (keep = <bool>, value = <element>)`.",
                    );
                } else {
                    if let Terminator::Yield(items) = &self.module.region(*body).term {
                        let given: Vec<Option<String>> = items.iter().map(|(n, _)| n.clone()).collect();
                        for (k, n) in given.iter().enumerate() {
                            if let Some(n) = n
                                && n != names[k]
                            {
                                self.type_error(
                                    id,
                                    span,
                                    format!("`par_compact` yield position {} is named `{n}`, expected `{}`.", k + 1, names[k]),
                                    "`yield (keep = <bool>, value = <element>)`.",
                                );
                            }
                        }
                    }
                    self.expect_flow(&tys[0], &TypeExpr::Bool, false, id, span, "`keep` of `par_compact`");
                    self.expect_flow(&tys[1], &out_elem, false, id, span, "`value` of `par_compact`");
                }
                vec![
                    TypeExpr::u64_wrap(),
                    TypeExpr::StateToken(in_region.clone()),
                    TypeExpr::StateToken(out_region.clone()),
                ]
            }
            NodeKind::ParMapReduce {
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
            } => {
                let (in_elem, out_elem) = self.check_loop_header(
                    nid,
                    span,
                    "par_map_reduce",
                    true,
                    (in_region, in_slice, in_state),
                    (out_region, out_slice, out_state),
                    env,
                    linear_avail,
                );
                self.check_reduce_op(id, span, *op, acc_ty);
                let ity = self.type_of(init, env, linear_avail, id, span, true, Some(acc_ty));
                self.expect_flow(&ity, acc_ty, true, id, span, "`init` of `par_map_reduce`");
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                body_env.insert(elem_var.clone(), in_elem);
                let expect = [out_elem.clone(), acc_ty.clone()];
                let (tys, after) = self.scoped(|v| {
                    let mut body_lin = HashSet::new();
                    v.verify_region(*body, &mut body_env, &mut body_lin, false, &expect)
                });
                self.facts.intersect_disjoint(&after);
                self.check_loop_yield(
                    nid,
                    span,
                    *body,
                    "par_map_reduce",
                    ["write_out", "accum"],
                    &tys,
                    &out_elem,
                    acc_ty,
                );
                vec![
                    acc_ty.clone(),
                    TypeExpr::StateToken(in_region.clone()),
                    TypeExpr::StateToken(out_region.clone()),
                ]
            }
            NodeKind::ParFor {
                out_region,
                out_slice,
                out_state,
                idx_var,
                body,
            } => {
                let out_elem = self.check_slice_side(
                    nid,
                    span,
                    "par_for",
                    "output",
                    out_region,
                    out_slice,
                    out_state,
                    env,
                    linear_avail,
                );
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                let mut inner = HashSet::new();
                collect_bound_names(self.module, *body, &mut inner);
                let in_place = match out_slice {
                    Expr::Var(y) if self.in_blocks && !inner.contains(y) && !inner.contains(idx_var) => {
                        Some((y.clone(), out_region.clone(), idx_var.clone()))
                    }
                    _ => None,
                };
                let in_place = std::mem::replace(&mut self.in_place, in_place);
                let (tys, after) = self.scoped(|v| {
                    let mut body_lin = HashSet::new();
                    v.verify_region(
                        *body,
                        &mut body_env,
                        &mut body_lin,
                        false,
                        std::slice::from_ref(&out_elem),
                    )
                });
                self.in_place = in_place;
                self.facts.intersect_disjoint(&after);
                if tys.len() != 1 {
                    self.type_error(
                        id,
                        span,
                        format!("`par_for` body yields {} value(s), expected 1.", tys.len()),
                        "Yield the element to write to `out[i]`.",
                    );
                } else {
                    self.expect_flow(&tys[0], &out_elem, false, id, span, "Value written by `par_for`");
                }
                vec![TypeExpr::StateToken(out_region.clone())]
            }
            NodeKind::Fold {
                op,
                acc_ty,
                start,
                end,
                init,
                idx_var,
                body,
                lend,
            } => {
                let ety = self.type_of(end, env, linear_avail, id, span, true, Some(&int_ty()));
                let range_ty = if is_int(&ety) { ety.clone() } else { int_ty() };
                let sty = self.type_of(start, env, linear_avail, id, span, true, Some(&range_ty));
                for t in [&sty, &ety] {
                    if !is_error(t) && !is_int(t) {
                        self.type_error(
                            id,
                            span,
                            format!("`fold` range bound has type `{}`, expected an integer.", ty_str(t)),
                            "Fold over an integer range `start..end`.",
                        );
                    }
                }
                if is_int(&sty) && is_int(&ety) {
                    self.expect_flow(&sty, &ety, false, id, span, "`fold` range bounds differ");
                }
                self.check_reduce_op(id, span, *op, acc_ty);
                let ity = self.type_of(init, env, linear_avail, id, span, true, Some(acc_ty));
                self.expect_flow(&ity, acc_ty, true, id, span, "`init` of `fold`");
                let mut lent = Vec::new();
                for t in lend {
                    match self.type_of(t, env, linear_avail, id, span, true, None) {
                        TypeExpr::StateToken(r) if r != "world" => lent.push(r),
                        t if is_error(&t) => {}
                        t => self.type_error(
                            id,
                            span,
                            format!("`lend` of `fold` takes state tokens, found `{}`.", ty_str(&t)),
                            "Lend the `st<R>` of each region the body reads and the function also writes.",
                        ),
                    }
                }
                let outer = self.lent.len();
                self.lent.extend(lent.iter().cloned());
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), range_ty);
                let (tys, after) = self.scoped(|v| {
                    let mut body_lin = HashSet::new();
                    v.verify_region(
                        *body,
                        &mut body_env,
                        &mut body_lin,
                        false,
                        std::slice::from_ref(acc_ty),
                    )
                });
                self.lent.truncate(outer);
                self.facts.intersect_disjoint(&after);
                if tys.len() != 1 {
                    self.type_error(
                        id,
                        span,
                        format!("`fold` body yields {} value(s), expected 1.", tys.len()),
                        "Yield the value combined into the accumulator.",
                    );
                } else {
                    self.expect_flow(&tys[0], acc_ty, true, id, span, "Value folded by `fold`");
                }
                let mut r = vec![acc_ty.clone()];
                r.extend(lent.into_iter().map(TypeExpr::StateToken));
                r
            }
            NodeKind::ParBlocks { count, outs, idx_var, body } => {
                self.verify_par_blocks(nid, span, count, outs, idx_var, *body, env, linear_avail)
            }
            NodeKind::ThetaSeq {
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
            } => {
                // `segment = (L, %j)`: `L : u64` y `%j : u64<wrap>` en `init` y en el cuerpo.
                let mut seg_env = env.clone();
                if let Some((l, j)) = segment {
                    let lt = self.type_of(l, env, linear_avail, id, span, true, Some(&TypeExpr::u64_wrap()));
                    if !matches!(lt, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }) {
                        self.type_error(
                            id,
                            span,
                            format!("`segment` length of `theta_seq` must be `u64`, found `{lt:?}`."),
                            "`segment = (<u64>, %j)`.",
                        );
                    }
                    seg_env.insert(j.clone(), TypeExpr::u64_wrap());
                }
                let env = &seg_env;
                let (in_elem, out_elem) = self.check_loop_header(
                    nid,
                    span,
                    "theta_seq",
                    false,
                    (in_region, in_slice, in_state),
                    (out_region, out_slice, out_state),
                    env,
                    linear_avail,
                );
                let init_tys: Vec<TypeExpr> =
                    inits.iter().map(|e| self.type_of(e, env, linear_avail, id, span, true, None)).collect();
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                for (v, t) in acc_vars.iter().zip(&init_tys) {
                    body_env.insert(v.clone(), t.clone());
                }
                body_env.insert(elem_var.clone(), in_elem);
                // `spans = src`: un slice que se lee como `src[...]` (E207) con el tipo de
                // elemento de la salida, escalar y no `bool` (regla 8).
                if let Some(src) = spans {
                    let sty = self.type_of(src, env, linear_avail, id, span, true, None);
                    match &sty {
                        TypeExpr::Slice { cap: CapMode::Shr | CapMode::Mut | CapMode::Own, elem, .. } => {
                            let scalar = matches!(&**elem, TypeExpr::Int { .. } | TypeExpr::Float { .. });
                            if !scalar || **elem != out_elem {
                                self.type_error(
                                    id,
                                    span,
                                    format!(
                                        "`spans` of `theta_seq` has elements `{}`, but the output has `{}`.",
                                        ty_str(elem),
                                        ty_str(&out_elem)
                                    ),
                                    "`spans = src` copies `src` into the output: same scalar element type (not `bool` or a record).",
                                );
                            }
                            self.check_index_read(src, &sty, id, span);
                        }
                        t if !is_error(t) => self.type_error(
                            id,
                            span,
                            format!("`spans` of `theta_seq` must be a readable slice, found `{}`.", ty_str(t)),
                            "`spans = src` with `src: slice<R, shr, T>`.",
                        ),
                        _ => {}
                    }
                }
                let mut expect = if spans.is_some() { vec![TypeExpr::u64_wrap(); 4] } else { vec![out_elem.clone()] };
                expect.extend(init_tys.iter().cloned());
                let tok_vars = self.token_accs(nid, span, "theta_seq", acc_vars, &init_tys, segment.is_some());
                // El cuerpo puede leer lo que el bucle ya escribió: `out[k]` con
                // `inicio del segmento <= k < i` (se comprueba al ejecutar).
                let own = match out_slice {
                    Expr::Var(o) => Some((o.clone(), out_region.clone())),
                    _ => None,
                };
                let outer_out = std::mem::replace(&mut self.out_read, own);
                let ((tys, left), after) = self.scoped(|v| {
                    let mut body_lin: Linear = tok_vars.iter().cloned().collect();
                    let tys = v.verify_region(*body, &mut body_env, &mut body_lin, allow_effects, &expect);
                    (tys, body_lin)
                });
                self.out_read = outer_out;
                self.unused_token_accs(nid, span, "theta_seq", &tok_vars, &left);
                if spans.is_none() {
                    self.note_positional_yield(nid, span, *body, &out_elem, &init_tys, acc_vars);
                }
                // El cuerpo puede ejecutarse cero o más veces.
                self.facts.intersect_disjoint(&after);
                if spans.is_some() {
                    // `copy_at`, `copy_len`, `back_dist`, `back_len` y los acumuladores.
                    let mut names: Vec<String> =
                        ["copy_at", "copy_len", "back_dist", "back_len"].iter().map(|n| n.to_string()).collect();
                    if let [_] = acc_vars.as_slice() {
                        names.push("next_acc".into());
                    } else {
                        names.extend(acc_vars.iter().map(|a| format!("next_{}", a.trim_start_matches('%'))));
                    }
                    self.check_yield_list(nid, span, *body, "theta_seq", &names, &tys, &expect);
                } else if let [init_ty] = init_tys.as_slice() {
                    self.check_loop_yield(
                        nid,
                        span,
                        *body,
                        "theta_seq",
                        ["write_out", "next_acc"],
                        &tys,
                        &out_elem,
                        init_ty,
                    );
                } else {
                    // Con varios acumuladores, los nombres son `write_out` y `next_<a>`
                    // por cada acumulador `%a` (opcionales).
                    let mut names = vec!["write_out".to_string()];
                    names.extend(acc_vars.iter().map(|a| format!("next_{}", a.trim_start_matches('%'))));
                    self.check_yield_list(nid, span, *body, "theta_seq", &names, &tys, &expect);
                }
                let mut r = init_tys;
                r.push(TypeExpr::StateToken(in_region.clone()));
                r.push(TypeExpr::StateToken(out_region.clone()));
                r
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                let mt = self.type_of(max, env, linear_avail, id, span, true, Some(&TypeExpr::u64_wrap()));
                if !is_error(&mt) && !matches!(mt, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }) {
                    self.type_error(
                        id,
                        span,
                        format!("`max` of `theta_while` must be `u64`, found `{}`.", ty_str(&mt)),
                        "`theta_while(max = <u64>, init = ...)`: the loop runs at most `max` times.",
                    );
                }
                let init_tys: Vec<TypeExpr> =
                    inits.iter().map(|e| self.type_of(e, env, linear_avail, id, span, true, None)).collect();
                let mut body_env = env.clone();
                body_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                for (v, t) in acc_vars.iter().zip(&init_tys) {
                    body_env.insert(v.clone(), t.clone());
                }
                let mut expect = vec![TypeExpr::Bool];
                expect.extend(init_tys.iter().cloned());
                let tok_vars = self.token_accs(nid, span, "theta_while", acc_vars, &init_tys, false);
                let ((tys, left), after) = self.scoped(|v| {
                    let mut body_lin: Linear = tok_vars.iter().cloned().collect();
                    let tys = v.verify_region(*body, &mut body_env, &mut body_lin, allow_effects, &expect);
                    (tys, body_lin)
                });
                self.unused_token_accs(nid, span, "theta_while", &tok_vars, &left);
                self.facts.intersect_disjoint(&after);
                // `continue` y `next_acc` (un acumulador) o `next_<a>` por cada `%a`.
                let mut names = vec!["continue".to_string()];
                if let [_] = acc_vars.as_slice() {
                    names.push("next_acc".into());
                } else {
                    names.extend(acc_vars.iter().map(|a| format!("next_{}", a.trim_start_matches('%'))));
                }
                self.check_yield_list(nid, span, *body, "theta_while", &names, &tys, &expect);
                init_tys
            }
            NodeKind::Gamma {
                cond,
                then_region,
                else_region,
            } => {
                let cty = self.type_of(
                    cond,
                    env,
                    linear_avail,
                    id,
                    span,
                    true,
                    Some(&TypeExpr::Bool),
                );
                self.expect_flow(
                    &cty,
                    &TypeExpr::Bool,
                    true,
                    id,
                    span,
                    "Condition of `gamma`",
                );

                let errors = self.said.errors;
                let mut env_t = env.clone();
                let mut lin_t = linear_avail.clone();
                let (t_tys, facts_t) = self.scoped(|v| {
                    v.verify_region(*then_region, &mut env_t, &mut lin_t, allow_effects, &[])
                });
                let mut env_e = env.clone();
                let mut lin_e = linear_avail.clone();
                let (e_tys, facts_e) = self.scoped(|v| {
                    v.verify_region(*else_region, &mut env_e, &mut lin_e, allow_effects, &t_tys)
                });
                self.facts.intersect_disjoint(&facts_t);
                self.facts.intersect_disjoint(&facts_e);

                let unified = self.unify_branches(*then_region, &t_tys, *else_region, &e_tys);
                if unified.is_none() || lin_t != lin_e {
                    self.branches_differ(
                        errors,
                        id,
                        span,
                        [*then_region, *else_region],
                        "Branches of `gamma` have mismatched result types or linear token consumption",
                        cascades::difference(["then", "else"], [&t_tys, &e_tys], [&lin_t, &lin_e]),
                        "Ensure both branches yield the same types and consume the same tokens.",
                    );
                    self.forget_tokens(&mut lin_t, &lin_e, env);
                }
                *linear_avail = lin_t;
                unified.unwrap_or(t_tys)
            }
            NodeKind::Contract {
                tag,
                pred,
                fast,
                fallback,
                cert,
            } => {
                self.check_contract_tag(nid, span, *tag, pred, cert.as_deref(), env);

                // EPI-PURE + INV-2/INV-3 sobre el predicado.
                self.check_pred(id, span, pred, env, linear_avail);

                // Verificar ambas ramas con copia del estado lineal (solo una se ejecuta).
                let errors = self.said.errors;
                let mut env_f = env.clone();
                let mut lin_f = linear_avail.clone();
                let (f_tys, facts_f) = self
                    .scoped(|v| v.verify_region(*fast, &mut env_f, &mut lin_f, allow_effects, &[]));
                let mut env_b = env.clone();
                let mut lin_b = linear_avail.clone();
                let (b_tys, facts_b) = self.scoped(|v| {
                    v.verify_region(*fallback, &mut env_b, &mut lin_b, allow_effects, &f_tys)
                });
                self.facts.intersect_disjoint(&facts_f);
                self.facts.intersect_disjoint(&facts_b);

                let unified = self.unify_branches(*fast, &f_tys, *fallback, &b_tys);
                if unified.is_none() || lin_f != lin_b {
                    self.branches_differ(
                        errors,
                        id,
                        span,
                        [*fast, *fallback],
                        "Branches `fast` and `fallback` of `contract` disagree on return types or linear tokens",
                        cascades::difference(["fast", "fallback"], [&f_tys, &b_tys], [&lin_f, &lin_b]),
                        "Ensure `fast` and `fallback` return identical types and thread identical tokens.",
                    );
                    self.forget_tokens(&mut lin_f, &lin_b, env);
                }
                *linear_avail = lin_f;
                unified.unwrap_or(f_tys)
            }
            NodeKind::Alt { branches, equiv, select } => {
                if let Some(sel) = select {
                    self.check_alt_select(id, span, sel, branches.len(), env, linear_avail);
                }
                let errors = self.said.errors;
                let mut first: Option<(RegionId, Vec<TypeExpr>, Linear)> = None;
                let mut afters = Vec::new();
                let mut mismatch = None;
                for &b in branches {
                    let mut env_b = env.clone();
                    let mut lin_b = linear_avail.clone();
                    let expect = first.as_ref().map(|f| f.1.clone()).unwrap_or_default();
                    let (tys, after) = self.scoped(|v| {
                        v.verify_region(b, &mut env_b, &mut lin_b, allow_effects, &expect)
                    });
                    afters.push(after);
                    match &mut first {
                        Some((frid, ftys, flin)) => {
                            match self.unify_branches(*frid, ftys, b, &tys) {
                                Some(u) if *flin == lin_b => *ftys = u,
                                _ => {
                                    let names = ["the first branch".to_string(), format!("branch {}", afters.len())];
                                    let why = cascades::difference(names.each_ref().map(String::as_str), [ftys, &tys], [flin, &lin_b]);
                                    mismatch.get_or_insert((why, [*frid, b]));
                                    self.forget_tokens(flin, &lin_b, env);
                                }
                            }
                        }
                        None => first = Some((b, tys, lin_b)),
                    }
                }
                for a in &afters {
                    self.facts.intersect_disjoint(a);
                }
                if let Some((why, bodies)) = mismatch {
                    self.branches_differ(
                        errors,
                        id,
                        span,
                        bodies,
                        "Branches of `alt` disagree on return types or linear tokens",
                        why,
                        "All `alt` branches must have identical signatures.",
                    );
                }
                if let EquivScheme::SmtCert(c) = equiv {
                    let outputs = first.as_ref().map_or(&[][..], |(_, tys, _)| tys.as_slice());
                    if let Err(why) = certificates::alternatives(c, self.module, branches, env, outputs) {
                        self.emit(
                            "E504", Severity::Error, id, span,
                            format!("Unverified `smt_cert` in `alt`: {why}."),
                            "Supply the common affine1 normal form of all pure wrap branches.",
                        );
                    }
                }
                match first {
                    Some((_, tys, lin)) => {
                        *linear_avail = lin;
                        tys
                    }
                    None => vec![],
                }
            }
            NodeKind::Variant { arms, otherwise, once } => {
                if self.variants_in_loops.contains(&nid.0) {
                    self.emit(
                        "E509",
                        Severity::Error,
                        id,
                        span,
                        "`variant` inside a loop (`par_map`, `par_for`, `par_map_reduce`, `par_compact`, `fold`, `theta_seq` or `theta_while`).",
                        "Choose the variant once, outside the loop: its conditions must never be evaluated per element.",
                    );
                }
                for (cond, _) in arms {
                    self.check_variant_cond(id, span, cond, *once, env, linear_avail);
                }
                let branches: Vec<RegionId> = arms.iter().map(|(_, r)| *r).chain([*otherwise]).collect();
                let errors = self.said.errors;
                let mut first: Option<(RegionId, Vec<TypeExpr>, Linear)> = None;
                let mut afters = Vec::new();
                let mut mismatch = None;
                for &b in &branches {
                    let mut env_b = env.clone();
                    let mut lin_b = linear_avail.clone();
                    let expect = first.as_ref().map(|f| f.1.clone()).unwrap_or_default();
                    let (tys, after) = self.scoped(|v| {
                        v.verify_region(b, &mut env_b, &mut lin_b, allow_effects, &expect)
                    });
                    afters.push(after);
                    match &mut first {
                        Some((frid, ftys, flin)) => {
                            match self.unify_branches(*frid, ftys, b, &tys) {
                                Some(u) if *flin == lin_b => *ftys = u,
                                _ => {
                                    let names = ["the first branch".to_string(), format!("branch {}", afters.len())];
                                    let why = cascades::difference(names.each_ref().map(String::as_str), [ftys, &tys], [flin, &lin_b]);
                                    mismatch.get_or_insert((why, [*frid, b]));
                                    self.forget_tokens(flin, &lin_b, env);
                                }
                            }
                        }
                        None => first = Some((b, tys, lin_b)),
                    }
                }
                for a in &afters {
                    self.facts.intersect_disjoint(a);
                }
                if let Some((why, bodies)) = mismatch {
                    self.branches_differ(
                        errors,
                        id,
                        span,
                        bodies,
                        "Branches of `variant` disagree on return types or linear tokens",
                        why,
                        "All `variant` branches, `else` included, must have identical signatures.",
                    );
                }
                match first {
                    Some((_, tys, lin)) => {
                        *linear_avail = lin;
                        tys
                    }
                    None => vec![],
                }
            }
            NodeKind::RegionAlloc {
                region,
                len,
                elem_ty,
            } => {
                let lty = self.type_of(len, env, linear_avail, id, span, true, Some(&int_ty()));
                if !is_error(&lty) && !is_int(&lty) {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "`region.alloc` length has type `{}`, expected an integer.",
                            ty_str(&lty)
                        ),
                        "Pass an integer length (e.g. from `slice.len`).",
                    );
                }
                // En memoria solo hay escalares y registros: un slice o un token no se pueden guardar.
                if !matches!(elem_ty, TypeExpr::Bool | TypeExpr::Int { .. } | TypeExpr::Float { .. } | TypeExpr::Named(_)) {
                    self.type_error(
                        id,
                        span,
                        format!("`region.alloc` of `{}`: a buffer holds scalars or records.", ty_str(elem_ty)),
                        "Store positions and take each piece with `slice.sub`.",
                    );
                }
                if let Some(ty) = declarations::record_name(elem_ty)
                    && !self.layouts.contains_key(ty)
                {
                    self.emit(
                        "E107",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.alloc` of the undeclared type `{ty}`."),
                        "Declare it with `type`, or use an existing type.",
                    );
                }
                // Regla de propiedad local (spec/type-and-effect-rules.md §2.2.4): una región
                // fresca es disjunta de toda región existente, incluida `world`. Reutilizar
                // un nombre ya en ámbito declararía disjunta una región que no lo es.
                if self.known_regions.contains(region) {
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.alloc<{region}>` reuses region `{region}`, which already exists in scope."),
                        "Give the fresh region a new name.",
                    );
                } else {
                    for r in self.known_regions.clone() {
                        self.facts.add_disjoint(region, &r);
                    }
                    self.facts.add_disjoint(region, "world");
                    self.known_regions.push(region.clone());
                }
                self.note_len(node.bindings.first(), len);
                vec![
                    TypeExpr::Slice {
                        region: region.clone(),
                        cap: CapMode::Own,
                        elem: Box::new(elem_ty.clone()),
                    },
                    TypeExpr::StateToken(region.clone()),
                ]
            }
            NodeKind::RegionEscape {
                from_region,
                state,
                world_state,
            } => {
                let sty = self.type_of(state, env, linear_avail, id, span, true, None);
                self.expect_flow(
                    &sty,
                    &TypeExpr::StateToken(from_region.clone()),
                    true,
                    id,
                    span,
                    "State token of `region.escape`",
                );
                let wty = self.type_of(world_state, env, linear_avail, id, span, true, None);
                self.expect_flow(
                    &wty,
                    &TypeExpr::StateToken("world".to_string()),
                    true,
                    id,
                    span,
                    "World token of `region.escape`",
                );
                self.facts.remove_disjoint(from_region, "world");
                self.facts.mark_escaped(from_region);
                // Las partes de un `region.split` de `R` también quedan a la vista de `world`.
                for r in self.known_regions.clone() {
                    if r != *from_region && self.facts.is_subregion(&r, from_region) {
                        self.facts.remove_disjoint(&r, "world");
                        self.facts.mark_escaped(&r);
                    }
                }
                vec![TypeExpr::StateToken("world".to_string())]
            }
            NodeKind::RegionSplit {
                region,
                left,
                right,
                slice,
                at,
                state,
            } => {
                let sty = self.type_of(slice, env, linear_avail, id, span, true, None);
                let (cap, elem) = match &sty {
                    TypeExpr::Slice { region: r, cap, elem } => {
                        if r != region {
                            self.type_error(
                                id,
                                span,
                                format!("`region.split<{region} -> ...>` on a slice of region `{r}`."),
                                "Split the slice's own region.",
                            );
                        }
                        (*cap, (**elem).clone())
                    }
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`region.split` on `{}`, which is not a slice.", ty_str(t)),
                                "Pass a slice.",
                            );
                        }
                        (CapMode::Shr, error_ty())
                    }
                };
                let aty = self.type_of(at, env, linear_avail, id, span, true, Some(&int_ty()));
                if !is_error(&aty) && !is_int(&aty) {
                    self.type_error(
                        id,
                        span,
                        format!("`region.split` position has type `{}`, expected an integer.", ty_str(&aty)),
                        "Split at an integer position `k <= len(x)`.",
                    );
                }
                let tty = self.type_of(state, env, linear_avail, id, span, true, None);
                self.expect_flow(
                    &tty,
                    &TypeExpr::StateToken(region.clone()),
                    true,
                    id,
                    span,
                    "State token of `region.split`",
                );
                // Las dos partes son regiones frescas (como en `region.alloc`, E206).
                let reused: Vec<&String> = [left, right]
                    .into_iter()
                    .filter(|r| self.known_regions.contains(r) || *r == region)
                    .collect();
                if !reused.is_empty() || left == right {
                    let name = reused.first().copied().unwrap_or(left);
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.split<{region} -> {left}, {right}>` reuses region `{name}`, which already exists in scope."),
                        "Give each part a new region name.",
                    );
                } else {
                    self.facts.add_split(region, left, right);
                    self.known_regions.push(left.clone());
                    self.known_regions.push(right.clone());
                }
                // La primera parte mide `at`: si no cabe, el corte atrapa.
                self.note_len(node.bindings.first(), at);
                let part = |r: &String| TypeExpr::Slice {
                    region: r.clone(),
                    cap,
                    elem: Box::new(elem.clone()),
                };
                vec![
                    part(left),
                    part(right),
                    TypeExpr::StateToken(left.clone()),
                    TypeExpr::StateToken(right.clone()),
                ]
            }
            NodeKind::RegionFreeze {
                region,
                frozen,
                slice,
                state,
            } => {
                let sty = self.type_of(slice, env, linear_avail, id, span, true, None);
                let elem = match &sty {
                    TypeExpr::Slice { region: r, elem, .. } => {
                        if r != region {
                            self.type_error(
                                id,
                                span,
                                format!("`region.freeze<{region} -> ...>` on a slice of region `{r}`."),
                                "Freeze the slice's own region.",
                            );
                        }
                        (**elem).clone()
                    }
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`region.freeze` on `{}`, which is not a slice.", ty_str(t)),
                                "Pass a slice.",
                            );
                        }
                        error_ty()
                    }
                };
                // Solo memoria propia (de `region.alloc`, una parte suya o ya congelada): una
                // región de fuera puede solaparse con otras y no sería disjunta de las que se
                // escriben.
                if !self.is_local(region) {
                    self.type_error(
                        id,
                        span,
                        format!("`region.freeze<{region} -> ...>` on region `{region}`, which is not a buffer of `region.alloc` in this function."),
                        "Freeze only a `region.alloc` buffer of this function (or a region it froze).",
                    );
                }
                // Consume `st<R>` sin devolver otro: ya nadie puede escribir `R`.
                let tty = self.type_of(state, env, linear_avail, id, span, true, None);
                self.expect_flow(
                    &tty,
                    &TypeExpr::StateToken(region.clone()),
                    true,
                    id,
                    span,
                    "State token of `region.freeze`",
                );
                // La región congelada es fresca (E206) y solo se lee: es disjunta de las
                // demás, también de `R` (sin token de `R`, nada vuelve a escribirla).
                if self.known_regions.contains(frozen) || frozen == region {
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.freeze<{region} -> {frozen}>` reuses region `{frozen}`, which already exists in scope."),
                        "Give the frozen region a new name.",
                    );
                } else {
                    for r in self.known_regions.clone() {
                        self.facts.add_disjoint(frozen, &r);
                    }
                    self.facts.add_disjoint(frozen, "world");
                    self.known_regions.push(frozen.clone());
                }
                if let (Expr::Var(src), Some(out)) = (slice, node.bindings.first()) {
                    self.facts.add_len_eq(out, src);
                }
                vec![
                    TypeExpr::Slice {
                        region: frozen.clone(),
                        cap: CapMode::Shr,
                        elem: Box::new(elem),
                    },
                    TypeExpr::StateToken(frozen.clone()),
                ]
            }
            NodeKind::RegionBytes { region, data } => {
                if let Some(name) = node.bindings.first() {
                    self.facts.add_len_const(name, data.len() as u64);
                }
                // Como `io.map`: una región nueva que nadie escribe.
                if self.known_regions.contains(region) || region == "world" {
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.bytes<{region}>` reuses region `{region}`, which already exists in scope."),
                        "Give the text a new region name.",
                    );
                } else {
                    for k in self.known_regions.clone() {
                        self.facts.add_disjoint(region, &k);
                    }
                    self.facts.add_disjoint(region, "world");
                    self.known_regions.push(region.clone());
                }
                vec![
                    TypeExpr::Slice { region: region.clone(), cap: CapMode::Shr, elem: Box::new(byte_ty()) },
                    TypeExpr::StateToken(region.clone()),
                ]
            }
            NodeKind::RegionView { region, view, elem_ty, slice, state } => {
                let sty = self.type_of(slice, env, linear_avail, id, span, true, None);
                let mut cap = CapMode::Shr;
                match &sty {
                    TypeExpr::Slice { region: r, cap: c, elem } if r == region && elem.view_bytes().is_some() => match c {
                        CapMode::Shr => {}
                        CapMode::Own | CapMode::Mut => cap = CapMode::Mut,
                        CapMode::Atomic(_) => self.type_error(
                            id,
                            span,
                            format!("`region.view` on `{}`, an atomic slice.", ty_str(&sty)),
                            "View it before or after its atomic use.",
                        ),
                    },
                    t if is_error(t) => {}
                    t => self.type_error(
                        id,
                        span,
                        format!("`region.view<{region} -> ...>` on `{}`.", ty_str(t)),
                        format!("Pass a slice of region `{region}` with integer or float elements."),
                    ),
                }
                if elem_ty.view_bytes().is_none() {
                    self.type_error(
                        id,
                        span,
                        format!("`region.view` as `{}`: not every bit pattern is a value of that type.", ty_str(elem_ty)),
                        "View the memory as an integer or a float.",
                    );
                }
                let tty = self.type_of(state, env, linear_avail, id, span, true, None);
                self.expect_flow(&tty, &TypeExpr::StateToken(region.clone()), true, id, span, "State token of `region.view`");
                if self.known_regions.contains(view) || view == region || view == "world" {
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.view<{region} -> {view}>` reuses region `{view}`, which already exists in scope."),
                        "Give the view a new region name.",
                    );
                } else {
                    self.facts.add_view(region, view);
                    self.known_regions.push(view.clone());
                    self.view_of.insert(view.clone(), region.clone());
                }
                if let (Expr::Var(src), Some(out), TypeExpr::Slice { elem, .. }) = (slice, node.bindings.first(), &sty)
                    && elem.view_bytes() == elem_ty.view_bytes()
                {
                    self.facts.add_len_eq(out, src);
                }
                vec![
                    TypeExpr::Slice { region: view.clone(), cap, elem: Box::new(elem_ty.clone()) },
                    TypeExpr::StateToken(view.clone()),
                ]
            }
            NodeKind::RegionUnview { view, region, state } => {
                let tty = self.type_of(state, env, linear_avail, id, span, true, None);
                self.expect_flow(&tty, &TypeExpr::StateToken(view.clone()), true, id, span, "State token of `region.unview`");
                if self.view_of.get(view) != Some(region) {
                    self.emit(
                        "E208",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.unview<{view} -> {region}>`: `{view}` is not a view of `{region}`."),
                        "End the view with the regions of its `region.view`.",
                    );
                }
                vec![TypeExpr::StateToken(region.clone())]
            }
            NodeKind::RegionJoin {
                left,
                right,
                region,
                left_state,
                right_state,
            } => {
                for (st, r) in [(left_state, left), (right_state, right)] {
                    let t = self.type_of(st, env, linear_avail, id, span, true, None);
                    self.expect_flow(
                        &t,
                        &TypeExpr::StateToken(r.clone()),
                        true,
                        id,
                        span,
                        "State token of `region.join`",
                    );
                }
                let undoes_split = self.split_parent.get(left) == Some(region)
                    && self.split_parent.get(right) == Some(region)
                    && self.split_left.contains(left)
                    && !self.split_left.contains(right)
                    && self.facts.is_subregion(left, region)
                    && self.facts.is_disjoint(left, right);
                if !undoes_split {
                    self.emit(
                        "E208",
                        Severity::Error,
                        id,
                        span,
                        format!("`region.join<{left}, {right} -> {region}>` does not undo a `region.split<{region} -> {left}, {right}>`."),
                        format!("Join the two parts of a split of `{region}`, in the same order."),
                    );
                }
                vec![TypeExpr::StateToken(region.clone())]
            }
            NodeKind::AtomicRmw {
                op,
                region,
                slice,
                index,
                value,
                state,
                ..
            } => {
                let what = format!("atomic.{}", op.name());
                let elem = self.check_atomic_access(id, span, &what, region, slice, index, state, env, linear_avail);
                if *op == AtomicOp::Add
                    && let TypeExpr::Int { sem, .. } = &elem
                    && *sem != IntSem::Wrap
                {
                    self.type_error(
                        id,
                        span,
                        format!("`atomic.add` on `{}`: an atomic add can only wrap.", ty_str(&elem)),
                        "Use a slice of `wrap` integers, or `atomic.cas` in a loop to check overflow.",
                    );
                }
                let vty = self.type_of(value, env, linear_avail, id, span, true, Some(&elem));
                self.expect_flow(&vty, &elem, false, id, span, &format!("Operand of `{what}`"));
                vec![elem, TypeExpr::StateToken(region.clone())]
            }
            NodeKind::AtomicCas {
                region,
                slice,
                index,
                expected,
                new,
                state,
                ..
            } => {
                let elem = self.check_atomic_access(id, span, "atomic.cas", region, slice, index, state, env, linear_avail);
                for (e, what) in [(expected, "Expected value of `atomic.cas`"), (new, "New value of `atomic.cas`")] {
                    let t = self.type_of(e, env, linear_avail, id, span, true, Some(&elem));
                    self.expect_flow(&t, &elem, false, id, span, what);
                }
                vec![elem, TypeExpr::StateToken(region.clone())]
            }
            NodeKind::Load {
                region,
                slice,
                index,
                state,
            } => {
                let elem = self.check_memory_access(
                    id,
                    span,
                    "load",
                    region,
                    slice,
                    index,
                    state,
                    false,
                    env,
                    linear_avail,
                );
                vec![elem, TypeExpr::StateToken(region.clone())]
            }
            NodeKind::Store {
                region,
                slice,
                index,
                value,
                state,
            } => {
                let elem = self.check_memory_access(
                    id,
                    span,
                    "store",
                    region,
                    slice,
                    index,
                    state,
                    true,
                    env,
                    linear_avail,
                );
                let vty = self.type_of(value, env, linear_avail, id, span, true, Some(&elem));
                self.expect_flow(&vty, &elem, false, id, span, "Value stored");
                vec![TypeExpr::StateToken(region.clone())]
            }
        }
    }

    /// `fN.from_bits(x)` (`x : uN`, da `fN` con la semántica anotada o `ieee754`) y
    /// `fN.to_bits(x)` (`x : fN`, da `uN` con la semántica anotada o `wrap`): los mismos
    /// bits, otro tipo (numeric-semantics §1).
    #[allow(clippy::too_many_arguments)]
    fn check_bits(
        &mut self,
        id: Option<u32>,
        span: Span,
        name: &str,
        op: &str,
        width: FloatWidth,
        sem: Option<&OpSem>,
        args: &[Expr],
        env: &Env,
        lin: &mut Linear,
    ) -> TypeExpr {
        let iw = bits_int_width(width);
        let uint = TypeExpr::Int { signed: false, width: iw, sem: IntSem::Wrap };
        let float = TypeExpr::Float { width, sem: FloatSem::Ieee754 };
        let [a] = args else {
            for a in args {
                let _ = self.type_of(a, env, lin, id, span, true, None);
            }
            self.type_error(id, span, format!("`{name}` takes 1 operand, got {}.", args.len()), "Pass one operand.");
            return error_ty();
        };
        let (from, to) = if op == "from_bits" { (&uint, &float) } else { (&float, &uint) };
        let t = self.type_of(a, env, lin, id, span, true, Some(from));
        let same_width = match (&t, from) {
            (TypeExpr::Int { signed: false, width, .. }, TypeExpr::Int { .. }) => *width == iw,
            (TypeExpr::Float { width: w, .. }, TypeExpr::Float { .. }) => *w == width,
            _ => t == error_ty(),
        };
        if !same_width {
            self.type_error(
                id,
                span,
                format!("Operand of `{name}` has type `{}`.", printer::fmt_type(&t)),
                format!("`{name}` takes a `{}` of the same width.", if op == "from_bits" { "uN" } else { "fN" }),
            );
            return error_ty();
        }
        match (to, sem) {
            (TypeExpr::Float { .. }, Some(OpSem::Float(fs))) => TypeExpr::Float { width, sem: *fs },
            (TypeExpr::Int { .. }, Some(OpSem::Int(is))) => TypeExpr::Int { signed: false, width: iw, sem: *is },
            (_, None) => to.clone(),
            _ => {
                self.type_error(
                    id,
                    span,
                    format!("`{name}` has a semantics annotation of the wrong kind."),
                    "`from_bits` takes a float semantics; `to_bits`, an integer one.",
                );
                error_ty()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_primop(
        &mut self,
        id: Option<u32>,
        span: Span,
        name: &str,
        sem: Option<&OpSem>,
        args: &[Expr],
        env: &Env,
        lin: &mut Linear,
    ) -> TypeExpr {
        if name == "select" {
            if args.len() != 3 {
                for a in args {
                    let _ = self.type_of(a, env, lin, id, span, true, None);
                }
                self.type_error(
                    id,
                    span,
                    format!("`select` takes 3 operands, got {}.", args.len()),
                    "`select(cond, a, b)`.",
                );
                return error_ty();
            }
            let cty = self.type_of(&args[0], env, lin, id, span, true, Some(&TypeExpr::Bool));
            self.expect_flow(
                &cty,
                &TypeExpr::Bool,
                true,
                id,
                span,
                "Condition of `select`",
            );
            let mut ta = self.type_of(&args[1], env, lin, id, span, true, None);
            let tb = self.type_of(&args[2], env, lin, id, span, true, Some(&ta));
            if let Some(l) = untyped_lit(&args[1])
                && untyped_lit(&args[2]).is_none()
                && literal_fits(l, &tb)
            {
                ta = tb.clone();
            }
            self.expect_flow(&tb, &ta, true, id, span, "Arms of `select` differ");
            return ta;
        }

        if let Some((prefix, op @ ("from_bits" | "to_bits"))) = name.split_once('.')
            && let Some(TypeExpr::Float { width, .. }) = prefix_scalar(prefix)
        {
            return self.check_bits(id, span, name, op, width, sem, args, env, lin);
        }
        let parsed = name
            .split_once('.')
            .and_then(|(p, op)| prefix_scalar(p).map(|s| (s, op)))
            .and_then(|(s, op)| classify_op(&s, op).map(|c| (s, c)));
        let Some((scalar, (arity, class))) = parsed else {
            for a in args {
                let _ = self.type_of(a, env, lin, id, span, true, None);
            }
            self.emit(
                "E105",
                Severity::Error,
                id,
                span,
                format!("Unknown primitive `{name}`."),
                "Use a primitive from the OSIR-Core vocabulary (e.g. `f64.add`, `u64.mul`, `select`).",
            );
            return error_ty();
        };

        if args.len() != arity {
            self.type_error(
                id,
                span,
                format!("`{name}` takes {arity} operand(s), got {}.", args.len()),
                "Pass the right number of operands.",
            );
        }
        let mut first_int_sem = None;
        for (k, a) in args.iter().enumerate() {
            let t = self.type_of(a, env, lin, id, span, true, Some(&scalar));
            if first_int_sem.is_none()
                && let TypeExpr::Int { sem, .. } = &t
            {
                first_int_sem = Some(*sem);
            }
            self.expect_flow(
                &t,
                &scalar,
                false,
                id,
                span,
                &format!("Operand {} of `{name}`", k + 1),
            );
        }

        match (&scalar, sem) {
            (TypeExpr::Float { .. }, Some(OpSem::Int(_)))
            | (TypeExpr::Int { .. } | TypeExpr::Bool, Some(OpSem::Float(_)))
            | (TypeExpr::Bool, Some(OpSem::Int(_))) => {
                self.type_error(
                    id,
                    span,
                    format!("`{name}` has a semantics annotation of the wrong kind."),
                    "Floats take `ieee754`/`reassoc`/`approx`; integers take `wrap`/`trap`/`sat`.",
                );
                return error_ty();
            }
            _ => {}
        }

        if class == OpClass::Test {
            return TypeExpr::Bool;
        }
        let eff_int_sem = match sem {
            Some(OpSem::Int(is)) => Some(*is),
            _ => first_int_sem,
        };
        let op = name.rsplit('.').next().unwrap_or("");
        if matches!(op, "shl" | "shr") && eff_int_sem == Some(IntSem::Sat) {
            self.type_error(
                id,
                span,
                format!("`{name}` with `sat` semantics is not defined (numeric-semantics §1)."),
                "Annotate the shift with `<wrap>` (masks the amount) or `<trap>`.",
            );
            return error_ty();
        }
        match scalar {
            TypeExpr::Float { width, .. } => TypeExpr::Float {
                width,
                sem: match sem {
                    Some(OpSem::Float(fs)) => *fs,
                    _ => FloatSem::Ieee754,
                },
            },
            TypeExpr::Int { signed, width, .. } => TypeExpr::Int {
                signed,
                width,
                sem: match sem {
                    Some(OpSem::Int(is)) => *is,
                    _ => first_int_sem.unwrap_or(IntSem::Wrap),
                },
            },
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_call(
        &mut self,
        id: Option<u32>,
        span: Span,
        callee: &str,
        region_args: &[String],
        args: &[Expr],
        lend: &[Expr],
        env: &Env,
        lin: &mut Linear,
    ) -> Vec<TypeExpr> {
        let Some(fd) = self.module.find_function(callee).cloned() else {
            for a in args.iter().chain(lend) {
                let _ = self.type_of(a, env, lin, id, span, true, None);
            }
            let expected = self.similar_function(callee, "Call a function defined in this module.");
            self.emit("E102", Severity::Error, id, span, format!("Undefined function `{callee}`."), expected);
            return vec![error_ty()];
        };
        if args.len() != fd.params.len() {
            self.type_error(
                id,
                span,
                format!(
                    "`{callee}` takes {} argument(s), got {}.",
                    fd.params.len(),
                    args.len()
                ),
                "Match the function signature.",
            );
        }
        let map: HashMap<String, String> = fd
            .region_params
            .iter()
            .cloned()
            .zip(region_args.iter().cloned())
            .collect();
        // `lend`: la llamada lee estas regiones y devuelve sus tokens. La función no los recibe,
        // así que no puede escribirlas (regla 13 de §2.2).
        let mut lent = Vec::new();
        let mut doubtful = Vec::new();
        let mut returned = Vec::new();
        for e in lend {
            let t = self.type_of(e, env, lin, id, span, true, None);
            match &t {
                TypeExpr::StateToken(r) if region_args.contains(r) && r != "world" => lent.push(r.clone()),
                // Puede ser de cualquiera de ellas: no se acusa a los argumentos por él.
                _ if is_error(&t) => doubtful.extend(region_args.iter().cloned()),
                _ => self.type_error(
                    id,
                    span,
                    format!("Call to `{callee}` lends `{}`, which is not the state of a region it receives.", ty_str(&t)),
                    "Lend the `st<R>` token of a region passed to the call.",
                ),
            }
            returned.push(t);
        }
        let mut arg_of: HashMap<String, &Expr> = HashMap::new();
        let mut passed = Vec::new();
        for (k, a) in args.iter().enumerate() {
            let expected = fd.params.get(k).map(|(_, t)| subst_regions(t, &map));
            let t = self.type_of(a, env, lin, id, span, true, expected.as_ref());
            if let Some((pname, _)) = fd.params.get(k) {
                passed.push((expected.unwrap(), t));
                arg_of.insert(pname.clone(), a);
            }
        }
        let readable = [lent.as_slice(), &doubtful].concat();
        let mut callee_tokens = cascades::token_regions(&fd, &map);
        let fits = |(pty, t): &(TypeExpr, TypeExpr)| is_error(t) || cascades::as_passed(t, pty, &callee_tokens, &readable) == pty;
        let same_count = region_args.len() == fd.region_params.len();
        let map = if same_count && passed.iter().all(fits) {
            map
        } else {
            // Con las regiones cambiadas de sitio fallan casi todos los argumentos: es un solo error.
            let map = self.check_region_args(id, span, &fd, region_args, map, &passed, &readable);
            callee_tokens = cascades::token_regions(&fd, &map);
            for ((pname, pty), (_, t)) in fd.params.iter().zip(&passed) {
                let pty = subst_regions(pty, &map);
                let t = cascades::as_passed(t, &pty, &callee_tokens, &readable);
                self.expect_flow(t, &pty, true, id, span, &format!("Argument `{pname}` of call to `{callee}`"));
            }
            map
        };
        if let Some(r) = lent.iter().find(|r| callee_tokens.contains(*r)) {
            self.type_error(
                id,
                span,
                format!("Call to `{callee}` lends `st<{r}>`, but `{callee}` also takes that state."),
                "Pass the token as an argument or lend it, not both.",
            );
        }
        // Con argumentos que no son los que pide, sus precondiciones no dicen nada nuevo, salvo que
        // se le pase la misma región dos veces.
        let failed = id.is_some_and(|n| self.said.failed.contains_key(&n));
        let r = |n: &String| map.get(n).cloned().unwrap_or_else(|| n.clone());
        let mut overlap = Vec::new();
        for wc in &fd.where_clauses {
            match wc {
                WhereClause::Disjoint(a, b) => {
                    let (ra, rb) = (r(a), r(b));
                    if !self.facts.is_disjoint(&ra, &rb) && (!failed || ra == rb) {
                        overlap.push((ra, rb));
                    }
                }
                _ if failed => {}
                WhereClause::Subregion(child, parent) => {
                    let (a, b) = (r(child), r(parent));
                    if !self.known_regions.contains(&a)
                        || !self.known_regions.contains(&b)
                        || !self.facts.is_subregion(&a, &b)
                    {
                        self.unproven_fact(
                            "E209", format!("subregion({a}, {b})"), id, span,
                            format!("Call to `{callee}` requires `subregion({a}, {b})`, which is unproven here."),
                            "Prove containment with a where clause or pass a subregion from region.split.",
                        );
                    }
                }
                WhereClause::LenCmp { left, op, right } => {
                    let actual = |name: &String| match arg_of.get(name).copied() {
                        Some(Expr::Var(n)) => Some(n.clone()),
                        _ => None,
                    };
                    let rhs = match right {
                        LenExpr::LenOf(n) => actual(n).map(LenExpr::LenOf),
                        LenExpr::Const(n) => Some(LenExpr::Const(*n)),
                    };
                    let (required, names) = match (actual(left), rhs) {
                        (Some(a), Some(b)) if self.facts.proves_len(&a, *op, &b) => continue,
                        (Some(left), Some(right)) => {
                            let names = [Some(left.clone()), match &right {
                                LenExpr::LenOf(n) => Some(n.clone()),
                                LenExpr::Const(_) => None,
                            }];
                            (WhereClause::LenCmp { left, op: *op, right }, names.into_iter().flatten().collect())
                        }
                        // Algún argumento no tiene nombre: la condición va con los de la función llamada.
                        _ => (wc.clone(), Vec::new()),
                    };
                    let condition = osir_core::printer::fmt_where(&required);
                    let message = format!("Call to `{callee}` requires `{condition}`, which is unproven here.");
                    self.unproven_len(condition.clone(), &names, id, span, message, "pass slices of proven lengths");
                }
                WhereClause::Index { .. } | WhereClause::Nonzero(_) => {
                    let actual = |name: &String| arg_of.get(name).copied();
                    let mut names = Vec::new();
                    let required = match wc {
                        WhereClause::Index { index, slice } => match (actual(index), actual(slice)) {
                            (Some(Expr::Lit(Literal::UInt(i), _)), Some(Expr::Var(x)))
                                if self.facts.proves_len(x, CmpOp::Gt, &LenExpr::Const(*i)) => continue,
                            (Some(Expr::Var(i)), Some(Expr::Var(x))) => {
                                names.extend([i.clone(), x.clone()]);
                                WhereClause::Index { index: i.clone(), slice: x.clone() }
                            }
                            _ => wc.clone(),
                        },
                        WhereClause::Nonzero(b) => match actual(b) {
                            Some(Expr::Lit(Literal::UInt(n), _)) if *n != 0 => continue,
                            Some(Expr::Var(n)) => {
                                names.push(n.clone());
                                WhereClause::Nonzero(n.clone())
                            }
                            _ => wc.clone(),
                        },
                        _ => unreachable!(),
                    };
                    if !names.is_empty() && self.facts.has_scalar(&required) { continue; }
                    let condition = osir_core::printer::fmt_where(&required);
                    let message = format!("Call to `{callee}` requires `{condition}`, which is unproven here.");
                    self.unproven_len(condition, &names, id, span, message, "pass arguments satisfying the scalar contract");
                }
                WhereClause::Compress { .. } => {} // Storage layout, checked by the backend.
            }
        }
        if !overlap.is_empty() {
            let list: Vec<_> = overlap.iter().map(|(a, b)| format!("`disjoint({a}, {b})`")).collect();
            let verb = if list.len() == 1 { "is" } else { "are" };
            let message = format!("Call to `{callee}` requires {}, which {verb} unproven here.", list.join(", "));
            self.unproven_disjoint("E203", overlap, id, span, message, "Pass regions that do not overlap.");
        }
        fd.returns.iter().map(|(_, t)| subst_regions(t, &map)).chain(returned).collect()
    }

    /// Cabecera de `par_map`/`par_map_reduce`/`theta_seq`: tipos de slices y tokens,
    /// capacidades, `disjoint` (solo bucles paralelos) y `len(in) == len(out)`.
    /// Devuelve los tipos de elemento de entrada y salida.
    #[allow(clippy::too_many_arguments)]
    fn check_loop_header(
        &mut self,
        nid: NodeId,
        span: Span,
        what: &str,
        parallel: bool,
        input: (&String, &Expr, &Expr),
        output: (&String, &Expr, &Expr),
        env: &Env,
        lin: &mut Linear,
    ) -> (TypeExpr, TypeExpr) {
        let id = Some(nid.0);
        let (in_region, in_slice, in_state) = input;
        let (out_region, out_slice, out_state) = output;
        if parallel && !self.facts.is_disjoint(in_region, out_region) {
            self.unproven_disjoint(
                "E203",
                vec![(in_region.clone(), out_region.clone())],
                id,
                span,
                format!("Parallel loop requires `disjoint({in_region}, {out_region})`."),
                "Use regions that do not overlap, or `theta_seq`.",
            );
        }
        if let (Expr::Var(a), Expr::Var(b)) = (in_slice, out_slice)
            && !self.facts.has_len_eq(a, b)
        {
            self.unproven_len(
                format!("len({a}) == len({b})"),
                &[a.clone(), b.clone()],
                id,
                span,
                format!("Length relation `len({a}) == len({b})` is unproven."),
                "guard the loop",
            );
        }
        let in_elem = self.check_slice_side(nid, span, what, "input", in_region, in_slice, in_state, env, lin);
        let out_elem =
            self.check_slice_side(nid, span, what, "output", out_region, out_slice, out_state, env, lin);
        (in_elem, out_elem)
    }

    /// Slice y token de un lado de un bucle: región declarada, capacidad (lectura:
    /// `shr`/`mut`/`own`; escritura: `mut`/`own`) y token `st<R>`. Devuelve el tipo
    /// de elemento.
    #[allow(clippy::too_many_arguments)]
    fn check_slice_side(
        &mut self,
        nid: NodeId,
        span: Span,
        what: &str,
        side: &str,
        region: &String,
        slice: &Expr,
        state: &Expr,
        env: &Env,
        lin: &mut Linear,
    ) -> TypeExpr {
        let id = Some(nid.0);
        {
            let sty = self.type_of(slice, env, lin, id, span, true, None);
            let elem = match &sty {
                TypeExpr::Slice {
                    region: r,
                    cap,
                    elem,
                } => {
                    if r != region {
                        self.type_error(
                            id,
                            span,
                            format!("`{what}` {side} slice lives in region `{r}`, but the loop declares `{region}`."),
                            "Use the slice's region in the loop header.",
                        );
                    }
                    let cap_ok = if side == "input" {
                        matches!(cap, CapMode::Shr | CapMode::Own | CapMode::Mut)
                    } else {
                        matches!(cap, CapMode::Mut | CapMode::Own)
                    };
                    if !cap_ok {
                        self.type_error(
                            id,
                            span,
                            format!("`{what}` {side} slice has capability `{cap:?}`."),
                            if side == "input" {
                                "Read through a `shr`, `mut` or `own` slice."
                            } else {
                                "Write through a `mut` or `own` slice."
                            },
                        );
                    }
                    (**elem).clone()
                }
                t if is_error(t) => error_ty(),
                t => {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "`{what}` {side} has type `{}`, expected a slice.",
                            ty_str(t)
                        ),
                        "Pass a slice.",
                    );
                    error_ty()
                }
            };
            let tty = self.type_of(state, env, lin, id, span, true, None);
            self.expect_flow(
                &tty,
                &TypeExpr::StateToken(region.clone()),
                true,
                id,
                span,
                &format!("`{what}` {side} state token"),
            );
            elem
        }
    }

    /// `par_blocks`: cada vuelta recibe un bloque de cada salida, con su token, y trabaja en él en
    /// orden. Hacia fuera es pura: solo lee lo que ninguna vuelta escribe.
    #[allow(clippy::too_many_arguments)]
    fn verify_par_blocks(
        &mut self,
        nid: NodeId,
        span: Span,
        count: &Expr,
        outs: &[BlockOut],
        idx_var: &str,
        body: RegionId,
        env: &Env,
        lin: &mut Linear,
    ) -> Vec<TypeExpr> {
        let id = Some(nid.0);
        let is_size = |t: &TypeExpr| is_error(t) || matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W64, .. });
        let mut size = |v: &mut Self, e: &Expr, what: &str| {
            let t = v.type_of(e, env, lin, id, span, true, Some(&TypeExpr::u64_wrap()));
            if !is_size(&t) {
                v.type_error(id, span, format!("{what} of `par_blocks` must be `u64`, found `{}`.", ty_str(&t)), "Pass a `u64`.");
            }
        };
        size(self, count, "`count`");
        outs.iter().for_each(|o| size(self, &o.size, "The block size"));
        for (k, a) in outs.iter().enumerate() {
            for b in &outs[k + 1..] {
                if a.region == b.region || !self.disjoint_by_parents(&a.region, &b.region) {
                    self.unproven_disjoint(
                        "E203",
                        vec![(a.region.clone(), b.region.clone())],
                        id,
                        span,
                        format!("The outputs of `par_blocks` need `disjoint({}, {})`.", a.region, b.region),
                        "Add it to `where`, or split one region with `region.split`.",
                    );
                }
            }
        }
        if let Some((n, what)) = foreign_to_blocks(self.module, body) {
            self.emit(
                "E401",
                Severity::Error,
                Some(n.0),
                self.module.node(n).span,
                format!("`{what}` cannot run inside `par_blocks`."),
                "Its body reads, writes its own blocks, and loops with `fold`, `par_for` and `theta_while`.",
            );
        }
        let mut body_env = env.clone();
        body_env.insert(idx_var.to_string(), TypeExpr::u64_wrap());
        let mut expect = Vec::new();
        for o in outs {
            let elem = self.check_slice_side(nid, span, "par_blocks", "output", &o.region, &o.slice, &o.state, env, lin);
            body_env.insert(
                o.slice_var.clone(),
                TypeExpr::Slice { region: o.block.clone(), cap: CapMode::Mut, elem: Box::new(elem) },
            );
            body_env.insert(o.state_var.clone(), TypeExpr::StateToken(o.block.clone()));
            expect.push(TypeExpr::StateToken(o.block.clone()));
        }
        for (k, o) in outs.iter().enumerate() {
            if self.known_regions.contains(&o.block) || o.block == "world" || outs[..k].iter().any(|p| p.block == o.block) {
                self.emit(
                    "E206",
                    Severity::Error,
                    id,
                    span,
                    format!("`par_blocks<{} -> {}>` reuses region `{}`, which already exists in scope.", o.region, o.block, o.block),
                    "Give each block a new region name.",
                );
            }
        }
        let tokens: Vec<String> = outs.iter().map(|o| o.state_var.clone()).collect();
        let in_blocks = std::mem::replace(&mut self.in_blocks, true);
        let ((tys, left), after) = self.scoped(|v| {
            for o in outs {
                v.facts.add_view(&o.region, &o.block);
                v.known_regions.push(o.block.clone());
                v.note_len(Some(&o.slice_var), &o.size);
            }
            let mut body_lin: Linear = tokens.iter().cloned().collect();
            let tys = v.verify_region(body, &mut body_env, &mut body_lin, true, &expect);
            (tys, body_lin)
        });
        self.in_blocks = in_blocks;
        self.unused_token_accs(nid, span, "par_blocks", &tokens, &left);
        self.facts.intersect_disjoint(&after);
        let names: Vec<String> = tokens.iter().map(|t| format!("next_{}", t.trim_start_matches('%'))).collect();
        self.check_yield_list(nid, span, body, "par_blocks", &names, &tys, &expect);
        outs.iter().map(|o| TypeExpr::StateToken(o.region.clone())).collect()
    }

    /// Región madre de `r` por `region.split`, y la madre de esta, etc.
    fn split_ancestors(&self, r: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = r.to_string();
        while let Some(p) = self.split_parent.get(&cur) {
            if out.contains(p) {
                break;
            }
            out.push(p.clone());
            cur = p.clone();
        }
        out
    }

    /// `io.<op>` (spec/io.md, fase 1). Todas consumen y devuelven `st<world>`, como
    /// `foreign.call`; `io.map` crea una región nueva de solo lectura, como `region.freeze`.
    #[allow(clippy::too_many_arguments)]
    fn verify_io(
        &mut self,
        nid: NodeId,
        node: &Node,
        op: IoOp,
        regions: &[String],
        args: &[Expr],
        env: &mut Env,
        linear_avail: &mut Linear,
        allow_effects: bool,
    ) -> Vec<TypeExpr> {
        let (id, span) = (Some(nid.0), node.span);
        let name = op.name();
        if !allow_effects {
            self.emit(
                "E401",
                Severity::Error,
                id,
                span,
                format!("Impure `io.{name}` inside a parallel pure body."),
                "Move I/O outside `par_*`, `fold` and `theta_*` bodies.",
            );
        }
        let (fd_t, err_t, u64_t, world_t) = (io_fd_ty(), io_err_ty(), TypeExpr::u64_wrap(), TypeExpr::StateToken("world".into()));
        let mut out = match op {
            IoOp::Open => {
                let pty = self.type_of(&args[0], env, linear_avail, id, span, true, None);
                if !is_byte_slice(&pty) && !is_error(&pty) {
                    self.type_error(
                        id,
                        span,
                        format!("`io.open` path has type `{}`, expected a slice of `u8<wrap>`.", ty_str(&pty)),
                        "Pass the path bytes, without a terminating zero.",
                    );
                }
                // La ruta se lee sin token, como una lectura indexada.
                self.check_index_read(&args[0], &pty, id, span);
                self.io_arg(&args[1], &io_err_ty(), "Flags", name, env, linear_avail, id, span);
                vec![fd_t.clone(), err_t.clone()]
            }
            IoOp::Size => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                vec![u64_t.clone(), err_t.clone()]
            }
            IoOp::Preallocate => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                self.io_arg(&args[1], &u64_t, "Length", name, env, linear_avail, id, span);
                vec![err_t.clone()]
            }
            IoOp::Close => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                vec![err_t.clone()]
            }
            IoOp::Map | IoOp::MapOut => {
                let r = regions[0].clone();
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                self.io_arg(&args[1], &u64_t, "Offset", name, env, linear_avail, id, span);
                self.io_arg(&args[2], &u64_t, "Length", name, env, linear_avail, id, span);
                // Región nueva (E206), disjunta de todas y de `world`.
                if self.known_regions.contains(&r) || r == "world" {
                    self.emit(
                        "E206",
                        Severity::Error,
                        id,
                        span,
                        format!("`io.{name}<{r}>` reuses region `{r}`, which already exists in scope."),
                        "Give the mapped region a new name.",
                    );
                } else {
                    for k in self.known_regions.clone() {
                        self.facts.add_disjoint(&r, &k);
                    }
                    self.facts.add_disjoint(&r, "world");
                    self.known_regions.push(r.clone());
                }
                let cap = if op == IoOp::MapOut { CapMode::Mut } else { CapMode::Shr };
                vec![
                    TypeExpr::Slice { region: r.clone(), cap, elem: Box::new(byte_ty()) },
                    TypeExpr::StateToken(r),
                    err_t.clone(),
                ]
            }
            IoOp::Read => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[1], env, linear_avail, id, span, true, None);
                let r = match &bty {
                    TypeExpr::Slice { region, cap: CapMode::Mut | CapMode::Own, elem } if **elem == byte_ty() => region.clone(),
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`io.read` buffer has type `{}`, expected a mutable slice of `u8<wrap>`.", ty_str(t)),
                                "Pass a mutable or owned byte slice.",
                            );
                        }
                        String::new()
                    }
                };
                self.io_arg(&args[2], &u64_t, "Offset", name, env, linear_avail, id, span);
                let st = if r.is_empty() { error_ty() } else { TypeExpr::StateToken(r) };
                self.io_arg(&args[3], &st, "State token", name, env, linear_avail, id, span);
                vec![u64_t.clone(), err_t.clone(), st]
            }
            IoOp::ReadStart | IoOp::ReadAhead => {
                let p = regions[0].clone();
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[1], env, linear_avail, id, span, true, None);
                let r = match &bty {
                    TypeExpr::Slice { region, cap: CapMode::Mut | CapMode::Own, elem } if **elem == byte_ty() => region.clone(),
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`io.{name}` buffer has type `{}`, expected a mutable slice of `u8<wrap>`.", ty_str(t)),
                                "Pass a mutable or owned byte slice.",
                            );
                        }
                        String::new()
                    }
                };
                self.io_arg(&args[2], &u64_t, "Offset", name, env, linear_avail, id, span);
                self.io_arg(&args[3], &u64_t, "Length", name, env, linear_avail, id, span);
                self.io_arg(&args[4], &TypeExpr::StateToken(r.clone()), "State token", name, env, linear_avail, id, span);
                self.io_pending(&p, &r, name, "read", id, span);
                vec![u64_t.clone(), TypeExpr::StateToken(p)]
            }
            IoOp::Write => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[1], env, linear_avail, id, span, true, None);
                if !is_byte_slice(&bty) && !is_error(&bty) {
                    self.type_error(
                        id,
                        span,
                        format!("`io.write` buffer has type `{}`, expected a slice of `u8<wrap>`.", ty_str(&bty)),
                        "Pass a byte slice.",
                    );
                }
                if args.len() == 4 {
                    // Con el token de su región, la lectura queda ordenada con las
                    // escrituras: vale para un búfer que se reutiliza.
                    let st = match &bty {
                        TypeExpr::Slice { region, .. } => TypeExpr::StateToken(region.clone()),
                        _ => error_ty(),
                    };
                    self.io_arg(&args[2], &st, "State token", name, env, linear_avail, id, span);
                    vec![u64_t.clone(), err_t.clone(), st]
                } else {
                    // Sin token, el búfer se lee como una lectura indexada: si se llenó en
                    // esta función, se congela antes (`region.freeze`).
                    self.check_index_read(&args[1], &bty, id, span);
                    vec![u64_t.clone(), err_t.clone()]
                }
            }
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome | IoOp::ReadAt => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                let st = self.io_buffer(&args[1], &byte_ty(), op.writes_buffer(), name, env, linear_avail, id, span);
                self.io_arg(&args[2], &u64_t, "Position", name, env, linear_avail, id, span);
                self.io_arg(&args[3], &u64_t, "Length", name, env, linear_avail, id, span);
                if op == IoOp::ReadAt {
                    self.io_arg(&args[4], &u64_t, "Offset", name, env, linear_avail, id, span);
                }
                self.io_arg(&args[args.len() - 2], &st, "State token", name, env, linear_avail, id, span);
                vec![u64_t.clone(), err_t.clone(), st]
            }
            IoOp::Stream => self.check_stream(nid, span, regions, args, env, linear_avail),
            IoOp::Poll => {
                let st = self.io_buffer(&args[0], &u64_t, true, name, env, linear_avail, id, span);
                self.io_arg(&args[1], &u64_t, "Entry count", name, env, linear_avail, id, span);
                self.io_arg(&args[2], &u64_t, "Wait", name, env, linear_avail, id, span);
                self.io_arg(&args[3], &st, "State token", name, env, linear_avail, id, span);
                vec![u64_t.clone(), err_t.clone(), st]
            }
            IoOp::Flush => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                vec![err_t.clone()]
            }
            IoOp::Listen => {
                self.io_arg(&args[0], &err_t, "Address", name, env, linear_avail, id, span);
                self.io_arg(&args[1], &err_t, "Port", name, env, linear_avail, id, span);
                vec![fd_t.clone(), err_t.clone(), err_t.clone()]
            }
            IoOp::Accept => {
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                vec![fd_t.clone(), err_t.clone()]
            }
            IoOp::Connect => {
                self.io_arg(&args[0], &err_t, "Address", name, env, linear_avail, id, span);
                self.io_arg(&args[1], &err_t, "Port", name, env, linear_avail, id, span);
                self.io_arg(&args[2], &u64_t, "Wait", name, env, linear_avail, id, span);
                vec![fd_t.clone(), err_t.clone()]
            }
            IoOp::Allgather | IoOp::AllgatherStart => {
                // Los descriptores y los cortes se leen sin token, como una lectura indexada.
                for (i, want) in [(0, &fd_t), (3, &u64_t)] {
                    let t = self.type_of(&args[i], env, linear_avail, id, span, true, None);
                    match &t {
                        TypeExpr::Slice { elem, .. } if **elem == *want => self.check_index_read(&args[i], &t, id, span),
                        _ if is_error(&t) => {}
                        _ => {
                            let what = if i == 0 { "peers" } else { "cuts" };
                            self.type_error(
                                id,
                                span,
                                format!("`io.{name}` {what} have type `{}`, expected a slice of `{}`.", ty_str(&t), ty_str(want)),
                                "Pass one socket per node, and one cut more than nodes.",
                            );
                        }
                    }
                }
                self.io_arg(&args[1], &u64_t, "Node", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[2], env, linear_avail, id, span, true, None);
                let st = match &bty {
                    TypeExpr::Slice { region, cap: CapMode::Mut | CapMode::Own, elem } if elem.view_bytes().is_some() => {
                        TypeExpr::StateToken(region.clone())
                    }
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`io.{name}` buffer has type `{}`, expected a mutable slice of numbers.", ty_str(t)),
                                "Pass a mutable slice of integers or floats.",
                            );
                        }
                        error_ty()
                    }
                };
                self.io_arg(&args[4], &u64_t, "Wait", name, env, linear_avail, id, span);
                self.io_arg(&args[5], &st, "State token", name, env, linear_avail, id, span);
                if op == IoOp::Allgather {
                    vec![err_t.clone(), st]
                } else {
                    let p = regions[0].clone();
                    if let TypeExpr::StateToken(r) = &st {
                        self.io_pending(&p, r, name, "gather", id, span);
                    }
                    vec![u64_t.clone(), TypeExpr::StateToken(p)]
                }
            }
            IoOp::Clock => vec![u64_t.clone()],
            IoOp::WriteStart | IoOp::PwriteStart => {
                let p = regions[0].clone();
                self.io_arg(&args[0], &fd_t, "Descriptor", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[1], env, linear_avail, id, span, true, None);
                let r = match &bty {
                    TypeExpr::Slice { region, elem, .. } if **elem == byte_ty() => region.clone(),
                    t => {
                        if !is_error(t) {
                            self.type_error(
                                id,
                                span,
                                format!("`io.{name}` buffer has type `{}`, expected a slice of `u8<wrap>`.", ty_str(t)),
                                "Pass a byte slice.",
                            );
                        }
                        String::new()
                    }
                };
                let (len_idx, tok_idx) = if op == IoOp::PwriteStart {
                    self.io_arg(&args[2], &u64_t, "Offset", name, env, linear_avail, id, span);
                    (3, 4)
                } else {
                    (2, 3)
                };
                self.io_arg(&args[len_idx], &u64_t, "Length", name, env, linear_avail, id, span);
                self.io_arg(&args[tok_idx], &TypeExpr::StateToken(r.clone()), "State token", name, env, linear_avail, id, span);
                // `P` es nueva o ya era pendiente de la misma región (acumulador de un
                // `theta_while`: cada vuelta encarga la escritura siguiente).
                self.io_pending(&p, &r, name, "write", id, span);
                vec![u64_t.clone(), TypeExpr::StateToken(p)]
            }
            IoOp::WriteWait | IoOp::ReadWait | IoOp::AllgatherWait => {
                let (p, r) = (regions[0].clone(), regions[1].clone());
                self.io_arg(&args[0], &u64_t, "Handle", name, env, linear_avail, id, span);
                let bty = self.type_of(&args[1], env, linear_avail, id, span, true, None);
                if !matches!(&bty, TypeExpr::Slice { region, .. } if *region == r) && !is_error(&bty) {
                    self.type_error(
                        id,
                        span,
                        format!("`io.{name}<{p} -> {r}>` buffer has type `{}`, expected a slice of region `{r}`.", ty_str(&bty)),
                        "Pass the buffer given to the matching `start` operation.",
                    );
                }
                if self.pending_of.get(&p) != Some(&r) {
                    self.emit(
                        "E603",
                        Severity::Error,
                        id,
                        span,
                        format!("`io.{name}<{p} -> {r}>`: `{p}` is not a pending operation of `{r}`."),
                        "Wait with the regions of the matching `start` operation.",
                    );
                }
                self.io_arg(&args[2], &TypeExpr::StateToken(p), "Pending token", name, env, linear_avail, id, span);
                if op == IoOp::AllgatherWait {
                    vec![err_t.clone(), TypeExpr::StateToken(r)]
                } else {
                    vec![u64_t.clone(), err_t.clone(), TypeExpr::StateToken(r)]
                }
            }
        };
        self.io_arg(&args[args.len() - 1], &world_t, "World token", name, env, linear_avail, id, span);
        out.push(world_t);
        out
    }

    /// `p` pasa a ser la región pendiente de `r` que da `io.*_start<P>`: un nombre nuevo, o uno que ya lo era.
    #[allow(clippy::too_many_arguments)]
    fn io_pending(&mut self, p: &str, r: &str, name: &str, what: &str, id: Option<u32>, span: Span) {
        match self.pending_of.get(p) {
            Some(prev) if *prev == r => {}
            _ if self.known_regions.iter().any(|k| k == p) || p == "world" => self.emit(
                "E206",
                Severity::Error,
                id,
                span,
                format!("`io.{name}<{p}>` reuses region `{p}`, which is not a pending {what} of `{r}`."),
                format!("Give the pending {what} a new name."),
            ),
            _ => {
                self.pending_of.insert(p.into(), r.into());
                self.known_regions.push(p.into());
            }
        }
    }

    /// `io.stream<feed, work, [order,] drain>(slots, bytes, args..., w)`: comprueba cada función
    /// como una llamada con un puesto de una región nueva, y da los tokens que devuelven.
    fn check_stream(&mut self, nid: NodeId, span: Span, names: &[String], args: &[Expr], env: &Env, lin: &mut Linear) -> Vec<TypeExpr> {
        let id = Some(nid.0);
        let u64_t = TypeExpr::u64_wrap();
        let (split, roles) = (stream_split(names), stream_roles(names));
        let sizes = 1 + 1 + usize::from(split);
        for (what, a) in ["Slot count", "Slot size", "Output size"].into_iter().zip(args).take(sizes) {
            let t = self.type_of(a, env, lin, id, span, true, Some(&u64_t));
            self.expect_flow(&t, &u64_t, true, id, span, &format!("{what} of `io.stream`"));
        }
        for name in names {
            if self.module.find_function(name).is_none() {
                self.emit("E102", Severity::Error, id, span, format!("Undefined function `{name}`."), self.similar_function(name, "Call a function defined in this module."));
                return vec![error_ty()];
            }
        }
        let bad: Vec<String> = names.iter().zip(roles).filter_map(|(n, role)| self.stream_shape(n, *role, split)).collect();
        for message in &bad {
            self.type_error(
                id,
                span,
                message.clone(),
                "Expected fn(slot: slice<S, mut, u8<wrap>>, ..., ss: st<S>, w: st<world>) -> (go: bool, tokens..., ss': st<S>, w': st<world>); the worker takes only scalars and returns only its two tokens, and the ordered step returns only tokens. With five functions each slot is an input `slice<I, ..>` that the first two fill and an output `slice<O, ..>`: the worker takes both, `shr` and `mut`, the ordered step reads the input and the last one takes the output (spec/io.md, 3.4).",
            );
        }
        if !bad.is_empty() {
            return vec![error_ty()];
        }
        for (role, name) in roles.iter().zip(names) {
            let who = match role {
                StreamRole::Feed | StreamRole::Drain => continue,
                StreamRole::Fill => "filling step",
                StreamRole::Work => "worker",
                StreamRole::Order => "ordered step",
            };
            if let Some(what) = self.worker_effect(name) {
                self.emit(
                    "E401",
                    Severity::Error,
                    id,
                    span,
                    format!("The {who} `{name}` of `io.stream` runs in parallel and uses {what}."),
                    "Move that effect to the feeding or the draining function; the others may only use `io.read_at` and `io.clock`.",
                );
            }
        }
        let Some(parts) = osir_core::stream_args(self.module, names, args) else {
            self.type_error(
                id,
                span,
                format!("`io.stream` takes {} argument(s) for its functions, got {}.",
                    names.iter().zip(roles).filter_map(|(n, role)| Some(self.module.find_function(n)?.params.len() - role.sides(split).len() - role.tokens(split))).sum::<usize>(),
                    args.len().saturating_sub(sizes + 1)),
                "Pass the slots, the bytes of each one, the arguments of its functions in order and `world`.",
            );
            return vec![error_ty()];
        };
        // Los búferes del puesto: regiones que nadie más nombra, disjuntas de todas.
        let mut env = env.clone();
        let w = format!("$w{}", nid.0);
        env.insert(w.clone(), TypeExpr::StateToken("world".into()));
        let sides: Vec<[String; 3]> = ["", "o"][..sizes - 1].iter().map(|k| ["slot", "ss", "S"].map(|x| format!("${x}{k}{}", nid.0))).collect();
        for ([slot, ss, region], size) in sides.iter().zip(&args[1..]) {
            for k in self.known_regions.clone() {
                self.facts.add_disjoint(region, &k);
            }
            self.facts.add_disjoint(region, "world");
            self.known_regions.push(region.clone());
            self.local_regions.insert(region.clone());
            // Quien no lo escribe lo recibe `shr`, con otro nombre.
            for (name, cap) in [(slot.clone(), CapMode::Mut), (format!("{slot}r"), CapMode::Shr)] {
                if let Expr::Lit(Literal::UInt(n), _) = size {
                    self.facts.add_len_const(&name, *n);
                }
                env.insert(name, TypeExpr::Slice { region: region.clone(), cap, elem: Box::new(byte_ty()) });
            }
            env.insert(ss.clone(), TypeExpr::StateToken(region.clone()));
        }
        let var = |n: &String| Expr::Var(n.clone());
        self.check_stream_regions(id, span, names, &parts, &env);
        let mut out = Vec::new();
        for (k, own) in parts.into_iter().enumerate() {
            let f = self.module.find_function(&names[k]).expect("comprobada").clone();
            // Las regiones de la función salen de los tipos de sus argumentos.
            let mut map: HashMap<&String, String> = HashMap::new();
            let own_sides = roles[k].sides(split);
            for ((_, t), a) in f.params[own_sides.len()..].iter().zip(own) {
                let given = if let Expr::Var(n) = a { env.get(n) } else { None };
                match (t, given) {
                    (TypeExpr::Slice { region: p, .. }, Some(TypeExpr::Slice { region: r, .. }))
                    | (TypeExpr::StateToken(p), Some(TypeExpr::StateToken(r))) => {
                        map.entry(p).or_insert_with(|| r.clone());
                    }
                    _ => {}
                }
            }
            for ((_, t), side) in f.params.iter().zip(own_sides) {
                if let TypeExpr::Slice { region: s, .. } = t {
                    map.insert(s, sides[usize::from(side.out)][2].clone());
                }
            }
            let Some(region_args) = f.region_params.iter().map(|p| map.get(p).cloned()).collect::<Option<Vec<_>>>() else {
                self.type_error(id, span, format!("`io.stream` cannot infer the regions of `{}`.", names[k]), "Pass a slice or a token of each region.");
                return vec![error_ty()];
            };
            let slots = own_sides.iter().map(|s| {
                let name = &sides[usize::from(s.out)][0];
                var(&if s.writes { name.clone() } else { format!("{name}r") })
            });
            let tokens: Vec<String> = own_sides.iter().filter(|s| s.writes).map(|s| sides[usize::from(s.out)][1].clone()).chain([w.clone()]).collect();
            lin.extend(tokens.iter().cloned());
            let full: Vec<Expr> = slots.chain(own.iter().cloned()).chain(tokens.iter().map(var)).collect();
            let mut returned = self.check_call(id, span, &names[k], &region_args, &full, &[], &env, lin);
            returned.truncate(returned.len().saturating_sub(roles[k].tokens(split)));
            let first = usize::from(roles[k].decides()).min(returned.len());
            out.extend(returned.drain(first..));
        }
        out
    }

    /// `feed`, `order` y `drain` de `io.stream` corren a la vez, cada una en un puesto: lo que
    /// escribe una tiene que ser disjunto de lo que tocan las otras.
    fn check_stream_regions(&mut self, id: Option<u32>, span: Span, names: &[String], parts: &[&[Expr]], env: &Env) {
        let used = |k: usize| {
            let regions = |token: bool| {
                parts[k].iter().filter_map(move |a| match (a, token) {
                    (Expr::Var(n), true) => match env.get(n) {
                        Some(TypeExpr::StateToken(r)) => Some(r.clone()),
                        _ => None,
                    },
                    (Expr::Var(n), false) => match env.get(n) {
                        Some(TypeExpr::Slice { region, .. }) => Some(region.clone()),
                        _ => None,
                    },
                    _ => None,
                })
            };
            let mut writes: BTreeSet<String> = regions(true).collect();
            // El token de `world` lo pone la operación: basta con recibir un búfer `mut` suyo.
            if parts[k].iter().any(|a| {
                matches!(a, Expr::Var(n) if matches!(env.get(n), Some(TypeExpr::Slice { region, cap, .. }) if region == "world" && *cap != CapMode::Shr))
            }) {
                writes.insert("world".into());
            }
            let touches: BTreeSet<String> = regions(false).chain(writes.iter().cloned()).collect();
            (writes, touches)
        };
        let sides: Vec<usize> = (0..names.len()).filter(|&k| !matches!(stream_roles(names)[k], StreamRole::Fill | StreamRole::Work)).collect();
        for (n, &j) in sides.iter().enumerate() {
            let (writes, touches) = used(j);
            for &k in &sides[n + 1..] {
                let (other_writes, other_touches) = used(k);
                for a in &touches {
                    for b in &other_touches {
                        if (writes.contains(a) || other_writes.contains(b)) && !self.disjoint_by_parents(a, b) {
                            self.emit(
                                "E203",
                                Severity::Error,
                                id,
                                span,
                                format!("`{}` and `{}` of `io.stream` run at the same time and need `disjoint({a}, {b})`.", names[j], names[k]),
                                "Give each function its own regions; what one finds out for the next goes in the slot.",
                            );
                        }
                    }
                }
            }
        }
    }

    /// Qué falla en la firma de una función de `io.stream`.
    fn stream_shape(&self, name: &str, role: StreamRole, split: bool) -> Option<String> {
        let f = self.module.find_function(name)?;
        let world = TypeExpr::StateToken("world".into());
        let shape = || {
            let (p, r, sides) = (&f.params, &f.returns, role.sides(split));
            let (last, first) = (role.tokens(split), usize::from(role.decides()));
            if p.len() < sides.len() + last || r.len() < first + last {
                return None;
            }
            // Los búferes del puesto, los tokens de los que escribe y `world`.
            let mut st = Vec::new();
            for ((_, t), side) in p.iter().zip(sides) {
                match t {
                    TypeExpr::Slice { region, cap, elem }
                        if **elem == byte_ty()
                            && f.region_params.contains(region)
                            && *cap == if side.writes { CapMode::Mut } else { CapMode::Shr } =>
                    {
                        st.push((TypeExpr::StateToken(region.clone()), side.writes));
                    }
                    _ => return None,
                }
            }
            let tail: Vec<&TypeExpr> = st.iter().filter(|(_, writes)| *writes).map(|(t, _)| t).chain([&world]).collect();
            let ends = p[p.len() - last..].iter().map(|(_, t)| t).eq(tail.iter().copied())
                && r[r.len() - last..].iter().map(|(_, t)| t).eq(tail.iter().copied());
            let mine = |t: &TypeExpr| st.iter().all(|(s, _)| t != s) && *t != world;
            let middle = &p[sides.len()..p.len() - last];
            let tokens = |r: &[(Option<String>, TypeExpr)]| r.iter().all(|(_, t)| matches!(t, TypeExpr::StateToken(_)) && mine(t));
            let ok = match role {
                StreamRole::Fill | StreamRole::Work => {
                    r.len() == last && middle.iter().all(|(_, t)| matches!(t, TypeExpr::Int { .. } | TypeExpr::Float { .. } | TypeExpr::Bool))
                }
                _ => {
                    (first == 0 || r[0].1 == TypeExpr::Bool) && middle.iter().all(|(_, t)| mine(t)) && tokens(&r[first..r.len() - last])
                }
            };
            (ends && ok).then_some(())
        };
        let what = match role {
            StreamRole::Fill => "the filling step",
            StreamRole::Work => "the worker",
            StreamRole::Order => "the ordered step",
            StreamRole::Feed | StreamRole::Drain => "the feeding or draining function",
        };
        shape().is_none().then(|| format!("`{name}` cannot be {what} of `io.stream`."))
    }

    /// El primer efecto que un trabajador de `io.stream` no puede tener, también en lo que llama.
    fn worker_effect(&self, name: &str) -> Option<String> {
        let mut seen = HashSet::new();
        let mut todo = vec![self.module.find_function(name)?.body];
        while let Some(r) = todo.pop() {
            if !seen.insert(r) {
                continue;
            }
            for &nid in &self.module.region(r).nodes {
                let kind = &self.module.node(nid).kind;
                match kind {
                    NodeKind::Io { op, .. } if !matches!(op, IoOp::ReadAt | IoOp::Clock) => return Some(format!("`io.{}`", op.name())),
                    NodeKind::ForeignCall { callee, .. } => return Some(format!("the external function `{callee}`")),
                    NodeKind::AtomicRmw { .. } | NodeKind::AtomicCas { .. } => return Some("an atomic operation".into()),
                    NodeKind::Call { callee, .. } => todo.extend(self.module.find_function(callee).map(|f| f.body)),
                    _ => {}
                }
                todo.extend(child_regions(kind));
            }
        }
        None
    }

    /// Comprueba el búfer de `io.<op>` y da el tipo del token de su región.
    #[allow(clippy::too_many_arguments)]
    fn io_buffer(&mut self, e: &Expr, want: &TypeExpr, writes: bool, name: &str, env: &mut Env, linear_avail: &mut Linear, id: Option<u32>, span: Span) -> TypeExpr {
        match self.type_of(e, env, linear_avail, id, span, true, None) {
            TypeExpr::Slice { region, cap, elem } if *elem == *want && (!writes || matches!(cap, CapMode::Mut | CapMode::Own)) => {
                TypeExpr::StateToken(region)
            }
            t => {
                if !is_error(&t) {
                    let what = if writes { "a mutable slice" } else { "a slice" };
                    self.type_error(
                        id,
                        span,
                        format!("`io.{name}` buffer has type `{}`, expected {what} of `{}`.", ty_str(&t), ty_str(want)),
                        "Pass a buffer of that type, or view it with `region.view`.",
                    );
                }
                error_ty()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn io_arg(&mut self, e: &Expr, want: &TypeExpr, what: &str, name: &str, env: &mut Env, linear_avail: &mut Linear, id: Option<u32>, span: Span) {
        let t = self.type_of(e, env, linear_avail, id, span, true, Some(want));
        self.expect_flow(&t, want, true, id, span, &format!("{what} of `io.{name}`"));
    }

    /// `E601`: el código de error de cada `io.*` tiene que usarse (spec/io.md §2).
    fn check_io_errors_used(&mut self, body: RegionId) {
        let uses = count_var_uses(self.module, body);
        let mut stack = vec![body];
        while let Some(r) = stack.pop() {
            for &nid in &self.module.region(r).nodes.clone() {
                let node = self.module.node(nid).clone();
                if let NodeKind::Io { op, .. } = &node.kind
                    && let Some(err) = node.bindings.get(op.err_index())
                    && uses.get(err).copied().unwrap_or(0) == 0
                {
                    self.emit(
                        "E601",
                        Severity::Error,
                        Some(nid.0),
                        node.span,
                        format!("The error code `{err}` of `io.{}` is never used.", op.name()),
                        "Compare it with 0 (for example in a `gamma`) or return it.",
                    );
                }
                stack.extend(child_regions(&node.kind));
            }
        }
    }

    /// Una región sale de la otra por `region.split` (se solapan).
    fn split_related(&self, a: &str, b: &str) -> bool {
        self.split_ancestors(a).iter().any(|p| p == b) || self.split_ancestors(b).iter().any(|p| p == a)
    }

    /// Lo que se sabe de una región vale para sus partes y sus vistas. Hace falta mirarlo aquí
    /// porque las de un cuerpo interior no están en `facts` fuera de él.
    fn disjoint_by_parents(&self, a: &str, b: &str) -> bool {
        let up = |r: &str| std::iter::once(r.to_string()).chain(self.split_ancestors(r)).collect::<Vec<_>>();
        let (a, b) = (up(a), up(b));
        a.iter().any(|p| b.iter().any(|q| self.facts.is_disjoint(p, q)))
    }

    /// El slice `name` mide `len`, si `len` es una constante o el largo de otro.
    fn note_len(&mut self, name: Option<&String>, len: &Expr) {
        let source = match len {
            Expr::Var(n) => self.len_source.get(n).cloned(),
            Expr::Lit(Literal::UInt(n), _) => Some(LenExpr::Const(*n)),
            _ => None,
        };
        match (name, source) {
            (Some(name), Some(LenExpr::LenOf(src))) => self.facts.add_len_eq(name, &src),
            (Some(name), Some(LenExpr::Const(n))) => self.facts.add_len_const(name, n),
            _ => {}
        }
    }

    fn is_local(&self, r: &str) -> bool {
        self.local_regions.contains(r) || self.split_ancestors(r).iter().any(|p| self.local_regions.contains(p))
    }

    /// Una lectura `a[i]` no está ordenada por tokens respecto a las escrituras:
    /// solo es válida si la región de `a` es disjunta de toda región que la función
    /// pueda escribir (`E207`). Los límites se comprueban en tiempo de ejecución.
    fn check_index_read(&mut self, base: &Expr, bty: &TypeExpr, nid: Option<u32>, span: Span) {
        let TypeExpr::Slice { region, .. } = bty else {
            return;
        };
        let name = match base {
            Expr::Var(v) => v.clone(),
            _ => "<slice>".to_string(),
        };
        if !self.in_pred && self.lent.contains(region) {
            return;
        }
        let own_out = !self.in_pred
            && self.out_read.as_ref().is_some_and(|(s, r)| *s == name && r == region);
        let clash: Vec<String> = self
            .written_regions
            .iter()
            .filter(|w| !(own_out && *w == region))
            .filter(|w| {
                // Memoria de `region.alloc` (o una parte suya) es disjunta de todo lo que
                // no sea ella misma, sus partes o la región de la que sale.
                let fresh = *w != region
                    && !self.split_related(w, region)
                    && (self.is_local(w) || self.is_local(region));
                !fresh && !self.disjoint_by_parents(region, w)
            })
            .cloned()
            .collect();
        if !clash.is_empty() {
            let ctx = if self.in_pred {
                "Contract predicate"
            } else {
                "Indexed read"
            };
            let message = format!(
                "{ctx} `{name}[...]` reads region `{region}`, which may alias written region(s) {}.",
                clash.iter().map(|r| format!("`{r}`")).collect::<Vec<_>>().join(", ")
            );
            let expected = if clash.iter().all(|r| r == region) {
                format!("Read it with `load<{region}>` and its state token, or through a loop input.")
            } else {
                format!("Add `where disjoint({region}, R)` for each written region, or read through a loop input / `load` with its state token.")
            };
            let pairs = clash.into_iter().map(|w| (region.clone(), w)).collect();
            self.unproven_disjoint("E207", pairs, nid, span, message, &expected);
        }
    }

    /// Como [`Verifier::check_loop_yield`], para cualquier número de valores.
    /// Acumuladores de estado (`st<R>`) de un bucle secuencial: el cuerpo los recibe y
    /// devuelve el siguiente, así que puede hacer `load`/`store` en `R`. `world` solo en
    /// `theta_while`; nunca tokens de efecto, ni si las vueltas pueden ir en paralelo
    /// (`parallel`, los segmentos). Devuelve sus variables, que el cuerpo recibe como lineales.
    fn token_accs(
        &mut self,
        nid: NodeId,
        span: Span,
        what: &str,
        acc_vars: &[String],
        init_tys: &[TypeExpr],
        parallel: bool,
    ) -> Vec<String> {
        let mut tok_vars = Vec::new();
        for (v, t) in acc_vars.iter().zip(init_tys) {
            if !t.is_linear() {
                continue;
            }
            let bad = match t {
                // Un `theta_while` es secuencial: puede llevar `st<world>` y hacer E/S o
                // `foreign.call` en orden (spec/io.md).
                TypeExpr::StateToken(r) if r == "world" && what == "theta_while" && !parallel => None,
                TypeExpr::StateToken(r) if r == "world" => Some("`st<world>`"),
                TypeExpr::StateToken(_) if parallel => {
                    Some("a state token in a segmented loop (its segments may run in parallel)")
                }
                TypeExpr::StateToken(_) => None,
                _ => Some("an effect token"),
            };
            if let Some(bad) = bad {
                self.emit(
                    "E401",
                    Severity::Error,
                    Some(nid.0),
                    span,
                    format!("A `{what}` accumulator cannot be {bad}."),
                    "Carry only `st<R>` of a region of the function, in a loop without `segment`.",
                );
            }
            tok_vars.push(v.clone());
        }
        tok_vars
    }

    /// `E202` por cada token acumulador que el cuerpo ni usa ni devuelve.
    fn unused_token_accs(&mut self, nid: NodeId, span: Span, what: &str, tok_vars: &[String], left: &Linear) {
        for v in tok_vars.iter().filter(|v| left.contains(*v)) {
            self.emit(
                "E202",
                Severity::Error,
                Some(nid.0),
                span,
                format!("State token `{v}` of `{what}` is neither used nor yielded."),
                "Pass it to `load`/`store` and yield the new token, or yield it as is.",
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_yield_list(
        &mut self,
        nid: NodeId,
        span: Span,
        body: RegionId,
        what: &str,
        names: &[String],
        tys: &[TypeExpr],
        expect: &[TypeExpr],
    ) {
        let id = Some(nid.0);
        let span = self.yield_at(body, span);
        let shape = format!("`yield ({})`.", names.iter().map(|n| format!("{n} = ...")).collect::<Vec<_>>().join(", "));
        if tys.len() != expect.len() {
            self.type_error(
                id,
                span,
                format!("`{what}` body yields {} value(s), expected {}.", tys.len(), expect.len()),
                shape,
            );
            return;
        }
        if let Terminator::Yield(items) = &self.module.region(body).term {
            let given: Vec<Option<String>> = items.iter().map(|(n, _)| n.clone()).collect();
            for (k, n) in given.iter().enumerate() {
                if let Some(n) = n
                    && n != &names[k]
                {
                    self.type_error(
                        id,
                        span,
                        format!("`{what}` yield position {} is named `{n}`, expected `{}`.", k + 1, names[k]),
                        shape.clone(),
                    );
                }
            }
        }
        for (k, (t, e)) in tys.iter().zip(expect).enumerate() {
            self.expect_flow(t, e, false, id, span, &format!("`{}` of `{what}`", names[k]));
        }
    }

    /// `W203`: sin nombres, un `yield` de `theta_seq` con lo escrito y un acumulador del mismo
    /// tipo cambiados de sitio también verifica.
    fn note_positional_yield(&mut self, nid: NodeId, span: Span, body: RegionId, out: &TypeExpr, accs: &[TypeExpr], names: &[String]) {
        let Terminator::Yield(items) = &self.module.region(body).term else { return };
        if items.iter().any(|(n, _)| n.is_some()) || !accs.iter().any(|a| same_repr(a, out)) {
            return;
        }
        let next = match names {
            [_] => "next_acc = ...".to_string(),
            _ => names.iter().map(|n| format!("next_{} = ...", n.trim_start_matches('%'))).collect::<Vec<_>>().join(", "),
        };
        self.positional_yields.push(Diagnostic {
            code: "W203",
            severity: Severity::Warning,
            module: self.mod_name.clone(),
            function: self.fn_name.clone(),
            node_id: Some(nid.0),
            span,
            message: "This `theta_seq` yields the written value and an accumulator of the same type without names, so swapping them would go unnoticed.".into(),
            expected: format!("`yield (write_out = ..., {next})`."),
            related: Vec::new(),
            merged: 0,
            file: None,
        });
    }

    /// `yield (write_out = w, accum|next_acc = a)` de un bucle con acumulador.
    #[allow(clippy::too_many_arguments)]
    fn check_loop_yield(
        &mut self,
        nid: NodeId,
        span: Span,
        body: RegionId,
        what: &str,
        names: [&str; 2],
        tys: &[TypeExpr],
        out_elem: &TypeExpr,
        acc_ty: &TypeExpr,
    ) {
        let id = Some(nid.0);
        let span = self.yield_at(body, span);
        if tys.len() != 2 {
            self.type_error(
                id,
                span,
                format!("`{what}` body yields {} value(s), expected 2.", tys.len()),
                format!("`yield ({} = ..., {} = ...)`.", names[0], names[1]),
            );
            return;
        }
        if let Terminator::Yield(items) = &self.module.region(body).term {
            let given: Vec<Option<String>> = items.iter().map(|(n, _)| n.clone()).collect();
            for (k, n) in given.iter().enumerate() {
                if let Some(n) = n
                    && n != names[k]
                {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "`{what}` yield position {} is named `{n}`, expected `{}`.",
                            k + 1,
                            names[k]
                        ),
                        format!("`yield ({} = ..., {} = ...)`.", names[0], names[1]),
                    );
                }
            }
        }
        self.expect_flow(
            &tys[0],
            out_elem,
            false,
            id,
            span,
            &format!("`{}` of `{what}`", names[0]),
        );
        self.expect_flow(
            &tys[1],
            acc_ty,
            true,
            id,
            span,
            &format!("`{}` of `{what}`", names[1]),
        );
    }

    fn check_reduce_op(&mut self, id: Option<u32>, span: Span, op: ReduceOp, acc_ty: &TypeExpr) {
        let ok = match op {
            ReduceOp::Add | ReduceOp::Mul | ReduceOp::Min | ReduceOp::Max => {
                matches!(acc_ty, TypeExpr::Int { .. } | TypeExpr::Float { .. })
            }
            ReduceOp::BitAnd | ReduceOp::BitOr | ReduceOp::BitXor => {
                matches!(acc_ty, TypeExpr::Int { .. } | TypeExpr::Bool)
            }
        };
        if !ok {
            self.type_error(
                id,
                span,
                format!("Reduction `{op:?}` is not defined on `{}`.", ty_str(acc_ty)),
                "Arithmetic reductions need a numeric accumulator; bitwise ones an integer or `bool`.",
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_memory_access(
        &mut self,
        id: Option<u32>,
        span: Span,
        what: &str,
        region: &str,
        slice: &Expr,
        index: &Expr,
        state: &Expr,
        write: bool,
        env: &Env,
        lin: &mut Linear,
    ) -> TypeExpr {
        let sty = self.type_of(slice, env, lin, id, span, true, None);
        let elem = match &sty {
            TypeExpr::Slice {
                region: r,
                cap,
                elem,
            } => {
                if r != region {
                    self.type_error(
                        id,
                        span,
                        format!("`{what}<{region}>` on a slice of region `{r}`."),
                        "Use the slice's region.",
                    );
                }
                if write && !matches!(cap, CapMode::Mut | CapMode::Own) {
                    self.type_error(
                        id,
                        span,
                        format!("`store` through a slice with capability `{cap:?}`."),
                        "Store only through `mut` or `own` slices.",
                    );
                }
                (**elem).clone()
            }
            t if is_error(t) => error_ty(),
            t => {
                self.type_error(
                    id,
                    span,
                    format!("`{what}` on `{}`, which is not a slice.", ty_str(t)),
                    "Pass a slice.",
                );
                error_ty()
            }
        };
        let ity = self.type_of(index, env, lin, id, span, true, Some(&int_ty()));
        if !is_error(&ity) && !is_int(&ity) {
            self.type_error(
                id,
                span,
                format!(
                    "`{what}` index has type `{}`, expected an integer.",
                    ty_str(&ity)
                ),
                "Index with an integer value.",
            );
        }
        self.check_index_width(&ity, id, span);
        let tty = self.type_of(state, env, lin, id, span, true, None);
        self.expect_flow(
            &tty,
            &TypeExpr::StateToken(region.to_string()),
            true,
            id,
            span,
            &format!("State token of `{what}`"),
        );
        elem
    }

    /// Como [`Self::check_memory_access`] para `atomic.*`: el slice tiene capacidad
    /// `atomic(...)` (todos sus accesos son atómicos).
    #[allow(clippy::too_many_arguments)]
    fn check_atomic_access(
        &mut self,
        id: Option<u32>,
        span: Span,
        what: &str,
        region: &str,
        slice: &Expr,
        index: &Expr,
        state: &Expr,
        env: &Env,
        lin: &mut Linear,
    ) -> TypeExpr {
        if let Expr::Var(n) = slice
            && let Some(TypeExpr::Slice { cap, .. }) = env.get(n)
            && !matches!(cap, CapMode::Atomic(_))
        {
            self.type_error(
                id,
                span,
                format!("`{what}` through a slice with capability `{cap:?}`."),
                "Atomic operations need a slice with capability `atomic(...)`.",
            );
        }
        let elem = self.check_memory_access(id, span, what, region, slice, index, state, false, env, lin);
        if !is_error(&elem) && !is_atomic_elem(&elem) {
            self.type_error(
                id,
                span,
                format!("`{what}` on `{}`.", ty_str(&elem)),
                "Atomic operations work on integers of 8 to 64 bits.",
            );
        }
        elem
    }

    // -- Contratos -------------------------------------------------------------

    fn check_contract_tag(
        &mut self,
        nid: NodeId,
        span: Span,
        tag: EpistemicTag,
        pred: &PredExpr,
        cert: Option<&str>,
        env: &Env,
    ) {
        let id = Some(nid.0);
        match tag {
            EpistemicTag::Proven => {
                if let Err(why) = certificates::predicate(cert, pred, env) {
                    self.emit(
                        "E503",
                        Severity::Error,
                        id,
                        span,
                        format!("Unverified `contract<proven>`: {why}."),
                        "Emit `contract<claim>` (for verifier promotion/demotion) or `contract<guarded>`.",
                    );
                }
            }
            EpistemicTag::Claim => {
                // Intento de prueba estática trivial desde `Delta`; si no, rebaja a `guarded` (W104).
                let statically_proven = matches!(
                    pred,
                    PredExpr::Bool(BoolExpr::Cmp {
                        left: Expr::Lit(Literal::Bool(true), _),
                        op: CmpOp::Eq,
                        right: Expr::Lit(Literal::Bool(true), _)
                    })
                );
                if statically_proven {
                    if let NodeKind::Contract {
                        tag: t, cert: c, ..
                    } = &mut self.module.node_mut(nid).kind
                    {
                        *t = EpistemicTag::Proven;
                        *c = Some(certificates::TRIVIAL.to_string());
                    }
                    self.emit(
                        "I101",
                        Severity::Info,
                        id,
                        span,
                        "`contract<claim>` statically proven; promoted to `proven`.",
                        "No runtime guard needed.",
                    );
                } else {
                    if let NodeKind::Contract { tag: t, .. } = &mut self.module.node_mut(nid).kind {
                        *t = EpistemicTag::Guarded;
                    }
                    self.emit(
                        "W104",
                        Severity::Warning,
                        id,
                        span,
                        "`contract<claim>` could not be proven statically; lowered to `guarded` with runtime check + fallback.",
                        "Keep runtime guard or hoist check to caller.",
                    );
                }
            }
            EpistemicTag::Guarded => {}
        }
    }

    /// Ámbito y tipos (INV-2/INV-3) y pureza (EPI-PURE, `E501`) del predicado.
    fn check_pred(
        &mut self,
        id: Option<u32>,
        span: Span,
        pred: &PredExpr,
        env: &Env,
        lin: &Linear,
    ) {
        let mut pred_env = env.clone();
        let body = match pred {
            PredExpr::ForAll {
                var,
                start,
                end,
                body,
            } => {
                for bound in [start, end] {
                    let mut l = lin.clone();
                    let t = self.type_of(bound, env, &mut l, id, span, false, Some(&int_ty()));
                    if !is_error(&t) && !is_int(&t) {
                        self.type_error(
                            id,
                            span,
                            format!(
                                "`forall` bound has type `{}`, expected an integer.",
                                ty_str(&t)
                            ),
                            "Quantify over an integer range.",
                        );
                    }
                }
                pred_env.insert(var.clone(), TypeExpr::u64_wrap());
                body.as_ref()
            }
            PredExpr::Bool(b) => b,
        };
        self.in_pred = true;
        self.check_bool(id, span, body, &pred_env, lin);
        self.in_pred = false;

        // EPI-PURE: el predicado no consume tokens ni lee regiones mutables.
        let mut exprs = Vec::new();
        for_each_expr_in_pred(pred, &mut |e| exprs.push(e.clone()));
        let mut reported: HashSet<String> = HashSet::new();
        for e in &exprs {
            self.check_pred_reads(id, span, e, &pred_env, &mut reported);
        }
    }

    /// Regla `select` de `alt`: índices de rama válidos y condiciones que solo comparan
    /// tamaños, parámetros enteros y constantes (`E506`), con los tipos de siempre.
    fn check_alt_select(
        &mut self,
        id: Option<u32>,
        span: Span,
        sel: &AltSelect,
        n_branches: usize,
        env: &Env,
        lin: &Linear,
    ) {
        let indices = sel.arms.iter().map(|(_, i)| *i).chain([sel.default]);
        for i in indices {
            if i >= n_branches {
                self.emit(
                    "E506",
                    Severity::Error,
                    id,
                    span,
                    format!("`select` of `alt` picks branch {i}, but `alt` has {n_branches} branches."),
                    "Branches are numbered from 0 in the order they are written.",
                );
            }
        }
        for (cond, _) in &sel.arms {
            let mut bad = Vec::new();
            alt_select_operands(cond, &mut |e| match e {
                Some(Expr::Var(v)) if self.size_values.contains(v) => {}
                Some(Expr::Lit(Literal::UInt(_), t))
                    if t.as_ref().is_none_or(|t| matches!(t, TypeExpr::Int { .. })) => {}
                Some(e) => bad.push(osir_core::printer::fmt_expr(e)),
                None => bad.push("a primitive test".to_string()),
            });
            if bad.is_empty() {
                self.check_bool(id, span, cond, env, lin);
            }
            for b in bad {
                self.emit(
                    "E506",
                    Severity::Error,
                    id,
                    span,
                    format!(
                        "`select` of `alt` reads `{b}`: a rule may only compare sizes (`slice.len`), integer parameters, integer constants and integer arithmetic on them."
                    ),
                    "To choose by the data, use `gamma`.",
                );
            }
        }
    }

    /// Condición de una rama de `variant` (`E510`): lee consultas `env.*`, constantes
    /// enteras y, con `select = per_call`, tamaños y parámetros enteros. Nada de memoria,
    /// tokens ni tests primitivos: así no puede atrapar ni tener efectos.
    fn check_variant_cond(&mut self, id: Option<u32>, span: Span, cond: &BoolExpr, once: bool, env: &Env, lin: &Linear) {
        let mut bad = Vec::new();
        let env_bound = env.contains_key("env");
        alt_select_operands(cond, &mut |e| match e {
            Some(e) if osir_core::env_query(e).is_some() => {
                if env_bound {
                    bad.push(("`env` is a value of this function here, not the machine".to_string(), String::new()));
                }
            }
            Some(Expr::Field(b, q)) if matches!(b.as_ref(), Expr::Var(v) if v == "env") && !env_bound => bad.push((
                format!("unknown machine query `env.{q}`"),
                format!("Known queries: {}.", osir_core::ENV_QUERIES.map(|q| format!("env.{q}")).join(", ")),
            )),
            Some(Expr::Var(v)) if self.size_values.contains(v) => {
                if once {
                    bad.push((
                        format!("`{v}` changes from call to call, but `select = once` chooses only in the first call"),
                        "Use `select = per_call`, or compare only `env.*` and constants.".into(),
                    ));
                }
            }
            Some(Expr::Lit(Literal::UInt(_), t)) if t.as_ref().is_none_or(|t| matches!(t, TypeExpr::Int { .. })) => {}
            Some(e) => bad.push((
                format!("`{}` is not a machine query, size, integer parameter or integer constant", osir_core::printer::fmt_expr(e)),
                String::new(),
            )),
            None => bad.push(("a primitive test".into(), String::new())),
        });
        if bad.is_empty() {
            // Cada consulta es un `u64<wrap>`: se comprueban los tipos con una constante así.
            let typed = map_bool_exprs(cond, &|e| {
                if osir_core::env_query(e).is_some() {
                    Expr::Lit(Literal::UInt(0), Some(TypeExpr::Int { signed: false, width: IntWidth::W64, sem: IntSem::Wrap }))
                } else {
                    e.clone()
                }
            });
            self.check_bool(id, span, &typed, env, lin);
        }
        // Un aviso por condición: el primer operando que no vale.
        if let Some((what, help)) = bad.into_iter().next() {
            self.emit(
                "E510",
                Severity::Error,
                id,
                span,
                format!("Condition of `variant` reads {what}."),
                if help.is_empty() {
                    "Conditions of `variant` compare `env.*` queries, integer constants and, with `select = per_call`, sizes and integer parameters.".to_string()
                } else {
                    help
                },
            );
        }
    }

    fn check_pred_reads(
        &mut self,
        id: Option<u32>,
        span: Span,
        e: &Expr,
        env: &Env,
        reported: &mut HashSet<String>,
    ) {
        match e {
            Expr::Var(v) => {
                if env.get(v).is_some_and(TypeExpr::is_linear) && reported.insert(v.clone()) {
                    self.emit(
                        "E501",
                        Severity::Error,
                        id,
                        span,
                        format!("Contract predicate uses linear token `{v}`."),
                        "Predicates are pure: they cannot consume state or effect tokens.",
                    );
                }
            }
            Expr::Lit(..) => {}
            Expr::Index(base, idx) => {
                if let Expr::Var(v) = base.as_ref()
                    && let Some(TypeExpr::Slice { cap, .. }) = env.get(v)
                    && !matches!(cap, CapMode::Shr | CapMode::Own)
                    && reported.insert(v.clone())
                {
                    self.emit(
                        "E501",
                        Severity::Error,
                        id,
                        span,
                        format!(
                            "Contract predicate reads `{v}`, a slice with capability `{cap:?}`."
                        ),
                        "Predicates may only read `shr`/`own` regions.",
                    );
                }
                self.check_pred_reads(id, span, base, env, reported);
                self.check_pred_reads(id, span, idx, env, reported);
            }
            Expr::Field(base, _) => self.check_pred_reads(id, span, base, env, reported),
        }
    }

    fn check_bool(&mut self, id: Option<u32>, span: Span, b: &BoolExpr, env: &Env, lin: &Linear) {
        match b {
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
                self.check_bool(id, span, l, env, lin);
                self.check_bool(id, span, r, env, lin);
            }
            BoolExpr::Not(x) => self.check_bool(id, span, x, env, lin),
            BoolExpr::Cmp { left, right, .. } => {
                let mut l = lin.clone();
                let mut lt = self.type_of(left, env, &mut l, id, span, false, None);
                let rt = self.type_of(right, env, &mut l, id, span, false, Some(&lt));
                if let Some(lit) = untyped_lit(left)
                    && untyped_lit(right).is_none()
                    && literal_fits(lit, &rt)
                {
                    lt = rt.clone();
                }
                if !is_error(&lt) && !is_scalar(&lt) {
                    self.type_error(
                        id,
                        span,
                        format!(
                            "Comparison operand has type `{}`, expected a scalar.",
                            ty_str(&lt)
                        ),
                        "Compare numbers or booleans.",
                    );
                } else {
                    self.expect_flow(&rt, &lt, false, id, span, "Comparison operands differ");
                }
            }
            BoolExpr::Prim { name, args } => {
                if self.module.find_foreign(name).is_some()
                    || self.module.find_function(name).is_some()
                {
                    self.emit(
                        "E501",
                        Severity::Error,
                        id,
                        span,
                        format!("Contract predicate calls function `{name}`."),
                        "Predicates may only use pure primitive tests (e.g. `f64.is_finite`).",
                    );
                    return;
                }
                let scalar = name
                    .split_once('.')
                    .and_then(|(p, op)| prefix_scalar(p).map(|s| (s, op)))
                    .filter(|(s, op)| classify_op(s, op) == Some((1, OpClass::Test)))
                    .map(|(s, _)| s);
                let Some(scalar) = scalar else {
                    self.emit(
                        "E105",
                        Severity::Error,
                        id,
                        span,
                        format!("Unknown predicate primitive `{name}`."),
                        "Use a primitive test such as `f64.is_finite`, `f32.is_nan` or `f64.is_inf`.",
                    );
                    return;
                };
                if args.len() != 1 {
                    self.type_error(
                        id,
                        span,
                        format!("`{name}` takes 1 operand, got {}.", args.len()),
                        "Pass one operand.",
                    );
                }
                for a in args {
                    let mut l = lin.clone();
                    let t = self.type_of(a, env, &mut l, id, span, false, Some(&scalar));
                    self.expect_flow(
                        &t,
                        &scalar,
                        false,
                        id,
                        span,
                        &format!("Operand of `{name}`"),
                    );
                }
            }
        }
    }
}

/// Subregiones de cada `region.split` dentro de `rid` (a cualquier profundidad), con su
/// región madre, y cuáles son la primera parte. Un nombre que en dos ramas sale de regiones
/// distintas se queda sin madre: de él no se puede suponer nada.
fn split_parents(m: &Module, rid: RegionId) -> (HashMap<String, String>, HashSet<String>) {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut clash = HashSet::new();
    let mut add = |child: &String, parent: &String| {
        if out.insert(child.clone(), parent.clone()).is_some_and(|old| old != *parent) {
            clash.insert(child.clone());
        }
    };
    let mut lefts = HashSet::new();
    let mut stack = vec![rid];
    while let Some(r) = stack.pop() {
        for &nid in &m.region(r).nodes {
            let kind = &m.node(nid).kind;
            if let NodeKind::RegionSplit { region, left, right, .. } = kind {
                add(left, region);
                add(right, region);
                lefts.insert(left.clone());
            }
            if let NodeKind::RegionView { region, view, .. } = kind {
                add(view, region);
            }
            if let NodeKind::ParBlocks { outs, .. } = kind {
                outs.iter().for_each(|o| add(&o.block, &o.region));
            }
            stack.extend(child_regions(kind));
        }
    }
    out.retain(|child, _| !clash.contains(child));
    (out, lefts)
}

/// Operandos de las comparaciones de una condición de `select` (`None` por cada test
/// primitivo, que la regla no admite).
/// `b` con cada operando de comparación cambiado por `f(operando)`.
fn map_bool_exprs(b: &BoolExpr, f: &dyn Fn(&Expr) -> Expr) -> BoolExpr {
    match b {
        BoolExpr::And(l, r) => BoolExpr::And(Box::new(map_bool_exprs(l, f)), Box::new(map_bool_exprs(r, f))),
        BoolExpr::Or(l, r) => BoolExpr::Or(Box::new(map_bool_exprs(l, f)), Box::new(map_bool_exprs(r, f))),
        BoolExpr::Not(x) => BoolExpr::Not(Box::new(map_bool_exprs(x, f))),
        BoolExpr::Cmp { left, op, right } => BoolExpr::Cmp { left: f(left), op: *op, right: f(right) },
        BoolExpr::Prim { name, args } => BoolExpr::Prim { name: name.clone(), args: args.clone() },
    }
}

/// El primer nodo de un cuerpo de `par_blocks` que no puede ir ahí, y su nombre.
fn foreign_to_blocks(m: &Module, body: RegionId) -> Option<(NodeId, &'static str)> {
    m.region(body).nodes.iter().find_map(|&n| {
        let kind = &m.node(n).kind;
        let what = match kind {
            NodeKind::Const { .. }
            | NodeKind::PrimOp { .. }
            | NodeKind::FieldGet { .. }
            | NodeKind::SliceLen { .. }
            | NodeKind::SliceSub { .. }
            | NodeKind::Cast { .. }
            | NodeKind::Load { .. }
            | NodeKind::Store { .. }
            | NodeKind::Gamma { .. }
            | NodeKind::ThetaWhile { .. }
            | NodeKind::Fold { .. }
            | NodeKind::ParFor { .. } => return child_regions(kind).into_iter().find_map(|r| foreign_to_blocks(m, r)),
            // Una función de escalares, como en los demás bucles paralelos.
            NodeKind::Call { region_args, .. } if region_args.is_empty() => return None,
            NodeKind::Call { .. } => "call with regions",
            NodeKind::RegionAlloc { .. } => "region.alloc",
            NodeKind::RegionSplit { .. } => "region.split",
            NodeKind::Io { .. } => "io",
            NodeKind::ForeignCall { .. } => "foreign.call",
            NodeKind::AtomicRmw { .. } | NodeKind::AtomicCas { .. } => "atomic",
            NodeKind::Contract { .. } => "contract",
            NodeKind::Alt { .. } => "alt",
            NodeKind::Variant { .. } => "variant",
            NodeKind::ThetaSeq { .. } => "theta_seq",
            NodeKind::ParMap { .. } | NodeKind::ParCompact { .. } | NodeKind::ParMapReduce { .. } | NodeKind::ParBlocks { .. } => {
                "another parallel loop"
            }
            _ => "region operation",
        };
        Some((n, what))
    })
}

/// En la misma visita que detecta E509, averiguar si hacen falta los
/// análisis de tamaños (E506/E510) y de usos de errores de E/S (E601).
#[derive(Default)]
struct FunctionChecks {
    variants_in_loops: HashSet<u32>,
    needs_sizes: bool,
    has_io: bool,
}

impl FunctionChecks {
    fn scan(&mut self, m: &Module, r: RegionId, in_loop: bool) {
        for &nid in &m.region(r).nodes {
            let k = &m.node(nid).kind;
            match k {
                NodeKind::Variant { .. } => {
                    self.needs_sizes = true;
                    if in_loop {
                        self.variants_in_loops.insert(nid.0);
                    }
                }
                NodeKind::Alt { select: Some(_), .. } => self.needs_sizes = true,
                NodeKind::Io { .. } => self.has_io = true,
                _ => {}
            }
            let is_loop = matches!(
                k,
                NodeKind::ParMap { .. }
                    | NodeKind::ParFor { .. }
                    | NodeKind::ParBlocks { .. }
                    | NodeKind::ParMapReduce { .. }
                    | NodeKind::ParCompact { .. }
                    | NodeKind::Fold { .. }
                    | NodeKind::ThetaSeq { .. }
                    | NodeKind::ThetaWhile { .. }
            );
            for c in osir_core::facts::child_regions(k) {
                self.scan(m, c, in_loop || is_loop);
            }
        }
    }
}

fn alt_select_operands(b: &BoolExpr, f: &mut dyn FnMut(Option<&Expr>)) {
    match b {
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
            alt_select_operands(l, f);
            alt_select_operands(r, f);
        }
        BoolExpr::Not(x) => alt_select_operands(x, f),
        BoolExpr::Cmp { left, right, .. } => {
            f(Some(left));
            f(Some(right));
        }
        BoolExpr::Prim { .. } => f(None),
    }
}

/// Valores de la función que son tamaños: parámetros enteros, `slice.len`, constantes
/// enteras y cuentas enteras (`cast`, aritmética) de otros tamaños. Ninguno sale de
/// leer memoria. Un nombre ligado más de una vez cuenta solo si todas sus definiciones
/// lo son.
fn size_values<'a>(m: &'a Module, f: &FnDecl) -> HashSet<String> {
    let mut sizes: HashSet<String> = f
        .params
        .iter()
        .filter(|(_, t)| matches!(t, TypeExpr::Int { .. }))
        .map(|(n, _)| n.clone())
        .collect();
    // `None`: el nombre lo liga un bucle o un `forall` (índice, elemento, acumulador).
    let mut defs: HashMap<String, Vec<Option<&NodeKind>>> = HashMap::new();
    let mut stack = vec![f.body];
    while let Some(r) = stack.pop() {
        for &nid in &m.region(r).nodes {
            let node = m.node(nid);
            for b in &node.bindings {
                defs.entry(b.clone()).or_default().push(Some(&node.kind));
            }
            for b in node_binders(&node.kind) {
                defs.entry(b).or_default().push(None);
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    let int_prefix = |name: &str| {
        name.split_once('.').is_some_and(|(ty, op)| {
            matches!(ty, "i8" | "i16" | "i32" | "i64" | "i128" | "u8" | "u16" | "u32" | "u64" | "u128")
                && !matches!(op, "lt" | "le" | "gt" | "ge" | "eq" | "ne")
        })
    };
    // Punto fijo por dependencias. Se cuenta cada aparición, incluso en x+x.
    // Solo se da de alta un nombre si TODAS sus definiciones son admisibles.
    // Un ciclo o una lectura de memoria nunca desbloquean a sus consumidores.
    let mut users: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut pending = HashMap::new();
    let mut ready = Vec::new();
    let mut deps = Vec::new();
    for (name, kinds) in &defs {
        if sizes.contains(name) {
            continue;
        }
        deps.clear();
        let mut operand = |e: &'a Expr| match e {
            Expr::Var(v) => {
                if !sizes.contains(v) {
                    deps.push(v.as_str());
                }
                true
            }
            Expr::Lit(Literal::UInt(_), t) => t.as_ref().is_none_or(|t| matches!(t, TypeExpr::Int { .. })),
            _ => false,
        };
        let all = kinds.iter().all(|k| match k {
            Some(NodeKind::SliceLen { .. }) => true,
            Some(NodeKind::Const { ty, .. }) => matches!(ty, TypeExpr::Int { .. }),
            Some(NodeKind::PrimOp { name, args, .. }) => int_prefix(name) && args.iter().all(&mut operand),
            Some(NodeKind::Cast { target_ty, value }) => matches!(target_ty, TypeExpr::Int { .. }) && operand(value),
            _ => false,
        });
        if !all {
            continue;
        }
        if deps.is_empty() {
            ready.push(name.as_str());
        } else {
            pending.insert(name.as_str(), deps.len());
            for &dep in &deps {
                users.entry(dep).or_default().push(name);
            }
        }
    }
    while let Some(name) = ready.pop() {
        sizes.insert(name.to_string());
        if let Some(next) = users.remove(name) {
            for user in next {
                let count = pending.get_mut(user).unwrap();
                *count -= 1;
                if *count == 0 {
                    ready.push(user);
                }
            }
        }
    }
    sizes
}

/// Regiones que crea un `region.alloc` dentro de `rid` (a cualquier profundidad). Con
/// `frozen`, las que crea un `region.freeze`.
fn local_alloc_regions(m: &Module, rid: RegionId, frozen: bool) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut views = Vec::new();
    let mut stack = vec![rid];
    while let Some(r) = stack.pop() {
        for &nid in &m.region(r).nodes {
            let kind = &m.node(nid).kind;
            match kind {
                // Una vista de solo lectura lo es tanto como lo que mira.
                NodeKind::RegionView { region, view, .. } if frozen => views.push((region.clone(), view.clone())),
                NodeKind::RegionAlloc { region, .. } if !frozen => {
                    out.insert(region.clone());
                }
                NodeKind::Io { op: IoOp::MapOut, regions, .. } if !frozen => {
                    out.extend(regions.iter().cloned());
                }
                NodeKind::RegionBytes { region, .. } | NodeKind::RegionFreeze { frozen: region, .. } if frozen => {
                    out.insert(region.clone());
                }
                NodeKind::Io { op: IoOp::Map, regions, .. } if frozen => {
                    out.extend(regions.iter().cloned());
                }
                _ => {}
            }
            stack.extend(child_regions(kind));
        }
    }
    while let Some(k) = views.iter().position(|(r, v)| out.contains(r) && !out.contains(v)) {
        out.insert(views.swap_remove(k).1);
    }
    out
}

/// Regiones que la función puede escribir. Ceder a `world` una región congelada no la
/// escribe: es de solo lectura y el código externo solo puede leerla.
fn collect_written_regions(m: &Module, rid: RegionId, frozen: &HashSet<String>, slices: &HashMap<String, String>, out: &mut Vec<String>) {
    for &nid in &m.region(rid).nodes {
        written_by_node(m, nid, frozen, slices, out);
        for sub in child_regions(&m.node(nid).kind) {
            collect_written_regions(m, sub, frozen, slices, out);
        }
    }
}

/// Las regiones que escribe un nodo, sin contar lo que lleva dentro.
fn written_by_node(m: &Module, nid: NodeId, frozen: &HashSet<String>, slices: &HashMap<String, String>, out: &mut Vec<String>) {
    let add = |r: &String, out: &mut Vec<String>| {
        if !out.contains(r) {
            out.push(r.clone());
        }
    };
    let kind = &m.node(nid).kind;
    match kind {
        NodeKind::ParMap { out_region, .. }
        | NodeKind::ParCompact { out_region, .. }
        | NodeKind::ParMapReduce { out_region, .. }
        | NodeKind::ThetaSeq { out_region, .. }
        | NodeKind::ParFor { out_region, .. } => add(out_region, out),
        NodeKind::ParBlocks { outs, .. } => outs.iter().for_each(|o| add(&o.region, out)),
        NodeKind::Store { region, .. }
        | NodeKind::AtomicRmw { region, .. }
        | NodeKind::AtomicCas { region, .. } => add(region, out),
        NodeKind::Call { callee, region_args, .. } => {
            // Sin el token `st<P>` de una región la función llamada no puede escribirla.
            let callee = m.find_function(callee);
            for (i, r) in region_args.iter().enumerate() {
                let writes = callee.is_none_or(|f| {
                    f.region_params.get(i).is_none_or(|p| {
                        f.params.iter().any(|(_, t)| matches!(t, TypeExpr::StateToken(s) if s == p))
                    })
                });
                if writes {
                    add(r, out);
                }
            }
        }
        NodeKind::ForeignCall { region_args, .. } => region_args.iter().chain([&"world".to_string()]).for_each(|r| add(r, out)),
        // Las funciones de `io.stream` escriben lo que les llega con su token.
        NodeKind::Io { op: IoOp::Stream, regions, args } => {
            let steps = regions.iter().zip(stream_roles(regions));
            for ((f, role), own) in steps.zip(osir_core::stream_args(m, regions, args).into_iter().flatten()) {
                let Some(f) = m.find_function(f) else { continue };
                for ((_, t), a) in f.params[role.sides(stream_split(regions)).len()..].iter().zip(own) {
                    if let (TypeExpr::Slice { region: p, .. }, Expr::Var(b)) = (t, a)
                        && f.params.iter().any(|(_, t)| matches!(t, TypeExpr::StateToken(s) if s == p))
                        && let Some(r) = slices.get(b)
                    {
                        add(r, out);
                    }
                }
            }
        }
        // `io.read` y las demás que llenan un búfer escriben su región.
        NodeKind::Io { op, args, .. } if op.writes_buffer() => {
            if let Some(Expr::Var(b)) = op.buffer().map(|i| &args[i])
                && let Some(r) = slices.get(b)
            {
                add(r, out);
            }
        }
        NodeKind::RegionEscape { from_region, .. } if !frozen.contains(from_region) => add(from_region, out),
        _ => {}
    }
}

fn verify_function(
    module: &mut Module,
    fn_idx: usize,
    layouts: &HashMap<String, LayoutMode>,
    diags: &mut Vec<Diagnostic>,
    positional_yields: &mut Vec<Diagnostic>,
    types: Option<&mut RegionTypes>,
) {
    let first = diags.len();
    let f = module.functions[fn_idx].clone();
    let facts = RegionFacts::from_where(&f.where_clauses);
    let mut env = HashMap::new();
    let mut linear_avail = HashSet::new();

    for (pname, pty) in &f.params {
        if pty.is_linear() {
            linear_avail.insert(pname.clone());
        }
        env.insert(pname.clone(), pty.clone());
    }

    for (pname, pty) in &f.params {
        if let TypeExpr::Slice { cap: CapMode::Atomic(_), elem, .. } = pty
            && !is_atomic_elem(elem)
        {
            diags.push(Diagnostic {
                code: "E104",
                severity: Severity::Error,
                module: module.name.clone(),
                function: f.name.clone(),
                node_id: None,
                span: f.span,
                message: format!("Parameter `{pname}`: an `atomic(...)` slice of `{}`.", ty_str(elem)),
                expected: "`atomic(...)` slices hold integers of 8 to 64 bits.".into(),
                related: Vec::new(),
                merged: 0,
                file: None,
            });
        }
    }

    // `compress(R, codec)`: códec conocido y slices `shr` de `u16` (los bits de un `bf16`).
    for wc in &f.where_clauses {
        let WhereClause::Compress { region, codec } = wc else {
            continue;
        };
        let mut bad = Vec::new();
        if osir_core::codec_parts(codec).is_none() {
            bad.push(format!("unknown codec `{codec}`"));
        }
        let in_region: Vec<_> = f
            .params
            .iter()
            .filter(|(_, t)| matches!(t, TypeExpr::Slice { region: r, .. } if r == region))
            .collect();
        if in_region.is_empty() {
            bad.push(format!("no slice parameter lives in region `{region}`"));
        }
        for (pname, pty) in in_region {
            if let TypeExpr::Slice { cap, elem, .. } = pty
                && (*cap != CapMode::Shr
                    || !matches!(**elem, TypeExpr::Int { signed: false, width: IntWidth::W16, .. }))
            {
                bad.push(format!("`{pname}` is `{}`", ty_str(pty)));
            }
        }
        for msg in bad {
            diags.push(Diagnostic {
                code: "E104",
                severity: Severity::Error,
                module: module.name.clone(),
                function: f.name.clone(),
                node_id: None,
                span: f.span,
                message: format!("`compress({region}, {codec})`: {msg}."),
                expected: "`compress(R, float_exp3)` over `shr` slices of `u16` (bf16 bits).".into(),
                related: Vec::new(),
                merged: 0,
                file: None,
            });
        }
    }

    let mut known_regions: Vec<String> = f.region_params.clone();
    known_regions.push("world".to_string());
    for (_, pty) in &f.params {
        match pty {
            TypeExpr::Slice { region, .. } | TypeExpr::StateToken(region)
                if !known_regions.contains(region) =>
            {
                known_regions.push(region.clone());
            }
            _ => {}
        }
    }

    // A name from outside the signature must never supply a premise for a call.
    let slice = |n: &String| matches!(env.get(n), Some(TypeExpr::Slice { .. }));
    for wc in &f.where_clauses {
        let valid = match wc {
            WhereClause::Index { index, slice: x } => slice(x) &&
                matches!(env.get(index), Some(TypeExpr::Int { signed: false, width: IntWidth::W64, .. })),
            WhereClause::Nonzero(n) => matches!(env.get(n), Some(TypeExpr::Int { .. })),
            WhereClause::LenCmp { left, right, .. } => {
                slice(left) && !matches!(right, LenExpr::LenOf(r) if !slice(r))
            }
            WhereClause::Subregion(a, b) | WhereClause::Disjoint(a, b) => {
                known_regions.contains(a) && known_regions.contains(b)
            }
            WhereClause::Compress { .. } => true,
        };
        if !valid {
            diags.push(Diagnostic {
                code: "E104",
                severity: Severity::Error,
                module: module.name.clone(),
                function: f.name.clone(),
                node_id: None,
                span: f.span,
                message: format!("Invalid where clause `{}`.", osir_core::printer::fmt_where(wc)),
                expected: "Use a u64 index, an integer for != 0, slices for lengths and declared regions for region relations.".into(),
                related: Vec::new(),
                merged: 0,
                file: None,
            });
        }
    }

    // Ninguna llamada puede cumplir condiciones que se contradicen (INV-5).
    if let Some(what) = facts.contradiction(&f.where_clauses) {
        diags.push(Diagnostic {
            code: "E210",
            severity: Severity::Error,
            module: module.name.clone(),
            function: f.name.clone(),
            node_id: None,
            span: f.span,
            message: format!("No call can satisfy the `where` clauses of `{}`: {what}.", f.name),
            expected: "Remove or fix the clause that contradicts the others.".into(),
            related: Vec::new(),
            merged: 0,
            file: None,
        });
    }

    let mod_name = module.name.clone();
    let mut v = FnVerifier {
        function_body: f.body,
        module,
        fn_name: f.name.clone(),
        mod_name,
        facts,
        known_regions,
        len_source: HashMap::new(),
        layouts,
        diags,
        positional_yields,
        written_regions: Vec::new(),
        out_read: None,
        local_regions: HashSet::new(),
        split_parent: HashMap::new(),
        split_left: HashSet::new(),
        size_values: HashSet::new(),
        variants_in_loops: HashSet::new(),
        in_pred: false,
        pending_of: HashMap::new(),
        view_of: HashMap::new(),
        lent: Vec::new(),
        in_blocks: false,
        in_place: None,
        region_params: f.region_params.clone(),
        params: f.params.iter().map(|(n, _)| n.clone()).collect(),
        said: Reported { first, ..Default::default() },
        types,
    };
    let mut written = Vec::new();
    let frozen = local_alloc_regions(v.module, f.body, true);
    let slices = osir_core::slice_regions(v.module, &f);
    collect_written_regions(v.module, f.body, &frozen, &slices, &mut written);
    v.written_regions = written;
    v.local_regions = local_alloc_regions(v.module, f.body, false);
    v.local_regions.extend(frozen.iter().cloned());
    (v.split_parent, v.split_left) = split_parents(v.module, f.body);
    let mut checks = FunctionChecks::default();
    checks.scan(v.module, f.body, false);
    if checks.needs_sizes {
        v.size_values = size_values(v.module, &f);
    }
    v.variants_in_loops = checks.variants_in_loops;

    let return_at = v.yield_at(f.body, f.span);
    let expected_rets: Vec<TypeExpr> = f.returns.iter().map(|(_, t)| t.clone()).collect();
    let ret_tys = v.verify_region(f.body, &mut env, &mut linear_avail, true, &expected_rets);
    if checks.has_io {
        v.check_io_errors_used(f.body);
    }

    // INV-4: ningún token recibido como parámetro puede quedar sin consumir/devolver
    // (los creados en el cuerpo ya se comprobaron al cerrar cada región).
    if !linear_avail.is_empty() {
        let mut leftover: Vec<_> = linear_avail.into_iter().collect();
        leftover.sort();
        for tok in leftover {
            v.emit(
                "E202",
                Severity::Error,
                None,
                f.span,
                format!("Linear token `{tok}` was dropped without being consumed or returned."),
                "Return the token in `return (...)` or consume it explicitly.",
            );
        }
    }

    // INV-3 en el `return`: aridad y tipo exacto (incluida la semántica numérica).
    if ret_tys.len() != expected_rets.len() {
        v.type_error(
            None,
            return_at,
            format!(
                "Function `{}` returns {} values, expected {}.",
                f.name,
                ret_tys.len(),
                expected_rets.len()
            ),
            "Match the declared return tuple.",
        );
    } else {
        for (k, (actual, expected)) in ret_tys.iter().zip(&expected_rets).enumerate() {
            v.expect_flow(
                actual,
                expected,
                true,
                None,
                return_at,
                &format!("Return value {} of `{}`", k + 1, f.name),
            );
        }
    }
    v.settle(&frozen, &slices);
}
