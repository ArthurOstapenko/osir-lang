//! `osirc advise` y los avisos de `build-lib` y `build-exe`: dónde aplica una estrategia y
//! qué operación específica la consigue.
//!
//! Tres niveles:
//! - **Aplicada**: lo que el backend de CPU ya hace en ese nodo. Sale de bajar la función de
//!   verdad ([`Strategy`]), no de un análisis aparte.
//! - **Aviso**: una reescritura que conserva el resultado, que el verificador acepta y que
//!   ganó en todos los tamaños medidos (`benchmarks/results/2026-12-22-advise.md`).
//! - **Nota**: además cambia el contrato (redondeo, ABI, garantías del llamador) o hay que
//!   medirla con la carga real.
//!
//! Ninguna regla mira nombres de funciones. Nada cambia el código que se genera.

use osir_core::facts::{child_regions, collect_bound_names, collect_expr_vars, count_var_uses, for_each_expr_in_kind};
use osir_core::printer::fmt_node;
use osir_core::*;
use osir_llvm::Strategy;
use osir_llvm::generic::GenericLlvmEmitter;
use osir_opt::optimize_module;
use osir_plan::{ChosenLayout, Kernel, ModulePlan, PlanOptions, plan_module, row_kernel};
use osir_verify::verify_module;
use std::collections::HashSet;
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Nivel {
    Aviso,
    Nota,
    Aplicada,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Consejo {
    pub codigo: &'static str,
    pub nivel: Nivel,
    pub funcion: String,
    pub span: Span,
    pub mensaje: String,
    /// La estrategia que se aplica o se aplicaría.
    pub estrategia: String,
    /// La operación recomendada, escrita como en el fuente.
    pub operacion: Option<String>,
    /// Lo que cambia o lo que hay que garantizar para usarla.
    pub requiere: Option<String>,
}

impl Consejo {
    pub fn texto(&self, fichero: &str) -> String {
        let nivel = match self.nivel {
            Nivel::Aviso => "aviso",
            Nivel::Nota => "nota",
            Nivel::Aplicada => "aplicada",
        };
        let mut out = format!(
            "{fichero}:{}:{}: {nivel} [{}] {}: {}\n    estrategia: {}\n",
            self.span.line, self.span.col, self.codigo, self.funcion, self.mensaje, self.estrategia
        );
        if let Some(op) = &self.operacion {
            let _ = writeln!(out, "    operación: {}", op.replace('\n', "\n      "));
        }
        if let Some(r) = &self.requiere {
            let _ = writeln!(out, "    requiere: {r}");
        }
        out
    }

    fn json(&self, modulo: &str) -> String {
        let s = |x: &str| {
            let mut o = String::from("\"");
            for c in x.chars() {
                match c {
                    '"' => o.push_str("\\\""),
                    '\\' => o.push_str("\\\\"),
                    '\n' => o.push_str("\\n"),
                    c if (c as u32) < 0x20 => {
                        let _ = write!(o, "\\u{:04x}", c as u32);
                    }
                    c => o.push(c),
                }
            }
            o + "\""
        };
        let opt = |x: &Option<String>| x.as_deref().map_or("null".into(), s);
        let nivel = match self.nivel {
            Nivel::Aviso => "warning",
            Nivel::Nota => "info",
            Nivel::Aplicada => "applied",
        };
        format!(
            "{{\"code\":\"{}\",\"severity\":\"{nivel}\",\"module\":{},\"function\":{},\"span\":{{\"line\":{},\"col\":{}}},\"message\":{},\"strategy\":{},\"operation\":{},\"requires\":{}}}",
            self.codigo,
            s(modulo),
            s(&self.funcion),
            self.span.line,
            self.span.col,
            s(&self.mensaje),
            s(&self.estrategia),
            opt(&self.operacion),
            opt(&self.requiere),
        )
    }
}

/// Salida de `osirc advise`.
pub fn informe(consejos: &[Consejo], modulo: &str, fichero: &str, json: bool) -> String {
    if json {
        let items: Vec<String> = consejos.iter().map(|c| c.json(modulo)).collect();
        return format!("[{}]\n", items.join(","));
    }
    let mut out: String = consejos.iter().map(|c| c.texto(fichero)).collect();
    let n = |x: Nivel| consejos.iter().filter(|c| c.nivel == x).count();
    let _ = writeln!(
        out,
        "avisos: {}, notas: {}, estrategias aplicadas: {}",
        n(Nivel::Aviso),
        n(Nivel::Nota),
        n(Nivel::Aplicada)
    );
    out
}

/// Los avisos de una compilación, para stderr. Vacío si no hay ninguno.
pub fn al_compilar(m: &Module, hilos: u32, fichero: &str) -> String {
    let avisos = Analisis::nuevo(m, PlanOptions::default().with_cpu_threads(hilos)).avisos();
    let mut out: String = avisos.iter().map(|c| c.texto(fichero)).collect();
    if !avisos.is_empty() {
        let _ = writeln!(out, "(osirc advise da también las notas y las estrategias aplicadas; --advice=off calla los avisos)");
    }
    out
}

/// Todos los consejos de un módulo ya verificado, por posición en el fuente.
pub fn analizar(m: &Module, opciones: PlanOptions, hilos_maquina: u32) -> Vec<Consejo> {
    analiza(m, opciones, hilos_maquina, None)
}

/// Los de una sola función de un módulo ya verificado, sin las notas que son de todo el módulo
/// (`A203`). Las demás funciones solo están para que esta se pueda compilar.
pub fn de_funcion(m: &Module, funcion: &str, hilos: u32, hilos_maquina: u32) -> Vec<Consejo> {
    analiza(m, PlanOptions::default().with_cpu_threads(hilos), hilos_maquina, Some(funcion))
}

fn analiza(m: &Module, opciones: PlanOptions, hilos_maquina: u32, solo: Option<&str>) -> Vec<Consejo> {
    let a = Analisis { solo, ..Analisis::nuevo(m, PlanOptions { target: opciones.target, ..PlanOptions::default().with_cpu_threads(opciones.cpu_threads) }) };
    let mut out = a.avisos();
    out.extend(a.notas(hilos_maquina));
    out.extend(a.aplicadas());
    for (name, policy) in &m.schedules {
        if let Some((span, message)) = &policy.strategy_report {
            out.push(Consejo {
                codigo: "A207", nivel: Nivel::Nota, funcion: name.clone(), span: *span,
                mensaje: message.clone(), estrategia: "búsqueda de grafos equivalentes".into(),
                operacion: None, requiere: None,
            });
        }
    }
    out.retain(|c| solo.is_none_or(|f| c.funcion == f));
    out.sort_by_key(|c| (c.span.line, c.span.col, c.nivel, c.codigo));
    out
}

type Estrategias = Vec<(Span, Strategy)>;

struct Analisis<'a> {
    m: &'a Module,
    hilos: u32,
    opciones: PlanOptions,
    /// La única función de la que se quiere saber algo, si es una.
    solo: Option<&'a str>,
    /// Estrategias del módulo tal como está: se calculan si hacen falta.
    base: std::cell::OnceCell<Vec<Estrategias>>,
}

/// Un nodo de la función, con la región que lo contiene y los bucles que lo rodean.
struct Sitio {
    region: RegionId,
    nodo: NodeId,
    bucles: u32,
}

fn sitios(m: &Module, f: &FnDecl) -> Vec<Sitio> {
    fn anda(m: &Module, region: RegionId, bucles: u32, out: &mut Vec<Sitio>) {
        for &nodo in &m.region(region).nodes {
            out.push(Sitio { region, nodo, bucles });
            let kind = &m.node(nodo).kind;
            let rama = matches!(
                kind,
                NodeKind::Gamma { .. } | NodeKind::Contract { .. } | NodeKind::Alt { .. } | NodeKind::Variant { .. }
            );
            for r in child_regions(kind) {
                anda(m, r, bucles + u32::from(!rama), out);
            }
        }
    }
    let mut out = Vec::new();
    anda(m, f.body, 0, &mut out);
    out
}

/// La función sale de una declaración `tensor`, `pipeline` o de otra receta: el autor no
/// puede cambiar su cuerpo, y todos sus nodos llevan la línea de la declaración.
fn expandida(m: &Module, f: &FnDecl) -> bool {
    let s = sitios(m, f);
    !s.is_empty() && s.iter().all(|x| m.node(x.nodo).span == f.span)
}

fn usa(kind: &NodeKind, m: &Module, nombres: &HashSet<String>) -> bool {
    let mut vars = Vec::new();
    for_each_expr_in_kind(kind, &mut |e| collect_expr_vars(e, &mut vars));
    vars.iter().any(|v| nombres.contains(v))
        || child_regions(kind).iter().any(|r| count_var_uses(m, *r).keys().any(|v| nombres.contains(v)))
}

fn expr_usa(e: &Expr, nombres: &HashSet<String>) -> bool {
    let mut vars = Vec::new();
    collect_expr_vars(e, &mut vars);
    vars.iter().any(|v| nombres.contains(v))
}

/// Un paso `a' = a op x` con `x` independiente de `a`.
struct Paso {
    op: ReduceOp,
    /// Tipo que fija la operación; `None` si solo se compara y elige.
    ty: Option<TypeExpr>,
    x: Expr,
    /// Nodos del cuerpo que solo calculan `a'`.
    propios: HashSet<NodeId>,
}

fn escalar(prefijo: &str, sem: Option<&OpSem>) -> Option<TypeExpr> {
    let (clase, bits) = prefijo.split_at_checked(1)?;
    Some(match (clase, sem?) {
        ("u" | "i", OpSem::Int(sem)) => {
            let width = match bits {
                "8" => IntWidth::W8,
                "16" => IntWidth::W16,
                "32" => IntWidth::W32,
                "64" => IntWidth::W64,
                "128" => IntWidth::W128,
                _ => return None,
            };
            TypeExpr::Int { signed: clase == "i", width, sem: *sem }
        }
        ("f", OpSem::Float(sem)) => {
            let width = match bits {
                "16" => FloatWidth::F16,
                "32" => FloatWidth::F32,
                "64" => FloatWidth::F64,
                _ => return None,
            };
            TypeExpr::Float { width, sem: *sem }
        }
        _ => return None,
    })
}

/// Nodos del cuerpo que dependen de `semilla`, y los nombres que ligan.
fn dependientes(m: &Module, cuerpo: RegionId, semilla: &str) -> (Vec<NodeId>, HashSet<String>) {
    let mut nombres = HashSet::from([semilla.to_string()]);
    let mut nodos = Vec::new();
    // El verificador deja los nodos en orden topológico.
    for &id in &m.region(cuerpo).nodes {
        let n = m.node(id);
        if usa(&n.kind, m, &nombres) {
            nombres.extend(n.bindings.iter().cloned());
            nodos.push(id);
        }
    }
    (nodos, nombres)
}

/// Reconoce el paso de una reducción: una operación asociativa y conmutativa, o
/// `select(a < x, a, x)` con enteros. El acumulador no puede tener otro uso.
fn paso(m: &Module, cuerpo: RegionId, acc: &str, sig: &Expr) -> Option<Paso> {
    let Expr::Var(sig) = sig else { return None };
    let (nodos, nombres) = dependientes(m, cuerpo, acc);
    let usos = count_var_uses(m, cuerpo);
    let es_acc = |e: &Expr| matches!(e, Expr::Var(v) if v == acc);
    let otro = |a: &Expr, b: &Expr| match (es_acc(a), es_acc(b)) {
        (true, false) if !expr_usa(b, &nombres) => Some(b.clone()),
        (false, true) if !expr_usa(a, &nombres) => Some(a.clone()),
        _ => None,
    };
    let ultimo = m.node(*nodos.last()?);
    if ultimo.bindings != [sig.clone()] || usos.get(sig) != Some(&1) {
        return None;
    }
    let NodeKind::PrimOp { name, sem, args } = &ultimo.kind else { return None };
    match nodos.as_slice() {
        [_] if usos.get(acc) == Some(&1) => {
            let [a, b] = args.as_slice() else { return None };
            let (prefijo, op) = name.split_once('.')?;
            let ty = escalar(prefijo, sem.as_ref());
            let modular = matches!(ty, Some(TypeExpr::Int { sem: IntSem::Wrap, .. } | TypeExpr::Float { .. }));
            let op = match op {
                "add" if modular => ReduceOp::Add,
                "mul" if modular => ReduceOp::Mul,
                "min" => ReduceOp::Min,
                "max" => ReduceOp::Max,
                "and" => ReduceOp::BitAnd,
                "or" => ReduceOp::BitOr,
                "xor" => ReduceOp::BitXor,
                _ => return None,
            };
            Some(Paso { op, ty, x: otro(a, b)?, propios: nodos.into_iter().collect() })
        }
        [cmp, _] if usos.get(acc) == Some(&2) && name == "select" => {
            let [c, a, b] = args.as_slice() else { return None };
            let cmp = m.node(*cmp);
            let NodeKind::PrimOp { name, args, .. } = &cmp.kind else { return None };
            let [p, q] = args.as_slice() else { return None };
            let (prefijo, orden) = name.split_once('.')?;
            // En flotantes un NaN o un cero con signo distinguen `select` de `min`.
            if !prefijo.starts_with(['u', 'i']) || !matches!(c, Expr::Var(v) if [v.clone()] == *cmp.bindings.as_slice() && usos.get(v) == Some(&1)) {
                return None;
            }
            let x = otro(p, q)?;
            let primero = (a, b) == (p, q);
            if !primero && (a, b) != (q, p) {
                return None;
            }
            let op = match orden {
                "lt" | "le" if primero => ReduceOp::Min,
                "gt" | "ge" if !primero => ReduceOp::Min,
                "lt" | "le" | "gt" | "ge" => ReduceOp::Max,
                _ => return None,
            };
            Some(Paso { op, ty: None, x, propios: nodos.into_iter().collect() })
        }
        _ => None,
    }
}

/// ¿Se puede quitar el nodo sin perder una trampa ni un efecto?
fn inocuo(kind: &NodeKind) -> bool {
    let sin_lecturas = |e: &Expr| matches!(e, Expr::Var(_) | Expr::Lit(..));
    match kind {
        NodeKind::Const { .. } => true,
        NodeKind::PrimOp { name, sem, args } => {
            let op = name.split_once('.').map_or(name.as_str(), |(_, op)| op);
            args.iter().all(sin_lecturas)
                && !matches!(sem, Some(OpSem::Int(IntSem::Trap)))
                && matches!(
                    op,
                    "add" | "sub" | "mul" | "min" | "max" | "and" | "or" | "xor" | "not" | "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "select"
                )
        }
        _ => false,
    }
}

/// Bits de un entero, y si el literal o la constante `e` vale `v`.
fn bits(ty: &TypeExpr) -> Option<u64> {
    let TypeExpr::Int { width, .. } = ty else { return None };
    Some(match width {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    })
}

fn es_lit(e: &Expr, v: u64) -> bool {
    matches!(e, Expr::Lit(Literal::UInt(x), _) if *x == v)
}

/// `fold<+>(0..N) |%b| { ((x >> b) & 1) }` con `x` de N bits: la cuenta de sus bits a 1.
/// Devuelve `x`, el prefijo de su tipo y el del acumulador.
fn cuenta_bits(m: &Module, kind: &NodeKind) -> Option<(Expr, String, TypeExpr)> {
    let NodeKind::Fold { op: ReduceOp::Add, acc_ty, start, end: Expr::Lit(Literal::UInt(n), _), init, idx_var, body, .. } = kind
    else {
        return None;
    };
    if !es_lit(start, 0) || !es_lit(init, 0) || !matches!(acc_ty, TypeExpr::Int { sem: IntSem::Wrap, .. }) {
        return None;
    }
    let reg = m.region(*body);
    let mut dentro = HashSet::from([idx_var.clone()]);
    collect_bound_names(m, *body, &mut dentro);
    // Cadena exacta: conversión opcional del índice, `shr`, `and 1`, conversión opcional.
    let mut nodos = reg.nodes.iter().map(|&n| m.node(n)).peekable();
    let mut indice = Expr::Var(idx_var.clone());
    let mut sig = nodos.next()?;
    let nombre = |n: &Node| match n.bindings.as_slice() {
        [v] => Some(Expr::Var(v.clone())),
        _ => None,
    };
    let mut estrecha = None;
    if let NodeKind::Cast { target_ty, value } = &sig.kind {
        if *value != indice {
            return None;
        }
        estrecha = Some(target_ty.clone());
        indice = nombre(sig)?;
        sig = nodos.next()?;
    }
    let NodeKind::PrimOp { name, args, sem } = &sig.kind else { return None };
    let (tipo, "shr") = name.split_once('.')? else { return None };
    let [x, b] = args.as_slice() else { return None };
    let ty = escalar(tipo, Some(sem.as_ref().unwrap_or(&OpSem::Int(IntSem::Wrap))))?;
    if *b != indice || expr_usa(x, &dentro) || bits(&ty) != Some(*n) {
        return None;
    }
    // El índice llega entero: el tipo al que se convierte tiene que contar hasta N − 1.
    if estrecha.as_ref().is_some_and(|t| bits(t).is_none_or(|b| b < 8)) {
        return None;
    }
    let movido = nombre(sig)?;
    let sig = nodos.next()?;
    let NodeKind::PrimOp { name, args, .. } = &sig.kind else { return None };
    let [a, b] = args.as_slice() else { return None };
    if *name != format!("{tipo}.and") || !((*a == movido && es_lit(b, 1)) || (*b == movido && es_lit(a, 1))) {
        return None;
    }
    let mut valor = nombre(sig)?;
    if let Some(sig) = nodos.next() {
        let NodeKind::Cast { target_ty, value } = &sig.kind else { return None };
        if *value != valor || target_ty != acc_ty {
            return None;
        }
        valor = nombre(sig)?;
    }
    let Terminator::Yield(items) = &reg.term else { return None };
    let ok = nodos.next().is_none() && matches!(items.as_slice(), [(_, y)] if *y == valor);
    ok.then(|| (x.clone(), tipo.to_string(), acc_ty.clone()))
}

/// Cambia el nodo por otros en el mismo sitio de su región.
fn sustituye(m: &mut Module, s: &Sitio, nuevos: Vec<(Vec<String>, NodeKind)>) -> Vec<NodeId> {
    let span = m.node(s.nodo).span;
    let ids: Vec<NodeId> = nuevos.into_iter().map(|(bindings, kind)| m.alloc_node(Node { bindings, kind, span })).collect();
    let nodos = &mut m.region_mut(s.region).nodes;
    let pos = nodos.iter().position(|&n| n == s.nodo).expect("node belongs to its region");
    nodos.splice(pos..=pos, ids.iter().copied());
    ids
}

fn texto_nodos(m: &Module, ids: &[NodeId]) -> String {
    ids.iter().map(|&n| fmt_node(m, n)).collect::<Vec<_>>().join("\n")
}

fn cuerpo_sin(m: &mut Module, cuerpo: RegionId, fuera: &HashSet<NodeId>, term: Vec<(Option<String>, Expr)>) -> RegionId {
    let mut reg = m.region(cuerpo).clone();
    reg.nodes.retain(|n| !fuera.contains(n));
    reg.term = Terminator::Yield(term);
    m.alloc_region(reg)
}

/// Lo que hace falta para lanzar el backend sobre una variante del módulo. `None` si el
/// verificador la rechaza: esa variante no se recomienda.
fn prepara(m: Module, opciones: PlanOptions) -> Option<(Module, ModulePlan)> {
    let mut res = verify_module(m);
    if res.has_errors() {
        return None;
    }
    optimize_module(&mut res.module);
    let res = verify_module(res.module);
    if res.has_errors() {
        return None;
    }
    let mut plan = plan_module(&res.module, opciones);
    crate::tune::use_native_sme(&mut plan);
    crate::mark_dynamic_devices(&res.module, &mut plan, false);
    Some((res.module, plan))
}

fn baja(m: &Module, plan: &ModulePlan, i: usize) -> Estrategias {
    let p = &plan.functions[i];
    if p.kernel != Kernel::Generic {
        return Vec::new();
    }
    GenericLlvmEmitter::emit_function(m, &m.functions[i], p).map(|l| l.strategies).unwrap_or_default()
}

/// Relaja a `reassoc(ulp=4)` un `fold` estricto: el acumulador y las operaciones de su
/// cuerpo con el mismo ancho.
fn relaja(m: &mut Module, kind: &NodeKind) -> Option<NodeKind> {
    const LIBRE: FloatSem = FloatSem::Reassoc { ulp: 4 };
    let NodeKind::Fold { op, acc_ty: TypeExpr::Float { width, sem: FloatSem::Ieee754 }, start, end, init, idx_var, body, lend } = kind
    else {
        return None;
    };
    let estricto = TypeExpr::Float { width: *width, sem: FloatSem::Ieee754 };
    let libre = TypeExpr::Float { width: *width, sem: LIBRE };
    let lit = |e: &mut Expr| {
        if let Expr::Lit(_, Some(t)) = e
            && *t == estricto
        {
            *t = libre.clone();
        }
    };
    let mut reg = m.region(*body).clone();
    let prefijo = match width {
        FloatWidth::F16 => "f16.",
        FloatWidth::F32 => "f32.",
        FloatWidth::F64 => "f64.",
    };
    for id in &mut reg.nodes {
        let mut n = m.node(*id).clone();
        match &mut n.kind {
            NodeKind::PrimOp { name, sem: Some(OpSem::Float(sem)), args } if name.starts_with(prefijo) && *sem == FloatSem::Ieee754 => {
                *sem = LIBRE;
                args.iter_mut().for_each(lit);
            }
            NodeKind::Cast { target_ty, .. } if *target_ty == estricto => *target_ty = libre.clone(),
            _ => continue,
        }
        *id = m.alloc_node(n);
    }
    let mut init = init.clone();
    lit(&mut init);
    let body = m.alloc_region(reg);
    Some(NodeKind::Fold { op: *op, acc_ty: libre, start: start.clone(), end: end.clone(), init, idx_var: idx_var.clone(), body, lend: lend.clone() })
}

const PRODUCTOS: [Strategy; 4] = [Strategy::Gemm, Strategy::Nibble, Strategy::Chain, Strategy::RowChain];

fn nombres(xs: &[Strategy]) -> String {
    xs.iter().map(|s| s.describe()).collect::<Vec<_>>().join("; ")
}

impl<'a> Analisis<'a> {
    fn nuevo(m: &'a Module, opciones: PlanOptions) -> Self {
        Self { m, hilos: opciones.cpu_threads, opciones, solo: None, base: Default::default() }
    }

    fn prepara(&self, m: Module, hilos: u32) -> Option<(Module, ModulePlan)> {
        prepara(m, self.opciones.with_cpu_threads(hilos))
    }

    fn estrategias(&self, i: usize) -> &Estrategias {
        &self.base.get_or_init(|| self.todas(self.m.clone(), self.hilos).unwrap_or_else(|| vec![Vec::new(); self.m.functions.len()]))[i]
    }

    fn todas(&self, m: Module, hilos: u32) -> Option<Vec<Estrategias>> {
        let (m, plan) = self.prepara(m, hilos)?;
        Some((0..m.functions.len()).map(|i| if self.pedida(&m.functions[i]) { baja(&m, &plan, i) } else { Vec::new() }).collect())
    }

    /// Estrategias que la función `i` gana con la variante `m` y no tiene ahora.
    fn gana(&self, i: usize, m: Module, hilos: u32) -> Option<Vec<Strategy>> {
        let (m, plan) = self.prepara(m, hilos)?;
        let antes = self.estrategias(i);
        let mut nuevas: Vec<Strategy> =
            baja(&m, &plan, i).into_iter().filter(|x| !antes.contains(x)).map(|(_, s)| s).collect();
        nuevas.sort();
        nuevas.dedup();
        Some(nuevas)
    }

    fn propias(&self) -> impl Iterator<Item = (usize, &'a FnDecl)> {
        let m = self.m;
        m.functions.iter().enumerate().filter(move |(_, f)| self.pedida(f) && !expandida(m, f))
    }

    fn pedida(&self, f: &FnDecl) -> bool {
        self.solo.is_none_or(|s| f.name == s)
    }

    /// Reescrituras con el mismo resultado que ganan en todos los tamaños medidos.
    fn avisos(&self) -> Vec<Consejo> {
        let mut out = Vec::new();
        for (i, f) in self.propias() {
            for s in sitios(self.m, f) {
                out.extend(self.bits_a_uno(f, &s));
                out.extend(self.bucle_a_fold(i, f, &s).filter(|c| c.nivel == Nivel::Aviso));
            }
        }
        out.extend(self.m.graph_savings.iter().filter(|g| !g.repeated.is_empty()).map(|g| Consejo {
            codigo: "A104",
            nivel: Nivel::Aviso,
            funcion: g.function.clone(),
            span: g.span,
            mensaje: format!("el grafo repite operaciones con las mismas entradas ({})", g.repeated.join(", ")),
            estrategia: "la CPU busca operaciones comunes en grafos sin política. Consulta plan para ver cuáles comparte".into(),
            operacion: Some(if self.m.schedules.contains_key(&g.function) {
                format!("añade reuse(common) al schedule de {}", g.function)
            } else {
                politica(&g.function, "reuse(common)")
            }),
            requiere: None,
        }));
        out.extend(self.m.approximations.iter().filter(|a| a.sites.is_empty() || !a.checked).map(|a| {
            let vacia = a.sites.is_empty();
            Consejo {
                codigo: if vacia { "A105" } else { "A106" },
                nivel: Nivel::Aviso,
                funcion: a.function.clone(),
                span: a.span,
                mensaje: if vacia {
                    format!("la sustitución {} no encuentra nada que cambiar", a.rule)
                } else {
                    format!("la sustitución {} cambia el resultado ({}) y nadie ha medido cuánto", a.rule, a.sites.join(", "))
                },
                estrategia: if vacia {
                    "el patrón y los anchos de la regla deben coincidir con los del grafo".into()
                } else {
                    "aceptarla solo si la calidad se mantiene con datos reales".into()
                },
                operacion: (!vacia).then(|| "usa una strategy con explore, verify(METRICA(límite)) y --samples=DIR".into()),
                requiere: None,
            }
        }));
        out
    }

    fn bits_a_uno(&self, f: &FnDecl, s: &Sitio) -> Option<Consejo> {
        let n = self.m.node(s.nodo);
        let (x, tipo, acc) = cuenta_bits(self.m, &n.kind)?;
        let mut m = self.m.clone();
        let cuenta = |b: String| (vec![b], NodeKind::PrimOp { name: format!("{tipo}.popcount"), sem: None, args: vec![x.clone()] });
        let [res] = n.bindings.as_slice() else { return None };
        let propio = escalar(&tipo, Some(&OpSem::Int(IntSem::Wrap)))?;
        let nuevos = if propio == acc {
            vec![cuenta(res.clone())]
        } else {
            let aux = format!("{res}_bits");
            vec![cuenta(aux.clone()), (vec![res.clone()], NodeKind::Cast { target_ty: acc, value: Expr::Var(aux) })]
        };
        let ids = sustituye(&mut m, s, nuevos);
        let operacion = texto_nodos(&m, &ids);
        (!verify_module(m).has_errors()).then(|| Consejo {
            codigo: "A101",
            nivel: Nivel::Aviso,
            funcion: f.name.clone(),
            span: n.span,
            mensaje: format!("este `fold` cuenta los bits a 1 de `{}` de uno en uno", printer::fmt_expr(&x)),
            estrategia: "cuenta de bits con la instrucción de la CPU, sin bucle".into(),
            operacion: Some(operacion),
            requiere: None,
        })
    }

    /// `theta_while` que nunca sale antes y solo acumula: es un `fold`.
    fn bucle_a_fold(&self, i: usize, f: &FnDecl, s: &Sitio) -> Option<Consejo> {
        let n = self.m.node(s.nodo);
        let NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } = &n.kind else { return None };
        let ([init], [acc]) = (inits.as_slice(), acc_vars.as_slice()) else { return None };
        let reg = self.m.region(*body);
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, sigue), (_, sig)] = items.as_slice() else { return None };
        let siempre = match sigue {
            Expr::Lit(Literal::Bool(true), _) => true,
            Expr::Var(v) => reg.nodes.iter().any(|&c| {
                let c = self.m.node(c);
                c.bindings == [v.clone()] && matches!(c.kind, NodeKind::Const { lit: Literal::Bool(true), .. })
            }),
            _ => false,
        };
        if !siempre {
            return None;
        }
        let p = paso(self.m, *body, acc, sig)?;
        let acc_ty = p.ty.or_else(|| tipo_lit(init))?;
        let estricto = matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Ieee754, .. });
        let mut m = self.m.clone();
        let cuerpo = cuerpo_sin(&mut m, *body, &p.propios, vec![(None, p.x)]);
        let mut kind = NodeKind::Fold {
            op: p.op,
            acc_ty,
            start: Expr::Lit(Literal::UInt(0), None),
            end: max.clone(),
            init: init.clone(),
            idx_var: idx_var.clone(),
            body: cuerpo,
            lend: Vec::new(),
        };
        if estricto {
            kind = relaja(&mut m, &kind)?;
        }
        let ids = sustituye(&mut m, s, vec![(n.bindings.clone(), kind)]);
        let operacion = texto_nodos(&m, &ids);
        let nuevas = self.gana(i, m, self.hilos)?;
        if !nuevas.iter().any(|x| PRODUCTOS.contains(x)) {
            return None;
        }
        Some(Consejo {
            codigo: "A102",
            nivel: if estricto { Nivel::Nota } else { Nivel::Aviso },
            funcion: f.name.clone(),
            span: n.span,
            mensaje: "este `theta_while` siempre llega al final y solo acumula: es un `fold`".into(),
            estrategia: nombres(&nuevas),
            operacion: Some(operacion),
            requiere: estricto.then(|| CONTRATO.into()),
        })
    }

    /// `theta_seq` cuyas vueltas no dependen de las anteriores, salvo una reducción.
    fn recorrido(&self, i: usize, f: &FnDecl, s: &Sitio) -> Option<Consejo> {
        let n = self.m.node(s.nodo);
        let NodeKind::ThetaSeq {
            in_region, out_region, in_slice, in_state, out_slice, out_state,
            spans: None, segment: None, inits, idx_var, acc_vars, elem_var, body,
        } = &n.kind
        else {
            return None;
        };
        // Dentro de otro bucle no se reparte.
        let ([init], [acc], [res, st_in, st_out], 0) = (inits.as_slice(), acc_vars.as_slice(), n.bindings.as_slice(), s.bucles) else {
            return None;
        };
        let reg = self.m.region(*body);
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, escrito), (_, sig)] = items.as_slice() else { return None };
        let (nodos, dependen) = dependientes(self.m, *body, acc);
        if expr_usa(escrito, &dependen) {
            return None;
        }
        let comun = (in_region.clone(), out_region.clone(), in_slice.clone(), in_state.clone(), out_slice.clone(), out_state.clone());
        let mut m = self.m.clone();
        let sin_usar = !count_var_uses(self.m, f.body).contains_key(res);
        let (mensaje, bindings, kind) = if sin_usar && nodos.iter().all(|&x| inocuo(&self.m.node(x).kind)) {
            let fuera = nodos.into_iter().collect();
            let body = cuerpo_sin(&mut m, *body, &fuera, vec![(None, escrito.clone())]);
            let (in_region, out_region, in_slice, in_state, out_slice, out_state) = comun;
            (
                "ninguna vuelta de este `theta_seq` depende de la anterior",
                vec![st_in.clone(), st_out.clone()],
                NodeKind::ParMap {
                    in_region, out_region, in_slice, in_state, out_slice, out_state,
                    idx_var: idx_var.clone(), elem_var: elem_var.clone(), body,
                },
            )
        } else {
            let p = paso(self.m, *body, acc, sig)?;
            let acc_ty = p.ty.or_else(|| tipo_lit(init))?;
            // Una suma estricta tiene que ir en orden: `par_map_reduce` tampoco la reparte.
            if matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Ieee754, .. }) && !matches!(p.op, ReduceOp::Min | ReduceOp::Max) {
                return None;
            }
            let term = vec![(Some("write_out".into()), escrito.clone()), (Some("accum".into()), p.x)];
            let body = cuerpo_sin(&mut m, *body, &p.propios, term);
            let (in_region, out_region, in_slice, in_state, out_slice, out_state) = comun;
            (
                "las vueltas de este `theta_seq` solo comparten una reducción",
                n.bindings.clone(),
                NodeKind::ParMapReduce {
                    in_region, out_region, op: p.op, acc_ty, in_slice, in_state, out_slice, out_state,
                    init: init.clone(), idx_var: idx_var.clone(), elem_var: elem_var.clone(), body,
                },
            )
        };
        // Con un cuerpo barato LLVM ya vectoriza el bucle y repartirlo no compensa.
        let caro = reg.nodes.iter().any(|&x| matches!(self.m.node(x).kind, NodeKind::Fold { .. } | NodeKind::ThetaWhile { .. }));
        if !caro {
            return None;
        }
        let ids = sustituye(&mut m, s, vec![(bindings, kind)]);
        let operacion = texto_nodos(&m, &ids);
        let nuevas = self.gana(i, m, self.hilos.max(2))?;
        if !nuevas.contains(&Strategy::Threads) {
            return None;
        }
        Some(Consejo {
            codigo: "A103",
            nivel: Nivel::Nota,
            funcion: f.name.clone(),
            span: n.span,
            mensaje: mensaje.into(),
            estrategia: nombres(&nuevas),
            operacion: Some(operacion),
            requiere: Some(format!(
                "{}bastante trabajo por llamada: con pocas filas cortas el reparto cuesta más de lo que ahorra",
                if self.hilos > 1 { "" } else { "compilar con --threads=N y " }
            )),
        })
    }

    fn notas(&self, maquina: u32) -> Vec<Consejo> {
        let mut out = Vec::new();
        let con_hilos = (self.hilos == 1 && self.solo.is_none()).then(|| self.todas(self.m.clone(), maquina.max(2))).flatten();
        let plan = self.prepara(self.m.clone(), self.hilos);
        for (i, f) in self.propias() {
            for s in sitios(self.m, f) {
                out.extend(self.bucle_a_fold(i, f, &s).filter(|c| c.nivel == Nivel::Nota));
                out.extend(self.recorrido(i, f, &s));
                out.extend(self.suma_estricta(i, f, &s));
            }
            out.extend(plan.as_ref().and_then(|(_, p)| self.disjuntas(i, f, p)));
            out.extend(self.calibrar(i, f, maquina));
        }
        if let Some(con) = &con_hilos {
            out.extend(self.hilos_de_mas(con, maquina.max(2)));
        }
        if let Some((_, p)) = &plan {
            out.extend(self.campos_frios(p));
        }
        out.extend(self.m.graph_savings.iter().filter(|g| g.scalars + g.recycled > 0).map(|g| {
            let mut partes = Vec::new();
            if g.scalars > 0 {
                partes.push(format!("{} como valores escalares", g.scalars));
            }
            if g.recycled > 0 {
                partes.push(format!("{} en el espacio de otro", g.recycled));
            }
            Consejo {
                codigo: "A205",
                nivel: Nivel::Nota,
                funcion: g.function.clone(),
                span: g.span,
                mensaje: format!("de los {} temporales del grafo podrían quedar {}", g.buffers, partes.join(" o ")),
                estrategia: "la CPU ya infiere la fusión y el reciclaje local si ahorran temporales. Con una carga puedes comparar nueve políticas".into(),
                operacion: Some(politica(&g.function, "reuse(auto,rows(R))")),
                requiere: Some("R: las filas de una llamada típica; si ninguna política gana un 5 %, se queda la actual".into()),
            }
        }));
        out
    }

    fn suma_estricta(&self, i: usize, f: &FnDecl, s: &Sitio) -> Option<Consejo> {
        let n = self.m.node(s.nodo);
        if !matches!(n.kind, NodeKind::Fold { op: ReduceOp::Add | ReduceOp::Mul, .. }) {
            return None;
        }
        let mut m = self.m.clone();
        let kind = relaja(&mut m, &n.kind)?;
        let [res] = n.bindings.as_slice() else { return None };
        let NodeKind::Fold { acc_ty: TypeExpr::Float { width, .. }, .. } = &kind else { return None };
        // El resto de la función sigue viendo un valor estricto.
        let libre = format!("{res}_r");
        let estricto = TypeExpr::Float { width: *width, sem: FloatSem::Ieee754 };
        let cast = NodeKind::Cast { target_ty: estricto, value: Expr::Var(libre.clone()) };
        let ids = sustituye(&mut m, s, vec![(vec![libre], kind), (vec![res.clone()], cast)]);
        let operacion = texto_nodos(&m, &ids);
        let nuevas = self.gana(i, m, self.hilos)?;
        Some(Consejo {
            codigo: "A201",
            nivel: Nivel::Nota,
            funcion: f.name.clone(),
            span: n.span,
            mensaje: "la suma estricta (`ieee754`) obliga a acumular de uno en uno".into(),
            estrategia: if nuevas.is_empty() { "acumuladores SIMD independientes".into() } else { nombres(&nuevas) },
            operacion: Some(operacion),
            requiere: Some(CONTRATO.into()),
        })
    }

    /// Regiones que el autor no declara disjuntas y que impiden `noalias` en una escritura.
    fn disjuntas(&self, i: usize, f: &FnDecl, plan: &ModulePlan) -> Option<Consejo> {
        if !sitios(self.m, f).iter().any(|s| s.bucles > 0) {
            return None;
        }
        let attrs = &plan.functions[i].param_attrs;
        let slices: Vec<(&String, &String)> = f
            .params
            .iter()
            .filter_map(|(n, t)| match t {
                TypeExpr::Slice { cap: CapMode::Atomic(_), .. } => None,
                TypeExpr::Slice { region, .. } => Some((n, region)),
                _ => None,
            })
            .collect();
        let hechos = RegionFacts::from_where(&f.where_clauses);
        let mut faltan: Vec<WhereClause> = Vec::new();
        for (k, (p, rp)) in slices.iter().enumerate() {
            for (q, rq) in &slices[k + 1..] {
                let escribe = [p, q].iter().any(|x| attrs.get(**x).is_some_and(|a| !a.readonly));
                let falta = WhereClause::Disjoint((*rp).clone(), (*rq).clone());
                let inversa = WhereClause::Disjoint((*rq).clone(), (*rp).clone());
                if escribe && rp != rq && !hechos.is_disjoint(rp, rq) && !faltan.contains(&falta) && !faltan.contains(&inversa) {
                    faltan.push(falta);
                }
            }
        }
        if faltan.is_empty() {
            return None;
        }
        let mut m = self.m.clone();
        m.functions[i].where_clauses.extend(faltan.iter().cloned());
        let (m2, plan2) = self.prepara(m.clone(), self.hilos)?;
        let gana: Vec<String> = slices
            .iter()
            .filter(|(p, _)| plan2.functions[i].param_attrs.get(*p).is_some_and(|a| a.noalias) && attrs.get(*p).is_some_and(|a| !a.noalias))
            .map(|(p, _)| format!("`{p}`"))
            .collect();
        if gana.is_empty() {
            return None;
        }
        drop(m2);
        let mut estrategia = format!("`noalias` en {}: LLVM vectoriza y mueve lecturas sin comprobar solapes", gana.join(", "));
        let nuevas = self.gana(i, m, self.hilos)?;
        if !nuevas.is_empty() {
            let _ = write!(estrategia, "; {}", nombres(&nuevas));
        }
        let clausulas: Vec<String> = faltan
            .iter()
            .map(|c| match c {
                WhereClause::Disjoint(a, b) => format!("disjoint({a}, {b})"),
                _ => unreachable!("solo se proponen disjunciones"),
            })
            .collect();
        Some(Consejo {
            codigo: "A202",
            nivel: Nivel::Nota,
            funcion: f.name.clone(),
            span: f.span,
            mensaje: "la función no dice que sus regiones no se solapan".into(),
            estrategia,
            operacion: Some(format!("where {}", clausulas.join(", "))),
            requiere: Some("que ningún llamador pase búferes solapados".into()),
        })
    }

    /// Con un hilo: lo que el backend haría con más. Los repartos corrientes van juntos en
    /// una sola nota del módulo; las demás estrategias, una por función.
    fn hilos_de_mas(&self, con: &[Estrategias], hilos: u32) -> Vec<Consejo> {
        let mut out = Vec::new();
        let mut corrientes: Vec<Span> = Vec::new();
        let nota = |f: &FnDecl, span: Span, mensaje: String, estrategia: String| Consejo {
            codigo: "A203",
            nivel: Nivel::Nota,
            funcion: f.name.clone(),
            span,
            mensaje,
            estrategia,
            operacion: Some(format!("--threads={hilos}")),
            requiere: None,
        };
        let mut primera = None;
        for (i, f) in self.m.functions.iter().enumerate() {
            let sin = self.estrategias(i);
            // Estas no dependen de los hilos ni los sustituyen.
            let otra = |(_, s): &&(Span, Strategy)| !matches!(s, Strategy::DeferredTraps | Strategy::PackedNarrowing | Strategy::VectorPrefix | Strategy::RowLoops | Strategy::RowsAhead | Strategy::RowFolds | Strategy::Transpose | Strategy::SharedRows | Strategy::Compact | Strategy::Counts | Strategy::ByteDot | Strategy::WideBytes | Strategy::Staged);
            for (span, s) in con[i].iter().filter(otra).filter(|(span, _)| !sin.iter().filter(otra).any(|(x, _)| x == span)) {
                if *s == Strategy::Threads {
                    if !corrientes.contains(span) {
                        corrientes.push(*span);
                    }
                    primera.get_or_insert(f);
                } else {
                    out.push(nota(f, *span, "con un hilo este bucle va en serie; con más, no".into(), s.describe().into()));
                }
            }
        }
        if let Some(f) = primera {
            corrientes.sort_by_key(|s| s.line);
            let lineas: Vec<String> = corrientes.iter().map(|s| s.line.to_string()).collect();
            let mensaje = format!("hay bucles paralelos que con un hilo no se reparten (líneas {})", lineas.join(", "));
            out.push(nota(f, corrientes[0], mensaje, Strategy::Threads.describe().into()));
        }
        out
    }

    /// Función de filas que `tune-cpu` puede calibrar y sin decisiones fijadas en el fuente.
    fn calibrar(&self, i: usize, f: &FnDecl, maquina: u32) -> Option<Consejo> {
        // `autotune` solo declara lo que probará `tune-cpu`; `for_shape` y `hint.strategy` deciden.
        let fijada = self.m.schedules.get(&f.name).is_some_and(|s| !s.shapes.is_empty())
            || self.m.region(f.body).hints.iter().any(|h| matches!(h, Hint::Strategy { .. }));
        if fijada || row_kernel(self.m, f).is_none() || self.estrategias(i).iter().any(|(_, s)| PRODUCTOS.contains(s)) {
            return None;
        }
        let hilos = if self.hilos > 1 { self.hilos } else { maquina.max(2) };
        Some(Consejo {
            codigo: "A204",
            nivel: Nivel::Nota,
            funcion: f.name.clone(),
            span: f.span,
            mensaje: "es una función de filas y usa el reparto general".into(),
            estrategia: "ancho SIMD, hilos y particiones medidos para cada forma en esta CPU".into(),
            operacion: Some(format!("osirc tune-cpu --function={} --threads={hilos} --shapes=DIMxFILAS,...", f.name)),
            requiere: Some("las formas de la carga real; el perfil solo vale para esta CPU".into()),
        })
    }

    /// `record<repr_c>` del que solo se leen algunos campos.
    fn campos_frios(&self, plan: &ModulePlan) -> Vec<Consejo> {
        let mut out = Vec::new();
        for (t, td) in self.m.types.iter().enumerate().filter(|(_, t)| t.layout == LayoutMode::ReprC) {
            let mut m = self.m.clone();
            m.types[t].layout = LayoutMode::LayoutFree;
            let Some((_, nuevo)) = self.prepara(m, self.hilos) else { continue };
            for (i, f) in self.propias() {
                let lee = f.params.iter().any(|(_, ty)| {
                    matches!(ty, TypeExpr::Slice { elem, .. } if **elem == TypeExpr::Named(td.name.clone()))
                });
                let layout = |p: &ModulePlan| p.functions[i].record_layouts.get(&td.name).cloned();
                let (Some((ChosenLayout::AoS, _)), Some((ChosenLayout::SoA, hot))) = (layout(plan), layout(&nuevo)) else { continue };
                if lee && !hot.is_empty() {
                    out.push(Consejo {
                        codigo: "A206",
                        nivel: Nivel::Nota,
                        funcion: f.name.clone(),
                        span: f.span,
                        mensaje: format!("de cada `{}` solo se usan {}", td.name, hot.join(", ")),
                        estrategia: "un array por campo usado: los demás no pasan por la caché".into(),
                        operacion: Some(format!("type {} = record<layout_free>", td.name)),
                        requiere: Some("cambia el ABI: el llamador pasa un puntero por campo en vez del array de registros".into()),
                    });
                }
            }
        }
        out
    }

    fn aplicadas(&self) -> Vec<Consejo> {
        let mut out = Vec::new();
        for (i, f) in self.m.functions.iter().enumerate() {
            for (span, s) in self.estrategias(i) {
                out.push(Consejo {
                    codigo: "A001",
                    nivel: Nivel::Aplicada,
                    funcion: f.name.clone(),
                    span: *span,
                    mensaje: "aquí el compilador ya aplica una estrategia propia".into(),
                    estrategia: s.describe().into(),
                    operacion: None,
                    requiere: None,
                });
            }
        }
        out
    }
}

fn politica(funcion: &str, opcion: &str) -> String {
    format!("schedule {funcion}_plan {{ {opcion} }} y declara {funcion} using {funcion}_plan")
}

const CONTRATO: &str = "aceptar otro orden de suma: cambia los últimos bits del resultado";

fn tipo_lit(e: &Expr) -> Option<TypeExpr> {
    match e {
        Expr::Lit(_, Some(t)) => Some(t.clone()),
        _ => None,
    }
}
