//! Los bucles paralelos que con `--target=auto` se quedan en la CPU, y por qué, para `osirc verify`.
//!
//! No cambia el código que se emite. Quien decide si un bucle puede ir a la GPU es
//! [`devices`](super::devices), al generarlo, y lo dice aquí. Sin [`cpu_loops`] no se apunta nada.
use super::*;
use crate::metal::{self, GpuLimit};
use std::cell::RefCell;

/// Un bucle paralelo que no tiene versión para la GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuLoop {
    pub function: String,
    pub at: Span,
    pub why: CpuReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuReason {
    /// La GPU no admite algo de lo que hace.
    Limits(Vec<GpuLimit>),
    /// Es por cómo se reparte el trabajo.
    Other(String),
}

#[derive(Default)]
struct Apuntes {
    /// Por el cuerpo del bucle. `None`: tiene versión para la GPU.
    bucles: HashMap<RegionId, Option<CpuReason>>,
    estrategias: Vec<(Span, Strategy)>,
}

thread_local! {
    static APUNTES: RefCell<Option<Apuntes>> = const { RefCell::new(None) };
}

fn con(f: impl FnOnce(&mut Apuntes)) {
    APUNTES.with_borrow_mut(|a| a.as_mut().map(f));
}

/// El mismo bucle puede salir en varias versiones: basta con que una vaya a la GPU.
pub(super) fn va(bucle: RegionId) {
    con(|a| _ = a.bucles.insert(bucle, None));
}

/// El bucle se queda. Devuelve siempre `None`, que es lo que contesta quien lo decide.
pub(super) fn se_queda<T>(bucle: RegionId, why: impl FnOnce() -> CpuReason) -> Option<T> {
    con(|a| _ = a.bucles.entry(bucle).or_insert_with(|| Some(why())));
    None
}

pub(super) fn estrategia(at: Span, s: Strategy) {
    con(|a| a.estrategias.push((at, s)));
}

/// Los bucles de `module` que `plan` podría mandar a la GPU y no tienen versión para ella, por orden.
/// Baja el módulo de verdad: lo que dice es lo que hará `build-lib` con el mismo plan.
pub fn cpu_loops(module: &Module, plan: &ModulePlan) -> LResult<Vec<CpuLoop>> {
    APUNTES.set(Some(Apuntes::default()));
    let hecho = crate::emit_llvm_ir(module, plan);
    let apuntes = APUNTES.take().unwrap_or_default();
    hecho?;
    let mut out = Vec::new();
    for (f, p) in module.functions.iter().zip(&plan.functions) {
        if p.dynamic_devices && p.kernel != osir_plan::Kernel::BatchDotF32 {
            busca(module, f, f.body, Dentro::Nada, &apuntes, &mut out);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum Dentro {
    Nada,
    Bucle,
    Contrato,
}

fn busca(m: &Module, f: &FnDecl, region: RegionId, donde: Dentro, apuntes: &Apuntes, out: &mut Vec<CpuLoop>) {
    for &id in &m.region(region).nodes {
        let node = m.node(id);
        let (body, reduce) = match &node.kind {
            NodeKind::ParMap { body, .. } | NodeKind::ParFor { body, .. } | NodeKind::ParCompact { body, .. } | NodeKind::ParBlocks { body, .. } => (body, None),
            NodeKind::ParMapReduce { op, acc_ty, body, .. } => (body, Some((*op, acc_ty))),
            kind => {
                let donde = match kind {
                    NodeKind::ThetaWhile { .. } | NodeKind::ThetaSeq { .. } | NodeKind::Fold { .. } => Dentro::Bucle,
                    NodeKind::Contract { .. } if matches!(donde, Dentro::Nada) => Dentro::Contrato,
                    _ => donde,
                };
                child_regions(kind).into_iter().for_each(|r| busca(m, f, r, donde, apuntes, out));
                continue;
            }
        };
        let why = match apuntes.bucles.get(body) {
            Some(None) => continue,
            Some(Some(why)) => why.clone(),
            None => {
                let de_la_cpu = apuntes.estrategias.iter().filter(|(at, _)| *at == node.span).find_map(|(_, s)| metodo(*s));
                CpuReason::Other(match (donde, reduce.map(|(op, ty)| metal::reduce_tree_ok(op, ty))) {
                    (Dentro::Bucle, _) => "it is inside another loop, and only outer loops are sent".into(),
                    (_, Some(Err(e))) => e,
                    _ if de_la_cpu.is_some() => format!("it is compiled as {}, which only exists for the CPU", de_la_cpu.unwrap()),
                    (Dentro::Contrato, _) => "it runs in the same pass as the check of its `contract`".into(),
                    _ => "the CPU version does it together with other loops of the function".into(),
                })
            }
        };
        out.push(CpuLoop { function: f.name.clone(), at: node.span, why });
    }
}

/// Las formas de calcular un bucle entero que solo tiene la CPU.
fn metodo(s: Strategy) -> Option<&'static str> {
    Some(match s {
        Strategy::Gemv | Strategy::GroupDot | Strategy::Gemm | Strategy::Nibble => "a blocked matrix product",
        Strategy::Chain => "a chain of matrix products",
        Strategy::RowChain => "a chain of row reductions",
        Strategy::PanelPack | Strategy::Transpose => "a blocked transposition",
        Strategy::Pack | Strategy::Compact => "a block writer",
        _ => return None,
    })
}
