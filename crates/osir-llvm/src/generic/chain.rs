//! Bucles que hacen decenas de operaciones por elemento, cada una con el resultado de la anterior
//! (`gelu`, `sigmoid`, `exp` escritas a mano). La CPU empieza las vueltas siguientes mientras espera,
//! pero solo le caben unas cien operaciones en curso: con una vuelta tan larga no llena las unidades
//! de cálculo. Con varios registros por vuelta sí, porque las operaciones de todos van alternadas.
use super::*;

/// Operaciones en coma flotante por elemento desde las que compensa. En un Zen 2 gana ya un cociente
/// de polinomios de 22. En un M4 caben más en curso: con 50 aún pierde un 2 % y con 52 gana un 20 %.
pub(super) fn long() -> usize { if crate::arch::is_aarch64() { 52 } else { 20 } }

/// Registros a la vez. Con ocho, en AVX2 no caben los valores intermedios.
pub(super) fn ways() -> u32 { if crate::arch::is_aarch64() { 8 } else { 4 } }

/// Las operaciones en coma flotante que hace `region` por elemento, contando las funciones a las que
/// llama, o `None` si hay algo que LLVM no vectoriza con el resto.
pub(super) fn float_ops(m: &Module, region: RegionId) -> Option<usize> {
    let mut total = 0;
    for &n in &m.region(region).nodes {
        total += match &m.node(n).kind {
            NodeKind::Const { .. } => 0,
            NodeKind::PrimOp { name, sem, .. } => match name.split_once('.') {
                None if name == "select" => 1,
                Some(("f32" | "f64", "to_bits" | "from_bits")) => 0,
                Some((
                    "f32" | "f64",
                    "add" | "sub" | "mul" | "div" | "neg" | "abs" | "min" | "max" | "sqrt" | "floor" | "ceil" | "trunc" | "eq" | "ne" | "lt" | "le" | "gt" | "ge",
                )) => 1,
                Some((_, "add" | "sub" | "and" | "or" | "xor" | "shl" | "shr")) if !matches!(sem, Some(OpSem::Int(IntSem::Trap | IntSem::Sat))) => 0,
                _ => return None,
            },
            NodeKind::Call { callee, .. } => {
                let f = m.functions.iter().find(|f| f.name == *callee)?;
                // Solo números: con un `slice` leería de cualquier sitio.
                if f.params.iter().any(|(_, ty)| !matches!(ty, TypeExpr::Float { .. } | TypeExpr::Int { .. } | TypeExpr::Bool)) {
                    return None;
                }
                float_ops(m, f.body)?
            }
            _ => return None,
        };
    }
    Some(total)
}
