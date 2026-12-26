//! Forma en memoria de los `record`: hojas escalares (también de registros anidados) y
//! layout C. Lo comparten el planificador, los backends y los bindings, para que todos
//! vean el mismo ABI.

use crate::*;

/// Hoja escalar de un `record`: ruta de campos desde la raíz (`["a", "x"]` para
/// `.a.x`) y su tipo. `name()` la une con puntos.
#[derive(Debug, Clone, PartialEq)]
pub struct Leaf {
    pub path: Vec<String>,
    pub ty: TypeExpr,
}

impl Leaf {
    pub fn name(&self) -> String {
        self.path.join(".")
    }
}

/// Hojas escalares de `tname` en orden de declaración, entrando en los registros
/// anidados. `None` si el tipo no existe, si un campo no es escalar ni `record`, o si el
/// tipo se contiene a sí mismo (tamaño infinito).
pub fn record_leaves(m: &Module, tname: &str) -> Option<Vec<Leaf>> {
    let mut out = Vec::new();
    let mut stack = vec![tname.to_string()];
    leaves_into(m, tname, &mut Vec::new(), &mut stack, &mut out)?;
    Some(out)
}

fn leaves_into(
    m: &Module,
    tname: &str,
    prefix: &mut Vec<String>,
    stack: &mut Vec<String>,
    out: &mut Vec<Leaf>,
) -> Option<()> {
    let td = m.find_type(tname)?;
    for (f, fty) in &td.fields {
        prefix.push(f.clone());
        match fty {
            TypeExpr::Named(inner) => {
                if stack.contains(inner) {
                    return None;
                }
                stack.push(inner.clone());
                leaves_into(m, inner, prefix, stack, out)?;
                stack.pop();
            }
            t if scalar_size(t).is_some() => out.push(Leaf {
                path: prefix.clone(),
                ty: t.clone(),
            }),
            _ => return None,
        }
        prefix.pop();
    }
    Some(())
}

/// Bytes de un escalar en memoria (`bool` ocupa un byte).
pub fn scalar_size(ty: &TypeExpr) -> Option<u64> {
    Some(match ty {
        TypeExpr::Bool | TypeExpr::Int { width: IntWidth::W8, .. } => 1,
        TypeExpr::Int { width: IntWidth::W16, .. } | TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
        TypeExpr::Int { width: IntWidth::W32, .. } | TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
        TypeExpr::Int { width: IntWidth::W64, .. } | TypeExpr::Float { width: FloatWidth::F64, .. } => 8,
        TypeExpr::Int { width: IntWidth::W128, .. } => 16,
        _ => return None,
    })
}

/// Tamaño y alineación del struct C de `tname` (relleno natural, registros anidados
/// incluidos), igual que `%struct.T` en LLVM y `typedef struct T` en C.
pub fn c_layout(m: &Module, tname: &str) -> Option<(u64, u64)> {
    let mut stack = vec![tname.to_string()];
    c_layout_rec(m, tname, &mut stack)
}

/// Bytes desde el principio del struct C de `tname` hasta la hoja `path`.
pub fn c_offset(m: &Module, tname: &str, path: &[String]) -> Option<u64> {
    let (field, rest) = path.split_first()?;
    let mut off = 0u64;
    for (f, fty) in &m.find_type(tname)?.fields {
        let (sz, al) = match fty {
            TypeExpr::Named(inner) => c_layout(m, inner)?,
            t => (scalar_size(t)?, scalar_size(t)?),
        };
        off = off.div_ceil(al) * al;
        if f == field {
            return match fty {
                TypeExpr::Named(inner) => Some(off + c_offset(m, inner, rest)?),
                _ => rest.is_empty().then_some(off),
            };
        }
        off += sz;
    }
    None
}

fn c_layout_rec(m: &Module, tname: &str, stack: &mut Vec<String>) -> Option<(u64, u64)> {
    let td = m.find_type(tname)?;
    let (mut off, mut align) = (0u64, 1u64);
    for (_, fty) in &td.fields {
        let (sz, al) = match fty {
            TypeExpr::Named(inner) => {
                if stack.contains(inner) {
                    return None;
                }
                stack.push(inner.clone());
                let r = c_layout_rec(m, inner, stack)?;
                stack.pop();
                r
            }
            t => {
                let s = scalar_size(t)?;
                (s, s)
            }
        };
        off = off.div_ceil(al) * al + sz;
        align = align.max(al);
    }
    Some((off.div_ceil(align) * align, align))
}

/// Tipos `record` que `tname` contiene directa o indirectamente, en orden en que deben
/// declararse (los de dentro antes), sin repetir y sin incluir `tname`.
pub fn nested_records(m: &Module, tname: &str) -> Vec<String> {
    let mut out = Vec::new();
    nested_into(m, tname, &mut out, &mut vec![tname.to_string()]);
    out
}

fn nested_into(m: &Module, tname: &str, out: &mut Vec<String>, stack: &mut Vec<String>) {
    let Some(td) = m.find_type(tname) else {
        return;
    };
    for (_, fty) in &td.fields {
        if let TypeExpr::Named(inner) = fty
            && !stack.contains(inner)
        {
            stack.push(inner.clone());
            nested_into(m, inner, out, stack);
            stack.pop();
            if !out.contains(inner) {
                out.push(inner.clone());
            }
        }
    }
}
