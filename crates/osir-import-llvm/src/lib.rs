//! `osir-import-llvm`: Importador mínimo de LLVM IR (`.ll`) a `OSIR-Core` Nivel L0.
//!
//! Regla conservadora fundamental (Sección 17 / `docs/04`):
//!   - Nunca inventa garantías inexistentes (`layout_free`, `disjoint`, `own`).
//!   - Toda memoria opaca (`ptr`) y llamada externa se encadena linealmente sobre `st<world>`.
//!   - Preserva semántica exacta: `double` -> `f64<ieee754>` (o `reassoc` solo si el LLVM IR lo declara),
//!     `i64` -> `i64<wrap>` (sin asumir `nsw` como `trap`).

use osir_core::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LLVM import error at line {}: {}", self.line, self.message)
    }
}

/// Importa un subconjunto de LLVM IR textual (`.ll`) a un `Module` de `OSIR-Core` en Nivel L0.
pub fn import_llvm_ir(module_name: &str, ll_src: &str) -> Result<Module, ImportError> {
    let mut module = Module::new(module_name.to_string(), 1);
    let lines: Vec<&str> = ll_src.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let raw = lines[i].trim();
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            i += 1;
            continue;
        }

        if line.starts_with("declare ") {
            if let Some(fdecl) = parse_declare(line, i + 1)? {
                module.foreigns.push(fdecl);
            }
            i += 1;
        } else if line.starts_with("define ") {
            let (fdecl, next_i) = parse_define(&mut module, &lines, i)?;
            module.functions.push(fdecl);
            i = next_i;
        } else {
            i += 1;
        }
    }

    Ok(module)
}

fn parse_declare(line: &str, line_no: usize) -> Result<Option<ForeignDecl>, ImportError> {
    // Ej: `declare void @c_audit_batch(i64)`
    let at_pos = match line.find('@') {
        Some(p) => p,
        None => return Ok(None),
    };
    let lparen = line[at_pos..].find('(').map(|p| at_pos + p).ok_or_else(|| ImportError {
        line: line_no,
        message: "missing '(' in declare".to_string(),
    })?;
    let rparen = line[lparen..].find(')').map(|p| lparen + p).ok_or_else(|| ImportError {
        line: line_no,
        message: "missing ')' in declare".to_string(),
    })?;

    let name = line[at_pos + 1..lparen].trim().to_string();
    let ret_str = line["declare ".len()..at_pos].trim();
    let params_str = line[lparen + 1..rparen].trim();

    let mut params = Vec::new();
    if !params_str.is_empty() {
        for (idx, part) in params_str.split(',').enumerate() {
            let ty = map_llvm_type(part.trim());
            params.push((format!("arg{idx}"), ty));
        }
    }
    // En L0 toda función externa recibe y devuelve `st<world>` y `eff<io>` conservadores.
    params.push(("s_w".to_string(), TypeExpr::StateToken("world".to_string())));
    params.push(("e_io".to_string(), TypeExpr::EffectToken(EffKind::Io)));

    let mut returns = Vec::new();
    if ret_str != "void" {
        returns.push(map_llvm_type(ret_str));
    }
    returns.push(TypeExpr::StateToken("world".to_string()));
    returns.push(TypeExpr::EffectToken(EffKind::Io));

    Ok(Some(ForeignDecl {
        abi: "C".to_string(),
        name,
        params,
        returns,
        span: Span { line: line_no, col: 1 },
    }))
}

fn parse_define(
    module: &mut Module,
    lines: &[&str],
    start: usize,
) -> Result<(FnDecl, usize), ImportError> {
    let header = lines[start].split(';').next().unwrap_or("").trim();
    let at_pos = header.find('@').ok_or_else(|| ImportError {
        line: start + 1,
        message: "missing '@' in define".to_string(),
    })?;
    let lparen = header[at_pos..].find('(').map(|p| at_pos + p).ok_or_else(|| ImportError {
        line: start + 1,
        message: "missing '(' in define".to_string(),
    })?;
    let rparen = header[lparen..].find(')').map(|p| lparen + p).ok_or_else(|| ImportError {
        line: start + 1,
        message: "missing ')' in define".to_string(),
    })?;

    let name = header[at_pos + 1..lparen].trim().to_string();
    let ret_str = header["define ".len()..at_pos]
        .split_whitespace()
        .last()
        .unwrap_or("void");
    let params_str = header[lparen + 1..rparen].trim();

    let mut params = Vec::new();
    if !params_str.is_empty() {
        for (idx, part) in params_str.split(',').enumerate() {
            let toks: Vec<&str> = part.split_whitespace().collect();
            if toks.is_empty() {
                continue;
            }
            let ty = map_llvm_type(toks[0]);
            let pname = toks
                .last()
                .and_then(|s| s.strip_prefix('%'))
                .map(|s| format!("p_{s}"))
                .unwrap_or_else(|| format!("p_{idx}"));
            params.push((pname, ty));
        }
    }
    // Token lineal conservador de nivel L0 (`st<world>`).
    params.push(("s_w".to_string(), TypeExpr::StateToken("world".to_string())));

    let mut returns = Vec::new();
    if ret_str != "void" {
        returns.push((Some("res".to_string()), map_llvm_type(ret_str)));
    }
    returns.push((Some("s_w'".to_string()), TypeExpr::StateToken("world".to_string())));

    let mut nodes = Vec::new();
    let mut ret_val: Option<Expr> = None;
    let mut i = start + 1;

    while i < lines.len() {
        let line = lines[i].split(';').next().unwrap_or("").trim();
        i += 1;
        if line == "}" {
            break;
        }
        if line.is_empty() || line.ends_with(':') {
            continue;
        }

        if let Some(rest) = line.strip_prefix("ret ") {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() >= 2 {
                ret_val = Some(parse_llvm_operand(toks[1]));
            }
            continue;
        }

        if let Some((lhs_raw, rhs_raw)) = line.split_once('=') {
            let lhs = lhs_raw.trim().to_string();
            let rhs = rhs_raw.trim();
            let toks: Vec<&str> = rhs.split_whitespace().collect();
            if toks.is_empty() {
                continue;
            }
            let op = toks[0];
            let has_reassoc = toks.contains(&"reassoc");
            let sem = if op.starts_with('f') {
                Some(OpSem::Float(if has_reassoc {
                    FloatSem::Reassoc { ulp: 4 }
                } else {
                    FloatSem::Ieee754
                }))
            } else {
                Some(OpSem::Int(IntSem::Wrap))
            };

            // Buscar los dos últimos operandos separados por coma: `fmul double %a, %b`
            if let Some((left_part, right_part)) = rhs.rsplit_once(',') {
                let lhs_op = left_part.split_whitespace().last().unwrap_or("0");
                let rhs_op = right_part.split_whitespace().next().unwrap_or("0");
                let osir_op = match op {
                    "fmul" => "f64.mul",
                    "fadd" => "f64.add",
                    "fsub" => "f64.sub",
                    "fdiv" => "f64.div",
                    "add" => "i64.add",
                    "sub" => "i64.sub",
                    "mul" => "i64.mul",
                    other => other,
                };
                let nid = module.alloc_node(Node {
                    bindings: vec![lhs],
                    kind: NodeKind::PrimOp {
                        name: osir_op.to_string(),
                        sem,
                        args: vec![parse_llvm_operand(lhs_op), parse_llvm_operand(rhs_op)],
                    },
                    span: Span { line: i, col: 1 },
                });
                nodes.push(nid);
            }
        }
    }

    let mut ret_exprs = Vec::new();
    if let Some(rv) = ret_val {
        ret_exprs.push(rv);
    }
    ret_exprs.push(Expr::Var("s_w".to_string()));

    let body = module.alloc_region(Region {
        nodes,
        hints: Vec::new(),
        term: Terminator::Return(ret_exprs),
        term_at: Default::default(),
    });

    Ok((
        FnDecl {
            name,
            region_params: Vec::new(),
            params,
            returns,
            where_clauses: Vec::new(),
            body,
            span: Span {
                line: start + 1,
                col: 1,
            },
        },
        i,
    ))
}

fn parse_llvm_operand(tok: &str) -> Expr {
    let clean = tok.trim_end_matches(',');
    if let Some(stripped) = clean.strip_prefix('%') {
        // Los parámetros de función se prefijan con `p_` si no están en SSA local;
        // los temporales `%t` se mantienen como `%t`.
        if stripped.chars().all(|c| c.is_ascii_alphabetic() || c == '_') {
            Expr::Var(format!("p_{stripped}"))
        } else {
            Expr::Var(clean.to_string())
        }
    } else if let Ok(u) = clean.parse::<u64>() {
        Expr::Lit(Literal::UInt(u), Some(TypeExpr::u64_wrap()))
    } else if let Ok(f) = clean.parse::<f64>() {
        Expr::Lit(Literal::Float(f), Some(TypeExpr::f64_ieee()))
    } else {
        Expr::Var(clean.to_string())
    }
}

fn map_llvm_type(ty: &str) -> TypeExpr {
    match ty {
        "void" => TypeExpr::Unit,
        "i1" => TypeExpr::Bool,
        "i8" => TypeExpr::Int {
            signed: false,
            width: IntWidth::W8,
            sem: IntSem::Wrap,
        },
        "i32" => TypeExpr::Int {
            signed: true,
            width: IntWidth::W32,
            sem: IntSem::Wrap,
        },
        "i64" => TypeExpr::Int {
            signed: true,
            width: IntWidth::W64,
            sem: IntSem::Wrap,
        },
        "float" => TypeExpr::Float {
            width: FloatWidth::F32,
            sem: FloatSem::Ieee754,
        },
        "double" => TypeExpr::Float {
            width: FloatWidth::F64,
            sem: FloatSem::Ieee754,
        },
        "ptr" => TypeExpr::Opaque("llvm_ptr".to_string()),
        _ => TypeExpr::Opaque(ty.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_llvm_ir_to_l0_osir() {
        let ll = r#"
; Simple LLVM IR function + external C declaration
declare void @c_log(i64)

define double @weighted_sum(double %a, double %b) {
entry:
  %0 = fmul double %a, %b
  %1 = fadd double %0, 1.0
  ret double %1
}
"#;
        let m = import_llvm_ir("imported.c_lib", ll).expect("import llvm");
        assert_eq!(m.foreigns.len(), 1);
        assert_eq!(m.foreigns[0].name, "c_log");
        assert_eq!(m.functions.len(), 1);
        assert_eq!(m.functions[0].name, "weighted_sum");
        assert_eq!(m.functions[0].params.len(), 3); // a, b, s_w (L0 conservative)
        let printed = print_module(&m);
        assert!(printed.contains("st<world>"));
        assert!(printed.contains("f64.mul<ieee754>"));
    }
}
