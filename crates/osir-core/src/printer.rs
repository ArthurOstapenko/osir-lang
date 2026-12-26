//! Pretty-printer canónico para OSIR-Core v1.

use crate::ir::*;
use std::fmt::Write;

pub fn print_module(m: &Module) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "module {} v{}\n", m.name, m.version);
    for t in &m.types {
        let mode = match t.layout {
            LayoutMode::LayoutFree => "layout_free",
            LayoutMode::ReprC => "repr_c",
        };
        let _ = writeln!(out, "type {} = record<{}> {{", t.name, mode);
        for (fname, fty) in &t.fields {
            let _ = writeln!(out, "  {}: {},", fname, fmt_type(fty));
        }
        let _ = writeln!(out, "}}\n");
    }
    for f in &m.foreigns {
        let params: Vec<String> = f
            .params
            .iter()
            .map(|(n, t)| format!("{}: {}", n, fmt_type(t)))
            .collect();
        let rets: Vec<String> = f.returns.iter().map(fmt_type).collect();
        let _ = writeln!(
            out,
            "foreign \"{}\" fn {}({}) -> ({})\n",
            f.abi,
            f.name,
            params.join(", "),
            rets.join(", ")
        );
    }
    for func in &m.functions {
        let rparams = if func.region_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", func.region_params.join(", "))
        };
        let params: Vec<String> = func
            .params
            .iter()
            .map(|(n, t)| format!("{}: {}", n, fmt_type(t)))
            .collect();
        let rets: Vec<String> = func
            .returns
            .iter()
            .map(|(n, t)| match n {
                Some(name) => format!("{}: {}", name, fmt_type(t)),
                None => fmt_type(t),
            })
            .collect();
        let _ = writeln!(
            out,
            "fn {}{}({}) -> ({})",
            func.name,
            rparams,
            params.join(", "),
            rets.join(", ")
        );
        if !func.where_clauses.is_empty() {
            let _ = writeln!(out, "where");
            for (i, w) in func.where_clauses.iter().enumerate() {
                let sep = if i + 1 == func.where_clauses.len() { "" } else { "," };
                let _ = writeln!(out, "  {}{}", fmt_where(w), sep);
            }
        }
        print_region(m, func.body, 0, &mut out);
        let _ = writeln!(out);
    }
    out
}

/// Un nodo tal como se escribe en el fuente, con sus subregiones.
pub fn fmt_node(m: &Module, nid: NodeId) -> String {
    let mut out = String::new();
    print_node(m, nid, 0, &mut out);
    // `print_region` sangra también la llave de una región que sigue a su cabecera.
    let lineas = out.lines().map(|l| match l.strip_suffix('{') {
        Some(cabecera) if !cabecera.trim().is_empty() => format!("{} {{", cabecera.trim_end()),
        _ => l.to_string(),
    });
    lineas.collect::<Vec<_>>().join("\n")
}

fn print_node(m: &Module, nid: NodeId, indent: usize, out: &mut String) {
    let node = m.node(nid);
    let lhs = if node.bindings.len() == 1 {
        node.bindings[0].clone()
    } else {
        format!("({})", node.bindings.join(", "))
    };
    let _ = write!(out, "{lhs} = ");
    print_node_kind(m, &node.kind, indent, out);
}

fn print_region(m: &Module, rid: RegionId, indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    let inner = "  ".repeat(indent + 1);
    let _ = writeln!(out, "{pad}{{");
    let reg = m.region(rid);
    for h in &reg.hints {
        let _ = writeln!(out, "{inner}{}", fmt_hint(h));
    }
    for &nid in &reg.nodes {
        let _ = write!(out, "{inner}");
        print_node(m, nid, indent + 1, out);
        let _ = writeln!(out);
    }
    match &reg.term {
        Terminator::Return(es) => {
            let list: Vec<String> = es.iter().map(fmt_expr).collect();
            let _ = writeln!(out, "{inner}return ({})", list.join(", "));
        }
        Terminator::Yield(items) => {
            let list: Vec<String> = items
                .iter()
                .map(|(k, e)| match k {
                    Some(name) => format!("{} = {}", name, fmt_expr(e)),
                    None => fmt_expr(e),
                })
                .collect();
            let _ = writeln!(out, "{inner}yield ({})", list.join(", "));
        }
    }
    let _ = write!(out, "{pad}}}");
}

/// `f<R, ...>(x, ...) lend(%s, ...)`.
fn print_call(callee: &str, region_args: &[String], args: &[Expr], lend: &[Expr], out: &mut String) {
    let list = |es: &[Expr]| es.iter().map(fmt_expr).collect::<Vec<_>>().join(", ");
    let r = if region_args.is_empty() { String::new() } else { format!("<{}>", region_args.join(", ")) };
    let _ = write!(out, "{callee}{r}({})", list(args));
    if !lend.is_empty() {
        let _ = write!(out, " lend({})", list(lend));
    }
}

fn print_node_kind(m: &Module, kind: &NodeKind, indent: usize, out: &mut String) {
    match kind {
        NodeKind::Const { lit, ty } => {
            let _ = write!(out, "{}:{}", fmt_lit(lit), fmt_type(ty));
        }
        NodeKind::PrimOp { name, sem, args } => {
            let s = match sem {
                Some(OpSem::Int(i)) => format!("<{}>", fmt_int_sem(*i)),
                Some(OpSem::Float(f)) => format!("<{}>", fmt_float_sem(*f)),
                None => String::new(),
            };
            let a: Vec<String> = args.iter().map(fmt_expr).collect();
            let _ = write!(out, "{name}{s}({})", a.join(", "));
        }
        NodeKind::FieldGet { base, field } => {
            let _ = write!(out, "{}.{}", fmt_expr(base), field);
        }
        NodeKind::SliceLen { slice } => {
            let _ = write!(out, "slice.len({})", fmt_expr(slice));
        }
        NodeKind::SliceSub { slice, at, len } => {
            let _ = write!(out, "slice.sub({}, {}, {})", fmt_expr(slice), fmt_expr(at), fmt_expr(len));
        }
        NodeKind::Load {
            region,
            slice,
            index,
            state,
        } => {
            let _ = write!(
                out,
                "load<{region}>({}, {}, {})",
                fmt_expr(slice),
                fmt_expr(index),
                fmt_expr(state)
            );
        }
        NodeKind::Store {
            region,
            slice,
            index,
            value,
            state,
        } => {
            let _ = write!(
                out,
                "store<{region}>({}, {}, {}, {})",
                fmt_expr(slice),
                fmt_expr(index),
                fmt_expr(value),
                fmt_expr(state)
            );
        }
        NodeKind::RegionAlloc {
            region,
            len,
            elem_ty,
        } => {
            let _ = write!(
                out,
                "region.alloc<{region}>({}, {})",
                fmt_expr(len),
                fmt_type(elem_ty)
            );
        }
        NodeKind::RegionEscape {
            from_region,
            state,
            world_state,
        } => {
            let _ = write!(
                out,
                "region.escape({from_region} -> world, {}, {})",
                fmt_expr(state),
                fmt_expr(world_state)
            );
        }
        NodeKind::RegionSplit {
            region,
            left,
            right,
            slice,
            at,
            state,
        } => {
            let _ = write!(
                out,
                "region.split<{region} -> {left}, {right}>({}, {}, {})",
                fmt_expr(slice),
                fmt_expr(at),
                fmt_expr(state)
            );
        }
        NodeKind::RegionFreeze {
            region,
            frozen,
            slice,
            state,
        } => {
            let _ = write!(
                out,
                "region.freeze<{region} -> {frozen}>({}, {})",
                fmt_expr(slice),
                fmt_expr(state)
            );
        }
        NodeKind::RegionBytes { region, data } => {
            let _ = write!(out, "region.bytes<{region}>(\"");
            for &c in data {
                let _ = match c {
                    b'"' | b'\\' => write!(out, "\\{}", c as char),
                    b'\n' => write!(out, "\\n"),
                    b' '..=b'~' => write!(out, "{}", c as char),
                    _ => write!(out, "\\x{c:02x}"),
                };
            }
            out.push_str("\")");
        }
        NodeKind::RegionView { region, view, elem_ty, slice, state } => {
            let (t, x, s) = (fmt_type(elem_ty), fmt_expr(slice), fmt_expr(state));
            let _ = write!(out, "region.view<{region} -> {view}, {t}>({x}, {s})");
        }
        NodeKind::RegionUnview { view, region, state } => {
            let _ = write!(out, "region.unview<{view} -> {region}>({})", fmt_expr(state));
        }
        NodeKind::RegionJoin {
            left,
            right,
            region,
            left_state,
            right_state,
        } => {
            let _ = write!(
                out,
                "region.join<{left}, {right} -> {region}>({}, {})",
                fmt_expr(left_state),
                fmt_expr(right_state)
            );
        }
        NodeKind::AtomicRmw {
            op,
            region,
            ord,
            slice,
            index,
            value,
            state,
        } => {
            let _ = write!(
                out,
                "atomic.{}<{region}, {}>({}, {}, {}, {})",
                op.name(),
                ord.name(),
                fmt_expr(slice),
                fmt_expr(index),
                fmt_expr(value),
                fmt_expr(state)
            );
        }
        NodeKind::AtomicCas {
            region,
            ord,
            slice,
            index,
            expected,
            new,
            state,
        } => {
            let _ = write!(
                out,
                "atomic.cas<{region}, {}>({}, {}, {}, {}, {})",
                ord.name(),
                fmt_expr(slice),
                fmt_expr(index),
                fmt_expr(expected),
                fmt_expr(new),
                fmt_expr(state)
            );
        }
        NodeKind::Gamma {
            cond,
            then_region,
            else_region,
        } => {
            let _ = write!(out, "gamma({}, then = ", fmt_expr(cond));
            print_region(m, *then_region, indent, out);
            let _ = write!(out, ", else = ");
            print_region(m, *else_region, indent, out);
            let _ = write!(out, ")");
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
            let mut seg = match spans {
                Some(e) => format!("spans = {}, ", fmt_expr(e)),
                None => String::new(),
            };
            if let Some((l, j)) = segment {
                seg.push_str(&format!("segment = ({}, {j}), ", fmt_expr(l)));
            }
            let (init, accs) = if let ([e], [a]) = (inits.as_slice(), acc_vars.as_slice()) {
                (fmt_expr(e), a.clone())
            } else {
                (
                    format!("({})", inits.iter().map(fmt_expr).collect::<Vec<_>>().join(", ")),
                    format!("({})", acc_vars.join(", ")),
                )
            };
            let _ = write!(
                out,
                "theta_seq<{in_region}, {out_region}>(in = ({}, {}), out = ({}, {}), {seg}init = {init}) |{idx_var}, {accs}, {elem_var}| ",
                fmt_expr(in_slice),
                fmt_expr(in_state),
                fmt_expr(out_slice),
                fmt_expr(out_state),
            );
            print_region(m, *body, indent, out);
        }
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
            let _ = write!(
                out,
                "par_map<{in_region}, {out_region}>(in = ({}, {}), out = ({}, {})) |{idx_var}, {elem_var}| ",
                fmt_expr(in_slice),
                fmt_expr(in_state),
                fmt_expr(out_slice),
                fmt_expr(out_state),
            );
            print_region(m, *body, indent, out);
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
            let _ = write!(
                out,
                "par_compact<{in_region}, {out_region}>(in = ({}, {}), out = ({}, {})) |{idx_var}, {elem_var}| ",
                fmt_expr(in_slice),
                fmt_expr(in_state),
                fmt_expr(out_slice),
                fmt_expr(out_state),
            );
            print_region(m, *body, indent, out);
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
            let _ = write!(
                out,
                "par_map_reduce<{in_region}, {out_region}, {}, {}>(in = ({}, {}), out = ({}, {}), init = {}) |{idx_var}, {elem_var}| ",
                fmt_reduce_op(*op),
                fmt_type(acc_ty),
                fmt_expr(in_slice),
                fmt_expr(in_state),
                fmt_expr(out_slice),
                fmt_expr(out_state),
                fmt_expr(init),
            );
            print_region(m, *body, indent, out);
        }
        NodeKind::ParFor {
            out_region,
            out_slice,
            out_state,
            idx_var,
            body,
        } => {
            let _ = write!(
                out,
                "par_for<{out_region}>(out = ({}, {})) |{idx_var}| ",
                fmt_expr(out_slice),
                fmt_expr(out_state),
            );
            print_region(m, *body, indent, out);
        }
        NodeKind::ParBlocks { count, outs, idx_var, body } => {
            let list = |f: &dyn Fn(&BlockOut) -> String| outs.iter().map(f).collect::<Vec<_>>().join(", ");
            let regions = list(&|o| format!("{} -> {}", o.region, o.block));
            let args = list(&|o| format!("({}, {}, {})", fmt_expr(&o.slice), fmt_expr(&o.state), fmt_expr(&o.size)));
            let args = if outs.len() == 1 { args } else { format!("({args})") };
            let vars = list(&|o| format!("({}, {})", o.slice_var, o.state_var));
            let _ = write!(out, "par_blocks<{regions}>(count = {}, out = {args}) |{idx_var}, {vars}| ", fmt_expr(count));
            print_region(m, *body, indent, out);
        }
        NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
            let (init, accs) = if let ([e], [a]) = (inits.as_slice(), acc_vars.as_slice()) {
                (fmt_expr(e), a.clone())
            } else {
                (
                    format!("({})", inits.iter().map(fmt_expr).collect::<Vec<_>>().join(", ")),
                    format!("({})", acc_vars.join(", ")),
                )
            };
            let _ = write!(out, "theta_while(max = {}, init = {init}) |{idx_var}, {accs}| ", fmt_expr(max));
            print_region(m, *body, indent, out);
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
            let lend = if lend.is_empty() {
                String::new()
            } else {
                format!(" lend({})", lend.iter().map(fmt_expr).collect::<Vec<_>>().join(", "))
            };
            let _ = write!(
                out,
                "fold<{}, {}>({}..{}, init = {}){lend} |{idx_var}| ",
                fmt_reduce_op(*op),
                fmt_type(acc_ty),
                fmt_expr(start),
                fmt_expr(end),
                fmt_expr(init),
            );
            print_region(m, *body, indent, out);
        }
        NodeKind::Contract {
            tag,
            pred,
            fast,
            fallback,
            cert,
        } => {
            let t = match tag {
                EpistemicTag::Claim => "claim",
                EpistemicTag::Guarded => "guarded",
                EpistemicTag::Proven => "proven",
            };
            let _ = write!(out, "contract<{t}>(pred = {}, fast = ", fmt_pred(pred));
            print_region(m, *fast, indent, out);
            let _ = write!(out, ", fallback = ");
            print_region(m, *fallback, indent, out);
            if let Some(c) = cert {
                let _ = write!(out, ", cert = \"{c}\"");
            }
            let _ = write!(out, ")");
        }
        NodeKind::Alt { branches, equiv, select } => {
            let _ = write!(out, "alt(");
            for (i, b) in branches.iter().enumerate() {
                if i > 0 {
                    let _ = write!(out, ", ");
                }
                print_region(m, *b, indent, out);
            }
            let eq = match equiv {
                EquivScheme::LayoutFreeEquiv => "layout_free_equiv".to_string(),
                EquivScheme::LoopFusion => "loop_fusion".to_string(),
                EquivScheme::SmtCert(c) => format!("smt_cert(\"{c}\")"),
            };
            let _ = write!(out, " | equiv = {eq}");
            if let Some(sel) = select {
                let _ = write!(out, ", select = {}", fmt_alt_select(sel));
            }
            let _ = write!(out, ")");
        }
        NodeKind::Variant { arms, otherwise, once } => {
            let _ = write!(out, "variant(");
            for (c, r) in arms {
                let _ = write!(out, "when {} => ", fmt_bool(c));
                print_region(m, *r, indent, out);
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "else => ");
            print_region(m, *otherwise, indent, out);
            let _ = write!(out, " | select = {})", if *once { "once" } else { "per_call" });
        }
        NodeKind::ForeignCall { abi, callee, region_args, args, lend } => {
            let _ = write!(out, "foreign.call \"{abi}\" ");
            print_call(callee, region_args, args, lend, out);
        }
        NodeKind::Io { op, regions, args } => {
            let a: Vec<String> = args.iter().map(fmt_expr).collect();
            let sep = if *op == IoOp::Stream { ", " } else { " -> " };
            let r = if regions.is_empty() { String::new() } else { format!("<{}>", regions.join(sep)) };
            let _ = write!(out, "io.{}{r}({})", op.name(), a.join(", "));
        }
        NodeKind::Call {
            callee,
            region_args,
            args,
            lend,
        } => {
            out.push_str("call ");
            print_call(callee, region_args, args, lend, out);
        }
        NodeKind::Cast { target_ty, value } => {
            let _ = write!(out, "cast<{}>({})", fmt_type(target_ty), fmt_expr(value));
        }
    }
}

/// Una pista tal como se escribe en el fuente (sin sangría ni salto de línea).
pub fn fmt_hint(h: &Hint) -> String {
    match h {
        Hint::Strategy { rule, .. } => format!(
            "hint.strategy(cpu = {}, dim = {}, rows = {})",
            rule.strategy.name(),
            rule.dim,
            rule.rows
        ),
        Hint::Prefetch { slice, distance, .. } => format!("hint.prefetch({slice}, {distance})"),
        Hint::TypicalRange { expr, lo, hi, .. } => {
            format!("hint.typical_range({}, {lo}..{hi})", fmt_expr(expr))
        }
        Hint::Volume { expr, lo, hi, typical, name, .. } => {
            let t = typical.map(|t| format!(", typical = {t}")).unwrap_or_default();
            let n = name.as_ref().map(|n| format!(", name = \"{n}\"")).unwrap_or_default();
            format!("hint.volume({}, {lo}..{hi}{t}{n})", fmt_expr(expr))
        }
        Hint::Selectivity { field, prob, .. } => format!("hint.selectivity({field}, {prob})"),
        Hint::Likely { expr, prob, .. } => format!("hint.likely({}, {prob})", fmt_expr(expr)),
        Hint::Inline { .. } => "hint.inline()".into(),
    }
}

pub fn fmt_type(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Unit => "unit".to_string(),
        TypeExpr::Bool => "bool".to_string(),
        TypeExpr::Int { signed, width, sem } => {
            let p = if *signed { "i" } else { "u" };
            let w = match width {
                IntWidth::W8 => "8",
                IntWidth::W16 => "16",
                IntWidth::W32 => "32",
                IntWidth::W64 => "64",
                IntWidth::W128 => "128",
            };
            format!("{p}{w}<{}>", fmt_int_sem(*sem))
        }
        TypeExpr::Float { width, sem } => {
            let w = match width {
                FloatWidth::F16 => "16",
                FloatWidth::F32 => "32",
                FloatWidth::F64 => "64",
            };
            format!("f{w}<{}>", fmt_float_sem(*sem))
        }
        TypeExpr::Slice { region, cap, elem } => {
            format!("slice<{region}, {}, {}>", fmt_cap(*cap), fmt_type(elem))
        }
        TypeExpr::StateToken(r) => format!("st<{r}>"),
        TypeExpr::EffectToken(e) => {
            let s = match e {
                EffKind::Io => "io",
                EffKind::Atomic => "atomic",
                EffKind::Runtime => "runtime",
                EffKind::Unwind => "unwind",
                EffKind::Unsafe => "unsafe",
            };
            format!("eff<{s}>")
        }
        TypeExpr::Opaque(abi) => format!("opaque<\"{abi}\">"),
        TypeExpr::Named(n) => n.clone(),
    }
}

fn fmt_int_sem(s: IntSem) -> &'static str {
    match s {
        IntSem::Wrap => "wrap",
        IntSem::Trap => "trap",
        IntSem::Sat => "sat",
    }
}

fn fmt_float_sem(s: FloatSem) -> String {
    match s {
        FloatSem::Ieee754 => "ieee754".to_string(),
        FloatSem::Reassoc { ulp } => format!("reassoc(ulp={ulp})"),
        FloatSem::Approx { eps } => format!("approx(eps={eps})"),
    }
}

fn fmt_cap(c: CapMode) -> &'static str {
    match c {
        CapMode::Own => "own",
        CapMode::Mut => "mut",
        CapMode::Shr => "shr",
        CapMode::Atomic(AtomicOrd::Relaxed) => "atomic(relaxed)",
        CapMode::Atomic(AtomicOrd::Acq) => "atomic(acq)",
        CapMode::Atomic(AtomicOrd::Rel) => "atomic(rel)",
        CapMode::Atomic(AtomicOrd::AcqRel) => "atomic(acq_rel)",
        CapMode::Atomic(AtomicOrd::SeqCst) => "atomic(seq_cst)",
    }
}

pub fn fmt_where(w: &WhereClause) -> String {
    match w {
        WhereClause::Index { index, slice } => format!("{index} < len({slice})"),
        WhereClause::Nonzero(v) => format!("{v} != 0"),
        WhereClause::Disjoint(a, b) => format!("disjoint({a}, {b})"),
        WhereClause::Subregion(a, b) => format!("subregion({a}, {b})"),
        WhereClause::Compress { region, codec } => format!("compress({region}, {codec})"),
        WhereClause::LenCmp { left, op, right } => {
            let r = match right {
                LenExpr::LenOf(s) => format!("len({s})"),
                LenExpr::Const(c) => c.to_string(),
            };
            format!("len({left}) {} {r}", fmt_cmp(*op))
        }
    }
}

fn fmt_cmp(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "==",
        CmpOp::Ne => "!=",
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
    }
}

fn fmt_reduce_op(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Add => "+",
        ReduceOp::Mul => "*",
        ReduceOp::Min => "min",
        ReduceOp::Max => "max",
        ReduceOp::BitAnd => "bitand",
        ReduceOp::BitOr => "bitor",
        ReduceOp::BitXor => "bitxor",
    }
}

/// `if c1 then i1 else ... else d`.
pub fn fmt_alt_select(sel: &AltSelect) -> String {
    let mut s = String::new();
    for (c, i) in &sel.arms {
        let _ = write!(s, "if {} then {i} else ", fmt_bool(c));
    }
    let _ = write!(s, "{}", sel.default);
    s
}

fn fmt_pred(p: &PredExpr) -> String {
    match p {
        PredExpr::ForAll {
            var,
            start,
            end,
            body,
        } => format!(
            "forall {var} in {}..{}: {}",
            fmt_expr(start),
            fmt_expr(end),
            fmt_bool(body)
        ),
        PredExpr::Bool(b) => fmt_bool(b),
    }
}

pub fn fmt_bool(b: &BoolExpr) -> String {
    match b {
        BoolExpr::And(l, r) => format!("({} & {})", fmt_bool(l), fmt_bool(r)),
        BoolExpr::Or(l, r) => format!("({} | {})", fmt_bool(l), fmt_bool(r)),
        BoolExpr::Not(x) => format!("!{}", fmt_bool(x)),
        BoolExpr::Cmp { left, op, right } => {
            format!("({} {} {})", fmt_expr(left), fmt_cmp(*op), fmt_expr(right))
        }
        BoolExpr::Prim { name, args } => {
            let a: Vec<String> = args.iter().map(fmt_expr).collect();
            format!("{name}({})", a.join(", "))
        }
    }
}

pub fn fmt_expr(e: &Expr) -> String {
    match e {
        Expr::Var(s) => s.clone(),
        Expr::Lit(l, Some(t)) => format!("{}:{}", fmt_lit(l), fmt_type(t)),
        Expr::Lit(l, None) => fmt_lit(l),
        Expr::Index(b, i) => format!("{}[{}]", fmt_expr(b), fmt_expr(i)),
        Expr::Field(b, f) => format!("{}.{}", fmt_expr(b), f),
    }
}

fn fmt_lit(l: &Literal) -> String {
    match l {
        Literal::Bool(b) => b.to_string(),
        Literal::UInt(u) => u.to_string(),
        Literal::Float(f) => {
            if f.fract() == 0.0 {
                format!("{f:.1}")
            } else {
                f.to_string()
            }
        }
    }
}
