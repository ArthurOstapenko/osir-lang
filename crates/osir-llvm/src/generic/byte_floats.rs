//! `fold<+, f32<reassoc>> { cast(a) · x }` dentro de una suma por grupos ([`staged`](super::staged)),
//! con `a` un byte leído seguido (o la mitad de uno) y `x` leído seguido como `f32`.
//!
//! LLVM extiende por separado cada mitad del byte y suma cada grupo hasta dejar un número. Aquí
//! se extiende el byte una vez, que sirve para los dos grupos que lo comparten, y cada grupo
//! deja un registro de sumas: [`Em::sum_lanes`] las junta de ocho en ocho.
use super::byte_dots::{Lane, LaneSums, Step};
use super::*;

const LANES: u64 = 8;

pub(super) struct ByteFloat {
    a: Lane,
    x: Rc<SliceV>,
    base: String,
    /// Marcas del producto.
    mul: &'static str,
    turns: u64,
}

impl Em<'_> {
    pub(super) fn byte_float_of(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), (init, turns): (&Expr, Option<u64>), body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<ByteFloat> {
        #[cfg(target_arch = "x86_64")]
        let wide = crate::arch::is_x86_64() && std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let wide = false;
        let turns = turns.filter(|n| wide && *n > 0 && n % LANES == 0)?;
        if b.lane_sums != LaneSums::Wanted
            || op != ReduceOp::Add
            || !matches!(acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. } })
            || !matches!(init, Expr::Lit(lit, _) if fmt_llvm_lit(lit, acc_ty).as_deref() == Some("0x0000000000000000"))
            || b.spec.is_some()
            || b.defer.is_some()
        {
            return None;
        }
        let reg = self.module.region(body);
        let mut defs: HashMap<&str, &NodeKind> = HashMap::new();
        let mut reads = Vec::new();
        for &n in &reg.nodes {
            let n = self.module.node(n);
            // Nada más puede parar ni leer: solo cuentas.
            let pure = match &n.kind {
                NodeKind::Const { .. } => true,
                NodeKind::PrimOp { sem, .. } => matches!(sem, None | Some(OpSem::Int(IntSem::Wrap) | OpSem::Float(_))),
                NodeKind::Cast { target_ty, .. } => matches!(target_ty, TypeExpr::Int { sem: IntSem::Wrap, .. } | TypeExpr::Float { .. }),
                _ => false,
            };
            if !pure {
                return None;
            }
            for_each_expr_in_kind(&n.kind, &mut |e| index_pairs(e, &mut reads));
            defs.insert(n.bindings.first()?, &n.kind);
        }
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, Expr::Var(p))] = items.as_slice() else { return None };
        let NodeKind::PrimOp { name, args, sem: Some(OpSem::Float(sem)) } = defs.get(p.as_str())? else { return None };
        let [u, v] = args.as_slice() else { return None };
        if name != "f32.mul" || reads.len() != 2 {
            return None;
        }
        let f32s = |ty: &TypeExpr| matches!(ty, TypeExpr::Float { width: FloatWidth::F32, .. });
        let byte = |e: &Expr| match e {
            Expr::Var(v) => match defs.get(v.as_str())? {
                NodeKind::Cast { target_ty, value } if f32s(target_ty) => self.byte_lane(b, value, &defs, idx_var, hoists, 0),
                _ => None,
            },
            _ => None,
        };
        let float = |e: &Expr| {
            let e = match e {
                Expr::Var(v) => match defs.get(v.as_str())? {
                    NodeKind::Cast { target_ty, value } if f32s(target_ty) => value,
                    _ => return None,
                },
                e => e,
            };
            let Expr::Index(s, x) = e else { return None };
            let (Expr::Var(s), Expr::Var(x)) = (&**s, &**x) else { return None };
            let V::Slice(sv) = b.vals.get(s)? else { return None };
            if !f32s(&sv.elem) || !matches!(sv.mem, Mem::Scalar(_)) || sv.atomic.is_some() {
                return None;
            }
            Some((sv.clone(), hoisted_base(hoists, sv, x, idx_var)?))
        };
        let (a, (x, base)) = byte(u).zip(float(v)).or_else(|| byte(v).zip(float(u)))?;
        Some(ByteFloat { a, x, base, mul: fp_flags(*sem), turns })
    }

    /// El registro con las sumas parciales de los ocho carriles.
    pub(super) fn gen_byte_float(&mut self, b: &mut Body, d: &ByteFloat, acc_ty: &TypeExpr, hoists: &[(Rc<SliceV>, Hoist)], body: RegionId) -> LResult<String> {
        let TypeExpr::Float { sem, .. } = acc_ty else { return Err(self.err("byte sum")) };
        let (Mem::Scalar(ap), Mem::Scalar(xp)) = (&d.a.slice.mem, &d.x.mem) else { return Err(self.err("byte sum")) };
        self.hoist_checks(b, "0", &d.turns.to_string(), hoists, body);
        b.pending.retain(|(_, _, r)| *r != body);
        let k = self.id();
        let mut n = 0;
        let mut line = |b: &mut Body, op: String| {
            n += 1;
            let r = format!("%bf{k}.{n}");
            emit(b, format!("{r} = {op}"));
            r
        };
        let (iv, fv) = (format!("<{LANES} x i32>"), format!("<{LANES} x float>"));
        let all = |x: &str| format!("<{}>", vec![format!("i32 {x}"); LANES as usize].join(", "));
        let mut steps = Vec::new();
        for s in &d.a.steps {
            steps.push(match s {
                Step::ShrLit(k) => ("lshr", all(&k.to_string())),
                Step::And(m) => ("and", all(&m.to_string())),
                Step::Add(c) => ("add", all(&c.to_string())),
                Step::ShrVar(r) => {
                    let m = line(b, format!("and i32 {r}, 31"));
                    let one = line(b, format!("insertelement {iv} poison, i32 {m}, i32 0"));
                    ("lshr", line(b, format!("shufflevector {iv} {one}, {iv} poison, <{LANES} x i32> zeroinitializer")))
                }
            });
        }
        let ap = line(b, format!("getelementptr inbounds i8, ptr {ap}, i64 {}", d.a.base));
        let xp = line(b, format!("getelementptr inbounds float, ptr {xp}, i64 {}", d.base));
        let mut acc = "zeroinitializer".to_string();
        for at in (0..d.turns).step_by(LANES as usize) {
            let p = line(b, format!("getelementptr inbounds i8, ptr {ap}, i64 {at}"));
            let v = line(b, format!("load <{LANES} x i8>, ptr {p}, align 1"));
            let mut v = line(b, format!("{} <{LANES} x i8> {v} to {iv}", if d.a.signed { "sext" } else { "zext" }));
            for (op, y) in &steps {
                v = line(b, format!("{op} {iv} {v}, {y}"));
            }
            let f = line(b, format!("sitofp {iv} {v} to {fv}"));
            let p = line(b, format!("getelementptr inbounds float, ptr {xp}, i64 {at}"));
            let x = line(b, format!("load {fv}, ptr {p}, align 4"));
            let m = line(b, format!("fmul {}{fv} {f}, {x}", d.mul));
            acc = line(b, format!("fadd {}{fv} {acc}, {m}", fp_flags(*sem)));
        }
        b.lane_sums = LaneSums::Given(LANES);
        Ok(acc)
    }
}

/// Lo que se suma al índice del bucle en `s[x]`, si sus límites ya se comprueban fuera.
pub(super) fn hoisted_base(hoists: &[(Rc<SliceV>, Hoist)], s: &SliceV, x: &str, idx_var: &str) -> Option<String> {
    hoists.iter().filter(|(h, _)| h.name == s.name).find_map(|(_, h)| match h {
        Hoist::Iv if x == idx_var => Some("0".to_string()),
        Hoist::Off { base, var, .. } if var == x => Some(base.clone()),
        _ => None,
    })
}
