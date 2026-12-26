//! `fold<bitor, uN>(0..n)` que pone en el bit `i` si el elemento `i` cumple una condición.
//!
//! Con el acumulador por medio LLVM lo hace en enteros de 64 bits, de dos en dos. Aquí el bucle
//! deja un byte por elemento, que sí vectoriza, y al final se juntan los bits altos: `pmovmskb` en
//! x86, y en ARM un `and` con el peso de cada bit y tres sumas por parejas.
use super::*;

/// Bits que se juntan y el nombre de la condición de cada uno.
pub(super) struct BitMask {
    bits: u64,
    keep: String,
}

impl Em<'_> {
    /// El cuerpo acaba en `shl(select(c, 1, 0), i)` o en `select(c, shl(1, i), 0)`.
    pub(super) fn bit_mask_of(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), bits: Option<u64>, body: RegionId, idx_var: &str) -> Option<BitMask> {
        let TypeExpr::Int { signed: false, .. } = acc_ty else { return None };
        let bits = bits.filter(|n| matches!(n, 16 | 32 | 64) && Some(*n) <= acc_ty.view_bytes().map(|w| 8 * w))?;
        if op != ReduceOp::BitOr || b.spec.is_some() || b.defer.is_some() {
            return None;
        }
        let reg = self.module.region(body);
        let def = |v: &str| reg.nodes.iter().map(|&n| self.module.node(n)).find(|n| n.bindings.first().is_some_and(|x| x == v)).map(|n| &n.kind);
        let prim = |e: &Expr| match e {
            Expr::Var(v) => match def(v)? {
                NodeKind::PrimOp { name, args, .. } => Some((name.as_str(), args.as_slice())),
                _ => None,
            },
            _ => None,
        };
        let lit = |e: &Expr, n: u64| matches!(e, Expr::Lit(Literal::UInt(v), _) if *v == n);
        // El índice, tal cual o llevado al tipo del acumulador.
        let is_idx = |e: &Expr| match e {
            Expr::Var(v) if v == idx_var => true,
            Expr::Var(v) => matches!(def(v), Some(NodeKind::Cast { value: Expr::Var(x), .. }) if x == idx_var),
            _ => false,
        };
        // Un desplazamiento por el índice, que con `n` hasta el ancho nunca se pasa.
        let shifted = |e: &Expr| match prim(e)? {
            (name, [x, by]) if name.ends_with(".shl") && is_idx(by) => Some(x.clone()),
            _ => None,
        };
        let one_if = |e: &Expr| match prim(e)? {
            ("select", [Expr::Var(c), one, zero]) if lit(one, 1) && lit(zero, 0) => Some(c.clone()),
            _ => None,
        };
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, y)] = items.as_slice() else { return None };
        let keep = match prim(y)? {
            ("select", [Expr::Var(c), some, zero]) if lit(zero, 0) && lit(&shifted(some)?, 1) => c.clone(),
            _ => one_if(&shifted(y)?)?,
        };
        Some(BitMask { bits, keep })
    }

    /// Guarda la condición de la vuelta `iv`: un byte a unos o a ceros.
    pub(super) fn bit_mask_step(&mut self, b: &mut Body, m: &BitMask, slot: &str, iv: &str) -> LResult<()> {
        let (c, _) = self.eval_scalar(b, &Expr::Var(m.keep.clone()), Some(&TypeExpr::Bool))?;
        let (z, p) = (self.tmp("bmz"), self.tmp("bmp"));
        emit(b, format!("{z} = sext i1 {c} to i8"));
        emit(b, format!("{p} = getelementptr inbounds i8, ptr {slot}, i64 {iv}"));
        emit(b, format!("store i8 {z}, ptr {p}, align 1"));
        Ok(())
    }

    /// Los bits juntos, en el tipo del acumulador y sobre su valor inicial.
    pub(super) fn bit_mask_end(&mut self, b: &mut Body, m: &BitMask, slot: &str, lt: &str, init: &str) -> String {
        let k = self.id();
        let mut n = 0;
        let mut line = |b: &mut Body, op: String| {
            n += 1;
            let r = format!("%bm{k}.{n}");
            emit(b, format!("{r} = {op}"));
            r
        };
        let part = if crate::arch::is_aarch64() {
            let weights: Vec<String> = (0..16).map(|i| format!("i8 {}", 1u32 << (i % 8))).collect();
            let mut regs: Vec<String> = (0..m.bits / 16)
                .map(|i| {
                    let p = line(b, format!("getelementptr inbounds i8, ptr {slot}, i64 {}", 16 * i));
                    let v = line(b, format!("load <16 x i8>, ptr {p}, align 1"));
                    line(b, format!("and <16 x i8> {v}, <{}>", weights.join(", ")))
                })
                .collect();
            for _ in 0..3 {
                regs = regs
                    .chunks(2)
                    .map(|r| line(b, format!("call <16 x i8> @llvm.aarch64.neon.addp.v16i8(<16 x i8> {}, <16 x i8> {})", r[0], r[r.len() - 1])))
                    .collect();
            }
            let lanes = 128 / m.bits;
            let v = line(b, format!("bitcast <16 x i8> {} to <{lanes} x i{}>", regs[0], m.bits));
            line(b, format!("extractelement <{lanes} x i{}> {v}, i64 0", m.bits))
        } else {
            let v = line(b, format!("load <{} x i8>, ptr {slot}, align 1", m.bits));
            let c = line(b, format!("icmp slt <{} x i8> {v}, zeroinitializer", m.bits));
            line(b, format!("bitcast <{0} x i1> {c} to i{0}", m.bits))
        };
        let part = if lt == format!("i{}", m.bits) { part } else { line(b, format!("zext i{} {part} to {lt}", m.bits)) };
        let r = line(b, format!("or {lt} {part}, {init}"));
        if crate::arch::is_aarch64() {
            self.decl("declare <16 x i8> @llvm.aarch64.neon.addp.v16i8(<16 x i8>, <16 x i8>)".into());
        }
        r
    }
}
