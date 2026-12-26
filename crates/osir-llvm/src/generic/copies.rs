//! Reducciones largas de datos seguidos. LLVM hace como mucho cuatro copias del bucle vectorial,
//! con un acumulador cada una, y con eso no llena las unidades de cálculo: cada suma espera a la
//! anterior de su copia. Con ocho sí, pero el bucle principal empieza más tarde y sobran más
//! vueltas. Por eso solo se usan si hay muchas, y solo en los grupos enteros; lo que sobra va con el
//! bucle de siempre (en x86-64, partido por `tails.rs`).
use super::*;

/// Lo que hace el cuerpo además de leer y acumular. Con más, ocho copias no caben en los registros,
/// que en AVX2 son la mitad.
fn max_ops() -> usize { if crate::arch::is_aarch64() { 2 } else { 1 } }
const COPIES: u32 = 8;

/// Vueltas de un grupo entero y desde cuántas compensan ocho copias de `op` sobre `ty`.
fn worth_from(op: ReduceOp, ty: &TypeExpr) -> Option<(u64, u64)> {
    // El máximo y el mínimo salen iguales en cualquier orden.
    let any_order = |sem: &FloatSem| !matches!(sem, FloatSem::Ieee754) || matches!(op, ReduceOp::Min | ReduceOp::Max);
    let (float, bytes) = match ty {
        TypeExpr::Float { width: FloatWidth::F32, sem } if any_order(sem) => (true, 4),
        TypeExpr::Float { width: FloatWidth::F64, sem } if any_order(sem) => (true, 8),
        TypeExpr::Int { width, sem: IntSem::Wrap, .. } if *width != IntWidth::W128 => (false, u64::from(int_bits(*width)) / 8),
        _ => return None,
    };
    let register = if crate::arch::is_aarch64() {
        16
    } else if crate::arch::is_x86_64() && float && matches!(op, ReduceOp::Add | ReduceOp::Mul) {
        // Los enteros tardan un ciclo: cuatro copias ya llenan las unidades.
        32
    } else {
        return None;
    };
    Some((u64::from(COPIES) * register / bytes, 4096 / bytes))
}

impl Em<'_> {
    /// ¿Fija el autor, o su perfil, el ancho o las copias? Cero deja elegir al compilador.
    pub(super) fn fixed_width(&self) -> bool {
        self.plan.cpu_schedule.is_some_and(|s| s.width != 0 || s.interleave != 0)
    }

    /// El grupo y las vueltas de [`worth_from`], si el `fold` es de los que ganan.
    pub(super) fn many_copies(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), turns: Option<u64>, body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<(u64, u64)> {
        let (group, from) = worth_from(op, acc_ty)?;
        if turns.is_some_and(|n| n < from) {
            return None;
        }
        let reg = self.module.region(body);
        if self.plan.target != TargetDevice::Cpu
            || !b.fixed.is_empty()
            || !b.gates.is_empty()
            || b.spec.is_some()
            || b.defer.is_some()
            || self.fixed_width()
            // Con `prefetch`, el autor dirige el recorrido.
            || self.module.region(self.func.body).hints.iter().any(|h| matches!(h, Hint::Prefetch { .. }))
        {
            return None;
        }
        let mut pairs = Vec::new();
        let mut ops = 0;
        for &id in &reg.nodes {
            let kind = &self.module.node(id).kind;
            match kind {
                NodeKind::Const { .. } | NodeKind::Cast { .. } => {}
                NodeKind::PrimOp { name, sem, .. } => {
                    let simple = name.split_once('.').is_some_and(|(_, f)| matches!(f, "add" | "sub" | "mul" | "abs" | "neg" | "and" | "or" | "xor"));
                    if !simple || matches!(sem, Some(OpSem::Int(IntSem::Trap | IntSem::Sat))) {
                        return None;
                    }
                    ops += 1;
                }
                _ => return None,
            }
            for_each_expr_in_kind(kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        let in_a_row = |(s, x): &(String, String)| {
            hoists.iter().any(|(sv, h)| {
                sv.name == *s
                    && matches!(sv.mem, Mem::Scalar(_))
                    && match h {
                        Hoist::Iv => x == idx_var,
                        Hoist::Off { var, .. } => var == x,
                        _ => false,
                    }
            })
        };
        // Dos posiciones de un mismo slice llevan su propio arreglo ([`Em::neighbours`]).
        pairs.sort();
        pairs.dedup();
        let alone = pairs.windows(2).all(|p| p[0].0 != p[1].0);
        (ops <= max_ops() && !pairs.is_empty() && alone && pairs.iter().all(in_a_row)).then_some((group, from))
    }

    /// El `fold` entero. Con `from` vueltas o más, los grupos de `group` y luego las que sobran; con
    /// menos, el bucle de siempre, que así solo paga una comparación.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gen_copies(&mut self, b: &mut Body, (group, from): (u64, u64), (op, acc_ty): (ReduceOp, &TypeExpr), (lo, hi): (&str, &str), init: &str, idx_var: &str, body: RegionId, hoists: &[(Rc<SliceV>, Hoist)]) -> LResult<String> {
        let lt = self.lty(acc_ty)?;
        let k = self.id();
        let [l_in, l_long, l_short, l_done] = ["fin", "flong", "fshort", "fdone"].map(|n| format!("{n}{k}"));
        let empty = self.tmp("empty");
        emit(b, format!("{empty} = icmp uge i64 {lo}, {hi}"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_in}"));
        block(b, &l_in);
        // Las lecturas se comprueban una vez, para todos los bucles.
        let known = self.hoist_checks(b, lo, hi, hoists, body);
        let [span, long, whole, mid] = ["fspan", "fmany", "fwhole", "fmid"].map(|n| self.tmp(n));
        emit(b, format!("{span} = sub nuw i64 {hi}, {lo}"));
        emit(b, format!("{long} = icmp uge i64 {span}, {from}"));
        // El corto, seguido: en él un salto se nota y en el largo no.
        emit(b, format!("br i1 {long}, label %{l_long}, label %{l_short}, !prof !{{!\"branch_weights\", i32 1, i32 4}}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone());
        let part = |em: &mut Self, b: &mut Body, (lo, hi): (&str, &str), init: &str, copies: u32| -> LResult<String> {
            (b.vals, b.proven, b.pending) = snap.clone();
            let mut f = em.loop_begin(b, lo, hi, "i64", false, &[(init.to_string(), lt)], &[], body);
            f.interleave = copies;
            let next = em.way(b, (op, acc_ty), &f.accs[0].0, &f.iv, &known, idx_var, body)?;
            Ok(em.loop_end(b, f, &[next]).swap_remove(0))
        };
        block(b, &l_short);
        let short = part(self, b, (lo, hi), init, 0)?;
        let short_end = b.cur.clone();
        emit(b, format!("br label %{l_done}"));
        block(b, &l_long);
        emit(b, format!("{whole} = and i64 {span}, {}", -(group as i64)));
        emit(b, format!("{mid} = add nuw i64 {lo}, {whole}"));
        let groups = part(self, b, (lo, &mid), init, COPIES)?;
        let rest = part(self, b, (&mid, hi), &groups, 0)?;
        let long_end = b.cur.clone();
        emit(b, format!("br label %{l_done}"));
        (b.vals, b.proven, b.pending) = snap;
        b.pending.retain(|(_, _, r)| *r != body);
        block(b, &l_done);
        let r = self.tmp("fsum");
        emit(b, format!("{r} = phi {lt} [ {init}, %{pre} ], [ {short}, %{short_end} ], [ {rest}, %{long_end} ]"));
        Ok(r)
    }
}
