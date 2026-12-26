//! `par_blocks`: `count` vueltas independientes, cada una con un bloque seguido de cada salida.
//!
//! En la CPU, un bucle sobre los bloques que los hilos se reparten como las filas de un `par_for`.
//! Dentro, un programa en serie: los `par_for` de un bloque se vectorizan como cualquier otro.
use super::*;

/// Trabajo que tiene que llevar cada partición, en elementos de los bloques.
const PART_ELEMS: u64 = 4096;

#[derive(Clone)]
pub(super) struct Blocks {
    pub count: Expr,
    pub outs: Vec<BlockOut>,
    pub idx_var: String,
    pub body: RegionId,
}

impl Blocks {
    /// Variables de fuera que hacen falta en cada vuelta.
    pub fn free_vars(&self, m: &Module) -> Vec<String> {
        let mut vs = Vec::new();
        for o in &self.outs {
            collect_expr_vars(&o.slice, &mut vs);
            collect_expr_vars(&o.size, &mut vs);
        }
        let mut bound = HashSet::new();
        collect_bound_names(m, self.body, &mut bound);
        bound.insert(self.idx_var.clone());
        bound.extend(self.outs.iter().flat_map(|o| [o.slice_var.clone(), o.state_var.clone()]));
        vs.extend(count_var_uses(m, self.body).into_keys().filter(|v| !bound.contains(v)));
        vs
    }
}

impl Em<'_> {
    pub(super) fn gen_blocks(&mut self, b: &mut Body, bl: &Blocks) -> LResult<()> {
        let count = self.index_reg(b, &bl.count)?;
        // `count * w <= len(y)` de todas las salidas, antes de empezar.
        self.decl("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)".into());
        let mut sizes = Vec::new();
        for o in &bl.outs {
            let sv = self.slice_of(b, &o.slice)?;
            let w = self.index_reg(b, &o.size)?;
            let (r, all, over, fits, inside) =
                (self.tmp("bk"), self.tmp("bkall"), self.tmp("bkover"), self.tmp("bkfits"), self.tmp("bkok"));
            emit(b, format!("{r} = call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {count}, i64 {w})"));
            emit(b, format!("{all} = extractvalue {{ i64, i1 }} {r}, 0"));
            emit(b, format!("{over} = extractvalue {{ i64, i1 }} {r}, 1"));
            emit(b, format!("{fits} = icmp ule i64 {all}, {}", sv.len));
            let no = self.tmp("bkno");
            emit(b, format!("{no} = xor i1 {over}, true"));
            emit(b, format!("{inside} = and i1 {no}, {fits}"));
            self.trap_unless(b, &inside);
            sizes.push(w);
        }
        let parallel = (self.plan.cpu_threads > 1 || self.plan.dynamic_devices) && b.depth == 0 && b.spec.is_none();
        if parallel {
            let grain = self.blocks_grain(b, &count, &sizes);
            if self.outline(b, Kernel::Blocks(bl.clone()), &count, None, grain)?.is_some() {
                self.chosen.push(Strategy::Threads);
                return Ok(());
            }
        }
        self.gen_block_range(b, bl, "0", &count)
    }

    /// Bloques por partición como poco: que lleven [`PART_ELEMS`] elementos, y unas cuatro
    /// particiones por hilo, para que los núcleos rápidos cojan trabajo de los lentos.
    fn blocks_grain(&mut self, b: &mut Body, count: &str, sizes: &[String]) -> String {
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        let mut each = "1".to_string();
        for w in sizes {
            let r = self.tmp("bkw");
            emit(b, format!("{r} = add i64 {each}, {w}"));
            each = r;
        }
        // Con `each == 0` (la suma dio la vuelta) no se divide por cero.
        let (one, need, need1, per, grain) =
            (self.tmp("bkw"), self.tmp("bkneed"), self.tmp("bkneed"), self.tmp("bkper"), self.tmp("grain"));
        emit(b, format!("{one} = call i64 @llvm.umax.i64(i64 {each}, i64 1)"));
        emit(b, format!("{need} = udiv i64 {}, {one}", PART_ELEMS - 1));
        emit(b, format!("{need1} = add nuw i64 {need}, 1"));
        emit(b, format!("{per} = udiv i64 {count}, {}", 4 * self.plan.cpu_threads.max(1)));
        emit(b, format!("{grain} = call i64 @llvm.umax.i64(i64 {need1}, i64 {per})"));
        grain
    }

    /// Los bloques `lo..hi`, uno tras otro.
    pub(super) fn gen_block_range(&mut self, b: &mut Body, bl: &Blocks, lo: &str, hi: &str) -> LResult<()> {
        let mut outs = Vec::new();
        for o in &bl.outs {
            outs.push((self.slice_of(b, &o.slice)?, self.index_reg(b, &o.size)?));
        }
        let mut f = self.loop_begin(b, lo, hi, "i64", false, &[], &[], bl.body);
        f.rolled = true;
        let iv = f.iv.clone();
        b.vals.insert(bl.idx_var.clone(), V::S(iv.clone(), TypeExpr::u64_wrap()));
        for (o, (sv, w)) in bl.outs.iter().zip(&outs) {
            let at = self.tmp("bkat");
            emit(b, format!("{at} = mul nuw i64 {iv}, {w}"));
            let ptrs = self.ptrs_at(b, sv, &at)?;
            let part = SliceV {
                name: o.slice_var.clone(),
                elem: sv.elem.clone(),
                len: w.clone(),
                mem: sv.mem.with_ptrs(&ptrs),
                attrs: PtrAttrs { readonly: false, ..sv.attrs },
                atomic: None,
            };
            b.vals.insert(o.slice_var.clone(), V::Slice(Rc::new(part)));
            b.vals.insert(o.state_var.clone(), V::Tok);
        }
        // Lo que escribe una vuelta se vuelve a leer en la misma: nunca sin pasar por la caché.
        let nt = self.nt.replace(false);
        b.depth += 1;
        let r = self.gen_region(b, bl.body);
        b.depth -= 1;
        self.nt = nt;
        r?;
        self.loop_end(b, f, &[]);
        Ok(())
    }
}
