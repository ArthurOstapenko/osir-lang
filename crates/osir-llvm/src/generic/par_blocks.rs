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
            let grain = self.blocks_grain(b, bl, &count, &sizes);
            if self.outline(b, Kernel::Blocks(bl.clone()), &count, None, grain)?.is_some() {
                self.chosen.push(Strategy::Threads);
                return Ok(());
            }
        }
        self.gen_block_range(b, bl, "0", &count)
    }

    /// Bloques por partición como poco: que lleven [`PART_ELEMS`] unidades de trabajo
    /// (elementos de salida más bucles internos conocidos), y unas cuatro particiones por
    /// hilo, para que los núcleos rápidos cojan trabajo de los lentos.
    fn blocks_grain(&mut self, b: &mut Body, bl: &Blocks, count: &str, sizes: &[String]) -> String {
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let mut out_sizes: HashMap<&str, String> = HashMap::new();
        for (o, w) in bl.outs.iter().zip(sizes) {
            out_sizes.insert(o.slice_var.as_str(), w.clone());
        }
        let mut bound = HashSet::new();
        bound.insert(bl.idx_var.clone());
        bound.extend(bl.outs.iter().flat_map(|o| [o.slice_var.clone(), o.state_var.clone()]));
        let mut each = "1".to_string();
        for w in sizes {
            let wc = self.clamp_block_work(b, w);
            each = self.add_block_work(b, &each, &wc);
        }
        let body_work = self.region_blocks_work(b, bl.body, &bound, &out_sizes, 0);
        each = self.add_block_work(b, &each, &body_work);
        let (one, need, need1, per, grain) =
            (self.tmp("bkw"), self.tmp("bkneed"), self.tmp("bkneed"), self.tmp("bkper"), self.tmp("grain"));
        emit(b, format!("{one} = call i64 @llvm.umax.i64(i64 {each}, i64 1)"));
        emit(b, format!("{need} = udiv i64 {}, {one}", PART_ELEMS - 1));
        emit(b, format!("{need1} = add nuw i64 {need}, 1"));
        emit(b, format!("{per} = udiv i64 {count}, {}", 4 * self.plan.cpu_threads.max(1)));
        emit(b, format!("{grain} = call i64 @llvm.umax.i64(i64 {need1}, i64 {per})"));
        grain
    }

    fn clamp_block_work(&mut self, b: &mut Body, v: &str) -> String {
        if let Ok(n) = v.parse::<u64>() {
            return n.min(PART_ELEMS).to_string();
        }
        let r = self.tmp("bkw");
        emit(b, format!("{r} = call i64 @llvm.umin.i64(i64 {v}, i64 {PART_ELEMS})"));
        r
    }

    fn add_block_work(&mut self, b: &mut Body, x: &str, y: &str) -> String {
        if let (Ok(a), Ok(c)) = (x.parse::<u64>(), y.parse::<u64>()) {
            return a.saturating_add(c).min(PART_ELEMS).to_string();
        }
        if x == "0" {
            return y.to_string();
        }
        if y == "0" {
            return x.to_string();
        }
        let s = self.tmp("bkw");
        emit(b, format!("{s} = add nuw i64 {x}, {y}"));
        self.clamp_block_work(b, &s)
    }

    fn mul_block_work(&mut self, b: &mut Body, x: &str, y: &str) -> String {
        if let (Ok(a), Ok(c)) = (x.parse::<u64>(), y.parse::<u64>()) {
            return a.saturating_mul(c).min(PART_ELEMS).to_string();
        }
        if x == "0" || y == "0" {
            return "0".to_string();
        }
        if x == "1" {
            return y.to_string();
        }
        if y == "1" {
            return x.to_string();
        }
        let p = self.tmp("bkw");
        emit(b, format!("{p} = mul nuw i64 {x}, {y}"));
        self.clamp_block_work(b, &p)
    }

    fn outer_work_u64(&mut self, b: &mut Body, expr: &Expr, bound: &HashSet<String>) -> Option<String> {
        match expr {
            Expr::Lit(Literal::UInt(n), _) => Some((*n).min(PART_ELEMS).to_string()),
            Expr::Var(v) if !bound.contains(v) => match b.vals.get(v) {
                Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => {
                    let r = r.clone();
                    Some(self.clamp_block_work(b, &r))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Estima el trabajo de una región dentro de un bloque acotado a [`PART_ELEMS`], para no
    /// infravalorar bloques con `theta_while`, `fold` o `par_for` internos.
    fn region_blocks_work(
        &mut self,
        b: &mut Body,
        rid: RegionId,
        bound: &HashSet<String>,
        out_sizes: &HashMap<&str, String>,
        depth: usize,
    ) -> String {
        if depth > 4 {
            return "1".to_string();
        }
        let reg = self.module.region(rid);
        let mut local_bound = bound.clone();
        for &nid in &reg.nodes {
            local_bound.extend(self.module.node(nid).bindings.iter().cloned());
        }
        let mut total = "0".to_string();
        for &nid in &reg.nodes {
            let kind = &self.module.node(nid).kind;
            let step = match kind {
                NodeKind::Fold { start: Expr::Lit(Literal::UInt(0), _), end, idx_var, body, .. } => {
                    let mut sub = local_bound.clone();
                    sub.insert(idx_var.clone());
                    let inner = self.region_blocks_work(b, *body, &sub, out_sizes, depth + 1);
                    let inner = if inner == "0" { "1".to_string() } else { inner };
                    match self.outer_work_u64(b, end, &local_bound) {
                        Some(n) => self.mul_block_work(b, &n, &inner),
                        None => inner,
                    }
                }
                NodeKind::ThetaWhile { max, idx_var, acc_vars, body, .. } => {
                    let mut sub = local_bound.clone();
                    sub.insert(idx_var.clone());
                    sub.extend(acc_vars.iter().cloned());
                    let inner = self.region_blocks_work(b, *body, &sub, out_sizes, depth + 1);
                    let inner = if inner == "0" { "1".to_string() } else { inner };
                    match self.outer_work_u64(b, max, &local_bound) {
                        Some(n) => self.mul_block_work(b, &n, &inner),
                        None => inner,
                    }
                }
                NodeKind::ParFor { out_slice, idx_var, body, .. }
                | NodeKind::ParMap { out_slice, idx_var, body, .. } => {
                    let mut sub = local_bound.clone();
                    sub.insert(idx_var.clone());
                    let inner = self.region_blocks_work(b, *body, &sub, out_sizes, depth + 1);
                    let inner = if inner == "0" { "1".to_string() } else { inner };
                    let len = match out_slice {
                        Expr::Var(v) => out_sizes.get(v.as_str()).cloned().or_else(|| {
                            (!local_bound.contains(v)).then(|| match b.vals.get(v) {
                                Some(V::Slice(sv)) => Some(sv.len.clone()),
                                _ => None,
                            }).flatten()
                        }),
                        _ => None,
                    };
                    match len {
                        Some(w) => {
                            let wc = self.clamp_block_work(b, &w);
                            self.mul_block_work(b, &wc, &inner)
                        }
                        None => inner,
                    }
                }
                NodeKind::Gamma { then_region, else_region, .. } => {
                    let wt = self.region_blocks_work(b, *then_region, &local_bound, out_sizes, depth + 1);
                    let we = self.region_blocks_work(b, *else_region, &local_bound, out_sizes, depth + 1);
                    if let (Ok(a), Ok(c)) = (wt.parse::<u64>(), we.parse::<u64>()) {
                        a.max(c).to_string()
                    } else {
                        let r = self.tmp("bkw");
                        emit(b, format!("{r} = call i64 @llvm.umax.i64(i64 {wt}, i64 {we})"));
                        r
                    }
                }
                _ => "0".to_string(),
            };
            total = self.add_block_work(b, &total, &step);
        }
        total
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
