//! Solo se sustituye el producto entero denso sin epílogo. El runtime valida
//! las tres longitudes y el permiso del SO antes de escribir en la salida.
use super::*;

fn dense_shape(module: &Module, lp: &LoopParts, g: &Gemm) -> Option<(u64, u64)> {
    let k = lit_u64(&g.k)?;
    let [one, cols] = g.cuts.as_slice() else {
        return None;
    };
    let n = cols.lit;
    if g.kind != GemmKind::I8
        || !one.is_one()
        || !cols.vars.is_empty()
        || k == 0
        || n == 0
        || k > u32::MAX as u64
        || n > u32::MAX as u64
        || !k.is_multiple_of(64)
        || !n.is_multiple_of(16)
        || g.a_coef != [Poly::lit(0), Poly::lit(k)]
        || g.b_coef != [Poly::lit(k), Poly::lit(0)]
        || !g.a_konst.is_zero()
        || !g.b_konst.is_zero()
        || g.a_d != Poly::lit(1)
        || g.b_d != Poly::lit(1)
    {
        return None;
    }
    let reg = module.region(lp.body);
    let dot = module.node(g.fold);
    let NodeKind::Fold { body, .. } = &dot.kind else {
        return None;
    };
    // Las únicas operaciones exteriores son los índices afines y el fold.
    // En el fold hay dos índices, dos cargas con extensión y un producto.
    if reg.nodes.len() != 6 || g.fixed.len() != 5 || module.region(*body).nodes.len() != 5 {
        return None;
    }
    let Terminator::Yield(items) = &reg.term else {
        return None;
    };
    if !matches!(items.as_slice(),[(None,Expr::Var(v))] if v==&dot.bindings[0]) {
        return None;
    }
    Some((k, n))
}

impl Em<'_> {
    pub(super) fn try_amx(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        g: &Gemm,
        out: &str,
    ) -> LResult<bool> {
        let Some((k, n)) = dense_shape(self.module, lp, g) else {
            return Ok(false);
        };
        // El compilador emite para la CPU local. No introducir una dependencia
        // del runtime en binarios de un hilo en máquinas sin AMX.
        static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*NATIVE.get_or_init(|| {
            std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|info| {
                info.lines().any(|line| {
                    line.starts_with("flags")
                        && line.split_whitespace().any(|f| f == "amx_int8")
                        && line.split_whitespace().any(|f| f == "amx_tile")
                })
            })
        }) {
            return Ok(false);
        }
        let (x, nx) = self.slice_ptr(b, &g.a)?;
        let (w, nw) = self.slice_ptr(b, &g.b)?;
        let (y, ny) = self.slice_ptr(b, out)?;
        self.decl("declare i32 @osir_rt_amx_i8(ptr, i64, ptr, i64, ptr, i64, i64, i64)".into());
        let (status, ok) = (self.tmp("amx"), self.tmp("amxok"));
        let (alt, done) = (self.lbl("amx_alt"), self.lbl("amx_done"));
        emit(
            b,
            format!(
                "{status} = call i32 @osir_rt_amx_i8(ptr {x}, i64 {nx}, ptr {w}, i64 {nw}, ptr {y}, i64 {ny}, i64 {k}, i64 {n})"
            ),
        );
        emit(b, format!("{ok} = icmp eq i32 {status}, 1"));
        emit(b, format!("br i1 {ok}, label %{done}, label %{alt}"));
        block(b, &alt);
        let saved = b.vals.clone();
        self.gen_loop_maybe_parallel(b, lp)?;
        b.vals = saved;
        emit(b, format!("br label %{done}"));
        block(b, &done);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_shape_only() {
        for (k, n, ok) in [(64, 32, true), (63, 32, false), (128, 17, false)] {
            let m = parse_module(&format!(
                "module m v1 tensor p = contract_tensor(specialize({k},{n}), quantized<i8_i8>)"
            ))
            .unwrap();
            let root = m.region(m.functions[0].body);
            let lp = loop_parts(&m.node(root.nodes[0]).kind).unwrap();
            let g = classify(&m, &lp).unwrap();
            assert_eq!(dense_shape(&m, &lp, &g), ok.then_some((k, n)));
        }
    }
}
