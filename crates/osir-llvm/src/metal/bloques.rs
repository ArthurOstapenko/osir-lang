//! `par_blocks` en la GPU: 32 hilos (un grupo SIMD en Metal, un warp en CUDA) por bloque.
//!
//! Los 32 recorren el mismo cuerpo a la vez. Se reparten las vueltas de los `fold` que se pueden
//! reordenar, con todos acabando con el mismo total, y las de los `par_for`, donde cada uno
//! escribe lo suyo; lo demás lo calculan todos por igual. Tras cada tanda de escrituras se
//! esperan, así que la siguiente lectura ve lo que escribieron los otros. El bloque se queda en
//! memoria de la GPU de una vuelta a otra: lo que se ahorra frente a un kernel por paso es volver
//! a pasar el estado entero de un búfer a otro.
//!
//! En Metal, si el bloque cabe en los registros de sus hilos, se queda en ellos ([`registros`]). Si no,
//! el kernel no se puede repetir (ya ha escrito encima de lo que leyó), así que en Metal
//! las comprobaciones de subnormales son exactas a la primera. Todo `f32` que entra se mira al
//! leerlo, con un mínimo por lectura, y las operaciones ([`PRELUDIO`]) ya solo miran si su
//! resultado pudo ser subnormal.
use super::*;

mod registros;
use registros::Registros;

/// Lo que cambia en un kernel por bloques.
#[derive(Default)]
pub(super) struct Bloques {
    /// Variable OSIR del bloque -> (nombre MSL, tipo del elemento).
    de: HashMap<String, (String, TypeExpr)>,
    /// Dentro de un bucle repartido: cada hilo hace otra cosa y ahí no se reparte nada más.
    pub en_carril: bool,
    /// Se está traduciendo la versión con el bloque en registros.
    registros: Option<Registros>,
}

impl Bloques {
    /// El temporal `n` vale lo que `e`.
    pub(super) fn hereda(&mut self, e: &str, n: &str) {
        if let Some(r) = &mut self.registros {
            r.hereda(e, n);
        }
    }
}

/// Un `par_blocks`, sin sus tokens.
pub(crate) struct Bucle<'a> {
    pub count: &'a Expr,
    pub outs: &'a [BlockOut],
    pub idx_var: &'a str,
    pub body: RegionId,
}

/// Las operaciones de [`f32_prelude`] cuando ya se sabe que los operandos no son subnormales.
pub(crate) const PRELUDIO: &str = "\
// Con operandos normales o 0, solo puede cambiar un resultado que en IEEE es subnormal: aquí, un 0
// que no lo es de verdad. `fma`, como `osir_fma_x`.
static inline __attribute__((unused)) float osir_nadd(float a, float b, thread uint& s) { const float r = a + b; s = s | (uint(osir_mag(r) == 0u) & uint(a != -b)); return r; }
static inline __attribute__((unused)) float osir_nsub(float a, float b, thread uint& s) { const float r = a - b; s = s | (uint(osir_mag(r) == 0u) & uint(a != b)); return r; }
static inline __attribute__((unused)) float osir_nmul(float a, float b, thread uint& s) { const float r = a * b; s = s | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)); return r; }
static inline __attribute__((unused)) float osir_ndiv(float a, float b, thread uint& s) { const float r = a / b; s = s | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0x7f800000u)); return r; }
static inline __attribute__((unused)) float osir_nfma(float a, float b, float c, thread uint& s) { const float r = fma(a, b, c); const uint p = osir_mag(a) + osir_mag(b); s = s | (uint(p < 0x40000000u) & uint(osir_mag(c) < 0x18800000u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)) | (uint(osir_mag(r) == 0u) & uint(osir_mag(c) != 0u) & (uint(p < 0x57800000u) | osir_tiny(c, 0x0c000000u))); return r; }

";

/// Kernel aislado de un `par_blocks`, para un lote.
pub(crate) fn block_loop(m: &Module, func: &FnDecl, b: &Bucle, types: &HashMap<String, TypeExpr>) -> MResult<Suelto> {
    let mut mo = MetalOut { ranged: true, ..Default::default() };
    let mut fl = FnLowerer { m, func, tg: 256, out: &mut mo, k_idx: 0, at: None };
    fl.par_blocks(NodeId(0), b, types)?;
    Ok(suelto(m, mo))
}

/// Todo por lo que [`block_loop`] no da un kernel.
pub(crate) fn block_limits(m: &Module, func: &FnDecl, b: &Bucle, types: &HashMap<String, TypeExpr>) -> Vec<GpuLimit> {
    limites::de_un_bucle(m, func, |fl| fl.par_blocks(NodeId(0), b, types))
}

impl FnLowerer<'_> {
    pub(super) fn par_blocks(&mut self, nid: NodeId, b: &Bucle, types: &HashMap<String, TypeExpr>) -> MResult<()> {
        let name = if self.out.ranged { "osir_loop".to_string() } else { self.next_name("par_blocks") };
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.limites = self.out.limites.as_ref();
        k.ranged = self.out.ranged;
        k.lanes = true;
        k.vueltas = desenrolla();
        k.locals.insert(b.idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        let mut bloques = Bloques::default();
        let (mut outs, mut bufs, mut partes) = (Vec::new(), Vec::new(), String::new());
        for (j, o) in b.outs.iter().enumerate() {
            let (slice, elem) = self.slice_of(&o.slice, types, "output")?;
            let t = k.ty(&elem)?;
            let (w, _) = k.expr(&o.size, Some(&TypeExpr::u64_wrap()))?;
            let dev = if cuda() { "" } else { "device " };
            let _ = writeln!(partes, "\t{dev}{t}* const blk{j} = out{j} + (ulong)gid * {w};\n\tconst ulong blk{j}_len = {w};");
            bloques.de.insert(o.slice_var.clone(), (format!("blk{j}"), elem));
            k.locals.insert(o.state_var.clone(), (String::new(), TypeExpr::StateToken(o.block.clone())));
            outs.push(t);
            bufs.push(MetalBuffer::Slice { name: slice, write: true });
        }
        bufs.push(MetalBuffer::Count);
        k.bloques = Some(bloques);
        k.body(b.body, &vec![None; b.outs.len()])?;
        k.finish();
        let fname = self.func.name.clone();
        let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
        let mut mira = String::new();
        if k.subn {
            mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
            let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
            caps.sort();
            caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
            sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
        }
        let body = k.lines.join("\n");
        let rapida = self.en_registros(&mut k, b);
        let mut text = String::new();
        if cuda() {
            let mut params: Vec<CudaParam> = outs.iter().enumerate().map(|(j, t)| (t.clone(), format!("out{j}"), false)).collect();
            params.push(("uint".into(), "n".into(), true));
            let (xp, xb) = k.extra_params_cuda()?;
            params.extend(xp);
            bufs.extend(xb);
            let (plist, pro) = cuda_params(&params);
            let _ = writeln!(
                text,
                "// Generic CUDA kernel lowered from RVSDG `par_blocks` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}\
                 \t// osir-lanes 32: un warp por bloque\n\
                 \tconst uint gid = osir_gid() / 32u;\n\
                 \tconst uint osir_lane = osir_gid() % 32u;\n\
                 \tif (gid >= n) return;\n\
                 {decls}{partes}{sub_decl}\t{{\n{body}\n\t}}\n\
                 {sub_flag}\
                 }}\n",
                desc = describe(&bufs),
                decls = k.decls("\t", None),
            );
        } else {
            let mut params = String::new();
            for (j, t) in outs.iter().enumerate() {
                let _ = writeln!(params, "\tdevice {t}* out{j} [[buffer({j})]],");
            }
            let _ = writeln!(params, "\tconstant uint& n [[buffer({})]],", outs.len());
            let (extra, xb) = k.extra_params(bufs.len())?;
            bufs.extend(xb);
            let _ = writeln!(
                text,
                "{SHFL}// Generic Metal kernel lowered from RVSDG `par_blocks` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 kernel void {name}(\n\
                 {params}{extra}\tuint osir_tid [[thread_position_in_grid]]) {{\n\
                 \t// osir-lanes 32: un grupo SIMD por bloque\n\
                 \tconst uint gid = osir_tid / 32u;\n\
                 \tconst uint osir_lane = osir_tid % 32u;\n\
                 \tif (gid >= n) return;\n\
                 {decls}{partes}{sub_decl}{mira}{antes}\t{{\n{body}\n\t}}\n\
                 {sub_flag}\
                 }}\n",
                desc = describe(&bufs),
                decls = k.decls("\t", None),
                antes = if rapida.is_empty() { String::new() } else { format!("\tbool osir_hecho = false;\n{rapida}\tif (!osir_hecho)\n") },
            );
        }
        self.out.f32_ops |= k.subn;
        self.out.bloques = true;
        self.out.body.push_str(&text);
        self.out.kernels.push(MetalKernel {
            function: fname,
            name,
            node: nid,
            kind: MetalKernelKind::Blocks,
            threads: MetalThreads::Value(b.count.clone()),
            buffers: bufs,
            lanes: 32,
            tile: 0,
        });
        Ok(())
    }
}

impl KernelBuilder<'_> {
    /// El bloque que se llama `v` en OSIR.
    pub(super) fn bloque(&self, v: &str) -> Option<(String, TypeExpr)> {
        self.bloques.as_ref()?.de.get(v).cloned()
    }

    fn salida_de(&self, e: &Expr) -> MResult<(String, TypeExpr)> {
        match e {
            Expr::Var(v) => self.bloque(v),
            _ => None,
        }
        .ok_or_else(|| self.err("only the blocks of a `par_blocks` can be written inside a kernel"))
    }

    /// Si este punto lo alcanzan los 32 hilos a la vez, y un bucle se puede repartir entre ellos.
    pub(super) fn todos(&self) -> bool {
        match &self.bloques {
            Some(b) => !b.en_carril,
            None => self.lane_depth == Some(self.depth),
        }
    }

    /// Ejecuta `f` como parte de un bucle repartido.
    pub(super) fn en_carril<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let antes = self.bloques.as_mut().map(|b| std::mem::replace(&mut b.en_carril, true));
        let r = f(self);
        if let (Some(b), Some(antes)) = (&mut self.bloques, antes) {
            b.en_carril = antes;
        }
        r
    }

    /// Un `f32` que viene de memoria o de unos bits: en Metal, que no sea subnormal.
    pub(super) fn entra(&mut self, v: &str, t: &TypeExpr) {
        if self.bloques.is_some() && !cuda() && is_f32(t) {
            (self.subn, self.traps) = (true, true);
            if self.va_en_registros() {
                return self.mira_leido(v);
            }
            self.push(format!("osir_lo = min(osir_lo, osir_mag({v}) - 1u);"));
        }
    }

    /// Los 32 hilos se esperan: lo escrito antes lo ven todos, y nadie escribe encima de lo que
    /// otro aún está leyendo.
    fn espera(&mut self) {
        let l = if cuda() { "osir_warp_sync();" } else { "simdgroup_barrier(mem_flags::mem_device);" };
        if self.lines.last().is_none_or(|x| x.trim_start() != l) {
            self.push(l);
        }
    }

    pub(super) fn store(&mut self, slice: &Expr, index: &Expr, value: &Expr) -> MResult<()> {
        let (buf, elem) = self.salida_de(slice)?;
        let (iv, _) = self.expr(index, Some(&TypeExpr::u64_wrap()))?;
        let i = self.tmp("ulong", format!("static_cast<ulong>({iv})"));
        let (v, vt) = self.expr(value, Some(&elem))?;
        if self.ty(&vt)? != self.ty(&elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
        if self.va_en_registros() {
            // Nadie lee este bloque: no hay a quién esperar.
            if self.llenos().contains_key(&buf) {
                return Err(self.err("the block does not fit in registers"));
            }
            self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
            return Ok(());
        }
        self.espera();
        self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
        self.espera();
        Ok(())
    }

    /// Un `par_for` sobre un bloque: el hilo `l` hace las vueltas `l`, `l + 32`... Como en un
    /// `fold`, van dos versiones: la rápida sabe de antemano que ningún índice se sale.
    pub(super) fn par_for_bloque(&mut self, out: &Expr, idx_var: &str, body: RegionId) -> MResult<()> {
        let salida = self.salida_de(out)?;
        if self.va_en_registros() {
            return self.par_for_en_registros(&salida, idx_var, body);
        }
        self.espera();
        let antes = std::mem::take(&mut self.lines);
        let locals = self.locals.clone();
        self.spec = Some(Spec::new(self.next));
        let r = self.en_carril(|k| k.vueltas_de_bloque(&salida, idx_var, body));
        let spec = self.spec.take().expect("spec");
        let rapida = std::mem::take(&mut self.lines);
        self.locals = locals.clone();
        r?;
        self.en_carril(|k| k.vueltas_de_bloque(&salida, idx_var, body))?;
        self.locals = locals;
        let lenta = std::mem::replace(&mut self.lines, antes);
        if spec.accesos == 0 {
            self.lines.extend(lenta);
        } else {
            let sangra = |v: Vec<String>| v.into_iter().map(|l| format!("\t{l}"));
            let mut guardas = spec.guardas;
            guardas.dedup();
            self.push(format!("if ({}) {{", guardas.join(" && ")));
            self.lines.extend(sangra(rapida));
            self.push("} else {");
            self.lines.extend(sangra(lenta));
            self.push("}");
        }
        self.espera();
        Ok(())
    }

    fn vueltas_de_bloque(&mut self, (buf, elem): &(String, TypeExpr), idx_var: &str, body: RegionId) -> MResult<()> {
        let u64t = TypeExpr::u64_wrap();
        let len = format!("{buf}_len");
        let (c, d) = (self.fresh(), self.fresh());
        let (ct, n) = self.contador(&len);
        self.push(format!("for ({ct} {c} = osir_lane; {c} < ({ct}){len}; {c} += 32{n}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = {c};"));
        if let Some((_, fin)) = self.cota(&len, &u64t) {
            self.guarda(format!("{fin} >= 1ul"));
            self.pon_cota(&d, "0ul".into(), format!("({fin} - 1ul)"));
            self.pon_resto(&d, "0ul".into(), 1);
        }
        self.locals.insert(idx_var.to_string(), (d.clone(), u64t));
        let ys = self.body(body, &[Some(elem.clone())])?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(self.err("`par_for` body must yield exactly one value"));
        };
        if self.ty(yt)? != self.ty(elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        self.push(format!("{buf}[{d}] = {y};"));
        self.depth -= 1;
        self.push("}");
        Ok(())
    }
}
