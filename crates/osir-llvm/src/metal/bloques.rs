//! `par_blocks` en la GPU: 32 hilos (un grupo SIMD en Metal, un warp en CUDA) por bloque.
//!
//! Los 32 recorren el mismo cuerpo a la vez. Se reparten las vueltas de los `fold` que se pueden
//! reordenar, con todos acabando con el mismo total, y las de los `par_for`, donde cada uno
//! escribe lo suyo; lo demás lo calculan todos por igual. Tras cada tanda de escrituras se
//! esperan, así que la siguiente lectura ve lo que escribieron los otros. El bloque se queda en
//! memoria de la GPU de una vuelta a otra: lo que se ahorra frente a un kernel por paso es volver
//! a pasar el estado entero de un búfer a otro.
//!
//! En CUDA, un `par_for` y el `fold` que va justo detrás y recorre lo que ese acaba de escribir van en un solo bucle: nadie lo vuelve a leer
//! de la memoria, y cada hilo pide las lecturas de varias vueltas antes de esperar a la primera ([`Tras`]). El `fold` suma en el mismo
//! orden que por su cuenta y da los mismos bits.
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
    /// Subbloque MSL -> bloque raíz MSL del que proviene (`blk0`, `blk1`, …).
    origen: HashMap<String, String>,
    /// Contador de subbloques MSL creados con `slice.sub`.
    sub_idx: u32,
    /// Cuántas lecturas de cada bloque raíz (por nombre MSL) hay en todo el cuerpo del `par_blocks`.
    lecturas: HashMap<String, usize>,
    /// Dentro de un bucle repartido: cada hilo hace otra cosa y ahí no se reparte nada más.
    pub en_carril: bool,
    /// Se está traduciendo la versión con el bloque en registros.
    registros: Option<Registros>,
    /// Lo que acaba de escribir la vuelta en curso de un `par_for`, para el `fold` que va en su bucle.
    recien: Option<Recien>,
}

/// Un `fold` que va justo detrás de un `par_for` y, del bloque que ese escribe, solo lee el elemento de su vuelta.
pub(super) struct Tras {
    op: ReduceOp,
    acc_ty: TypeExpr,
    end: Expr,
    init: Expr,
    idx_var: String,
    body: RegionId,
    mismos: HashSet<String>,
    out_var: String,
}

impl Bloques {
    /// El temporal `n` vale lo que `e`.
    pub(super) fn hereda(&mut self, e: &str, n: &str) {
        if let Some(r) = &mut self.registros {
            r.hereda(e, n);
        }
    }
}

/// El elemento que acaba de escribir un `par_for`: el bloque, los índices de OSIR que lo nombran y el valor.
struct Recien {
    buf: String,
    mismos: HashSet<String>,
    valor: String,
}

/// Propaga el bloque raíz MSL a cada subbloque creado con `slice.sub`.
fn origenes_bloques(m: &Module, r: RegionId, roots: &mut HashMap<String, String>) {
    for nid in &m.region(r).nodes {
        let node = m.node(*nid);
        if let NodeKind::SliceSub { slice: Expr::Var(src), .. } = &node.kind
            && let Some(root) = roots.get(src).cloned()
            && let Some(dst) = node.bindings.first()
        {
            roots.insert(dst.clone(), root);
        }
        child_regions(&node.kind).into_iter().for_each(|c| origenes_bloques(m, c, roots));
    }
}

/// Cuántas lecturas de cada slice hay en la región `r`.
fn cuenta_lecturas(m: &Module, r: RegionId, out: &mut HashMap<String, usize>) {
    fn mira(e: &Expr, out: &mut HashMap<String, usize>) {
        if let Expr::Index(b, _) = e
            && let Expr::Var(v) = b.as_ref()
        {
            *out.entry(v.clone()).or_insert(0) += 1;
        }
    }
    for nid in &m.region(r).nodes {
        let kind = &m.node(*nid).kind;
        if let NodeKind::Load { slice: Expr::Var(v), .. } = kind {
            *out.entry(v.clone()).or_insert(0) += 1;
        }
        for_each_expr_in_kind(kind, &mut |e| mira(e, out));
        child_regions(kind).into_iter().for_each(|c| cuenta_lecturas(m, c, out));
    }
    terminator_exprs(&m.region(r).term).into_iter().for_each(|e| mira(e, out));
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
            let restr = if cuda() { "" } else { "__restrict__ " };
            let _ = writeln!(partes, "\t{dev}{t}* {restr}const blk{j} = out{j} + (ulong)gid * {w};\n\tconst ulong blk{j}_len = {w};");
            bloques.de.insert(o.slice_var.clone(), (format!("blk{j}"), elem));
            k.locals.insert(o.state_var.clone(), (String::new(), TypeExpr::StateToken(o.block.clone())));
            outs.push(t);
            bufs.push(MetalBuffer::Slice { name: slice, write: true });
        }
        let mut lecturas_vars = HashMap::new();
        cuenta_lecturas(self.m, b.body, &mut lecturas_vars);
        let mut roots: HashMap<String, String> = bloques.de.iter().map(|(v, (msl, _))| (v.clone(), msl.clone())).collect();
        origenes_bloques(self.m, b.body, &mut roots);
        for (var, root) in &roots {
            if let Some(&cnt) = lecturas_vars.get(var) {
                *bloques.lecturas.entry(root.clone()).or_insert(0) += cnt;
            }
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
                let _ = writeln!(params, "\tdevice {t}* __restrict__ out{j} [[buffer({j})]],");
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

    /// ¿Comprueba los `f32` al entrar (`osir_lo`) para omitir `osir_subn2` en cada operación?
    pub(super) fn usa_nops(&self) -> bool {
        (self.bloques.is_some() || self.mira_entradas) && !cuda()
    }

    /// Un `f32` que viene de memoria o de unos bits: en Metal, que no sea subnormal.
    pub(super) fn entra(&mut self, v: &str, t: &TypeExpr) {
        if self.usa_nops() && is_f32(t) {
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

    /// ¿Se lee en algún punto del `par_blocks` el bloque raíz de `buf`?
    fn es_leido(&self, buf: &str) -> bool {
        self.bloques.as_ref().is_some_and(|b| {
            let root = b.origen.get(buf).map(String::as_str).unwrap_or(buf);
            b.lecturas.get(root).copied().unwrap_or(0) > 0
        })
    }

    /// Un `slice.sub` sobre un bloque o subbloque de un `par_blocks`.
    pub(super) fn slice_sub_bloque(&mut self, dst: &str, slice: &Expr, at: &Expr, len: &Expr) -> MResult<()> {
        let (parent, elem) = self.salida_de(slice)?;
        let (av, _) = self.expr(at, Some(&TypeExpr::u64_wrap()))?;
        let (lv, _) = self.expr(len, Some(&TypeExpr::u64_wrap()))?;
        let a = self.tmp("ulong", format!("static_cast<ulong>({av})"));
        let l = self.tmp("ulong", format!("static_cast<ulong>({lv})"));
        let ty = self.ty(&elem)?;
        let dev = if cuda() { "" } else { "device " };
        let (sub_name, root) = {
            let b = self.bloques.as_mut().expect("bloques");
            let n = format!("sub{}", b.sub_idx);
            b.sub_idx += 1;
            let root = b.origen.get(&parent).cloned().unwrap_or_else(|| parent.clone());
            b.origen.insert(n.clone(), root.clone());
            b.de.insert(dst.to_string(), (n.clone(), elem.clone()));
            (n, root)
        };
        self.trap_if(&format!("{a} > {parent}_len || {l} > {parent}_len - {a}"), TRAP_INDEX_OUT_OF_BOUNDS);
        let ok = self.tmp("bool", format!("({a} <= {parent}_len && {l} <= {parent}_len - {a})"));
        self.push(format!("{dev}{ty}* const {sub_name} = {parent} + ({ok} ? {a} : 0ul); (void){sub_name};"));
        self.push(format!("const ulong {sub_name}_len = {ok} ? {l} : 0ul; (void){sub_name}_len;"));
        if self.va_en_registros() {
            self.anota_sub_registro(&sub_name, &root, &parent, &a, &l);
        }
        Ok(())
    }

    pub(super) fn store(&mut self, slice: &Expr, index: &Expr, value: &Expr) -> MResult<()> {
        let (buf, elem) = self.salida_de(slice)?;
        let (iv, it) = self.expr(index, Some(&TypeExpr::u64_wrap()))?;
        let i = self.tmp("ulong", format!("static_cast<ulong>({iv})"));
        let (v, vt) = self.expr(value, Some(&elem))?;
        if self.ty(&vt)? != self.ty(&elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        if self.va_en_registros() {
            // Nadie lee este bloque: no hay a quién esperar.
            if self.llenos().contains_key(&buf) {
                return Err(self.err("the block does not fit in registers"));
            }
            if let Some((_, hi)) = self.cota(&iv, &it) {
                self.guarda(format!("{hi} < {buf}_len"));
                self.push(format!("if (osir_lane == 0u) {{ {buf}[{i}] = {v}; }}"));
                return Ok(());
            }
            self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
            self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
            return Ok(());
        }
        self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
        let leido = self.es_leido(&buf);
        if leido {
            self.espera();
        }
        self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
        if leido {
            self.espera();
        }
        Ok(())
    }

    /// Un `par_for` sobre un bloque: el hilo `l` hace las vueltas `l`, `l + 32`... Como en un
    /// `fold`, van dos versiones: la rápida sabe de antemano que ningún índice se sale.
    pub(super) fn par_for_bloque(&mut self, out: &Expr, idx_var: &str, body: RegionId) -> MResult<()> {
        let salida = self.salida_de(out)?;
        if self.va_en_registros() {
            return self.par_for_en_registros(&salida, idx_var, body);
        }
        let leido = self.es_leido(&salida.0);
        if leido {
            self.espera();
        }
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
        if leido {
            self.espera();
        }
        Ok(())
    }

    fn vueltas_de_bloque(&mut self, salida: &(String, TypeExpr), idx_var: &str, body: RegionId) -> MResult<()> {
        let (buf, te) = (&salida.0, self.ty(&salida.1)?);
        let len = format!("{buf}_len");
        let (ct, n) = self.contador(&len);
        if self.spec.is_some()
            && self.vueltas >= 2
            && std::env::var_os("OSIR_GPU_SIN_VERSIONES").is_none()
            && lee_seguido(self.m, body, idx_var)
        {
            let c = self.fresh();
            if ct == "ulong" {
                self.guarda(format!("((ulong)({len})) <= 0x8000000000000000ul"));
            }
            let mas = 32 * (self.vueltas - 1);
            self.push(format!("{ct} {c} = osir_lane;"));
            for (cabeza, vueltas) in [
                (format!("for (; {c} < ({ct}){len} && ({ct}){len} - {c} > {mas}{n}; {c} += {}{n}) {{", mas + 32), self.vueltas),
                (format!("for (; {c} < ({ct}){len}; {c} += 32{n}) {{"), 1),
            ] {
                self.push(cabeza);
                self.depth += 1;
                let mut escribe = Vec::new();
                for i in 0..vueltas {
                    let d = self.tmp("ulong", format!("(ulong)({c} + {}{n})", 32 * i));
                    let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
                    let y = self.tmp(&te, y);
                    escribe.push(format!("{buf}[{d}] = {y};"));
                }
                escribe.into_iter().for_each(|l| self.push(l));
                self.depth -= 1;
                self.push("}");
            }
            return Ok(());
        }
        let (c, d) = (self.fresh(), self.fresh());
        self.push(format!("for ({ct} {c} = osir_lane; {c} < ({ct}){len}; {c} += 32{n}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = {c};"));
        let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
        self.push(format!("{buf}[{d}] = {y};"));
        self.depth -= 1;
        self.push("}");
        Ok(())
    }

    /// Lo que un `par_for` escribe en el elemento `d` de su bloque.
    fn vuelta_de_bloque(&mut self, (buf, elem): &(String, TypeExpr), d: &str, idx_var: &str, body: RegionId) -> MResult<String> {
        let u64t = TypeExpr::u64_wrap();
        if let Some((_, fin)) = self.cota(&format!("{buf}_len"), &u64t) {
            self.guarda(format!("{fin} >= 1ul"));
            self.pon_cota(d, "0ul".into(), format!("({fin} - 1ul)"));
            self.pon_resto(d, "0ul".into(), 1);
        }
        self.locals.insert(idx_var.to_string(), (d.to_string(), u64t));
        let ys = self.body(body, &[Some(elem.clone())])?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(self.err("`par_for` body must yield exactly one value"));
        };
        if self.ty(yt)? != self.ty(elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        Ok(y.clone())
    }

    /// El nodo `f`, si es un `fold` que puede ir en el bucle del `par_for` que escribe `out` y devuelve `token`: se reparte entre los 32
    /// hilos como él, empieza en 0 y no lee de los bloques más que el elemento de su vuelta. Los dos, cortos y leyendo seguido, que es
    /// cuando desenrollar gana ([`lee_seguido`]).
    pub(super) fn fold_de_lo_escrito(&self, f: NodeId, out: &Expr, token: &str, body: RegionId, idx_var: &str) -> Option<Tras> {
        let (m, Expr::Var(y)) = (self.m, out) else { return None };
        let NodeKind::Fold { op, acc_ty, start, end, init, idx_var: j, body: suyo, lend } = &m.node(f).kind else { return None };
        let solo = self.va_en_registros() || self.vueltas < 2 || !self.todos() || self.inline_depth != 0 || self.wide || self.partes.is_some();
        if solo
            || std::env::var_os("OSIR_GPU_SIN_VERSIONES").is_some()
            || !lend.iter().any(|t| matches!(t, Expr::Var(t) if t == token))
            || !matches!(start, Expr::Lit(Literal::UInt(0), _))
            || reduce_tree_ok(*op, acc_ty).is_err()
            || !lee_seguido(m, body, idx_var)
            || !lee_seguido(m, *suyo, j)
        {
            return None;
        }
        let mut mismos = HashSet::from([j.clone()]);
        let mut bien = true;
        for n in &m.region(*suyo).nodes {
            let n = m.node(*n);
            for_each_expr_in_kind(&n.kind, &mut |e| bien &= self.solo_su_elemento(e, y, &mismos));
            if let NodeKind::Cast { value: Expr::Var(v), target_ty } = &n.kind
                && mismos.contains(v)
                && matches!(int_parts(target_ty), Some((false, 64, _)))
            {
                mismos.extend(n.bindings.first().cloned());
            }
        }
        bien &= terminator_exprs(&m.region(*suyo).term).into_iter().all(|e| self.solo_su_elemento(e, y, &mismos));
        bien.then(|| Tras { op: *op, acc_ty: acc_ty.clone(), end: end.clone(), init: init.clone(), idx_var: j.clone(), body: *suyo, mismos, out_var: y.clone() })
    }

    /// `e` no nombra ningún bloque, salvo `y` en uno de los índices `mismos`.
    fn solo_su_elemento(&self, e: &Expr, y: &str, mismos: &HashSet<String>) -> bool {
        match e {
            Expr::Index(b, i) if matches!(&**b, Expr::Var(b) if b == y) => matches!(&**i, Expr::Var(i) if mismos.contains(i)),
            Expr::Index(b, i) => self.solo_su_elemento(b, y, mismos) && self.solo_su_elemento(i, y, mismos),
            Expr::Field(b, _) => self.solo_su_elemento(b, y, mismos),
            Expr::Var(v) => self.bloque(v).is_none(),
            Expr::Lit(..) => true,
        }
    }

    /// Lo que vale `buf[idx]`, si lo acaba de escribir esta misma vuelta.
    pub(super) fn recien_escrito(&self, buf: &str, idx: &Expr) -> Option<String> {
        let r = self.bloques.as_ref()?.recien.as_ref()?;
        matches!(idx, Expr::Var(i) if r.buf == buf && r.mismos.contains(i)).then(|| r.valor.clone())
    }

    /// Un `par_for` sobre un bloque con el `fold` que lo recorre detrás, en un solo bucle. Da el total. Si al ejecutar el `fold` no va de
    /// punta a punta del bloque, van uno detrás de otro. `None`: no se pueden unir, y no ha escrito nada.
    pub(super) fn par_for_con_fold(&mut self, out: &Expr, idx_var: &str, body: RegionId, tras: &Tras) -> MResult<Option<String>> {
        let salida = self.salida_de(out)?;
        let (ev, et) = self.expr(&tras.end, Some(&TypeExpr::u64_wrap()))?;
        let it = self.ty(&et)?;
        if !matches!(it.as_str(), "ulong" | "uint") {
            return Ok(None);
        }
        let (iv, _) = self.expr(&tras.init, Some(&tras.acc_ty))?;
        let at = self.ty(&tras.acc_ty)?;
        let mut en_fold = HashMap::new();
        cuenta_lecturas(self.m, tras.body, &mut en_fold);
        let totales = self.bloques.as_ref().and_then(|b| {
            let root = b.origen.get(&salida.0).map(String::as_str).unwrap_or(&salida.0);
            b.lecturas.get(root).copied()
        }).unwrap_or(0);
        let leido_fuera = totales > en_fold.get(&tras.out_var).copied().unwrap_or(0);
        if leido_fuera {
            self.espera();
        }
        let antes = std::mem::take(&mut self.lines);
        let locals = self.locals.clone();
        self.spec = Some(Spec::new(self.next));
        self.depth += 1;
        let acc = self.en_carril(|k| k.vueltas_con_fold(&salida, idx_var, body, tras, (&ev, &et, &it), &at));
        let spec = self.spec.take().expect("spec");
        self.locals = locals.clone();
        let acc = acc?;
        self.mariposa(tras.op, &tras.acc_ty, &at, &acc, &iv)?;
        self.depth -= 1;
        let juntos = std::mem::replace(&mut self.lines, antes);
        if spec.accesos == 0 {
            return Ok(None);
        }
        let mut guardas = vec![format!("(ulong)({ev}) == {}_len", salida.0)];
        guardas.extend(spec.guardas);
        guardas.dedup();
        let r = self.fresh();
        self.push(format!("{at} {r};"));
        self.push(format!("if ({}) {{", guardas.join(" && ")));
        self.lines.extend(juntos);
        self.depth += 1;
        self.push(format!("{r} = {acc};"));
        self.depth -= 1;
        self.push("} else {");
        self.depth += 1;
        self.par_for_bloque(out, idx_var, body)?;
        let cero = format!("static_cast<{it}>(0ul)");
        let acc = self.fold_versionado(tras.op, &tras.acc_ty, &cero, &ev, &et, &iv, &tras.idx_var, tras.body)?;
        self.push(format!("{r} = {acc};"));
        self.depth -= 1;
        self.push("}");
        self.locals = locals;
        if leido_fuera {
            self.espera();
        }
        Ok(Some(r))
    }

    /// El bucle de los dos: varias vueltas seguidas de cada hilo y, detrás, las que sobren de una en una. Las lecturas de una tanda van todas
    /// antes que lo que se escribe: cada vuelta solo lee del bloque su elemento, y así ninguna escritura las separa. Da el acumulador.
    fn vueltas_con_fold(
        &mut self,
        salida: &(String, TypeExpr),
        idx_var: &str,
        body: RegionId,
        tras: &Tras,
        (ev, et, it): (&str, &TypeExpr, &str),
        at: &str,
    ) -> MResult<String> {
        let (buf, te) = (&salida.0, self.ty(&salida.1)?);
        let len = format!("{buf}_len");
        let id = reduce_identity(tras.op, &tras.acc_ty, at).map_err(|e| self.err(e))?;
        let (acc, c) = (self.fresh(), self.fresh());
        self.push(format!("{at} {acc} = {id};"));
        let (ct, n) = self.contador(&len);
        if ct == "ulong" {
            self.guarda(format!("((ulong)({len})) <= 0x8000000000000000ul"));
        }
        let mas = 32 * (self.vueltas - 1);
        self.push(format!("{ct} {c} = osir_lane;"));
        for (cabeza, vueltas) in [
            (format!("for (; {c} < ({ct}){len} && ({ct}){len} - {c} > {mas}{n}; {c} += {}{n}) {{", mas + 32), self.vueltas),
            (format!("for (; {c} < ({ct}){len}; {c} += 32{n}) {{"), 1),
        ] {
            self.push(cabeza);
            self.depth += 1;
            let mut escribe = Vec::new();
            for i in 0..vueltas {
                let d = self.tmp("ulong", format!("(ulong)({c} + {}{n})", 32 * i));
                let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
                let y = self.tmp(&te, y);
                let e = if it == "ulong" { d.clone() } else { self.tmp(it, format!("static_cast<{it}>({d})")) };
                let recien = Recien { buf: buf.clone(), mismos: tras.mismos.clone(), valor: y.clone() };
                self.bloques.as_mut().expect("par_blocks").recien = Some(recien);
                let cero = format!("static_cast<{it}>(0ul)");
                let r = self.vuelta_de_fold(tras.op, &tras.acc_ty, &acc, (&cero, ev), et, &e, &tras.idx_var, tras.body);
                self.bloques.as_mut().expect("par_blocks").recien = None;
                r?;
                escribe.push(format!("{buf}[{d}] = {y};"));
            }
            escribe.into_iter().for_each(|l| self.push(l));
            self.depth -= 1;
            self.push("}");
        }
        Ok(acc)
    }
}
