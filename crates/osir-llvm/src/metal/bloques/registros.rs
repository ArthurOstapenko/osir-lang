//! Un `par_blocks` en Metal con el bloque en registros mientras dura.
//!
//! Si cada hilo del grupo SIMD solo toca del bloque los elementos que le tocan a él (el `l`, el `l + 32`…) y son pocos,
//! no hace falta que pasen por la memoria: los lee al empezar, los lleva en registros de una vuelta a la siguiente y los
//! escribe al acabar. Sobran además las esperas entre tandas. Las cuentas van en el mismo orden, así que dan los mismos
//! bits que sin registros. En la DeltaNet de Qwen3.5, cuatro veces y media más rápido en un M4 (docs/07).
//!
//! Como lo leído sigue en memoria hasta el final, aquí sí se puede repetir. Las comprobaciones de subnormales son
//! entonces las mínimas para saber si hay **duda**, y si la hay el bloque se hace otra vez con el código de siempre. De
//! cada `f32` se sabe un mínimo y su grano (como en [`super::granos`]):
//!
//! - Lo que se lee tiene que ser 0 o al menos 2^-51 ([`LEIDO`]). Un producto de dos de esos es 0 de verdad o al menos
//!   2^-102, múltiplo de 2^-125, y las sumas de productos también lo son: ninguna puede ser subnormal.
//! - De una `fma` que no se sepa, basta con que el resultado llegue a 2^-51. Aquí un 0 también es duda.
//! - En las demás se mira igual lo que entra, y si ni así se sabe llevan la comprobación exacta.
//!
//! También los límites de las lecturas se comprueban una sola vez, antes del bucle de fuera ([`Spec`]).
//!
//! Lo que se escribe en los otros bloques se vuelve a escribir igual al repetir: ningún índice ni ninguna condición
//! puede salir de un flotante, y si el cuerpo lee uno de esos bloques no hay versión en registros.
use super::*;

/// Cuántos elementos lleva cada hilo, una versión por cada uno: bloques de 32, 64, 128 y 256.
const POR_HILO: [u32; 4] = [1, 2, 4, 8];
/// Lo que tiene que valer como poco un `f32` leído que no sea 0, en potencias de 2.
const LEIDO: i32 = -51;
/// Lo que se sabe de un `f32` correcto cualquiera: que es 0 o normal.
const NORMAL: Hecho = Hecho { minimo: -126, grano: -149 };

const DESENROLLA: &str = "#pragma clang loop unroll(full)";

/// De un `f32`: si no es 0 vale al menos 2^`minimo`, y es múltiplo de 2^`grano`.
#[derive(Clone, Copy, PartialEq)]
struct Hecho {
    minimo: i32,
    grano: i32,
}

impl Hecho {
    const LEIDO: Hecho = Hecho { minimo: LEIDO, grano: LEIDO - 23 };

    /// Un resultado que, sin redondear, es múltiplo de 2^`grano` y 0 o al menos 2^`minimo`. `None` si puede ser subnormal.
    fn exacto(minimo: i32, grano: i32) -> Option<Hecho> {
        let minimo = minimo.max(grano);
        (minimo >= -126).then_some(Hecho { minimo, grano: grano.max(minimo - 23) })
    }
}

/// La vuelta de un bucle repartido.
struct Vuelta {
    /// El contador de los elementos del hilo.
    u: String,
    /// Los temporales de dentro son los de detrás de este.
    desde: u32,
    cuerpo: RegionId,
    idx: String,
}

pub(in crate::metal) struct Registros {
    por_hilo: u32,
    /// Los bloques que van en registros, y si ya tienen dentro algo que valga.
    llenos: BTreeMap<String, bool>,
    escritos: HashSet<String>,
    sabido: Sabido,
    /// Con qué se calcula cada temporal.
    valores: HashMap<String, String>,
    vuelta: Option<Vuelta>,
}

/// Lo que se sabe en este punto. Lo aprendido dentro de una rama o de un bucle no vale fuera.
#[derive(Clone, Default)]
pub(in crate::metal) struct Sabido {
    hechos: HashMap<String, Hecho>,
    /// Lecturas repartidas que ya se han mirado, con el índice escrito sin temporales del bucle.
    miradas: HashSet<String>,
}

impl Registros {
    fn hecho(&self, v: &str) -> Hecho {
        if let Some(h) = self.sabido.hechos.get(v) {
            return *h;
        }
        let constante = v.strip_suffix('f').and_then(|v| v.parse::<f32>().ok());
        match constante {
            Some(0.0) => Hecho { minimo: 1 << 20, grano: 1 << 20 },
            Some(c) if c.is_normal() => {
                let exp = ((c.to_bits() >> 23) & 0xff) as i32 - 127;
                let mantisa = (c.to_bits() & 0x7f_ffff) | 0x80_0000;
                Hecho { minimo: exp, grano: exp - 23 + mantisa.trailing_zeros() as i32 }
            }
            _ => NORMAL,
        }
    }

    /// El temporal `n` vale lo que `e`.
    pub(in crate::metal) fn hereda(&mut self, e: &str, n: &str) {
        if let Some(h) = self.sabido.hechos.get(e) {
            self.sabido.hechos.insert(n.to_string(), *h);
        }
        self.valores.insert(n.to_string(), e.to_string());
    }

    /// `e` con los temporales de detrás de `desde` escritos por lo que valen. `None` si alguno no se sabe o sale muy largo.
    fn sin_temporales(&self, e: &str, desde: u32) -> Option<String> {
        let mut r = String::new();
        let mut resto = e;
        while !resto.is_empty() {
            let fin = resto.find(|c: char| !is_ident(c)).unwrap_or(resto.len());
            let (w, mas) = resto.split_at(fin.max(1));
            match w.strip_prefix('t').and_then(|k| k.parse::<u32>().ok()) {
                Some(k) if k > desde => r += &self.sin_temporales(self.valores.get(w)?, desde)?,
                _ => r += w,
            }
            if r.len() > COTA_MAX {
                return None;
            }
            resto = mas;
        }
        // El índice del bucle no llega a 256: cambiar de ancho no lo cambia.
        for t in ["uint", "ulong"] {
            let cambio = format!("static_cast<{t}>(@)");
            while r.contains(&cambio) {
                r = r.replace(&cambio, "@");
            }
        }
        Some(r)
    }
}

impl FnLowerer<'_> {
    /// Las versiones en registros del cuerpo que `k` acaba de traducir, o vacío si no se puede.
    pub(super) fn en_registros(&self, k: &mut KernelBuilder, b: &Bucle) -> String {
        let mut leidos = HashSet::new();
        bloques_leidos(self.m, b.body, &mut leidos);
        let suyos: Vec<String> = b.outs.iter().filter(|o| leidos.contains(&o.slice_var)).filter_map(|o| Some(k.bloque(&o.slice_var)?.0)).collect();
        if cuda() || k.limites.is_some() || suyos.is_empty() {
            return String::new();
        }
        let hechas = POR_HILO.iter().map(|&j| k.version_en_registros(j, &suyos, b)).collect::<MResult<Vec<_>>>();
        hechas.map(|v| v.concat()).unwrap_or_default()
    }
}

/// Los slices que se leen en la región `r`.
fn bloques_leidos(m: &Module, r: RegionId, leidos: &mut HashSet<String>) {
    fn mira(e: &Expr, leidos: &mut HashSet<String>) {
        if let Expr::Index(b, _) = e
            && let Expr::Var(v) = b.as_ref()
        {
            leidos.insert(v.clone());
        }
    }
    for nid in &m.region(r).nodes {
        let kind = &m.node(*nid).kind;
        if let NodeKind::Load { slice: Expr::Var(v), .. } = kind {
            leidos.insert(v.clone());
        }
        for_each_expr_in_kind(kind, &mut |e| mira(e, leidos));
        child_regions(kind).into_iter().for_each(|c| bloques_leidos(m, c, leidos));
    }
    terminator_exprs(&m.region(r).term).into_iter().for_each(|e| mira(e, leidos));
}

impl KernelBuilder<'_> {
    fn regs(&mut self) -> Option<&mut Registros> {
        self.bloques.as_mut()?.registros.as_mut()
    }

    /// ¿Se está traduciendo la versión en registros?
    pub(in crate::metal) fn va_en_registros(&self) -> bool {
        self.bloques.as_ref().is_some_and(|b| b.registros.is_some())
    }

    fn version_en_registros(&mut self, por_hilo: u32, suyos: &[String], b: &Bucle) -> MResult<String> {
        let (lineas, locals) = (std::mem::take(&mut self.lines), self.locals.clone());
        let regs = Registros {
            por_hilo,
            llenos: suyos.iter().map(|s| (s.clone(), false)).collect(),
            escritos: HashSet::new(),
            sabido: Sabido::default(),
            valores: HashMap::new(),
            vuelta: None,
        };
        self.bloques.as_mut().expect("bloques").registros = Some(regs);
        for c in self.capturas_f32() {
            self.regs().expect("registros").sabido.hechos.insert(c, Hecho::LEIDO);
        }
        self.depth += 1;
        let hecho = self.body(b.body, &vec![None; b.outs.len()]).and_then(|_| self.guarda_registros(suyos));
        self.depth -= 1;
        self.finish();
        self.bloques.as_mut().expect("bloques").registros = None;
        let cuerpo = std::mem::replace(&mut self.lines, lineas).join("\n");
        self.locals = locals;
        hecho?;
        let mut antes = String::new();
        for buf in suyos {
            let (_, elem) = self.bloques.as_ref().and_then(|b| b.de.values().find(|(n, _)| n == buf)).cloned().expect("bloque");
            let _ = writeln!(antes, "\t\t{} {buf}_r[{por_hilo}];", self.ty(&elem)?);
        }
        let mut caps: Vec<String> = self.capturas_f32().into_iter().collect();
        caps.sort();
        for c in caps {
            let _ = writeln!(antes, "\t\tosir_leido = min(osir_leido, osir_mag({c}) - 1u);");
        }
        let mide: Vec<String> = suyos.iter().map(|s| format!("{s}_len == {}ul", 32 * por_hilo)).collect();
        Ok(format!("\tif ({}) {{ // el bloque, en registros\n\t\tuint sub = 0u, osir_leido = 0xffffffffu;\n{antes}{cuerpo}\n\t}}\n", mide.join(" && ")))
    }

    /// Al acabar: si no hay duda, los registros a su bloque.
    fn guarda_registros(&mut self, suyos: &[String]) -> MResult<()> {
        let regs = self.regs().expect("registros");
        let (j, escritos) = (regs.por_hilo, regs.escritos.clone());
        self.push(format!("if (!simd_any(sub != 0u || osir_leido < {}u)) {{", (((127 + LEIDO) as u32) << 23) - 1));
        self.depth += 1;
        for buf in suyos.iter().filter(|s| escritos.contains(*s)) {
            self.push(DESENROLLA);
            self.push(format!("for (uint osir_u = 0u; osir_u < {j}u; ++osir_u) {{ {buf}[osir_u * 32u + osir_lane] = {buf}_r[osir_u]; }}"));
        }
        self.push("osir_hecho = true;");
        self.depth -= 1;
        self.push("}");
        Ok(())
    }

    /// `v` se ha leído: 0 o al menos 2^[`LEIDO`], o hay duda.
    pub(super) fn mira_leido(&mut self, v: &str) {
        let regs = self.regs().expect("registros");
        if let Some(Vuelta { desde, .. }) = &regs.vuelta
            && let Some(donde) = regs.sin_temporales(v, *desde)
            && donde.contains('[')
            && !regs.sabido.miradas.insert(donde)
        {
            regs.sabido.hechos.insert(v.to_string(), Hecho::LEIDO);
            return;
        }
        self.push(format!("osir_leido = min(osir_leido, osir_mag({v}) - 1u);"));
        self.regs().expect("registros").sabido.hechos.insert(v.to_string(), Hecho::LEIDO);
    }

    /// Lee los bloques que aún no están en registros. Va antes de lo primero que los use, y fuera de todo bucle.
    pub(in crate::metal) fn llena_registros(&mut self) {
        let Some(regs) = self.regs() else { return };
        let j = regs.por_hilo;
        let faltan: Vec<String> = regs.llenos.iter_mut().filter(|(_, l)| !**l).map(|(b, l)| (*l = true, b.clone()).1).collect();
        for buf in faltan {
            let f32_ = self.bloques.as_ref().is_some_and(|b| b.de.values().any(|(n, t)| *n == buf && is_f32(t)));
            let mira = if f32_ { format!(" osir_leido = min(osir_leido, osir_mag({buf}_r[osir_u]) - 1u);") } else { String::new() };
            self.push(DESENROLLA);
            self.push(format!("for (uint osir_u = 0u; osir_u < {j}u; ++osir_u) {{ {buf}_r[osir_u] = {buf}[osir_u * 32u + osir_lane];{mira} }}"));
        }
    }

    /// Lo que se sabe aquí, para volver a ello al salir de una rama o de un bucle.
    pub(in crate::metal) fn sabido(&self) -> Option<Sabido> {
        Some(self.bloques.as_ref()?.registros.as_ref()?.sabido.clone())
    }

    pub(in crate::metal) fn pon_sabido(&mut self, sabido: Option<Sabido>) {
        if let (Some(r), Some(s)) = (self.regs(), sabido) {
            r.sabido = s;
        }
    }

    /// Qué bloques están ya en registros, para las dos ramas de un `gamma`.
    pub(in crate::metal) fn llenos(&self) -> BTreeMap<String, bool> {
        self.bloques.as_ref().and_then(|b| b.registros.as_ref()).map(|r| r.llenos.clone()).unwrap_or_default()
    }

    pub(in crate::metal) fn pon_llenos(&mut self, llenos: BTreeMap<String, bool>) {
        if let Some(r) = self.regs() {
            r.llenos = llenos;
        }
    }

    /// `buf[i]` de un bloque: solo el elemento de esta vuelta.
    pub(in crate::metal) fn lee_registro(&mut self, buf: &str, elem: &TypeExpr, idx: &Expr) -> MResult<(String, TypeExpr)> {
        let m = self.m;
        let regs = self.regs().expect("registros");
        let Some(Vuelta { u, cuerpo, idx: mio, .. }) = regs.vuelta.as_ref().filter(|_| regs.llenos.contains_key(buf)) else {
            return Err(self.err("the block does not fit in registers"));
        };
        let lee = format!("{buf}_r[{u}]");
        if !es_la_vuelta(m, *cuerpo, mio, idx) {
            return Err(self.err("the block does not fit in registers"));
        }
        let v = self.tmp(&self.ty(elem)?, lee);
        if is_f32(elem) {
            self.regs().expect("registros").sabido.hechos.insert(v.clone(), Hecho::LEIDO);
        }
        Ok((v, elem.clone()))
    }

    /// Una operación `f32`, sin comprobar si no hace falta.
    pub(in crate::metal) fn f32_en_registros(&mut self, f: &str, args: &[&str]) -> String {
        let e = match (f, args) {
            ("add" | "sub" | "mul", [a, b]) => format!("({a} {} {b})", arith_sym(f)),
            ("fma", [a, b, c]) => format!("fma({a}, {b}, {c})"),
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => return format!("({a} {} {b})", cmp_sym(f)),
            ("min", [a, b]) => return fmin_expr(a, b, false),
            ("max", [a, b]) => return fmin_expr(a, b, true),
            ("sqrt", [a]) => return format!("precise::sqrt({a})"),
            ("floor" | "ceil", [a]) => return format!("{f}({a})"),
            ("div", _) => return format!("osir_ndiv({}, sub)", args.join(", ")),
            _ => return format!("osir_{f}({}, sub)", args.join(", ")),
        };
        let regs = self.regs().expect("registros");
        let de = |h: &[Hecho]| match (f, h) {
            ("mul", [x, y]) => Hecho::exacto(x.minimo + y.minimo, x.grano + y.grano),
            (_, [x, y]) => Hecho::exacto(-1000, x.grano.min(y.grano)),
            (_, [x, y, z]) => Hecho::exacto(-1000, (x.grano + y.grano).min(z.grano)),
            _ => None,
        };
        let hechos: Vec<Hecho> = args.iter().map(|a| regs.hecho(a)).collect();
        let mejor: Vec<Hecho> = hechos.iter().map(|h| if h.minimo < LEIDO { Hecho::LEIDO } else { *h }).collect();
        let hecho = match (de(&hechos), de(&mejor)) {
            (Some(h), _) => h,
            (None, Some(h)) if f != "fma" => {
                for (a, _) in args.iter().zip(&hechos).filter(|(_, h)| h.minimo < LEIDO) {
                    self.mira_leido(a);
                }
                h
            }
            _ if f != "fma" => return format!("osir_n{f}({}, sub)", args.join(", ")),
            _ => {
                let r = self.tmp("float", e);
                self.push(format!("osir_leido = min(osir_leido, osir_mag({r}));"));
                self.regs().expect("registros").sabido.hechos.insert(r.clone(), Hecho::LEIDO);
                return r;
            }
        };
        self.regs().expect("registros").sabido.hechos.insert(e.clone(), hecho);
        e
    }

    /// Un `theta_while` en registros: los límites de lo que lee se comprueban una vez, con el índice en su intervalo.
    /// `f` recibe el contador, de 32 bits, y traduce el cuerpo.
    pub(in crate::metal) fn while_en_registros(&mut self, max: &str, f: impl FnOnce(&mut Self, &str) -> MResult<()>) -> MResult<()> {
        self.llena_registros();
        let sabido = self.sabido();
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let (c, d) = (self.fresh(), self.fresh());
        if let Some((_, fin)) = self.cota(max, &TypeExpr::u64_wrap()) {
            self.guarda(format!("{fin} >= 1ul && {fin} <= 0x7ffffffful"));
            self.pon_cota(&d, "0ul".into(), format!("({fin} - 1ul)"));
        } else {
            return Err(self.err("this `theta_while` does not fit in registers"));
        }
        let antes = std::mem::take(&mut self.lines);
        self.push(format!("for (uint {c} = 0u; {c} < (uint)({max}); ++{c}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = {c};"));
        let r = f(self, &d);
        self.depth -= 1;
        self.push("}");
        self.pon_sabido(sabido);
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        r?;
        self.con_guardas(spec.map(|s| s.guardas).unwrap_or_default(), bucle);
        Ok(())
    }

    /// `bucle` si se cumplen las `guardas`, y si no, duda.
    fn con_guardas(&mut self, guardas: Vec<String>, bucle: Vec<String>) {
        let mut unicas: Vec<String> = Vec::new();
        sin_implicadas(guardas).into_iter().for_each(|g| if !unicas.contains(&g) { unicas.push(g) });
        if unicas.is_empty() {
            self.lines.extend(bucle);
            return;
        }
        self.push(format!("if ({}) {{", unicas.join(" && ")));
        self.lines.extend(bucle);
        self.push("} else { sub = 1u; }");
    }

    /// Las vueltas de un bucle repartido sobre `0..len`, con `len` = 32 · `por_hilo`.
    fn vueltas_en_registros(&mut self, len: &str, it: &str, cuerpo: RegionId, idx_var: &str, idx_ty: &TypeExpr, f: impl FnOnce(&mut Self, &str) -> MResult<()>) -> MResult<()> {
        let j = self.regs().expect("registros").por_hilo;
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let desde = self.next;
        let mide = format!("((ulong)({len})) == {}ul", 32 * j);
        let fuera = self.cota(len, &TypeExpr::u64_wrap()).is_some_and(|(a, b)| a == b);
        if fuera {
            self.guarda(mide.clone());
        }
        let (u, d) = (self.fresh(), self.fresh());
        let antes = std::mem::take(&mut self.lines);
        self.push(DESENROLLA);
        self.push(format!("for (uint {u} = 0u; {u} < {j}u; ++{u}) {{"));
        self.depth += 1;
        self.push(format!("const {it} {d} = static_cast<{it}>({u} * 32u + osir_lane);"));
        self.pon_cota(&d, "0ul".into(), format!("{}ul", 32 * j - 1));
        self.locals.insert(idx_var.to_string(), (d.clone(), idx_ty.clone()));
        let regs = self.regs().expect("registros");
        regs.valores.insert(d.clone(), "@".into());
        regs.vuelta = Some(Vuelta { u: u.clone(), desde, cuerpo, idx: idx_var.to_string() });
        let r = self.en_carril(|k| f(k, &u));
        self.regs().expect("registros").vuelta = None;
        self.depth -= 1;
        self.push("}");
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        r?;
        let mut guardas = spec.map(|s| s.guardas).unwrap_or_default();
        if !fuera {
            guardas.push(mide);
        }
        self.con_guardas(guardas, bucle);
        Ok(())
    }

    /// Un `fold` que lee el bloque, repartido como el de [`KernelBuilder::fold`] y con las sumas en el mismo orden.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::metal) fn fold_en_registros(&mut self, op: ReduceOp, acc_ty: &TypeExpr, sv: &str, ev: &str, et: &TypeExpr, iv: &str, idx_var: &str, body: RegionId) -> MResult<String> {
        let (it, at) = (self.ty(et)?, self.ty(acc_ty)?);
        let desde_0 = matches!(sv, "static_cast<uint>(0ul)" | "static_cast<ulong>(0ul)" | "0ul" | "0u");
        if !self.todos() || self.inline_depth != 0 || !desde_0 || reduce_tree_ok(op, acc_ty).is_err() || !matches!(it.as_str(), "ulong" | "uint") || !fold_reads_contiguous(self.m, body, idx_var, self.wide) {
            return Err(self.err("this `fold` does not fit in registers"));
        }
        self.llena_registros();
        let id = reduce_identity(op, acc_ty, &at).map_err(|e| self.err(e))?;
        let acc = self.fresh();
        self.push(format!("{at} {acc} = {id};"));
        // Dentro, lo acumulado es múltiplo de 2^-126: lo es la identidad, y lo que se suma se mira hasta que lo sea. Si no se
        // pudiera, la suma llevaría su comprobación entera y no se apoyaría en esto.
        let acumula = op == ReduceOp::Add && is_f32(acc_ty);
        let entero = Hecho { minimo: -126, grano: -126 };
        if acumula {
            self.regs().expect("registros").sabido.hechos.insert(acc.clone(), entero);
        }
        let mut cabe = false;
        self.vueltas_en_registros(ev, &it, body, idx_var, et, |k, _| {
            let ys = k.body(body, &[Some(acc_ty.clone())])?;
            let [(y, yt)] = ys.as_slice() else {
                return Err(k.err("`fold` body must yield exactly one value"));
            };
            if k.ty(yt)? != at {
                return Err(k.err("`fold` contribution has the wrong type"));
            }
            let comb = k.reduce_step(op, acc_ty, &acc, y)?;
            cabe = acumula && k.regs().expect("registros").hecho(&comb).grano >= -126;
            k.push(format!("{acc} = {comb};"));
            Ok(())
        })?;
        let hechos = &mut self.regs().expect("registros").sabido.hechos;
        if cabe { hechos.insert(acc.clone(), entero) } else { hechos.remove(&acc) };
        let (o, otro) = (self.fresh(), self.fresh());
        self.push(DESENROLLA);
        self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
        self.depth += 1;
        let cambia = if matches!(at.as_str(), "long" | "ulong") { format!("as_type<{at}>(osir_shfl_xor(as_type<uint2>({acc}), {o}))") } else { format!("osir_shfl_xor({acc}, {o})") };
        self.push(format!("const {at} {otro} = {cambia};"));
        if cabe {
            self.regs().expect("registros").sabido.hechos.insert(otro.clone(), entero);
        }
        let comb = self.reduce_step(op, acc_ty, &acc, &otro)?;
        self.push(format!("{acc} = {comb};"));
        self.depth -= 1;
        self.push("}");
        let comb = self.reduce_step(op, acc_ty, iv, &acc)?;
        let total = self.tmp(&at, comb);
        Ok(total)
    }

    /// Un `par_for` sobre un bloque.
    pub(super) fn par_for_en_registros(&mut self, (buf, elem): &(String, TypeExpr), idx_var: &str, body: RegionId) -> MResult<()> {
        let mut lee = HashSet::new();
        bloques_leidos(self.m, body, &mut lee);
        let lee_bloque = lee.iter().any(|v| self.bloque(v).is_some());
        let suyo = self.regs().expect("registros").llenos.contains_key(buf);
        if lee_bloque {
            self.llena_registros();
        }
        self.vueltas_en_registros(&format!("{buf}_len"), "ulong", body, idx_var, &TypeExpr::u64_wrap(), |k, u| {
            let ys = k.body(body, &[Some(elem.clone())])?;
            let [(y, yt)] = ys.as_slice() else {
                return Err(k.err("`par_for` body must yield exactly one value"));
            };
            let t = k.ty(elem)?;
            if k.ty(yt)? != t {
                return Err(k.err("value written to a block has the wrong type"));
            }
            let y = k.tmp(&t, y);
            if !suyo {
                k.push(format!("{buf}[{u} * 32u + osir_lane] = {y};"));
                return Ok(());
            }
            if is_f32(elem) && k.regs().expect("registros").hecho(&y).minimo < LEIDO {
                k.mira_leido(&y);
            }
            k.push(format!("{buf}_r[{u}] = {y};"));
            Ok(())
        })?;
        let regs = self.regs().expect("registros");
        if suyo {
            regs.llenos.insert(buf.clone(), true);
            regs.escritos.insert(buf.clone());
        }
        Ok(())
    }

    /// En registros, de un flotante solo sale otro flotante: lo que se escribe y dónde no depende de una cuenta con dudas.
    pub(in crate::metal) fn solo_flotantes(&self, de: &TypeExpr, a: &TypeExpr) -> MResult<()> {
        if self.va_en_registros() && matches!(de, TypeExpr::Float { .. }) && !matches!(a, TypeExpr::Float { .. }) {
            return Err(self.err("an integer or a `bool` that comes from a float"));
        }
        Ok(())
    }

    /// ¿Lee este cuerpo alguno de los bloques?
    pub(in crate::metal) fn lee_bloques(&self, body: RegionId) -> bool {
        let mut lee = HashSet::new();
        bloques_leidos(self.m, body, &mut lee);
        lee.iter().any(|v| self.bloque(v).is_some())
    }
}

/// Las guardas sin las sumas `E <= 2^32 - 1` que ya cumple otra `E + … < n`: basta con que `n` no pase de 2^32, que es igual
/// para todos los hilos y la GPU lo mira una vez. Ninguna suma da la vuelta: son unos pocos números de 32 bits, y los
/// productos llevan su propia guarda.
fn sin_implicadas(guardas: Vec<String>) -> Vec<String> {
    const CABE: &str = " <= 4294967295ul";
    let lecturas: Vec<(String, String)> =
        guardas.iter().filter_map(|g| g.rsplit_once(" < ")).filter(|(_, n)| n.ends_with("_len")).map(|(e, n)| (e.to_string(), n.to_string())).collect();
    let mut salen = Vec::new();
    for g in guardas {
        // `(a + b)`, con temporales: las demás no dependen del hilo.
        let cabe = g.strip_suffix(CABE).filter(|e| temporales(e).next().is_some() && suma(e));
        let implica = cabe.and_then(|e| {
            lecturas.iter().find(|(f, _)| {
                let mut f = f.as_str();
                while f != e {
                    let Some(dentro) = f.strip_prefix('(').filter(|_| suma(f)).and_then(|r| r.rfind(" + ").map(|i| &r[..i])) else { return false };
                    f = dentro;
                }
                true
            })
        });
        salen.push(match implica {
            Some((_, n)) => format!("{n} <= 4294967296ul"),
            None => g,
        });
    }
    salen
}

/// ¿Es `e` una suma `(a + b)`, con `b` sin más sumas?
fn suma(e: &str) -> bool {
    e.ends_with(')') && e.rfind(" + ").is_some_and(|i| {
        let b = &e[i + 3..e.len() - 1];
        b.matches('(').count() == b.matches(')').count()
    })
}

/// ¿Es `e` el índice `idx` del bucle de `cuerpo`, quizá con otro ancho?
fn es_la_vuelta(m: &Module, cuerpo: RegionId, idx: &str, e: &Expr) -> bool {
    let Expr::Var(v) = e else { return false };
    v == idx
        || m.region(cuerpo).nodes.iter().any(|n| {
            let n = m.node(*n);
            n.bindings.first() == Some(v)
                && matches!(&n.kind, NodeKind::Cast { target_ty: TypeExpr::Int { width, .. }, value } if int_bits(*width) >= 32 && es_la_vuelta(m, cuerpo, idx, value))
        })
}
