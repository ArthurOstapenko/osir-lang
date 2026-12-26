//! Productos con pesos de 4 bits guardados en paneles de 64 filas: cada elemento de salida
//! es `Σ_g s[g] · (Σ_l nibble(q[g, l]) · x[g, l] ± nibble(z[g]) · xs[g])`, con el número de
//! fila como dígito rápido de `q`, `s` y `z`. En SME2, `LUTI4` pasa los 64 códigos de una
//! columna (32 bytes) a `f32` y un `FMLA` de cuatro vectores sobre ZA los suma en las 64
//! filas a la vez, sin sumas horizontales.
//!
//! Se reconoce por los índices, con el mismo análisis de dígitos que los demás productos
//! (`Aff`, `refine`). Usa solo lo que permite `reassoc`: reordenar las sumas y contraer en
//! FMA. La escala se aplica una vez por grupo, después de sumar sus columnas. Una guarda en
//! ejecución comprueba la descomposición, los desbordamientos y los límites; si falla, corre
//! el bucle de siempre.
use super::*;

/// Filas por panel: cuatro vectores de streaming de 16 `f32`, 32 bytes de códigos.
const LANES: u64 = 64;
/// Bytes de una columna de códigos del panel.
const COL: u64 = LANES / 2;
/// Columnas por vuelta del núcleo (una carga de cuatro vectores de bytes).
const STEP: u64 = 8;
/// Pasos `LUTI4` + `FMLA` por parte: unos 80 µs de un hilo en el M4. Los hilos comparten la
/// unidad SME, así que partir un producto pequeño gana poco (de 91 a 61 µs con 40.000 en
/// 8224 × 1024) y, con la máquina ocupada, despertar al otro hilo cuesta más que eso.
const GRAIN: u64 = 120_000;
/// Átomo del bucle de columnas: no es un dígito de la salida.
const COLUMN: &str = "column";

/// Lectura con índice `konst + Σ coef[t]·dígito_t + g·grupo + l·columna`.
#[derive(Debug)]
struct Read {
    slice: String,
    coef: Vec<Poly>,
    konst: Poly,
    g: Poly,
    l: Poly,
}

#[derive(Debug)]
pub(in crate::generic) struct Nibble {
    /// Dígitos de la salida: paridad de la fila, pareja de filas, panel y, si hay, lote.
    cuts: Vec<Mono>,
    groups: Expr,
    cols: u64,
    q: Read,
    x: Read,
    s: Read,
    /// Código del cero, suma de x del grupo y si se resta.
    zero: Option<(Read, Read, bool)>,
}

type At = (String, Aff);

/// Valores que puede tomar un nodo del cuerpo.
#[derive(Clone, Debug)]
enum Val {
    Float(At),
    Byte(At),
    Small(Aff),
    Shifted(At, Aff),
    Code(At, Aff),
    CodeF(At, Aff),
    /// código · f32
    Prod(At, Aff, At),
    /// Suma de las columnas de un grupo.
    Dot(Box<Group>),
    /// La misma, por su escala.
    Term(Box<Group>, At),
}

#[derive(Clone, Debug)]
struct Group {
    cols: u64,
    q: (At, Aff),
    x: At,
    zero: Option<((At, Aff), At, bool)>,
}

struct Scope<'a> {
    module: &'a Module,
    bound: &'a HashSet<String>,
}

fn loose(sem: &FloatSem) -> bool {
    matches!(sem, FloatSem::Reassoc { .. } | FloatSem::Approx { .. })
}

fn loose_f32(ty: &TypeExpr) -> bool {
    matches!(ty, TypeExpr::Float { width: FloatWidth::F32, sem } if loose(sem))
}

fn uint(ty: &TypeExpr) -> bool {
    matches!(ty, TypeExpr::Int { signed: false, width: IntWidth::W32 | IntWidth::W64, sem: IntSem::Wrap })
}

/// `fold<+>` en `f32` reasociable desde +0.0 y desde el índice 0.
fn sum_fold(kind: &NodeKind) -> Option<(&Expr, &String, RegionId)> {
    match kind {
        NodeKind::Fold { op: ReduceOp::Add, acc_ty, start, end, init, idx_var, body, .. }
            if loose_f32(acc_ty)
                && lit_u64(start) == Some(0)
                && matches!(init, Expr::Lit(Literal::Float(z), _) if *z == 0.0 && z.is_sign_positive()) =>
        {
            Some((end, idx_var, *body))
        }
        _ => None,
    }
}

/// Operación de índices. `u64.and` no lleva semántica (no puede desbordar), y `abs_op` la pide.
fn index_op(name: &str, sem: Option<&OpSem>, args: &[Expr], env: &HashMap<String, Aff>, bound: &HashSet<String>) -> Option<Aff> {
    let sem = if name == "u64.and" { Some(&OpSem::Int(IntSem::Wrap)) } else { sem };
    abs_op(name, sem, args, env, bound)
}

impl Scope<'_> {
    fn val(&self, e: &Expr, env: &HashMap<String, Aff>, vals: &HashMap<String, Val>) -> Option<Val> {
        match e {
            Expr::Var(v) => vals.get(v).cloned(),
            Expr::Index(x, idx) => Some(Val::Float(self.at(x, idx, env)?)),
            _ => None,
        }
    }

    fn at(&self, x: &Expr, idx: &Expr, env: &HashMap<String, Aff>) -> Option<At> {
        let Expr::Var(s) = x else { return None };
        (!self.bound.contains(s)).then_some(())?;
        Some((s.clone(), abs_expr(idx, env, self.bound)?))
    }

    /// El valor que cede la región de un `fold`. `None` si algún nodo no encaja.
    fn region(&self, id: RegionId, mut env: HashMap<String, Aff>, mut vals: HashMap<String, Val>, inner: bool) -> Option<Val> {
        let reg = self.module.region(id);
        for &nid in &reg.nodes {
            let node = self.module.node(nid);
            let [name] = node.bindings.as_slice() else { return None };
            let v = match &node.kind {
                NodeKind::Const { lit: Literal::UInt(c), .. } => {
                    env.insert(name.clone(), Aff::konst(Poly::lit(*c)));
                    continue;
                }
                NodeKind::Cast { target_ty, value: Expr::Index(x, idx) } if uint(target_ty) => Val::Byte(self.at(x, idx, &env)?),
                NodeKind::Cast { target_ty, value: Expr::Index(x, idx) } if loose_f32(target_ty) => Val::Float(self.at(x, idx, &env)?),
                NodeKind::Cast { target_ty, value } => match self.val(value, &env, &vals) {
                    Some(Val::Code(q, sh)) if loose_f32(target_ty) => Val::CodeF(q, sh),
                    None if uint(target_ty) => Val::Small(abs_expr(value, &env, self.bound)?),
                    _ => return None,
                },
                NodeKind::PrimOp { name: op, sem, args } => {
                    if let Some(a) = index_op(op, sem.as_ref(), args, &env, self.bound) {
                        env.insert(name.clone(), a);
                        continue;
                    }
                    self.op(op, sem.as_ref(), args, &env, &vals)?
                }
                kind if !inner => {
                    let (end, l, body) = sum_fold(kind)?;
                    let cols = lit_u64(end)?;
                    let mut env = env.clone();
                    env.insert(l.clone(), Aff::atom(Some(Dig { place: Mono::var(COLUMN), range: None })));
                    let Val::Prod(q, sh, x) = self.region(body, env, vals.clone(), true)? else { return None };
                    Val::Dot(Box::new(Group { cols, q: (q, sh), x, zero: None }))
                }
                _ => return None,
            };
            vals.insert(name.clone(), v);
        }
        match terminator_exprs(&reg.term).as_slice() {
            [e] => self.val(e, &env, &vals),
            _ => None,
        }
    }

    fn op(&self, name: &str, sem: Option<&OpSem>, args: &[Expr], env: &HashMap<String, Aff>, vals: &HashMap<String, Val>) -> Option<Val> {
        let [ea, eb] = args else { return None };
        let a = self.val(ea, env, vals)?;
        match name {
            "u32.shr" | "u64.shr" if matches!(sem, Some(OpSem::Int(IntSem::Wrap))) => {
                let Val::Byte(q) = a else { return None };
                let sh = match self.val(eb, env, vals) {
                    Some(Val::Small(s)) => s,
                    None => abs_expr(eb, env, self.bound)?,
                    _ => return None,
                };
                Some(Val::Shifted(q, sh))
            }
            "u32.and" | "u64.and" if lit_u64(eb) == Some(15) => match a {
                Val::Shifted(q, sh) => Some(Val::Code(q, sh)),
                _ => None,
            },
            "f32.mul" | "f32.add" | "f32.sub" if matches!(sem, Some(OpSem::Float(s)) if loose(s)) => {
                let b = self.val(eb, env, vals)?;
                match (&name[4..], a, b) {
                    ("mul", Val::CodeF(q, sh), Val::Float(x)) | ("mul", Val::Float(x), Val::CodeF(q, sh)) => Some(Val::Prod(q, sh, x)),
                    ("mul", Val::Dot(d), Val::Float(s)) | ("mul", Val::Float(s), Val::Dot(d)) => Some(Val::Term(d, s)),
                    // dot ± cero·xs. `cero·xs − dot` cambia el signo del grupo: no encaja.
                    (o @ ("add" | "sub"), Val::Dot(mut d), Val::Prod(z, sh, xs)) if d.zero.is_none() => {
                        d.zero = Some(((z, sh), xs, o == "sub"));
                        Some(Val::Dot(d))
                    }
                    ("add", Val::Prod(z, sh, xs), Val::Dot(mut d)) if d.zero.is_none() => {
                        d.zero = Some(((z, sh), xs, false));
                        Some(Val::Dot(d))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Separa el átomo de la columna; `None` si aparece dentro de un cociente o un resto.
fn split_column(a: &Aff) -> Option<(Aff, Poly)> {
    let mut rest = Aff { terms: Vec::new(), konst: a.konst.clone() };
    let mut l = Poly::default();
    for (c, atom) in &a.terms {
        match atom {
            Some(d) if d.place.vars.iter().any(|v| v == COLUMN) => {
                if d.place != Mono::var(COLUMN) || d.range.is_some() {
                    return None;
                }
                l = l.add(c)?;
            }
            _ => rest.terms.push((c.clone(), atom.clone())),
        }
    }
    Some((rest, l))
}

fn read((slice, a): &At, cuts: &[Mono]) -> Option<Read> {
    let (rest, l) = split_column(a)?;
    let (coef, konst, g) = refine(&rest, cuts)?;
    Some(Read { slice: slice.clone(), coef, konst, g, l })
}

pub(super) fn classify(module: &Module, lp: &LoopParts) -> Option<Nibble> {
    if lp.kind != LoopKind::For || lp.in_slice.is_some() {
        return None;
    }
    let reg = module.region(lp.body);
    let mut bound = HashSet::new();
    collect_bound_names(module, lp.body, &mut bound);
    let sc = Scope { module, bound: &bound };
    let mut env: HashMap<String, Aff> = HashMap::new();
    env.insert(lp.idx_var.clone(), Aff::atom(Some(Dig { place: Mono::lit(1), range: None })));
    let mut vals: HashMap<String, Val> = HashMap::new();
    let mut found: Option<(Expr, Group, At)> = None;
    let mut result: HashSet<&str> = HashSet::new();
    for &id in &reg.nodes {
        let node = module.node(id);
        let [name] = node.bindings.as_slice() else { return None };
        match &node.kind {
            NodeKind::Const { lit: Literal::UInt(c), .. } => {
                env.insert(name.clone(), Aff::konst(Poly::lit(*c)));
            }
            NodeKind::PrimOp { name: op, sem, args } => {
                env.insert(name.clone(), index_op(op, sem.as_ref(), args, &env, &bound)?);
            }
            // El resultado, de vuelta a la semántica de la salida: no cambia ningún bit.
            NodeKind::Cast { target_ty: TypeExpr::Float { width: FloatWidth::F32, .. }, value: Expr::Var(v) } if result.contains(v.as_str()) => {
                result.insert(name);
            }
            NodeKind::Cast { target_ty, value } if uint(target_ty) => {
                vals.insert(name.clone(), Val::Small(abs_expr(value, &env, &bound)?));
            }
            kind if found.is_none() => {
                let (end, g, body) = sum_fold(kind)?;
                match end {
                    Expr::Lit(Literal::UInt(_), _) => {}
                    Expr::Var(v) if !bound.contains(v) => {}
                    _ => return None,
                }
                let mut inner = env.clone();
                inner.insert(g.clone(), Aff::atom(None));
                let Val::Term(d, s) = sc.region(body, inner, vals.clone(), false)? else { return None };
                found = Some((end.clone(), *d, s));
                result.insert(name);
            }
            _ => return None,
        }
    }
    match terminator_exprs(&reg.term).as_slice() {
        [Expr::Var(y)] if result.contains(y.as_str()) => {}
        _ => return None,
    }
    let (groups, d, s) = found?;
    if d.cols == 0 || !d.cols.is_multiple_of(STEP) {
        return None;
    }

    let mut ats: Vec<&Aff> = vec![&d.q.0.1, &d.q.1, &d.x.1, &s.1];
    if let Some(((z, zsh), xs, _)) = &d.zero {
        ats.extend([&z.1, zsh, &xs.1]);
    }
    let mut cuts = vec![Mono::lit(1)];
    for a in ats {
        for (_, atom) in &a.terms {
            let Some(d) = atom else { continue };
            if d.place.vars.iter().any(|v| v == COLUMN) {
                continue;
            }
            cuts.push(d.place.clone());
            if let Some(q) = &d.range {
                cuts.push(d.place.mul(q)?);
            }
        }
    }
    cuts.sort_by_key(|x| (x.vars.len(), x.lit));
    cuts.dedup();
    if !matches!(cuts.len(), 3 | 4)
        || cuts[..3] != [Mono::lit(1), Mono::lit(2), Mono::lit(LANES)]
        || cuts.windows(2).any(|w| w[1].div(&w[0]).is_none_or(|q| q.is_one()))
    {
        return None;
    }

    // Peso al que apunta cada dígito fino: paridad, pareja, panel, lote.
    let lits = |r: &Read, parity: u64, pair: u64, l: u64| {
        r.coef[0] == Poly::lit(parity) && r.coef[1] == Poly::lit(pair) && r.l == Poly::lit(l)
    };
    let no_batch = |r: &Read| r.coef.get(3).is_none_or(Poly::is_zero);
    let shift_ok = |sh: &Aff| {
        refine(sh, &cuts).is_some_and(|(c, k, g)| {
            c[0] == Poly::lit(4) && c[1..].iter().all(Poly::is_zero) && k.is_zero() && g.is_zero()
        })
    };
    let (q, x, s) = (read(&d.q.0, &cuts)?, read(&d.x, &cuts)?, read(&s, &cuts)?);
    if !shift_ok(&d.q.1)
        || !lits(&q, 0, 1, COL)
        || !lits(&s, 1, 2, 0)
        || !lits(&x, 0, 0, 1)
        || !x.coef[2].is_zero()
        || !no_batch(&q)
        || !no_batch(&s)
    {
        return None;
    }
    let zero = match &d.zero {
        None => None,
        Some(((z, zsh), xs, neg)) => {
            let (z, xs) = (read(z, &cuts)?, read(xs, &cuts)?);
            if !shift_ok(zsh) || !lits(&z, 0, 1, 0) || !no_batch(&z) || !lits(&xs, 0, 0, 0) || !xs.coef[2].is_zero() {
                return None;
            }
            Some((z, xs, *neg))
        }
    };
    Some(Nibble { cuts, groups, cols: d.cols, q, x, s, zero })
}

impl Nibble {
    /// Cada lectura con el último desplazamiento de columna y si es de códigos.
    fn reads(&self) -> Vec<(&Read, u64, bool)> {
        let mut v = vec![(&self.q, COL * (self.cols - 1), true), (&self.x, self.cols - 1, false), (&self.s, 0, false)];
        if let Some((z, xs, _)) = &self.zero {
            v.extend([(z, 0, true), (xs, 0, false)]);
        }
        v
    }
}

/// Tamaños en registros: valores de cada dígito, posición del lote y grupos.
struct Shape {
    r: Vec<String>,
    top: String,
    groups: String,
}

impl Em<'_> {
    fn nibble_shape(&mut self, b: &mut Body, lp: &LoopParts, n: &Nibble, ovf: &mut Option<Vec<String>>) -> LResult<Shape> {
        let total = self.slice_of(b, &lp.out_slice)?.len.clone();
        let (groups, _) = self.eval_scalar(b, &n.groups, Some(&TypeExpr::u64_wrap()))?;
        let top = self.gemm_mono(b, n.cuts.last().expect("cuts"), ovf)?;
        let mut r = Vec::new();
        for w in n.cuts.windows(2) {
            let q = w[1].div(&w[0]).expect("divisible cuts");
            r.push(self.gemm_mono(b, &q, &mut None)?);
        }
        // La posición del último dígito puede ser 0: la guarda lo ve antes de usarlo.
        let (z, d, q) = (self.tmp("nz"), self.tmp("nd"), self.tmp("nq"));
        emit(b, format!("{z} = icmp eq i64 {top}, 0"));
        emit(b, format!("{d} = select i1 {z}, i64 1, i64 {top}"));
        emit(b, format!("{q} = udiv i64 {total}, {d}"));
        r.push(q);
        Ok(Shape { r, top, groups })
    }

    /// Intenta bajar el `par_for` como producto de códigos de 4 bits en paneles.
    pub(in crate::generic) fn try_nibble(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<bool> {
        if !self.plan.gemm_sme2 {
            return Ok(false);
        }
        let Some(n) = classify(self.module, lp) else { return Ok(false) };
        let types_ok = n.reads().iter().all(|(r, _, code)| {
            matches!(b.vals.get(&r.slice), Some(V::Slice(s)) if s.atomic.is_none() && matches!(s.mem, Mem::Scalar(_))
                && if *code {
                    matches!(s.elem, TypeExpr::Int { signed: false, width: IntWidth::W8, .. })
                } else {
                    matches!(s.elem, TypeExpr::Float { width: FloatWidth::F32, .. })
                })
        });
        if !types_ok || !self.gemm_out_private(b, lp) || self.loop_reads_out(lp) {
            return Ok(false);
        }

        let mut ovf = Some(Vec::new());
        let sh = self.nibble_shape(b, lp, &n, &mut ovf)?;
        let total = self.slice_of(b, &lp.out_slice)?.len.clone();
        let mut conds = Vec::new();
        for x in [&sh.top, &total, &sh.groups] {
            let c = self.tmp("nnz");
            emit(b, format!("{c} = icmp ne i64 {x}, 0"));
            conds.push(c);
        }
        let (back, exact, last) = (self.tmp("nback"), self.tmp("nexact"), self.tmp("nlast"));
        emit(b, format!("{back} = mul i64 {}, {}", sh.r.last().expect("digits"), sh.top));
        emit(b, format!("{exact} = icmp eq i64 {back}, {total}"));
        conds.push(exact);
        emit(b, format!("{last} = sub i64 {}, 1", sh.groups));
        for (rd, col, _) in n.reads() {
            let mut acc = self.gemm_poly(b, &rd.konst, &mut ovf)?;
            for (c, r) in rd.coef.iter().zip(&sh.r) {
                if c.is_zero() {
                    continue;
                }
                let cr = self.gemm_poly(b, c, &mut ovf)?;
                let m = self.tmp("nm");
                emit(b, format!("{m} = sub i64 {r}, 1"));
                let p = self.gemm_mul(b, &cr, &m, &mut ovf);
                acc = self.gemm_add(b, &acc, &p, &mut ovf);
            }
            let gr = self.gemm_poly(b, &rd.g, &mut ovf)?;
            let p = self.gemm_mul(b, &gr, &last, &mut ovf);
            acc = self.gemm_add(b, &acc, &p, &mut ovf);
            acc = self.gemm_add(b, &acc, &col.to_string(), &mut ovf);
            let (_, len) = self.slice_ptr(b, &rd.slice)?;
            let c = self.tmp("nin");
            emit(b, format!("{c} = icmp ult i64 {acc}, {len}"));
            conds.push(c);
        }
        for f in ovf.take().unwrap_or_default() {
            let c = self.tmp("nno");
            emit(b, format!("{c} = xor i1 {f}, true"));
            conds.push(c);
        }
        let mut ok = "true".to_string();
        for c in conds {
            let a = self.tmp("nok");
            emit(b, format!("{a} = and i1 {ok}, {c}"));
            ok = a;
        }
        let (l_go, l_alt, l_join) = (self.lbl("nibble"), self.lbl("nibble_alt"), self.lbl("nibble_end"));
        emit(b, format!("br i1 {ok}, label %{l_go}, label %{l_alt}"));
        block(b, &l_go);
        let grain = if self.plan.cpu_threads > 1 {
            // Paneles por parte según su trabajo: lotes · grupos · (columnas + cierre).
            let batch = sh.r.get(3).cloned().unwrap_or_else(|| "1".into());
            let w = self.gemm_mul(b, &batch, &sh.groups, &mut None);
            let w = self.gemm_mul(b, &w, &(n.cols + STEP).to_string(), &mut None);
            let (q, g) = (self.tmp("ngr"), self.tmp("ngrain"));
            emit(b, format!("{q} = udiv i64 {GRAIN}, {w}"));
            emit(b, format!("{g} = add i64 {q}, 1"));
            Some(g)
        } else {
            None
        };
        let kernel = Kernel::Nibble { lp: lp.clone(), n: Rc::new(n) };
        let done = self.outline_full(b, kernel, &sh.r[2], None, grain, None)?.is_some();
        emit(b, format!("br label %{}", if done { &l_join } else { &l_alt }));
        block(b, &l_alt);
        let (saved, known) = (b.vals.clone(), self.size_versions.len());
        self.gen_loop_maybe_parallel(b, lp)?;
        b.vals = saved;
        for (_, v) in &mut self.size_versions[known..] {
            v.fallback_of = Some("códigos de 4 bits en paneles con SME2");
        }
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        Ok(true)
    }

    /// Paneles `%lo..%hi`: una sola llamada, para entrar una vez en modo streaming.
    pub(in crate::generic) fn nibble_body(&mut self, kb: &mut Body, lp: &LoopParts, n: &Nibble) -> LResult<()> {
        let sh = self.nibble_shape(kb, lp, n, &mut None)?;
        let sub = |code| if code { ("i8", "ptr") } else { ("float", "ptr") };
        let mut args = Vec::new();
        for (rd, _, code) in n.reads() {
            let (p, _) = self.slice_ptr(kb, &rd.slice)?;
            let base = self.gemm_poly(kb, &rd.konst, &mut None)?;
            let panel = self.gemm_poly(kb, &rd.coef[2], &mut None)?;
            let batch = match rd.coef.get(3) {
                Some(c) => self.gemm_poly(kb, c, &mut None)?,
                None => "0".into(),
            };
            let group = self.gemm_poly(kb, &rd.g, &mut None)?;
            let (o, a, v) = (self.tmp("no"), self.tmp("na"), self.tmp("nv"));
            emit(kb, format!("{o} = mul i64 {panel}, %lo"));
            emit(kb, format!("{a} = add i64 {base}, {o}"));
            let (elem, ptr) = sub(code);
            emit(kb, format!("{v} = getelementptr inbounds {elem}, ptr {p}, i64 {a}"));
            // Los códigos y las escalas avanzan por panel; x y sus sumas, por lote.
            let step = if rd.coef[1].is_zero() { &batch } else { &panel };
            args.push(format!("{ptr} {v}, i64 {step}, i64 {group}"));
        }
        let out = self.slice_of(kb, &lp.out_slice)?;
        let Mem::Scalar(y) = &out.mem else { return Err(self.err("nibble: output is not a scalar slice")) };
        let (o, v, np) = (self.tmp("no"), self.tmp("nv"), self.tmp("nnp"));
        emit(kb, format!("{o} = mul i64 %lo, {LANES}"));
        emit(kb, format!("{v} = getelementptr inbounds float, ptr {y}, i64 {o}"));
        emit(kb, format!("{np} = sub i64 %hi, %lo"));
        let (yt, nt) = match sh.r.get(3) {
            Some(t) => (sh.top.clone(), t.clone()),
            None => ("0".into(), "1".into()),
        };
        let name = self.nibble_kernel(n.cols, n.zero.as_ref().map(|z| z.2));
        emit(kb, format!("call void @{name}({}, ptr {v}, i64 {yt}, i64 {np}, i64 {nt}, i64 {})", args.join(", "), sh.groups));
        Ok(())
    }

    /// Núcleo en modo streaming, con ZA y ZT0 propios. ZT0 tiene los `f32` de 0 a 15. Los
    /// grupos de vectores 0, 1, 2 y 4 de ZA llevan sumas parciales de las columnas, para no
    /// esperar a la latencia de `FMLA`; el 3, el resultado de las 64 filas. `zero`: el cero
    /// del grupo entra como una columna más, por `xs` o por `−xs`.
    fn nibble_kernel(&mut self, cols: u64, zero: Option<bool>) -> String {
        let name = format!("osir.nibble.sme2.c{cols}{}", match zero {
            None => "",
            Some(false) => ".add",
            Some(true) => ".sub",
        });
        const F: &str = "<vscale x 4 x float>";
        const B: &str = "<vscale x 16 x i8>";
        const C: &str = "target(\"aarch64.svcount\")";
        let four = |t: &str| format!("{{ {t}, {t}, {t}, {t} }}");
        let (f4, b4) = (four(F), four(B));
        let list = |v: &str| (0..4).map(|i| format!("{F} %{v}{i}")).collect::<Vec<_>>().join(", ");
        let mut s = String::new();
        let split = |s: &mut String, v: &str, agg: &str| {
            for i in 0..4 {
                let _ = writeln!(s, "  %{v}{i} = extractvalue {agg} %{v}, {i}");
            }
        };
        let zargs = if zero.is_some() { "ptr readonly %z, i64 %zp, i64 %zg, ptr readonly %xs, i64 %xst, i64 %xsg, " } else { "" };
        let _ = writeln!(
            s,
            "define internal void @{name}(ptr readonly %q, i64 %qp, i64 %qg, ptr readonly %x, i64 %xt, i64 %xg, ptr readonly %s, i64 %sp, i64 %sg, {zargs}ptr noalias %y, i64 %yt, i64 %np, i64 %nt, i64 %ng) #406 {{"
        );
        s.push_str("entry:\n  %none = icmp eq i64 %np, 0\n  br i1 %none, label %done, label %init\ninit:\n");
        s.push_str("  call void @llvm.aarch64.sme.ldr.zt(i32 0, ptr @osir.nibble.lut)\n");
        let _ = writeln!(s, "  %pb = call {C} @llvm.aarch64.sve.ptrue.c8()");
        let _ = writeln!(s, "  %pf = call {C} @llvm.aarch64.sve.ptrue.c32()");
        s.push_str("  %all = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n");
        let _ = writeln!(s, "  %half = call <vscale x 16 x i1> @llvm.aarch64.sve.whilelt.nxv16i1.i64(i64 0, i64 {COL})");
        s.push_str("  br label %panel\npanel:\n  %p = phi i64 [ 0, %init ], [ %pn, %paneln ]\n");
        s.push_str("  %qpo = mul i64 %p, %qp\n  %qq = getelementptr inbounds i8, ptr %q, i64 %qpo\n");
        s.push_str("  %spo = mul i64 %p, %sp\n  %ss = getelementptr inbounds float, ptr %s, i64 %spo\n");
        if zero.is_some() {
            s.push_str("  %zpo = mul i64 %p, %zp\n  %zz = getelementptr inbounds i8, ptr %z, i64 %zpo\n");
        }
        let _ = writeln!(s, "  %ypo = mul i64 %p, {LANES}\n  %yp = getelementptr inbounds float, ptr %y, i64 %ypo");
        s.push_str("  br label %batch\nbatch:\n  %t = phi i64 [ 0, %panel ], [ %tn, %batchn ]\n");
        s.push_str("  %xto = mul i64 %t, %xt\n  %xx = getelementptr inbounds float, ptr %x, i64 %xto\n");
        if zero.is_some() {
            s.push_str("  %xsto = mul i64 %t, %xst\n  %xxs = getelementptr inbounds float, ptr %xs, i64 %xsto\n");
        }
        s.push_str("  call void @llvm.aarch64.sme.zero(i32 255)\n  br label %group\n");
        s.push_str("group:\n  %g = phi i64 [ 0, %batch ], [ %gn, %groupn ]\n");
        // Teselas `d` 0–2 y 4–6: los grupos de vectores de las sumas parciales, no el 3.
        s.push_str("  call void @llvm.aarch64.sme.zero(i32 119)\n");
        s.push_str("  %qgo = mul i64 %g, %qg\n  %qv = getelementptr inbounds i8, ptr %qq, i64 %qgo\n");
        s.push_str("  %xgo = mul i64 %g, %xg\n  %xv = getelementptr inbounds float, ptr %xx, i64 %xgo\n");
        if let Some(neg) = zero {
            s.push_str("  %zgo = mul i64 %g, %zg\n  %zv = getelementptr inbounds i8, ptr %zz, i64 %zgo\n");
            let _ = writeln!(s, "  %zc = call {B} @llvm.aarch64.sve.ld1.nxv16i8(<vscale x 16 x i1> %half, ptr %zv)");
            s.push_str("  %xsgo = mul i64 %g, %xsg\n  %xsv = getelementptr inbounds float, ptr %xxs, i64 %xsgo\n");
            s.push_str("  %xs0 = load float, ptr %xsv, align 4\n");
            let _ = writeln!(s, "  %xs1 = {}", if neg { "fneg float %xs0" } else { "fadd float %xs0, -0.0" });
            let _ = writeln!(s, "  %xsi = insertelement {F} poison, float %xs1, i64 0");
            let _ = writeln!(s, "  %xsb = shufflevector {F} %xsi, {F} poison, <vscale x 4 x i32> zeroinitializer");
            let _ = writeln!(s, "  %zf = call {f4} @llvm.aarch64.sme.luti4.lane.zt.x4.nxv4f32(i32 0, {B} %zc, i32 0)");
            split(&mut s, "zf", &f4);
            let _ = writeln!(s, "  call void @llvm.aarch64.sme.fmla.single.vg1x4.nxv4f32(i32 0, {}, {F} %xsb)", list("zf"));
        }
        s.push_str("  br label %cols\ncols:\n  %c = phi i64 [ 0, %group ], [ %cn, %cols ]\n");
        let _ = writeln!(s, "  %qco = mul i64 %c, {COL}\n  %qc = getelementptr inbounds i8, ptr %qv, i64 %qco");
        let _ = writeln!(s, "  %w = call {b4} @llvm.aarch64.sve.ld1.pn.x4.nxv16i8({C} %pb, ptr %qc)");
        split(&mut s, "w", &b4);
        s.push_str("  %xa = getelementptr inbounds float, ptr %xv, i64 %c\n  %xb = getelementptr inbounds float, ptr %xa, i64 4\n");
        for (v, p) in [("va", "xa"), ("vb", "xb")] {
            let _ = writeln!(s, "  %{v} = call {F} @llvm.aarch64.sve.ld1rq.nxv4f32(<vscale x 4 x i1> %all, ptr %{p})");
        }
        for i in 0..STEP {
            let (v, za) = (format!("u{i}x"), [0, 1, 2, 4][i as usize % 4]);
            let _ = writeln!(s, "  %{v} = call {f4} @llvm.aarch64.sme.luti4.lane.zt.x4.nxv4f32(i32 0, {B} %w{}, i32 {})", i / 2, i % 2);
            split(&mut s, &v, &f4);
            let x = if i < 4 { "va" } else { "vb" };
            let _ = writeln!(s, "  call void @llvm.aarch64.sme.fmla.lane.vg1x4.nxv4f32(i32 {za}, {}, {F} %{x}, i32 {})", list(&v), i % 4);
        }
        let _ = writeln!(s, "  %cn = add nuw i64 %c, {STEP}\n  %cd = icmp eq i64 %cn, {cols}");
        s.push_str("  br i1 %cd, label %groupn, label %cols\ngroupn:\n");
        for za in [1, 2, 4] {
            let v = format!("a{za}x");
            let _ = writeln!(s, "  %{v} = call {f4} @llvm.aarch64.sme.read.vg1x4.nxv4f32(i32 {za})");
            split(&mut s, &v, &f4);
            let _ = writeln!(s, "  call void @llvm.aarch64.sme.add.za32.vg1x4.nxv4f32(i32 0, {})", list(&v));
        }
        let _ = writeln!(s, "  %d = call {f4} @llvm.aarch64.sme.read.vg1x4.nxv4f32(i32 0)");
        split(&mut s, "d", &f4);
        s.push_str("  %sgo = mul i64 %g, %sg\n  %sv = getelementptr inbounds float, ptr %ss, i64 %sgo\n");
        let _ = writeln!(s, "  %e = call {f4} @llvm.aarch64.sve.ld1.pn.x4.nxv4f32({C} %pf, ptr %sv)");
        split(&mut s, "e", &f4);
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.fmla.vg1x4.nxv4f32(i32 3, {}, {})", list("d"), list("e"));
        s.push_str("  %gn = add nuw i64 %g, 1\n  %gd = icmp eq i64 %gn, %ng\n  br i1 %gd, label %batchn, label %group\nbatchn:\n");
        let _ = writeln!(s, "  %r = call {f4} @llvm.aarch64.sme.read.vg1x4.nxv4f32(i32 3)");
        split(&mut s, "r", &f4);
        s.push_str("  %yto = mul i64 %t, %yt\n  %yv = getelementptr inbounds float, ptr %yp, i64 %yto\n");
        let _ = writeln!(s, "  call void @llvm.aarch64.sve.st1.pn.x4.nxv4f32({}, {C} %pf, ptr %yv)", list("r"));
        s.push_str("  %tn = add nuw i64 %t, 1\n  %td = icmp eq i64 %tn, %nt\n  br i1 %td, label %paneln, label %batch\n");
        s.push_str("paneln:\n  %pn = add nuw i64 %p, 1\n  %pd = icmp eq i64 %pn, %np\n  br i1 %pd, label %done, label %panel\n");
        s.push_str("done:\n  ret void\n}\n");

        let lut = (0..16).map(|i| format!("float {i}.0")).collect::<Vec<_>>().join(", ");
        self.decl(format!("@osir.nibble.lut = internal unnamed_addr constant [16 x float] [{lut}], align 64"));
        // Como en `gemm_sme_decls`: código para la CPU en que se compila, sin guarda de SME2.
        self.decl(r#"attributes #406 = { nounwind noinline vscale_range(4,4) "aarch64_pstate_sm_body" "aarch64_new_za" "aarch64_new_zt0" }"#.into());
        for d in [
            "void @llvm.aarch64.sme.ldr.zt(i32, ptr)".to_string(),
            "void @llvm.aarch64.sme.zero(i32 immarg)".to_string(),
            format!("{C} @llvm.aarch64.sve.ptrue.c8()"),
            format!("{C} @llvm.aarch64.sve.ptrue.c32()"),
            "<vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 immarg)".to_string(),
            "<vscale x 16 x i1> @llvm.aarch64.sve.whilelt.nxv16i1.i64(i64, i64)".to_string(),
            format!("{B} @llvm.aarch64.sve.ld1.nxv16i8(<vscale x 16 x i1>, ptr)"),
            format!("{b4} @llvm.aarch64.sve.ld1.pn.x4.nxv16i8({C}, ptr)"),
            format!("{f4} @llvm.aarch64.sve.ld1.pn.x4.nxv4f32({C}, ptr)"),
            format!("{F} @llvm.aarch64.sve.ld1rq.nxv4f32(<vscale x 4 x i1>, ptr)"),
            format!("void @llvm.aarch64.sve.st1.pn.x4.nxv4f32({F}, {F}, {F}, {F}, {C}, ptr)"),
            format!("{f4} @llvm.aarch64.sme.luti4.lane.zt.x4.nxv4f32(i32 immarg, {B}, i32 immarg)"),
            format!("void @llvm.aarch64.sme.fmla.single.vg1x4.nxv4f32(i32, {F}, {F}, {F}, {F}, {F})"),
            format!("void @llvm.aarch64.sme.fmla.lane.vg1x4.nxv4f32(i32, {F}, {F}, {F}, {F}, {F}, i32 immarg)"),
            format!("void @llvm.aarch64.sme.fmla.vg1x4.nxv4f32(i32, {F}, {F}, {F}, {F}, {F}, {F}, {F}, {F})"),
            format!("{f4} @llvm.aarch64.sme.read.vg1x4.nxv4f32(i32)"),
            format!("void @llvm.aarch64.sme.add.za32.vg1x4.nxv4f32(i32, {F}, {F}, {F}, {F})"),
        ] {
            self.decl(format!("declare {d}"));
        }
        self.decl(s);
        name
    }
}
