//! Filas que comparten pesos e índices: `par_map`/`par_for` de `C` columnas cuyo cuerpo reduce
//! `x[fila·S + i]` con `i` leído de memoria (matrices dispersas), o con reducciones anidadas
//! (pesos de 4 bits con una escala por grupo).
//!
//! De una en una, cada fila vuelve a leer y convertir los mismos pesos, y con índices leídos
//! de memoria LLVM no puede vectorizar. Aquí se transponen hasta 48 filas de `x` y cada peso
//! se multiplica por un registro entero de filas. Cada carril suma en el orden escrito, así
//! que vale para cualquier semántica.
//!
//! Lo que no depende de la fila se calcula con el código de siempre en la fila cero, y lo que
//! sí es `fila·S + i` se lee en `i`. Si algún `i` se sale de su fila, ese grupo y los
//! siguientes vuelven al bucle de siempre: nada de lo hecho se nota, porque el bucle solo
//! escribe su salida.
use super::*;

/// Filas por registro.
const LANES: usize = 8;
/// Registros de filas a la vez: los que caben con el peso repartido, y luego menos.
const GROUPS: [usize; 4] = [6, 3, 2, 1];
/// Bytes de `x` transpuesta que caben en la caché de datos con lo demás. En x86-64 suele ser
/// de 32 KiB, y cada columna de salida la recorre entera: con más, las sumas esperan a la L2.
fn near() -> u64 { if crate::arch::is_x86_64() { 24 << 10 } else { 96 << 10 } }
/// Vueltas del `fold` de fuera que hace cada pasada si `x` no cabe cerca. Con cuatro, `q4g` con
/// 48 filas cuesta un 6 % más en Zen 2.
const TURNS: u64 = 2;
/// Columnas de salida que se guardan antes de transponerlas: un bloque del núcleo. Con 48 filas
/// el tampón ocupa 1,5 KiB y se queda en la L1 junto a `x`; con 64 columnas eran 12 KiB.
const BLOCK: u64 = 8;
/// Línea de caché, en bytes: todos los tampones empiezan al principio de una.
const LINE: u64 = 64;
/// Elementos de `x` por columna de salida que compensa transponer.
const SPREAD: u64 = 16;

/// Juegos de sumas que se turnan en el bucle de dentro, según los registros de cada uno. En
/// AVX2 una suma tarda cinco ciclos y salen dos por ciclo: con seis registros caben dos juegos
/// en los 16 que hay. En NEON, 48 filas son doce registros y ya no hay espera.
fn juggled(regs: usize, indirect: bool) -> usize {
    match regs {
        // Con posiciones sueltas de `x` lo que se espera es a la L2, no a las sumas.
        6 if crate::arch::is_x86_64() && !indirect => 2,
        6 => 1,
        _ => 4,
    }
}

#[derive(Clone, PartialEq)]
enum Kind {
    /// El mismo valor en todas las filas.
    Shared,
    /// `fila·stride + i`; `pure` si `i` es cero.
    Row { stride: Mono, pure: bool },
    /// El índice del bucle.
    Elem,
    /// Uno por fila.
    Lanes,
}

pub(in crate::generic) struct SharedRows {
    /// La variable del bucle: dentro de un grupo, la columna.
    index: String,
    width: Mono,
    kinds: HashMap<String, Kind>,
    /// `e / C`: cero en la fila cero.
    quots: HashSet<String>,
    /// `e % C`: la columna.
    columns: Vec<String>,
    /// Slices que se leen por filas, y cuánto avanza cada fila.
    lanes: Vec<(String, Rc<SliceV>, Mono)>,
    /// Pasos cuyo producto por la fila no puede desbordar.
    exact: Vec<Mono>,
    /// Alguna posición de la fila se lee de memoria.
    indirect: bool,
}

#[derive(Default)]
struct Scan {
    width: Option<Mono>,
    kinds: HashMap<String, Kind>,
    quots: HashSet<String>,
    columns: Vec<String>,
    lanes: Vec<(String, Rc<SliceV>, Mono)>,
    shared: HashSet<String>,
    exact: Vec<Mono>,
    /// Valores que salen de una lectura.
    data: HashSet<String>,
    /// Hay índices leídos de memoria, o una reducción dentro de otra.
    indirect: bool,
    nested: bool,
}

/// Qué parte de la columna se está generando.
enum Stage {
    Whole,
    /// Solo lo que va antes de este `fold`.
    Before(NodeId),
    /// Las vueltas `lo..hi` de este `fold`, que siguen desde `so_far` si no es la primera pasada.
    Part { fold: NodeId, lo: String, hi: String, fresh: String, so_far: Vec<String> },
    /// Lo que va después, con las sumas ya hechas.
    After { fold: NodeId, sums: Vec<String> },
}

/// Generación de un grupo de filas.
struct Group {
    regs: usize,
    env: HashMap<String, (Vec<String>, TypeExpr)>,
    /// Tampón transpuesto y ancho de cada slice.
    bufs: HashMap<String, (String, String)>,
    bail: String,
    /// Si lo transpuesto cabe en la caché de datos (`i1`).
    near: String,
    at: Stage,
}

fn vector_of(lt: &str) -> Option<&'static str> {
    Some(match lt {
        "float" => "<8 x float>",
        "double" => "<8 x double>",
        "i8" => "<8 x i8>",
        "i16" => "<8 x i16>",
        "i32" => "<8 x i32>",
        "i64" => "<8 x i64>",
        _ => return None,
    })
}

impl Em<'_> {
    pub(in crate::generic) fn shared_rows_of(&self, b: &Body, lp: &LoopParts, out: &SliceV) -> Option<SharedRows> {
        if !matches!(lp.kind, LoopKind::Map | LoopKind::For)
            || lp.in_slice.is_some()
            || lp.init.is_some()
            || !lp.extra_accs.is_empty()
            || lp.segment.is_some()
            || lp.spans.is_some()
            || b.spec.is_some()
            || !b.fixed.is_empty()
            || self.whole
            || self.size_chain.is_some()
            || out.atomic.is_some()
            || !matches!(out.mem, Mem::Scalar(_))
            // Con `prefetch`, el autor ya eligió el recorrido; el calibrador lo compara con este.
            || self.module.region(self.func.body).hints.iter().any(|h| matches!(h, Hint::Prefetch { .. }))
            || !self.writes_apart(b, lp, out)
        {
            return None;
        }
        let mut s = Scan { kinds: HashMap::from([(lp.idx_var.clone(), Kind::Elem)]), ..Scan::default() };
        let (kind, ty) = self.scan_rows(b, lp.body, &mut s, 0)?;
        let width = s.width?;
        let few = |m: &Mono| m.vars.is_empty() && m.lit < LANES as u64;
        let wide = |m: &Mono| m.vars.is_empty() && width.vars.is_empty() && m.lit > width.lit.saturating_mul(SPREAD);
        if kind != Kind::Lanes
            || !(s.indirect || s.nested)
            || few(&width)
            || self.lty(&ty).ok()? != self.lty(&out.elem).ok()?
            || s.lanes.iter().any(|(name, _, m)| s.shared.contains(name) || wide(m))
        {
            return None;
        }
        Some(SharedRows { index: lp.idx_var.clone(), width, kinds: s.kinds, quots: s.quots, columns: s.columns, lanes: s.lanes, exact: s.exact, indirect: s.indirect })
    }

    /// Clasifica una región y devuelve qué es lo que entrega.
    fn scan_rows(&self, b: &Body, rid: RegionId, s: &mut Scan, depth: u32) -> Option<(Kind, TypeExpr)> {
        let reg = self.module.region(rid);
        let mut types: HashMap<String, TypeExpr> = HashMap::new();
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let [dst] = node.bindings.as_slice() else { return None };
            let mut data = false;
            for_each_expr_in_kind(&node.kind, &mut |e| data |= matches!(e, Expr::Index(..)) || matches!(e, Expr::Var(v) if s.data.contains(v)));
            let (kind, ty) = match &node.kind {
                NodeKind::Const { ty, .. } => (Kind::Shared, ty.clone()),
                NodeKind::SliceLen { .. } => (Kind::Shared, TypeExpr::u64_wrap()),
                NodeKind::Cast { target_ty, value } => match self.scan_expr(b, value, s)? {
                    (Kind::Shared, _) => (Kind::Shared, target_ty.clone()),
                    (Kind::Lanes, from) => {
                        lane_cast(&from.or_else(|| self.lane_type(value, &types))?, target_ty)?;
                        (Kind::Lanes, target_ty.clone())
                    }
                    _ => return None,
                },
                NodeKind::PrimOp { name, sem, args } => self.scan_op(b, dst, name, sem.as_ref(), args, s)?,
                NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, .. } => {
                    if [start, end, init].into_iter().any(|e| !matches!(self.scan_expr(b, e, s), Some((Kind::Shared, _)))) {
                        return None;
                    }
                    s.kinds.insert(idx_var.clone(), Kind::Shared);
                    let sums = matches!((op, acc_ty), (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F32 | FloatWidth::F64, .. } | TypeExpr::Int { sem: IntSem::Wrap, .. }));
                    // De una en una, cada fila multiplica 32 bytes por instrucción; juntas, 8.
                    let turns = match (start, end) {
                        (Expr::Lit(Literal::UInt(a), _), Expr::Lit(Literal::UInt(z), _)) => Some(z.saturating_sub(*a)),
                        _ => None,
                    };
                    if byte_dots::multiplies_bytes() && self.bytes_product(b, acc_ty, turns, *body, &s.data) {
                        return None;
                    }
                    match self.scan_rows(b, *body, s, depth + 1)? {
                        (Kind::Shared, _) => (Kind::Shared, acc_ty.clone()),
                        (Kind::Lanes, ty) if sums && self.lty(&ty).ok()? == self.lty(acc_ty).ok()? => {
                            s.nested |= depth > 0;
                            (Kind::Lanes, acc_ty.clone())
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            };
            if data {
                s.data.insert(dst.clone());
            }
            if kind == Kind::Lanes {
                vector_of(self.lty(&ty).ok()?)?;
            }
            types.insert(dst.clone(), ty);
            s.kinds.insert(dst.clone(), kind);
        }
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, e)] = items.as_slice() else { return None };
        let (kind, ty) = self.scan_expr(b, e, s)?;
        let ty = ty.or_else(|| self.lane_type(e, &types)).unwrap_or(TypeExpr::Bool);
        Some((kind, ty))
    }

    /// `fold<+, i32<wrap>> { a · b }` con `a` y `b` bytes seguidos en memoria: lo que hace
    /// [`byte_dots`]. `data`: posiciones que salen de los datos.
    fn bytes_product(&self, b: &Body, acc_ty: &TypeExpr, turns: Option<u64>, body: RegionId, data: &HashSet<String>) -> bool {
        let reg = self.module.region(body);
        let Terminator::Yield(items) = &reg.term else { return false };
        let [(_, Expr::Var(p))] = items.as_slice() else { return false };
        let mul = reg.nodes.iter().map(|&n| self.module.node(n)).any(|n| n.bindings.contains(p) && matches!(&n.kind, NodeKind::PrimOp { name, .. } if matches!(name.as_str(), "i32.mul" | "u32.mul")));
        let mut reads = Vec::new();
        for &n in &reg.nodes {
            for_each_expr_in_kind(&self.module.node(n).kind, &mut |e| index_pairs(e, &mut reads));
        }
        let byte = |a: &String| matches!(b.vals.get(a), Some(V::Slice(sv)) if matches!(sv.elem, TypeExpr::Int { width: IntWidth::W8, .. }));
        mul && matches!(acc_ty, TypeExpr::Int { width: IntWidth::W32, sem: IntSem::Wrap, .. })
            && turns.is_none_or(|n| n >= 16)
            && reads.len() == 2
            && reads.iter().all(|(a, x)| byte(a) && !data.contains(x))
    }

    fn lane_type(&self, e: &Expr, types: &HashMap<String, TypeExpr>) -> Option<TypeExpr> {
        if let Expr::Var(v) = e { types.get(v).cloned() } else { None }
    }

    /// Qué es un operando, y su tipo si es una lectura.
    fn scan_expr(&self, b: &Body, e: &Expr, s: &mut Scan) -> Option<(Kind, Option<TypeExpr>)> {
        match e {
            Expr::Lit(..) => Some((Kind::Shared, None)),
            Expr::Var(v) => match s.kinds.get(v) {
                Some(k) => Some((k.clone(), None)),
                None => matches!(b.vals.get(v), Some(V::S(..))).then_some((Kind::Shared, None)),
            },
            Expr::Index(a, x) => {
                let (Expr::Var(a), Expr::Var(x)) = (&**a, &**x) else { return None };
                let Some(V::Slice(sv)) = b.vals.get(a) else { return None };
                if sv.atomic.is_some() || !matches!(sv.mem, Mem::Scalar(_)) {
                    return None;
                }
                let stride = match self.scan_expr(b, &Expr::Var(x.clone()), s)?.0 {
                    Kind::Shared => {
                        s.shared.insert(a.clone());
                        return Some((Kind::Shared, None));
                    }
                    Kind::Row { stride, .. } => stride,
                    Kind::Elem => s.width.clone()?,
                    Kind::Lanes => return None,
                };
                vector_of(self.lty(&sv.elem).ok()?)?;
                s.indirect |= s.data.contains(x);
                match s.lanes.iter().find(|(n, ..)| n == a) {
                    Some((_, _, m)) if *m != stride => return None,
                    Some(_) => {}
                    None => s.lanes.push((a.clone(), sv.clone(), stride)),
                }
                Some((Kind::Lanes, Some(sv.elem.clone())))
            }
            _ => None,
        }
    }

    fn scan_op(&self, b: &Body, dst: &str, name: &str, sem: Option<&OpSem>, args: &[Expr], s: &mut Scan) -> Option<(Kind, TypeExpr)> {
        let kinds = args.iter().map(|a| Some(self.scan_expr(b, a, s)?.0)).collect::<Option<Vec<_>>>()?;
        let ty = match (name.split_once('.'), sem) {
            (Some((p, _)), Some(OpSem::Float(f))) => match prefix_scalar(p)? {
                TypeExpr::Float { width, .. } => TypeExpr::Float { width, sem: *f },
                _ => return None,
            },
            (Some((p, _)), _) => prefix_scalar(p)?,
            // Un `select` compartido no necesita tipo.
            _ => TypeExpr::u64_wrap(),
        };
        if kinds.iter().all(|k| *k == Kind::Shared) {
            return Some((Kind::Shared, ty));
        }
        if kinds.contains(&Kind::Lanes) {
            let known = match name.split_once('.')?.1 {
                "add" | "sub" | "mul" => matches!(ty, TypeExpr::Float { .. }) || matches!(sem, Some(OpSem::Int(IntSem::Wrap))),
                "div" | "fma" | "abs" | "sqrt" => matches!(ty, TypeExpr::Float { .. }),
                _ => false,
            };
            return (known && kinds.iter().all(|k| matches!(k, Kind::Lanes | Kind::Shared))).then_some((Kind::Lanes, ty));
        }
        // Índices: sumas y productos que dan la vuelta, y divisiones exactas.
        let u64_ = TypeExpr::u64_wrap;
        if name == "select" {
            let max = |e: &Expr| matches!(e, Expr::Lit(Literal::UInt(u64::MAX), _));
            return match kinds.as_slice() {
                [Kind::Shared, Kind::Row { stride, .. }, _] if max(&args[2]) => Some((Kind::Row { stride: stride.clone(), pure: false }, u64_())),
                [Kind::Shared, _, Kind::Row { stride, .. }] if max(&args[1]) => Some((Kind::Row { stride: stride.clone(), pure: false }, u64_())),
                _ => None,
            };
        }
        let op = name.strip_prefix("u64.")?;
        if !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))) {
            return None;
        }
        let [x, y] = args else { return None };
        let by = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(c), _) if *c > 0 => Some(Mono::lit(*c)),
            Expr::Var(v) if !s.kinds.contains_key(v) && matches!(b.vals.get(v), Some(V::S(_, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }))) => Some(Mono::var(v)),
            _ => None,
        };
        // Potencia de dos de un desplazamiento o de una máscara.
        let power = |e: &Expr| lit_u64(e).filter(|c| *c < 64).map(|c| Mono::lit(1 << c));
        let mask = |e: &Expr| lit_u64(e).and_then(|c| c.checked_add(1)).filter(|c| c.is_power_of_two()).map(Mono::lit);
        let row = |stride: Mono, pure: bool| Some((Kind::Row { stride, pure }, u64_()));
        let parts = match (op, kinds.as_slice()) {
            ("div" | "rem", [Kind::Elem, _]) => by(y),
            ("shr", [Kind::Elem, _]) => power(y),
            ("and", [Kind::Elem, _]) => mask(y),
            _ => None,
        };
        if let Some(c) = parts {
            if *s.width.get_or_insert_with(|| c.clone()) != c {
                return None;
            }
            if matches!(op, "rem" | "and") {
                s.columns.push(dst.to_string());
                return Some((Kind::Shared, u64_()));
            }
            s.quots.insert(dst.to_string());
            return row(Mono::lit(1), true);
        }
        let [kx, ky] = kinds.as_slice() else { return None };
        let as_row = |k: &Kind| match k {
            Kind::Row { stride, pure } => Some((stride.clone(), *pure)),
            Kind::Elem => Some((s.width.clone()?, false)),
            _ => None,
        };
        match (op, as_row(kx), as_row(ky)) {
            ("add", Some((m, _)), None) | ("add", None, Some((m, _))) | ("sub", Some((m, _)), None) => row(m, false),
            ("sub", Some((m, _)), Some((n, pure))) if m == n => {
                if pure && *kx == Kind::Elem {
                    s.columns.push(dst.to_string());
                }
                Some((Kind::Shared, u64_()))
            }
            ("mul", Some((m, pure)), None) => row(m.mul(&by(y)?)?, pure),
            ("mul", None, Some((m, pure))) => row(m.mul(&by(x)?)?, pure),
            ("shl", Some((m, pure)), None) => row(m.mul(&power(y)?)?, pure),
            ("div" | "shr", Some((m, true)), None) => {
                let q = m.div(&if op == "div" { by(y)? } else { power(y)? })?;
                s.exact.push(m);
                row(q, true)
            }
            _ => None,
        }
    }

    /// Calcula grupos de filas enteras de `[lo, hi)` y devuelve por dónde sigue el bucle de
    /// siempre.
    pub(in crate::generic) fn gen_shared_rows(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), p: &SharedRows, out: &Rc<SliceV>) -> LResult<String> {
        let lt = self.lty(&out.elem)?;
        let Mem::Scalar(dst) = &out.mem else { return Err(self.err("shared rows need a scalar output")) };
        let most = GROUPS[0] * LANES;
        self.decl(MALLOC.into());
        self.decl(FREE.into());
        let k = self.id();
        let v = |s: &str| format!("%sr{k}.{s}");
        let l = |s: &str| format!("sr{k}.{s}");
        // Filas enteras cuyas lecturas caben en cada slice.
        let mut ovf = Some(Vec::new());
        let width = self.gemm_mono(b, &p.width, &mut ovf)?;
        let strides = p.lanes.iter().map(|(_, _, m)| self.gemm_mono(b, m, &mut ovf)).collect::<LResult<Vec<_>>>()?;
        let exact = p.exact.iter().map(|m| self.gemm_mono(b, m, &mut ovf)).collect::<LResult<Vec<_>>>()?;
        let mut ok = v("wide");
        emit(b, format!("{ok} = icmp uge i64 {width}, {LANES}"));
        let and = |s: &mut Self, b: &mut Body, ok: &mut String, c: &str| {
            let r = s.tmp("srk");
            emit(b, format!("{r} = and i1 {ok}, {c}"));
            *ok = r;
        };
        for s in strides.iter().chain(&exact) {
            let r = self.tmp("srz");
            emit(b, format!("{r} = icmp ne i64 {s}, 0"));
            and(self, b, &mut ok, &r);
        }
        for o in ovf.into_iter().flatten() {
            let r = self.tmp("srn");
            emit(b, format!("{r} = xor i1 {o}, true"));
            and(self, b, &mut ok, &r);
        }
        let pre = b.cur.clone();
        emit(b, format!("br i1 {ok}, label %{}, label %{}", l("rows"), l("done")));
        block(b, &l("rows"));
        emit(b, format!("{} = udiv i64 {hi}, {width}", v("t1")));
        let mut last = v("t1");
        for ((_, sv, _), s) in p.lanes.iter().zip(&strides) {
            let r = self.tmp("srq");
            emit(b, format!("{r} = udiv i64 {}, {s}", sv.len));
            last = self.umin(b, &last, &r);
        }
        for s in &exact {
            let r = self.tmp("srq");
            emit(b, format!("{r} = udiv i64 -1, {s}"));
            last = self.umin(b, &last, &r);
        }
        let mut t0 = "0".to_string();
        if lo != "0" {
            let [q, m, c, u] = ["srq", "srm", "src", "sru"].map(|n| self.tmp(n));
            t0 = v("t0");
            emit(b, format!("{q} = udiv i64 {lo}, {width}"));
            emit(b, format!("{m} = mul i64 {q}, {width}"));
            emit(b, format!("{c} = icmp ne i64 {m}, {lo}"));
            emit(b, format!("{u} = zext i1 {c} to i64"));
            emit(b, format!("{t0} = add nuw i64 {q}, {u}"));
        }
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        emit(b, format!("{} = call i64 @llvm.usub.sat.i64(i64 {last}, i64 {t0})", v("n")));
        emit(b, format!("{} = icmp uge i64 {}, {LANES}", v("some"), v("n")));
        let few = b.cur.clone();
        emit(b, format!("br i1 {}, label %{}, label %{}", v("some"), l("mem"), l("done")));
        block(b, &l("mem"));
        // Un tampón por slice y otro para las columnas que se van calculando, cada uno al
        // principio de una línea de caché: `malloc` solo asegura 16 bytes, y con los vectores
        // a caballo de dos líneas la misma pasada tarda 1,2 veces más en Zen 2.
        let mut sizes = vec![(BLOCK * most as u64 * mem_bytes(lt)).next_multiple_of(LINE).to_string()];
        let mut ovf = Some(Vec::new());
        for ((_, sv, _), s) in p.lanes.iter().zip(&strides) {
            let bytes = most as u64 * mem_bytes(self.lty(&sv.elem)?);
            let mut size = self.gemm_mul(b, s, &bytes.to_string(), &mut ovf);
            if !bytes.is_multiple_of(LINE) {
                let up = self.gemm_add(b, &size, &(LINE - 1).to_string(), &mut ovf);
                size = self.tmp("srs");
                emit(b, format!("{size} = and i64 {up}, -{LINE}"));
            }
            sizes.push(size);
        }
        let (mut total, mut at) = ("0".to_string(), Vec::new());
        for s in &sizes {
            at.push(total.clone());
            total = self.gemm_add(b, &total, s, &mut ovf);
        }
        let total = self.gemm_add(b, &total, &(LINE - 1).to_string(), &mut ovf);
        let mut fits = "true".to_string();
        for o in ovf.into_iter().flatten() {
            let r = self.tmp("srn");
            emit(b, format!("{r} = xor i1 {o}, true"));
            and(self, b, &mut fits, &r);
        }
        let ask = b.cur.clone();
        emit(b, format!("br i1 {fits}, label %{}, label %{}", l("ask"), l("done")));
        block(b, &l("ask"));
        emit(b, format!("{} = call noalias ptr @malloc(i64 {total})", v("buf")));
        emit(b, format!("{} = icmp eq ptr {}, null", v("null"), v("buf")));
        emit(b, format!("br i1 {}, label %{}, label %{}", v("null"), l("done"), l("go")));
        block(b, &l("go"));
        self.decl("declare ptr @llvm.ptrmask.p0.i64(ptr, i64)".into());
        let [past, base] = ["srb", "srb"].map(|n| self.tmp(n));
        emit(b, format!("{past} = getelementptr inbounds i8, ptr {}, i64 {}", v("buf"), LINE - 1));
        emit(b, format!("{base} = call align {LINE} ptr @llvm.ptrmask.p0.i64(ptr {past}, i64 -{LINE})"));
        let ptrs: Vec<String> = at
            .iter()
            .map(|o| {
                let r = self.tmp("srb");
                emit(b, format!("{r} = getelementptr inbounds i8, ptr {base}, i64 {o}"));
                r
            })
            .collect();
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        let mut from = t0.clone();
        let mut ends = Vec::new();
        for regs in GROUPS {
            let rows = regs * LANES;
            let [left, count, whole, next] = ["srl", "src", "srw", "srt"].map(|n| self.tmp(n));
            emit(b, format!("{left} = sub nuw i64 {last}, {from}"));
            emit(b, format!("{count} = udiv i64 {left}, {rows}"));
            emit(b, format!("{whole} = mul nuw i64 {count}, {rows}"));
            emit(b, format!("{next} = add nuw i64 {from}, {whole}"));
            let f = self.loop_begin(b, "0", &count, "i64", false, &[], &[], lp.body);
            let [i, t] = ["sri", "srt"].map(|n| self.tmp(n));
            emit(b, format!("{i} = mul nuw i64 {}, {rows}", f.iv));
            emit(b, format!("{t} = add nuw i64 {from}, {i}"));
            let bail = self.lbl("srbail");
            let mut g = Group { regs, env: HashMap::new(), bufs: HashMap::new(), bail: bail.clone(), near: "true".into(), at: Stage::Whole };
            for (((name, sv, _), s), buf) in p.lanes.iter().zip(&strides).zip(&ptrs[1..]) {
                let et = self.lty(&sv.elem)?;
                let Mem::Scalar(mem) = &sv.mem else { return Err(self.err("shared rows read scalar slices")) };
                let kernel = Self::transpose_kernel(&mut self.decls, mem_bytes(et), [""; 3], true);
                let [o, q] = ["sro", "srp"].map(|n| self.tmp(n));
                emit(b, format!("{o} = mul i64 {t}, {s}"));
                emit(b, format!("{q} = getelementptr inbounds {et}, ptr {mem}, i64 {o}"));
                emit(b, format!("call void @{kernel}(ptr {q}, i64 {s}, i64 {rows}, i64 {s}, ptr {buf}, i64 {rows})"));
                let c = self.tmp("srnear");
                emit(b, format!("{c} = icmp ule i64 {s}, {}", near() / (rows as u64 * mem_bytes(et))));
                and(self, b, &mut g.near, &c);
                g.bufs.insert(name.clone(), (buf.clone(), s.clone()));
            }
            b.depth += 1;
            self.shared_columns(b, lp, p, &mut g, &width, (&t, &ptrs[0], dst), lt)?;
            b.depth -= 1;
            self.loop_end(b, f, &[]);
            let after = self.lbl("srnext");
            emit(b, format!("br label %{after}"));
            block(b, &bail);
            emit(b, format!("br label %{}", l("free")));
            ends.push(format!("[ {t}, %{bail} ]"));
            block(b, &after);
            (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
            from = next;
        }
        ends.push(format!("[ {from}, %{} ]", b.cur));
        emit(b, format!("br label %{}", l("free")));
        block(b, &l("free"));
        emit(b, format!("{} = phi i64 {}", v("t"), ends.join(", ")));
        emit(b, format!("{} = mul nuw i64 {}, {width}", v("e"), v("t")));
        emit(b, format!("call void @free(ptr {})", v("buf")));
        // Lo que va antes de la primera fila entera no cuesta más hacerlo al final.
        let mut join = vec![format!("[ {lo}, %{pre} ]"), format!("[ {lo}, %{few} ]"), format!("[ {lo}, %{ask} ]"), format!("[ {lo}, %{} ]", l("ask"))];
        if lo != "0" {
            let first = v("first");
            emit(b, format!("{first} = mul nuw i64 {t0}, {width}"));
            self.whole = true;
            let done = self.gen_slice_loop_g(b, lp, Some(lo), Some(&first), None, None);
            self.whole = false;
            done?;
        }
        join.push(format!("[ {}, %{} ]", v("e"), b.cur));
        emit(b, format!("br label %{}", l("done")));
        block(b, &l("done"));
        emit(b, format!("{} = phi i64 {}", v("rest"), join.join(", ")));
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        self.chosen.push(Strategy::SharedRows);
        Ok(v("rest"))
    }

    /// Las `width` columnas de un grupo de filas, por bloques de [`BLOCK`].
    #[allow(clippy::too_many_arguments)]
    fn shared_columns(&mut self, b: &mut Body, lp: &LoopParts, p: &SharedRows, g: &mut Group, width: &str, (t, tmp, dst): (&str, &str, &str), lt: &'static str) -> LResult<()> {
        let rows = g.regs * LANES;
        let blocks = self.ceil_div(b, width, BLOCK);
        let f = self.loop_begin(b, "0", &blocks, "i64", false, &[], &[], lp.body);
        let [first, left] = ["src", "srl"].map(|n| self.tmp(n));
        emit(b, format!("{first} = mul nuw i64 {}, {BLOCK}", f.iv));
        emit(b, format!("{left} = sub nuw i64 {width}, {first}"));
        let n = self.umin(b, &left, &BLOCK.to_string());
        if let Some(outer) = self.outer_fold(lp, p) {
            self.shared_passes(b, lp, p, g, outer, (&first, &n, tmp), lt)?;
        } else {
            self.each_column(b, lp, p, (&first, &n, tmp), g.regs, lt, |s, b, _| s.shared_region(b, lp.body, p, g))?;
        }
        let kernel = Self::transpose_kernel(&mut self.decls, mem_bytes(lt), [""; 3], true);
        let [o, a, q] = ["sro", "sra", "srp"].map(|n| self.tmp(n));
        emit(b, format!("{o} = mul nuw i64 {t}, {width}"));
        emit(b, format!("{a} = add nuw i64 {o}, {first}"));
        emit(b, format!("{q} = getelementptr inbounds {lt}, ptr {dst}, i64 {a}"));
        emit(b, format!("call void @{kernel}(ptr {tmp}, i64 {rows}, i64 {n}, i64 {rows}, ptr {q}, i64 {width})"));
        self.loop_end(b, f, &[]);
        Ok(())
    }

    /// Lo que da `f` en cada columna de `first..first + n`, guardado en `tmp`. Los límites de lo
    /// que se lee en la columna, o a una distancia fija de ella, se comprueban antes y juntos.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn each_column(&mut self, b: &mut Body, lp: &LoopParts, p: &SharedRows, (first, n, tmp): (&str, &str, &str), regs: usize, lt: &'static str, mut f: impl FnMut(&mut Self, &mut Body, &[String]) -> LResult<Vec<String>>) -> LResult<()> {
        let end = self.tmp("srce");
        emit(b, format!("{end} = add nuw i64 {first}, {n}"));
        let mut known = Vec::new();
        for column in &p.columns {
            let mut h = self.hoist_candidates(b, lp.body, column, first, false);
            h.retain(|(sv, h)| matches!(h, Hoist::Iv | Hoist::Off { .. }) && !p.lanes.iter().any(|(_, x, _)| x.name == sv.name));
            known.extend(self.hoist_checks(b, first, &end, &h, lp.body));
        }
        let c = self.loop_begin(b, "0", n, "i64", false, &[], &[], lp.body);
        let [col, o] = ["srcol", "sro"].map(|n| self.tmp(n));
        emit(b, format!("{col} = add nuw i64 {first}, {}", c.iv));
        emit(b, format!("{o} = mul nuw i64 {}, {}", c.iv, regs * LANES));
        let spots: Vec<String> = (0..regs)
            .map(|i| {
                let [a, q] = ["sra", "srp"].map(|n| self.tmp(n));
                emit(b, format!("{a} = add nuw i64 {o}, {}", i * LANES));
                emit(b, format!("{q} = getelementptr inbounds {lt}, ptr {tmp}, i64 {a}"));
                q
            })
            .collect();
        b.proven.extend(known.into_iter().map(|name| (name, col.clone())));
        b.vals.insert(lp.idx_var.clone(), V::S(col, TypeExpr::u64_wrap()));
        b.depth += 1;
        let sums = f(self, b, &spots)?;
        b.depth -= 1;
        let vt = vector_of(lt).ok_or_else(|| self.err("shared rows element"))?;
        for (x, q) in sums.iter().zip(&spots) {
            emit(b, format!("store {vt} {x}, ptr {q}, align {}", mem_bytes(lt)));
        }
        self.loop_end(b, c, &[]);
        b.pending.retain(|(_, _, r)| *r != lp.body);
        Ok(())
    }

    /// El único `fold` de sumas de la columna, si tiene otro dentro y todas las columnas dan
    /// las mismas vueltas.
    fn outer_fold(&self, lp: &LoopParts, p: &SharedRows) -> Option<NodeId> {
        let reg = self.module.region(lp.body);
        let mut varies = HashSet::from([lp.idx_var.clone()]);
        let mut found = None;
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let mut used = Vec::new();
            if let NodeKind::Fold { start, end, body, .. } = &node.kind
                && p.kinds.get(&node.bindings[0]) == Some(&Kind::Lanes)
            {
                collect_expr_vars(start, &mut used);
                collect_expr_vars(end, &mut used);
                let nested = self.module.region(*body).nodes.iter().any(|&n| matches!(self.module.node(n).kind, NodeKind::Fold { .. }));
                if found.is_some() || !nested || used.iter().any(|v| varies.contains(v)) {
                    return None;
                }
                found = Some(id);
            }
            for_each_expr_in_kind(&node.kind, &mut |e| collect_expr_vars(e, &mut used));
            if used.iter().any(|v| varies.contains(v)) {
                varies.extend(node.bindings.iter().cloned());
            }
        }
        found
    }

    /// Las columnas de un bloque en varias pasadas: cada una hace [`TURNS`] vueltas del `fold`
    /// de fuera en todas las columnas, y así el trozo de `x` que leen sigue en la caché. Cada
    /// carril suma en el mismo orden.
    #[allow(clippy::too_many_arguments)]
    fn shared_passes(&mut self, b: &mut Body, lp: &LoopParts, p: &SharedRows, g: &mut Group, outer: NodeId, (first, n, tmp): (&str, &str, &str), lt: &'static str) -> LResult<()> {
        let module = self.module;
        let NodeKind::Fold { acc_ty, start, end, .. } = &module.node(outer).kind else { return Err(self.err("shared rows passes")) };
        let vt = self.vector(acc_ty)?;
        // El rango, con lo que hay antes del `fold` en la primera columna.
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        b.vals.insert(lp.idx_var.clone(), V::S(first.to_string(), TypeExpr::u64_wrap()));
        g.at = Stage::Before(outer);
        self.shared_region(b, lp.body, p, g)?;
        let (e, ety) = self.eval_scalar(b, end, Some(&TypeExpr::u64_wrap()))?;
        let (s, _) = self.eval_scalar(b, start, Some(&ety))?;
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        let ity = self.lty(&ety)?;
        self.decl(format!("declare {ity} @llvm.umin.{ity}({ity}, {ity})"));
        self.decl(format!("declare {ity} @llvm.umax.{ity}({ity}, {ity})"));
        self.decl(format!("declare {ity} @llvm.usub.sat.{ity}({ity}, {ity})"));
        let [span, some, step, more, passes] = ["srsp", "srso", "srst", "srmo", "srpa"].map(|n| self.tmp(n));
        emit(b, format!("{span} = call {ity} @llvm.usub.sat.{ity}({ity} {e}, {ity} {s})"));
        emit(b, format!("{some} = call {ity} @llvm.umax.{ity}({ity} {span}, {ity} 1)"));
        emit(b, format!("{step} = select i1 {}, {ity} {some}, {ity} {TURNS}", g.near));
        // Con el rango vacío hay una pasada, que deja el valor inicial.
        emit(b, format!("{more} = sub {ity} {some}, 1"));
        let q = self.tmp("srq");
        emit(b, format!("{q} = udiv {ity} {more}, {step}"));
        emit(b, format!("{passes} = add {ity} {q}, 1"));
        let f = self.loop_begin(b, "0", &passes, ity, false, &[], &[], lp.body);
        let [o, lo, left, turns, hi, fresh] = ["sro", "srlo", "srle", "srtu", "srhi", "srfr"].map(|n| self.tmp(n));
        emit(b, format!("{o} = mul {ity} {}, {step}", f.iv));
        emit(b, format!("{lo} = add {ity} {s}, {o}"));
        emit(b, format!("{left} = sub {ity} {span}, {o}"));
        emit(b, format!("{turns} = call {ity} @llvm.umin.{ity}({ity} {left}, {ity} {step})"));
        emit(b, format!("{hi} = add {ity} {lo}, {turns}"));
        emit(b, format!("{fresh} = icmp eq {ity} {}, 0", f.iv));
        let load = |s: &mut Self, b: &mut Body, spots: &[String]| -> Vec<String> { spots.iter().map(|q| s.lane_line(b, format!("load {vt}, ptr {q}, align {}", mem_bytes(lt)))).collect() };
        self.each_column(b, lp, p, (first, n, tmp), g.regs, lt, |s, b, spots| {
            let so_far = load(s, b, spots);
            g.at = Stage::Part { fold: outer, lo: lo.clone(), hi: hi.clone(), fresh: fresh.clone(), so_far };
            s.shared_region(b, lp.body, p, g)
        })?;
        self.loop_end(b, f, &[]);
        // Lo que va después del `fold`.
        self.each_column(b, lp, p, (first, n, tmp), g.regs, lt, |s, b, spots| {
            g.at = Stage::After { fold: outer, sums: load(s, b, spots) };
            s.shared_region(b, lp.body, p, g)
        })?;
        g.at = Stage::Whole;
        Ok(())
    }

    fn shared_region(&mut self, b: &mut Body, rid: RegionId, p: &SharedRows, g: &mut Group) -> LResult<Vec<String>> {
        let module = self.module;
        let reg = module.region(rid);
        for &id in &reg.nodes {
            let node = module.node(id);
            let dst = &node.bindings[0];
            match &g.at {
                Stage::Before(fold) if *fold == id => return Ok(Vec::new()),
                Stage::After { fold, sums } if *fold == id => {
                    let NodeKind::Fold { acc_ty, .. } = &node.kind else { return Err(self.err("shared rows passes")) };
                    let done = (sums.clone(), acc_ty.clone());
                    g.env.insert(dst.clone(), done);
                    continue;
                }
                _ => {}
            }
            if p.kinds.get(dst) != Some(&Kind::Lanes) {
                self.cur_node = Some(id);
                let vals = if p.quots.contains(dst) {
                    vec![V::S("0".into(), TypeExpr::u64_wrap())]
                } else if let Some(column) = b.vals.get(&p.index).filter(|_| p.columns.contains(dst)) {
                    vec![column.clone()]
                } else {
                    self.gen_node(b, node)?
                };
                self.bind_node(b, rid, node, vals, &mut Vec::new())?;
                continue;
            }
            let x = match &node.kind {
                NodeKind::Cast { target_ty, value } => {
                    let (x, from) = self.shared_value(b, value, None, g)?;
                    let op = lane_cast(&from, target_ty).ok_or_else(|| self.err("shared rows cast"))?;
                    let (ft, tt) = (self.vector(&from)?, self.vector(target_ty)?);
                    let x = match op {
                        "" => x,
                        _ => x.iter().map(|x| self.lane_line(b, format!("{op} {ft} {x} to {tt}"))).collect(),
                    };
                    (x, target_ty.clone())
                }
                NodeKind::PrimOp { name, sem, args } => {
                    let (prefix, op) = name.split_once('.').ok_or_else(|| self.err("shared rows operation"))?;
                    let ty = prefix_scalar(prefix).ok_or_else(|| self.err("shared rows operation"))?;
                    let vt = self.vector(&ty)?;
                    let args = args.iter().map(|a| Ok(self.shared_value(b, a, Some(&ty), g)?.0)).collect::<LResult<Vec<_>>>()?;
                    let flags = if let Some(OpSem::Float(f)) = sem { fp_flags(*f) } else { "" };
                    let float = matches!(ty, TypeExpr::Float { .. });
                    let call = match op {
                        "fma" => Some("fma"),
                        "abs" => Some("fabs"),
                        "sqrt" => Some("sqrt"),
                        _ => None,
                    };
                    if let Some(f) = call {
                        self.decl(format!("declare {vt} @llvm.{f}.v{LANES}{prefix}({})", vec![vt; args.len()].join(", ")));
                    }
                    let x = (0..g.regs)
                        .map(|i| {
                            let line = match call {
                                Some(f) => format!("call {vt} @llvm.{f}.v{LANES}{prefix}({})", args.iter().map(|a| format!("{vt} {}", a[i])).collect::<Vec<_>>().join(", ")),
                                None => format!("{}{op} {flags}{vt} {}, {}", if float { "f" } else { "" }, args[0][i], args[1][i]),
                            };
                            self.lane_line(b, line)
                        })
                        .collect();
                    (x, ty)
                }
                NodeKind::Fold { acc_ty, start, end, init, idx_var, body, .. } => {
                    let sums = self.shared_fold(b, id, (acc_ty, start, end, init, idx_var, *body), p, g)?;
                    if matches!(&g.at, Stage::Part { fold, .. } if *fold == id) {
                        return Ok(sums);
                    }
                    (sums, acc_ty.clone())
                }
                _ => return Err(self.err("shared rows operation")),
            };
            g.env.insert(dst.clone(), x);
        }
        let Terminator::Yield(items) = &reg.term else { return Err(self.err("shared rows result")) };
        Ok(self.shared_value(b, &items[0].1, None, g)?.0)
    }

    #[allow(clippy::type_complexity)]
    fn shared_fold(&mut self, b: &mut Body, id: NodeId, (acc_ty, start, end, init, idx_var, body): (&TypeExpr, &Expr, &Expr, &Expr, &str, RegionId), p: &SharedRows, g: &mut Group) -> LResult<Vec<String>> {
        let (e, ety) = self.eval_scalar(b, end, Some(&TypeExpr::u64_wrap()))?;
        let (s, _) = self.eval_scalar(b, start, Some(&ety))?;
        let TypeExpr::Int { signed, width, .. } = ety else { return Err(self.err("`fold` range bounds must be integers")) };
        let vt = self.vector(acc_ty)?;
        let mut zero = self.shared_value(b, init, Some(acc_ty), g)?.0;
        let (mut s, mut e) = (s, e);
        if let Stage::Part { fold, lo, hi, fresh, so_far } = &g.at
            && *fold == id
        {
            (s, e) = (lo.clone(), hi.clone());
            zero = zero.iter().zip(so_far).map(|(z, x)| self.lane_line(b, format!("select i1 {fresh}, {vt} {z}, {vt} {x}"))).collect();
        }
        let hoists = if !signed && width == IntWidth::W64 {
            let mut h = self.hoist_candidates(b, body, idx_var, &s, false);
            h.retain(|(sv, _)| !p.lanes.iter().any(|(_, x, _)| x.name == sv.name));
            h
        } else {
            Vec::new()
        };
        let ways = juggled(g.regs, p.indirect);
        let inner = !self.module.region(body).nodes.iter().any(|&n| matches!(self.module.node(n).kind, NodeKind::Fold { .. }));
        let free = matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. });
        let outer = if inner { self.own_pointers(b, &hoists, &s)? } else { Vec::new() };
        if ways > 1 && inner && free && !signed && width == IntWidth::W64 {
            let sums = self.shared_fold_in_ways(b, ways, (acc_ty, &s, &e, &zero, idx_var, body), &hoists, p, g);
            b.vals.extend(outer);
            return sums;
        }
        let inits: Vec<(String, &'static str)> = zero.into_iter().map(|z| (z, vt)).collect();
        let f = self.loop_begin(b, &s, &e, int_lty(width), signed, &inits, &hoists, body);
        b.vals.insert(idx_var.to_string(), V::S(f.iv.clone(), ety.clone()));
        b.depth += 1;
        let add = self.shared_region(b, body, p, g)?;
        b.depth -= 1;
        let op = match acc_ty {
            TypeExpr::Float { sem, .. } => format!("fadd {}", fp_flags(*sem)),
            _ => "add ".into(),
        };
        let accs: Vec<String> = f.accs.iter().map(|a| a.0.clone()).collect();
        let nexts: Vec<String> = accs.iter().zip(&add).map(|(a, x)| self.lane_line(b, format!("{op}{vt} {a}, {x}"))).collect();
        let sums = self.loop_end(b, f, &nexts);
        b.vals.extend(outer);
        b.pending.retain(|(_, _, r)| *r != body);
        Ok(sums)
    }

    /// Da al bucle que empieza en `lo` un puntero suyo a cada slice que lee seguido, y devuelve
    /// los de fuera para reponerlos al salir. Los de fuera viven toda la función: a LLVM le
    /// faltan registros, los deja en la pila y a veces los vuelve a leer en cada vuelta, un 3 %
    /// más en Zen 2 en una matriz dispersa. `launder` devuelve el mismo puntero sin que LLVM
    /// sepa cuál es hasta después de repartir las direcciones; si lo supiera, los juntaría.
    fn own_pointers(&mut self, b: &mut Body, hoists: &[(Rc<SliceV>, Hoist)], lo: &str) -> LResult<Vec<(String, V)>> {
        let mut outer = Vec::new();
        if lo.parse::<u64>().is_ok() {
            return Ok(outer);
        }
        for (sv, h) in hoists {
            let (Hoist::Iv | Hoist::Off { .. }, Mem::Scalar(mem)) = (h, &sv.mem) else { continue };
            let base = if let Hoist::Off { base, .. } = h { base } else { "0" };
            let et = self.lty(&sv.elem)?;
            self.decl("declare ptr @llvm.launder.invariant.group.p0(ptr)".into());
            let [first, there, own, back, at] = ["srf", "srp", "srp", "srb", "srp"].map(|n| self.tmp(n));
            // Antes de comprobar los límites: sin `inbounds`.
            emit(b, format!("{first} = add i64 {base}, {lo}"));
            emit(b, format!("{there} = getelementptr {et}, ptr {mem}, i64 {first}"));
            emit(b, format!("{own} = call ptr @llvm.launder.invariant.group.p0(ptr {there})"));
            emit(b, format!("{back} = sub i64 0, {first}"));
            emit(b, format!("{at} = getelementptr {et}, ptr {own}, i64 {back}"));
            let near = V::Slice(Rc::new(SliceV { mem: Mem::Scalar(at), ..(**sv).clone() }));
            outer.extend(b.vals.insert(sv.name.clone(), near).map(|v| (sv.name.clone(), v)));
        }
        Ok(outer)
    }

    /// El mismo `fold` con `ways` juegos de sumas que se turnan. Con uno solo, cada vuelta
    /// espera a que acaben las sumas de la anterior.
    #[allow(clippy::type_complexity)]
    fn shared_fold_in_ways(&mut self, b: &mut Body, ways: usize, (acc_ty, lo, hi, zero, idx_var, body): (&TypeExpr, &str, &str, &[String], &str, RegionId), hoists: &[(Rc<SliceV>, Hoist)], p: &SharedRows, g: &mut Group) -> LResult<Vec<String>> {
        let TypeExpr::Float { sem, .. } = acc_ty else { return Err(self.err("shared rows sum")) };
        let (vt, lt) = (self.vector(acc_ty)?, self.lty(acc_ty)?);
        let add = format!("fadd {}{vt}", fp_flags(*sem));
        let k = self.id();
        let (l_in, l_done) = (format!("srways{k}"), format!("srwaysd{k}"));
        let empty = self.tmp("empty");
        emit(b, format!("{empty} = icmp uge i64 {lo}, {hi}"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_in}"));
        block(b, &l_in);
        let known = self.hoist_checks(b, lo, hi, hoists, body);
        b.near.retain(|(_, _, r, ..)| *r != body);
        let (groups, upto, all) = self.whole_turns(b, (lo, hi), ways as u64);
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone());
        let none = format!("<{}>", vec![format!("{lt} -0.0"); LANES].join(", "));
        let inits: Vec<_> = (0..ways * g.regs).map(|i| (zero.get(i).cloned().unwrap_or_else(|| none.clone()), vt)).collect();
        let mut turn = |s: &mut Self, b: &mut Body, i: &str, accs: &[String]| -> LResult<Vec<String>> {
            (b.vals, b.proven, b.pending) = snap.clone();
            b.proven.extend(known.iter().map(|name| (name.clone(), i.to_string())));
            b.vals.insert(idx_var.to_string(), V::S(i.to_string(), TypeExpr::u64_wrap()));
            b.depth += 1;
            let x = s.shared_region(b, body, p, g)?;
            b.depth -= 1;
            Ok(accs.iter().zip(&x).map(|(a, x)| s.lane_line(b, format!("{add} {a}, {x}"))).collect())
        };
        let mut f = self.loop_begin(b, "0", &groups, "i64", false, &inits, &[], body);
        f.rolled = true;
        let accs: Vec<String> = f.accs.iter().map(|a| a.0.clone()).collect();
        let at = self.tmp("srwat");
        emit(b, format!("{at} = shl nuw i64 {}, {}", f.iv, ways.ilog2()));
        let mut nexts = Vec::new();
        for (w, accs) in accs.chunks(zero.len()).enumerate() {
            let [j, i] = ["srwj", "srwi"].map(|n| self.tmp(n));
            emit(b, format!("{j} = or i64 {at}, {w}"));
            emit(b, format!("{i} = add i64 {lo}, {j}"));
            nexts.extend(turn(self, b, &i, accs)?);
        }
        let mut sums = self.loop_end(b, f, &nexts);
        while sums.len() > zero.len() {
            let (low, high) = sums.split_at(sums.len() / 2);
            sums = low.iter().zip(high).map(|(x, y)| self.lane_line(b, format!("{add} {x}, {y}"))).collect();
        }
        if !all {
            let inits: Vec<_> = sums.into_iter().map(|s| (s, vt)).collect();
            let f = self.loop_begin(b, &upto, hi, "i64", false, &inits, &[], body);
            let accs: Vec<String> = f.accs.iter().map(|a| a.0.clone()).collect();
            let iv = f.iv.clone();
            let nexts = turn(self, b, &iv, &accs)?;
            sums = self.loop_end(b, f, &nexts);
        }
        (b.vals, b.proven, b.pending) = snap;
        b.pending.retain(|(_, _, r)| *r != body);
        let end = b.cur.clone();
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        Ok(sums.iter().zip(zero).map(|(s, z)| self.lane_line(b, format!("phi {vt} [ {z}, %{pre} ], [ {s}, %{end} ]"))).collect())
    }

    /// Los registros de un operando y el tipo de cada carril.
    fn shared_value(&mut self, b: &mut Body, e: &Expr, hint: Option<&TypeExpr>, g: &Group) -> LResult<(Vec<String>, TypeExpr)> {
        if let Expr::Var(v) = e
            && let Some(x) = g.env.get(v)
        {
            return Ok(x.clone());
        }
        if let Expr::Index(a, x) = e
            && let Expr::Var(a) = &**a
            && let Some((buf, stride)) = g.bufs.get(a)
        {
            let sv = self.slice_of(b, &Expr::Var(a.clone()))?;
            let (et, vt) = (self.lty(&sv.elem)?, self.vector(&sv.elem)?);
            let i = self.index_reg(b, x)?;
            let [ok, at] = ["srin", "srat"].map(|n| self.tmp(n));
            let l = self.lbl("srin");
            emit(b, format!("{ok} = icmp ult i64 {i}, {stride}"));
            emit(b, format!("br i1 {ok}, label %{l}, label %{}", g.bail));
            block(b, &l);
            emit(b, format!("{at} = mul nuw i64 {i}, {}", g.regs * LANES));
            let regs = (0..g.regs)
                .map(|r| {
                    let [o, q] = ["sro", "srp"].map(|n| self.tmp(n));
                    emit(b, format!("{o} = add nuw i64 {at}, {}", r * LANES));
                    emit(b, format!("{q} = getelementptr inbounds {et}, ptr {buf}, i64 {o}"));
                    self.lane_line(b, format!("load {vt}, ptr {q}, align {}", mem_bytes(et)))
                })
                .collect();
            return Ok((regs, sv.elem.clone()));
        }
        let (r, ty) = self.eval_scalar(b, e, hint)?;
        let (st, vt) = (self.lty(&ty)?, self.vector(&ty)?);
        let one = self.lane_line(b, format!("insertelement {vt} poison, {st} {r}, i32 0"));
        let all = self.lane_line(b, format!("shufflevector {vt} {one}, {vt} poison, <{LANES} x i32> zeroinitializer"));
        Ok((vec![all; g.regs], ty))
    }

    fn vector(&self, ty: &TypeExpr) -> LResult<&'static str> {
        vector_of(self.lty(ty)?).ok_or_else(|| self.err("shared rows type"))
    }

    fn lane_line(&mut self, b: &mut Body, line: String) -> String {
        let r = self.tmp("srx");
        emit(b, format!("{r} = {line}"));
        r
    }
}

/// Instrucción que convierte los carriles sin perder nada (`""` si son los mismos bits).
fn lane_cast(from: &TypeExpr, to: &TypeExpr) -> Option<&'static str> {
    match (from, to) {
        (TypeExpr::Float { width: a, .. }, TypeExpr::Float { width: b, .. }) if a == b => Some(""),
        (TypeExpr::Float { width: FloatWidth::F32, .. }, TypeExpr::Float { width: FloatWidth::F64, .. }) => Some("fpext"),
        (TypeExpr::Int { signed, .. }, TypeExpr::Float { width: FloatWidth::F32 | FloatWidth::F64, .. }) => Some(if *signed { "sitofp" } else { "uitofp" }),
        (TypeExpr::Int { signed: s, width: a, .. }, TypeExpr::Int { signed: t, width: b, sem }) => {
            let (a, b) = (int_bits(*a), int_bits(*b));
            if s == t && a == b {
                Some("")
            } else if a < b && (s == t || !s) {
                Some(if *s { "sext" } else { "zext" })
            } else if a == b && *sem == IntSem::Wrap {
                Some("")
            } else {
                None
            }
        }
        _ => None,
    }
}
