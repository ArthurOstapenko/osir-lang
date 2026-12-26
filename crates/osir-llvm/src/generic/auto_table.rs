//! Independencia por bloques en tablas de última posición. Al entrar en un
//! bloque, cualquier posición anterior y el centinela cero son indistinguibles
//! si el único uso de la posición está dominado por la prueba de distancia.
//! También admitimos un cursor que nunca llega al bloque siguiente.
use super::*;

pub(super) struct Table {
    pub name: String,
    pub len: String,
    pub op: Operation,
}

pub(super) enum Operation {
    Positions {
        block: u64,
        cache: Option<Box<Cache>>,
    },
    Histogram {
        bytes: u64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fact {
    Same, // idéntico con tabla compartida o privada
    Index,
    Length,
    Num(u64),
    Plus(u64),
    Offset,
    Entry,
    Wide,
    Candidate,
    Distance,
    Valid,
    Start,
    Cursor,
    AtCursor,
    Next,
    Room(u64),
    Fits(u64),
    Both(u64),
    BlockLeft,
    InputLeft,
    Left,
    Bound(u64), // <= espacio restante en el bloque menos esta reserva
    Counter,
    Increment,
}
use Fact::*;

impl Fact {
    fn same(self) -> bool {
        !matches!(
            self,
            Entry | Wide | Candidate | Distance | Cursor | AtCursor | Next
        )
    }
}

struct Proof<'a> {
    module: &'a Module,
    src: &'a str,
    block: Option<u64>,
    table: Option<(String, String)>,
    stored: bool,
}

#[derive(Clone, Default)]
struct Scope {
    vars: HashMap<String, Fact>,
    valid: bool,
    room: u64,
    counting: bool,
}

impl Scope {
    fn get(&self, e: &Expr, src: &str) -> Option<Fact> {
        match e {
            Expr::Lit(Literal::UInt(n), _) => Some(Num(*n)),
            Expr::Lit(..) => Some(Same),
            Expr::Var(v) => {
                let x = *self.vars.get(v)?;
                Some(
                    if self.valid && matches!(x, Entry | Wide | Candidate | Distance) {
                        Same
                    } else {
                        x
                    },
                )
            }
            Expr::Index(s, i)
                if matches!(&**s, Expr::Var(v) if v == src) && self.get(i, src)?.same() =>
            {
                Some(Same)
            }
            _ => None,
        }
    }

    fn bind(&mut self, v: &str, x: Fact) -> Option<()> {
        self.vars.insert(v.to_owned(), x).is_none().then_some(())
    }
}

impl Proof<'_> {
    fn op(&mut self, s: &Scope, name: &str, a: &[Fact]) -> Option<Fact> {
        Some(match (name, a) {
            ("u64.and", [Index, Num(mask)]) => {
                let b = mask.checked_add(1)?;
                if !b.is_power_of_two() || b > u32::MAX as u64 || *self.block.get_or_insert(b) != b
                {
                    return None;
                }
                Offset
            }
            ("u64.add", [Index, Num(k)]) if *k <= u32::MAX as u64 => Plus(*k),
            ("u64.sub", [Wide, Num(1)]) => Candidate,
            ("u64.sub", [Index, Candidate]) | ("u64.sub", [Plus(1), Wide]) => Distance,
            ("u64.le", [Distance, Offset]) => Valid,
            ("bool.and", [Valid, x] | [x, Valid]) if x.same() => Valid,
            ("select", [Valid, Distance | Candidate | Wide, x]) if x.same() => Same,
            // Al inicio i >= cursor siempre; i == cursor solo se observa
            // combinado con el inicio de bloque.
            ("u64.ge", [Index, Cursor]) => Same,
            ("u64.eq", [Index, Cursor]) => AtCursor,
            ("u64.eq", [Offset, Num(0)]) => Start,
            ("bool.or", [Start, AtCursor] | [AtCursor, Start]) => Same,
            ("u64.le", [Offset, Num(k)]) => Room(self.block?.checked_sub(*k)?),
            ("u64.le", [Plus(k), Length]) => Fits(*k),
            ("bool.and", [Room(a), Fits(b)] | [Fits(b), Room(a)]) => Both(*a.min(b)),
            ("u64.sub", [Num(b), Offset]) if Some(*b) == self.block => BlockLeft,
            ("u64.sub", [Length, Index]) => InputLeft,
            ("u64.min", [BlockLeft, InputLeft] | [InputLeft, BlockLeft]) => Left,
            ("u64.sub", [Left, Num(k)]) if *k <= s.room => Bound(*k),
            ("u64.add", [Counter, Num(1)]) => Increment,
            ("select", [_, Increment, Counter]) if a[0].same() => Increment,
            ("u64.add", [Bound(k), Num(d)]) if d < k && *d > 0 => Bound(k - d),
            ("u64.add", [Index, Bound(k)]) if *k > 0 && !s.counting => Next,
            _ if a.iter().all(|x| x.same()) => Same,
            _ => return None,
        })
    }

    fn region(&mut self, id: RegionId, mut s: Scope) -> Option<Vec<Fact>> {
        let reg = self.module.region(id);
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let get = |e: &Expr| s.get(e, self.src);
            let out = match &node.kind {
                NodeKind::PrimOp { name, args, sem } => {
                    let a = args.iter().map(get).collect::<Option<Vec<_>>>()?;
                    if matches!(name.as_str(), "u64.add" | "u64.sub")
                        && !matches!(sem, Some(OpSem::Int(IntSem::Wrap)))
                    {
                        return None;
                    }
                    vec![self.op(&s, name, &a)?]
                }
                NodeKind::Cast { target_ty, value } => vec![match get(value)? {
                    Entry if *target_ty == TypeExpr::u64_wrap() => Wide,
                    Plus(1) if *target_ty == word() => Plus(1),
                    x if x.same() => Same,
                    _ => return None,
                }],
                NodeKind::Load {
                    region,
                    slice: Expr::Var(v),
                    index,
                    ..
                } if !s.counting && self.table.is_none() && get(index)?.same() => {
                    self.table = Some((v.clone(), region.clone()));
                    vec![Entry, Same]
                }
                NodeKind::Store {
                    region,
                    slice: Expr::Var(v),
                    index,
                    value,
                    ..
                } if !s.counting
                    && !self.stored
                    && self.table.as_ref()? == &(v.clone(), region.clone())
                    && get(index)?.same()
                    && get(value)? == Plus(1) =>
                {
                    self.stored = true;
                    vec![Same]
                }
                NodeKind::Gamma {
                    cond,
                    then_region,
                    else_region,
                } => {
                    let c = get(cond)?;
                    if !c.same() {
                        return None;
                    }
                    let mut yes = s.clone();
                    yes.valid |= c == Valid;
                    if let Both(k) = c {
                        yes.room = k;
                    }
                    let left = self.region(*then_region, yes)?;
                    let right = self.region(*else_region, s.clone())?;
                    left.into_iter()
                        .zip(right)
                        .map(|(x, y)| match (x, y) {
                            (Cursor | Next, Cursor | Next) => Some(Next),
                            _ if x.same() && y.same() => Some(Same),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?
                }
                NodeKind::ThetaWhile {
                    max,
                    inits,
                    acc_vars,
                    idx_var,
                    body,
                } if !s.counting => {
                    let (Bound(k), [init], [acc]) =
                        (get(max)?, inits.as_slice(), acc_vars.as_slice())
                    else {
                        return None;
                    };
                    if get(init)? != Num(0) {
                        return None;
                    }
                    let mut inner = s.clone();
                    inner.counting = true;
                    inner.bind(idx_var, Same)?;
                    inner.bind(acc, Counter)?;
                    let ys = self.region(*body, inner)?;
                    if !matches!(ys.as_slice(), [c, Increment] if c.same()) {
                        return None;
                    }
                    vec![Bound(k)]
                }
                _ => return None,
            };
            if out.len() != node.bindings.len() {
                return None;
            }
            for (v, x) in node.bindings.iter().zip(out) {
                s.bind(v, x)?;
            }
        }
        let Terminator::Yield(items) = &reg.term else {
            return None;
        };
        items.iter().map(|(_, e)| s.get(e, self.src)).collect()
    }
}

fn word() -> TypeExpr {
    TypeExpr::Int {
        signed: false,
        width: IntWidth::W32,
        sem: IntSem::Wrap,
    }
}

impl Em<'_> {
    pub(super) fn prove_table(&self, b: &Body, lp: &LoopParts, node: &NodeKind) -> Option<Table> {
        let (Some(Expr::Var(src)), Expr::Var(dst)) = (&lp.in_slice, &lp.out_slice) else {
            return None;
        };
        let V::Slice(source) = b.vals.get(src)? else {
            return None;
        };
        let NodeKind::ThetaSeq {
            in_region: input,
            out_region: output,
            acc_vars,
            ..
        } = node
        else {
            return None;
        };
        let (name, region, op) = if let [token] = acc_vars.as_slice()
            && let Some((name, region, bytes)) = histogram(self.module, b, lp, token)
        {
            (name, region, Operation::Histogram { bytes })
        } else {
            let mut s = Scope::default();
            for (v, x) in &b.vals {
                match x {
                    V::S(r, _) => s.bind(v, if r == &source.len { Length } else { Same })?,
                    V::Tok => s.bind(v, Same)?,
                    _ => (),
                }
            }
            s.bind(&lp.idx_var, Index)?;
            s.bind(lp.elem_var.as_ref()?, Same)?;
            if let Some(acc) = &lp.acc_var {
                if !matches!(&lp.init, Some(Expr::Lit(Literal::UInt(0), Some(t))) if *t == TypeExpr::u64_wrap())
                {
                    return None;
                }
                s.bind(acc, Cursor)?;
            }
            let mut p = Proof {
                module: self.module,
                src,
                block: None,
                table: None,
                stored: false,
            };
            let ys = p.region(lp.body, s)?;
            match ys.as_slice() {
                [x, Same, Next | Cursor] if x.same() && lp.acc_var.is_some() => (),
                [x, Same] if x.same() && lp.acc_var.is_none() => (),
                _ => return None,
            }
            let (name, region) = p.table?;
            if !p.stored {
                return None;
            }
            let V::Slice(tab) = b.vals.get(&name)? else {
                return None;
            };
            if tab.elem != word() {
                return None;
            }
            let cache = cache(self.module, lp, src, &name, &source.elem).map(Box::new);
            (
                name,
                region,
                Operation::Positions {
                    block: p.block?,
                    cache,
                },
            )
        };
        let f = self.module.find_function(&self.fname)?;
        let facts = RegionFacts::from_where(&f.where_clauses);
        if !facts.is_disjoint(input, output)
            || !facts.is_disjoint(input, &region)
            || !facts.is_disjoint(output, &region)
        {
            return None;
        }
        for (v, r) in [(src, input), (dst, output), (&name, &region)] {
            let V::Slice(sv) = b.vals.get(v)? else {
                return None;
            };
            if sv.atomic.is_some()
                || !matches!(sv.mem, Mem::Scalar(_))
                || !f
                    .params
                    .iter()
                    .any(|(n, t)| n == v && matches!(t, TypeExpr::Slice{region,..} if region == r))
            {
                return None;
            }
        }
        let V::Slice(tab) = b.vals.get(&name)? else {
            return None;
        };
        Some(Table {
            name,
            op,
            len: tab.len.clone(),
        })
    }
}

// Una celda privada conserva el elemento que escribió la posición. La
// mitad baja se combina como antes para reconstruir la tabla pública.
#[derive(Clone)]
pub(super) struct Cache {
    pub table: String,
    pub source: String,
    pub element: String,
    pub candidate: String,
    pub previous: Option<V>,
}

// La prueba de independencia ya exige una sola lectura y una sola
// escritura de i+1. Para asociar el elemento a esa posición exigimos
// además la misma clave, sin ramas intermedias que puedan omitirlas.
fn cache(m: &Module, lp: &LoopParts, src: &str, table: &str, ty: &TypeExpr) -> Option<Cache> {
    if lp.acc_var.is_some()
        || !matches!(
            ty,
            TypeExpr::Int {
                signed: false,
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                sem: IntSem::Wrap
            }
        )
    {
        return None;
    }
    let mut load = None;
    let mut stored = false;
    let mut wide = None;
    for &id in &m.region(lp.body).nodes {
        let n = m.node(id);
        let result = || n.bindings.first().map(String::as_str);
        match &n.kind {
            NodeKind::Load {
                index: Expr::Var(key),
                ..
            } => load = Some((key, result()?)),
            NodeKind::Store {
                index: Expr::Var(key),
                ..
            } if load?.0 == key => stored = true,
            NodeKind::Cast {
                value: Expr::Var(v),
                target_ty,
            } if load.is_some_and(|(_, old)| old == v) && *target_ty == TypeExpr::u64_wrap() => {
                wide = result()
            }
            _ => (),
        }
    }
    if !stored {
        return None;
    }
    Some(Cache {
        table: table.into(),
        source: src.into(),
        element: lp.elem_var.clone()?,
        candidate: find_read(m, lp, src, wide?)?,
        previous: None,
    })
}

// Se acepta tanto calcular "anterior = posición - 1" antes de comprobar
// la distancia como hacerlo dentro de la rama válida. No identificar dos
// valores con el mismo nombre que pertenezcan a ramas distintas.
fn find_read(m: &Module, lp: &LoopParts, src: &str, wide: &str) -> Option<String> {
    let mut names = HashSet::from([lp.idx_var.clone(), lp.elem_var.clone()?]);
    let mut pending = vec![lp.body];
    let mut pairs = Vec::new();
    let mut candidates = HashSet::new();
    while let Some(id) = pending.pop() {
        let r = m.region(id);
        for &nid in &r.nodes {
            let node = m.node(nid);
            if !node
                .bindings
                .iter()
                .cloned()
                .chain(facts::node_binders(&node.kind))
                .all(|v| names.insert(v))
            {
                return None;
            }
            if let NodeKind::PrimOp {
                name,
                sem: Some(OpSem::Int(IntSem::Wrap)),
                args,
            } = &node.kind
                && name == "u64.sub"
                && matches!(args.as_slice(),[Expr::Var(v),Expr::Lit(Literal::UInt(1),_)] if v==wide)
            {
                candidates.insert(node.bindings.first()?.clone());
            }
            for_each_expr_in_kind(&node.kind, &mut |e| index_pairs(e, &mut pairs));
            pending.extend(child_regions(&node.kind));
        }
        for e in terminator_exprs(&r.term) {
            index_pairs(e, &mut pairs);
        }
    }
    pairs
        .into_iter()
        .find_map(|(s, i)| (s == src && candidates.contains(&i)).then_some(i))
}

impl Em<'_> {
    pub(super) fn cached_load(
        &mut self,
        b: &mut Body,
        table: &SliceV,
        idx: &str,
    ) -> LResult<Vec<V>> {
        let Mem::Scalar(ptr) = &table.mem else {
            unreachable!()
        };
        let cache = b.position_cache.as_ref().unwrap();
        let V::Slice(source) = &b.vals[&cache.source] else {
            unreachable!()
        };
        let ty = source.elem.clone();
        let lt = self.lty(&ty)?;
        let (cell, both, hi, value, pos) = (
            self.tmp("cell"),
            self.tmp("pair"),
            self.tmp("upper"),
            self.tmp("cached"),
            self.tmp("pos"),
        );
        emit(
            b,
            format!("{cell} = getelementptr inbounds i64, ptr {ptr}, i64 {idx}"),
        );
        emit(b, format!("{both} = load i64, ptr {cell}, align 8"));
        emit(b, format!("{hi} = lshr i64 {both}, 32"));
        emit(b, format!("{value} = trunc i64 {hi} to {lt}"));
        emit(b, format!("{pos} = trunc i64 {both} to i32"));
        b.position_cache.as_mut().unwrap().previous = Some(V::S(value, ty));
        Ok(vec![V::S(pos, word()), V::Tok])
    }

    pub(super) fn cached_store(
        &mut self,
        b: &mut Body,
        table: &SliceV,
        idx: &str,
        value: &Expr,
    ) -> LResult<Vec<V>> {
        let Mem::Scalar(ptr) = &table.mem else {
            unreachable!()
        };
        let cache = b.position_cache.as_ref().unwrap();
        let V::S(x, ty) = b.vals[&cache.element].clone() else {
            unreachable!()
        };
        let lt = self.lty(&ty)?;
        let (pos, _) = self.eval_scalar(b, value, Some(&word()))?;
        let (cell, wide, hi, lo, pair) = (
            self.tmp("cell"),
            self.tmp("wide"),
            self.tmp("upper"),
            self.tmp("low"),
            self.tmp("pair"),
        );
        emit(
            b,
            format!("{cell} = getelementptr inbounds i64, ptr {ptr}, i64 {idx}"),
        );
        emit(b, format!("{wide} = zext {lt} {x} to i64"));
        emit(b, format!("{hi} = shl i64 {wide}, 32"));
        emit(b, format!("{lo} = zext i32 {pos} to i64"));
        emit(b, format!("{pair} = or i64 {hi}, {lo}"));
        emit(b, format!("store i64 {pair}, ptr {cell}, align 8"));
        Ok(vec![V::Tok])
    }
}

// Una suma modular por vuelta es asociativa por celda. La clave, el
// sumando y la salida deben ser independientes de la tabla. Solo se
// admite la cadena lineal load -> add -> store del mismo token y clave.
pub(super) fn histogram(m: &Module, b: &Body, lp: &LoopParts, token: &str) -> Option<(String, String, u64)> {
    let r = m.region(lp.body);
    let mut independent: HashSet<&str> = b
        .vals
        .iter()
        .filter_map(|(name, v)| matches!(v, V::S(..)).then_some(name.as_str()))
        .collect();
    independent.insert(&lp.idx_var);
    independent.insert(lp.elem_var.as_deref()?);
    let mut bound: HashSet<&str> = b.vals.keys().map(String::as_str).collect();
    bound.insert(&lp.idx_var);
    bound.insert(lp.elem_var.as_deref()?);
    let mut read = None;
    let mut sum = None;
    let mut written = None;
    for &id in &r.nodes {
        let n = m.node(id);
        if !n.bindings.iter().all(|v| bound.insert(v)) {
            return None;
        }
        let free = |e: &Expr| match e {
            Expr::Var(v) => independent.contains(v.as_str()),
            Expr::Lit(..) => true,
            _ => false,
        };
        let single = || match n.bindings.as_slice() {
            [v] => Some(v.as_str()),
            _ => None,
        };
        match &n.kind {
            NodeKind::Load {
                slice: Expr::Var(name),
                region,
                index,
                state: Expr::Var(st),
            } if read.is_none() && st == token && free(index) => {
                let [old, next] = n.bindings.as_slice() else {
                    return None;
                };
                let V::Slice(tab) = b.vals.get(name)? else {
                    return None;
                };
                let TypeExpr::Int {
                    signed,
                    width,
                    sem: IntSem::Wrap,
                } = tab.elem
                else {
                    return None;
                };
                let bytes = match width {
                    IntWidth::W8 => 1,
                    IntWidth::W16 => 2,
                    IntWidth::W32 => 4,
                    IntWidth::W64 => 8,
                    _ => return None,
                };
                let op = format!("{}{}.add", if signed { "i" } else { "u" }, bytes * 8);
                read = Some((name, region, index, old, next, bytes, op));
            }
            NodeKind::Cast { value, .. } if free(value) => {
                independent.insert(single()?);
            }
            NodeKind::PrimOp { args, .. } if args.iter().all(free) => {
                independent.insert(single()?);
            }
            NodeKind::PrimOp {
                name,
                sem: Some(OpSem::Int(IntSem::Wrap)),
                args,
            } if sum.is_none() => {
                let (_, _, _, old, _, _, op) = read.as_ref()?;
                let [x, y] = args.as_slice() else { return None };
                let prior = |e: &Expr| matches!(e,Expr::Var(v) if v==*old);
                if name != op || !(prior(x) && free(y) || prior(y) && free(x)) {
                    return None;
                }
                sum = Some(single()?);
            }
            NodeKind::Store {
                slice: Expr::Var(dst),
                region,
                index,
                value: Expr::Var(v),
                state: Expr::Var(st),
            } if written.is_none() => {
                let (table, reg, key, _, next, _, _) = read.as_ref()?;
                if dst != *table || region != *reg || index != *key || v != sum? || st != *next {
                    return None;
                }
                written = Some(single()?);
            }
            _ => return None,
        }
    }
    let Terminator::Yield(ys) = &r.term else {
        return None;
    };
    let [(_, out), (_, Expr::Var(st))] = ys.as_slice() else {
        return None;
    };
    if st != written?
        || !matches!(out, Expr::Lit(..))
            && !matches!(out,Expr::Var(v) if independent.contains(v.as_str()))
    {
        return None;
    }
    let (name, region, _, _, _, bytes, _) = read?;
    Some((name.clone(), region.clone(), bytes))
}
