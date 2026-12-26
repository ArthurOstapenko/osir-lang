//! Fusión de registros de tramos empaquetados. La búsqueda conserva el
//! hash original y guarda la palabra junto a su posición.
//! El índice inverso solo se consulta al comienzo de una secuencia:
//! se puede diferir la emisión hasta encontrar su final.
//! Se comprueban las cinco fases y sus conexiones antes de omitir vectores.
use super::*;
use IntWidth::{W8, W32, W64};

#[derive(Clone, Copy, PartialEq)]
enum Arg<'a> {
    Var(&'a str),
    N(u64),
    Word(u64),
    Byte(u64),
    At(&'a str, &'a str),
}
use Arg::*;

fn uint(width: IntWidth) -> TypeExpr {
    TypeExpr::Int {
        signed: false,
        width,
        sem: IntSem::Wrap,
    }
}

impl<'a> Arg<'a> {
    fn name(self) -> Option<&'a str> {
        if let Var(v) = self { Some(v) } else { None }
    }

    fn matches(self, e: &Expr) -> bool {
        match (self, e) {
            (Var(a), Expr::Var(b)) => a == b,
            (At(a, i), Expr::Index(s, j)) => Var(a).matches(s) && Var(i).matches(j),
            (N(x), Expr::Lit(Literal::UInt(y), Some(t))) => x == *y && *t == uint(W64),
            (Word(x), Expr::Lit(Literal::UInt(y), Some(t))) => x == *y && *t == uint(W32),
            (Byte(x), Expr::Lit(Literal::UInt(y), Some(t))) => x == *y && *t == uint(W8),
            _ => false,
        }
    }
}

fn indexed<'a>(s: Arg<'a>, i: Arg<'a>) -> Option<Arg<'a>> {
    Some(At(s.name()?, i.name()?))
}

fn same_args(xs: &[Arg], es: &[Expr]) -> bool {
    xs.len() == es.len() && xs.iter().zip(es).all(|(x, e)| x.matches(e))
}

fn vars<const K: usize>(names: &[String]) -> Option<[Arg<'_>; K]> {
    let a: &[String; K] = names.try_into().ok()?;
    Some(std::array::from_fn(|i| Var(&a[i])))
}

type Seq<'a, const A: usize, const R: usize> = (Pat<'a>, Arg<'a>, [Arg<'a>; A], Arg<'a>, [Arg<'a>; R]);
struct Pat<'a> {
    m: &'a Module,
    r: &'a Region,
    nodes: std::slice::Iter<'a, NodeId>,
}

impl<'a> Pat<'a> {
    fn new(m: &'a Module, id: RegionId) -> Self {
        let r = m.region(id);
        Self {
            m,
            r,
            nodes: r.nodes.iter(),
        }
    }

    fn next(&mut self) -> Option<&'a Node> {
        Some(self.m.node(*self.nodes.next()?))
    }

    fn end(self, xs: &[Arg]) -> Option<()> {
        if self.nodes.len() != 0 {
            return None;
        }
        match &self.r.term {
            Terminator::Yield(items)
                if xs.len() == items.len() && xs.iter().zip(items).all(|(x, (_, e))| x.matches(e)) =>
            {
                Some(())
            }
            _ => None,
        }
    }

    fn op(&mut self, op: &str, xs: &[Arg]) -> Option<Arg<'a>> {
        let n = self.next()?;
        let NodeKind::PrimOp { name, sem, args } = &n.kind else {
            return None;
        };
        if name != op || !same_args(xs, args) || !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))) {
            return None;
        }
        let [v] = vars(&n.bindings)?;
        Some(v)
    }

    fn cast(&mut self, width: IntWidth, x: Arg) -> Option<Arg<'a>> {
        let n = self.next()?;
        let NodeKind::Cast { target_ty, value } = &n.kind else {
            return None;
        };
        let [v] = vars(&n.bindings)?;
        (*target_ty == uint(width) && x.matches(value)).then_some(v)
    }

    fn branch<const K: usize>(
        &mut self,
        test: Arg,
        yes: impl FnOnce(Self) -> Option<()>,
        no: impl FnOnce(Self) -> Option<()>,
    ) -> Option<[Arg<'a>; K]> {
        let n = self.next()?;
        let NodeKind::Gamma {
            cond,
            then_region,
            else_region,
        } = &n.kind
        else {
            return None;
        };
        if !test.matches(cond) {
            return None;
        }
        yes(Self::new(self.m, *then_region))?;
        no(Self::new(self.m, *else_region))?;
        vars(&n.bindings)
    }

    fn len(&mut self, s: Arg) -> Option<Arg<'a>> {
        let n = self.next()?;
        let NodeKind::SliceLen { slice } = &n.kind else {
            return None;
        };
        let [v] = vars(&n.bindings)?;
        s.matches(slice).then_some(v)
    }

    fn alloc(&mut self, size: Arg, width: IntWidth) -> Option<[Arg<'a>; 2]> {
        let n = self.next()?;
        let NodeKind::RegionAlloc { len, elem_ty, .. } = &n.kind else {
            return None;
        };
        if !size.matches(len) || *elem_ty != uint(width) {
            return None;
        }
        vars(&n.bindings)
    }

    fn call<const K: usize>(&mut self, xs: &[Arg], lengths: &[Arg]) -> Option<(&'a FnDecl, [Arg<'a>; K])> {
        let n = self.next()?;
        let NodeKind::Call { callee, args, .. } = &n.kind else {
            return None;
        };
        if !same_args(xs, args) {
            return None;
        }
        let f = self.m.find_function(callee)?;
        let len = |name: &str| lengths.get(f.params.iter().position(|(p, _)| p == name)?).copied();
        for wc in &f.where_clauses {
            match wc {
                WhereClause::Disjoint(..) => (),
                WhereClause::LenCmp {
                    left,
                    op: CmpOp::Eq,
                    right,
                } => {
                    let expected = match right {
                        LenExpr::Const(k) => N(*k),
                        LenExpr::LenOf(r) => len(r)?,
                    };
                    if len(left)? != expected {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        Some((f, vars(&n.bindings)?))
    }

    fn seq<const A: usize, const R: usize>(&mut self, io: [Arg; 4], init: &[Arg]) -> Option<Seq<'a, A, R>> {
        let n = self.next()?;
        let NodeKind::ThetaSeq {
            in_slice,
            in_state,
            out_slice,
            out_state,
            spans: None,
            segment: None,
            inits,
            idx_var,
            acc_vars,
            elem_var,
            body,
            ..
        } = &n.kind
        else {
            return None;
        };
        if !io
            .iter()
            .zip([in_slice, in_state, out_slice, out_state])
            .all(|(v, e)| v.matches(e))
            || !same_args(init, inits)
        {
            return None;
        }
        Some((
            Self::new(self.m, *body),
            Var(idx_var),
            vars(acc_vars)?,
            Var(elem_var),
            vars(&n.bindings)?,
        ))
    }

    fn ret(self, xs: &[Arg]) -> Option<()> {
        let Terminator::Return(items) = &self.r.term else {
            return None;
        };
        (self.nodes.len() == 0 && same_args(xs, items)).then_some(())
    }
}

fn params<const K: usize>(f: &FnDecl) -> Option<[Arg<'_>; K]> {
    if f.params.len() != K {
        return None;
    }
    Some(std::array::from_fn(|i| Var(&f.params[i].0)))
}

fn literal(e: &Expr, w: IntWidth) -> Option<u64> {
    let Expr::Lit(Literal::UInt(n), Some(t)) = e else {
        return None;
    };
    (*t == uint(w)).then_some(*n)
}

struct Stream {
    block: u64,
    entries: u64,
    multiplier: u64,
}

fn pipeline(m: &Module, f: &FnDecl) -> Option<Stream> {
    let [src, starts, data, si, ss, sd, world] = params(f)?;
    if !f.params[3..].iter().all(|(_, t)| matches!(t, TypeExpr::StateToken(_)))
        || !matches!(f.returns.as_slice(),[(_,t),(_,TypeExpr::StateToken(_)),(_,TypeExpr::StateToken(_)),(_,TypeExpr::StateToken(_)),(_,TypeExpr::StateToken(_))] if *t==uint(W64))
    {
        return None;
    }
    let mut p = Pat::new(m, f.body);
    let n = p.len(src)?;
    let nb = p.len(starts)?;
    let NodeKind::RegionAlloc { len, .. } = &m.node(*p.nodes.as_slice().first()?).kind else {
        return None;
    };
    let entries = literal(len, W64)?;
    if !entries.is_power_of_two() || !(2..=65536).contains(&entries) {
        return None;
    }
    let [tab, sh] = p.alloc(N(entries), W32)?;
    let [rec, sr] = p.alloc(n, W64)?;
    let [rev, sq] = p.alloc(n, W64)?;
    let [sizes, sk] = p.alloc(nb, W64)?;
    let (search, [sh1, si1, sr1]) = p.call(&[src, tab, rec, si, sh, sr], &[n, N(entries), n])?;
    let (next, [sr2, sq1]) = p.call(&[rec, rev, sr1, sq], &[n, n])?;
    let (measure, [sr3, sq2, sk1]) = p.call(&[rec, rev, sizes, sr2, sq1, sk], &[n, n, nb])?;
    let (prefix, [total, sk2, ss1]) = p.call(&[sizes, starts, sk1, ss], &[nb, nb])?;
    let cap = p.len(data)?;
    let used = p.op("u64.min", &[cap, total])?;
    let split = p.next()?;
    let NodeKind::RegionSplit { slice, at, state, .. } = &split.kind else {
        return None;
    };
    if !data.matches(slice) || !used.matches(at) || !sd.matches(state) {
        return None;
    }
    let [out, tail, sp, st] = vars(&split.bindings)?;
    let (emit, [done, si2, sr4, sq3, sp1, w0]) =
        p.call(&[src, rec, rev, out, si1, sr3, sq2, sp, world], &[n, n, n, used])?;
    let clear = p.next()?;
    let NodeKind::ParFor {
        out_slice,
        out_state,
        body,
        ..
    } = &clear.kind
    else {
        return None;
    };
    if !tail.matches(out_slice) || !st.matches(out_state) {
        return None;
    }
    Pat::new(m, *body).end(&[Byte(0)])?;
    let [st1] = vars(&clear.bindings)?;
    let join = p.next()?;
    let NodeKind::RegionJoin {
        left_state,
        right_state,
        ..
    } = &join.kind
    else {
        return None;
    };
    if !sp1.matches(left_state) || !st1.matches(right_state) {
        return None;
    }
    let [sd1] = vars(&join.bindings)?;
    let fits = p.op("u64.ge", &[done, n])?;
    let size = p.op("select", &[fits, total, N(u64::MAX)])?;
    let mut w = w0;
    for s in [sh1, sr4, sq3, sk2] {
        let esc = p.next()?;
        let NodeKind::RegionEscape { state, world_state, .. } = &esc.kind else {
            return None;
        };
        if !s.matches(state) || !w.matches(world_state) {
            return None;
        }
        [w] = vars(&esc.bindings)?;
    }
    p.ret(&[size, si2, ss1, sd1, w])?;
    let facts = RegionFacts::from_where(&f.where_clauses);
    let region = |j: usize, mode, width| {
        let TypeExpr::Slice { region, cap, elem } = &f.params[j].1 else {
            return None;
        };
        (*cap == mode && **elem == uint(width)).then_some(region)
    };
    let a = region(0, CapMode::Shr, W8)?;
    let b = region(1, CapMode::Mut, W64)?;
    let d = region(2, CapMode::Mut, W8)?;
    if !facts.is_disjoint(a, b) || !facts.is_disjoint(a, d) || !facts.is_disjoint(b, d) {
        return None;
    }
    for fun in [f, search, next, measure, prefix, emit] {
        if !unshadowed(m, fun.body, &fun.params.iter().map(|(k, _)| k.clone()).collect()) {
            return None;
        }
    }
    let NodeKind::ThetaSeq { body, .. } = m.node(*m.region(search.body).nodes.get(1)?).kind else {
        return None;
    };
    let NodeKind::PrimOp { args, .. } = &m.node(*m.region(body).nodes.first()?).kind else {
        return None;
    };
    let block = literal(args.get(1)?, W64)?.checked_add(1)?;
    if !(256..=65536).contains(&block) || !block.is_power_of_two() {
        return None;
    }
    let multiplier = check_search(m, search, entries, block)?;
    check_next(m, next, block)?;
    check_measure(m, measure, block)?;
    check_prefix(m, prefix)?;
    check_emitter(m, emit, block)?;
    Some(Stream {
        block,
        entries,
        multiplier,
    })
}
impl<'a> Pat<'a> {
    fn load(&mut self, s: Arg, i: Arg, t: Arg) -> Option<[Arg<'a>; 2]> {
        let n = self.next()?;
        let NodeKind::Load {
            slice, index, state, ..
        } = &n.kind
        else {
            return None;
        };
        if !s.matches(slice) || !i.matches(index) || !t.matches(state) {
            return None;
        }
        vars(&n.bindings)
    }
    fn store(&mut self, s: Arg, i: Arg, x: Arg, t: Arg) -> Option<Arg<'a>> {
        let n = self.next()?;
        let NodeKind::Store {
            slice,
            index,
            state,
            value,
            ..
        } = &n.kind
        else {
            return None;
        };
        if !s.matches(slice) || !i.matches(index) || !t.matches(state) || !x.matches(value) {
            return None;
        }
        let [v] = vars(&n.bindings)?;
        Some(v)
    }
}
fn check_search(m: &Module, f: &FnDecl, entries: u64, block: u64) -> Option<u64> {
    let [src, tab, rec, ssrc, sh, sr] = params(f)?;
    let mut r = Pat::new(m, f.body);
    let n = r.len(src)?;
    let mut hash_multiplier = None;
    let (inner, i, [t, nxt], _, [t9, _, ssrc1, sr1]) = r.seq([src, ssrc, rec, sr], &[sh, N(0)])?;
    {
        let mut r = inner;
        let written = r.op("u64.and", &[i, N(block - 1)])?;
        let room = r.op("u64.le", &[written, N(block - 12)])?;
        let i12 = r.op("u64.add", &[i, N(12)])?;
        let fits = r.op("u64.le", &[i12, n])?;
        let can = r.op("bool.and", &[room, fits])?;
        let free = r.op("u64.ge", &[i, nxt])?;
        let [payload, nxt1, t2] = r.branch(
            can,
            |mut r| {
                let i1 = r.op("u64.add", &[i, N(1)])?;
                let i2 = r.op("u64.add", &[i, N(2)])?;
                let i3 = r.op("u64.add", &[i, N(3)])?;
                let b0 = r.cast(W32, indexed(src, i)?)?;
                let b1 = r.cast(W32, indexed(src, i1)?)?;
                let b2 = r.cast(W32, indexed(src, i2)?)?;
                let b3 = r.cast(W32, indexed(src, i3)?)?;
                let s1 = r.op("u32.shl", &[b1, Word(8)])?;
                let s2 = r.op("u32.shl", &[b2, Word(16)])?;
                let s3 = r.op("u32.shl", &[b3, Word(24)])?;
                let v01 = r.op("u32.or", &[b0, s1])?;
                let v23 = r.op("u32.or", &[s2, s3])?;
                let v = r.op("u32.or", &[v01, v23])?;
                let NodeKind::PrimOp { args, .. } = &m.node(*r.nodes.as_slice().first()?).kind else {
                    return None;
                };
                let multiplier = literal(args.get(1)?, W32)?;
                hash_multiplier = Some(multiplier);
                let hm = r.op("u32.mul", &[v, Word(multiplier)])?;
                let h0 = r.op("u32.shr", &[hm, Word((32 - entries.trailing_zeros()).into())])?;
                let h = r.cast(W64, h0)?;
                let [c, t1] = r.load(tab, h, t)?;
                let ip32 = r.cast(W32, i1)?;
                let updated = r.store(tab, h, ip32, t1)?;
                let c64 = r.cast(W64, c)?;
                let cand = r.op("u64.sub", &[c64, N(1)])?;
                let dist = r.op("u64.sub", &[i, cand])?;
                let valid = r.op("u64.le", &[dist, written])?;
                let v_try = r.op("bool.and", &[free, valid])?;
                let [item, advance] = r.branch(
                    v_try,
                    |mut r| {
                        let c1 = r.op("u64.add", &[cand, N(1)])?;
                        let c2 = r.op("u64.add", &[cand, N(2)])?;
                        let c3 = r.op("u64.add", &[cand, N(3)])?;
                        let d0 = r.cast(W32, indexed(src, cand)?)?;
                        let d1 = r.cast(W32, indexed(src, c1)?)?;
                        let d2 = r.cast(W32, indexed(src, c2)?)?;
                        let d3 = r.cast(W32, indexed(src, c3)?)?;
                        let e1 = r.op("u32.shl", &[d1, Word(8)])?;
                        let e2 = r.op("u32.shl", &[d2, Word(16)])?;
                        let e3 = r.op("u32.shl", &[d3, Word(24)])?;
                        let w01 = r.op("u32.or", &[d0, e1])?;
                        let w23 = r.op("u32.or", &[e2, e3])?;
                        let ww = r.op("u32.or", &[w01, w23])?;
                        let same = r.op("u32.eq", &[ww, v])?;
                        let [value, next] = r.branch(
                            same,
                            |mut r| {
                                let i4 = r.op("u64.add", &[i, N(4)])?;
                                let block_left = r.op("u64.sub", &[N(block), written])?;
                                let src_left = r.op("u64.sub", &[n, i])?;
                                let left = r.op("u64.min", &[block_left, src_left])?;
                                let lim = r.op("u64.sub", &[left, N(9)])?;
                                let pa = r.op("u64.add", &[cand, N(4)])?;
                                let node = r.next()?;
                                let [x] = vars(&node.bindings)?;
                                {
                                    let NodeKind::ThetaWhile {
                                        max,
                                        inits,
                                        idx_var,
                                        acc_vars,
                                        body,
                                    } = &node.kind
                                    else {
                                        return None;
                                    };
                                    let [a] = vars(acc_vars)?;
                                    if !lim.matches(max) || !same_args(&[N(0)], inits) {
                                        return None;
                                    }
                                    let k = Var(idx_var);
                                    let mut r = Pat::new(m, *body);
                                    let pb = r.op("u64.add", &[pa, k])?;
                                    let qb = r.op("u64.add", &[i4, k])?;
                                    let eq = r.op("u8.eq", &[indexed(src, pb)?, indexed(src, qb)?])?;
                                    let a1 = r.op("u64.add", &[a, N(1)])?;
                                    let a2 = r.op("select", &[eq, a1, a])?;
                                    r.end(&[eq, a2])?;
                                }
                                let lx = r.op("u64.add", &[x, N(4)])?;
                                let l2 = r.op("u64.shl", &[lx, N(2)])?;
                                let o20 = r.op("u64.shl", &[dist, N(20)])?;
                                let pair = r.op("u64.or", &[o20, l2])?;
                                let i_l = r.op("u64.add", &[i, lx])?;
                                r.end(&[pair, i_l])
                            },
                            |r| r.end(&[N(2), nxt]),
                        )?;
                        r.end(&[value, next])
                    },
                    |r| r.end(&[N(2), nxt]),
                )?;
                r.end(&[item, advance, updated])
            },
            |r| r.end(&[N(2), nxt, t]),
        )?;
        let atb = r.op("u64.eq", &[written, N(0)])?;
        let atn = r.op("u64.eq", &[i, nxt])?;
        let seq = r.op("bool.or", &[atb, atn])?;
        let sb = r.op("select", &[seq, N(1), N(0)])?;
        let record = r.op("u64.or", &[sb, payload])?;
        let record_value = r.op("select", &[free, record, N(0)])?;
        r.end(&[record_value, t2, nxt1])?;
    }
    r.ret(&[t9, ssrc1, sr1])?;
    hash_multiplier
}

fn check_next(m: &Module, f: &FnDecl, block: u64) -> Option<()> {
    let [rec, nmr, sr, sq] = params(f)?;
    let mut r = Pat::new(m, f.body);
    let n = r.len(rec)?;
    let (inner, i, [acc], _, [_, sr1, sq1]) = r.seq([rec, sr, nmr, sq], &[n])?;
    {
        let mut r = inner;
        let n1 = r.op("u64.sub", &[n, N(1)])?;
        let p = r.op("u64.sub", &[n1, i])?;
        let record_value = r.op("u64.or", &[indexed(rec, p)?, N(0)])?;
        let l0 = r.op("u64.shr", &[record_value, N(2)])?;
        let l = r.op("u64.and", &[l0, N(262143)])?;
        let ism = r.op("u64.ne", &[l, N(0)])?;
        let bs0 = r.op("u64.shr", &[p, N(u64::from(block.trailing_zeros()))])?;
        let bs = r.op("u64.shl", &[bs0, N(u64::from(block.trailing_zeros()))])?;
        let bsn = r.op("u64.add", &[bs, N(block)])?;
        let v_be = r.op("u64.min", &[bsn, n])?;
        let p1 = r.op("u64.add", &[p, N(1)])?;
        let last = r.op("u64.eq", &[p1, v_be])?;
        let right = r.op("select", &[last, v_be, acc])?;
        let nm = r.op("select", &[ism, p, right])?;
        r.end(&[nm, nm])?;
    }
    r.ret(&[sr1, sq1])?;
    Some(())
}

fn check_measure(m: &Module, f: &FnDecl, block: u64) -> Option<()> {
    let [rec, nmr, bsz, sr, sq, sk] = params(f)?;
    let mut r = Pat::new(m, f.body);
    let n = r.len(rec)?;
    let node = r.next()?;
    let [sk1] = vars(&node.bindings)?;
    {
        let NodeKind::ParFor {
            out_slice,
            out_state,
            idx_var,
            body,
            ..
        } = &node.kind
        else {
            return None;
        };
        if !bsz.matches(out_slice) || !sk.matches(out_state) {
            return None;
        }
        let j = Var(idx_var);
        let mut r = Pat::new(m, *body);
        let bs = r.op("u64.shl", &[j, N(u64::from(block.trailing_zeros()))])?;
        let node = r.next()?;
        let [t] = vars(&node.bindings)?;
        {
            let NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty,
                start,
                end,
                init,
                idx_var,
                body,
                ..
            } = &node.kind
            else {
                return None;
            };
            if *acc_ty != uint(W64) || !N(0).matches(start) || !N(block).matches(end) || !N(0).matches(init) {
                return None;
            }
            let q = Var(idx_var);
            let mut r = Pat::new(m, *body);
            let i = r.op("u64.add", &[bs, q])?;
            let v_in = r.op("u64.lt", &[i, n])?;
            let [e] = r.branch(
                v_in,
                |mut r| {
                    let record_value = r.op("u64.or", &[indexed(rec, i)?, N(0)])?;
                    let s = r.op("u64.and", &[record_value, N(1)])?;
                    let lt0 = r.op("u64.shr", &[record_value, N(1)])?;
                    let lt = r.op("u64.and", &[lt0, N(1)])?;
                    let l0 = r.op("u64.shr", &[record_value, N(2)])?;
                    let l = r.op("u64.and", &[l0, N(262143)])?;
                    let ism = r.op("u64.ne", &[l, N(0)])?;
                    let iss = r.op("u64.ne", &[s, N(0)])?;
                    let [hdr] = r.branch(
                        iss,
                        |mut r| {
                            let n1 = r.op("u64.sub", &[n, N(1)])?;
                            let ri = r.op("u64.sub", &[n1, i])?;
                            let nm = r.op("u64.or", &[indexed(nmr, ri)?, N(0)])?;
                            let ll = r.op("u64.sub", &[nm, i])?;
                            let big = r.op("u64.ge", &[ll, N(15)])?;
                            let ll15 = r.op("u64.sub", &[ll, N(15)])?;
                            let q255 = r.op("u64.div", &[ll15, N(255)])?;
                            let nx1 = r.op("u64.add", &[q255, N(1)])?;
                            let nx = r.op("select", &[big, nx1, N(0)])?;
                            let h1 = r.op("u64.add", &[nx, N(1)])?;
                            r.end(&[h1])
                        },
                        |r| r.end(&[N(0)]),
                    )?;
                    let l4 = r.op("u64.sub", &[l, N(4)])?;
                    let bigm = r.op("u64.ge", &[l4, N(15)])?;
                    let l19 = r.op("u64.sub", &[l4, N(15)])?;
                    let qm = r.op("u64.div", &[l19, N(255)])?;
                    let mx1 = r.op("u64.add", &[qm, N(1)])?;
                    let mx = r.op("select", &[bigm, mx1, N(0)])?;
                    let mb0 = r.op("u64.add", &[mx, N(2)])?;
                    let mb = r.op("select", &[ism, mb0, N(0)])?;
                    let e0 = r.op("u64.add", &[hdr, lt])?;
                    let e1 = r.op("u64.add", &[e0, mb])?;
                    r.end(&[e1])
                },
                |r| r.end(&[N(0)]),
            )?;
            r.end(&[e])?;
        }
        r.end(&[t])?;
    }
    r.ret(&[sr, sq, sk1])?;
    Some(())
}

fn check_prefix(m: &Module, f: &FnDecl) -> Option<()> {
    let [bsz, starts, sk, sst] = params(f)?;
    let mut r = Pat::new(m, f.body);
    let (inner, _, [acc], v, [tot, sk1, sst1]) = r.seq([bsz, sk, starts, sst], &[N(0)])?;
    {
        let mut r = inner;
        let acc1 = r.op("u64.add", &[acc, v])?;
        r.end(&[acc, acc1])?;
    }
    r.ret(&[tot, sk1, sst1])?;
    Some(())
}

fn check_emitter(m: &Module, f: &FnDecl, block: u64) -> Option<()> {
    let [src, rec, nmr, data, ssrc, sr, sq, sd, world] = params(f)?;
    let mut r = Pat::new(m, f.body);
    let n = r.len(src)?;
    let cap = r.len(data)?;
    let [z, sz] = r.alloc(cap, W8)?;
    let (inner, _, [i, phase, end, v_match, extra], _, [fi, _, _, _, _, sz1, sd1]) =
        r.seq([z, sz, data, sd], &[N(0), N(0), N(0), N(0), N(0)])?;
    {
        let mut r = inner;
        let live = r.op("u64.lt", &[i, n])?;
        let [byte, pos1, phase1, end1, match1, extra1] = r.branch(
            live,
            |mut r| {
                let literal = r.op("u64.eq", &[phase, N(1)])?;
                let [v, ni, np, ne, nm, nx] = r.branch(
                    literal,
                    |mut r| {
                        let b = r.cast(W64, indexed(src, i)?)?;
                        let i1 = r.op("u64.add", &[i, N(1)])?;
                        let more = r.op("u64.lt", &[i1, end])?;
                        let has = r.op("u64.ne", &[v_match, N(0)])?;
                        let after = r.op("select", &[has, N(2), N(0)])?;
                        let next = r.op("select", &[more, N(1), after])?;
                        r.end(&[b, i1, next, end, v_match, extra])
                    },
                    |mut r| {
                        let token = r.op("u64.eq", &[phase, N(0)])?;
                        let [b, pos, next, stop, record, ext] = r.branch(
                            token,
                            |mut r| {
                                let n1 = r.op("u64.sub", &[n, N(1)])?;
                                let ri = r.op("u64.sub", &[n1, i])?;
                                let at = r.op("u64.or", &[indexed(nmr, ri)?, N(0)])?;
                                let len = r.op("u64.sub", &[at, i])?;
                                let bs = r.op("u64.shr", &[i, N(u64::from(block.trailing_zeros()))])?;
                                let bs1 = r.op("u64.add", &[bs, N(1)])?;
                                let v_be = r.op("u64.shl", &[bs1, N(u64::from(block.trailing_zeros()))])?;
                                let limit = r.op("u64.min", &[v_be, n])?;
                                let has = r.op("u64.lt", &[at, limit])?;
                                let [value, low] = r.branch(
                                    has,
                                    |mut r| {
                                        let record_value = r.op("u64.or", &[indexed(rec, at)?, N(0)])?;
                                        let l0 = r.op("u64.shr", &[record_value, N(2)])?;
                                        let l = r.op("u64.and", &[l0, N(262143)])?;
                                        let l4 = r.op("u64.sub", &[l, N(4)])?;
                                        let lo = r.op("u64.min", &[l4, N(15)])?;
                                        r.end(&[record_value, lo])
                                    },
                                    |r| r.end(&[N(0), N(0)]),
                                )?;
                                let hi = r.op("u64.min", &[len, N(15)])?;
                                let high = r.op("u64.shl", &[hi, N(4)])?;
                                let head = r.op("u64.or", &[high, low])?;
                                let big = r.op("u64.ge", &[len, N(15)])?;
                                let empty = r.op("u64.eq", &[len, N(0)])?;
                                let short = r.op("select", &[empty, N(2), N(1)])?;
                                let p = r.op("select", &[big, N(4), short])?;
                                let left = r.op("u64.sub", &[len, N(15)])?;
                                r.end(&[head, i, p, at, value, left])
                            },
                            |mut r| {
                                let l0 = r.op("u64.shr", &[v_match, N(2)])?;
                                let l = r.op("u64.and", &[l0, N(262143)])?;
                                let done = r.op("u64.add", &[i, l])?;
                                let offset = r.op("u64.lt", &[phase, N(4)])?;
                                let [out, p, x] = r.branch(
                                    offset,
                                    |mut r| {
                                        let lo = r.op("u64.eq", &[phase, N(2)])?;
                                        let shift = r.op("select", &[lo, N(20), N(28)])?;
                                        let off = r.op("u64.shr", &[v_match, shift])?;
                                        let long = r.op("u64.ge", &[l, N(19)])?;
                                        let after = r.op("select", &[long, N(5), N(0)])?;
                                        let state = r.op("select", &[lo, N(3), after])?;
                                        let left = r.op("u64.sub", &[l, N(19)])?;
                                        r.end(&[off, state, left])
                                    },
                                    |mut r| {
                                        let byte = r.op("u64.min", &[extra, N(255)])?;
                                        let more = r.op("u64.ge", &[extra, N(255)])?;
                                        let lit = r.op("u64.eq", &[phase, N(4)])?;
                                        let after = r.op("select", &[lit, N(1), N(0)])?;
                                        let state = r.op("select", &[more, phase, after])?;
                                        let left = r.op("u64.sub", &[extra, N(255)])?;
                                        r.end(&[byte, state, left])
                                    },
                                )?;
                                let last = r.op("u64.eq", &[p, N(0)])?;
                                let ip = r.op("select", &[last, done, i])?;
                                r.end(&[out, ip, p, end, v_match, x])
                            },
                        )?;
                        r.end(&[b, pos, next, stop, record, ext])
                    },
                )?;
                let encoded = r.cast(W8, v)?;
                r.end(&[encoded, ni, np, ne, nm, nx])
            },
            |r| r.end(&[Byte(0), i, phase, end, v_match, extra]),
        )?;
        r.end(&[byte, pos1, phase1, end1, match1, extra1])?;
    }
    let esc = r.next()?;
    let NodeKind::RegionEscape { state, world_state, .. } = &esc.kind else {
        return None;
    };
    if !sz1.matches(state) || !world.matches(world_state) {
        return None;
    }
    let [w1] = vars(&esc.bindings)?;
    r.ret(&[fi, ssrc, sr, sq, sd1, w1])?;
    Some(())
}
// Los resultados de gamma solo entran en el ámbito después de las
// ramas. Una rama sí puede usar el mismo nombre que uno de los resultados.
fn unshadowed(m: &Module, id: RegionId, outer: &HashSet<String>) -> bool {
    let mut scope = outer.clone();
    for &nid in &m.region(id).nodes {
        let node = m.node(nid);
        let mut inner = scope.clone();
        if !facts::node_binders(&node.kind).into_iter().all(|v| inner.insert(v))
            || !facts::child_regions(&node.kind)
                .into_iter()
                .all(|rid| unshadowed(m, rid, &inner))
            || !node.bindings.iter().all(|v| scope.insert(v.clone()))
        {
            return false;
        }
    }
    true
}
impl Em<'_> {
    pub(super) fn stream_spans(&mut self, b: &mut Body) -> LResult<()> {
        let Some(s) = pipeline(self.module, self.func) else {
            return Ok(());
        };
        let mut io = Vec::new();
        for (name, _) in &self.func.params[..3] {
            let Some(V::Slice(v)) = b.vals.get(name) else {
                return Ok(());
            };
            let Mem::Scalar(p) = &v.mem else { return Ok(()) };
            io.push((p.clone(), v.len.clone()));
        }
        let [(src, n), (offsets, count), (dst, cap)] = &io[..] else {
            unreachable!()
        };
        self.note(self.func.span, Strategy::StreamSpans);
        let worker = format!("osir.{}.stream", self.fname);
        let code = self.span_worker(&s, &worker);
        self.extra.push_str(&code);
        self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.declare_inline_copy();
        self.decl(SPAN.into());
        // Cada coincidencia consume al menos cuatro bytes y paga su cabecera
        // y distancia. Los literales necesitan una extensión cada 255 bytes.
        // La última secuencia añade como máximo dos bytes más el cociente.
        let mask = s.block - 1;
        let shift = s.block.trailing_zeros();
        let stride = s.block + s.block / 255 + 16;
        let words = s.entries;
        let threads = self.plan.cpu_threads;
        emit(
            b,
            format!(
                r#"%span.last = sub i64 {n}, 1
  %span.range = icmp ult i64 %span.last, 4294967295
  %span.round = add i64 {n}, {mask}
  %span.blocks = lshr i64 %span.round, {shift}
  %span.shape = icmp eq i64 %span.blocks, {count}
  %span.headers = shl i64 {count}, 4
  %span.ext = udiv i64 {n}, 255
  %span.bytes = add i64 {n}, %span.ext
  %span.bound = add i64 %span.bytes, %span.headers
  %span.space = icmp uge i64 {cap}, %span.bound
  %span.valid = and i1 %span.range, %span.shape
  %span.fuse = and i1 %span.valid, %span.space
  br i1 %span.fuse, label %span.fast, label %span.phases
span.fast:
  %span.single = icmp eq i64 {count}, 1
  br i1 %span.single, label %span.direct, label %span.many"#
            ),
        );
        // Con un bloque el destino ya es conocido y la guarda de capacidad
        // cubre toda la producción. Solo hace falta la tabla a cero.
        block(b, "span.direct");
        let table = self.alloc_buffer(b, &words.to_string(), false, false, 8);
        let (_, heap) = self.last_alloc.pop().expect("alloc_buffer records one allocation");
        emit(b, format!("store i64 0, ptr {offsets}"));
        emit(
            b,
            format!(
                "%span.direct.size = call i64 @{worker}(ptr {src}, i64 {n}, ptr {table}, i64 {words}, ptr {dst}, i64 {cap})"
            ),
        );
        if heap {
            self.free_buffer(b, &table);
        }
        let direct = b.cur.clone();
        emit(b, "br label %span.finish");
        block(b, "span.many");
        let pack = self.pack_call(format!(
            "ptr {src}, i64 {n}, ptr {offsets}, i64 {count}, ptr {dst}, i64 {cap}, i64 {count}, i64 {}, i64 {words}, i64 8, i64 {stride}, i64 {threads}, ptr @{worker}", s.block
        ), true);
        emit(
            b,
            format!(
                r#"%span.packed = {pack}
  br label %span.finish
span.finish:
  %span.size = phi i64 [%span.direct.size, %{direct}], [%span.packed, %span.many]
  %span.tail = getelementptr i8, ptr {dst}, i64 %span.size
  %span.rest = sub i64 {cap}, %span.size
  call void @llvm.memset.p0.i64(ptr %span.tail, i8 0, i64 %span.rest, i1 false)
  ret i64 %span.size"#
            ),
        );
        block(b, "span.phases");
        Ok(())
    }

    fn span_worker(&mut self, s: &Stream, name: &str) -> String {
        let mut b = Body {
            depth: 1,
            ..Default::default()
        };
        block(&mut b, "entry");
        // En las últimas once posiciones la guarda del productor es falsa:
        // no hay consultas ni actualizaciones de tabla. Un bloque corto solo
        // necesita el tramo final.
        emit(&mut b, "%stop = sub i64 %length, 11");
        emit(&mut b, "%enough = icmp uge i64 %length, 12");
        emit(&mut b, "br i1 %enough, label %scan, label %tail");
        block(&mut b, "scan");
        emit(
            &mut b,
            r#"%index = phi i64 [0, %entry], [%inc, %step]
  %until = phi i64 [0, %entry], [%advance, %step]
  %cursor = phi i64 [0, %entry], [%pos, %step]"#,
        );
        // El índice de la última consulta es length-12. Para cada celda
        // guardamos los cuatro bytes y la posición local + 1. Cero sigue
        // siendo el centinela, incluso cuando la palabra también es cero.
        let shift = 32 - s.entries.trailing_zeros();
        let multiplier = s.multiplier;
        emit(
            &mut b,
            r#"%at = getelementptr inbounds i8, ptr %input, i64 %index
  %raw = load i32, ptr %at, align 1"#,
        );
        if cfg!(target_endian = "little") {
            emit(&mut b, "%word = zext i32 %raw to i64");
        } else {
            self.decl("declare i32 @llvm.bswap.i32(i32)".into());
            emit(&mut b, "%le = call i32 @llvm.bswap.i32(i32 %raw)");
            emit(&mut b, "%word = zext i32 %le to i64");
        }
        // El desplazamiento del producto u32 acota el índice a entries-1.
        // Actualizar incluso las posiciones cubiertas por el tramo anterior.
        emit(
            &mut b,
            format!(
                r#"%key = trunc i64 %word to i32
  %hash = mul i32 %key, {multiplier}
  %slot = lshr i32 %hash, {shift}
  %h = zext i32 %slot to i64
  %cell = getelementptr inbounds i64, ptr %table, i64 %h
  %old = load i64, ptr %cell
  %high = shl i64 %word, 32
  %inc = add nuw i64 %index, 1
  %entry.value = or i64 %high, %inc
  store i64 %entry.value, ptr %cell
  %previous = lshr i64 %old, 32
  %same = icmp eq i64 %previous, %word
  %valid = icmp ne i64 %old, 0
  %free = icmp uge i64 %index, %until
  %candidate = and i1 %valid, %same
  %hit = and i1 %candidate, %free
  br i1 %hit, label %extend, label %step"#
            ),
        );
        block(&mut b, "extend");
        // Una celda no vacía apunta a una posición estrictamente anterior.
        // Ambas ventanas tienen al menos ocho bytes después de la palabra.
        // Podemos comparar hasta el fin del bloque y recortar cinco bytes
        // al calcular la longitud máxima representable por el productor.
        emit(
            &mut b,
            r#"%prior = and i64 %old, 4294967295
  %dist = sub nuw i64 %inc, %prior
  %left = add nuw i64 %prior, 3
  %right = add nuw i64 %index, 4
  %available = sub nuw i64 %length, %right"#,
        );
        let prefix = self.byte_prefix(
            &mut b,
            "%available",
            byte_prefix::Prefix::Windows {
                x_ptr: "%input".into(),
                y_ptr: "%input".into(),
                left: "%left".into(),
                right: "%right".into(),
            },
        );
        let V::S(matched, _) = &prefix[0] else { unreachable!() };
        let pred = b.cur.clone();
        emit(
            &mut b,
            format!(
                r#"%limit = sub nuw i64 %available, 5
  %extra = call i64 @llvm.umin.i64(i64 {matched}, i64 %limit)
  %run = add nuw i64 %extra, 4
  %end = add nuw i64 %index, %run
  %written = call i64 @osir.span.write(ptr %input, ptr %output, i64 %cursor, i64 %until, i64 %index, i64 %run, i64 %dist)
  br label %step
step:
  %advance = phi i64 [%until, %scan], [%end, %{pred}]
  %pos = phi i64 [%cursor, %scan], [%written, %{pred}]
  %more = icmp ult i64 %inc, %stop
  br i1 %more, label %scan, label %tail
tail:
  %base = phi i64 [0, %entry], [%advance, %step]
  %offset = phi i64 [0, %entry], [%pos, %step]
  %size = call i64 @osir.span.write(ptr %input, ptr %output, i64 %offset, i64 %base, i64 %length, i64 0, i64 0)
  ret i64 %size"#
            ),
        );
        finish_body(
            &b,
            &format!(
                "define internal i64 @{name}(ptr noalias %input, i64 %length, ptr noalias %table, i64 %words, ptr noalias %output, i64 %capacity)"
            ),
        )
    }
}

// Escritura directa del tramo ya delimitado. Las extensiones son una
// serie de 255 y un resto, incluso cuando ese resto es cero.
const SPAN: &str = r#"
define internal i64 @osir.span.write(ptr %src, ptr %dst, i64 %pos, i64 %from, i64 %to, i64 %run, i64 %distance) alwaysinline {
entry:
  %len = sub i64 %to, %from
  %hi = call i64 @llvm.umin.i64(i64 %len, i64 15)
  %upper = shl i64 %hi, 4
  %last = icmp eq i64 %run, 0
  %minus = sub i64 %run, 4
  %code = select i1 %last, i64 0, i64 %minus
  %lo = call i64 @llvm.umin.i64(i64 %code, i64 15)
  %token = or i64 %upper, %lo
  %byte = trunc i64 %token to i8
  %head = getelementptr i8, ptr %dst, i64 %pos
  store i8 %byte, ptr %head
  %after = add i64 %pos, 1
  %big = icmp uge i64 %len, 15
  br i1 %big, label %lit.ext, label %copy
lit.ext:
  %lit.n = sub i64 %len, 15
  %lit.q = udiv i64 %lit.n, 255
  %lit.r = urem i64 %lit.n, 255
  %lit.byte = trunc i64 %lit.r to i8
  %lit.ptr = getelementptr i8, ptr %dst, i64 %after
  %lit.has255 = icmp ne i64 %lit.q, 0
  br i1 %lit.has255, label %lit.fill, label %lit.tail
lit.fill:
  %lit.fi = phi i64 [ 0, %lit.ext ], [ %lit.fn, %lit.fill ]
  %lit.fp = getelementptr i8, ptr %lit.ptr, i64 %lit.fi
  store i8 -1, ptr %lit.fp
  %lit.fn = add nuw i64 %lit.fi, 1
  %lit.fmore = icmp ult i64 %lit.fn, %lit.q
  br i1 %lit.fmore, label %lit.fill, label %lit.tail
lit.tail:
  %lit.end = getelementptr i8, ptr %lit.ptr, i64 %lit.q
  store i8 %lit.byte, ptr %lit.end
  %lit.base = add i64 %after, %lit.q
  %lit.next = add i64 %lit.base, 1
  br label %copy
copy:
  %start = phi i64 [%after, %entry], [%lit.next, %lit.tail]
  %a = getelementptr i8, ptr %src, i64 %from
  %b = getelementptr i8, ptr %dst, i64 %start
  call void @osir.copy.inline(ptr %b, ptr %a, i64 %len)
  %end = add i64 %start, %len
  br i1 %last, label %done, label %offset
offset:
  %first = getelementptr i8, ptr %dst, i64 %end
  %second = getelementptr i8, ptr %first, i64 1
  %low = trunc i64 %distance to i8
  %shifted = lshr i64 %distance, 8
  %high = trunc i64 %shifted to i8
  store i8 %low, ptr %first
  store i8 %high, ptr %second
  %next = add i64 %end, 2
  %long = icmp uge i64 %code, 15
  br i1 %long, label %match.ext, label %done
match.ext:
  %match.n = sub i64 %code, 15
  %match.q = udiv i64 %match.n, 255
  %match.r = urem i64 %match.n, 255
  %match.byte = trunc i64 %match.r to i8
  %match.ptr = getelementptr i8, ptr %dst, i64 %next
  %match.has255 = icmp ne i64 %match.q, 0
  br i1 %match.has255, label %match.fill, label %match.tail
match.fill:
  %match.fi = phi i64 [ 0, %match.ext ], [ %match.fn, %match.fill ]
  %match.fp = getelementptr i8, ptr %match.ptr, i64 %match.fi
  store i8 -1, ptr %match.fp
  %match.fn = add nuw i64 %match.fi, 1
  %match.fmore = icmp ult i64 %match.fn, %match.q
  br i1 %match.fmore, label %match.fill, label %match.tail
match.tail:
  %match.end = getelementptr i8, ptr %match.ptr, i64 %match.q
  store i8 %match.byte, ptr %match.end
  %match.base = add i64 %next, %match.q
  %match.next = add i64 %match.base, 1
  br label %done
done:
  %result = phi i64 [%end, %copy], [%next, %offset], [%match.next, %match.tail]
  ret i64 %result
}
"#;
