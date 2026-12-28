//! Expresiones de un elemento: cómo se calcula un valor de un tensor a partir de su índice.
//!
//! Una operación de ONNX se escribe una vez, como una cuenta con [`Ex`]. De ahí salen las dos
//! cosas que hacen falta: el texto OSIR (`emite.rs`) y, si todo es constante, el resultado al
//! importar. Las expresiones se guardan sin repetir, así que lo común se calcula una vez, y los
//! índices se simplifican como sumas de `coeficiente · término`.

use crate::half;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops;
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ty {
    Bool,
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl Ty {
    pub fn flotante(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }
    pub fn signo(self) -> bool {
        matches!(self, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
    }
    pub fn bits(self) -> u32 {
        match self {
            Ty::Bool => 1,
            Ty::I8 | Ty::U8 => 8,
            Ty::F16 | Ty::I16 | Ty::U16 => 16,
            Ty::F32 | Ty::I32 | Ty::U32 => 32,
            _ => 64,
        }
    }
    pub fn corto(self) -> &'static str {
        match self {
            Ty::Bool => "bool",
            Ty::F16 => "f16",
            Ty::F32 => "f32",
            Ty::F64 => "f64",
            Ty::I8 => "i8",
            Ty::I16 => "i16",
            Ty::I32 => "i32",
            Ty::I64 => "i64",
            Ty::U8 => "u8",
            Ty::U16 => "u16",
            Ty::U32 => "u32",
            Ty::U64 => "u64",
        }
    }
    /// El entero sin signo del mismo ancho.
    pub fn uint(self) -> Ty {
        match self.bits() {
            8 => Ty::U8,
            16 => Ty::U16,
            32 => Ty::U32,
            _ => Ty::U64,
        }
    }
    fn min_i(self) -> i128 {
        if self.signo() { -(1i128 << (self.bits() - 1)) } else { 0 }
    }
    fn max_i(self) -> i128 {
        if self.signo() { (1i128 << (self.bits() - 1)) - 1 } else { (1i128 << self.bits()) - 1 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Un {
    Neg,
    Abs,
    Not,
    Sqrt,
    Floor,
    Ceil,
    Exp,
    Log,
    EsNan,
    EsInf,
    Popcount,
    Clz,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
    Pow,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Una expresión: su número en el almacén del hilo.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Ex(pub u32);

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum N {
    Cte(Ty, u64),
    Var(Ty, u32),
    Un(Un, Ex),
    Bin(Bin, Ex, Ex),
    Fma(Ex, Ex, Ex),
    Cmp(Cmp, Ex, Ex),
    Sel(Ex, Ex, Ex),
    /// Conversión; `true` satura en vez de atrapar o envolver.
    Cast(Ty, bool, Ex),
    ABits(Ex),
    DeBits(Ty, Ex),
    /// Suma de `término · coeficiente` más una constante, en `u64`.
    Lin(Rc<Vec<(Ex, i64)>>, i64),
    /// Elemento de un trozo de memoria.
    Lee(u32, Ex),
    /// Reducción `op` de `cuerpo` con la variable de `0` a `n`.
    Fold(Bin, u32, u64, Ex, Ex),
}

/// Memoria que se puede leer: un parámetro, un temporal o una constante.
#[derive(Clone)]
pub struct Trozo {
    pub ty: Ty,
    pub n: u64,
    pub cte: Option<Rc<Vec<u64>>>,
}

#[derive(Default)]
struct Almacen {
    nodos: Vec<N>,
    tipos: Vec<Ty>,
    libres: Vec<Rc<Vec<u32>>>,
    de: HashMap<N, Ex>,
    /// Tipo de cada variable y cuántos valores toma, desde cero.
    vars: Vec<(Ty, u64)>,
    trozos: Vec<Trozo>,
    nada: Rc<Vec<u32>>,
    /// Variables de los `fold`, por tamaño y por cuántos hay alrededor: así dos iguales son el
    /// mismo nodo y se calculan una vez.
    de_fold: HashMap<(u64, usize), Ex>,
    hondo: usize,
}

thread_local! {
    static A: RefCell<Almacen> = RefCell::default();
}

/// Vacía el almacén: cada importación empieza de cero.
pub fn empieza() {
    A.with(|a| *a.borrow_mut() = Almacen::default());
}

pub fn trozo(t: Trozo) -> u32 {
    A.with(|a| {
        let v = &mut a.borrow_mut().trozos;
        v.push(t);
        v.len() as u32 - 1
    })
}

pub fn mira_trozo(i: u32) -> Trozo {
    A.with(|a| a.borrow().trozos[i as usize].clone())
}

/// Variable nueva que va de `0` a `n - 1`.
pub fn var(ty: Ty, n: u64) -> Ex {
    let i = A.with(|a| {
        let v = &mut a.borrow_mut().vars;
        v.push((ty, n));
        v.len() as u32 - 1
    });
    guarda(N::Var(ty, i), ty)
}

pub fn num_var(e: Ex) -> u32 {
    match e.n() {
        N::Var(_, i) => i,
        n => unreachable!("no es una variable: {n:?}"),
    }
}

fn guarda(n: N, ty: Ty) -> Ex {
    A.with(|a| {
        let a = &mut *a.borrow_mut();
        if let Some(&e) = a.de.get(&n) {
            return e;
        }
        let mut l: Vec<u32> = Vec::new();
        let mut unos = 0;
        let mut igual = a.nada.clone();
        for h in hijos(&n) {
            let v = &a.libres[h.0 as usize];
            if !v.is_empty() {
                unos += 1;
                igual = v.clone();
                l.extend(v.iter());
            }
        }
        let libres = match n {
            N::Var(_, i) => Rc::new(vec![i]),
            N::Fold(_, v, ..) => {
                l.sort_unstable();
                l.dedup();
                l.retain(|&x| x != v);
                Rc::new(l)
            }
            _ if unos < 2 => igual,
            _ => {
                l.sort_unstable();
                l.dedup();
                if *igual == l { igual } else { Rc::new(l) }
            }
        };
        let e = Ex(a.nodos.len() as u32);
        a.nodos.push(n.clone());
        a.tipos.push(ty);
        a.libres.push(libres);
        a.de.insert(n, e);
        e
    })
}

pub fn hijos(n: &N) -> Vec<Ex> {
    match n {
        N::Cte(..) | N::Var(..) => vec![],
        N::Un(_, a) | N::Cast(_, _, a) | N::ABits(a) | N::DeBits(_, a) | N::Lee(_, a) => vec![*a],
        N::Bin(_, a, b) | N::Cmp(_, a, b) | N::Fold(_, _, _, a, b) => vec![*a, *b],
        N::Fma(a, b, c) | N::Sel(a, b, c) => vec![*a, *b, *c],
        N::Lin(t, _) => t.iter().map(|x| x.0).collect(),
    }
}

fn redondo(x: f64) -> f64 {
    x
}

pub fn a_f64(ty: Ty, b: u64) -> f64 {
    match ty {
        Ty::F16 => half::f16_to_f64(b as u16),
        Ty::F32 => f64::from(f32::from_bits(b as u32)),
        Ty::F64 => f64::from_bits(b),
        _ => a_i128(ty, b) as f64,
    }
}

pub fn a_i128(ty: Ty, b: u64) -> i128 {
    if ty.signo() {
        let d = 64 - ty.bits();
        i128::from(((b << d) as i64) >> d)
    } else {
        i128::from(b)
    }
}

pub fn de_i128(ty: Ty, x: i128) -> u64 {
    let b = ty.bits();
    x as u64 & if b == 64 { u64::MAX } else { (1 << b) - 1 }
}

/// Bits de `x` en `ty`: en los flotantes, redondeado una vez; en los enteros, envuelto.
pub fn de_f64(ty: Ty, x: f64) -> u64 {
    match ty {
        Ty::F16 => u64::from(half::f16_from_f64(x)),
        Ty::F32 => u64::from((x as f32).to_bits()),
        Ty::F64 => redondo(x).to_bits(),
        Ty::Bool => u64::from(x != 0.0),
        _ => de_i128(ty, x as i128),
    }
}

fn pliega_un(o: Un, ty: Ty, a: u64) -> u64 {
    if ty.flotante() {
        let x = a_f64(ty, a);
        let r = match o {
            Un::Neg => -x,
            Un::Abs => x.abs(),
            Un::Sqrt if ty == Ty::F32 => f64::from((x as f32).sqrt()),
            Un::Sqrt => x.sqrt(),
            Un::Floor => x.floor(),
            Un::Ceil => x.ceil(),
            Un::Exp if ty == Ty::F32 => f64::from((x as f32).exp()),
            Un::Exp => x.exp(),
            Un::Log if ty == Ty::F32 => f64::from((x as f32).ln()),
            Un::Log => x.ln(),
            Un::EsNan => return u64::from(x.is_nan()),
            Un::EsInf => return u64::from(x.is_infinite()),
            Un::Not | Un::Popcount | Un::Clz => unreachable!(),
        };
        return de_f64(ty, r);
    }
    let x = a_i128(ty, a);
    de_i128(
        ty,
        match o {
            Un::Neg => -x,
            Un::Abs => x.abs(),
            Un::Not => !x,
            Un::Popcount => i128::from(a.count_ones()),
            Un::Clz => i128::from(a.leading_zeros() - (64 - ty.bits())),
            _ => unreachable!(),
        },
    )
}

fn pliega_bin(o: Bin, ty: Ty, a: u64, b: u64) -> Option<u64> {
    if ty == Ty::F32 {
        let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
        let r = match o {
            Bin::Add => x + y,
            Bin::Sub => x - y,
            Bin::Mul => x * y,
            Bin::Div => x / y,
            Bin::Rem => x % y,
            Bin::Min => x.min(y),
            Bin::Max => x.max(y),
            Bin::Pow => x.powf(y),
            _ => unreachable!(),
        };
        return Some(u64::from(r.to_bits()));
    }
    if ty.flotante() {
        let (x, y) = (a_f64(ty, a), a_f64(ty, b));
        let r = match o {
            Bin::Add => x + y,
            Bin::Sub => x - y,
            Bin::Mul => x * y,
            Bin::Div => x / y,
            Bin::Rem => x % y,
            Bin::Min => x.min(y),
            Bin::Max => x.max(y),
            Bin::Pow => x.powf(y),
            _ => unreachable!(),
        };
        return Some(de_f64(ty, r));
    }
    let (x, y) = (a_i128(ty, a), a_i128(ty, b));
    let d = (b % u64::from(ty.bits())) as u32;
    Some(de_i128(
        ty,
        match o {
            Bin::Add => x + y,
            Bin::Sub => x - y,
            Bin::Mul => x.wrapping_mul(y),
            // Estas atrapan al ejecutar: no se pliegan.
            Bin::Div | Bin::Rem if y == 0 || (ty.signo() && y == -1 && x == ty.min_i()) => return None,
            Bin::Div => x / y,
            Bin::Rem => x % y,
            Bin::Min => x.min(y),
            Bin::Max => x.max(y),
            Bin::And => x & y,
            Bin::Or => x | y,
            Bin::Xor => x ^ y,
            Bin::Shl => x << d,
            Bin::Shr => x >> d,
            Bin::Pow => unreachable!(),
        },
    ))
}

fn pliega_cmp(o: Cmp, ty: Ty, a: u64, b: u64) -> bool {
    use std::cmp::Ordering::*;
    let c = if ty.flotante() { a_f64(ty, a).partial_cmp(&a_f64(ty, b)) } else { Some(a_i128(ty, a).cmp(&a_i128(ty, b))) };
    match o {
        Cmp::Eq => c == Some(Equal),
        Cmp::Ne => c != Some(Equal),
        Cmp::Lt => c == Some(Less),
        Cmp::Le => matches!(c, Some(Less | Equal)),
        Cmp::Gt => c == Some(Greater),
        Cmp::Ge => matches!(c, Some(Greater | Equal)),
    }
}

fn pliega_cast(de: Ty, a: Ty, sat: bool, x: u64) -> Option<u64> {
    Some(match (de.flotante(), a.flotante()) {
        (true, true) => de_f64(a, a_f64(de, x)),
        (false, true) => match a {
            Ty::F32 => u64::from((a_i128(de, x) as f32).to_bits()),
            Ty::F64 => (a_i128(de, x) as f64).to_bits(),
            _ => u64::from(half::f16_from_int(a_i128(de, x) < 0, a_i128(de, x).unsigned_abs())),
        },
        (true, false) => {
            let v = a_f64(de, x).trunc();
            if v.is_nan() {
                return sat.then_some(0);
            }
            let r = (v as i128).clamp(a.min_i(), a.max_i());
            if !sat && r as f64 != v {
                return None;
            }
            de_i128(a, r)
        }
        (false, false) => {
            let v = a_i128(de, x);
            de_i128(a, if sat { v.clamp(a.min_i(), a.max_i()) } else { v })
        }
    })
}

/// Constante de tipo `ty`.
pub fn k(ty: Ty, x: f64) -> Ex {
    cte(ty, de_f64(ty, x))
}

pub fn ki(ty: Ty, x: i128) -> Ex {
    if ty.flotante() { k(ty, x as f64) } else { cte(ty, de_i128(ty, x)) }
}

pub fn cte(ty: Ty, bits: u64) -> Ex {
    guarda(N::Cte(ty, bits), ty)
}

pub fn u(x: u64) -> Ex {
    cte(Ty::U64, x)
}

pub fn si() -> Ex {
    cte(Ty::Bool, 1)
}

pub fn no() -> Ex {
    cte(Ty::Bool, 0)
}

/// `Σ término · coeficiente + c`, reducida.
pub fn lin(ts: impl IntoIterator<Item = (Ex, i64)>, c: i64) -> Ex {
    let mut c = c;
    let mut v: Vec<(Ex, i64)> = Vec::new();
    for (e, q) in ts {
        debug_assert_eq!(e.ty(), Ty::U64);
        match e.n() {
            N::Cte(_, x) => c = c.wrapping_add((x as i64).wrapping_mul(q)),
            N::Lin(t, d) => {
                v.extend(t.iter().map(|&(e, p)| (e, p.wrapping_mul(q))));
                c = c.wrapping_add(d.wrapping_mul(q));
            }
            _ => v.push((e, q)),
        }
    }
    loop {
        v.sort_unstable();
        let mut w: Vec<(Ex, i64)> = Vec::new();
        for (e, q) in v {
            match w.last_mut() {
                Some(u) if u.0 == e => u.1 = u.1.wrapping_add(q),
                _ => w.push((e, q)),
            }
        }
        w.retain(|x| x.1 != 0);
        v = w;
        // `(x / k) · (q·k) + (x % k) · q` es `x · q`: así un índice partido en coordenadas vuelve
        // a ser el índice.
        let mut une = None;
        for (i, &(e, q)) in v.iter().enumerate() {
            if let N::Bin(Bin::Rem, x, m) = e.n()
                && let Some(m) = m.cte()
            {
                let d = x.partido(m as u64).0;
                let quiere = q.wrapping_mul(m as i64);
                // El cociente puede ser a su vez una suma: tienen que estar todos sus términos.
                let (ts, c0) = d.terminos();
                if ts.iter().all(|&(t, p)| v.iter().any(|&(f, g)| f == t && g == p.wrapping_mul(quiere))) && !ts.is_empty() {
                    une = Some((i, ts, c0, x, q, quiere));
                    break;
                }
            }
        }
        let Some((i, ts, c0, x, q, quiere)) = une else {
            // `((x / k) % l) · (q·k) + (x % k) · q` es `(x % (k·l)) · q`.
            let mut une = None;
            for (i, &(e, q)) in v.iter().enumerate() {
                if let N::Bin(Bin::Rem, x, m) = e.n()
                    && let Some(m) = m.cte()
                {
                    let (d, quiere) = (x.partido(m as u64).0, q.wrapping_mul(m as i64));
                    let j = v.iter().position(|&(f, g)| g == quiere && matches!(f.n(), N::Bin(Bin::Rem, y, _) if y == d));
                    if let Some(j) = j
                        && let N::Bin(_, _, l) = v[j].0.n()
                        && let Some(k) = l.cte().and_then(|l| (l as u64).checked_mul(m as u64))
                    {
                        une = Some((i, j, x, k, q));
                        break;
                    }
                }
            }
            let Some((i, j, x, k, q)) = une else { break };
            v.remove(i.max(j));
            v.remove(i.min(j));
            let (t, c1) = x.bin(Bin::Rem, u(k)).terminos();
            v.extend(t.iter().map(|&(t, p)| (t, p.wrapping_mul(q))));
            c = c.wrapping_add(c1.wrapping_mul(q));
            continue;
        };
        v.remove(i);
        v.retain(|&(f, _)| !ts.iter().any(|t| t.0 == f));
        c = c.wrapping_sub(c0.wrapping_mul(quiere));
        let (tx, cx) = x.terminos();
        v.extend(tx.iter().map(|&(t, p)| (t, p.wrapping_mul(q))));
        c = c.wrapping_add(cx.wrapping_mul(q));
    }
    match (v.len(), c) {
        (0, _) => u(c as u64),
        (1, 0) if v[0].1 == 1 => v[0].0,
        _ => guarda(N::Lin(Rc::new(v), c), Ty::U64),
    }
}

impl Ex {
    pub fn n(self) -> N {
        A.with(|a| a.borrow().nodos[self.0 as usize].clone())
    }
    pub fn ty(self) -> Ty {
        A.with(|a| a.borrow().tipos[self.0 as usize])
    }
    pub fn libres(self) -> Rc<Vec<u32>> {
        A.with(|a| a.borrow().libres[self.0 as usize].clone())
    }
    pub fn cte(self) -> Option<i128> {
        match self.n() {
            N::Cte(t, x) if !t.flotante() => Some(a_i128(t, x)),
            _ => None,
        }
    }
    pub fn bits_cte(self) -> Option<u64> {
        match self.n() {
            N::Cte(_, x) => Some(x),
            _ => None,
        }
    }
    /// Constante del mismo tipo.
    pub fn k(self, x: f64) -> Ex {
        k(self.ty(), x)
    }

    fn terminos(self) -> (Vec<(Ex, i64)>, i64) {
        match self.n() {
            N::Lin(t, c) => (t.to_vec(), c),
            N::Cte(_, c) => (vec![], c as i64),
            _ => (vec![(self, 1)], 0),
        }
    }

    /// Entre qué valores está un entero, si se sabe algo más que su tipo.
    pub fn rango(self) -> (i128, i128) {
        let t = self.ty();
        let todo = (t.min_i(), t.max_i());
        let r = match self.n() {
            N::Cte(t, x) => (a_i128(t, x), a_i128(t, x)),
            // Con cero valores declarados no se sabe nada de ella.
            N::Var(_, i) => match A.with(|a| a.borrow().vars[i as usize].1) {
                0 => todo,
                n => (0, i128::from(n) - 1),
            },
            N::Lin(ts, c) => ts.iter().fold((i128::from(c), i128::from(c)), |(a, b), &(e, q)| {
                let (x, y) = e.rango();
                let (x, y) = (x * i128::from(q), y * i128::from(q));
                (a + x.min(y), b + x.max(y))
            }),
            N::Bin(o, a, b) => {
                let ((a0, a1), (b0, b1)) = (a.rango(), b.rango());
                match o {
                    Bin::Min => (a0.min(b0), a1.min(b1)),
                    Bin::Max => (a0.max(b0), a1.max(b1)),
                    Bin::Div if a0 >= 0 && b0 > 0 => (a0 / b1, a1 / b0),
                    Bin::Rem if a0 >= 0 && b0 > 0 => (0, a1.min(b1 - 1)),
                    Bin::Add => (a0 + b0, a1 + b1),
                    Bin::Sub => (a0 - b1, a1 - b0),
                    Bin::And if a0 >= 0 && b0 >= 0 => (0, a1.min(b1)),
                    _ => todo,
                }
            }
            N::Sel(_, a, b) => {
                let ((a0, a1), (b0, b1)) = (a.rango(), b.rango());
                (a0.min(b0), a1.max(b1))
            }
            N::Cast(_, _, a) if !a.ty().flotante() => a.rango(),
            _ => todo,
        };
        if r.0 < todo.0 || r.1 > todo.1 { todo } else { r }
    }

    /// Cociente y resto entre una constante, con los términos que se dejan dividir ya divididos.
    fn partido(self, k: u64) -> (Ex, Ex) {
        if k == 1 {
            return (self, u(0));
        }
        let (ts, c) = self.terminos();
        let m = k as i64;
        let (mut q, mut r) = (Vec::new(), Vec::new());
        for (e, p) in ts {
            if p % m == 0 { q.push((e, p / m)) } else { r.push((e, p)) }
        }
        let resto = lin(r.iter().copied(), c.rem_euclid(m));
        let (lo, hi) = resto.rango();
        let exacto = r.iter().all(|x| x.1 > 0) && self.rango() != (0, Ty::U64.max_i());
        if exacto && lo >= 0 && hi < i128::from(k) {
            return (lin(q, c.div_euclid(m)), resto);
        }
        // `(g·x + y) / (g·h)` con `y < g` es `x / h`, y el resto, `g·(x % h) + y`: en un bucle que
        // recorre `y`, la división sale fuera.
        if exacto {
            let mut g: Vec<i64> = r.iter().map(|x| x.1).filter(|&g| g > 1 && m % g == 0).collect();
            g.sort_unstable_by(|a, b| b.cmp(a));
            g.dedup();
            for g in g {
                let (x, y): (Vec<_>, Vec<_>) = q.iter().map(|&(e, p)| (e, p * m)).chain(r.iter().copied()).partition(|x| x.1 % g == 0);
                let y = lin(y, c.rem_euclid(g));
                let (lo, hi) = y.rango();
                if lo >= 0 && hi < i128::from(g) && c >= 0 {
                    let (d, s) = lin(x.into_iter().map(|(e, p)| (e, p / g)), c.div_euclid(g)).partido(k / g as u64);
                    return (d, lin([(s, g), (y, 1)], 0));
                }
            }
        }
        if exacto && !q.is_empty() {
            let d = guarda(N::Bin(Bin::Div, resto, u(k)), Ty::U64);
            return (lin(q.into_iter().chain([(d, 1)]), c.div_euclid(m)), guarda(N::Bin(Bin::Rem, resto, u(k)), Ty::U64));
        }
        // `(x / a) / b` es `x / (a·b)`, y `(x % (k·b)) % k`, `x % k`.
        let d = match self.n() {
            N::Bin(Bin::Div, x, a) if a.cte().is_some_and(|a| a > 0 && a * i128::from(k) < 1 << 62) => x.partido(a.cte().unwrap() as u64 * k).0,
            _ => guarda(N::Bin(Bin::Div, self, u(k)), Ty::U64),
        };
        let r = match self.n() {
            N::Bin(Bin::Rem, x, a) if a.cte().is_some_and(|a| a > 0 && a % i128::from(k) == 0) => x.partido(k).1,
            _ => guarda(N::Bin(Bin::Rem, self, u(k)), Ty::U64),
        };
        (d, r)
    }

    pub fn un(self, o: Un) -> Ex {
        let ty = self.ty();
        let r = if matches!(o, Un::EsNan | Un::EsInf) { Ty::Bool } else { ty };
        if let N::Cte(_, x) = self.n() {
            return cte(r, pliega_un(o, ty, x));
        }
        match (o, self.n()) {
            (Un::Neg, N::Un(Un::Neg, a)) | (Un::Not, N::Un(Un::Not, a)) => return a,
            (Un::Abs, N::Un(Un::Abs, _)) => return self,
            _ => {}
        }
        guarda(N::Un(o, self), r)
    }

    pub fn bin(self, o: Bin, b: Ex) -> Ex {
        let ty = self.ty();
        assert_eq!(ty, b.ty(), "{o:?} de {ty:?} y {:?}", b.ty());
        if let (N::Cte(_, x), N::Cte(_, y)) = (self.n(), b.n())
            && let Some(r) = pliega_bin(o, ty, x, y)
        {
            return cte(ty, r);
        }
        if ty == Ty::U64 {
            match (o, self.cte(), b.cte()) {
                (Bin::Add, ..) => return lin([(self, 1), (b, 1)], 0),
                (Bin::Sub, ..) => return lin([(self, 1), (b, -1)], 0),
                (Bin::Mul, _, Some(q)) => return lin([(self, q as i64)], 0),
                (Bin::Mul, Some(q), _) => return lin([(b, q as i64)], 0),
                (Bin::Div, _, Some(q)) if (1..1 << 62).contains(&q) => return self.partido(q as u64).0,
                (Bin::Rem, _, Some(q)) if (1..1 << 62).contains(&q) => return self.partido(q as u64).1,
                _ => {}
            }
        }
        if ty == Ty::Bool {
            match (o, self.cte(), b.cte()) {
                (Bin::And, Some(1), _) | (Bin::Or, Some(0), _) => return b,
                (Bin::And, _, Some(1)) | (Bin::Or, _, Some(0)) => return self,
                (Bin::And, Some(0), _) | (Bin::And, _, Some(0)) => return no(),
                (Bin::Or, ..) if self.cte() == Some(1) || b.cte() == Some(1) => return si(),
                _ => {}
            }
        } else if ty.flotante() {
            let es = |e: Ex, x: f64| e.bits_cte() == Some(de_f64(ty, x));
            match o {
                Bin::Mul if es(b, 1.0) => return self,
                Bin::Mul if es(self, 1.0) => return b,
                Bin::Div if es(b, 1.0) => return self,
                Bin::Sub if es(b, 0.0) => return self,
                Bin::Pow if es(b, 1.0) => return self,
                Bin::Pow if es(b, 2.0) => return self * self,
                _ => {}
            }
        } else {
            match (o, self.cte(), b.cte()) {
                (Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::Shr, _, Some(0)) => return self,
                (Bin::Add, Some(0), _) => return b,
                (Bin::Mul | Bin::Div, _, Some(1)) => return self,
                (Bin::Mul, Some(1), _) => return b,
                _ => {}
            }
        }
        if matches!(o, Bin::Min | Bin::Max) && !ty.flotante() {
            let ((a0, a1), (b0, b1)) = (self.rango(), b.rango());
            let menor = if o == Bin::Min { a1 <= b0 } else { a0 >= b1 };
            let mayor = if o == Bin::Min { b1 <= a0 } else { b0 >= a1 };
            if menor {
                return self;
            }
            if mayor {
                return b;
            }
        }
        guarda(N::Bin(o, self, b), ty)
    }

    pub fn cmp(self, o: Cmp, b: Ex) -> Ex {
        let ty = self.ty();
        assert_eq!(ty, b.ty(), "comparar {ty:?} con {:?}", b.ty());
        if let (N::Cte(_, x), N::Cte(_, y)) = (self.n(), b.n()) {
            return cte(Ty::Bool, u64::from(pliega_cmp(o, ty, x, y)));
        }
        if !ty.flotante() && ty != Ty::Bool {
            let ((a0, a1), (b0, b1)) = (self.rango(), b.rango());
            let sabe = match o {
                Cmp::Lt => (a1 < b0, a0 >= b1),
                Cmp::Le => (a1 <= b0, a0 > b1),
                Cmp::Gt => (a0 > b1, a1 <= b0),
                Cmp::Ge => (a0 >= b1, a1 < b0),
                Cmp::Eq => (false, a1 < b0 || b1 < a0),
                Cmp::Ne => (a1 < b0 || b1 < a0, false),
            };
            if sabe.0 {
                return si();
            }
            if sabe.1 {
                return no();
            }
        }
        if ty == Ty::Bool && !matches!(o, Cmp::Eq | Cmp::Ne) {
            // Los `bool` no tienen orden en OSIR.
            return self.como(Ty::U8).cmp(o, b.como(Ty::U8));
        }
        guarda(N::Cmp(o, self, b), Ty::Bool)
    }

    pub fn lt(self, b: Ex) -> Ex {
        self.cmp(Cmp::Lt, b)
    }
    pub fn le(self, b: Ex) -> Ex {
        self.cmp(Cmp::Le, b)
    }
    pub fn gt(self, b: Ex) -> Ex {
        self.cmp(Cmp::Gt, b)
    }
    pub fn ge(self, b: Ex) -> Ex {
        self.cmp(Cmp::Ge, b)
    }
    pub fn igual(self, b: Ex) -> Ex {
        self.cmp(Cmp::Eq, b)
    }
    pub fn distinto(self, b: Ex) -> Ex {
        self.cmp(Cmp::Ne, b)
    }

    /// `a` si se cumple y `b` si no. Las dos se calculan.
    pub fn si(self, a: Ex, b: Ex) -> Ex {
        assert_eq!(a.ty(), b.ty(), "elegir entre {:?} y {:?}", a.ty(), b.ty());
        match self.cte() {
            Some(0) => return b,
            Some(_) => return a,
            None if a == b => return a,
            None => {}
        }
        if a.ty() == Ty::Bool {
            return (self & a) | (!self & b);
        }
        guarda(N::Sel(self, a, b), a.ty())
    }

    fn convierte(self, a: Ty, sat: bool) -> Ex {
        let de = self.ty();
        if de == a {
            return self;
        }
        if a == Ty::Bool {
            return self.cmp(Cmp::Ne, self.k(0.0));
        }
        if let N::Cte(_, x) = self.n()
            && let Some(r) = pliega_cast(de, a, sat, x)
        {
            return cte(a, r);
        }
        if let N::Cast(_, _, x) = self.n()
            && !a.flotante()
            && !de.flotante()
            && x.ty() == a
            && a.bits() <= de.bits()
            && !sat
        {
            return x;
        }
        guarda(N::Cast(a, sat && !a.flotante(), self), a)
    }
    /// Convierte; de flotante a entero trunca y, si no cabe, atrapa.
    pub fn como(self, a: Ty) -> Ex {
        self.convierte(a, false)
    }
    /// Convierte saturando.
    pub fn satura(self, a: Ty) -> Ex {
        self.convierte(a, true)
    }
    pub fn a_bits(self) -> Ex {
        let t = self.ty();
        match self.n() {
            N::Cte(_, x) => cte(t.uint(), x),
            N::DeBits(_, a) => a,
            _ => guarda(N::ABits(self), t.uint()),
        }
    }
    pub fn de_bits(self, t: Ty) -> Ex {
        match self.n() {
            N::Cte(_, x) => cte(t, x),
            N::ABits(a) => a,
            _ => guarda(N::DeBits(t, self), t),
        }
    }

    pub fn min(self, b: Ex) -> Ex {
        self.bin(Bin::Min, b)
    }
    pub fn max(self, b: Ex) -> Ex {
        self.bin(Bin::Max, b)
    }
    pub fn abs(self) -> Ex {
        if !self.ty().flotante() && !self.ty().signo() { self } else { self.un(Un::Abs) }
    }
    pub fn raiz(self) -> Ex {
        self.un(Un::Sqrt)
    }
    pub fn suelo(self) -> Ex {
        self.un(Un::Floor)
    }
    pub fn techo(self) -> Ex {
        self.un(Un::Ceil)
    }
    pub fn es_nan(self) -> Ex {
        self.un(Un::EsNan)
    }
    pub fn es_inf(self) -> Ex {
        self.un(Un::EsInf)
    }
    /// `self · b + c`, redondeado una vez.
    pub fn fma(self, b: Ex, c: Ex) -> Ex {
        let t = self.ty();
        if let (Some(x), Some(y), Some(z)) = (self.bits_cte(), b.bits_cte(), c.bits_cte()) {
            return match t {
                Ty::F32 => cte(t, u64::from(f32::from_bits(x as u32).mul_add(f32::from_bits(y as u32), f32::from_bits(z as u32)).to_bits())),
                _ => cte(t, f64::from_bits(x).mul_add(f64::from_bits(y), f64::from_bits(z)).to_bits()),
            };
        }
        guarda(N::Fma(self, b, c), t)
    }
    pub fn shl(self, b: u32) -> Ex {
        self.bin(Bin::Shl, k(self.ty(), f64::from(b)))
    }
    pub fn shr(self, b: u32) -> Ex {
        self.bin(Bin::Shr, k(self.ty(), f64::from(b)))
    }

    /// Cuántos nodos distintos tiene, hasta `tope`.
    pub fn cuesta(self, tope: usize) -> usize {
        let (mut visto, mut pila) = (std::collections::HashSet::new(), vec![self]);
        while let Some(e) = pila.pop() {
            if visto.len() >= tope {
                break;
            }
            if visto.insert(e) {
                pila.extend(hijos(&e.n()));
            }
        }
        visto.len()
    }

    /// Si algún nodo que depende de la variable `v` cumple `f`.
    pub fn alguno(self, v: Option<u32>, f: &dyn Fn(&N) -> bool) -> bool {
        let (mut visto, mut pila) = (std::collections::HashSet::new(), vec![self]);
        while let Some(e) = pila.pop() {
            if v.is_some_and(|v| !e.libres().contains(&v)) || !visto.insert(e) {
                continue;
            }
            let n = e.n();
            if f(&n) {
                return true;
            }
            pila.extend(hijos(&n));
        }
        false
    }
}

/// Lee el elemento `i` del trozo `t`.
pub fn lee(t: u32, i: Ex) -> Ex {
    let z = mira_trozo(t);
    if let (Some(d), Some(i)) = (&z.cte, i.cte())
        && let Some(&x) = d.get(i as usize)
    {
        return cte(z.ty, x);
    }
    if let Some(d) = &z.cte
        && z.n > 0
        && d.iter().all(|x| *x == d[0])
    {
        return cte(z.ty, d[0]);
    }
    guarda(N::Lee(t, i), z.ty)
}

/// Reduce `cuerpo(i)` para `i` de `0` a `n`.
pub fn fold(o: Bin, n: u64, init: Ex, cuerpo: impl FnOnce(Ex) -> Ex) -> Ex {
    if n == 0 {
        return init;
    }
    let i = if n == 1 {
        u(0)
    } else {
        let h = A.with(|a| {
            let a = &mut *a.borrow_mut();
            a.hondo += 1;
            a.hondo
        });
        let v = A.with(|a| a.borrow().de_fold.get(&(n, h)).copied());
        v.unwrap_or_else(|| {
            let v = var(Ty::U64, n);
            A.with(|a| a.borrow_mut().de_fold.insert((n, h), v));
            v
        })
    };
    let c = cuerpo(i);
    if n > 1 {
        A.with(|a| a.borrow_mut().hondo -= 1);
    }
    assert_eq!(c.ty(), init.ty());
    if n == 1 {
        return init.bin(o, c);
    }
    guarda(N::Fold(o, num_var(i), n, init, c), init.ty())
}

macro_rules! opera {
    ($t:ident, $f:ident, $o:expr) => {
        impl ops::$t for Ex {
            type Output = Ex;
            fn $f(self, b: Ex) -> Ex {
                self.bin($o, b)
            }
        }
    };
}
macro_rules! opera_k {
    ($t:ident, $f:ident, $o:expr) => {
        impl ops::$t<f64> for Ex {
            type Output = Ex;
            fn $f(self, b: f64) -> Ex {
                self.bin($o, self.k(b))
            }
        }
        impl ops::$t<Ex> for f64 {
            type Output = Ex;
            fn $f(self, b: Ex) -> Ex {
                b.k(self).bin($o, b)
            }
        }
    };
}
opera!(Add, add, Bin::Add);
opera!(Sub, sub, Bin::Sub);
opera!(Mul, mul, Bin::Mul);
opera!(Div, div, Bin::Div);
opera!(Rem, rem, Bin::Rem);
opera!(BitAnd, bitand, Bin::And);
opera!(BitOr, bitor, Bin::Or);
opera!(BitXor, bitxor, Bin::Xor);
opera_k!(Add, add, Bin::Add);
opera_k!(Sub, sub, Bin::Sub);
opera_k!(Mul, mul, Bin::Mul);
opera_k!(Div, div, Bin::Div);

impl ops::Neg for Ex {
    type Output = Ex;
    fn neg(self) -> Ex {
        self.un(Un::Neg)
    }
}
impl ops::Not for Ex {
    type Output = Ex;
    fn not(self) -> Ex {
        self.un(Un::Not)
    }
}

/// Calcula expresiones con las variables que se le den. Cada nodo se calcula una vez por valor de
/// las variables de las que depende.
pub struct Cuenta {
    /// Los nodos en orden, con el sitio de cada hijo en vez del hijo.
    orden: Vec<(usize, N)>,
    sitio: HashMap<Ex, usize>,
    puestos: Vec<Ex>,
    tipos: Vec<Ty>,
    valor: Vec<u64>,
    dentro: Vec<Dentro>,
    pub pasos: u64,
    /// Hasta cuántos pasos.
    pub tope: u64,
}

pub const NO_CTE: &str = "ONNX: interno: se lee algo que no es constante";
pub const LARGA: &str = "ONNX: una cuenta con constantes es demasiado larga para hacerla al importar";

struct Dentro {
    var: usize,
    orden: Vec<(usize, N)>,
}

impl Cuenta {
    pub fn nueva(e: Ex, vars: &[Ex]) -> Cuenta {
        let mut c = Cuenta { orden: vec![], sitio: HashMap::new(), puestos: vec![], tipos: vec![], valor: vec![], dentro: vec![], pasos: 0, tope: 1 << 31 };
        for &v in vars {
            c.hueco(v);
        }
        let mut o = Vec::new();
        c.prepara(e, &mut o);
        c.orden = o;
        c
    }

    fn hueco(&mut self, e: Ex) -> usize {
        self.valor.push(0);
        self.tipos.push(e.ty());
        self.puestos.push(e);
        self.sitio.insert(e, self.valor.len() - 1);
        self.valor.len() - 1
    }

    fn prepara(&mut self, e: Ex, o: &mut Vec<(usize, N)>) {
        // Con pila propia: una expresión encadenada puede ser muy honda.
        let mut pila = vec![(e, false)];
        while let Some((e, listo)) = pila.pop() {
            if self.sitio.contains_key(&e) {
                continue;
            }
            let n = e.n();
            if !listo {
                pila.push((e, true));
                match &n {
                    N::Fold(_, v, _, i, c) => {
                        pila.push((*i, false));
                        // Lo que no depende de la variable del bucle se calcula fuera.
                        let mut fuera = vec![*c];
                        let mut visto = std::collections::HashSet::new();
                        // Ni lo que depende de la de otro bucle que haya dentro.
                        let mut atadas = vec![*v];
                        while let Some(x) = fuera.pop() {
                            if !visto.insert(x) {
                                continue;
                            }
                            let n = x.n();
                            if let N::Fold(_, w, ..) = n {
                                atadas.push(w);
                            }
                            if x.libres().iter().any(|l| atadas.contains(l)) { fuera.extend(hijos(&n)) } else { pila.push((x, false)) }
                        }
                    }
                    _ => pila.extend(hijos(&n).into_iter().map(|h| (h, false))),
                }
                continue;
            }
            if let N::Cte(_, x) = n {
                let s = self.hueco(e);
                self.valor[s] = x;
                continue;
            }
            let s = |c: &Cuenta, e: Ex| Ex(c.sitio[&e] as u32);
            let n = match n {
                N::Fold(op, v, m, i, c) => {
                    let i = s(self, i);
                    let var = guarda(N::Var(Ty::U64, v), Ty::U64);
                    let antes = self.sitio.get(&var).copied();
                    let desde = self.puestos.len();
                    let sv = self.hueco(var);
                    let mut d = Vec::new();
                    self.prepara(c, &mut d);
                    self.dentro.push(Dentro { var: sv, orden: d });
                    let c = s(self, c);
                    // Otro `fold` puede usar la misma variable: lo que depende de ella no sale.
                    for x in self.puestos.split_off(desde) {
                        if x.libres().contains(&v) { self.sitio.remove(&x); } else { self.puestos.push(x) }
                    }
                    if let Some(a) = antes {
                        self.sitio.insert(var, a);
                    }
                    N::Fold(op, self.dentro.len() as u32 - 1, m, i, c)
                }
                N::Un(o, a) => N::Un(o, s(self, a)),
                N::Bin(o, a, b) => N::Bin(o, s(self, a), s(self, b)),
                N::Fma(a, b, c) => N::Fma(s(self, a), s(self, b), s(self, c)),
                N::Cmp(o, a, b) => N::Cmp(o, s(self, a), s(self, b)),
                N::Sel(c, a, b) => N::Sel(s(self, c), s(self, a), s(self, b)),
                N::Cast(t, q, a) => N::Cast(t, q, s(self, a)),
                N::ABits(a) => N::ABits(s(self, a)),
                N::DeBits(t, a) => N::DeBits(t, s(self, a)),
                N::Lee(t, i) => N::Lee(t, s(self, i)),
                N::Lin(ts, c) => N::Lin(ts.iter().map(|&(e, q)| (s(self, e), q)).collect::<Vec<_>>().into(), c),
                n => n,
            };
            let s = self.hueco(e);
            o.push((s, n));
        }
    }

    pub fn da(&mut self, var: Ex, x: u64) {
        let s = self.sitio[&var];
        self.valor[s] = x;
    }

    pub fn calcula(&mut self, e: Ex) -> Result<u64, String> {
        let o = std::mem::take(&mut self.orden);
        let r = self.corre(&o);
        self.orden = o;
        r.map(|()| self.valor[self.sitio[&e]])
    }

    fn corre(&mut self, o: &[(usize, N)]) -> Result<(), String> {
        self.pasos += o.len() as u64;
        if self.pasos > self.tope {
            return Err(LARGA.into());
        }
        for (s, n) in o {
            let v = |e: &Ex| self.valor[e.0 as usize];
            let ty = |e: &Ex| self.tipos[e.0 as usize];
            let r = match n {
                N::Cte(_, x) => *x,
                N::Var(..) => continue,
                N::Un(o, a) => pliega_un(*o, ty(a), v(a)),
                N::Bin(o, a, b) => pliega_bin(*o, ty(a), v(a), v(b)).ok_or("ONNX: división por cero en una cuenta con constantes")?,
                N::Fma(a, b, c) => {
                    let (x, y, z) = (v(a), v(b), v(c));
                    if ty(a) == Ty::F32 { u64::from(f32::from_bits(x as u32).mul_add(f32::from_bits(y as u32), f32::from_bits(z as u32)).to_bits()) } else { f64::from_bits(x).mul_add(f64::from_bits(y), f64::from_bits(z)).to_bits() }
                }
                N::Cmp(o, a, b) => u64::from(pliega_cmp(*o, ty(a), v(a), v(b))),
                N::Sel(c, a, b) => if v(c) != 0 { v(a) } else { v(b) },
                N::Cast(t, sat, a) => pliega_cast(ty(a), *t, *sat, v(a)).ok_or("ONNX: una constante no cabe en el tipo al que se convierte")?,
                N::ABits(a) | N::DeBits(_, a) => v(a),
                N::Lin(ts, c) => ts.iter().fold(*c as u64, |s, (e, q)| s.wrapping_add(v(e).wrapping_mul(*q as u64))),
                N::Lee(t, i) => {
                    let i = v(i);
                    A.with(|a| a.borrow().trozos[*t as usize].cte.as_ref().map(|z| z.get(i as usize).copied())).ok_or(NO_CTE)?.ok_or("ONNX: índice fuera de rango en una cuenta con constantes")?
                }
                N::Fold(o, d, n, i, c) => {
                    let (mut acc, ty, d, c) = (v(i), ty(i), *d as usize, c.0 as usize);
                    let orden = std::mem::take(&mut self.dentro[d].orden);
                    let var = self.dentro[d].var;
                    for x in 0..*n {
                        self.valor[var] = x;
                        self.corre(&orden)?;
                        acc = pliega_bin(*o, ty, acc, self.valor[c]).unwrap();
                    }
                    self.dentro[d].orden = orden;
                    acc
                }
            };
            self.valor[*s] = r;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn un_indice_partido_en_coordenadas_vuelve_a_ser_el_indice() {
        empieza();
        let j = var(Ty::U64, 2 * 3 * 5 * 7);
        let (a, b, c, d) = (j / u(105), j / u(35) % u(3), j / u(7) % u(5), j % u(7));
        assert_eq!(lin([(a, 105), (b, 35), (c, 7), (d, 1)], 0), j);
        assert_eq!(lin([(b, 5), (c, 1)], 0), j / u(7) % u(15));
        // Un bucle por filas: el cociente y el resto salen sin dividir.
        let (f, i) = (var(Ty::U64, 9), var(Ty::U64, 7));
        let l = lin([(f, 7), (i, 1)], 0);
        assert_eq!((l / u(7), l % u(7)), (f, i));
        // Y al partir por un múltiplo, lo que se divide es la fila.
        assert_eq!((l / u(21), l % u(21)), (f / u(3), lin([(f % u(3), 7), (i, 1)], 0)));
    }

    #[test]
    fn calcula_un_fold_dentro_de_otro() {
        empieza();
        let t = trozo(Trozo { ty: Ty::I64, n: 6, cte: Some(Rc::new(vec![1, 2, 3, 4, 5, 6])) });
        // Σⱼ (j + 1)·Σₖ t[k]: lo de dentro depende de `k` y no de `j`.
        let s = fold(Bin::Add, 2, ki(Ty::I64, 0), |j| fold(Bin::Add, 6, ki(Ty::I64, 0), |k| lee(t, k) * (j.como(Ty::I64) + ki(Ty::I64, 1))));
        assert_eq!(Cuenta::nueva(s, &[]).calcula(s), Ok(63));
    }

    #[test]
    fn calcula_un_fold_con_lo_de_fuera_una_vez() {
        empieza();
        let t = trozo(Trozo { ty: Ty::I64, n: 6, cte: Some(Rc::new(vec![1, 2, 3, 4, 5, 6])) });
        let i = var(Ty::U64, 2);
        let s = fold(Bin::Add, 3, ki(Ty::I64, 0), |j| lee(t, lin([(i, 3), (j, 1)], 0)) * ki(Ty::I64, 2));
        let mut c = Cuenta::nueva(s, &[i]);
        let r: Vec<u64> = (0..2).map(|x| { c.da(i, x); c.calcula(s).unwrap() }).collect();
        assert_eq!(r, [12, 30]);
    }
}
