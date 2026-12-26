//! Las operaciones escalares, escritas una sola vez. De cada una salen dos funciones: la
//! que usa el bytecode (un valor) y la que usan los bloques (muchos seguidos, para que el
//! compilador de Rust la vectorice). La semántica es la de `osir-eval`.
//!
//! En un registro de 64 bits, un entero va extendido según su signo, un `f32` ocupa los
//! 32 bits bajos y un `bool` vale 0 o 1.
use osir_core::{IntSem, ReduceOp};
use std::marker::PhantomData;

/// Tipo escalar que admite `osirc run`. Faltan `f16` y los enteros de 128 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum K {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl K {
    pub fn bytes(self) -> usize {
        match self {
            K::Bool | K::I8 | K::U8 => 1,
            K::I16 | K::U16 => 2,
            K::I32 | K::U32 | K::F32 => 4,
            K::I64 | K::U64 | K::F64 => 8,
        }
    }
    pub fn signed(self) -> bool {
        matches!(self, K::I8 | K::I16 | K::I32 | K::I64)
    }
    pub fn float(self) -> bool {
        matches!(self, K::F32 | K::F64)
    }
    pub fn int(self) -> bool {
        !self.float() && self != K::Bool
    }
    /// Deja `v` como lo guarda un registro de este tipo.
    pub fn normaliza(self, v: u64) -> u64 {
        normaliza(v, self)
    }
}

/// Valor de memoria que cabe en un registro.
pub trait Dato: Copy {
    const CERO: Self;
    fn de(r: u64) -> Self;
    fn a(self) -> u64;
}

macro_rules! dato {
    ($($t:ty, $de:expr, $a:expr, $c:expr;)*) => {$(
        impl Dato for $t {
            const CERO: Self = $c;
            #[inline(always)]
            fn de(r: u64) -> Self { let f: fn(u64) -> $t = $de; f(r) }
            #[inline(always)]
            fn a(self) -> u64 { let f: fn($t) -> u64 = $a; f(self) }
        }
    )*};
}
dato! {
    bool, |r| r & 1 != 0, |x| x as u64, false;
    i8, |r| r as i8, |x| x as i64 as u64, 0;
    i16, |r| r as i16, |x| x as i64 as u64, 0;
    i32, |r| r as i32, |x| x as i64 as u64, 0;
    i64, |r| r as i64, |x| x as u64, 0;
    u8, |r| r as u8, |x| x as u64, 0;
    u16, |r| r as u16, |x| x as u64, 0;
    u32, |r| r as u32, |x| x as u64, 0;
    u64, |r| r, |x| x, 0;
    f32, |r| f32::from_bits(r as u32), |x| x.to_bits() as u64, 0.0;
    f64, |r| f64::from_bits(r), |x| x.to_bits(), 0.0;
}

/// Un valor: `(resultado, atrapa)`.
pub type Uno = fn(u64, u64, u64) -> (u64, bool);
/// `n` valores seguidos de cada operando; devuelve si atrapa alguno.
pub type Varios = unsafe fn(*mut u8, [*const u8; 3], usize) -> bool;
/// `acc = acc op x[0] op x[1] ...` sobre `n` valores.
pub type Reduce = unsafe fn(u64, *const u8, usize) -> (u64, bool);
/// `acc + a[0]*b[0] + a[1]*b[1] ...`, en cualquier orden y con FMA.
pub type Escalar = unsafe fn(u64, *const u8, *const u8, usize) -> u64;

#[derive(Clone, Copy)]
pub struct Nucleo {
    pub uno: Uno,
    pub varios: Varios,
    pub atrapa: bool,
}

pub trait Op {
    type A: Dato;
    type B: Dato;
    type C: Dato;
    type R: Dato;
    const N: usize;
    const ATRAPA: bool;
    fn f(a: Self::A, b: Self::B, c: Self::C) -> (Self::R, bool);
}

fn uno<O: Op>(a: u64, b: u64, c: u64) -> (u64, bool) {
    let (r, t) = O::f(O::A::de(a), O::B::de(b), O::C::de(c));
    (r.a(), t)
}

/// `osirc` se compila para cualquier x86-64, que solo asegura vectores de 128 bits. Lo que recorre
/// muchos valores se compila además con AVX2 y FMA, y se usa si esta CPU los tiene. Los bits son los
/// mismos: Rust no junta por su cuenta un producto y una suma.
#[cfg(target_arch = "x86_64")]
macro_rules! segun_cpu {
    ($normal:ident, $avx2:ident $(, $($g:tt)*)?) => {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") { $avx2$(::<$($g)*>)? } else { $normal$(::<$($g)*>)? }
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! segun_cpu {
    ($normal:ident, $avx2:ident $(, $($g:tt)*)?) => { $normal$(::<$($g)*>)? };
}
pub(crate) use segun_cpu;

/// # Safety
/// Como [`varios`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn varios_avx2<O: Op>(d: *mut u8, p: [*const u8; 3], n: usize) -> bool {
    unsafe { varios::<O>(d, p, n) }
}

/// # Safety
/// `d` y los `O::N` primeros punteros de `p` tienen que valer para `n` elementos.
#[inline(always)]
unsafe fn varios<O: Op>(d: *mut u8, p: [*const u8; 3], n: usize) -> bool {
    let (d, a, b, c) = (d as *mut O::R, p[0] as *const O::A, p[1] as *const O::B, p[2] as *const O::C);
    let mut t = false;
    for i in 0..n {
        unsafe {
            let y = if O::N > 1 { *b.add(i) } else { O::B::CERO };
            let z = if O::N > 2 { *c.add(i) } else { O::C::CERO };
            let (r, x) = O::f(*a.add(i), y, z);
            *d.add(i) = r;
            t |= x;
        }
    }
    t
}

fn nucleo<O: Op>() -> Nucleo {
    Nucleo { uno: uno::<O>, varios: segun_cpu!(varios, varios_avx2, O), atrapa: O::ATRAPA }
}

/// Las que llaman a la biblioteca de C con cada valor. Con AVX2 no ganan nada, y con ocho valores
/// tardan un 20 % más.
fn nucleo_de_c<O: Op>() -> Nucleo {
    Nucleo { varios: varios::<O>, ..nucleo::<O>() }
}

macro_rules! ops {
    ($($n:ident<$t:ident: $b:ident> $k:literal $atrapa:literal ($($a:ident: $at:ty),+) -> $r:ty $f:block)*) => {$(
        struct $n<$t>(PhantomData<$t>);
        ops!(@ $n $t $b $k $atrapa [$($a: $at),+] $r $f);
    )*};
    (@ $n:ident $t:ident $b:ident $k:literal $atrapa:literal [$a:ident: $at:ty] $r:ty $f:block) => {
        impl<$t: $b> Op for $n<$t> {
            type A = $at; type B = bool; type C = bool; type R = $r;
            const N: usize = $k; const ATRAPA: bool = $atrapa;
            #[inline(always)]
            fn f($a: $at, _: bool, _: bool) -> ($r, bool) $f
        }
    };
    (@ $n:ident $t:ident $b:ident $k:literal $atrapa:literal [$a:ident: $at:ty, $c:ident: $ct:ty] $r:ty $f:block) => {
        impl<$t: $b> Op for $n<$t> {
            type A = $at; type B = $ct; type C = bool; type R = $r;
            const N: usize = $k; const ATRAPA: bool = $atrapa;
            #[inline(always)]
            fn f($a: $at, $c: $ct, _: bool) -> ($r, bool) $f
        }
    };
    (@ $n:ident $t:ident $b:ident $k:literal $atrapa:literal [$a:ident: $at:ty, $c:ident: $ct:ty, $d:ident: $dt:ty] $r:ty $f:block) => {
        impl<$t: $b> Op for $n<$t> {
            type A = $at; type B = $ct; type C = $dt; type R = $r;
            const N: usize = $k; const ATRAPA: bool = $atrapa;
            #[inline(always)]
            fn f($a: $at, $c: $ct, $d: $dt) -> ($r, bool) $f
        }
    };
}

pub trait Entero: Dato + PartialOrd {
    fn w_add(self, o: Self) -> Self;
    fn w_sub(self, o: Self) -> Self;
    fn w_mul(self, o: Self) -> Self;
    fn t_add(self, o: Self) -> (Self, bool);
    fn t_sub(self, o: Self) -> (Self, bool);
    fn t_mul(self, o: Self) -> (Self, bool);
    fn s_add(self, o: Self) -> Self;
    fn s_sub(self, o: Self) -> Self;
    fn s_mul(self, o: Self) -> Self;
    /// `MIN / -1` atrapa, salvo con `sat`, que da el máximo. Entre cero atrapa siempre.
    fn div(self, o: Self, sat: bool) -> (Self, bool);
    fn rem(self, o: Self) -> (Self, bool);
    fn w_shl(self, o: Self) -> Self;
    fn w_shr(self, o: Self) -> Self;
    /// Cantidad negativa o mayor que el ancho.
    fn shift_malo(self) -> bool;
    fn w_neg(self) -> Self;
    fn t_neg(self) -> (Self, bool);
    fn s_neg(self) -> Self;
    fn w_abs(self) -> Self;
    fn t_abs(self) -> (Self, bool);
    fn s_abs(self) -> Self;
    fn no(self) -> Self;
    fn y(self, o: Self) -> Self;
    fn o(self, o: Self) -> Self;
    fn x(self, o: Self) -> Self;
    fn unos(self) -> Self;
    fn ceros_delante(self) -> Self;
    fn ceros_detras(self) -> Self;
}

macro_rules! entero {
    ($signo:ident: $($t:ident)*) => {$(
        impl Entero for $t {
            #[inline(always)] fn w_add(self, o: Self) -> Self { self.wrapping_add(o) }
            #[inline(always)] fn w_sub(self, o: Self) -> Self { self.wrapping_sub(o) }
            #[inline(always)] fn w_mul(self, o: Self) -> Self { self.wrapping_mul(o) }
            #[inline(always)] fn t_add(self, o: Self) -> (Self, bool) { self.overflowing_add(o) }
            #[inline(always)] fn t_sub(self, o: Self) -> (Self, bool) { self.overflowing_sub(o) }
            #[inline(always)] fn t_mul(self, o: Self) -> (Self, bool) { self.overflowing_mul(o) }
            #[inline(always)] fn s_add(self, o: Self) -> Self { self.saturating_add(o) }
            #[inline(always)] fn s_sub(self, o: Self) -> Self { self.saturating_sub(o) }
            #[inline(always)] fn s_mul(self, o: Self) -> Self { self.saturating_mul(o) }
            #[inline(always)] fn w_shl(self, o: Self) -> Self { self.wrapping_shl(o as u32) }
            #[inline(always)] fn w_shr(self, o: Self) -> Self { self.wrapping_shr(o as u32) }
            #[inline(always)] fn no(self) -> Self { !self }
            #[inline(always)] fn y(self, o: Self) -> Self { self & o }
            #[inline(always)] fn o(self, o: Self) -> Self { self | o }
            #[inline(always)] fn x(self, o: Self) -> Self { self ^ o }
            #[inline(always)] fn unos(self) -> Self { self.count_ones() as $t }
            #[inline(always)] fn ceros_delante(self) -> Self { self.leading_zeros() as $t }
            #[inline(always)] fn ceros_detras(self) -> Self { self.trailing_zeros() as $t }
            entero!(@ $signo $t);
        }
    )*};
    (@ con $t:ident) => {
        #[inline(always)]
        fn div(self, o: Self, sat: bool) -> (Self, bool) {
            if o == 0 { return (0, true); }
            let (r, mal) = self.overflowing_div(o);
            if mal { ($t::MAX, !sat) } else { (r, false) }
        }
        #[inline(always)]
        fn rem(self, o: Self) -> (Self, bool) {
            if o == 0 { (0, true) } else { (self.wrapping_rem(o), false) }
        }
        #[inline(always)] fn shift_malo(self) -> bool { self < 0 || self as u64 >= $t::BITS as u64 }
        #[inline(always)] fn w_neg(self) -> Self { self.wrapping_neg() }
        #[inline(always)] fn t_neg(self) -> (Self, bool) { self.overflowing_neg() }
        #[inline(always)] fn s_neg(self) -> Self { self.saturating_neg() }
        #[inline(always)] fn w_abs(self) -> Self { self.wrapping_abs() }
        #[inline(always)] fn t_abs(self) -> (Self, bool) { self.overflowing_abs() }
        #[inline(always)] fn s_abs(self) -> Self { self.saturating_abs() }
    };
    (@ sin $t:ident) => {
        #[inline(always)]
        fn div(self, o: Self, _: bool) -> (Self, bool) {
            if o == 0 { (0, true) } else { (self / o, false) }
        }
        #[inline(always)]
        fn rem(self, o: Self) -> (Self, bool) {
            if o == 0 { (0, true) } else { (self % o, false) }
        }
        #[inline(always)] fn shift_malo(self) -> bool { self as u64 >= $t::BITS as u64 }
        #[inline(always)] fn w_neg(self) -> Self { self.wrapping_neg() }
        #[inline(always)] fn t_neg(self) -> (Self, bool) { (self.wrapping_neg(), self != 0) }
        #[inline(always)] fn s_neg(self) -> Self { 0 }
        #[inline(always)] fn w_abs(self) -> Self { self }
        #[inline(always)] fn t_abs(self) -> (Self, bool) { (self, false) }
        #[inline(always)] fn s_abs(self) -> Self { self }
    };
}
entero!(con: i8 i16 i32 i64);
entero!(sin: u8 u16 u32 u64);

pub trait Flotante: Dato + PartialOrd + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    const MENOS_CERO: Self;
    const UNO: Self;
    type Bits: Dato;
    fn sub(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn rem(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn exp(self) -> Self;
    fn log(self) -> Self;
    fn pow(self, o: Self) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
    /// `minimum`/`maximum` de IEEE 754-2019: propaga NaN y ordena los ceros por signo.
    fn extremo(self, o: Self, max: bool) -> Self;
    fn nan(self) -> bool;
    fn inf(self) -> bool;
    fn fin(self) -> bool;
    fn bits(self) -> Self::Bits;
    fn de_bits(b: Self::Bits) -> Self;
}

macro_rules! flotante {
    ($($t:ident $u:ident)*) => {$(
        impl Flotante for $t {
            const MENOS_CERO: Self = -0.0;
            const UNO: Self = 1.0;
            type Bits = $u;
            #[inline(always)] fn sub(self, o: Self) -> Self { self - o }
            #[inline(always)] fn div(self, o: Self) -> Self { self / o }
            #[inline(always)] fn rem(self, o: Self) -> Self { self % o }
            #[inline(always)] fn neg(self) -> Self { -self }
            #[inline(always)] fn abs(self) -> Self { <$t>::abs(self) }
            #[inline(always)] fn sqrt(self) -> Self { <$t>::sqrt(self) }
            #[inline(always)] fn floor(self) -> Self { <$t>::floor(self) }
            #[inline(always)] fn ceil(self) -> Self { <$t>::ceil(self) }
            #[inline(always)] fn exp(self) -> Self { <$t>::exp(self) }
            #[inline(always)] fn log(self) -> Self { self.ln() }
            #[inline(always)] fn pow(self, o: Self) -> Self { self.powf(o) }
            #[inline(always)] fn fma(self, b: Self, c: Self) -> Self { self.mul_add(b, c) }
            #[inline(always)]
            fn extremo(self, o: Self, max: bool) -> Self {
                if self.is_nan() || o.is_nan() { return self + o; }
                if self == o { return if self.is_sign_negative() == max { o } else { self }; }
                if (self < o) != max { self } else { o }
            }
            #[inline(always)] fn nan(self) -> bool { self.is_nan() }
            #[inline(always)] fn inf(self) -> bool { self.is_infinite() }
            #[inline(always)] fn fin(self) -> bool { self.is_finite() }
            #[inline(always)] fn bits(self) -> $u { self.to_bits() }
            #[inline(always)] fn de_bits(b: $u) -> Self { <$t>::from_bits(b) }
        }
    )*};
}
flotante!(f32 u32 f64 u64);

ops! {
    AddW<T: Entero> 2 false (a: T, b: T) -> T { (a.w_add(b), false) }
    AddT<T: Entero> 2 true (a: T, b: T) -> T { a.t_add(b) }
    AddS<T: Entero> 2 false (a: T, b: T) -> T { (a.s_add(b), false) }
    SubW<T: Entero> 2 false (a: T, b: T) -> T { (a.w_sub(b), false) }
    SubT<T: Entero> 2 true (a: T, b: T) -> T { a.t_sub(b) }
    SubS<T: Entero> 2 false (a: T, b: T) -> T { (a.s_sub(b), false) }
    MulW<T: Entero> 2 false (a: T, b: T) -> T { (a.w_mul(b), false) }
    MulT<T: Entero> 2 true (a: T, b: T) -> T { a.t_mul(b) }
    MulS<T: Entero> 2 false (a: T, b: T) -> T { (a.s_mul(b), false) }
    DivWT<T: Entero> 2 true (a: T, b: T) -> T { a.div(b, false) }
    DivS<T: Entero> 2 true (a: T, b: T) -> T { a.div(b, true) }
    Rem<T: Entero> 2 true (a: T, b: T) -> T { a.rem(b) }
    And<T: Entero> 2 false (a: T, b: T) -> T { (a.y(b), false) }
    Or<T: Entero> 2 false (a: T, b: T) -> T { (a.o(b), false) }
    Xor<T: Entero> 2 false (a: T, b: T) -> T { (a.x(b), false) }
    Not<T: Entero> 1 false (a: T) -> T { (a.no(), false) }
    MinI<T: Entero> 2 false (a: T, b: T) -> T { (if a <= b { a } else { b }, false) }
    MaxI<T: Entero> 2 false (a: T, b: T) -> T { (if a <= b { b } else { a }, false) }
    ShlW<T: Entero> 2 false (a: T, b: T) -> T { (a.w_shl(b), false) }
    ShlT<T: Entero> 2 true (a: T, b: T) -> T { (a.w_shl(b), b.shift_malo()) }
    ShrW<T: Entero> 2 false (a: T, b: T) -> T { (a.w_shr(b), false) }
    ShrT<T: Entero> 2 true (a: T, b: T) -> T { (a.w_shr(b), b.shift_malo()) }
    NegW<T: Entero> 1 false (a: T) -> T { (a.w_neg(), false) }
    NegT<T: Entero> 1 true (a: T) -> T { a.t_neg() }
    NegS<T: Entero> 1 false (a: T) -> T { (a.s_neg(), false) }
    AbsW<T: Entero> 1 false (a: T) -> T { (a.w_abs(), false) }
    AbsT<T: Entero> 1 true (a: T) -> T { a.t_abs() }
    AbsS<T: Entero> 1 false (a: T) -> T { (a.s_abs(), false) }
    Popcount<T: Entero> 1 false (a: T) -> T { (a.unos(), false) }
    Clz<T: Entero> 1 false (a: T) -> T { (a.ceros_delante(), false) }
    Ctz<T: Entero> 1 false (a: T) -> T { (a.ceros_detras(), false) }

    AddF<T: Flotante> 2 false (a: T, b: T) -> T { (a + b, false) }
    SubF<T: Flotante> 2 false (a: T, b: T) -> T { (a.sub(b), false) }
    MulF<T: Flotante> 2 false (a: T, b: T) -> T { (a * b, false) }
    DivF<T: Flotante> 2 false (a: T, b: T) -> T { (a.div(b), false) }
    RemF<T: Flotante> 2 false (a: T, b: T) -> T { (a.rem(b), false) }
    PowF<T: Flotante> 2 false (a: T, b: T) -> T { (a.pow(b), false) }
    MinF<T: Flotante> 2 false (a: T, b: T) -> T { (a.extremo(b, false), false) }
    MaxF<T: Flotante> 2 false (a: T, b: T) -> T { (a.extremo(b, true), false) }
    FmaF<T: Flotante> 3 false (a: T, b: T, c: T) -> T { (a.fma(b, c), false) }
    NegF<T: Flotante> 1 false (a: T) -> T { (a.neg(), false) }
    AbsF<T: Flotante> 1 false (a: T) -> T { (a.abs(), false) }
    SqrtF<T: Flotante> 1 false (a: T) -> T { (a.sqrt(), false) }
    FloorF<T: Flotante> 1 false (a: T) -> T { (a.floor(), false) }
    CeilF<T: Flotante> 1 false (a: T) -> T { (a.ceil(), false) }
    ExpF<T: Flotante> 1 false (a: T) -> T { (a.exp(), false) }
    LogF<T: Flotante> 1 false (a: T) -> T { (a.log(), false) }
    IsNan<T: Flotante> 1 false (a: T) -> bool { (a.nan(), false) }
    IsInf<T: Flotante> 1 false (a: T) -> bool { (a.inf(), false) }
    IsFinite<T: Flotante> 1 false (a: T) -> bool { (a.fin(), false) }
    ToBits<T: Flotante> 1 false (a: T) -> T::Bits { (a.bits(), false) }
    FromBits<T: Flotante> 1 false (a: T::Bits) -> T { (T::de_bits(a), false) }

    Select<T: Dato> 3 false (c: bool, a: T, b: T) -> T { (if c { a } else { b }, false) }
    AndB<T: Dato> 2 false (a: bool, b: bool) -> bool { let _ = PhantomData::<T>; (a & b, false) }
    OrB<T: Dato> 2 false (a: bool, b: bool) -> bool { let _ = PhantomData::<T>; (a | b, false) }
    XorB<T: Dato> 2 false (a: bool, b: bool) -> bool { let _ = PhantomData::<T>; (a ^ b, false) }
    EqB<T: Dato> 2 false (a: bool, b: bool) -> bool { let _ = PhantomData::<T>; (a == b, false) }
    NotB<T: Dato> 1 false (a: bool) -> bool { let _ = PhantomData::<T>; (!a, false) }
}

trait Orden: Dato + PartialOrd {}
impl<T: Dato + PartialOrd> Orden for T {}
ops! {
    Eq_<T: Orden> 2 false (a: T, b: T) -> bool { (a == b, false) }
    Ne_<T: Orden> 2 false (a: T, b: T) -> bool { (a != b, false) }
    Lt_<T: Orden> 2 false (a: T, b: T) -> bool { (a < b, false) }
    Le_<T: Orden> 2 false (a: T, b: T) -> bool { (a <= b, false) }
    Gt_<T: Orden> 2 false (a: T, b: T) -> bool { (a > b, false) }
    Ge_<T: Orden> 2 false (a: T, b: T) -> bool { (a >= b, false) }
}

// ---------------------------------------------------------------------------
// Conversiones (spec/numeric-semantics.md §2.1)
// ---------------------------------------------------------------------------

/// `M`: 0 `wrap`, 1 `trap`, 2 `sat`.
trait Conv<D: Dato>: Dato {
    const PUEDE_ATRAPAR: bool;
    fn conv<const M: u8>(self) -> (D, bool);
}
struct Cast<S, D, const M: u8>(PhantomData<(S, D)>);
impl<S: Conv<D>, D: Dato, const M: u8> Op for Cast<S, D, M> {
    type A = S;
    type B = bool;
    type C = bool;
    type R = D;
    const N: usize = 1;
    // De coma flotante a entero, `wrap` también atrapa si no cabe.
    const ATRAPA: bool = S::PUEDE_ATRAPAR && M != 2;
    #[inline(always)]
    fn f(a: S, _: bool, _: bool) -> (D, bool) {
        a.conv::<M>()
    }
}

macro_rules! conv_enteros {
    ($($s:ident)*) => {$(conv_enteros!(@ $s: i8 i16 i32 i64 u8 u16 u32 u64);)*};
    (@ $s:ident: $($d:ident)*) => {$(
        impl Conv<$d> for $s {
            const PUEDE_ATRAPAR: bool = true;
            #[inline(always)]
            #[allow(unused_comparisons)]
            fn conv<const M: u8>(self) -> ($d, bool) {
                let r = self as $d;
                if M == 0 { return (r, false); }
                let cabe = r as $s == self && (r < 0) == (self < 0);
                if M == 1 { return (r, !cabe); }
                (if cabe { r } else if self < 0 { $d::MIN } else { $d::MAX }, false)
            }
        }
    )*};
}
conv_enteros!(i8 i16 i32 i64 u8 u16 u32 u64);

macro_rules! conv_flotantes {
    ($($i:ident)*) => {$(
        conv_flotantes!(@ f32 $i);
        conv_flotantes!(@ f64 $i);
        impl Conv<$i> for bool {
            const PUEDE_ATRAPAR: bool = false;
            #[inline(always)]
            fn conv<const M: u8>(self) -> ($i, bool) { (self as $i, false) }
        }
    )*};
    (@ $f:ident $i:ident) => {
        impl Conv<$f> for $i {
            const PUEDE_ATRAPAR: bool = false;
            #[inline(always)]
            fn conv<const M: u8>(self) -> ($f, bool) { (self as $f, false) }
        }
        impl Conv<$i> for $f {
            const PUEDE_ATRAPAR: bool = true;
            #[inline(always)]
            fn conv<const M: u8>(self) -> ($i, bool) {
                // `as` trunca, satura y da 0 con NaN: justo lo que pide `sat`.
                let r = self as $i;
                if M == 2 { return (r, false); }
                // El límite superior es una potencia de dos, exacta en los dos tipos.
                let t = self.trunc();
                (r, !(t >= $i::MIN as $f && t < ($i::MAX / 2 + 1) as $f * 2.0))
            }
        }
    };
}
conv_flotantes!(i8 i16 i32 i64 u8 u16 u32 u64);

macro_rules! conv_as {
    ($($s:ident $d:ident)*) => {$(
        impl Conv<$d> for $s {
            const PUEDE_ATRAPAR: bool = false;
            #[inline(always)]
            fn conv<const M: u8>(self) -> ($d, bool) { (self as $d, false) }
        }
    )*};
}
conv_as!(f32 f32 f32 f64 f64 f32 f64 f64 bool bool);

// ---------------------------------------------------------------------------
// Reducciones
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn en_orden<T: Dato, O: Op<A = T, B = T, R = T>>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    let (mut a, mut t, x) = (T::de(acc), false, x as *const T);
    for i in 0..n {
        let (r, m) = O::f(a, unsafe { *x.add(i) }, O::C::CERO);
        a = r;
        t |= m;
    }
    (a.a(), t)
}

/// Acumuladores independientes de una suma `reassoc`: ocho vectores NEON de `f32`.
const VIAS: usize = 32;

/// Suma o producto con licencia para reasociar.
#[inline(always)]
unsafe fn sin_orden<T: Flotante, const PRODUCTO: bool>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    let op = |a: T, b: T| if PRODUCTO { a * b } else { a + b };
    let x = unsafe { std::slice::from_raw_parts(x as *const T, n) };
    let mut v = [if PRODUCTO { T::UNO } else { T::MENOS_CERO }; VIAS];
    let (trozos, resto) = x.as_chunks::<VIAS>();
    for c in trozos {
        for (a, &b) in v.iter_mut().zip(c) {
            *a = op(*a, b);
        }
    }
    let mut a = T::de(acc);
    if n >= VIAS {
        a = op(a, juntar(v, op));
    }
    for &b in resto {
        a = op(a, b);
    }
    (a.a(), false)
}

/// El mínimo o el máximo. Da lo mismo en cualquier orden, también con ceros de distinto signo y NaN.
#[inline(always)]
unsafe fn extremos<T: Flotante, const MAX: bool>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    let op = |a: T, b: T| a.extremo(b, MAX);
    let x = unsafe { std::slice::from_raw_parts(x as *const T, n) };
    let (trozos, resto) = x.as_chunks::<VIAS>();
    let mut a = T::de(acc);
    if !trozos.is_empty() {
        let mut v = [a; VIAS];
        for c in trozos {
            for (a, &b) in v.iter_mut().zip(c) {
                *a = op(*a, b);
            }
        }
        a = juntar(v, op);
    }
    for &b in resto {
        a = op(a, b);
    }
    (a.a(), false)
}

#[inline(always)]
fn juntar<T: Copy>(mut v: [T; VIAS], op: impl Fn(T, T) -> T) -> T {
    let mut m = VIAS;
    while m > 1 {
        m /= 2;
        for i in 0..m {
            v[i] = op(v[i], v[i + m]);
        }
    }
    v[0]
}

/// Con FMA donde la CPU la tiene siempre; en otra, `mul_add` sería una llamada a `libm`.
#[inline(always)]
fn mas_producto<T: Flotante>(acc: T, a: T, b: T) -> T {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.fma(b, acc) } else { acc + a * b }
}

#[inline(always)]
unsafe fn escalar<T: Flotante>(acc: u64, a: *const u8, b: *const u8, n: usize) -> u64 {
    let (a, b) = unsafe {
        (std::slice::from_raw_parts(a as *const T, n), std::slice::from_raw_parts(b as *const T, n))
    };
    let mut v = [T::MENOS_CERO; VIAS];
    let ((ta, ra), (tb, rb)) = (a.as_chunks::<VIAS>(), b.as_chunks::<VIAS>());
    for (x, y) in ta.iter().zip(tb) {
        for i in 0..VIAS {
            v[i] = mas_producto(v[i], x[i], y[i]);
        }
    }
    let mut s = T::de(acc);
    if n >= VIAS {
        s = s + juntar(v, |x, y| x + y);
    }
    for (&x, &y) in ra.iter().zip(rb) {
        s = mas_producto(s, x, y);
    }
    s.a()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn en_orden_avx2<T: Dato, O: Op<A = T, B = T, R = T>>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    unsafe { en_orden::<T, O>(acc, x, n) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_orden_avx2<T: Flotante, const PRODUCTO: bool>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    unsafe { sin_orden::<T, PRODUCTO>(acc, x, n) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn extremos_avx2<T: Flotante, const MAX: bool>(acc: u64, x: *const u8, n: usize) -> (u64, bool) {
    unsafe { extremos::<T, MAX>(acc, x, n) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn escalar_avx2<T: Flotante>(acc: u64, a: *const u8, b: *const u8, n: usize) -> u64 {
    unsafe { escalar::<T>(acc, a, b, n) }
}

// ---------------------------------------------------------------------------
// Tablas
// ---------------------------------------------------------------------------

macro_rules! con_entero {
    ($k:expr, $t:ident => $e:expr) => {
        match $k {
            K::I8 => { type $t = i8; $e }
            K::I16 => { type $t = i16; $e }
            K::I32 => { type $t = i32; $e }
            K::I64 => { type $t = i64; $e }
            K::U8 => { type $t = u8; $e }
            K::U16 => { type $t = u16; $e }
            K::U32 => { type $t = u32; $e }
            K::U64 => { type $t = u64; $e }
            _ => return None,
        }
    };
}
macro_rules! con_flotante {
    ($k:expr, $t:ident => $e:expr) => {
        match $k {
            K::F32 => { type $t = f32; $e }
            K::F64 => { type $t = f64; $e }
            _ => return None,
        }
    };
}
macro_rules! con_todos {
    ($k:expr, $t:ident => $e:expr) => {
        match $k {
            K::Bool => { type $t = bool; $e }
            K::F32 => { type $t = f32; $e }
            K::F64 => { type $t = f64; $e }
            k => con_entero!(k, $t => $e),
        }
    };
}

/// Operación `op` sobre `k` (sin el prefijo del tipo) y el tipo del resultado.
pub fn primitiva(op: &str, k: K, sem: IntSem) -> Option<(Nucleo, K)> {
    use IntSem::*;
    if k == K::Bool {
        return Some((
            match op {
                "not" => nucleo::<NotB<bool>>(),
                "and" => nucleo::<AndB<bool>>(),
                "or" => nucleo::<OrB<bool>>(),
                "xor" | "ne" => nucleo::<XorB<bool>>(),
                "eq" => nucleo::<EqB<bool>>(),
                _ => return None,
            },
            K::Bool,
        ));
    }
    let comparacion = match op {
        "eq" => Some(con_todos!(k, T => nucleo::<Eq_<T>>())),
        "ne" => Some(con_todos!(k, T => nucleo::<Ne_<T>>())),
        "lt" => Some(con_todos!(k, T => nucleo::<Lt_<T>>())),
        "le" => Some(con_todos!(k, T => nucleo::<Le_<T>>())),
        "gt" => Some(con_todos!(k, T => nucleo::<Gt_<T>>())),
        "ge" => Some(con_todos!(k, T => nucleo::<Ge_<T>>())),
        "is_nan" => Some(con_flotante!(k, T => nucleo::<IsNan<T>>())),
        "is_inf" => Some(con_flotante!(k, T => nucleo::<IsInf<T>>())),
        "is_finite" => Some(con_flotante!(k, T => nucleo::<IsFinite<T>>())),
        _ => None,
    };
    if let Some(n) = comparacion {
        return Some((n, K::Bool));
    }
    if k.float() {
        let n = con_flotante!(k, T => match op {
            "add" => nucleo::<AddF<T>>(),
            "sub" => nucleo::<SubF<T>>(),
            "mul" => nucleo::<MulF<T>>(),
            "div" => nucleo::<DivF<T>>(),
            "rem" => nucleo_de_c::<RemF<T>>(),
            "pow" => nucleo_de_c::<PowF<T>>(),
            "min" => nucleo::<MinF<T>>(),
            "max" => nucleo::<MaxF<T>>(),
            "fma" => nucleo::<FmaF<T>>(),
            "neg" => nucleo::<NegF<T>>(),
            "abs" => nucleo::<AbsF<T>>(),
            "sqrt" => nucleo::<SqrtF<T>>(),
            "floor" => nucleo::<FloorF<T>>(),
            "ceil" => nucleo::<CeilF<T>>(),
            "exp" => nucleo_de_c::<ExpF<T>>(),
            "log" => nucleo_de_c::<LogF<T>>(),
            _ => return None,
        });
        return Some((n, k));
    }
    let n = con_entero!(k, T => match (op, sem) {
        ("add", Wrap) => nucleo::<AddW<T>>(),
        ("add", Trap) => nucleo::<AddT<T>>(),
        ("add", Sat) => nucleo::<AddS<T>>(),
        ("sub", Wrap) => nucleo::<SubW<T>>(),
        ("sub", Trap) => nucleo::<SubT<T>>(),
        ("sub", Sat) => nucleo::<SubS<T>>(),
        ("mul", Wrap) => nucleo::<MulW<T>>(),
        ("mul", Trap) => nucleo::<MulT<T>>(),
        ("mul", Sat) => nucleo::<MulS<T>>(),
        ("div", Sat) => nucleo::<DivS<T>>(),
        ("div", _) => nucleo::<DivWT<T>>(),
        ("rem", _) => nucleo::<Rem<T>>(),
        ("and", _) => nucleo::<And<T>>(),
        ("or", _) => nucleo::<Or<T>>(),
        ("xor", _) => nucleo::<Xor<T>>(),
        ("not", _) => nucleo::<Not<T>>(),
        ("min", _) => nucleo::<MinI<T>>(),
        ("max", _) => nucleo::<MaxI<T>>(),
        ("shl", Wrap) => nucleo::<ShlW<T>>(),
        ("shl", Trap) => nucleo::<ShlT<T>>(),
        ("shr", Wrap) => nucleo::<ShrW<T>>(),
        ("shr", Trap) => nucleo::<ShrT<T>>(),
        ("neg", Wrap) => nucleo::<NegW<T>>(),
        ("neg", Trap) => nucleo::<NegT<T>>(),
        ("neg", Sat) => nucleo::<NegS<T>>(),
        ("abs", Wrap) => nucleo::<AbsW<T>>(),
        ("abs", Trap) => nucleo::<AbsT<T>>(),
        ("abs", Sat) => nucleo::<AbsS<T>>(),
        ("popcount", _) => nucleo::<Popcount<T>>(),
        ("clz", _) => nucleo::<Clz<T>>(),
        ("ctz", _) => nucleo::<Ctz<T>>(),
        _ => return None,
    });
    Some((n, k))
}

pub fn a_bits(k: K) -> Option<(Nucleo, K)> {
    let r = if k == K::F32 { K::U32 } else { K::U64 };
    Some((con_flotante!(k, T => nucleo::<ToBits<T>>()), r))
}

pub fn de_bits(k: K) -> Option<Nucleo> {
    Some(con_flotante!(k, T => nucleo::<FromBits<T>>()))
}

pub fn select(k: K) -> Option<Nucleo> {
    Some(con_todos!(k, T => nucleo::<Select<T>>()))
}

pub fn conversion(de: K, a: K, sem: IntSem) -> Option<Nucleo> {
    macro_rules! modo {
        ($s:ident, $d:ident) => {
            match sem {
                IntSem::Wrap => nucleo::<Cast<$s, $d, 0>>(),
                IntSem::Trap => nucleo::<Cast<$s, $d, 1>>(),
                IntSem::Sat => nucleo::<Cast<$s, $d, 2>>(),
            }
        };
    }
    Some(match (de, a) {
        (K::Bool, K::Bool) => nucleo::<Cast<bool, bool, 0>>(),
        (K::Bool, _) => con_entero!(a, D => nucleo::<Cast<bool, D, 0>>()),
        (_, K::Bool) => return None,
        (K::F32, K::F32) => nucleo::<Cast<f32, f32, 0>>(),
        (K::F32, K::F64) => nucleo::<Cast<f32, f64, 0>>(),
        (K::F64, K::F32) => nucleo::<Cast<f64, f32, 0>>(),
        (K::F64, K::F64) => nucleo::<Cast<f64, f64, 0>>(),
        (K::F32, _) => con_entero!(a, D => modo!(f32, D)),
        (K::F64, _) => con_entero!(a, D => modo!(f64, D)),
        (_, K::F32) => con_entero!(de, S => nucleo::<Cast<S, f32, 0>>()),
        (_, K::F64) => con_entero!(de, S => nucleo::<Cast<S, f64, 0>>()),
        _ => con_entero!(de, S => con_entero!(a, D => modo!(S, D))),
    })
}

/// Nombre de la primitiva que hace `acc op x`. Sobre `bool`, `min` y `max` son `and` y `or`.
pub fn paso(op: ReduceOp, k: K) -> Option<&'static str> {
    Some(match (op, k) {
        (ReduceOp::BitAnd | ReduceOp::Min, K::Bool) => "and",
        (ReduceOp::BitOr | ReduceOp::Max, K::Bool) => "or",
        (ReduceOp::Add | ReduceOp::Mul, K::Bool) => return None,
        (ReduceOp::Add, _) => "add",
        (ReduceOp::Mul, _) => "mul",
        (ReduceOp::Min, _) => "min",
        (ReduceOp::Max, _) => "max",
        (ReduceOp::BitAnd, _) => "and",
        (ReduceOp::BitOr, _) => "or",
        (ReduceOp::BitXor, _) => "xor",
    })
}

/// Reducción de muchos valores seguidos. `libre`: el tipo permite reasociar.
pub fn reduccion(op: ReduceOp, k: K, sem: IntSem, libre: bool) -> Option<Reduce> {
    use IntSem::*;
    if k == K::Bool {
        return Some(match paso(op, k)? {
            "and" => segun_cpu!(en_orden, en_orden_avx2, bool, AndB<bool>),
            "or" => segun_cpu!(en_orden, en_orden_avx2, bool, OrB<bool>),
            _ => segun_cpu!(en_orden, en_orden_avx2, bool, XorB<bool>),
        });
    }
    if k.float() {
        return Some(con_flotante!(k, T => match (op, libre) {
            (ReduceOp::Add, true) => segun_cpu!(sin_orden, sin_orden_avx2, T, false),
            (ReduceOp::Mul, true) => segun_cpu!(sin_orden, sin_orden_avx2, T, true),
            (ReduceOp::Add, false) => segun_cpu!(en_orden, en_orden_avx2, T, AddF<T>),
            (ReduceOp::Mul, false) => segun_cpu!(en_orden, en_orden_avx2, T, MulF<T>),
            (ReduceOp::Min, _) => segun_cpu!(extremos, extremos_avx2, T, false),
            (ReduceOp::Max, _) => segun_cpu!(extremos, extremos_avx2, T, true),
            _ => return None,
        }));
    }
    Some(con_entero!(k, T => match (op, sem) {
        (ReduceOp::Add, Wrap) => segun_cpu!(en_orden, en_orden_avx2, T, AddW<T>),
        (ReduceOp::Add, Trap) => segun_cpu!(en_orden, en_orden_avx2, T, AddT<T>),
        (ReduceOp::Add, Sat) => segun_cpu!(en_orden, en_orden_avx2, T, AddS<T>),
        (ReduceOp::Mul, Wrap) => segun_cpu!(en_orden, en_orden_avx2, T, MulW<T>),
        (ReduceOp::Mul, Trap) => segun_cpu!(en_orden, en_orden_avx2, T, MulT<T>),
        (ReduceOp::Mul, Sat) => segun_cpu!(en_orden, en_orden_avx2, T, MulS<T>),
        (ReduceOp::Min, _) => segun_cpu!(en_orden, en_orden_avx2, T, MinI<T>),
        (ReduceOp::Max, _) => segun_cpu!(en_orden, en_orden_avx2, T, MaxI<T>),
        (ReduceOp::BitAnd, _) => segun_cpu!(en_orden, en_orden_avx2, T, And<T>),
        (ReduceOp::BitOr, _) => segun_cpu!(en_orden, en_orden_avx2, T, Or<T>),
        (ReduceOp::BitXor, _) => segun_cpu!(en_orden, en_orden_avx2, T, Xor<T>),
    }))
}

pub fn producto_escalar(k: K) -> Option<Escalar> {
    Some(con_flotante!(k, T => segun_cpu!(escalar, escalar_avx2, T)))
}

/// Escribe `v` en `n` posiciones seguidas de tipo `k`.
///
/// # Safety
/// `d` tiene que valer para `n` elementos de `k`.
pub unsafe fn rellena(d: *mut u8, k: K, v: u64, n: usize) {
    unsafe {
        match k.bytes() {
            1 => std::slice::from_raw_parts_mut(d, n).fill(v as u8),
            2 => std::slice::from_raw_parts_mut(d as *mut u16, n).fill(v as u16),
            4 => std::slice::from_raw_parts_mut(d as *mut u32, n).fill(v as u32),
            _ => std::slice::from_raw_parts_mut(d as *mut u64, n).fill(v),
        }
    }
}

/// Escribe `v`, `v + 1`, ... en `n` posiciones seguidas del entero `k`.
///
/// # Safety
/// `d` tiene que valer para `n` elementos de `k`.
pub unsafe fn cuenta(d: *mut u8, k: K, v: u64, n: usize) {
    macro_rules! pon {
        ($t:ty) => {
            for i in 0..n {
                unsafe { *(d as *mut $t).add(i) = (v as $t).wrapping_add(i as $t) }
            }
        };
    }
    match k.bytes() {
        1 => pon!(u8),
        2 => pon!(u16),
        4 => pon!(u32),
        _ => pon!(u64),
    }
}

/// Lee el elemento `p` de tipo `k` como registro.
///
/// # Safety
/// `p` tiene que apuntar a un valor de `k`.
pub unsafe fn lee(p: *const u8, k: K) -> u64 {
    unsafe {
        match k {
            K::Bool | K::U8 => *p as u64,
            K::I8 => (*(p as *const i8)).a(),
            K::I16 => (*(p as *const i16)).a(),
            K::U16 => (*(p as *const u16)).a(),
            K::I32 => (*(p as *const i32)).a(),
            K::U32 | K::F32 => (*(p as *const u32)).a(),
            K::I64 | K::U64 | K::F64 => *(p as *const u64),
        }
    }
}

/// Deja `v` como lo guarda un registro de tipo `k`.
pub fn normaliza(v: u64, k: K) -> u64 {
    match k {
        K::Bool => v & 1,
        K::I8 => i8::de(v).a(),
        K::I16 => i16::de(v).a(),
        K::I32 => i32::de(v).a(),
        K::U8 => u8::de(v).a(),
        K::U16 => u16::de(v).a(),
        K::U32 | K::F32 => u32::de(v).a(),
        K::I64 | K::U64 | K::F64 => v,
    }
}
