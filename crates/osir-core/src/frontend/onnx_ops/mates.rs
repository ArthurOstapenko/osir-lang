//! Funciones matemáticas escritas con sumas, productos y raíces, para que el bucle se vectorice.
//!
//! Con `--contract=ieee754` las primitivas `exp`, `log` y `pow` llaman a la biblioteca del
//! sistema, elemento a elemento. Aquí no hay llamadas ni saltos. En `f32` lo difícil se hace en
//! `f64` y se redondea al final.

use super::expr::{Bin, Ex, Ty, k, u};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, LOG2_E, SQRT_2};

const ERFCX: [f64; 19] = [0.21394805165754224, -0.15798058438192222, 0.044997215170417854, -0.009374321292745007, 0.0012493997403415383, -5.053711123094639e-05, -1.4819868090781433e-05, 1.988754195776475e-06, 2.3120305031652862e-07, -5.142625062678651e-08, -6.157032317867266e-09, 1.3421600412149654e-09, 2.522377148080787e-10, -9.152919401791961e-11, -3.045760769565666e-11, 3.944036019672179e-11, 1.3502769668486215e-11, -9.753335429300983e-12, -3.339998352922961e-12];

/// Polinomio con los coeficientes de menor a mayor grado.
fn poli(x: Ex, c: &[f64]) -> Ex {
    let mut it = c.iter().rev();
    let mut r = x.k(*it.next().unwrap());
    for &q in it {
        r = r.fma(x, x.k(q));
    }
    r
}

fn f64_(x: Ex) -> Ex {
    x.como(Ty::F64)
}

/// `f` calculada en `f64`, para `f32` y `f64`.
fn en_f64(x: Ex, f: impl Fn(Ex) -> Ex) -> Ex {
    let t = x.ty();
    f(f64_(x)).como(t)
}

/// `2^n`, con `n` entero entre −1022 y 1023 (−126 y 127 en `f32`).
fn dos_a_la(n: Ex) -> Ex {
    let t = n.ty();
    let (i, sesgo, m) = if t == Ty::F32 { (Ty::I32, 127.0, 23) } else { (Ty::I64, 1023.0, 52) };
    (n.satura(i) + k(i, sesgo)).shl(m).como(t.uint()).de_bits(t)
}

pub fn exp(x: Ex) -> Ex {
    // Más allá, el resultado ya es infinito o cero. Un NaN no cumple ninguna y sigue siéndolo.
    let (tope, fondo) = if x.ty() == Ty::F32 { (89.0, -104.0) } else { (710.0, -746.0) };
    exp_acotado(x.min(x.k(tope)).max(x.k(fondo)), true)
}

/// `e^x` con `x` ≤ 0.
pub fn exp_baja(x: Ex) -> Ex {
    exp_acotado(x.max(x.k(if x.ty() == Ty::F32 { -104.0 } else { -746.0 })), false)
}

/// `e^y` cuando ya se sabe que `y` está entre −104 y 89 (−746 y 710 en `f64`), o es un NaN. Si no
/// `sube`, `y` no pasa de 0.
fn exp_acotado(y: Ex, sube: bool) -> Ex {
    if y.ty() == Ty::F64 {
        let n = (y * LOG2_E + 0.5).suelo();
        let r = n.fma(y.k(-6.931_471_803_691_238e-1), y);
        let r = n.fma(y.k(-1.908_214_929_270_587_7e-10), r);
        let mut c = [1.0; 14];
        for i in 1..14 {
            c[i] = c[i - 1] / i as f64;
        }
        // En dos pasos: `2^n` puede no caber aunque el resultado sí.
        let a = (n * 0.5).suelo();
        return poli(r, &c) * dos_a_la(a) * dos_a_la(n - a);
    }
    // Al sumar 1,5·2²³ el producto se redondea a un entero, que queda en los bits bajos.
    let g = 12_582_912.0;
    let b = y.fma(y.k(LOG2_E), y.k(g));
    let n = b - g;
    let r = n.fma(y.k(-0.693_145_751_953_125), y);
    let r = n.fma(y.k(-1.428_606_765_330_187e-6), r);
    let p = poli(r, &[1.0, 1.0, 0.5, 0.166_665_181_517_601, 4.166_620_224_714_279e-2, 8.368_969_894_945_621e-3, 1.395_063_009_113_073_3e-3]);
    // `2^n` puede no caber aunque el resultado sí: lo que pasa de ±126 va en otro factor.
    let e = b.a_bits().shl(23).como(Ty::I32);
    let u = e.max(k(Ty::I32, f64::from(-126 << 23)));
    let u = if sube { u.min(k(Ty::I32, f64::from(126 << 23))) } else { u };
    let uno = k(Ty::I32, f64::from(0x3f80_0000));
    let pot = |e: Ex| (e + uno).como(Ty::U32).de_bits(Ty::F32);
    p * pot(u) * pot(e - u)
}

pub fn ln(x: Ex) -> Ex {
    let t = x.ty();
    let f32_ = t == Ty::F32;
    let (i, m, base, medio, chico) = if f32_ { (Ty::I32, 23, 127.0, 0x3f35_04f3u64, 1.175_494_350_822_287_5e-38) } else { (Ty::I64, 52, 1023.0, 0x3fe6_a09e_667f_3bcd, 2.225_073_858_507_201_4e-308) };
    // Los subnormales se escalan antes.
    let sub = x.lt(x.k(chico));
    let esc = if f32_ { 8_388_608.0 } else { 4_503_599_627_370_496.0 };
    let y = sub.si(x * esc, x);
    let ib = y.a_bits();
    let d = super::expr::cte(t.uint(), medio);
    let ix = (ib - d).como(i);
    let e = ix.shr(m);
    let _ = base;
    let z = (ib - e.shl(m).como(t.uint())).de_bits(t);
    let e = e.como(t) - sub.si(x.k(f64::from(m)), x.k(0.0));
    let f = z - 1.0;
    let r = if f32_ {
        let z = f * f;
        let p = poli(f, &[3.333_333_117_4e-1, -2.499_999_399_3e-1, 2.000_071_476_5e-1, -1.666_805_766_5e-1, 1.424_932_278_7e-1, -1.242_014_084_6e-1, 1.167_699_874e-1, -1.151_461_031e-1, 7.037_683_629_2e-2]);
        let y = z.fma(z.k(-0.5), (f * z).fma(p, e * -2.121_944_4e-4));
        e.fma(e.k(0.693359375), f + y)
    } else {
        let s = f / (f + 2.0);
        let z = s * s;
        let r = z * poli(z, &[6.666_666_666_666_735e-1, 3.999_999_999_940_942e-1, 2.857_142_874_366_239e-1, 2.222_219_843_214_978_4e-1, 1.818_357_216_161_805e-1, 1.531_383_769_920_937_3e-1, 1.479_819_860_511_658_6e-1]);
        let h = f * f * 0.5;
        e * 6.931_471_803_691_238e-1 - ((h - (s * (h + r) + e * 1.908_214_929_270_587_7e-10)) - f)
    };
    let inf = x.k(f64::INFINITY);
    let r = x.igual(x.k(0.0)).si(-inf, r);
    let r = x.lt(x.k(0.0)).si(x.k(f64::NAN), r);
    // Un infinito o un NaN se quedan como están.
    x.lt(inf).si(r, x)
}

/// Al entero más cercano; en el empate, al par.
pub fn redondea_par(x: Ex) -> Ex {
    // Al sumarle `2^bits`, lo que hay detrás de la coma no cabe y se redondea al par más cercano.
    // Lo que ya es mayor no tiene nada detrás de la coma, y un NaN o un infinito se quedan igual.
    let g = if x.ty() == Ty::F64 { 4_503_599_627_370_496.0 } else { 8_388_608.0 };
    let a = x.abs();
    a.lt(a.k(g)).si(con_signo((a + g) - g, x), x)
}

/// Hasta dónde vale la reducción rápida: más allá, `x − n·π/2` pierde cifras.
pub fn tope_angulo(t: Ty) -> f64 {
    if t == Ty::F64 { 1_048_576.0 } else { 100_000.0 }
}

/// El resto de `x` entre `π/2`, en `[-π/4, π/4]`, y los bits del cociente, para `f32`.
fn resto32(x: Ex) -> (Ex, Ex) {
    let g = 12_582_912.0;
    let b = x.fma(x.k(1.0 / FRAC_PI_2), x.k(g));
    let n = b - g;
    let r = n.fma(x.k(-1.570_796_370_506_286_6), x);
    let r = n.fma(x.k(4.371_139_000_186_241e-8), r);
    (n.fma(x.k(1.715_124_917_188_457_8e-15), r), b.a_bits())
}

/// Seno (`corre` = 0) o coseno (1) en `f32`, hasta [`tope_angulo`].
fn seno32(x: Ex, corre: u32) -> Ex {
    let (r, q) = resto32(x);
    let q = q + k(Ty::U32, f64::from(corre));
    let z = r * r;
    let s = (r * z).fma(poli(z, &[-0.166_666_537_523_269_65, 8.332_118_391_990_662e-3, -1.950_906_298_588_961_4e-4]), r);
    let c = (z * z).fma(poli(z, &[4.166_664_555_668_831e-2, -1.388_728_851_452_469_8e-3, 2.442_921_140_755_061e-5]), z.fma(z.k(-0.5), z.k(1.0)));
    let uno = k(Ty::U32, 1.0);
    let v = (q & uno).igual(uno).si(c, s);
    // El signo es el segundo bit del cuadrante.
    (v.a_bits().bin(Bin::Xor, (q & k(Ty::U32, 2.0)).shl(30))).de_bits(Ty::F32)
}

/// Seno y coseno a la vez, con la reducción a `[-π/4, π/4]` en `f64`.
fn seno_coseno(x: Ex) -> (Ex, Ex) {
    let n = redondea_cerca(x * (1.0 / FRAC_PI_2));
    let r = n.fma(x.k(-FRAC_PI_2), x);
    let r = n.fma(x.k(-6.123_233_995_736_766e-17), r);
    let r = n.fma(x.k(1.497_384_904_859_169_8e-33), r);
    por_cuadrante(r, n - (n * 0.25).suelo() * 4.0)
}

fn por_cuadrante(r: Ex, q: Ex) -> (Ex, Ex) {
    let z = r * r;
    let s = r + r * z * poli(z, &[-1.666_666_666_666_663_2e-1, 8.333_333_333_322_49e-3, -1.984_126_982_985_795e-4, 2.755_731_370_707_007e-6, -2.505_076_025_340_686_3e-8, 1.589_690_995_211_55e-10]);
    let c = 1.0 - z * 0.5 + z * z * poli(z, &[4.166_666_666_666_66e-2, -1.388_888_888_887_411e-3, 2.480_158_728_947_673e-5, -2.755_731_435_139_066_3e-7, 2.087_572_321_298_175e-9, -1.135_964_755_778_819_5e-11]);
    let (uno, dos, tres) = (q.igual(q.k(1.0)), q.igual(q.k(2.0)), q.igual(q.k(3.0)));
    let (a, b) = ((uno | tres).si(c, s), (uno | tres).si(s, c));
    // Con el signo en los bits: cambiarlo con `-` impide vectorizar tras una `fma`.
    let pon = |x: Ex, si: Ex| (x.a_bits().bin(Bin::Xor, si.si(u(1 << 63), u(0)))).de_bits(Ty::F64);
    (pon(a, dos | tres), pon(b, uno | dos))
}

/// Los bits de `2/π` tras la coma, de 32 en 32, con dos palabras de ceros delante.
const DOS_ENTRE_PI: [u64; 42] = [
    0, 0, 0xa2f9_836e, 0x4e44_1529, 0xfc27_57d1, 0xf534_ddc0, 0xdb62_9599, 0x3c43_9041, 0xfe51_63ab, 0xdebb_c561, 0xb724_6e3a, 0x424d_d2e0, 0x0649_2eea, 0x09d1_921c, 0xfe1d_eb1c, 0xb129_a73e, 0xe882_35f5,
    0x2ebb_4484, 0xe99c_7026, 0xb45f_7e41, 0x3991_d639, 0x8353_39f4, 0x9c84_5f8b, 0xbdf9_283b, 0x1ff8_97ff, 0xde05_980f, 0xef2f_118b, 0x5a0a_6d1f, 0x6d36_7ecf, 0x27cb_09b7, 0x4f46_3f66, 0x9e5f_ea2d,
    0x7527_bac7, 0xebe5_f17b, 0x3d07_39f7, 0x8a52_92ea, 0x6bfb_5fb1, 0x1f8d_5d08, 0x5603_3046, 0xfc7b_6bab, 0xf0cf_bc20, 0x9af4_361d,
];

/// Seno y coseno de cualquier número, por grande que sea: `x·2/π` con los bits de `2/π` que
/// cuentan, en enteros (Payne y Hanek).
fn seno_coseno_enorme(x: Ex) -> (Ex, Ex) {
    let b = x.abs().a_bits();
    let e = b.shr(52);
    let m = (b & u((1 << 52) - 1)) | u(1 << 52);
    // `x = m·2^(e − 1075)`, así que los `e − 1077` primeros bits de `2/π` dan múltiplos de 4 y
    // sobran. Con los ceros de delante vale también para `e` desde 1013.
    let s = e.max(u(1013)) - u(1013);
    let t = super::expr::trozo(super::expr::Trozo { ty: Ty::U64, n: 42, cte: Some(std::rc::Rc::new(DOS_ENTRE_PI.to_vec())) });
    let (w, c) = (s / u(32), s % u(32));
    let palabra = |i: u64| super::expr::lee(t, (w + u(i)).min(u(41)));
    let bajos = u(0xffff_ffff);
    // Seis palabras desde ese bit, y por `m`, sin lo que pase de la primera.
    let v: Vec<Ex> = (0..7).map(palabra).collect();
    let v: Vec<Ex> = (0..6).map(|i| ((v[i].bin(Bin::Shl, u(32)) | v[i + 1]).bin(Bin::Shr, u(32) - c)) & bajos).collect();
    let (ml, mh) = (m & bajos, m.shr(32));
    let mut p = [u(0); 6];
    let mut lleva = u(0);
    for i in (0..6).rev() {
        // Columna `i`: lo bajo de `v[i]·ml` y `v[i+1]·mh`, y lo alto de la anterior.
        let a = v[i] * ml;
        let z = if i + 1 < 6 { v[i + 1] * mh } else { u(0) };
        let s = (a & bajos) + (z & bajos) + (lleva & bajos);
        p[i] = s & bajos;
        lleva = a.shr(32) + z.shr(32) + s.shr(32) + lleva.shr(32);
    }
    // `p` es la parte decimal de `x·2/π/4`: los dos primeros bits son el cuadrante.
    let (alto, medio) = (p[0].shl(32) | p[1], p[2].shl(32) | p[3]);
    let q = (alto + u(1 << 61)).shr(62);
    let resto = (alto.shl(2) | medio.shr(62)).como(Ty::I64);
    let f = |x: Ex| x.como(Ty::F64);
    let r = f(resto) * 2f64.powi(-64) + f(medio.shl(2)) * 2f64.powi(-128);
    let r = r * FRAC_PI_2;
    let (s, c) = por_cuadrante(r, f(q));
    let n = x.k(f64::NAN);
    let raro = x.es_nan() | x.es_inf();
    let neg = x.lt(x.k(0.0));
    (raro.si(n, neg.si(-s, s)), raro.si(n, c))
}

/// La función `n` de cualquier número; más lenta que `sin`, `cos` y `tan`.
pub fn trigonometrica(x: Ex, n: &str) -> Ex {
    en_f64(x, |x| {
        let l = x.k(tope_angulo(Ty::F64));
        let (s, c) = seno_coseno(x);
        let (s2, c2) = seno_coseno_enorme(x);
        let g = x.abs().le(l);
        let (s, c) = (g.si(s, s2), g.si(c, c2));
        match n {
            "Sin" => x.igual(x.k(0.0)).si(x, s),
            "Cos" => c,
            _ => x.igual(x.k(0.0)).si(x, s / c),
        }
    })
}

fn redondea_cerca(x: Ex) -> Ex {
    (x + 0.5).suelo()
}

pub fn sin(x: Ex) -> Ex {
    if x.ty() == Ty::F32 {
        return seno32(x, 0);
    }
    // El seno de −0 es −0.
    en_f64(x, |x| x.igual(x.k(0.0)).si(x, seno_coseno(x).0))
}
pub fn cos(x: Ex) -> Ex {
    if x.ty() == Ty::F32 {
        return seno32(x, 1);
    }
    en_f64(x, |x| seno_coseno(x).1)
}
pub fn tan(x: Ex) -> Ex {
    en_f64(x, |x| {
        let (s, c) = seno_coseno(x);
        x.igual(x.k(0.0)).si(x, s / c)
    })
}

fn atan64(x: Ex) -> Ex {
    let a = x.abs();
    // `atan(a) = π/2 − atan(1/a)` y `atan(b) = π/4 + atan((b − 1)/(b + 1))`.
    let g = a.gt(a.k(1.0));
    let b = g.si(1.0 / a, a);
    let h = b.gt(b.k(SQRT_2 - 1.0));
    let t = h.si((b - 1.0) / (b + 1.0), b);
    let z = t * t;
    let p = poli(
        z,
        &[
            3.333_333_333_333_293e-1,
            -1.999_999_999_987_648_3e-1,
            1.428_571_427_250_346_6e-1,
            -1.111_111_040_546_235_6e-1,
            9.090_887_133_436_507e-2,
            -7.691_876_205_044_83e-2,
            6.661_073_137_387_531e-2,
            -5.833_570_133_790_573e-2,
            4.976_877_994_615_932_4e-2,
            -3.653_157_274_421_691_6e-2,
            1.628_582_011_536_578_2e-2,
        ],
    );
    let r = t - t * z * p;
    let r = h.si(r + FRAC_PI_4, r);
    let r = g.si(FRAC_PI_2 - r, r);
    let r = a.es_inf().si(r.k(FRAC_PI_2), r);
    con_signo(r, x)
}

/// `|r|` con el signo de `x`, también el de −0.
fn con_signo(r: Ex, x: Ex) -> Ex {
    let t = x.ty();
    let s = x.a_bits() & super::expr::cte(t.uint(), 1 << (t.bits() - 1));
    (r.abs().a_bits() | s).de_bits(t)
}

pub fn atan(x: Ex) -> Ex {
    if x.ty() == Ty::F32 {
        let a = x.abs();
        let g = a.gt(a.k(1.0));
        let t = g.si(-1.0 / a, a);
        let z = t * t;
        let p = poli(z, &[-0.333_331_525_325_775_15, 0.199_937_731_027_603_15, -0.142_110_541_462_898_25, 0.106_659_978_628_158_57, -7.552_200_555_801_392e-2, 4.321_169_480_681_419_4e-2, -1.636_782_474_815_845_5e-2, 2.920_666_476_711_631e-3]);
        let r = (t * z).fma(p, t);
        // `π/2` en dos partes, para no perder el último bit.
        return con_signo(g.si((r + -4.371_139_000_186_241e-8) + 1.570_796_370_506_286_6, r), x);
    }
    en_f64(x, atan64)
}
pub fn asin(x: Ex) -> Ex {
    en_f64(x, |x| atan64(x / ((1.0 - x) * (1.0 + x)).raiz()))
}
pub fn acos(x: Ex) -> Ex {
    en_f64(x, |x| atan64(((1.0 - x) / (1.0 + x)).raiz()) * 2.0)
}

/// `e^x − 1` sin perder cifras cerca de cero.
pub fn expm1(x: Ex) -> Ex {
    let f32_ = x.ty() == Ty::F32;
    en_f64(x, |x| {
        let u = exp(x);
        let r = if f32_ {
            // De sobra en `f64`, salvo muy cerca de cero, donde el primer término basta.
            x.abs().lt(x.k(1e-5)).si(x + x * x * 0.5, u - 1.0)
        } else {
            let m = u - 1.0;
            let l = m * (x / ln(u));
            let l = m.igual(x.k(-1.0)).si(m, l);
            u.igual(x.k(1.0)).si(x, u.es_inf().si(u, l))
        };
        x.igual(x.k(0.0)).si(x, r)
    })
}

/// `ln(1 + x)` sin perder cifras cerca de cero.
pub fn log1p(x: Ex) -> Ex {
    en_f64(x, |x| {
        let u = x + 1.0;
        let r = ln(u) * (x / (u - 1.0));
        let r = u.igual(x.k(1.0)).si(x, r);
        x.es_inf().si(ln(u), x.igual(x.k(-1.0)).si(x.k(f64::NEG_INFINITY), r))
    })
}

pub fn sinh(x: Ex) -> Ex {
    en_f64(x, |x| {
        let a = x.abs();
        // Con la mitad del exponente: `e^a` puede no caber cuando el resultado sí.
        let g = a.gt(a.k(20.0));
        let w = exp(a * 0.5);
        let t = expm1(g.si(a.k(1.0), a));
        con_signo(g.si(w * 0.5 * w, (t + t / (t + 1.0)) * 0.5), x)
    })
}
pub fn cosh(x: Ex) -> Ex {
    en_f64(x, |x| {
        let w = exp(x.abs() * 0.5);
        w * 0.5 * w + 0.5 / w / w
    })
}
pub fn tanh(x: Ex) -> Ex {
    if x.ty() == Ty::F64 {
        let a = x.abs();
        let a = a.gt(a.k(22.0)).si(a.k(22.0), a);
        let t = expm1(a * 2.0);
        return con_signo(t / (t + 2.0), x);
    }
    // Cociente de polinomios, con error de 5,5 ulp como mucho. Divididos entre el término
    // independiente del segundo: con un número casi nulo, `x · 4,9e-3` perdería cifras.
    // En `l` el cociente da justo 1. Más allá, el error es de 4 ulp como mucho.
    let l = 8.043_875;
    let y = x.min(x.k(l)).max(x.k(-l));
    let z = y * y;
    let p = y * poli(z, &[0.9999998719479379, 0.1302255336823433, 0.0030360983153184112, 1.0467499187504161e-05, -1.7583789182401143e-08, 4.087417207402143e-11, -5.6416762410444755e-14]);
    let q = poli(z, &[1.0, 0.46355838509634517, 0.024222763997786688, 0.00024486609330362513]);
    p / q
}
pub fn asinh(x: Ex) -> Ex {
    en_f64(x, |x| {
        let a = x.abs();
        let g = a.gt(a.k(1e100));
        let b = g.si(a.k(1.0), a);
        let r = log1p(b + b * b / (1.0 + (b * b + 1.0).raiz()));
        con_signo(g.si(ln(a) + LN_2, r), x)
    })
}
pub fn acosh(x: Ex) -> Ex {
    en_f64(x, |x| {
        let g = x.gt(x.k(1e100));
        let t = g.si(x.k(1.0), x) - 1.0;
        let r = g.si(ln(x) + LN_2, log1p(t + (t * 2.0 + t * t).raiz()));
        x.lt(x.k(1.0)).si(x.k(f64::NAN), r)
    })
}
pub fn atanh(x: Ex) -> Ex {
    en_f64(x, |x| {
        let a = x.abs();
        con_signo_nan(log1p(a * 2.0 / (1.0 - a)) * 0.5, x)
    })
}
fn con_signo_nan(r: Ex, x: Ex) -> Ex {
    x.lt(x.k(0.0)).si(-r, x.igual(x.k(0.0)).si(x, r))
}

pub fn erf(x: Ex) -> Ex {
    let a = x.abs();
    if x.ty() == Ty::F32 {
        let s = x * x;
        let q = poli(s, &[0.128_379_151_225_090_03, -0.376_125_574_111_938_5, 0.112_825_244_665_145_87, -2.679_395_489_394_664_8e-2, 5.035_872_105_509_043e-3, -6.222_421_652_637_422e-4]);
        let cerca = q.fma(x, x);
        // Más allá de 4 ya redondea a 1, y el polinomio no vale: el exponente, −15,06, tampoco baja más.
        let b = a.min(a.k(4.0));
        let q = poli(b, &[-1.335_702_836_513_519_3e-4, -1.127_936_124_801_635_7, -0.636_737_167_835_235_6, -0.104_327_544_569_969_18, 2.242_023_870_348_930_4e-2, -3.092_297_818_511_724_5e-3, 2.009_968_739_002_943e-4]);
        let lejos = con_signo(1.0 - exp_acotado(q, false), x);
        // Un NaN no es menor que nada: se queda en `lejos`, y ahí hay que devolverlo.
        return a.lt(a.k(0.875)).si(cerca, x.es_nan().si(x, lejos));
    }
    let s = x * x;
    let mut c = [std::f64::consts::FRAC_2_SQRT_PI; 17];
    let mut f = std::f64::consts::FRAC_2_SQRT_PI;
    for (n, c) in c.iter_mut().enumerate() {
        if n > 0 {
            f /= -(n as f64);
        }
        *c = f / (2 * n + 1) as f64;
    }
    let cerca = x * poli(s, &c);
    let b = a.gt(a.k(6.0)).si(a.k(6.0), a);
    let t = (b - 2.5) / (b + 2.5);
    let (lo, hi) = (-1.5 / 3.5, 3.5 / 8.5);
    let v = (t * 2.0 - (lo + hi)) * (1.0 / (hi - lo));
    let lejos = con_signo(1.0 - exp(-(b * b)) * poli(v, &ERFCX), x);
    a.gt(a.k(1.0)).si(x.es_nan().si(x, lejos), cerca)
}

pub fn sigmoide(x: Ex) -> Ex {
    // Con `e^(−|x|)` no se desborda nada, y muy por debajo de cero no pierde cifras.
    let e = exp_baja(-x.abs());
    x.lt(x.k(0.0)).si(e, x.k(1.0)) / (e + 1.0)
}

/// `ln(1 + e^x)` sin que se desborde.
pub fn softplus(x: Ex) -> Ex {
    let t = x.ty();
    let m = x.max(x.k(0.0));
    let e = exp(-x.abs());
    if t != Ty::F32 {
        return m + log1p(e);
    }
    // Lo que se pierde al sumar 1 se recupera después: `ln(1 + e) = ln(u) + (e − (u − 1))/u`.
    let u = e + 1.0;
    m + (ln(u) + (e - (u - 1.0)) / u)
}

/// `x^y`. Los exponentes corrientes se hacen con productos y raíces.
pub fn pow(x: Ex, y: Ex) -> Ex {
    if let Some(b) = y.bits_cte()
        && y.ty().flotante()
    {
        let v = super::expr::a_f64(y.ty(), b);
        let c = x * x;
        match v {
            0.0 => return x.k(1.0),
            1.0 => return x,
            2.0 => return c,
            3.0 => return c * x,
            4.0 => return c * c,
            0.5 => return x.igual(x.k(f64::NEG_INFINITY)).si(x.k(f64::INFINITY), (x + 0.0).raiz()),
            -1.0 => return 1.0 / x,
            -2.0 => return 1.0 / c,
            _ => {}
        }
    }
    x.bin(super::expr::Bin::Pow, y)
}

pub fn gelu(x: Ex, tangente: bool) -> Ex {
    if tangente {
        let c = (2.0f64 / std::f64::consts::PI).sqrt();
        return x * 0.5 * (tanh((x + x * x * x * 0.044715) * c) + 1.0);
    }
    x * 0.5 * (erf(x * (1.0 / SQRT_2)) + 1.0)
}
