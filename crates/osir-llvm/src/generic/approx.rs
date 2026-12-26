//! `exp`, `log` y `pow` con `approx(eps)`: polinomios sin saltos, en IR normal, que LLVM
//! vectoriza. El grado sale de `eps`. Con un `eps` más fino que lo que da la aritmética
//! del tipo, o con `ieee754`, se llama a la biblioteca de C.
//!
//! Los casos especiales (NaN, infinitos, ceros, subnormales y signos de `pow`) son los de
//! C99. No llevan banderas rápidas: el resultado no depende de cómo se vectorice.
//!
//! Los coeficientes son minimax (Remez) y su error está medido con 50 cifras.

use super::*;

/// `exp(r)` con `|r| <= ln2/2`: error relativo máximo y coeficientes, del menor grado al mayor.
const EXP: &[(f64, &[f64])] = &[
    (2.59e-06, &[0.9999992612416984, 0.9999634035688517, 0.500043590070388, 0.16790908563552423, 0.04145859624513062]),
    (7.49e-08, &[1.0000000716585769, 0.9999996919889361, 0.49998894834297003, 0.16667574669036855, 0.04191538338073017, 0.008297660471418427]),
    (1.86e-09, &[1.000000000553734, 1.0000000363278903, 0.4999999208143753, 0.1666642015877991, 0.04166822539890998, 0.008374816440806006, 0.0013836851842428518]),
    (4.02e-11, &[0.9999999999616798, 1.0000000002429876, 0.5000000104542288, 0.16666665126519112, 0.041666225411883494, 0.008333561042759516, 0.0013948184074848258, 0.0001977519114953087]),
    (7.75e-13, &[0.9999999999997629, 0.9999999999806195, 0.5000000000617492, 0.1666666688546804, 0.0416666642226276, 0.008333267028431953, 0.0013889178335523302, 0.00019915423743318273, 2.472733524453165e-05]),
    (1.34e-14, &[1.0000000000000127, 0.9999999999998929, 0.49999999999457945, 0.16666666667825875, 0.04166666703248184, 0.008333333003083448, 0.0013888802825881522, 0.00019841596150943432, 2.4884011360842345e-05, 2.7482267494726725e-06]),
    (2.12e-16, &[1.0, 1.0000000000000064, 0.4999999999999729, 0.1666666666655772, 0.04166666666842463, 0.008333333384672027, 0.0013888888499391076, 0.00019841171377511977, 2.480191748566076e-05, 2.763977066994747e-06, 2.748850267222155e-07]),
    (3.05e-18, &[1.0, 1.0, 0.5000000000000018, 0.1666666666666617, 0.041666666666492776, 0.008333333333559246, 0.0013888888951222277, 0.00019841269432729889, 2.480148652251326e-05, 2.7557622488242996e-06, 2.76322930562108e-07, 2.499431766921137e-08]),
];
/// `(log(1+f) - f) / f²` con `1+f` entre `√½` y `√2`.
const LOG: &[(f64, &[f64])] = &[
    (8.45e-06, &[-0.49991740939103807, 0.33274029823958406, -0.25387958028517027, 0.2192812463001294, -0.14216121443262464]),
    (1.31e-06, &[-0.5000084838941167, 0.33319220191640464, -0.24919067256580074, 0.2044914235253997, -0.1858757948782973, 0.11949332264968228]),
    (1.79e-07, &[-0.5000032342524328, 0.3333471503572436, -0.24971229168584563, 0.19906878541672776, -0.1724321237840163, 0.1618053635254972, -0.10082460386571362]),
    (3.00e-08, &[-0.49999991615164513, 0.3333395024574257, -0.2500175460412611, 0.1996207048768336, -0.1657051854878186, 0.14917999121251155, -0.1430747720841194, 0.08734734506963773]),
];
/// `(log(1+f) - 2s) / s³` en función de `s²`, con `s = f / (2+f)`.
const ATANH: &[(f64, &[f64])] = &[
    (1.46e-07, &[0.6665561970447802, 0.4120212081330048]),
    (8.04e-10, &[0.6666677611701898, 0.3997756947674889, 0.29871072356699163]),
    (4.76e-12, &[0.6666666564822148, 0.40000334640956925, 0.2853733969149647, 0.2358161886841459]),
    (2.95e-14, &[0.6666666667577289, 0.3999999563117499, 0.28572108192751605, 0.22176227994571399, 0.19583600822803782]),
    (1.88e-16, &[0.6666666666658745, 0.40000000052164303, 0.2857141714634346, 0.2222337059050272, 0.18123675291111965, 0.16819457743677557]),
];

/// ¿Hay `fma` en una instrucción?
fn has_fma() -> bool {
    if crate::arch::is_x86_64() {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("fma");
    }
    crate::arch::is_aarch64()
}

/// `ln2` en dos partes. La alta tiene ceros al final: por un exponente es exacta.
fn ln2(double: bool) -> (f64, f64) {
    let high = if double { f64::from_bits(0x3FE6_2E42_FEE0_0000) } else { 0.693145751953125 };
    // Lo que falta de 0,693147180559945309417.
    (high, if double { 1.9082149292705877e-10 } else { 1.4286068203094172e-6 })
}

/// El polinomio de menor grado con error relativo de `eps` o menos.
fn pick(table: &'static [(f64, &'static [f64])], eps: f64) -> Option<&'static [f64]> {
    table.iter().find(|(e, _)| *e <= eps).map(|(_, c)| *c)
}

/// Función LLVM en construcción sobre `float` o `double`.
struct Fun {
    double: bool,
    /// Elementos por valor: con más de uno, todo son vectores.
    lanes: u32,
    out: String,
    n: u32,
}

impl Fun {
    fn put(&mut self, code: String) -> String {
        self.n += 1;
        let _ = writeln!(self.out, "  %t{} = {code}", self.n);
        format!("%t{}", self.n)
    }

    fn wide(&self, ty: &str) -> String {
        if self.lanes == 1 { ty.into() } else { format!("<{} x {ty}>", self.lanes) }
    }

    fn ty(&self) -> String {
        self.wide(if self.double { "double" } else { "float" })
    }

    fn int(&self) -> String {
        self.wide(if self.double { "i64" } else { "i32" })
    }

    fn mask_ty(&self) -> String {
        self.wide("i1")
    }

    /// Sufijo de los intrínsecos.
    fn sfx(&self) -> String {
        let t = if self.double { "f64" } else { "f32" };
        if self.lanes == 1 { t.into() } else { format!("v{}{t}", self.lanes) }
    }

    /// Un literal en todos los elementos.
    fn all(&self, ty: &str, v: impl fmt::Display) -> String {
        if self.lanes == 1 { v.to_string() } else { format!("<{}>", vec![format!("{ty} {v}"); self.lanes as usize].join(", ")) }
    }

    /// Constante del tipo, redondeada a él.
    fn k(&self, v: f64) -> String {
        let bits = if self.double { v } else { v as f32 as f64 }.to_bits();
        self.all(if self.double { "double" } else { "float" }, format!("0x{bits:016X}"))
    }

    /// Constante entera del mismo ancho.
    fn ki(&self, v: i64) -> String {
        if self.double { self.all("i64", v) } else { self.all("i32", v as i32) }
    }

    fn bin(&mut self, op: &str, a: &str, b: &str) -> String {
        let t = self.ty();
        self.put(format!("{op} {t} {a}, {b}"))
    }

    fn ibin(&mut self, op: &str, a: &str, b: impl fmt::Display) -> String {
        let (t, b) = (self.int(), b.to_string());
        // Con vectores, un literal va en todos los elementos.
        let b = b.parse::<i64>().map_or(b, |v| self.ki(v));
        self.put(format!("{op} {t} {a}, {b}"))
    }

    fn fma(&mut self, a: &str, b: &str, c: &str) -> String {
        let (t, s) = (self.ty(), self.sfx());
        self.put(format!("call {t} @llvm.fma.{s}({t} {a}, {t} {b}, {t} {c})"))
    }

    fn cmp(&mut self, pred: &str, a: &str, b: &str) -> String {
        let t = self.ty();
        self.put(format!("fcmp {pred} {t} {a}, {b}"))
    }

    fn pick(&mut self, c: &str, a: &str, b: &str) -> String {
        let (t, m) = (self.ty(), self.mask_ty());
        self.put(format!("select {m} {c}, {t} {a}, {t} {b}"))
    }

    fn bits(&mut self, x: &str) -> String {
        let (t, i) = (self.ty(), self.int());
        self.put(format!("bitcast {t} {x} to {i}"))
    }

    /// `v` donde se cumple `c`, y cero donde no.
    fn mask(&mut self, c: &str, v: i64) -> String {
        let (i, m, v, zero) = (self.int(), self.mask_ty(), self.ki(v), self.ki(0));
        self.put(format!("select {m} {c}, {i} {v}, {i} {zero}"))
    }

    fn float(&mut self, x: &str) -> String {
        let (t, i) = (self.ty(), self.int());
        self.put(format!("bitcast {i} {x} to {t}"))
    }

    fn horner(&mut self, x: &str, c: &[f64]) -> String {
        let mut p = self.k(c[c.len() - 1]);
        for k in c[..c.len() - 1].iter().rev() {
            let k = self.k(*k);
            p = self.fma(&p, x, &k);
        }
        p
    }

    /// El mismo polinomio por parejas: una cuenta más y la mitad de pasos en cadena, que son
    /// los que mandan cuando una vuelta no llena la CPU.
    fn estrin(&mut self, x: &str, c: &[f64]) -> String {
        let mut terms: Vec<String> = c.iter().map(|&k| self.k(k)).collect();
        let mut power = x.to_string();
        while terms.len() > 1 {
            terms = terms.chunks(2).map(|t| if let [low, high] = t { self.fma(high, &power, low) } else { t[0].clone() }).collect();
            if terms.len() > 1 {
                power = self.bin("fmul", &power, &power);
            }
        }
        terms.swap_remove(0)
    }

    /// `exp(x)`. Fuera de `[lo, hi]` el resultado ya es cero o infinito.
    fn exp(&mut self, x: &str, c: &[f64], (lo, hi): (f64, f64)) -> String {
        let (lo, hi) = (self.k(lo), self.k(hi));
        let under = self.cmp("olt", x, &lo);
        let x = self.pick(&under, &lo, x);
        let over = self.cmp("ogt", &x, &hi);
        let x = self.pick(&over, &hi, &x);
        // `n = round(x / ln2)`: al sumar `1.5 · 2^p` queda en los bits bajos.
        let (magic, one, bias) = if self.double { (6755399441055744.0, 52, 1023i64) } else { (12582912.0, 23, 127) };
        let (m, inv) = (self.k(magic), self.k(std::f64::consts::LOG2_E));
        let t = self.fma(&x, &inv, &m);
        let kd = self.bin("fsub", &t, &m);
        // ln2 en dos partes; `kd` por la alta es exacto.
        let (h, l) = ln2(self.double);
        let (h, l) = (self.k(-h), self.k(-l));
        let r = self.fma(&kd, &h, &x);
        let r = self.fma(&kd, &l, &r);
        let p = self.horner(&r, c);
        let bits = self.bits(&t);
        let base = if self.double { magic.to_bits() as i64 } else { (magic as f32).to_bits() as i64 };
        // `2^n` en dos factores: así llegan bien los subnormales y el infinito.
        let e = self.ibin("sub", &bits, base - 2 * bias);
        let e1 = self.ibin("lshr", &e, 1);
        let e2 = self.ibin("sub", &e, &e1);
        let mut y = p;
        for e in [e1, e2] {
            let s = self.ibin("shl", &e, one);
            let s = self.float(&s);
            y = self.bin("fmul", &y, &s);
        }
        y
    }

    /// `log(x)` para `x` finito y positivo. Con `tiny`, también subnormal, cero e infinito.
    fn log(&mut self, source: &str, tiny: bool, c: &[f64]) -> String {
        let (shift, half, bias) = if self.double { (52, 0x3FE6_A09E_667F_3BCDi64, 1023i64) } else { (23, 0x3F35_04F3, 127) };
        // Un subnormal se multiplica por `2^up`, y se descuenta de su exponente en el mismo
        // sumando: con `up` de más en los demás, nunca es negativo.
        let mut x = source.to_string();
        let (mut less, mut extra) = (None, 0);
        if tiny {
            let (least, up) = if self.double { (f64::MIN_POSITIVE, 52) } else { (f32::MIN_POSITIVE as f64, 23) };
            let (least, k) = (self.k(least), self.k(2f64.powi(up)));
            let small = self.cmp("olt", &x, &least);
            let big = self.bin("fmul", &x, &k);
            x = self.pick(&small, &big, &x);
            less = Some(self.mask(&small, -((up as i64) << shift)));
            extra = up as i64;
        }
        // `x = 2^e · m`, con `m` entre `√½` y `√2`.
        let ix = self.bits(&x);
        let one = self.k(1.0);
        let (m, mut e);
        if self.double {
            // AVX2 no tiene desplazamiento con signo ni conversión de 64 bits.
            let mut u = self.ibin("add", &ix, ((bias + extra) << shift) - half);
            if let Some(less) = less {
                u = self.ibin("add", &u, less);
            }
            let n = self.ibin("lshr", &u, shift);
            let low = self.ibin("and", &u, (1i64 << shift) - 1);
            let bits = self.ibin("add", &low, half);
            m = self.float(&bits);
            // `e` a coma flotante poniéndolo en la mantisa de `2^p`.
            let base = 2f64.powi(shift);
            let n = self.ibin("or", &n, base.to_bits());
            let n = self.float(&n);
            let off = self.k(base + (bias + extra) as f64);
            e = self.bin("fsub", &n, &off);
        } else {
            let u = self.ibin("add", &ix, -half);
            let high = self.ibin("and", &u, -(1i64 << shift));
            let bits = self.ibin("sub", &ix, &high);
            m = self.float(&bits);
            let u = if let Some(less) = less { self.ibin("add", &high, less) } else { high };
            let n = self.ibin("ashr", &u, shift);
            e = self.put(format!("sitofp {} {n} to {}", self.int(), self.ty()));
        }
        let f = self.bin("fsub", &m, &one);
        if tiny {
            // `log(0) = -inf` y `log(inf) = inf`: basta un exponente infinito. Con sumas y
            // operaciones de bits, que caben en más puertos que elegir entre valores.
            let bits = |v: f64| if self.double { v.to_bits() as i64 } else { (v as f32).to_bits() as i32 as i64 };
            let (low, high) = (bits(f64::NEG_INFINITY), bits(f64::INFINITY));
            let (zero, inf) = (self.k(0.0), self.k(f64::INFINITY));
            let is0 = self.cmp("oeq", source, &zero);
            let is_inf = self.cmp("oeq", source, &inf);
            let (a, b) = (self.mask(&is0, low), self.mask(&is_inf, high));
            let g = self.ibin("or", &a, b);
            let g = self.float(&g);
            e = self.bin("fadd", &e, &g);
        }
        let (h, l) = ln2(self.double);
        let (h, l) = (self.k(h), self.k(l));
        let y = if self.double {
            let two = self.k(2.0);
            let d = self.bin("fadd", &f, &two);
            let s = self.bin("fdiv", &f, &d);
            let z = self.bin("fmul", &s, &s);
            let r = self.horner(&z, c);
            let s2 = self.bin("fadd", &s, &s);
            let sz = self.bin("fmul", &s, &z);
            let lo = self.fma(&e, &l, &s2);
            self.fma(&sz, &r, &lo)
        } else {
            let q = self.estrin(&f, c);
            let f2 = self.bin("fmul", &f, &f);
            let el = self.bin("fmul", &e, &l);
            let lo = self.fma(&f2, &q, &el);
            self.bin("fadd", &f, &lo)
        };
        self.fma(&e, &h, &y)
    }

    /// `log(x)` para todo `x`.
    fn any_log(&mut self, x: &str, c: &[f64]) -> String {
        let y = self.log(x, true, c);
        // Un negativo o un NaN dan NaN: todos los bits a uno.
        let zero = self.k(0.0);
        let bad = self.cmp("ult", x, &zero);
        let bad = self.mask(&bad, -1);
        let y = self.bits(&y);
        let y = self.ibin("or", &y, bad);
        self.float(&y)
    }
}

/// Texto de la función `name` de `op` con error relativo `10^-digits`, o `None` si la
/// aritmética del tipo no llega.
fn function(name: &str, op: &str, double: bool, digits: i32) -> Option<String> {
    let most = match (op, double) {
        ("exp", true) => 15,
        ("log", true) => 14,
        (_, true) => 12,
        _ => 6,
    };
    if digits > most {
        return None;
    }
    let eps = 10f64.powi(-digits);
    let mut f = Fun { double, lanes: 1, out: String::new(), n: 0 };
    let ty = f.ty();
    let r = match op {
        "exp" => {
            let c = pick(EXP, eps / 2.0)?;
            f.exp("%x", c, if double { (-746.0, 710.0) } else { (-104.0, 89.0) })
        }
        "log" => {
            let c = pick(if double { ATANH } else { LOG }, eps / 2.0)?;
            f.any_log("%x", c)
        }
        _ => {
            // El error de `log` se multiplica por `|y · log x|`, que llega a 104 en `f32` y a
            // 745 en `f64`. En `f32` se calcula en `f64`.
            let gain = if double { 3000.0 } else { 420.0 };
            let (lc, ec) = (pick(ATANH, eps / gain)?, pick(EXP, eps / 4.0)?);
            let sfx = if double { "f64" } else { "f32" };
            let (zero, one, half, inf, nan) = (f.k(0.0), f.k(1.0), f.k(0.5), f.k(f64::INFINITY), f.k(f64::NAN));
            let ax = f.put(format!("call {ty} @llvm.fabs.{sfx}({ty} %x)"));
            let mut w = Fun { double: true, lanes: 1, out: std::mem::take(&mut f.out), n: f.n };
            let (dx, dy) = if double { (ax.clone(), "%y".to_string()) } else { (w.put(format!("fpext float {ax} to double")), w.put("fpext float %y to double".into())) };
            let l = w.log(&dx, double, lc);
            let (dz, di, dm) = (w.k(0.0), w.k(f64::INFINITY), w.k(f64::NEG_INFINITY));
            let is0 = w.cmp("oeq", &dx, &dz);
            let l = w.pick(&is0, &dm, &l);
            // NaN e infinito pasan tal cual.
            let fin = w.cmp("olt", &dx, &di);
            let l = w.pick(&fin, &l, &dx);
            let p = w.bin("fmul", &dy, &l);
            let mut m = w.exp(&p, ec, if double { (-746.0, 710.0) } else { (-200.0, 200.0) });
            if !double {
                m = w.put(format!("fptrunc double {m} to float"));
            }
            f.out = w.out;
            f.n = w.n;
            // `pow(±1, y)` y `pow(x, ±0)` valen 1 en módulo, también con infinitos y NaN.
            let a = f.cmp("oeq", &ax, &one);
            let b = f.cmp("oeq", "%y", &zero);
            let c = f.put(format!("or i1 {a}, {b}"));
            let m = f.pick(&c, &one, &m);
            // `y` impar: el signo es el de `x`. `y` no entero con `x < 0`: NaN.
            let fl = f.put(format!("call {ty} @llvm.floor.{sfx}({ty} %y)"));
            let hy = f.bin("fmul", "%y", &half);
            let fh = f.put(format!("call {ty} @llvm.floor.{sfx}({ty} {hy})"));
            let whole = f.cmp("oeq", &fl, "%y");
            let uneven = f.cmp("one", &fh, &hy);
            let odd = f.put(format!("and i1 {whole}, {uneven}"));
            let signed = f.put(format!("call {ty} @llvm.copysign.{sfx}({ty} {m}, {ty} %x)"));
            let m = f.pick(&odd, &signed, &m);
            let neg = f.cmp("olt", "%x", &zero);
            let xf = f.cmp("olt", &ax, &inf);
            let broken = f.put(format!("xor i1 {whole}, true"));
            let bad = f.put(format!("and i1 {neg}, {broken}"));
            let bad = f.put(format!("and i1 {bad}, {xf}"));
            // `pow(-1, NaN)` es NaN aunque `pow(1, NaN)` sea 1.
            let ynan = f.cmp("uno", "%y", "%y");
            let bad2 = f.put(format!("and i1 {neg}, {ynan}"));
            let bad = f.put(format!("or i1 {bad}, {bad2}"));
            f.pick(&bad, &nan, &m)
        }
    };
    let params = if op == "pow" { format!("{ty} %x, {ty} %y") } else { format!("{ty} %x") };
    Some(format!("define internal {ty} @{name}({params}) alwaysinline nounwind memory(none) {{\n{}  ret {ty} {r}\n}}", f.out))
}

/// `name`, un `log` de `f32` de [`function`], con ocho elementos en un registro: el nombre y el
/// texto de la función. Si todos son normales y positivos, que es lo corriente, se ahorra lo
/// que atiende a los demás, 13 de sus 31 operaciones; si no, hace la cuenta completa. Los bits
/// son los mismos por los dos caminos.
pub(super) fn wide_log(name: &str) -> Option<(String, String)> {
    let digits: i32 = name.strip_prefix("osir.log.f32.e")?.parse().ok()?;
    let c = pick(LOG, 10f64.powi(-digits) / 2.0)?;
    let mut f = Fun { double: false, lanes: 8, out: String::new(), n: 0 };
    // Los normales positivos van seguidos: movidos al principio de los enteros con signo, basta
    // una comparación.
    let (least, end) = (0x0080_0000u32, 0x7F80_0000u32);
    let ix = f.bits("%x");
    let moved = f.ibin("add", &ix, 0x8000_0000u32.wrapping_sub(least) as i32);
    let top = f.ki((0x8000_0000u32 + (end - least)) as i32 as i64);
    let usual = f.put(format!("icmp slt <8 x i32> {moved}, {top}"));
    let usual = f.put(format!("bitcast <8 x i1> {usual} to i8"));
    let all = f.put(format!("icmp eq i8 {usual}, -1"));
    let _ = writeln!(f.out, "  br i1 {all}, label %usual, label %any, !prof !898\nusual:");
    let a = f.log("%x", false, c);
    let _ = writeln!(f.out, "  br label %done\nany:");
    let b = f.any_log("%x", c);
    let _ = writeln!(f.out, "  br label %done\ndone:");
    let r = f.put(format!("phi <8 x float> [ {a}, %usual ], [ {b}, %any ]"));
    let wide = format!("{name}.v8");
    let text = format!("define internal <8 x float> @{wide}(<8 x float> %x) alwaysinline nounwind memory(none) {{\n{}  ret <8 x float> {r}\n}}", f.out);
    Some((wide, text))
}

impl Em<'_> {
    /// Registros que conviene llevar a la vez en un bucle largo que llama a estas funciones, o
    /// 0 si da igual. En AVX2 sus constantes no caben en los 16 registros y se cargan en cada
    /// vuelta: con varios, cada carga sirve para todos, y a la CPU le caben más elementos en
    /// curso. Los que ganan en un Zen 2 (docs/07 §5.120).
    pub(super) fn approx_ways(&mut self, body: RegionId) -> u32 {
        if !crate::arch::is_x86_64() {
            return 0;
        }
        let m = self.module;
        let mut calls = Vec::new();
        for &n in &m.region(body).nodes {
            if let NodeKind::PrimOp { name, sem: Some(OpSem::Float(sem)), .. } = &m.node(n).kind
                && let Some((ty, op)) = name.split_once('.')
                && let Some(width) = match ty { "f32" => Some(FloatWidth::F32), "f64" => Some(FloatWidth::F64), _ => None }
                && self.approx_fn(op, width, *sem).is_some()
            {
                calls.push((op, width));
            }
        }
        match calls.as_slice() {
            [] => 0,
            [("exp", _) | ("pow", FloatWidth::F64)] => 4,
            _ => 2,
        }
    }

    /// Función interna que calcula `op` con `approx(eps)`, o `None` si toca la de C.
    pub(super) fn approx_fn(&mut self, op: &str, width: FloatWidth, sem: FloatSem) -> Option<String> {
        let FloatSem::Approx { eps } = sem else {
            return None;
        };
        if !has_fma() || !matches!(op, "exp" | "log" | "pow") || width == FloatWidth::F16 {
            return None;
        }
        let double = width == FloatWidth::F64;
        // Una función por operación, tipo y potencia de diez de `eps`.
        let digits = (-eps.log10() - 1e-9).ceil().clamp(0.0, 30.0) as i32;
        let name = format!("osir.{op}.f{}.e{digits}", if double { 64 } else { 32 });
        let text = function(&name, op, double, digits)?;
        for (f, n) in [("fma", 3), ("fabs", 1), ("floor", 1), ("copysign", 2)] {
            for (t, s) in [("float", "f32"), ("double", "f64")] {
                if text.contains(&format!("@llvm.{f}.{s}(")) {
                    self.decl(format!("declare {t} @llvm.{f}.{s}({})", vec![t; n].join(", ")));
                }
            }
        }
        self.decl(text);
        Some(name)
    }
}
