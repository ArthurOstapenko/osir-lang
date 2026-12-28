//! Transformadas de Fourier, ventanas y bancos de filtros.
//!
//! La transformada va por etapas pequeñas (de 4, 3, 5, 7 y 2), con la parte real y la imaginaria
//! separadas y dieciséis señales a la vez, para que cada etapa sean sumas de filas enteras. Las
//! raíces de la unidad se calculan al importar, en `f64`.

use super::emite::{Calcula2, Tensor, ty_guarda};
use super::expr::{Ex, de_f64, k, lin, u};
use super::forma::{tajada, traspone};
use super::linear::por;
use super::modelo::Dt;
use super::reduce::{ancho, como};
use super::{Cx, Hace, Op, R, Val, uno};
use std::f64::consts::PI;
use std::rc::Rc;

/// Cuántas señales van juntas.
const JUNTAS: u64 = 16;
/// Hasta qué factor primo se hace como un producto de matrices.
const MATRIZ: u64 = 61;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "DFT" => dft,
        "STFT" => por_ventanas,
        "HannWindow" => |o| ventana(o, &[0.5, 0.5]),
        "HammingWindow" => |o| {
            let nueva = o.cx.opset() >= 29;
            let (a, b) = if nueva { (o.real("alpha", 0.54), o.real("beta", 0.46)) } else { (25.0 / 46.0, 21.0 / 46.0) };
            ventana(o, &[a, b])
        },
        "BlackmanWindow" => |o| ventana(o, &[0.42, 0.5, 0.08]),
        "MelWeightMatrix" => mel,
        _ => return None,
    })
}

// ----- Ventanas ----------------------------------------------------------------------------------

fn uno_de(o: &Op, i: usize) -> R<i64> {
    o.enteros(i)?.first().copied().ok_or_else(|| o.falta(format!("la entrada {i} está vacía")))
}

/// `c₀ − c₁·cos(2πn/D) + c₂·cos(4πn/D)`.
fn ventana(o: &mut Op, c: &[f64]) -> R<Vec<Val>> {
    let n = uno_de(o, 0)?;
    if !(0..1 << 28).contains(&n) {
        return Err(o.falta(format!("una ventana de {n}")));
    }
    let d = if o.int("periodic", 1) != 0 { n } else { n - 1 } as f64;
    let dt = Dt::de(o.int("output_datatype", 1))?;
    let v: Vec<f64> = (0..n)
        .map(|i| {
            let a = if d > 0.0 { 2.0 * PI * i as f64 / d } else { PI };
            c.iter().enumerate().map(|(j, c)| if j % 2 == 1 { -c } else { *c } * (a * j as f64).cos()).sum()
        })
        .collect();
    reales(o, dt, vec![n as u64], &v)
}

/// Unos valores constantes, en el tipo que se pida.
fn reales(o: &mut Op, dt: Dt, forma: Vec<u64>, v: &[f64]) -> R<Vec<Val>> {
    let t = o.cx.em.constante(Dt::F64, forma, v.iter().map(|x| x.to_bits()).collect());
    let f = t.forma.to_vec();
    let t = o.cx.em.vago(dt, f, move |ix| super::elem::pasa(Dt::F64, dt, t.lee(ix), true, "down"));
    uno(o.cx.em.resuelve(&t)?)
}

fn mel(o: &mut Op) -> R<Vec<Val>> {
    let (bandas, largo, tasa) = (uno_de(o, 0)?, uno_de(o, 1)?, uno_de(o, 2)?);
    let borde = |o: &Op, i: usize| -> R<f64> { o.opt_reales(i)?.and_then(|v| v.first().copied()).ok_or_else(|| o.falta(format!("falta la entrada {i}"))) };
    let (bajo, alto) = (borde(o, 3)?, borde(o, 4)?);
    if !(1..1 << 16).contains(&bandas) || !(1..1 << 24).contains(&largo) || tasa <= 0 {
        return Err(o.falta("los tamaños no valen"));
    }
    let n = (largo / 2 + 1) as usize;
    let a_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let (a, b) = (a_mel(bajo), a_mel(alto));
    let paso = (b - a) / (bandas + 2) as f64;
    let picos: Vec<i64> = (0..bandas + 2).map(|i| ((largo + 1) as f64 * (700.0 * (10f64.powf((i as f64 * paso + a) / 2595.0) - 1.0)) / tasa as f64).floor() as i64).collect();
    let mut v = vec![0.0; n * bandas as usize];
    for i in 0..bandas as usize {
        let (iz, ce, de) = (picos[i], picos[i + 1], picos[i + 2]);
        let mut pon = |j: i64, x: f64| {
            if (0..n as i64).contains(&j) {
                v[j as usize * bandas as usize + i] = x;
            }
        };
        if ce == iz {
            pon(ce, 1.0);
        } else {
            (iz..=ce).for_each(|j| pon(j, (j - iz) as f64 / (ce - iz) as f64));
        }
        (ce..de).for_each(|j| pon(j, (de - j) as f64 / (de - ce) as f64));
    }
    let dt = Dt::de(o.int("output_datatype", 1))?;
    reales(o, dt, vec![n as u64, bandas as u64], &v)
}

// ----- La transformada ---------------------------------------------------------------------------

/// Lo que vale una señal: `(posición, cuál, parte)`. La parte es 0 para la real.
type Lee = Rc<dyn Fn(Ex, Ex, u64) -> Ex>;

/// Los factores de `n`, cada uno una etapa.
fn etapas(mut n: u64) -> Vec<u64> {
    let mut v = Vec::new();
    for f in [7, 5, 3, 4, 2] {
        while n.is_multiple_of(f) {
            v.push(f);
            n /= f;
        }
    }
    let mut f = 11;
    while n > 1 {
        if f * f > n {
            f = n;
        }
        while n.is_multiple_of(f) {
            v.insert(0, f);
            n /= f;
        }
        f += 2;
    }
    v
}

fn raiz(a: u64, n: u64, inv: bool) -> (f64, f64) {
    // En el primer octante, para que `cos` y `sin` den los ceros y los unos exactos.
    let a = a % n;
    let (o, r) = ((8 * a) / n, (8 * a) % n);
    let t = |r: u64| 2.0 * PI * (r as f64 / 8.0) / n as f64;
    let (c, s) = if o % 2 == 0 { (t(r).cos(), t(r).sin()) } else { (t(n - r).cos(), t(n - r).sin()) };
    let (c, s) = match o {
        0 => (c, s),
        1 => (s, c),
        2 => (-s, c),
        3 => (-c, s),
        4 => (-c, -s),
        5 => (-s, -c),
        6 => (s, -c),
        _ => (c, -s),
    };
    (c, if inv { s } else { -s })
}

/// La parte `p` de `Σ x(q)·w^{qj}`, con `r` sumandos. Junta los que comparten coseno.
fn suma(r: u64, j: u64, p: u64, inv: bool, x: &dyn Fn(u64, u64) -> Ex) -> Ex {
    let mas = |a: Option<Ex>, c: f64, v: Ex| {
        let c1 = c.abs();
        let t = if c1 == 1.0 { v } else { v * c1 };
        Some(match a {
            None if c > 0.0 => t,
            None => -t,
            Some(a) if c > 0.0 => a + t,
            Some(a) => a - t,
        })
    };
    let mut v = Some(x(0, p));
    for q in 1..=r / 2 {
        let (c, s) = raiz(q * j, r, inv);
        if 2 * q == r {
            v = mas(v, c, x(q, p));
            continue;
        }
        if c != 0.0 {
            v = mas(v, c, x(q, p) + x(r - q, p));
        }
        if s != 0.0 {
            // (a + ib)(c + is) = (ac − bs) + i(as + bc)
            let d = x(q, 1 - p) - x(r - q, 1 - p);
            v = mas(v, if p == 0 { -s } else { s }, d);
        }
    }
    v.unwrap()
}

/// La transformada de `b` señales de `n` puntos, sin dividir entre `n` al invertir: `[n, 2, b]`.
fn fft(cx: &mut Cx, lee: Lee, n: u64, b: u64, inv: bool, dt: Dt) -> R<Tensor> {
    let ty = super::ty_cuenta_de(dt);
    let v = etapas(n);
    if v.iter().any(|&f| f > MATRIZ) {
        return bluestein(cx, lee, n, b, inv, dt);
    }
    if v.is_empty() {
        return Ok(cx.em.vago(dt, vec![1, 2, b], move |ix| {
            let (p, i) = (ix.co(1), ix.co(2));
            p.igual(u(0)).si(lee(u(0), i, 0), lee(u(0), i, 1))
        }));
    }
    // Hechas `p` de `n`: `t[k, q, parte, resto · señal]`, con `q` de la etapa siguiente.
    let (mut t, mut p, mut resto): (Option<Tensor>, u64, u64) = (None, 1, n);
    for (e, &r) in v.iter().enumerate() {
        let m = resto / r;
        let sig = v.get(e + 1).copied().unwrap_or(1);
        let ultima = e + 1 == v.len();
        // Lo que hay que multiplicar antes de la etapa siguiente: `w^{q·k}`, una fila de salida
        // por pareja `(k, q)`.
        let giro = if ultima {
            None
        } else {
            let v: Vec<(f64, f64)> = (0..p * r).flat_map(|f| (0..sig).map(move |q| raiz(f * q, p * r * sig, inv))).collect();
            let f = vec![p * r * sig];
            let de = |x: fn(&(f64, f64)) -> f64| v.iter().map(|y| de_f64(ty, x(y))).collect();
            Some((cx.em.constante(dt, f.clone(), de(|x| x.0)), cx.em.constante(dt, f, de(|x| x.1))))
        };
        let gira = move |fila: Ex, parte: u64, re: Ex, im: Ex| match &giro {
            Some((c, s)) => {
                let (c, s) = (c.lee_lin(fila), s.lee_lin(fila));
                if parte == 0 { re * c - im * s } else { re * s + im * c }
            }
            _ => if parte == 0 { re } else { im },
        };
        let (mb, w) = (m * b, m / sig * b);
        // Lo que suma la etapa: de la fila `f` de las ya hechas, el sumando `q`.
        let (t2, lee2) = (t.clone(), lee.clone());
        let x = move |f: Ex, q: u64, parte: u64, z: Ex| match &t2 {
            Some(t) => t.lee_lin(lin([(f, (2 * r * mb) as i64), (z, 1)], ((2 * q + parte) * mb) as i64)),
            None if b == 1 => lee2(lin([(z, 1)], (q * m) as i64), u(0), parte),
            None => lee2(lin([(z / u(b), 1)], (q * m) as i64), z % u(b), parte),
        };
        let mut h = cx.em.hueco(ty_guarda(dt), 2 * n * b, None);
        if r > 7 {
            // Una etapa grande: `[2r, 2r]` por `[2r, resto · señales]`, para todas las filas.
            let mut mat = Vec::with_capacity(4 * (r * r) as usize);
            for f in 0..2 * r {
                for c in 0..2 * r {
                    let (co, si) = raiz((f / 2) * (c / 2), r, inv);
                    mat.push(de_f64(ty, match (f % 2, c % 2) {
                        (0, 0) | (1, 1) => co,
                        (0, _) => -si,
                        _ => si,
                    }));
                }
            }
            let mat = cx.em.constante(dt, vec![1, 2 * r, 2 * r], mat);
            let ent = match &t {
                Some(t) => t.con_forma(vec![p, 2 * r, mb]),
                None => {
                    let lee = lee.clone();
                    let y = cx.em.vago(dt, vec![r, 2, m, b], move |ix| {
                        let n = lin([(ix.co(0), m as i64), (ix.co(2), 1)], 0);
                        ix.co(1).igual(u(0)).si(lee(n, ix.co(3), 0), lee(n, ix.co(3), 1))
                    });
                    cx.em.fijo(&y).con_forma(vec![1, 2 * r, mb])
                }
            };
            let y = por(cx, &mat, &ent, dt)?;
            // `[p, r, parte, resto · señales]`: falta girar y poner delante las nuevas.
            let y = cx.em.fijo(&y);
            let gira = Rc::new(gira);
            let partes: Vec<(u64, Calcula2)> = (0..2)
                .map(|parte| {
                    let (y, gira) = (y.clone(), gira.clone());
                    let f = move |fila: Ex, z: Ex| {
                        let (jf, q) = (fila / u(sig), fila % u(sig));
                        let (j, f) = (jf / u(p), jf % u(p));
                        let de = |c: u64| y.lee_lin(lin([(f, (2 * r * mb) as i64), (j, (2 * mb) as i64), (q, w as i64), (z, 1)], (c * mb) as i64));
                        gira(fila, parte, de(0), de(1))
                    };
                    (w, Box::new(f) as Calcula2)
                })
                .collect();
            cx.em.llena_tramos(&mut h, p * r * sig, &partes);
        } else if ultima && b == 1 {
            // La última de una sola señal: el bucle de dentro recorre las filas.
            let x = Rc::new(x);
            let partes: Vec<(u64, Calcula2)> = (0..2 * r)
                .map(|i| {
                    let (j, parte, x) = (i % r, i / r, x.clone());
                    let f = move |_: Ex, f: Ex| suma(r, j, parte, inv, &|q, c| x(f, q, c, u(0)));
                    (p, Box::new(f) as Calcula2)
                })
                .collect();
            cx.em.llena_tramos(&mut h, 1, &partes);
            let f = cx.em.cierra(h);
            // Con las partes separadas; quien lo lea las junta.
            let y = cx.em.tensor(dt, vec![2, n], f);
            return Ok(traspone(cx, &y, &[1, 0]).con_forma(vec![n, 2, 1]));
        } else {
            // Por filas de salida `(j, f, q)`: cada `j` tiene su cuenta, sin preguntar.
            let (x, gira) = (Rc::new(x), Rc::new(gira));
            let grupos: Vec<(u64, Vec<(u64, Calcula2)>)> = (0..r)
                .map(|j| {
                    let partes = (0..2).map(|parte| {
                        let (x, gira) = (x.clone(), gira.clone());
                        let f = move |fila: Ex, z: Ex| {
                            let (f, q) = (fila / u(sig), fila % u(sig));
                            let z = lin([(q, w as i64), (z, 1)], 0);
                            let re = suma(r, j, 0, inv, &|q, c| x(f, q, c, z));
                            let im = suma(r, j, 1, inv, &|q, c| x(f, q, c, z));
                            gira(lin([(fila, 1)], (j * p * sig) as i64), parte, re, im)
                        };
                        (w, Box::new(f) as Calcula2)
                    });
                    (p * sig, partes.collect())
                })
                .collect();
            cx.em.llena_grupos(&mut h, &grupos);
        }
        let f = cx.em.cierra(h);
        t = Some(cx.em.tensor(dt, vec![p * r, sig, 2, m / sig, b], f));
        p *= r;
        resto = m;
    }
    Ok(t.unwrap().con_forma(vec![n, 2, b]))
}

/// Para un `n` con un factor primo grande: una convolución con una espiral, en un tamaño cómodo.
fn bluestein(cx: &mut Cx, lee: Lee, n: u64, b: u64, inv: bool, dt: Dt) -> R<Tensor> {
    let ty = super::ty_cuenta_de(dt);
    let l = (2 * n - 1).next_power_of_two();
    // `w^{i²/2}`, con el cuadrado reducido para no perder cifras.
    let esp: Vec<(f64, f64)> = (0..n).map(|i| raiz((u128::from(i) * u128::from(i) % u128::from(2 * n)) as u64, 2 * n, inv)).collect();
    let mut f: Vec<(f64, f64)> = vec![(0.0, 0.0); l as usize];
    for i in 0..n as usize {
        let (c, s) = esp[i];
        f[i] = (c, -s);
        if i > 0 {
            f[l as usize - i] = (c, -s);
        }
    }
    en_f64(&mut f);
    let dos = |v: &[(f64, f64)], q: f64| -> Vec<u64> { v.iter().flat_map(|x| [de_f64(ty, x.0 / q), de_f64(ty, x.1 / q)]).collect() };
    let esp = cx.em.constante(dt, vec![n, 2], dos(&esp, 1.0));
    let filtro = cx.em.constante(dt, vec![l, 2], dos(&f, l as f64));
    fn cruz(p: u64, a: (Ex, Ex), b: (Ex, Ex)) -> Ex {
        if p == 0 { a.0 * b.0 - a.1 * b.1 } else { a.0 * b.1 + a.1 * b.0 }
    }
    let e2 = esp.clone();
    let ent: Lee = Rc::new(move |i, s, p| {
        let ok = i.lt(u(n));
        let j = ok.si(i, u(0));
        let v = cruz(p, (lee(j, s, 0), lee(j, s, 1)), (e2.lee_co(&[j, u(0)]), e2.lee_co(&[j, u(1)])));
        ok.si(v, v.k(0.0))
    });
    let x = fft(cx, ent, l, b, false, dt)?;
    let x = cx.em.fijo(&x);
    let medio: Lee = Rc::new(move |i, s, p| cruz(p, (x.lee_co(&[i, u(0), s]), x.lee_co(&[i, u(1), s])), (filtro.lee_co(&[i, u(0)]), filtro.lee_co(&[i, u(1)]))));
    let y = fft(cx, medio, l, b, true, dt)?;
    let y = cx.em.fijo(&y);
    Ok(cx.em.vago(dt, vec![n, 2, b], move |ix| {
        let (i, p, s) = (ix.co(0), ix.co(1), ix.co(2));
        let (a, w) = ((y.lee_co(&[i, u(0), s]), y.lee_co(&[i, u(1), s])), (esp.lee_co(&[i, u(0)]), esp.lee_co(&[i, u(1)])));
        p.igual(u(0)).si(cruz(0, a, w), cruz(1, a, w))
    }))
}

/// La misma transformada en `f64`, para las constantes. El largo es una potencia de dos.
fn en_f64(v: &mut [(f64, f64)]) {
    let n = v.len();
    let mut j = 0;
    for i in 1..n {
        let mut b = n >> 1;
        while j & b != 0 {
            j ^= b;
            b >>= 1;
        }
        j |= b;
        if i < j {
            v.swap(i, j);
        }
    }
    let mut l = 2;
    while l <= n {
        for i in (0..n).step_by(l) {
            for q in 0..l / 2 {
                let (c, s) = raiz(q as u64, l as u64, false);
                let (a, b) = (v[i + q], v[i + q + l / 2]);
                let t = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                v[i + q] = (a.0 + t.0, a.1 + t.1);
                v[i + q + l / 2] = (a.0 - t.0, a.1 - t.1);
            }
        }
        l *= 2;
    }
}

/// Qué se pide de cada señal.
#[derive(Clone, Copy)]
struct Que {
    n: u64,
    inv: bool,
    /// La entrada no tiene parte imaginaria.
    real: bool,
    /// Solo la mitad: al ir, de la salida; al volver, de la entrada, y sale real.
    media: bool,
}

/// `s` señales, cada una de `q.n` puntos: `[s, salen, 2]`, o `[s, n, 1]` si vuelve a ser real.
fn transforma(cx: &mut Cx, lee: Lee, s: u64, q: Que, dt: Dt) -> R<Tensor> {
    let ty = super::ty_cuenta_de(dt);
    let Que { n, inv, real, media } = q;
    let vuelve = inv && media;
    let sal = if media && !inv { n / 2 + 1 } else { n };
    let c = if vuelve { 1 } else { 2 };
    let juntas = if s < 4 { 1 } else { JUNTAS.min(s) };
    let partes = s.div_ceil(juntas);
    let mut h = cx.em.hueco(ty_guarda(dt), partes * juntas * sal * c, None);
    cx.por_partes(&mut h, partes, move |cx, p| {
        let lee: Lee = {
            // Las que sobran repiten la última: no se leen al acabar.
            Rc::new(move |i, b, parte| lee(i, lin([(p, juntas as i64), (b, 1)], 0).min(u(s - 1)), parte))
        };
        let esc = if inv { 1.0 / n as f64 } else { 1.0 };
        let mitad = n / 2;
        let giro = |cx: &Cx| {
            let v: Vec<u64> = (0..=mitad).flat_map(|i| {
                let (c, s) = raiz(i, n, inv);
                [de_f64(ty, c), de_f64(ty, s)]
            }).collect();
            cx.em.constante(dt, vec![mitad + 1, 2], v)
        };
        let forma = vec![juntas, sal, c];
        if real && !inv && n % 2 == 0 {
            // Los pares son la parte real y los impares la imaginaria de otra de la mitad.
            let l2 = lee.clone();
            let z = fft(cx, Rc::new(move |i, b, p| l2(lin([(i, 2)], p as i64), b, 0)), mitad, juntas, false, dt)?;
            let (z, w) = (cx.em.fijo(&z), giro(cx));
            return Ok(cx.em.vago(dt, forma, move |ix| {
                let (b, i, p) = (ix.co(0), ix.co(1), ix.co(2));
                // La otra mitad es la conjugada de la primera.
                let arriba = i.gt(u(mitad));
                let i = if media { i } else { arriba.si(u(n) - i, i) };
                let j = i.igual(u(mitad)).si(u(0), i);
                let jj = i.igual(u(0)).si(u(0), u(mitad) - i);
                let (ar, ai) = (z.lee_co(&[j, u(0), b]), z.lee_co(&[j, u(1), b]));
                let (br, bi) = (z.lee_co(&[jj, u(0), b]), z.lee_co(&[jj, u(1), b]));
                let (c, s) = (w.lee_co(&[i, u(0)]), w.lee_co(&[i, u(1)]));
                // (a + b*)/2 − i·w·(a − b*)/2
                let (er, ei, or, oi) = (ar + br, ai - bi, ai + bi, br - ar);
                let re = (er + (or * c - oi * s)) * 0.5;
                let im = (ei + (or * s + oi * c)) * 0.5;
                let im = if media { im } else { arriba.si(-im, im) };
                p.igual(u(0)).si(re, im)
            }));
        }
        if vuelve && n % 2 == 0 {
            let w = giro(cx);
            let l2 = lee.clone();
            // El primero y el del medio son reales.
            let de = move |i: Ex, b: Ex| {
                let v = l2(i, b, 1);
                (l2(i, b, 0), (i.igual(u(0)) | i.igual(u(mitad))).si(v.k(0.0), v))
            };
            let z = fft(cx, Rc::new(move |i, b, p| {
                let ((ar, ai), (br, bi)) = (de(i, b), de(u(mitad) - i, b));
                let (c, s) = (w.lee_co(&[i, u(0)]), w.lee_co(&[i, u(1)]));
                // (a + b*) + i·w·(a − b*)
                let (dr, di) = (ar - br, ai + bi);
                if p == 0 { ar + br - (dr * s + di * c) } else { ai - bi + (dr * c - di * s) }
            }), mitad, juntas, true, dt)?;
            return Ok(cx.em.vago(dt, forma, move |ix| {
                let (b, i) = (ix.co(0), ix.co(1));
                z.lee_co(&[i / u(2), i % u(2), b]) * esc
            }));
        }
        let lee: Lee = if vuelve {
            // La otra mitad, conjugada.
            Rc::new(move |i, b, p| {
                let arriba = i.gt(u(mitad));
                let v = lee(arriba.si(u(n) - i, i), b, p);
                if p == 0 { v } else { i.igual(u(0)).si(v.k(0.0), arriba.si(-v, v)) }
            })
        } else {
            lee
        };
        let z = fft(cx, lee, n, juntas, inv, dt)?;
        Ok(cx.em.vago(dt, forma, move |ix| {
            let v = z.lee_co(&[ix.co(1), if vuelve { u(0) } else { ix.co(2) }, ix.co(0)]);
            if inv { v * esc } else { v }
        }))
    })?;
    let f = cx.em.cierra(h);
    let t = cx.em.tensor(dt, vec![partes * juntas, sal, c], f);
    Ok(tajada(cx, &t, 0, 0, s))
}

fn dft(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let r = t0.r();
    if r < 2 || !(1..=2).contains(&t0.forma[r - 1]) {
        return Err(o.falta(format!("la última dimensión de {:?} tiene que ser 1 o 2", t0.forma)));
    }
    let (inv, media) = (o.int("inverse", 0) != 0, o.int("onesided", 0) != 0);
    let a = if o.cx.opset() < 20 { o.int("axis", 1) } else { o.opt_enteros(2)?.and_then(|v| v.first().copied()).unwrap_or(-2) };
    let a = o.eje(a, r)?;
    if a == r - 1 {
        return Err(o.falta("la última dimensión es la de la parte real y la imaginaria"));
    }
    let real = t0.forma[r - 1] == 1;
    let m = t0.forma[a];
    let n = match o.opt_enteros(1)? {
        Some(v) => v.first().copied().unwrap_or(0),
        None if inv && media => 2 * (m as i64 - 1),
        None => m as i64,
    };
    if !(1..1 << 26).contains(&n) || (media && !inv && !real) || (media && inv && real) {
        return Err(o.falta(format!("no se puede hacer de {n} puntos sobre {:?}", t0.forma)));
    }
    let n = n as u64;
    let dt = t0.dt;
    let t = ancho(o.cx, &t0);
    let t = if o.cx.em.es_vista(&t) { t } else { o.cx.em.fijo(&t) };
    // Lo de fuera del eje, delante; el eje, al final.
    let mut otros: Vec<usize> = (0..r - 1).filter(|&e| e != a).collect();
    let s: u64 = otros.iter().map(|&e| t.forma[e]).product();
    let fuera: Vec<u64> = otros.iter().map(|&e| t.forma[e]).collect();
    otros.push(a);
    otros.push(r - 1);
    let sal = if media && !inv { n / 2 + 1 } else { n };
    let c = if media && inv { 1 } else { 2 };
    let mut forma = fuera;
    forma.extend([sal, c]);
    let vuelta: Vec<usize> = (0..r).map(|e| otros.iter().position(|&x| x == e).unwrap()).collect();
    if s == 0 {
        let y = o.cx.em.constante(dt, forma, vec![]);
        return uno(traspone(o.cx, &y, &vuelta));
    }
    let x = traspone(o.cx, &t, &otros).con_forma(vec![s, m, t.forma[r - 1]]);
    let ty = t.ty();
    let lee: Lee = Rc::new(move |i, b, p| {
        if p == 1 && real {
            return k(ty, 0.0);
        }
        // Lo que falta hasta el largo pedido son ceros.
        if n <= m || i.rango().1 < i128::from(m) {
            return x.lee_co(&[b, i, u(p)]);
        }
        let ok = i.lt(u(m));
        let v = x.lee_co(&[b, ok.si(i, u(0)), u(p)]);
        ok.si(v, v.k(0.0))
    });
    let y = transforma(o.cx, lee, s, Que { n, inv, real, media }, t.dt)?.con_forma(forma);
    let y = traspone(o.cx, &y, &vuelta);
    uno(como(o.cx, &y, dt))
}

fn por_ventanas(o: &mut Op) -> R<Vec<Val>> {
    let (t0, paso, w) = (o.t(0)?, uno_de(o, 1)?, o.opt(2)?);
    if t0.r() != 3 || !(1..=2).contains(&t0.forma[2]) || paso < 1 {
        return Err(o.falta(format!("la señal {:?} tiene que ser [lote, largo, 1 o 2]", t0.forma)));
    }
    let (b, l, partes) = (t0.forma[0], t0.forma[1], t0.forma[2]);
    let n = match (o.opt_enteros(3)?, &w) {
        (Some(v), _) => v.first().copied().unwrap_or(0) as u64,
        (None, Some(w)) => w.n(),
        _ => l,
    };
    if n == 0 || n > l || w.as_ref().is_some_and(|w| w.n() != n) {
        return Err(o.falta(format!("ventanas de {n} sobre una señal de {l}")));
    }
    let paso = paso as u64;
    let marcos = (l - n) / paso + 1;
    let real = partes == 1;
    let media = o.int("onesided", 1) != 0;
    if media && !real {
        return Err(o.falta("con `onesided` la señal tiene que ser real"));
    }
    let dt = t0.dt;
    let t = ancho(o.cx, &t0);
    let t = if o.cx.em.es_vista(&t) { t } else { o.cx.em.fijo(&t) };
    let ancha = t.dt;
    let w = w.map(|w| {
        let w = ancho(o.cx, &w);
        o.cx.em.fijo(&w)
    });
    let sal = if media { n / 2 + 1 } else { n };
    let forma = vec![b, marcos, sal, 2];
    if b == 0 {
        return uno(o.cx.em.constante(dt, forma, vec![]));
    }
    let ty = t.ty();
    let lee: Lee = Rc::new(move |i, s, p| {
        if p == 1 && real {
            return k(ty, 0.0);
        }
        let (bb, f) = if b == 1 { (u(0), s) } else { (s / u(marcos), s % u(marcos)) };
        let v = t.lee_co(&[bb, lin([(f, paso as i64), (i, 1)], 0), u(p)]);
        w.as_ref().map_or(v, |w| v * w.lee_lin(i))
    });
    let y = transforma(o.cx, lee, b * marcos, Que { n, inv: false, real, media }, ancha)?.con_forma(forma);
    uno(como(o.cx, &y, dt))
}
