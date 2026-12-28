//! Reducciones, sumas acumuladas, normalizaciones y pérdidas.

use super::emite::{Ix, Tensor, codifica, decodifica, producto, ty_cuenta, ty_guarda};
use super::expr::{Bin, Ex, Ty, fold, k, ki, no, u};
use super::mates as m;
use super::modelo::Dt;
use super::{Cx, Hace, Op, R, Val, uno};
use std::rc::Rc;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "ReduceSum" | "ReduceMean" | "ReduceProd" | "ReduceMax" | "ReduceMin" | "ReduceL1" | "ReduceL2" | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceSumSquare" => reduce_op,
        "ArgMax" | "ArgMin" => arg,
        "CumSum" | "CumProd" | "LogCumSumExp" => acumula,
        "Softmax" | "LogSoftmax" | "Hardmax" => softmax,
        "LayerNormalization" => layer_norm,
        "RMSNormalization" => rms_norm,
        "GroupNormalization" => group_norm,
        "InstanceNormalization" => instance_norm,
        "BatchNormalization" => batch_norm,
        "LpNormalization" => lp_norm,
        "MeanVarianceNormalization" => mvn,
        "LRN" => lrn,
        "NegativeLogLikelihoodLoss" => nll,
        "SoftmaxCrossEntropyLoss" => entropia,
        _ => return None,
    })
}

/// El mismo tensor en `f32` si es de 16 bits: las sumas intermedias no se redondean.
pub fn ancho(cx: &Cx, t: &Tensor) -> Tensor {
    if matches!(t.dt, Dt::F16 | Dt::Bf16) { como(cx, t, Dt::F32) } else { t.clone() }
}

/// Cambia de tipo entre los que se calculan igual.
pub fn como(cx: &Cx, t: &Tensor, dt: Dt) -> Tensor {
    if t.dt == dt {
        return t.clone();
    }
    assert_eq!(ty_cuenta(t.dt), ty_cuenta(dt));
    let s = t.clone();
    let mut r = cx.em.vago(dt, t.forma.to_vec(), move |ix| s.lee(ix));
    r.filas = t.filas.clone();
    r
}

/// Los bits del menor o el mayor valor de un tipo: con lo que empieza un máximo o un mínimo.
pub fn borde(t: Ty, menor: bool) -> Ex {
    if t.flotante() {
        return k(t, if menor { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    let b = t.bits();
    let (lo, hi) = if t.signo() { (-(1i128 << (b - 1)), (1i128 << (b - 1)) - 1) } else { (0, (1i128 << b) - 1) };
    ki(t, if menor { lo } else { hi })
}

pub fn neutro(o: Bin, t: Ty) -> Ex {
    match o {
        Bin::Add | Bin::Or | Bin::Xor => k(t, 0.0),
        Bin::Mul => k(t, 1.0),
        Bin::Max => borde(t, true),
        Bin::Min => borde(t, false),
        _ => unreachable!(),
    }
}

/// `t` reducido en `ejes`, que se quedan en 1. `f` se aplica a cada elemento antes.
pub fn reduce(cx: &mut Cx, t: &Tensor, ejes: &[usize], dt: Dt, o: Bin, f: impl Fn(Ex) -> Ex + 'static) -> Tensor {
    let forma: Vec<u64> = t.forma.iter().enumerate().map(|(i, &d)| if ejes.contains(&i) { 1 } else { d }).collect();
    let ty = ty_cuenta(dt);
    if ejes.is_empty() {
        let s = t.clone();
        return cx.em.vago(dt, forma, move |ix| f(s.lee(ix)));
    }
    // Grupos de ejes seguidos; los que miden 1 no separan.
    let mut g: Vec<(usize, usize, bool)> = Vec::new();
    for (i, &d) in t.forma.iter().enumerate() {
        let r = ejes.contains(&i);
        match g.last_mut() {
            Some(l) if d == 1 || l.2 == r => l.1 = i + 1,
            _ => g.push((i, i + 1, if d == 1 { ejes.contains(&i) } else { r })),
        }
    }
    let n = |a: usize, b: usize| producto(&t.forma[a..b]);
    let g: Vec<_> = g.into_iter().map(|(a, b, r)| (a, b, r, n(a, b))).collect();
    // Al reducir una dimensión de fuera, por filas enteras: se lee en orden y va en paralelo.
    let ult = g.last().unwrap();
    let largo = g.iter().rfind(|x| x.2).map_or(1, |x| x.3);
    if !ult.2 && ult.3 >= 4 && largo > 1 && !t.es_cte() {
        return por_filas(cx, t, &g, forma, dt, o, &f);
    }
    let s = t.clone();
    cx.em.vago(dt, forma, move |ix| {
        fn baja(s: &Tensor, ix: &Ix, g: &[(usize, usize, bool, u64)], i: usize, tr: &[(usize, usize, Ex)], o: Bin, ty: Ty, f: &dyn Fn(Ex) -> Ex) -> Ex {
            let Some(i) = (i..g.len()).find(|&i| g[i].2) else {
                let mut tr = tr.to_vec();
                tr.extend(g.iter().filter(|x| !x.2).map(|x| (x.0, x.1, ix.tramo(x.0, x.1))));
                tr.sort_by_key(|x| x.0);
                return f(s.lee(&Ix::de_tramos(&s.forma, tr)));
            };
            fold(o, g[i].3, neutro(o, ty), |v| {
                let mut tr = tr.to_vec();
                tr.push((g[i].0, g[i].1, v));
                baja(s, ix, g, i + 1, &tr, o, ty, f)
            })
        }
        baja(&s, ix, &g, 0, &[], o, ty, &f)
    })
}

fn por_filas(cx: &mut Cx, t: &Tensor, g: &[(usize, usize, bool, u64)], forma: Vec<u64>, dt: Dt, o: Bin, f: &dyn Fn(Ex) -> Ex) -> Tensor {
    let w = g.last().unwrap().3;
    let (n, ty) = (producto(&forma), ty_cuenta(dt));
    let em = &mut cx.em;
    let h = em.hueco(ty_guarda(dt), n, None);
    let fr = Rc::new(forma[..g.last().unwrap().0].to_vec());
    let (mut hs, ()) = em.guion(vec![h], |gu, z| {
        gu.por_filas(z[0], n / w, |gu, r, b| {
            let x0 = codifica(dt, neutro(o, ty));
            gu.veces(u(w), &[], |gu, i, _| {
                gu.pon(b, i, x0);
                vec![]
            });
            let fuera = Ix::de_lin(&fr, r);
            let red: Vec<_> = g.iter().filter(|x| x.2).collect();
            let total: u64 = red.iter().map(|x| x.3).product();
            // Varias filas de una vez, en el mismo orden: el resultado se lee y se escribe menos.
            let suma = |gu: &mut super::guion::Guion, desde: Ex, cuantas: u64| {
                let trs: Vec<Vec<_>> = (0..cuantas)
                    .map(|d| {
                        let a = desde + u(d);
                        let mut queda = total;
                        let mut tr = Vec::new();
                        for x in g {
                            if x.2 {
                                queda /= x.3;
                                tr.push((x.0, x.1, if red.len() == 1 { a } else { a / u(queda) % u(x.3) }));
                            } else if x.1 < t.r() {
                                tr.push((x.0, x.1, fuera.tramo(x.0, x.1)));
                            }
                        }
                        tr
                    })
                    .collect();
                gu.veces(u(w), &[], |gu, i, _| {
                    let mut v = decodifica(dt, gu.lee(b, i));
                    for mut tr in trs {
                        tr.push((g.last().unwrap().0, t.r(), i));
                        v = v.bin(o, f(t.lee(&Ix::de_tramos(&t.forma, tr))));
                    }
                    gu.pon(b, i, codifica(dt, v));
                    vec![]
                });
            };
            // Lo que se guarda con menos cifras se redondea en cada suma: de una en una.
            let junta = if ty_guarda(dt) == ty { 8 } else { 1 };
            if total >= junta {
                gu.veces(u(total / junta), &[], |gu, q, _| {
                    suma(gu, q * u(junta), junta);
                    vec![]
                });
            }
            if !total.is_multiple_of(junta) {
                suma(gu, u(total / junta * junta), total % junta);
            }
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    em.tensor(dt, forma, f)
}

fn aplica(cx: &Cx, dt: Dt, t: &Tensor, f: impl Fn(Ex) -> Ex + 'static) -> Tensor {
    let s = t.clone();
    cx.em.vago(dt, t.forma.to_vec(), move |ix| f(s.lee(ix)))
}

fn reduce_op(o: &mut Op) -> R<Vec<Val>> {
    let n = o.quien();
    let t0 = o.t(0)?;
    let a = match o.ints("axes") {
        Some(a) => Some(a),
        None => o.opt_enteros(1)?,
    }
    .unwrap_or_default();
    let ejes: Vec<usize> = match (a.is_empty(), o.int("noop_with_empty_axes", 0) != 0) {
        (false, _) => o.ejes(&a, t0.r())?,
        (true, false) => (0..t0.r()).collect(),
        (true, true) => vec![],
    };
    let keep = o.int("keepdims", 1) != 0;
    if n == "ReduceSum" && a.is_empty() && ejes.is_empty() {
        return uno(t0);
    }
    let (dt, cuantos) = (t0.dt, ejes.iter().map(|&e| t0.forma[e]).product::<u64>());
    let cx = &mut *o.cx;
    let t = ancho(cx, &t0);
    let d = t.dt;
    // Las raíces y los logaritmos de enteros se hacen en `f64`.
    let real = |x: Ex| if x.ty().flotante() { x } else { x.como(Ty::F64) };
    let vuelve = move |x: Ex, ty: Ty| if ty.flotante() { x } else { x.satura(ty) };
    let ty = t.ty();
    let r = match n.as_str() {
        "ReduceSum" => reduce(cx, &t, &ejes, d, Bin::Add, |x| x),
        "ReduceMean" => {
            let s = reduce(cx, &t, &ejes, d, Bin::Add, |x| x);
            if cuantos == 0 && !ty.flotante() {
                return Err(o.falta("la media de ningún entero no existe"));
            }
            aplica(cx, d, &s, move |x| x / k(ty, cuantos as f64))
        }
        "ReduceProd" => reduce(cx, &t, &ejes, d, Bin::Mul, |x| x),
        "ReduceMax" | "ReduceMin" => {
            let op = if n == "ReduceMax" { Bin::Max } else { Bin::Min };
            if d == Dt::Bool {
                let b = reduce(cx, &t, &ejes, Dt::U8, op, |x| x.como(Ty::U8));
                aplica(cx, d, &b, |x| x.igual(x.k(1.0)) | x.igual(x.k(255.0)))
            } else {
                reduce(cx, &t, &ejes, d, op, |x| x)
            }
        }
        "ReduceL1" => reduce(cx, &t, &ejes, d, Bin::Add, Ex::abs),
        "ReduceSumSquare" => reduce(cx, &t, &ejes, d, Bin::Add, |x| x * x),
        "ReduceL2" => {
            let s = reduce(cx, &t, &ejes, d, Bin::Add, |x| x * x);
            aplica(cx, d, &s, move |x| vuelve(real(x).raiz(), ty))
        }
        "ReduceLogSum" => {
            let s = reduce(cx, &t, &ejes, d, Bin::Add, |x| x);
            aplica(cx, d, &s, move |x| vuelve(m::ln(real(x)), ty))
        }
        _ => {
            let f = if ty.flotante() { t } else { cx.em.vago(Dt::F64, t.forma.to_vec(), move |ix| t.lee(ix).como(Ty::F64)) };
            let l = log_suma_exp(cx, &f, &ejes);
            aplica(cx, d, &l, move |x| vuelve(x, ty))
        }
    };
    let r = if dt == d { r } else { como(o.cx, &r, dt) };
    uno(if keep { r } else { quita(&r, &ejes) })
}

fn quita(t: &Tensor, ejes: &[usize]) -> Tensor {
    t.con_forma((0..t.r()).filter(|k| !ejes.contains(k)).map(|k| t.forma[k]).collect())
}

/// `ln Σ exp x`, sin desbordar.
fn log_suma_exp(cx: &mut Cx, t: &Tensor, ejes: &[usize]) -> Tensor {
    let mx = tope(cx, t, ejes);
    let (s, m2) = (t.clone(), mx.clone());
    let e = cx.em.vago(t.dt, t.forma.to_vec(), move |ix| m::exp(s.lee(ix) - m2.lee_difunde(ix)));
    let s = reduce(cx, &e, ejes, t.dt, Bin::Add, |x| x);
    cx.em.vago(t.dt, s.forma.to_vec(), move |ix| m::ln(s.lee(ix)) + mx.lee(ix))
}

/// El mayor, o cero si no es finito: para restarlo antes de una exponencial.
fn tope(cx: &mut Cx, t: &Tensor, ejes: &[usize]) -> Tensor {
    let mx = reduce(cx, t, ejes, t.dt, Bin::Max, |x| x);
    let r = aplica(cx, t.dt, &mx, |x| (x.es_nan() | x.es_inf()).si(x.k(0.0), x));
    fija_si_salta(cx, r, t, ejes)
}

/// Si los ejes no son los últimos, el valor de cada grupo se usa en muchas filas: se guarda.
fn fija_si_salta(cx: &mut Cx, r: Tensor, t: &Tensor, ejes: &[usize]) -> Tensor {
    let cola = ejes.iter().min().map_or(1, |&a| (a..t.r()).filter(|i| !ejes.contains(i)).map(|i| t.forma[i]).product::<u64>());
    if cola > 1 && !t.es_cte() { cx.em.fijo(&r) } else { r }
}

fn arg(o: &mut Op) -> R<Vec<Val>> {
    let mayor = o.quien() == "ArgMax";
    let t = o.t(0)?;
    let a = o.eje(o.int("axis", 0), t.r())?;
    let (keep, ultimo) = (o.int("keepdims", 1) != 0, o.int("select_last_index", 0) != 0);
    let r = cual(o.cx, &t, a, mayor, ultimo);
    let r = o.cx.em.vago(Dt::I64, r.forma.to_vec(), move |ix| r.lee(ix).como(Ty::I64));
    uno(if keep { r } else { quita(&r, &[a]) })
}

/// Dónde está el mayor o el menor a lo largo de `a`.
fn cual(cx: &mut Cx, t: &Tensor, a: usize, mayor: bool, ultimo: bool) -> Tensor {
    let mx = reduce(cx, t, &[a], t.dt, if mayor { Bin::Max } else { Bin::Min }, |x| x);
    let mx = fija_si_salta(cx, mx, t, &[a]);
    let n = t.forma[a];
    let s = t.clone();
    let i = cx.em.vago(Dt::U64, t.forma.to_vec(), move |ix| {
        let (x, y) = (s.lee(ix), mx.lee_difunde(ix));
        let es = if x.ty().flotante() { x.igual(y) | x.es_nan() } else { x.igual(y) };
        es.si(ix.co(a), u(if ultimo { 0 } else { n - 1 }))
    });
    reduce(cx, &i, &[a], Dt::U64, if ultimo { Bin::Max } else { Bin::Min }, |x| x)
}

fn acumula(o: &mut Op) -> R<Vec<Val>> {
    let n = o.quien();
    let t0 = o.t(0)?;
    let (ex, rev) = (o.int("exclusive", 0) != 0, o.int("reverse", 0) != 0);
    let a = if n == "LogCumSumExp" { o.int("axis", 0) } else { o.enteros(1)?.first().copied().ok_or_else(|| o.falta("falta el eje"))? };
    let a = o.eje(a, t0.r())?;
    if t0.n() == 0 {
        return uno(t0);
    }
    let t = ancho(o.cx, &t0);
    let (d, w) = (t.forma[a], producto(&t.forma[a + 1..]));
    let ty = t.ty();
    let junta = move |x: Ex, y: Ex| match n.as_str() {
        "CumSum" => x + y,
        "CumProd" => x * y,
        _ => {
            // ln(eˣ + eʸ); con un infinito manda él, y si los dos son −∞, también.
            let (g, p) = (x.max(y), x.min(y));
            let r = g + m::log1p(m::exp(p - g));
            (x.es_nan() | y.es_nan()).si(x + y, g.es_inf().si(g, r))
        }
    };
    let ini = match o.quien().as_str() {
        "CumProd" => k(ty, 1.0),
        "CumSum" => k(ty, 0.0),
        _ => k(ty, f64::NEG_INFINITY),
    };
    let dt = t.dt;
    let em = &mut o.cx.em;
    let h = em.hueco(ty_guarda(dt), t.n(), None);
    let (mut hs, ()) = em.guion(vec![h], |g, z| {
        g.por_filas(z[0], t.n() / (d * w), |g, r, b| {
            let pos = |j: Ex| if rev { u(d - 1) - j } else { j };
            let lee = |j: Ex, i: Ex| t.lee_lin(super::expr::lin([(r, (d * w) as i64), (pos(j), w as i64), (i, 1)], 0));
            if w == 1 {
                g.veces(u(d), &[ini], |g, j, e| {
                    let s = g.sea(junta(e[0], lee(j, u(0))));
                    g.pon(b, pos(j), codifica(dt, if ex { e[0] } else { s }));
                    vec![s]
                });
                return;
            }
            let sitio = |j: Ex, i: Ex| super::expr::lin([(pos(j), w as i64), (i, 1)], 0);
            g.veces(u(w), &[], |g, i, _| {
                g.pon(b, sitio(u(0), i), codifica(dt, if ex { ini } else { junta(ini, lee(u(0), i)) }));
                vec![]
            });
            g.veces(u(d - 1), &[], |g, j, _| {
                let j1 = g.sea(j + u(1));
                g.veces(u(w), &[], |g, i, _| {
                    let v = decodifica(dt, g.lee(b, sitio(j, i)));
                    let x = lee(if ex { j } else { j1 }, i);
                    g.pon(b, sitio(j1, i), codifica(dt, junta(v, x)));
                    vec![]
                });
                vec![]
            });
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    let r = em.tensor(dt, t0.forma.to_vec(), f);
    uno(como(o.cx, &r, t0.dt))
}

fn softmax(o: &mut Op) -> R<Vec<Val>> {
    let n = o.quien();
    let t0 = o.t(0)?;
    let nueva = o.cx.opset() >= 13;
    let a = o.int("axis", if nueva { -1 } else { 1 });
    let (t, a) = if nueva {
        let a = o.eje(a, t0.r())?;
        (t0.clone(), a)
    } else {
        // Antes juntaba todas las dimensiones desde el eje.
        let a = if a == t0.r() as i64 { t0.r() } else { o.eje(a, t0.r())? };
        (t0.con_forma(vec![producto(&t0.forma[..a]), producto(&t0.forma[a..])]), 1)
    };
    let d = o.directa(0);
    let r = suaviza(o.cx, &t, a, &n, d);
    uno(r.con_forma(t0.forma.to_vec()))
}

/// Softmax, LogSoftmax o Hardmax por el eje `a`.
pub fn suaviza(cx: &mut Cx, t0: &Tensor, a: usize, n: &str, directa: Option<usize>) -> Tensor {
    if t0.n() == 0 {
        return t0.clone();
    }
    let t = ancho(cx, t0);
    let (dt, forma) = (t.dt, t.forma.to_vec());
    if n == "Hardmax" {
        let i = cual(cx, &t, a, true, false);
        let i = fija_si_salta(cx, i, &t, &[a]);
        return cx.em.vago(t0.dt, forma, move |ix| {
            let e = ix.co(a).igual(i.lee_difunde(ix));
            e.si(k(ty_cuenta(dt), 1.0), k(ty_cuenta(dt), 0.0))
        });
    }
    if n == "Softmax" {
        return reparto(cx, &t, a, t0.dt, false, directa);
    }
    let mx = tope(cx, &t, &[a]);
    let resta = {
        let t = t.clone();
        cx.em.vago(dt, forma.clone(), move |ix| t.lee(ix) - mx.lee_difunde(ix))
    };
    let e = aplica(cx, dt, &resta, m::exp);
    let s = reduce(cx, &e, &[a], dt, Bin::Add, |x| x);
    let s = aplica(cx, dt, &s, m::ln);
    let s = fija_si_salta(cx, s, &t, &[a]);
    cx.em.vago(t0.dt, forma, move |ix| resta.lee(ix) - s.lee_difunde(ix))
}

/// `Softmax` de `t` en el eje `a`. Con `vacias`, una fila entera a −∞ da ceros y no NaN.
pub fn reparto(cx: &mut Cx, t: &Tensor, a: usize, dt: Dt, vacias: bool, directa: Option<usize>) -> Tensor {
    let forma = t.forma.to_vec();
    // Se lee dos veces: para el máximo y para las exponenciales.
    let t = if cx.em.es_caro(t) { cx.em.fijo(t) } else { t.clone() };
    let mx = tope(cx, &t, &[a]);
    let t2 = t.clone();
    // Un NaN o un infinito en la fila deja el tope en cero y entonces el exponente puede pasar de él.
    let e = cx.em.vago(t.dt, forma.clone(), move |ix| m::exp(t2.lee(ix) - mx.lee_difunde(ix)));
    let entre = move |y: Ex, t: Ex| {
        // Alguna exponencial vale 1, salvo que todas sean de −∞.
        let r = y / t;
        if vacias { t.igual(t.k(0.0)).si(r.k(0.0), r) } else { r }
    };
    let (n, w) = (t.n(), forma[a]);
    if !t.es_cte() && dt == t.dt && w > 1 && producto(&forma[a + 1..]) == 1 {
        // Las exponenciales van a la propia salida, se suman y se dividen allí: sin memoria aparte.
        let ty = ty_guarda(dt);
        let h = cx.em.hueco(ty, n, directa);
        let (mut v, ()) = cx.em.guion(vec![h], |g, m| {
            g.por_filas(m[0], n / w, |g, j, b| {
                let fila = forma.clone();
                g.rellena(b, |i| e.lee(&Ix::de_tramos(&Rc::new(fila), vec![(0, a, j), (a, a + 1, i), (a + 1, e.r(), u(0))])));
                let t = g.suma(b);
                g.veces(u(w), &[], |g, i, _| {
                    let y = g.lee(b, i);
                    g.pon(b, i, entre(y, t));
                    vec![]
                });
            });
        });
        let r = cx.em.cierra(v.pop().unwrap());
        return cx.em.tensor(dt, forma, r);
    }
    // Las exponenciales se guardan: hacen falta para la suma y para el resultado.
    let e = if t.es_cte() { e } else { cx.em.fijo(&e) };
    let s = reduce(cx, &e, &[a], t.dt, Bin::Add, |x| x);
    let s = fija_si_salta(cx, s, &t, &[a]);
    cx.em.vago(dt, forma, move |ix| entre(e.lee(ix), s.lee_difunde(ix)).como(ty_cuenta(dt)))
}

// ----- Normalizaciones --------------------------------------------------------------------------

/// Media y varianza en `ejes`.
fn media_y_varianza(cx: &mut Cx, t: &Tensor, ejes: &[usize]) -> (Tensor, Tensor) {
    let n: u64 = ejes.iter().map(|&e| t.forma[e]).product();
    let s = reduce(cx, t, ejes, t.dt, Bin::Add, |x| x);
    let me = aplica(cx, t.dt, &s, move |x| x / x.k(n as f64));
    let me = fija_si_salta(cx, me, t, ejes);
    let (a, b) = (t.clone(), me.clone());
    let d = cx.em.vago(t.dt, t.forma.to_vec(), move |ix| {
        let x = a.lee(ix) - b.lee_difunde(ix);
        x * x
    });
    let v = reduce(cx, &d, ejes, t.dt, Bin::Add, |x| x);
    let v = aplica(cx, t.dt, &v, move |x| x / x.k(n as f64));
    let v = fija_si_salta(cx, v, t, ejes);
    (me, v)
}

/// La forma para que un tensor de `C` valores se repita en todo menos la dimensión 1.
fn por_canal(t: &Tensor, r: usize) -> Tensor {
    if r < 2 { t.clone() } else { t.con_forma((0..r).map(|k| if k == 1 { t.n() } else { 1 }).collect()) }
}

fn escala(cx: &Cx, x: &Tensor, me: &Tensor, inv: &Tensor, esc: Option<&Tensor>, mas: Option<&Tensor>, dt: Dt, filas: Vec<u64>) -> Tensor {
    let (x, me, inv, esc, mas) = (x.clone(), me.clone(), inv.clone(), esc.cloned(), mas.cloned());
    let mut r = cx.em.vago(dt, x.forma.to_vec(), move |ix| {
        let mut y = (x.lee(ix) - me.lee_difunde(ix)) * inv.lee_difunde(ix);
        if let Some(e) = &esc {
            y = y * e.lee_difunde(ix);
        }
        if let Some(e) = &mas {
            y = y + e.lee_difunde(ix);
        }
        y.como(ty_cuenta(dt))
    });
    r.filas = Rc::new(filas);
    r
}

fn en_tipo(cx: &Cx, t: &Tensor, dt: Dt) -> Tensor {
    if t.dt == dt { t.clone() } else { aplica(cx, dt, t, move |x| x.como(ty_cuenta(dt))) }
}

/// `x` en el tipo en que se calculan la media y la desviación, y el tipo en que salen: el de
/// `stash_type`. Si la entrada ya tiene más cifras, no se le quitan para la cuenta.
fn primera_etapa(o: &mut Op, x: &Tensor) -> R<(Tensor, Dt)> {
    let tipo = Dt::de(o.int("stash_type", 1))?;
    if !tipo.es_flotante() {
        return Err(o.falta(format!("`stash_type` tiene que ser un tipo flotante, y es {}", tipo.nombre())));
    }
    let y = ancho(o.cx, x);
    Ok((if tipo == Dt::F64 { en_tipo(o.cx, &y, tipo) } else { y }, tipo))
}

fn layer_norm(o: &mut Op) -> R<Vec<Val>> {
    let (x0, esc, mas) = (o.t(0)?, o.t(1)?, o.opt(2)?);
    let a = o.eje(o.int("axis", -1), x0.r())?;
    let eps = o.real("epsilon", 1e-5);
    o.difunde(&[&x0, &esc])?;
    let (guarda_me, guarda_inv) = (o.usada(1), o.usada(2));
    let (x, tipo) = primera_etapa(o, &x0)?;
    let cx = &mut *o.cx;
    let ejes: Vec<usize> = (a..x.r()).collect();
    let (mut me, v) = media_y_varianza(cx, &x, &ejes);
    let mut inv = aplica(cx, x.dt, &v, move |v| 1.0 / (v + eps).raiz());
    if guarda_me {
        me = cx.em.fijo(&me);
    }
    if guarda_inv {
        inv = cx.em.fijo(&inv);
    }
    let filas = vec![producto(&x.forma[..a]), producto(&x.forma[a..])];
    let (esc, mas) = (en_tipo(cx, &esc, x.dt), mas.map(|t| en_tipo(cx, &t, x.dt)));
    let y = escala(cx, &x, &me, &inv, Some(&esc), mas.as_ref(), x0.dt, filas);
    Ok(vec![Val::T(y), Val::T(en_tipo(cx, &me, tipo)), Val::T(en_tipo(cx, &inv, tipo))])
}

fn rms_norm(o: &mut Op) -> R<Vec<Val>> {
    let (x0, esc) = (o.t(0)?, o.t(1)?);
    let a = o.eje(o.int("axis", -1), x0.r())?;
    let eps = o.real("epsilon", 1e-5);
    let (x, _) = primera_etapa(o, &x0)?;
    let cx = &mut *o.cx;
    let ejes: Vec<usize> = (a..x.r()).collect();
    let n = producto(&x.forma[a..]) as f64;
    let s = reduce(cx, &x, &ejes, x.dt, Bin::Add, |x| x * x);
    let inv = aplica(cx, x.dt, &s, move |s| 1.0 / (s / n + eps).raiz());
    let esc = en_tipo(cx, &esc, x.dt);
    let mut r = {
        let x = x.clone();
        cx.em.vago(x0.dt, x.forma.to_vec(), move |ix| (x.lee(ix) * inv.lee_difunde(ix) * esc.lee_difunde(ix)).como(ty_cuenta(x0.dt)))
    };
    r.filas = Rc::new(vec![producto(&x.forma[..a]), producto(&x.forma[a..])]);
    uno(r)
}

fn group_norm(o: &mut Op) -> R<Vec<Val>> {
    let (x0, esc, mas) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let g = o.int("num_groups", 0).max(0) as u64;
    let eps = o.real("epsilon", 1e-5);
    if x0.r() < 2 || g == 0 || x0.forma[1] % g != 0 {
        return Err(o.falta("los canales tienen que ser múltiplo de `num_groups`"));
    }
    let (b, c) = (x0.forma[0], x0.forma[1]);
    let resto = producto(&x0.forma[2..]);
    let cx = &mut *o.cx;
    let x = ancho(cx, &x0).con_forma(vec![b, g, c / g, resto]);
    let (me, v) = media_y_varianza(cx, &x, &[2, 3]);
    let (me, v) = (cx.em.fijo(&me), cx.em.fijo(&v));
    let inv = aplica(cx, x.dt, &v, move |v| 1.0 / (v + eps).raiz());
    // Hasta la versión 18 había una escala por grupo; después, una por canal.
    let f = |t: &Tensor| if t.n() == c { t.con_forma(vec![1, g, c / g, 1]) } else { t.con_forma(vec![1, g, 1, 1]) };
    if [&esc, &mas].iter().any(|t| t.n() != c && t.n() != g) {
        return Err(o.falta("la escala y la suma tienen que tener un valor por canal"));
    }
    let (esc, mas) = (ancho(cx, &f(&esc)), ancho(cx, &f(&mas)));
    let y = escala(cx, &x, &me, &inv, Some(&esc), Some(&mas), x0.dt, vec![b * c, resto]);
    uno(y.con_forma(x0.forma.to_vec()))
}

fn instance_norm(o: &mut Op) -> R<Vec<Val>> {
    let (x0, esc, mas) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let eps = o.real("epsilon", 1e-5);
    if x0.r() < 3 {
        return Err(o.falta("hacen falta al menos tres dimensiones"));
    }
    let cx = &mut *o.cx;
    let x = ancho(cx, &x0);
    let ejes: Vec<usize> = (2..x.r()).collect();
    let (me, v) = media_y_varianza(cx, &x, &ejes);
    let inv = aplica(cx, x.dt, &v, move |v| 1.0 / (v + eps).raiz());
    let (esc, mas) = (ancho(cx, &por_canal(&esc, x.r())), ancho(cx, &por_canal(&mas, x.r())));
    let filas = vec![x.forma[0] * x.forma[1], producto(&x.forma[2..])];
    uno(escala(cx, &x, &me, &inv, Some(&esc), Some(&mas), x0.dt, filas))
}

fn batch_norm(o: &mut Op) -> R<Vec<Val>> {
    let x0 = o.t(0)?;
    let ts = (1..5).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let (eps, mo) = (o.real("epsilon", 1e-5), o.real("momentum", 0.9));
    let entrena = o.int("training_mode", 0) != 0;
    let r = x0.r();
    let c = if r < 2 { 1 } else { x0.forma[1] };
    if ts.iter().any(|t| t.n() != c) {
        return Err(o.falta(format!("hacen falta {c} valores por canal")));
    }
    let cx = &mut *o.cx;
    let x = ancho(cx, &x0);
    let p: Vec<Tensor> = ts.iter().map(|t| ancho(cx, &por_canal(t, r))).collect();
    let filas = vec![producto(&x.forma[..r.min(2)]), producto(&x.forma[r.min(2)..])];
    if !entrena {
        // La raíz, fuera del bucle de cada canal; con pesos constantes, al importar.
        let inv = aplica(cx, x.dt, &p[3], move |v| 1.0 / (v + eps).raiz());
        let inv = if inv.n() > 0 && p[3].es_cte() { cx.em.resuelve(&inv)? } else { inv };
        let y = escala(cx, &x, &p[2], &inv, Some(&p[0]), Some(&p[1]), x0.dt, filas);
        return Ok(vec![Val::T(y); o.n_sal.max(1)]);
    }
    let ejes: Vec<usize> = (0..r).filter(|&k| k != 1).collect();
    let (me, v) = media_y_varianza(cx, &x, &ejes);
    let (me, v) = (cx.em.fijo(&me), cx.em.fijo(&v));
    let inv = aplica(cx, x.dt, &v, move |v| 1.0 / (v + eps).raiz());
    let y = escala(cx, &x, &me, &inv, Some(&p[0]), Some(&p[1]), x0.dt, filas);
    let media = |cx: &Cx, a: &Tensor, b: &Tensor, t: &Tensor| {
        let (a, b) = (a.clone(), b.clone());
        cx.em.vago(t.dt, a.forma.to_vec(), move |ix| a.lee(ix) * mo + b.lee(ix) * (1.0 - mo)).con_forma(t.forma.to_vec())
    };
    let (rm, rv) = (media(cx, &p[2], &me, &ts[2]), media(cx, &p[3], &v, &ts[3]));
    Ok(vec![Val::T(y), Val::T(rm), Val::T(rv)])
}

fn lp_norm(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let a = o.eje(o.int("axis", -1), t0.r())?;
    let p = o.int("p", 2);
    let cx = &mut *o.cx;
    let t = ancho(cx, &t0);
    let s = match p {
        1 => reduce(cx, &t, &[a], t.dt, Bin::Add, Ex::abs),
        2 => {
            let s = reduce(cx, &t, &[a], t.dt, Bin::Add, |x| x * x);
            aplica(cx, t.dt, &s, Ex::raiz)
        }
        _ => return Err(o.falta(format!("p = {p} no está definido"))),
    };
    let s = fija_si_salta(cx, s, &t, &[a]);
    uno(cx.em.vago(t0.dt, t.forma.to_vec(), move |ix| {
        let s = s.lee_difunde(ix);
        // Con norma cero, el resultado es cero.
        t.lee(ix) / s.igual(s.k(0.0)).si(s.k(1.0), s)
    }))
}

fn mvn(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let a = o.ints("axes").unwrap_or_else(|| vec![0, 2, 3]);
    let ejes = if a.is_empty() { (0..t0.r()).collect() } else { o.ejes(&a, t0.r())? };
    let eps = o.real("epsilon", 1e-9);
    let cx = &mut *o.cx;
    let t = ancho(cx, &t0);
    let (me, v) = media_y_varianza(cx, &t, &ejes);
    let inv = aplica(cx, t.dt, &v, move |v| 1.0 / (v.raiz() + eps));
    uno(escala(cx, &t, &me, &inv, None, None, t0.dt, t.forma.to_vec()))
}

fn lrn(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let n = o.int("size", 0);
    let (al, be, bi) = (o.real("alpha", 1e-4), o.real("beta", 0.75), o.real("bias", 1.0));
    if n < 1 || t0.r() < 2 {
        return Err(o.falta("hace falta `size` y al menos dos dimensiones"));
    }
    let t = ancho(o.cx, &t0);
    let (c, antes) = (t.forma[1], (n as u64 - 1) / 2);
    let g = move |x: Ex| m::pow(x, x.k(-be));
    uno(o.cx.em.vago(t0.dt, t.forma.to_vec(), move |ix| {
        let j = ix.co(1);
        let resto = ix.tramo(2, t.r());
        let s = fold(Bin::Add, n as u64, k(t.ty(), 0.0), |q| {
            // Con envoltura, lo de antes del primero queda enorme.
            let i = super::expr::lin([(j, 1), (q, 1)], -(antes as i64));
            let ok = i.lt(u(c));
            let x = t.lee(&Ix::de_tramos(&t.forma, vec![(0, 1, ix.co(0)), (1, 2, ok.si(i, u(0))), (2, t.r(), resto)]));
            ok.si(x * x, x.k(0.0))
        });
        t.lee(ix) * g(s * (al / n as f64) + bi)
    }))
}

// ----- Pérdidas ---------------------------------------------------------------------------------

fn perdida(o: &mut Op, x: &Tensor, dt: Dt) -> R<Tensor> {
    let (q, w) = (o.t(1)?, o.opt(2)?);
    let red = o.texto("reduction", "mean");
    let salta = o.hay_int("ignore_index");
    let r = x.r();
    if r < 2 || q.r() != r - 1 || q.forma[0] != x.forma[0] || q.forma[1..] != x.forma[2..] || w.as_ref().is_some_and(|w| w.n() != x.forma[1]) {
        return Err(o.falta(format!("las clases {:?} no valen para {:?}", q.forma, x.forma)));
    }
    let cx = &mut *o.cx;
    let w = w.map(|w| ancho(cx, &w));
    let con_peso = w.is_some() || salta.is_some();
    let forma = q.forma.to_vec();
    let (qq, ww) = (q.clone(), w.clone());
    // El peso de cada muestra: cero en las que se saltan.
    let peso = move |ix: &Ix, ty: Ty| {
        let c = qq.lee(ix);
        let fuera = salta.map_or(no(), |s| c.igual(ki(c.ty(), i128::from(s))));
        let c = fuera.si(c.k(0.0), c).como(Ty::U64);
        let p = ww.as_ref().map_or(k(ty, 1.0), |w| w.lee_lin(c));
        (c, fuera.si(k(ty, 0.0), p))
    };
    let (xx, ty) = (x.clone(), x.ty());
    let p2 = peso.clone();
    let l = cx.em.vago(x.dt, forma.clone(), move |ix| {
        let (c, p) = p2(ix, ty);
        let y = xx.lee(&Ix::de_tramos(&xx.forma, vec![(0, 1, ix.co(0)), (1, 2, c), (2, r, ix.tramo(1, r - 1))]));
        // Donde el peso es cero no cuenta aunque sea infinito.
        p.igual(p.k(0.0)).si(p.k(0.0), -y * p)
    });
    let ejes: Vec<usize> = (0..r - 1).collect();
    Ok(match red.as_str() {
        "none" => como(cx, &l, dt),
        "sum" | "mean" => {
            let s = reduce(cx, &l, &ejes, x.dt, Bin::Add, |x| x).con_forma(vec![]);
            if red == "sum" {
                return Ok(como(cx, &s, dt));
            }
            let n = q.n() as f64;
            let p = if con_peso {
                let p = cx.em.vago(x.dt, forma, move |ix| peso(ix, ty).1);
                reduce(cx, &p, &ejes, x.dt, Bin::Add, |x| x).con_forma(vec![])
            } else {
                cx.em.vago(x.dt, vec![], move |_| k(ty, n))
            };
            cx.em.vago(dt, vec![], move |ix| s.lee(ix) / p.lee(ix))
        }
        _ => return Err(o.falta(format!("`reduction` = `{red}` no existe"))),
    })
}

fn nll(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    let a = ancho(o.cx, &x);
    uno(perdida(o, &a, x.dt)?)
}

fn entropia(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    if x.r() < 2 {
        return Err(o.falta("hacen falta al menos dos dimensiones"));
    }
    let a = ancho(o.cx, &x);
    let l = suaviza(o.cx, &a, 1, "LogSoftmax", None);
    let l = o.cx.em.fijo(&l);
    let p = perdida(o, &l, x.dt)?;
    Ok(vec![Val::T(p), Val::T(como(o.cx, &l, x.dt))])
}
