//! RNN, GRU y LSTM.
//!
//! El producto de las entradas se hace de una vez para toda la secuencia; en cada paso solo queda
//! el del estado, que depende del paso anterior.

use super::control::{Veces, ceros, repite};
use super::elem::{activa, mapa};
use super::emite::Tensor;
use super::expr::{Ex, Ty, lin, u};
use super::forma::{corta, junta, tajada, traspone};
use super::linear::por;
use super::modelo::Attr;
use super::reduce::{ancho, como};
use super::{Cx, Hace, Op, R, Val};
use std::rc::Rc;

pub fn busca(op: &str) -> Option<Hace> {
    matches!(op, "RNN" | "GRU" | "LSTM").then_some(recurrente as Hace)
}

type Act = Rc<dyn Fn(Ex) -> Ex>;

fn activaciones(o: &Op, nd: usize, serie: &[&str]) -> R<Vec<Vec<Act>>> {
    let n = serie.len();
    let nombres: Vec<String> = match o.attr("activations") {
        Some(Attr::Ss(v)) if v.len() >= n * nd => v.iter().map(|s| String::from_utf8_lossy(s).into_owned()).collect(),
        Some(Attr::Ss(v)) if v.is_empty() => serie.iter().cycle().take(n * nd).map(|s| s.to_string()).collect(),
        None => serie.iter().cycle().take(n * nd).map(|s| s.to_string()).collect(),
        _ => return Err(o.falta(format!("hacen falta {} activaciones", n * nd))),
    };
    let lista = |k: &str| if let Some(Attr::Fs(v)) = o.attr(k) { v.iter().map(|x| x.to_string().parse().unwrap()).collect() } else { vec![] };
    let (mut al, mut be) = (lista("activation_alpha").into_iter(), lista("activation_beta").into_iter());
    let mut r = Vec::new();
    for x in nombres.iter().take(n * nd) {
        // Cada una toma los valores que usa, en orden.
        let l = x.to_ascii_lowercase();
        let a: Option<f64> = if matches!(l.as_str(), "affine" | "leakyrelu" | "thresholdedrelu" | "scaledtanh" | "hardsigmoid" | "elu") { al.next() } else { None };
        let b: Option<f64> = if matches!(l.as_str(), "affine" | "scaledtanh" | "hardsigmoid") { be.next() } else { None };
        r.push(Rc::from(activa(x, a, b).ok_or_else(|| o.falta(format!("la activación `{x}` no existe")))?));
    }
    Ok(r.chunks(n).map(<[Act]>::to_vec).collect())
}

fn recurrente(o: &mut Op) -> R<Vec<Val>> {
    let q = o.quien();
    let (np, serie): (u64, &[&str]) = match q.as_str() {
        "RNN" => (1, &["Tanh"]),
        "GRU" => (3, &["Sigmoid", "Tanh"]),
        _ => (4, &["Sigmoid", "Tanh", "Tanh"]),
    };
    let (x0, w0, r0) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let lotes_primero = o.int("layout", 0) != 0;
    let dir = o.texto("direction", "forward");
    let nd = match dir.as_str() {
        "forward" | "reverse" => 1,
        "bidirectional" => 2usize,
        _ => return Err(o.falta(format!("`direction` = `{dir}` no existe"))),
    };
    if x0.r() != 3 || w0.r() != 3 || r0.r() != 3 {
        return Err(o.falta("los datos y los pesos tienen que tener tres dimensiones"));
    }
    let h = r0.forma[2];
    let x = if lotes_primero { traspone(o.cx, &x0, &[1, 0, 2]) } else { x0.clone() };
    let (seq, b, en) = (x.forma[0], x.forma[1], x.forma[2]);
    if h == 0 || *w0.forma != [nd as u64, np * h, en] || *r0.forma != [nd as u64, np * h, h] || o.hay_int("hidden_size").is_some_and(|x| x as u64 != h) {
        return Err(o.falta(format!("los pesos {:?} y {:?} no van con unos datos {:?}", w0.forma, r0.forma, x0.forma)));
    }
    let dt0 = x0.dt;
    let (x, w, r) = (ancho(o.cx, &x), ancho(o.cx, &w0), ancho(o.cx, &r0));
    let dt = x.dt;
    let opcional = |o: &Op, i: usize, f: &[u64]| -> R<Option<Tensor>> {
        match o.opt(i)? {
            Some(t) if *t.forma == f => Ok(Some(ancho(o.cx, &t))),
            Some(t) => Err(o.falta(format!("la entrada {i} tiene forma {:?} y hacía falta {f:?}", t.forma))),
            None => Ok(None),
        }
    };
    let ndu = nd as u64;
    let est = if lotes_primero { [b, ndu, h] } else { [ndu, b, h] };
    let bias = opcional(o, 3, &[ndu, 2 * np * h])?;
    let lens = o.opt(4)?.filter(|t| !t.enteros().is_some_and(|v| v.iter().all(|&x| x == seq as i64)));
    if lens.as_ref().is_some_and(|t| *t.forma != [b]) {
        return Err(o.falta("`sequence_lens` tiene que dar un largo por elemento del lote"));
    }
    let h0 = opcional(o, 5, &est)?;
    let (c0, pe) = if q == "LSTM" { (opcional(o, 6, &est)?, opcional(o, 7, &[ndu, 3 * h])?) } else { (None, None) };
    let acts = activaciones(o, nd, serie)?;
    let tope = o.attr("clip").map(|_| o.real("clip", 0.0));
    let (antes, junto) = (o.int("linear_before_reset", 0) != 0, o.int("input_forget", 0) != 0);
    let usa_y = o.usada(0);
    let lens = lens.map(|t| o.cx.em.fijo(&t));

    let mut ys = Vec::new();
    let (mut hf, mut cf) = (Vec::new(), Vec::new());
    for d in 0..nd {
        let al_reves = dir == "reverse" || d == 1;
        let de = |cx: &Cx, t: &Tensor| tajada(cx, t, 0, d as u64, 1).con_forma(t.forma[1..].to_vec());
        let (wd, rd) = (de(o.cx, &w), de(o.cx, &r));
        // Lo que entra y no depende del estado: `[pasos · lote, puertas · h]`.
        let wt = traspone(o.cx, &wd, &[1, 0]);
        let mut xw = por(o.cx, &x.con_forma(vec![seq * b, en]), &wt, dt)?;
        let sesgo = bias.as_ref().map(|t| de(o.cx, t));
        let rb = |cx: &Cx, i: u64| sesgo.as_ref().map(|s| tajada(cx, s, 0, (np + i) * h, h));
        if let Some(s) = &sesgo {
            let wb = tajada(o.cx, s, 0, 0, np * h);
            let mut rbb = tajada(o.cx, s, 0, np * h, np * h);
            if q == "GRU" && antes {
                // El de la candidata entra antes de su puerta.
                let t = rbb.clone();
                rbb = o.cx.em.vago(dt, vec![np * h], move |ix| {
                    let i = ix.co(0);
                    i.lt(u(2 * h)).si(t.lee_lin(i), t.lee_lin(i).k(0.0))
                });
            }
            xw = mapa(o, dt, &[&xw, &wb, &rbb], |v| v[0] + (v[1] + v[2]))?;
        }
        let xw = if seq * b > 0 { o.cx.em.fijo(&xw) } else { xw }.con_forma(vec![seq, b, np * h]);
        let estado = |o: &mut Op, t: &Option<Tensor>| match t {
            Some(t) => {
                let t = if lotes_primero { traspone(o.cx, t, &[1, 0, 2]) } else { t.clone() };
                tajada(o.cx, &t, 0, d as u64, 1).con_forma(vec![b, h])
            }
            None => ceros(o.cx, dt, vec![b, h]),
        };
        let mut ini = vec![estado(o, &h0)];
        if q == "LSTM" {
            ini.push(estado(o, &c0));
        }
        if seq == 0 || b == 0 {
            hf.push(ini[0].clone());
            cf.extend(ini.get(1).cloned());
            ys.push(o.cx.em.constante(dt, vec![seq, b, h], vec![]));
            continue;
        }
        // Los pesos, en memoria: se leen en cada paso.
        let rd = o.cx.em.fijo(&rd);
        let pd = pe.as_ref().map(|t| {
            let t = de(o.cx, t);
            o.cx.em.fijo(&t)
        });
        let sesgo_r = if q == "GRU" && antes { rb(o.cx, 2) } else { None }.map(|t| o.cx.em.fijo(&t));
        let act = &acts[d];
        let (lens, q, usa_y) = (lens.clone(), q.as_str(), usa_y);
        let (fin, sal, _) = repite(o.cx, Veces { tope: Some(seq), max: None }, &ini, |cx, p, est| {
            let (h_, xw) = (est[0].clone(), xw.clone());
            let lens2 = lens.clone();
            // El paso de cada elemento del lote: al revés, cada uno empieza por su final.
            let paso = move |i: Ex| match (&lens2, al_reves) {
                (_, false) => p,
                (None, true) => u(seq - 1) - p,
                (Some(l), true) => {
                    let n = l.lee_lin(i).como(Ty::U64);
                    p.lt(n).si(n - u(1) - p, u(0))
                }
            };
            let recorta = move |x: Ex| tope.map_or(x, |t| x.max(x.k(-t)).min(x.k(t)));
            let rt = traspone(cx, &rd, &[1, 0]);
            let puertas = |cx: &mut Cx, a: u64, n: u64, est: &Tensor| -> R<Tensor> {
                let r = tajada(cx, &rt, 1, a * h, n * h);
                let y = por(cx, est, &r, dt)?;
                let (xw, paso) = (xw.clone(), paso.clone());
                let mut t = cx.em.vago(dt, vec![b, n * h], move |ix| {
                    let i = ix.co(0);
                    y.lee(ix) + xw.lee_co(&[paso(i), i, lin([(ix.co(1), 1)], (a * h) as i64)])
                });
                t.plano = true;
                Ok(cx.em.fijo(&t))
            };
            let mut nuevos = match q {
                "RNN" => {
                    let g = puertas(cx, 0, 1, &h_)?;
                    let f = act[0].clone();
                    vec![cx.em.vago(dt, vec![b, h], move |ix| f(recorta(g.lee(ix))))]
                }
                "GRU" => {
                    let zr = puertas(cx, 0, 2, &h_)?;
                    let (f, g) = (act[0].clone(), act[1].clone());
                    let (zr2, h2, f2) = (zr.clone(), h_.clone(), f.clone());
                    let hh = if antes {
                        let rh = tajada(cx, &rt, 1, 2 * h, h);
                        let y = por(cx, &h_, &rh, dt)?;
                        let y = cx.em.fijo(&y);
                        let (xw, paso, sb) = (xw.clone(), paso.clone(), sesgo_r.clone());
                        cx.em.vago(dt, vec![b, h], move |ix| {
                            let (i, j) = (ix.co(0), ix.co(1));
                            let r = f2(recorta(zr2.lee_co(&[i, j + u(h)])));
                            let v = y.lee(ix);
                            let v = sb.as_ref().map_or(v, |s| v + s.lee_lin(j));
                            xw.lee_co(&[paso(i), i, j + u(2 * h)]) + r * v
                        })
                    } else {
                        let rh = cx.em.vago(dt, vec![b, h], move |ix| f2(recorta(zr2.lee_co(&[ix.co(0), ix.co(1) + u(h)]))) * h2.lee(ix));
                        let rh = cx.em.fijo(&rh);
                        puertas(cx, 2, 1, &rh)?
                    };
                    let h2 = h_.clone();
                    vec![cx.em.vago(dt, vec![b, h], move |ix| {
                        let z = f(recorta(zr.lee_co(&[ix.co(0), ix.co(1)])));
                        (1.0 - z) * g(recorta(hh.lee(ix))) + z * h2.lee(ix)
                    })]
                }
                _ => {
                    // Puertas en el orden de los pesos: entrada, salida, olvido, celda.
                    let g = puertas(cx, 0, 4, &h_)?;
                    let c_ = est[1].clone();
                    let (f, gg, hh) = (act[0].clone(), act[1].clone(), act[2].clone());
                    let (g2, f2, pd2) = (g.clone(), f.clone(), pd.clone());
                    let mira = move |pd: &Option<Tensor>, n: u64, j: Ex, x: Ex, c: Ex| pd.as_ref().map_or(x, |p| x + p.lee_lin(j + u(n * h)) * c);
                    let c1 = cx.em.vago(dt, vec![b, h], move |ix| {
                        let (i, j) = (ix.co(0), ix.co(1));
                        let en = |n: u64| g2.lee_co(&[i, j + u(n * h)]);
                        let c = c_.lee(ix);
                        let it = f2(recorta(mira(&pd2, 0, j, en(0), c)));
                        let ft = if junto { 1.0 - it } else { f2(recorta(mira(&pd2, 2, j, en(2), c))) };
                        ft * c + it * gg(recorta(en(3)))
                    });
                    let c1 = cx.em.fijo(&c1);
                    let (c2, pd) = (c1.clone(), pd.clone());
                    let h1 = cx.em.vago(dt, vec![b, h], move |ix| {
                        let (i, j) = (ix.co(0), ix.co(1));
                        let c = c2.lee(ix);
                        f(recorta(mira(&pd, 1, j, g.lee_co(&[i, j + u(h)]), c))) * hh(c)
                    });
                    vec![h1, c1]
                }
            };
            for t in &mut nuevos {
                t.filas = Rc::new(vec![b, h]);
            }
            let mut sal = vec![];
            match &lens {
                Some(l) => {
                    // Quien ya ha acabado se queda como estaba, y saca ceros.
                    let vive = |cx: &mut Cx, t: &Tensor, si_no: Option<Tensor>| {
                        let (t, l) = (t.clone(), l.clone());
                        cx.em.vago(dt, vec![b, h], move |ix| {
                            let y = t.lee(ix);
                            p.lt(l.lee_lin(ix.co(0)).como(Ty::U64)).si(y, si_no.as_ref().map_or(y.k(0.0), |s| s.lee(ix)))
                        })
                    };
                    for i in 0..nuevos.len() {
                        let t = cx.em.fijo(&nuevos[i]);
                        if i == 0 && usa_y {
                            sal.push(vive(cx, &t, None));
                        }
                        nuevos[i] = vive(cx, &t, Some(est[i].clone()));
                    }
                }
                None => {
                    if usa_y {
                        nuevos[0] = cx.em.fijo(&nuevos[0]);
                        sal.push(nuevos[0].clone());
                    }
                }
            }
            Ok((None, nuevos, sal))
        })?;
        hf.push(fin[0].clone());
        cf.extend(fin.get(1).cloned());
        if let Some(y) = sal.first() {
            ys.push(match (&lens, al_reves) {
                (_, false) => y.clone(),
                (None, true) => corta(o.cx, y, &[(seq as i64 - 1, -1, seq), (0, 1, b), (0, 1, h)]),
                (Some(l), true) => {
                    let (y, l) = (y.clone(), l.clone());
                    o.cx.em.vago(dt, vec![seq, b, h], move |ix| {
                        let (t, i) = (ix.co(0), ix.co(1));
                        let n = l.lee_lin(i).como(Ty::U64);
                        let ok = t.lt(n);
                        let v = y.lee_co(&[ok.si(n - u(1) - t, u(0)), i, ix.co(2)]);
                        ok.si(v, v.k(0.0))
                    })
                }
            });
        }
    }
    // `[pasos, direcciones, lote, h]`, o con el lote delante.
    let estados = |cx: &mut Cx, v: &[Tensor]| -> R<Val> {
        let v: Vec<Tensor> = v.iter().map(|t| como(cx, t, dt0).con_forma(vec![1, b, h])).collect();
        let t = if v.len() == 1 { v[0].clone() } else { junta(cx, &v, 0, None)? };
        Ok(Val::T(if lotes_primero { traspone(cx, &t, &[1, 0, 2]) } else { t }))
    };
    let y = if usa_y {
        let v: Vec<Tensor> = ys.iter().map(|t| como(o.cx, t, dt0).con_forma(vec![seq, 1, b, h])).collect();
        let t = if v.len() == 1 { v[0].clone() } else { junta(o.cx, &v, 1, None)? };
        Val::T(if lotes_primero { traspone(o.cx, &t, &[2, 0, 1, 3]) } else { t })
    } else {
        Val::Opt(None)
    };
    let mut r = vec![y, estados(o.cx, &hf)?];
    if q == "LSTM" {
        r.push(estados(o.cx, &cf)?);
    }
    Ok(r)
}
