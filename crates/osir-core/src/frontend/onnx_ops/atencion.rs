//! Atención: la de siempre, la lineal con estado, y las posiciones giradas.

use super::control::ceros;
use super::elem::mapa;
use super::emite::{Calcula2, Ix, Tensor, ty_guarda};
use super::expr::{Ex, Ty, k, lin, u};
use super::forma::{junta, traspone};
use super::linear::por;
use super::mates as m;
use super::modelo::Dt;
use super::reduce::{ancho, como, reparto};
use super::{Cx, Hace, Op, R, Val, uno};

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "Attention" => atencion,
        "LinearAttention" => lineal,
        "RotaryEmbedding" => gira,
        _ => return None,
    })
}

/// `[lote, cabezas, pasos, ancho]`, venga como venga.
fn cabezas(o: &Op, t: &Tensor, n: Option<i64>) -> R<Tensor> {
    match (t.r(), n) {
        (4, _) => Ok(t.clone()),
        (3, Some(n)) if n > 0 && t.forma[2].is_multiple_of(n as u64) => {
            let n = n as u64;
            Ok(traspone(o.cx, &t.con_forma(vec![t.forma[0], t.forma[1], n, t.forma[2] / n]), &[0, 2, 1, 3]))
        }
        _ => Err(o.falta(format!("{:?} no se puede partir en cabezas ({n:?})", t.forma))),
    }
}

fn atencion(o: &mut Op) -> R<Vec<Val>> {
    let (q0, k0, v0) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let dtq = q0.dt;
    let q = cabezas(o, &q0, o.hay_int("q_num_heads"))?;
    let (kn, vn) = (cabezas(o, &k0, o.hay_int("kv_num_heads"))?, cabezas(o, &v0, o.hay_int("kv_num_heads"))?);
    let (masc, pk, pv, llenos) = (o.opt(3)?, o.opt(4)?, o.opt(5)?, o.opt(6)?);
    let pasa = match (&pk, &pv) {
        (Some(p), Some(_)) => p.forma[2],
        (None, None) => 0,
        _ => return Err(o.falta("`past_key` y `past_value` van juntos")),
    };
    let con = |o: &mut Op, p: Option<Tensor>, t: &Tensor| match p {
        Some(p) if p.r() == 4 && p.dt == t.dt => {
            let j = junta(o.cx, &[p, t.clone()], 2, None)?;
            Ok(o.cx.em.fijo(&j))
        }
        Some(_) => Err(o.falta("el estado tiene que ser como los datos nuevos")),
        None => Ok(t.clone()),
    };
    let (kk, vv) = (con(o, pk, &kn)?, con(o, pv, &vn)?);
    let (b, hq, s, d) = (q.forma[0], q.forma[1], q.forma[2], q.forma[3]);
    let (hk, tt, dv) = (kk.forma[1], kk.forma[2], vv.forma[3]);
    if kk.forma[0] != b || vv.forma[..3] != kk.forma[..3] || kk.forma[3] != d || hk == 0 || hq % hk != 0 || d == 0 {
        return Err(o.falta(format!("las formas {:?}, {:?} y {:?} no van juntas", q.forma, kk.forma, vv.forma)));
    }
    let presente = (kk.clone(), vv.clone());
    let modo = o.int("qk_matmul_output_mode", 0);
    let guarda = o.usada(3);
    let (q, kk, vv) = (ancho(o.cx, &q), ancho(o.cx, &kk), ancho(o.cx, &vv));
    let dt = q.dt;
    let g = hq / hk;
    let esc = if o.attr("scale").is_some() { o.real("scale", 0.0) } else { 1.0 / (d as f64).sqrt() };
    let esc = if esc == 0.0 { 1.0 / (d as f64).sqrt() } else { esc };
    // Las cabezas que comparten clave van como más filas del mismo producto.
    let q2 = if g == 1 { q.clone() } else { o.cx.em.fijo(&q).con_forma(vec![b, hk, g * s, d]) };
    let kt = traspone(o.cx, &kk, &[0, 1, 3, 2]);
    let todas = vec![b, hq, s, tt];
    let mut x = por(o.cx, &q2, &kt, dt).map_err(|e| o.falta(e))?.con_forma(todas.clone());
    x = mapa(o, dt, &[&x], move |v| v[0] * esc)?;
    let mut saca = None;
    if guarda && modo == 0 {
        x = o.cx.em.fijo(&x);
        saca = Some(x.clone());
    }
    let tapa = o.real("softcap", 0.0);
    if tapa != 0.0 {
        x = mapa(o, dt, &[&x], move |v| m::tanh(v[0] / tapa) * tapa)?;
    }
    if guarda && modo == 1 {
        x = o.cx.em.fijo(&x);
        saca = Some(x.clone());
    }
    // Lo que no se puede mirar vale −∞.
    let causal = o.int("is_causal", 0) != 0;
    let (izq, der) = (o.int("left_window_size", -1), o.int("right_window_size", -1));
    let masc = match masc {
        Some(t) if t.r() > 4 || t.r() == 0 => return Err(o.falta("la máscara tiene que tener de una a cuatro dimensiones")),
        Some(t) => {
            let mut f = vec![1; 4 - t.r()];
            f.extend(t.forma.iter());
            let t = o.cx.em.fijo(&t).con_forma(f);
            if [b, hq, s].iter().zip(t.forma.iter()).any(|(&a, &b)| b != 1 && a != b) || (t.forma[3] > tt && t.forma[3] != 1) {
                return Err(o.falta(format!("la máscara {:?} no vale para {todas:?}", t.forma)));
            }
            Some(t)
        }
        None => None,
    };
    let hay = masc.is_some() || causal || izq >= 0 || der >= 0 || llenos.is_some();
    if hay {
        let llenos2 = llenos.clone();
        let base = x.clone();
        let mut y = o.cx.em.vago(dt, todas.clone(), move |ix| {
            let (bb, i, j) = (ix.co(0), ix.co(2).como(Ty::I64), ix.co(3).como(Ty::I64));
            let mut ok = super::expr::si();
            let n = llenos2.as_ref().map(|t| t.lee_lin(bb).como(Ty::I64));
            let en = match n {
                Some(n) if pasa == 0 => i + n - n.k(s as f64),
                _ => i + i.k(pasa as f64),
            };
            if let Some(n) = n {
                ok = ok & j.lt(n);
            }
            if causal {
                ok = ok & j.le(en);
            }
            if izq >= 0 {
                ok = ok & j.ge(en - en.k(izq as f64));
            }
            if der >= 0 {
                ok = ok & j.le(en + en.k(der as f64));
            }
            let mut v = base.lee(ix);
            if let Some(t) = &masc {
                let mt = t.forma[3];
                let jj = ix.co(3);
                let (jj, dentro) = if mt == 1 { (u(0), super::expr::si()) } else { (jj.lt(u(mt)).si(jj, u(0)), jj.lt(u(mt))) };
                ok = ok & dentro;
                let uno_ = |a: usize| if t.forma[a] == 1 { u(0) } else { ix.co(a) };
                let y = t.lee_co(&[uno_(0), uno_(1), uno_(2), jj]);
                if t.dt == Dt::Bool {
                    ok = ok & y;
                } else {
                    v = v + y.como(v.ty());
                }
            }
            ok.si(v, v.k(f64::NEG_INFINITY))
        });
        y.plano = x.plano;
        x = y;
    }
    x = o.cx.em.fijo(&x);
    if guarda && modo == 2 {
        saca = Some(x.clone());
    }
    let prec = match o.int("softmax_precision", 0) {
        0 => dt,
        n => Dt::de(n)?,
    };
    let p = if prec == dt { x } else { let t = super::ty_cuenta_de(prec); let y = o.cx.em.vago(prec, x.forma.to_vec(), move |ix| x.lee(ix).como(t)); let y = ancho(o.cx, &y); o.cx.em.fijo(&y) };
    let p = if tt == 0 { p } else { reparto(o.cx, &p, 3, dt, hay, None) };
    let p = o.cx.em.fijo(&p);
    if guarda && modo == 3 {
        saca = Some(p.clone());
    }
    let y = por(o.cx, &p.con_forma(vec![b, hk, g * s, tt]), &vv, dt).map_err(|e| o.falta(e))?;
    let y = if q0.r() == 3 {
        let y = o.cx.em.fijo(&y).con_forma(vec![b, hq, s, dv]);
        traspone(o.cx, &y, &[0, 2, 1, 3]).con_forma(vec![b, s, hq * dv])
    } else {
        y.con_forma(vec![b, hq, s, dv])
    };
    let plano = y.plano;
    let mut y = como(o.cx, &y, dtq);
    y.plano = plano;
    let mut r = vec![Val::T(y), Val::T(presente.0), Val::T(presente.1)];
    if let Some(t) = saca {
        r.push(Val::T(como(o.cx, &t, dtq)));
    }
    Ok(r)
}

fn gira(o: &mut Op) -> R<Vec<Val>> {
    let (x0, c, s, pos) = (o.t(0)?, o.t(1)?, o.t(2)?, o.opt(3)?);
    let x = cabezas(o, &x0, o.hay_int("num_heads").or(Some(0)))?;
    let (b, h, n, d) = (x.forma[0], x.forma[1], x.forma[2], x.forma[3]);
    let rot = match o.int("rotary_embedding_dim", 0) {
        0 => d,
        r => r as u64,
    };
    let mitad = rot / 2;
    let bien = match &pos {
        Some(p) => *p.forma == [b, n] && c.r() == 2,
        None => c.r() == 3 && (c.forma[0] == b || c.forma[0] == 1) && c.forma[1] == n,
    };
    if rot > d || rot % 2 != 0 || !bien || c.forma != s.forma || c.forma.last() != Some(&mitad) {
        return Err(o.falta(format!("los cosenos {:?} no van con {:?}", c.forma, x0.forma)));
    }
    let dt = x.dt;
    if x.n() == 0 {
        return uno(x0);
    }
    let x = o.cx.em.fijo(&ancho(o.cx, &x0));
    let (c, s) = (ancho(o.cx, &c), ancho(o.cx, &s));
    let tres = x0.r() == 3;
    // Fila a fila: `[lote, cabezas, pasos]` en el orden en que está la memoria.
    let fuera = std::rc::Rc::new(if tres { vec![b, n, h] } else { vec![b, h, n] });
    let lugar = move |f: Ex| {
        let ix = Ix::de_lin(&fuera, f);
        (ix.co(0), if tres { ix.co(1) } else { ix.co(2) })
    };
    let max = c.forma[0];
    let lee = move |t: &Tensor, f: Ex, i: Ex| {
        let (bb, p) = lugar(f);
        match &pos {
            Some(ps) => t.lee_co(&[super::forma::indice(ps.lee_co(&[bb, p]), max), i]),
            None => t.lee_co(&[if t.forma[0] == 1 { u(0) } else { bb }, p, i]),
        }
    };
    let cod = move |v: Ex| super::emite::codifica(dt, v);
    let mut hu = o.cx.em.hueco(ty_guarda(dt), x.n(), None);
    let dato = move |f: Ex, i: Ex, mas: u64| x.lee_lin(lin([(f, d as i64), (i, 1)], mas as i64));
    let filas = b * h * n;
    if o.int("interleaved", 0) != 0 {
        let forma = std::rc::Rc::new(vec![filas, d]);
        let f = move |ix: &Ix| {
            let (f, i) = (ix.co(0), ix.co(1));
            let (p, lado) = (i / u(2), i % u(2));
            let gira = i.lt(u(rot));
            let q = gira.si(p, u(0));
            let (co, se) = (lee(&c, f, q), lee(&s, f, q));
            let (a, z) = (dato(f, p * u(2), 0), dato(f, p * u(2), u64::from(d > 1)));
            let y = lado.igual(u(0)).si(co * a - se * z, se * a + co * z);
            cod(gira.si(y, lado.igual(u(0)).si(a, z)))
        };
        if d % 2 != 0 {
            return Err(o.falta("el ancho de cada cabeza tiene que ser par"));
        }
        o.cx.em.llena_con(&mut hu, &forma, &[filas, d / 2, 2], &f);
    } else {
        let (d1, d2, l1, l2) = (dato.clone(), dato.clone(), lee.clone(), lee);
        let (c1, s1) = (c.clone(), s.clone());
        let partes: Vec<(u64, Calcula2)> = vec![
            (mitad, Box::new(move |f, i| cod(l1(&c1, f, i) * d1(f, i, 0) - l1(&s1, f, i) * d1(f, i, mitad)))),
            (mitad, Box::new(move |f, i| cod(l2(&s, f, i) * d2(f, i, 0) + l2(&c, f, i) * d2(f, i, mitad)))),
            (d - rot, Box::new(move |f, i| cod(dato(f, i, rot)))),
        ];
        o.cx.em.llena_tramos(&mut hu, filas, &partes);
    }
    let f = o.cx.em.cierra(hu);
    uno(o.cx.em.tensor(dt, x0.forma.to_vec(), f))
}

// ----- Atención lineal --------------------------------------------------------------------------

fn lineal(o: &mut Op) -> R<Vec<Val>> {
    let (q0, k0, v0, pas, dec, be) = (o.t(0)?, o.t(1)?, o.t(2)?, o.opt(3)?, o.opt(4)?, o.opt(5)?);
    let regla = o.texto("update_rule", "gated_delta");
    let (olvida, delta) = match regla.as_str() {
        "linear" => (false, false),
        "gated" => (true, false),
        "delta" => (false, true),
        "gated_delta" => (true, true),
        _ => return Err(o.falta(format!("`update_rule` = `{regla}` no existe"))),
    };
    let n = |k: &str| o.int(k, 0).max(0) as u64;
    let (hq, hk, hv0) = (n("q_num_heads"), n("kv_num_heads"), n("v_num_heads"));
    let hv = if hv0 == 0 { hk } else { hv0 };
    if q0.r() != 3 || k0.r() != 3 || v0.r() != 3 || hq == 0 || hk == 0 || o.int("v_num_heads", 0) < 0 || q0.forma[2] % hq != 0 || v0.forma[2] % hv != 0 || (hv0 == 0 && hq % hk != 0) || (hv0 > 0 && (hq != hk || hv % hk != 0)) {
        return Err(o.falta("las cabezas no van con las formas"));
    }
    let (b, t, dk, dv) = (q0.forma[0], q0.forma[1], q0.forma[2] / hq, v0.forma[2] / hv);
    let bien = dk > 0
        && dv > 0
        && *k0.forma == [b, t, hk * dk]
        && *v0.forma == [b, t, hv * dv]
        && dec.is_some() == olvida
        && be.is_some() == delta
        && dec.as_ref().is_none_or(|d| *d.forma == [b, t, hv] || *d.forma == [b, t, hv * dk])
        && be.as_ref().is_none_or(|d| *d.forma == [b, t, hv] || *d.forma == [b, t, 1])
        && pas.as_ref().is_none_or(|p| *p.forma == [b, hv, dk, dv]);
    if !bien {
        return Err(o.falta("las entradas no van juntas"));
    }
    let (dtq, dts) = (q0.dt, pas.as_ref().map_or(q0.dt, |p| p.dt));
    let esc = match o.real("scale", 0.0) {
        0.0 => 1.0 / (dk as f64).sqrt(),
        x => x,
    };
    // Todo en `f32`.
    let f32_ = |cx: &mut Cx, t: &Tensor| {
        let x = como(cx, t, Dt::F32);
        cx.em.fijo(&x)
    };
    let (q, kk, v) = (f32_(o.cx, &q0), f32_(o.cx, &k0), f32_(o.cx, &v0));
    let pas = match pas {
        Some(p) => f32_(o.cx, &p),
        None => ceros(o.cx, Dt::F32, vec![b, hv, dk, dv]),
    };
    let dec = dec.map(|d| {
        let x = como(o.cx, &d, Dt::F32);
        let y = o.cx.em.vago(Dt::F32, x.forma.to_vec(), move |ix| m::exp(x.lee(ix)));
        o.cx.em.fijo(&y)
    });
    let be = be.map(|x| f32_(o.cx, &x));
    // Cabezas de salida por cada una con estado, y cuántas con estado comparten clave.
    let (g, comp) = if hv0 == 0 { (hq / hk, 1) } else { (1, hv / hk) };
    let guarda = o.usada(2);
    let (tam, sal) = (dk * dv, g * t * dv);
    let traza = if guarda { t * tam } else { 0 };
    // Cada fila es una cabeza: su estado, lo que añade cada paso, lo que saca y la traza.
    let fila = tam + dv + sal + traza;
    let em = &mut o.cx.em;
    if b == 0 {
        return Err(o.falta("un lote vacío no está admitido"));
    }
    let h = em.hueco(Ty::F32, b * hv * fila, None);
    let cero = k(Ty::F32, 0.0);
    let (mut hs, ()) = em.guion(vec![h], |gu, z| {
        gu.por_filas(z[0], b * hv, |gu, f, w| {
            let (bb, h) = (f / u(hv), f % u(hv));
            let kh = h / u(comp);
            gu.veces(u(tam), &[], |gu, i, _| {
                gu.pon(w, i, pas.lee_lin(lin([(f, tam as i64), (i, 1)], 0)));
                vec![]
            });
            if t == 0 {
                return;
            }
            let (un, on, tn) = (tam, tam + dv, tam + dv + sal);
            gu.veces(u(t), &[], |gu, p, _| {
                let en = |t: &Tensor, h: Ex, d: u64, i: Ex| t.lee_co(&[bb, p, lin([(h, d as i64), (i, 1)], 0)]);
                if olvida {
                    let d = dec.as_ref().unwrap();
                    gu.veces(u(dk), &[], |gu, i, _| {
                        let x = if d.forma[2] == hv { d.lee_co(&[bb, p, h]) } else { en(d, h, dk, i) };
                        let x = gu.sea(x);
                        gu.veces(u(dv), &[], |gu, j, _| {
                            let a = lin([(i, dv as i64), (j, 1)], 0);
                            let y = gu.lee(w, a);
                            gu.pon(w, a, y * x);
                            vec![]
                        });
                        vec![]
                    });
                }
                if delta {
                    gu.veces(u(dv), &[], |gu, j, _| {
                        gu.pon(w, lin([(j, 1)], un as i64), cero);
                        vec![]
                    });
                    gu.veces(u(dk), &[], |gu, i, _| {
                        let x = gu.sea(en(&kk, kh, dk, i));
                        gu.veces(u(dv), &[], |gu, j, _| {
                            let y = gu.lee(w, lin([(i, dv as i64), (j, 1)], 0));
                            let a = lin([(j, 1)], un as i64);
                            let z = gu.lee(w, a);
                            gu.pon(w, a, z + x * y);
                            vec![]
                        });
                        vec![]
                    });
                    let beta = be.as_ref().unwrap();
                    let x = beta.lee_co(&[bb, p, if beta.forma[2] == 1 { u(0) } else { h }]);
                    let x = gu.sea(x);
                    gu.veces(u(dv), &[], |gu, j, _| {
                        let a = lin([(j, 1)], un as i64);
                        let y = gu.lee(w, a);
                        gu.pon(w, a, x * (en(&v, h, dv, j) - y));
                        vec![]
                    });
                } else {
                    gu.veces(u(dv), &[], |gu, j, _| {
                        gu.pon(w, lin([(j, 1)], un as i64), en(&v, h, dv, j));
                        vec![]
                    });
                }
                gu.veces(u(dk), &[], |gu, i, _| {
                    let x = gu.sea(en(&kk, kh, dk, i));
                    gu.veces(u(dv), &[], |gu, j, _| {
                        let y = gu.lee(w, lin([(j, 1)], un as i64));
                        let a = lin([(i, dv as i64), (j, 1)], 0);
                        let z = gu.lee(w, a);
                        gu.pon(w, a, z + x * y);
                        vec![]
                    });
                    vec![]
                });
                gu.veces(u(g), &[], |gu, r, _| {
                    let sale = |j: Ex| lin([(p, (g * dv) as i64), (r, dv as i64), (j, 1)], on as i64);
                    gu.veces(u(dv), &[], |gu, j, _| {
                        gu.pon(w, sale(j), cero);
                        vec![]
                    });
                    let qh = if hv0 == 0 { lin([(h, g as i64), (r, 1)], 0) } else { kh };
                    gu.veces(u(dk), &[], |gu, i, _| {
                        let x = gu.sea(en(&q, qh, dk, i) * esc);
                        gu.veces(u(dv), &[], |gu, j, _| {
                            let y = gu.lee(w, lin([(i, dv as i64), (j, 1)], 0));
                            let z = gu.lee(w, sale(j));
                            gu.pon(w, sale(j), z + x * y);
                            vec![]
                        });
                        vec![]
                    });
                    vec![]
                });
                if guarda {
                    gu.veces(u(tam), &[], |gu, i, _| {
                        let y = gu.lee(w, i);
                        gu.pon(w, lin([(p, tam as i64), (i, 1)], tn as i64), y);
                        vec![]
                    });
                }
                vec![]
            });
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    let todo = em.tensor(Dt::F32, vec![b, hv, fila], f);
    let trozo = |cx: &Cx, a: u64, n: u64| super::forma::tajada(cx, &todo, 2, a, n);
    let y = trozo(o.cx, tam + dv, sal).con_forma(vec![b, hv, t, g, dv]);
    let y = traspone(o.cx, &y, &[0, 2, 1, 3, 4]).con_forma(vec![b, t, hv * g * dv]);
    let st = trozo(o.cx, 0, tam).con_forma(vec![b, hv, dk, dv]);
    let mut r = vec![Val::T(como(o.cx, &y, dtq)), Val::T(como(o.cx, &st, dts))];
    if guarda {
        let x = trozo(o.cx, tam + dv + sal, traza).con_forma(vec![b, hv, t, dk, dv]);
        let x = traspone(o.cx, &x, &[0, 2, 1, 3, 4]);
        r.push(Val::T(como(o.cx, &x, dts)));
    }
    Ok(r)
}
