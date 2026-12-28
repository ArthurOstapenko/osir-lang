//! Bucles, saltos, secuencias y opcionales.
//!
//! El cuerpo de un bucle va en una función que lee el estado de la vuelta anterior y escribe el
//! nuevo. Las secuencias y los opcionales solo existen al importar.

use super::elem::k_de;
use super::emite::{Fuente, Ix, Tensor, Variable, ty_guarda};
use super::expr::{Ex, Trozo, Ty, trozo, u};
use super::forma::{junta, tajada};
use super::modelo::{Attr, Dt, Grafo, Nodo, elementos};
use super::{Cx, Hace, Op, R, Val, uno};
use std::collections::HashMap;
use std::rc::Rc;

/// Hasta cuántas vueltas se escribe un bucle desplegado cuando no puede ser un bucle.
const DESPLIEGA: u64 = 4096;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "If" => salto,
        "Loop" => bucle,
        "Scan" => barrido,
        "SequenceMap" => por_cada_uno,
        "SequenceAt" => en_secuencia,
        "SequenceConstruct" => |o| {
            let v = (0..o.ent.len()).map(|i| o.val(i)).collect::<R<Vec<_>>>()?;
            Ok(vec![Val::Sec(v)])
        },
        "SequenceEmpty" => |_| Ok(vec![Val::Sec(vec![])]),
        "SequenceErase" => |o| {
            let mut s = secuencia(o, 0)?;
            let i = match sitio(o, 1, s.len(), false)? {
                Some(i) => i,
                None if s.is_empty() => return Err(o.falta("la secuencia está vacía")),
                None => s.len() - 1,
            };
            s.remove(i);
            Ok(vec![Val::Sec(s)])
        },
        "SequenceInsert" => |o| {
            let mut s = secuencia(o, 0)?;
            let i = sitio(o, 2, s.len(), true)?.unwrap_or(s.len());
            s.insert(i, o.val(1)?);
            Ok(vec![Val::Sec(s)])
        },
        "SequenceLength" => |o| {
            let n = secuencia(o, 0)?.len();
            uno(o.cx.em.cte_i64(vec![], &[n as i64]))
        },
        "SplitToSequence" => parte_en_secuencia,
        "ConcatFromSequence" => junta_secuencia,
        "Optional" => |o| Ok(vec![Val::Opt(if o.hay(0) { Some(Box::new(o.val(0)?)) } else { None })]),
        "OptionalHasElement" => |o| {
            let hay = o.hay(0) && !matches!(o.val(0)?, Val::Opt(None));
            uno(o.cx.em.constante(Dt::Bool, vec![], vec![u64::from(hay)]))
        },
        "OptionalGetElement" => |o| match o.val(0)? {
            Val::Opt(Some(v)) => Ok(vec![*v]),
            Val::Opt(None) => Err(o.falta("el opcional está vacío")),
            v => Ok(vec![v]),
        },
        _ => return None,
    })
}

fn secuencia(o: &Op, i: usize) -> R<Vec<Val>> {
    match o.val(i)? {
        Val::Sec(v) => Ok(v),
        Val::Opt(Some(v)) if matches!(*v, Val::Sec(_)) => {
            let Val::Sec(v) = *v else { unreachable!() };
            Ok(v)
        }
        _ => Err(o.falta(format!("la entrada {i} tiene que ser una secuencia"))),
    }
}

/// Una posición constante en una secuencia de `n`, contada desde el final si es negativa.
fn sitio(o: &Op, i: usize, n: usize, al_final: bool) -> R<Option<usize>> {
    let Some(v) = o.opt_enteros(i)? else { return Ok(None) };
    let (n, p) = (n as i64, v.first().copied().unwrap_or(0));
    let q = if p < 0 { p + n } else { p };
    if q < 0 || q > n || (q == n && !al_final) {
        return Err(o.falta(format!("la posición {p} no existe en una secuencia de {n}")));
    }
    Ok(Some(q as usize))
}

fn en_secuencia(o: &mut Op) -> R<Vec<Val>> {
    let s = secuencia(o, 0)?;
    let i = o.t(1)?;
    if i.es_cte() {
        let i = sitio(o, 1, s.len(), false)?.unwrap();
        return Ok(vec![s[i].clone()]);
    }
    // Con la posición calculada al ejecutar, todos tienen que ser iguales.
    let ts = s.iter().map(|v| if let Val::T(t) = v { Ok(con_eje(t, 0)) } else { Err(o.falta("solo se elige entre tensores")) }).collect::<R<Vec<_>>>()?;
    if ts.is_empty() || ts.iter().any(|t| t.forma != ts[0].forma || t.dt != ts[0].dt) {
        return Err(o.falta("la posición solo se sabe al ejecutar y los tensores no tienen todos la misma forma"));
    }
    let n = ts.len() as u64;
    let j = junta(o.cx, &ts, 0, None)?;
    let p = super::forma::indice(i.lee_lin(u(0)), n);
    uno(rebanada(o.cx, &j, 0, p))
}

fn con_eje(t: &Tensor, e: usize) -> Tensor {
    let mut f = t.forma.to_vec();
    f.insert(e, 1);
    t.con_forma(f)
}

fn sin_eje(t: &Tensor, e: usize) -> Tensor {
    let mut f = t.forma.to_vec();
    f.remove(e);
    t.con_forma(f)
}

/// `t` en la posición `p` del eje `e`, sin ese eje.
pub fn rebanada(cx: &Cx, t: &Tensor, e: usize, p: Ex) -> Tensor {
    let mut f = t.forma.to_vec();
    f.remove(e);
    let (t, r) = (t.clone(), t.r());
    cx.em.vago(t.dt, f, move |ix| t.lee(&Ix::de_tramos(&t.forma, vec![(0, e, ix.tramo(0, e)), (e, e + 1, p), (e + 1, r, ix.tramo(e, r - 1))])))
}

fn parte_en_secuencia(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let e = o.eje(o.int("axis", 0), t.r())?;
    let d = t.forma[e];
    let (v, quita) = match o.opt(1)? {
        None => (vec![1; d as usize], o.int("keepdims", 1) == 0),
        Some(s) => {
            let v = o.enteros(1)?;
            if v.iter().any(|&x| x < 0) || (s.r() == 0 && v[0] < 1) {
                return Err(o.falta("tamaños que no valen"));
            }
            if s.r() == 0 { ((0..d).step_by(v[0] as usize).map(|a| (d - a).min(v[0] as u64)).collect(), false) } else { (v.iter().map(|&x| x as u64).collect(), false) }
        }
    };
    if v.iter().try_fold(0u64, |a, &b| a.checked_add(b)) != Some(d) {
        return Err(o.falta(format!("los trozos {v:?} no suman {d}")));
    }
    let mut a = 0;
    let mut s = Vec::new();
    for n in v {
        let x = tajada(o.cx, &t, e, a, n);
        s.push(Val::T(if quita { sin_eje(&x, e) } else { x }));
        a += n;
    }
    Ok(vec![Val::Sec(s)])
}

fn junta_secuencia(o: &mut Op) -> R<Vec<Val>> {
    let s = secuencia(o, 0)?;
    let nuevo = o.int("new_axis", 0) != 0;
    let ts = s.iter().map(|v| if let Val::T(t) = v { Ok(t.clone()) } else { Err(o.falta("solo se juntan tensores")) }).collect::<R<Vec<_>>>()?;
    let Some(t) = ts.first() else { return Err(o.falta("la secuencia está vacía")) };
    let e = o.eje(o.hay_int("axis").ok_or_else(|| o.falta("falta `axis`"))?, t.r() + usize::from(nuevo))?;
    let ts: Vec<Tensor> = if nuevo { ts.iter().map(|t| con_eje(t, e)).collect() } else { ts };
    if ts.iter().any(|t| t.r() != ts[0].r() || t.dt != ts[0].dt || (0..t.r()).any(|k| k != e && t.forma[k] != ts[0].forma[k])) {
        return Err(o.falta("los tensores no encajan"));
    }
    uno(junta(o.cx, &ts, e, None)?)
}

// ----- Subgrafos --------------------------------------------------------------------------------

fn grafo(o: &Op, n: &str) -> R<Rc<Grafo>> {
    match o.attr(n) {
        Some(Attr::G(g)) => Ok(g.clone()),
        _ => Err(o.falta(format!("falta `{n}`"))),
    }
}

/// Convierte un subgrafo en el sitio, con esas entradas.
fn cuerpo(cx: &mut Cx, g: &Grafo, ent: Vec<Val>) -> R<Vec<Val>> {
    cx.hondura += 1;
    if cx.hondura > 32 {
        return Err("ONNX: subgrafos dentro de subgrafos sin fin".into());
    }
    if ent.len() < g.entradas.iter().filter(|e| !g.pesos.iter().any(|p| p.0 == e.nombre)).count() {
        return Err(format!("ONNX: el subgrafo `{}` espera {} entradas y se le dan {}", g.nombre, g.entradas.len(), ent.len()));
    }
    cx.ambitos.push(HashMap::new());
    for (n, d) in &g.pesos {
        let t = cx.peso(n, d);
        cx.pon(n, Val::T(t));
    }
    for (e, v) in g.entradas.iter().zip(ent) {
        cx.pon(&e.nombre, v);
    }
    cx.recorre(&g.nodos, &g.salidas, &HashMap::new())?;
    let r = g.salidas.iter().map(|s| cx.mira(s)).collect();
    cx.ambitos.pop();
    cx.hondura -= 1;
    r
}

/// Lo que un subgrafo lee de fuera se calcula fuera, una sola vez.
fn trae(cx: &mut Cx, g: &Grafo) -> R<()> {
    fn nombres<'a>(ns: &'a [Nodo], out: &mut Vec<&'a str>) {
        for n in ns {
            out.extend(n.entradas.iter().map(String::as_str));
            for a in n.attrs.values() {
                if let Attr::G(g) = a {
                    nombres(&g.nodos, out);
                    out.extend(g.salidas.iter().map(String::as_str));
                }
            }
        }
    }
    let mut v: Vec<&str> = g.salidas.iter().map(String::as_str).collect();
    nombres(&g.nodos, &mut v);
    v.sort_unstable();
    v.dedup();
    fn fija(cx: &mut Cx, n: &str, v: &Val) -> R<()> {
        match v {
            Val::T(t) if t.var.is_some() => Err(format!("ONNX: un subgrafo lee `{n}`, de un tamaño que solo se sabe al ejecutar")),
            Val::T(t) => {
                if matches!(t.f, Fuente::Vaga(..)) && (!cx.em.es_vista(t) || cx.em.depende(t)) {
                    cx.em.fija(t);
                }
                Ok(())
            }
            Val::Sec(s) => s.iter().try_for_each(|v| fija(cx, n, v)),
            Val::Opt(v) => v.iter().try_for_each(|v| fija(cx, n, v)),
        }
    }
    for n in v {
        if let Ok(x) = cx.mira(n) {
            fija(cx, n, &x)?;
        }
    }
    Ok(())
}

fn tensores(o: &Op, v: Vec<Val>) -> R<Vec<Tensor>> {
    v.into_iter().map(|v| if let Val::T(t) = v { Ok(t) } else { Err(o.falta("una secuencia no se puede llevar de una vuelta a otra ni elegir al ejecutar")) }).collect()
}

fn salto(o: &mut Op) -> R<Vec<Val>> {
    let c = o.t(0)?;
    let (a, b) = (grafo(o, "then_branch")?, grafo(o, "else_branch")?);
    if c.n() != 1 || c.dt != Dt::Bool {
        return Err(o.falta("la condición tiene que ser un solo bool"));
    }
    if let Some(c) = c.enteros() {
        return cuerpo(o.cx, if c[0] != 0 { &a } else { &b }, vec![]);
    }
    trae(o.cx, &a)?;
    trae(o.cx, &b)?;
    let cond = c.lee_lin(u(0));
    // Cada rama, en su función; las dos escriben en el mismo sitio.
    let mut cs = Vec::new();
    let mut formas: Option<Vec<(Dt, Rc<Vec<u64>>)>> = None;
    for g in [&a, &b] {
        let nombre = format!("onnx_rama_{}", o.cx.em.numero());
        o.cx.em.abre(&nombre);
        let v = cuerpo(o.cx, g, vec![])?;
        let ts = tensores(o, v).map_err(|_| o.falta("la entrada 0 elige entre secuencias y tiene que ser constante"))?;
        let f: Vec<_> = ts.iter().map(|t| (t.dt, t.forma.clone())).collect();
        if formas.as_ref().is_some_and(|x| *x != f) || ts.iter().any(|t| t.var.is_some()) {
            return Err(o.falta("la entrada 0 elige entre formas o tipos distintos y tiene que ser constante"));
        }
        formas = Some(f);
        escribe(o.cx, &ts, "y");
        cs.push(o.cx.em.termina(&[]));
    }
    let formas = formas.unwrap();
    let hs = formas.iter().filter(|f| f.1.iter().product::<u64>() > 0).map(|f| o.cx.em.hueco(ty_guarda(f.0), f.1.iter().product(), None)).collect();
    let (hs, ()) = o.cx.em.guion_que_llama(hs, |g, m| {
        let e: Vec<_> = m.iter().enumerate().map(|(i, &m)| (format!("y{i}"), m, None)).collect();
        g.si(
            cond,
            |g| {
                g.llama(&cs[0], &[], &[], &e, false);
                vec![]
            },
            |g| {
                g.llama(&cs[1], &[], &[], &e, false);
                vec![]
            },
        );
    });
    let mut hs = hs.into_iter();
    Ok(formas.iter().map(|(dt, f)| Val::T(recoge(o.cx, *dt, f.to_vec(), &mut hs))).collect())
}

/// Lo escrito en la memoria que toca, como tensor.
fn recoge(cx: &mut Cx, dt: Dt, f: Vec<u64>, hs: &mut impl Iterator<Item = super::emite::Hueco>) -> Tensor {
    if f.iter().product::<u64>() == 0 {
        return cx.em.constante(dt, f, vec![]);
    }
    let f_ = cx.em.cierra(hs.next().unwrap());
    cx.em.tensor(dt, f, f_)
}

/// Escribe cada tensor en una salida nueva de la función: `y0`, `y1`… Los vacíos no cuentan.
fn escribe(cx: &mut Cx, ts: &[Tensor], letra: &str) {
    for (i, t) in ts.iter().filter(|t| t.n() > 0).enumerate() {
        let ty = ty_guarda(t.dt);
        let n = format!("{letra}{i}");
        cx.em.salida(&n, &format!("R{n}"), ty, t.n());
        let k = cx.em.f().salidas.len() - 1;
        let mut h = cx.em.hueco(ty, t.n(), Some(k));
        cx.em.llena(&mut h, t);
        cx.em.cierra(h);
    }
}

/// Lo que hace una vuelta: si sigue, el estado nuevo y lo que saca.
pub type Vuelta = (Option<Tensor>, Vec<Tensor>, Vec<Tensor>);
/// Cuántas veces se repite algo.
pub struct Veces {
    /// Si se sabe, y nunca más que esto.
    pub tope: Option<u64>,
    /// Las que toquen, si no son siempre `tope`.
    pub max: Option<Ex>,
}

/// Repite `f`, que recibe el número de vuelta y el estado. Devuelve el último estado, lo que ha
/// sacado cada vuelta una detrás de otra, y cuántas ha dado si no es siempre `tope`.
pub fn repite(cx: &mut Cx, v: Veces, est: &[Tensor], f: impl FnOnce(&mut Cx, Ex, &[Tensor]) -> R<Vuelta>) -> R<(Vec<Tensor>, Vec<Tensor>, Option<Ex>)> {
    let nombre = format!("onnx_vuelta_{}", cx.em.numero());
    cx.em.abre(&nombre);
    cx.em.escalar("p", Ty::U64);
    let p = if v.tope == Some(1) { u(0) } else { cx.em.var_escalar("p", Ty::U64, v.tope.unwrap_or(0)) };
    let mut dentro = Vec::new();
    let mut k = 0;
    for t in est {
        if t.n() == 0 {
            dentro.push(cx.em.constante(t.dt, t.forma.to_vec(), vec![]));
            continue;
        }
        let z = trozo(Trozo { ty: ty_guarda(t.dt), n: t.n(), cte: None });
        cx.em.entrada_de(&format!("e{k}"), &format!("Re{k}"), z);
        k += 1;
        dentro.push(cx.em.tensor(t.dt, t.forma.to_vec(), Fuente::Trozo(z)));
    }
    let azar = if cx.azar.is_some() || cx.usa_azar { super::azar::en_vuelta(cx, p) } else { None };
    let r = f(cx, p, &dentro);
    cx.azar = azar;
    let (sigue, nuevos, sal) = r?;
    if nuevos.len() != est.len() || nuevos.iter().zip(est).any(|(a, b)| a.dt != b.dt || a.forma != b.forma) || nuevos.iter().chain(&sal).any(|t| t.var.is_some()) {
        return Err("ONNX: el estado de un bucle cambia de forma o de tipo entre vueltas".into());
    }
    escribe(cx, &nuevos, "n");
    escribe(cx, &sal, "y");
    let extra: Vec<_> = sigue.iter().map(|t| ("sigue".to_string(), "bool".to_string(), cx.em.valor(t.lee_lin(u(0))))).collect();
    let c = cx.em.termina(&extra);
    let fs: Vec<(Dt, Vec<u64>)> = sal.iter().map(|t| (t.dt, t.forma.to_vec())).collect();
    let anchos: Vec<u64> = sal.iter().map(Tensor::n).filter(|&n| n > 0).collect();
    let mut tope = v.tope.unwrap_or(0);
    if v.tope.is_none() && !sal.is_empty() {
        return Err("ONNX: un bucle que guarda algo en cada vuelta necesita un máximo de vueltas constante".into());
    }
    if tope == 0 {
        tope = u64::MAX;
    }
    let mut hs = Vec::new();
    for t in est.iter().filter(|t| t.n() > 0) {
        let mut h = cx.em.hueco(ty_guarda(t.dt), t.n(), None);
        cx.em.llena(&mut h, t);
        hs.push(h);
    }
    for t in est.iter().filter(|t| t.n() > 0) {
        hs.push(cx.em.hueco(ty_guarda(t.dt), t.n(), None));
    }
    for t in sal.iter().filter(|t| t.n() > 0) {
        elementos(&[tope, t.n()])?;
        hs.push(cx.em.hueco(ty_guarda(t.dt), tope * t.n(), None));
    }
    let fijas = v.max.is_none() && sigue.is_none();
    let (hs, dadas) = cx.em.guion_que_llama(hs, |g, m| {
        let paso = |g: &mut super::guion::Guion, i: Ex, a: usize, b: usize| {
            let lee: Vec<_> = (0..k).map(|j| (format!("e{j}"), m[a + j])).collect();
            let mut esc: Vec<_> = (0..k).map(|j| (format!("n{j}"), m[b + j], None)).collect();
            esc.extend(anchos.iter().enumerate().map(|(j, &w)| (format!("y{j}"), m[2 * k + j], Some((i * u(w), w)))));
            g.llama(&c, &[("p", i)], &lee, &esc, sigue.is_some())
        };
        if fijas {
            // De dos en dos: el estado va de una memoria a la otra y vuelve, sin copiarlo.
            if tope > 1 {
                g.veces(u(tope / 2), &[], |g, i, _| {
                    paso(g, i * u(2), 0, k);
                    paso(g, i * u(2) + u(1), k, 0);
                    vec![]
                });
            }
            if tope % 2 == 1 {
                paso(g, u(tope - 1), 0, k);
            }
            return None;
        }
        let max = v.max.unwrap_or(u(tope));
        let r = g.mientras(max, &[u(0)], |g, i, _| {
            let s = paso(g, i, 0, k);
            for j in 0..k {
                g.copia(m[k + j], m[j]);
            }
            (s.unwrap_or_else(super::expr::si), vec![i + u(1)])
        });
        Some(r[0])
    });
    let mut hs: Vec<_> = hs.into_iter().map(Some).collect();
    let en = if fijas && tope % 2 == 1 { k } else { 0 };
    let mut toma = |cx: &mut Cx, i: usize| {
        let h = hs[i].take().unwrap();
        cx.em.cierra(h)
    };
    let mut fin = Vec::new();
    let mut j = 0;
    for t in est {
        if t.n() == 0 {
            fin.push(cx.em.constante(t.dt, t.forma.to_vec(), vec![]));
            continue;
        }
        let f = toma(cx, en + j);
        toma(cx, k - en + j);
        j += 1;
        fin.push(cx.em.tensor(t.dt, t.forma.to_vec(), f));
    }
    let mut out = Vec::new();
    let mut j = 2 * k;
    for (dt, f) in fs {
        let mut fo = vec![tope];
        fo.extend(&f);
        out.push(if f.iter().product::<u64>() == 0 {
            cx.em.constante(dt, fo, vec![])
        } else {
            j += 1;
            let z = toma(cx, j - 1);
            cx.em.tensor(dt, fo, z)
        });
    }
    Ok((fin, out, dadas))
}

/// Ninguna vuelta: el estado se queda como estaba y lo que saca, vacío.
fn nunca(cx: &mut Cx, est: &[Tensor], f: impl FnOnce(&mut Cx, Ex, &[Tensor]) -> R<Vuelta>) -> R<(Vec<Tensor>, Vec<Tensor>)> {
    let m = cx.em.marca();
    cx.em.abre("onnx_nada");
    cx.em.escalar("p", Ty::U64);
    let p = cx.em.var_escalar("p", Ty::U64, 0);
    let r = f(cx, p, est);
    cx.em.vuelve(m);
    let sal = r?.2;
    let sal = sal.iter().map(|t| {
        let mut fo = vec![0];
        fo.extend(t.forma.iter());
        cx.em.constante(t.dt, fo, vec![])
    });
    Ok((est.to_vec(), sal.collect()))
}

fn bucle(o: &mut Op) -> R<Vec<Val>> {
    let g = grafo(o, "body")?;
    let (m, c) = (o.opt(0)?, o.opt(1)?);
    let est: Vec<Val> = (2..o.ent.len()).map(|i| o.val(i)).collect::<R<_>>()?;
    let ne = est.len();
    if g.salidas.len() < 1 + ne {
        return Err(o.falta("el cuerpo no devuelve todo el estado"));
    }
    let fijo = |t: &Option<Tensor>| t.as_ref().map(|t| t.enteros().and_then(|v| v.first().copied()));
    let (mc, cc) = (fijo(&m), fijo(&c));
    let entra = |cx: &mut Cx, p: Ex, si: Tensor, est: Vec<Val>| {
        let i = match p.cte() {
            Some(p) => cx.em.cte_i64(vec![], &[p as i64]),
            None => cx.em.vago(Dt::I64, vec![], move |_| p.como(Ty::I64)),
        };
        let mut v = vec![Val::T(i), Val::T(si)];
        v.extend(est);
        v
    };
    let verdad = |cx: &Cx| cx.em.constante(Dt::Bool, vec![], vec![1]);
    // Primero, como un bucle de verdad; si el estado cambia de forma, desplegado.
    let todo_t = est.iter().all(|v| matches!(v, Val::T(t) if t.var.is_none()));
    let marca = o.cx.em.marca();
    let (ambitos, hondura) = (o.cx.ambitos.len(), o.cx.hondura);
    let mut por_que = "el estado son secuencias".to_string();
    if todo_t {
        trae(o.cx, &g)?;
        let ts: Vec<Tensor> = est.iter().map(|v| if let Val::T(t) = v { t.clone() } else { unreachable!() }).collect();
        let hecho = |cx: &mut Cx, v: Option<Veces>, si: Tensor| {
            let f = |cx: &mut Cx, p: Ex, e: &[Tensor]| {
                let ent = entra(cx, p, si, e.iter().map(|t| Val::T(t.clone())).collect());
                let mut r = cuerpo(cx, &g, ent)?;
                if r.iter().any(|v| !matches!(v, Val::T(_))) {
                    return Err("ONNX: `Loop`: un bucle no puede llevar secuencias".into());
                }
                let mut r = r.drain(..).map(|v| if let Val::T(t) = v { t } else { unreachable!() });
                let c = r.next().unwrap();
                let n: Vec<Tensor> = r.by_ref().take(ne).collect();
                Ok((if c.enteros().is_some_and(|v| v[0] != 0) { None } else { Some(c) }, n, r.collect()))
            };
            match v {
                Some(v) => repite(cx, v, &ts, f),
                None => nunca(cx, &ts, f).map(|r| (r.0, r.1, None)),
            }
        };
        let si = verdad(o.cx);
        let cero = mc == Some(Some(0)) || matches!(mc, Some(Some(x)) if x < 0) || cc == Some(Some(0));
        let r = if cero {
            hecho(o.cx, None, si)
        } else {
            let tope = mc.flatten().map(|x| x as u64);
            let mut max = match (&m, mc) {
                (Some(m), Some(None)) => {
                    let x = m.lee_lin(u(0)).como(Ty::I64);
                    Some(x.max(x.k(0.0)).como(Ty::U64))
                }
                (None, _) => Some(u(u64::MAX >> 1)),
                _ => None,
            };
            if let (Some(c), Some(None)) = (&c, cc) {
                max = Some(c.lee_lin(u(0)).si(max.unwrap_or(u(tope.unwrap_or(0))), u(0)));
            }
            hecho(o.cx, Some(Veces { tope, max }), si)
        };
        match r {
            Ok((fin, sal, dadas)) => {
                let sal = sal.into_iter().map(|mut t| {
                    t.var = dadas.map(|valor| Variable { dim: 0, valor });
                    t
                });
                return Ok(fin.into_iter().chain(sal.collect::<Vec<_>>()).map(Val::T).collect());
            }
            Err(e) => por_que = e,
        }
        o.cx.em.vuelve(marca);
        o.cx.ambitos.truncate(ambitos);
        o.cx.hondura = hondura;
    }
    let n = match mc {
        Some(Some(n)) if n as u64 <= DESPLIEGA => n.max(0) as u64,
        None => DESPLIEGA,
        Some(Some(n)) => return Err(o.falta(format!("{n} vueltas son demasiadas para escribirlas una a una ({por_que})"))),
        Some(None) => return Err(o.falta(format!("la entrada 0 decide formas y tiene que ser constante ({por_que})"))),
    };
    let mut est = est;
    let mut sal: Vec<Vec<Tensor>> = vec![vec![]; g.salidas.len() - 1 - ne];
    let mut sigue = cc != Some(Some(0));
    if cc == Some(None) {
        return Err(o.falta(format!("la entrada 1 decide formas y tiene que ser constante ({por_que})")));
    }
    let mut p = 0;
    while sigue && p < n {
        let si = verdad(o.cx);
        let ent = entra(o.cx, u(p), si, est);
        let mut r = cuerpo(o.cx, &g, ent)?.into_iter();
        let Some(Val::T(c)) = r.next() else { return Err(o.falta("la condición no es un tensor")) };
        sigue = c.enteros().ok_or_else(|| o.falta("la condición solo se sabe al ejecutar y el estado cambia de forma o son secuencias"))?[0] != 0;
        est = r.by_ref().take(ne).collect();
        for (s, v) in sal.iter_mut().zip(r) {
            let Val::T(t) = v else { return Err(o.falta("cada vuelta tiene que sacar tensores")) };
            s.push(con_eje(&t, 0));
        }
        p += 1;
    }
    if sigue && mc.is_none() {
        return Err(o.falta(format!("no acaba en {DESPLIEGA} vueltas")));
    }
    let mut r = est;
    for s in sal {
        r.push(Val::T(if s.is_empty() { o.cx.em.constante(Dt::F32, vec![0], vec![]) } else { junta(o.cx, &s, 0, None)? }));
    }
    Ok(r)
}

fn barrido(o: &mut Op) -> R<Vec<Val>> {
    let g = grafo(o, "body")?;
    if o.cx.opset() < 9 {
        return Err(o.falta("la versión 8, con lotes, no está admitida"));
    }
    let k = o.hay_int("num_scan_inputs").filter(|&k| k > 0 && k as usize <= o.ent.len()).ok_or_else(|| o.falta("`num_scan_inputs` no vale"))? as usize;
    let ts = (0..o.ent.len()).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let ne = ts.len() - k;
    let ns = g.salidas.len().checked_sub(ne).ok_or_else(|| o.falta("el cuerpo no devuelve todo el estado"))?;
    let lista = |o: &Op, a: &str, n: usize| match o.ints(a) {
        Some(v) if v.len() == n => Ok(v),
        None => Ok(vec![0; n]),
        _ => Err(o.falta(format!("`{a}` tiene que dar {n} valores"))),
    };
    let (ei, di) = (lista(o, "scan_input_axes", k)?, lista(o, "scan_input_directions", k)?);
    let (eo, d2) = (lista(o, "scan_output_axes", ns)?, lista(o, "scan_output_directions", ns)?);
    let ei = ei.iter().zip(&ts[ne..]).map(|(&e, t)| o.eje(e, t.r())).collect::<R<Vec<_>>>()?;
    let n = ts[ne].forma[ei[0]];
    if ts[ne..].iter().zip(&ei).any(|(t, &e)| t.forma[e] != n) {
        return Err(o.falta("lo que se recorre tiene largos distintos"));
    }
    trae(o.cx, &g)?;
    let em = &mut o.cx.em;
    let rec: Vec<Tensor> = ts[ne..].iter().map(|t| if em.es_vista(t) && !em.depende(t) { t.clone() } else { em.fijo(t) }).collect();
    let f = |cx: &mut Cx, p: Ex, e: &[Tensor]| {
        let mut ent: Vec<Val> = e.iter().map(|t| Val::T(t.clone())).collect();
        for ((t, &e), &d) in rec.iter().zip(&ei).zip(&di) {
            ent.push(Val::T(rebanada(cx, t, e, if d != 0 { u(n - 1) - p } else { p })));
        }
        let r = cuerpo(cx, &g, ent)?;
        let mut r = r.into_iter().map(|v| if let Val::T(t) = v { Ok(t) } else { Err("ONNX: `Scan`: el cuerpo tiene que dar tensores".to_string()) }).collect::<R<Vec<_>>>()?;
        let s = r.split_off(ne);
        Ok((None, r, s))
    };
    let (fin, sal) = if n == 0 {
        nunca(o.cx, &ts[..ne], f)?
    } else {
        let r = repite(o.cx, Veces { tope: Some(n), max: None }, &ts[..ne], f)?;
        (r.0, r.1)
    };
    let mut r: Vec<Val> = fin.into_iter().map(Val::T).collect();
    for (i, t) in sal.into_iter().enumerate() {
        let t = if d2[i] != 0 && n > 0 {
            let mut c: Vec<(i64, i64, u64)> = t.forma.iter().map(|&d| (0, 1, d)).collect();
            c[0] = (n as i64 - 1, -1, n);
            super::forma::corta(o.cx, &t, &c)
        } else {
            t
        };
        let e = o.eje(eo[i], t.r())?;
        let mut p: Vec<usize> = (1..t.r()).collect();
        p.insert(e, 0);
        r.push(Val::T(super::forma::traspone(o.cx, &t, &p)));
    }
    Ok(r)
}

fn por_cada_uno(o: &mut Op) -> R<Vec<Val>> {
    let g = grafo(o, "body")?;
    let s = secuencia(o, 0)?;
    let mas = (1..o.ent.len()).map(|i| o.val(i)).collect::<R<Vec<_>>>()?;
    let mut sal = vec![vec![]; g.salidas.len()];
    for (i, v) in s.into_iter().enumerate() {
        let mut ent = vec![v];
        for m in &mas {
            ent.push(match m {
                Val::Sec(s) => s.get(i).cloned().ok_or_else(|| o.falta("las secuencias tienen largos distintos"))?,
                v => v.clone(),
            });
        }
        for (s, v) in sal.iter_mut().zip(cuerpo(o.cx, &g, ent)?) {
            s.push(v);
        }
    }
    Ok(sal.into_iter().map(Val::Sec).collect())
}

/// Un tensor lleno de ceros.
pub fn ceros(cx: &Cx, dt: Dt, f: Vec<u64>) -> Tensor {
    cx.em.vago(dt, f, move |_| k_de(dt, 0.0))
}

