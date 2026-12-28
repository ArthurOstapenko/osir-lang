//! Operaciones que mueven elementos: formas, trozos, índices y dispersión.

use super::elem::extremo;
use super::guion::Guion;
use super::emite::{Calcula2, Fuente, Ix, Tensor, Variable, codifica, decodifica, producto, ty_cuenta, ty_guarda};
use super::expr::{Bin, Ex, Ty, fold, k, ki, lin, no, si, u};
use super::modelo::{Attr, Dt, elementos};
use super::{Cx, Hace, Op, R, Val, uno};
use std::rc::Rc;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "Reshape" => reshape,
        "Flatten" => flatten,
        "Squeeze" => squeeze,
        "Unsqueeze" => unsqueeze,
        "Transpose" => transpose,
        "Shape" => shape,
        "Size" => |o| {
            let n = o.t(0)?.n() as i64;
            uno(o.cx.em.cte_i64(vec![], &[n]))
        },
        "Constant" => constante,
        "ConstantOfShape" => constante_de_forma,
        "Slice" => slice,
        "Split" => split,
        "Concat" => concat,
        "Expand" => expand,
        "Tile" => tile,
        "Pad" => pad,
        "Gather" => gather,
        "GatherElements" => gather_elements,
        "GatherND" => gather_nd,
        "ScatterElements" | "Scatter" => scatter_elements,
        "ScatterND" => scatter_nd,
        "TensorScatter" => tensor_scatter,
        "DepthToSpace" => depth_to_space,
        "SpaceToDepth" => space_to_depth,
        "EyeLike" => eye_like,
        "Range" => range,
        "OneHot" => one_hot,
        "Trilu" => trilu,
        "ReverseSequence" => reverse_sequence,
        "CenterCropPad" => center_crop_pad,
        "NonZero" => non_zero,
        "Compress" => compress,
        "TopK" => top_k,
        "Unique" => unique,
        _ => return None,
    })
}

pub fn traspone(cx: &Cx, t: &Tensor, perm: &[usize]) -> Tensor {
    debug_assert!(!t.plano || t.trozo().is_some(), "un producto se guarda antes de moverlo");
    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        return t.clone();
    }
    let forma: Vec<u64> = perm.iter().map(|&p| t.forma[p]).collect();
    // Si solo se mueven dimensiones de tamaño 1, el orden de los elementos es el mismo.
    let quedan: Vec<usize> = perm.iter().copied().filter(|&p| t.forma[p] != 1).collect();
    if quedan.windows(2).all(|w| w[0] < w[1]) {
        return t.con_forma(forma);
    }
    let (s, p) = (t.clone(), perm.to_vec());
    cx.em.vago(t.dt, forma, move |ix| {
        let mut c = vec![u(0); p.len()];
        for (i, &d) in p.iter().enumerate() {
            c[d] = ix.co(i);
        }
        s.lee_co(&c)
    })
}

fn nueva_forma(o: &Op, t: &Tensor, f: &[i64], cero_es_cero: bool) -> R<Vec<u64>> {
    let mut s = Vec::new();
    let mut hueco = None;
    for (i, &d) in f.iter().enumerate() {
        s.push(match d {
            -1 if hueco.is_none() => {
                hueco = Some(i);
                1
            }
            0 if !cero_es_cero => *t.forma.get(i).ok_or_else(|| o.falta(format!("la dimensión {i} de la forma nueva copia una que no existe")))?,
            _ if d >= 0 => d as u64,
            _ => return Err(o.falta(format!("la forma {f:?} no es válida"))),
        });
    }
    let n = elementos(&s)?;
    if let Some(i) = hueco {
        if n == 0 || !t.n().is_multiple_of(n) {
            return Err(o.falta(format!("{:?} no se puede poner como {f:?}", t.forma)));
        }
        s[i] = t.n() / n;
    }
    if elementos(&s)? != t.n() {
        return Err(o.falta(format!("{:?} no se puede poner como {f:?}", t.forma)));
    }
    Ok(s)
}

fn reshape(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let f = match o.ints("shape") {
        Some(f) => f,
        None => o.enteros(1)?,
    };
    uno(t.con_forma(nueva_forma(o, &t, &f, o.int("allowzero", 0) != 0)?))
}

fn flatten(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let a = o.int("axis", 1);
    let a = if a == t.r() as i64 { t.r() } else { o.eje(a, t.r().max(1))? };
    uno(t.con_forma(vec![producto(&t.forma[..a]), producto(&t.forma[a..])]))
}

fn mueve_var(t: &Tensor, mut r: Tensor, dim: impl Fn(usize) -> usize) -> Tensor {
    r.var = t.var.map(|v| Variable { dim: dim(v.dim), ..v });
    r
}

fn squeeze(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let e = match o.ints("axes") {
        Some(a) => Some(a),
        None => o.opt_enteros(1)?,
    };
    let e = match e {
        Some(a) => o.ejes(&a, t.r())?,
        None => (0..t.r()).filter(|&k| t.forma[k] == 1).collect(),
    };
    if e.iter().any(|&k| t.forma[k] != 1) {
        return Err(o.falta(format!("no se puede quitar una dimensión que no es 1 de {:?}", t.forma)));
    }
    let f = (0..t.r()).filter(|k| !e.contains(k)).map(|k| t.forma[k]).collect();
    uno(mueve_var(&t, t.con_forma(f), |d| d - e.iter().filter(|&&k| k < d).count()))
}

fn unsqueeze(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let a = match o.ints("axes") {
        Some(a) => a,
        None => o.enteros(1)?,
    };
    let r = t.r() + a.len();
    let e = o.ejes(&a, r)?;
    let mut it = t.forma.iter();
    let f: Vec<u64> = (0..r).map(|k| if e.contains(&k) { 1 } else { *it.next().unwrap() }).collect();
    uno(mueve_var(&t, t.con_forma(f), |d| (0..r).filter(|k| !e.contains(k)).nth(d).unwrap()))
}

fn transpose(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let p = match o.ints("perm") {
        Some(p) => {
            let q = p.iter().map(|&a| o.eje(a, t.r())).collect::<R<Vec<_>>>()?;
            if o.ejes(&p, t.r())?.len() != t.r() {
                return Err(o.falta(format!("`perm` = {p:?} no ordena {} dimensiones", t.r())));
            }
            q
        }
        None => (0..t.r()).rev().collect(),
    };
    uno(mueve_var(&t, traspone(o.cx, &t, &p), |d| p.iter().position(|&x| x == d).unwrap()))
}

fn shape(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let r = t.r() as i64;
    let lim = |x: i64| if x < 0 { x.saturating_add(r) } else { x }.clamp(0, r) as usize;
    let (a, b) = (lim(o.int("start", 0)), lim(o.int("end", r)));
    let v: Vec<i64> = t.forma[a..b.max(a)].iter().map(|&d| d as i64).collect();
    if t.var.is_some_and(|v| (a..b).contains(&v.dim)) {
        return Err(o.falta("pide un tamaño que solo se sabe al ejecutar"));
    }
    uno(o.cx.em.cte_i64(vec![v.len() as u64], &v))
}

fn constante(o: &mut Op) -> R<Vec<Val>> {
    let em = &o.cx.em;
    let f32s = |v: &[f32]| v.iter().map(|x| u64::from(x.to_bits())).collect::<Vec<_>>();
    let (_, a) = o.attrs.iter().next().ok_or_else(|| o.falta("falta el valor"))?;
    let t = match a {
        Attr::T(d) => {
            let d = d.clone();
            let n = o.nombre.clone();
            return uno(o.cx.peso(&n, &d));
        }
        Attr::F(x) => em.constante(Dt::F32, vec![], f32s(&[*x])),
        Attr::I(x) => em.cte_i64(vec![], &[*x]),
        Attr::Fs(v) => em.constante(Dt::F32, vec![v.len() as u64], f32s(v)),
        Attr::Is(v) => em.cte_i64(vec![v.len() as u64], v),
        Attr::S(s) => em.tensor(Dt::Texto, vec![], Fuente::Textos(Rc::new(vec![s.clone()]))),
        Attr::Ss(v) => em.tensor(Dt::Texto, vec![v.len() as u64], Fuente::Textos(Rc::new(v.clone()))),
        _ => return Err(o.falta("valor de una clase que no se admite")),
    };
    uno(t)
}

fn forma_de(o: &Op, v: &[i64]) -> R<Vec<u64>> {
    let f = v.iter().map(|&d| u64::try_from(d).map_err(|_| o.falta(format!("la forma {v:?} tiene una dimensión negativa")))).collect::<R<Vec<_>>>()?;
    elementos(&f)?;
    Ok(f)
}

fn constante_de_forma(o: &mut Op) -> R<Vec<Val>> {
    let f = forma_de(o, &o.enteros(0)?)?;
    let v = match o.attr("value") {
        Some(Attr::T(d)) => {
            let d = d.clone();
            if d.bits.is_empty() {
                return Err(o.falta("`value` no trae ningún valor"));
            }
            o.cx.peso("", &d)
        }
        _ => o.cx.em.constante(Dt::F32, vec![1], vec![0]),
    };
    uno(o.cx.em.vago(v.dt, f, move |_| v.lee_lin(u(0))))
}

/// `t` recortado: en cada eje, `(desde, paso, cuántos)`.
pub fn corta(cx: &Cx, t: &Tensor, c: &[(i64, i64, u64)]) -> Tensor {
    let forma: Vec<u64> = c.iter().map(|x| x.2).collect();
    if *t.forma == forma && c.iter().all(|x| x.1 == 1) {
        return t.clone();
    }
    let (s, c) = (t.clone(), c.to_vec());
    cx.em.vago(t.dt, forma, move |ix| {
        let mut tr = Vec::new();
        let mut a = 0;
        while a < c.len() {
            // Los ejes enteros seguidos van juntos.
            let b = (a..c.len()).find(|&i| c[i] != (0, 1, s.forma[i])).unwrap_or(c.len());
            if b > a {
                tr.push((a, b, ix.tramo(a, b)));
                a = b;
                continue;
            }
            tr.push((a, a + 1, lin([(ix.co(a), c[a].1)], c[a].0)));
            a += 1;
        }
        s.lee(&Ix::de_tramos(&s.forma, tr))
    })
}

fn slice(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let (a, b, e, p) = if o.attr("starts").is_some() {
        (o.ints("starts").unwrap_or_default(), o.ints("ends").unwrap_or_default(), o.ints("axes"), None)
    } else {
        (o.enteros(1)?, o.enteros(2)?, o.opt_enteros(3)?, o.opt_enteros(4)?)
    };
    let e = e.unwrap_or_else(|| (0..a.len() as i64).collect());
    let p = p.unwrap_or_else(|| vec![1; a.len()]);
    if [b.len(), e.len(), p.len()].iter().any(|&n| n != a.len()) {
        return Err(o.falta("los límites no son tantos como los ejes"));
    }
    o.ejes(&e, t.r())?;
    let mut c: Vec<(i64, i64, u64)> = t.forma.iter().map(|&d| (0, 1, d)).collect();
    for i in 0..a.len() {
        let k = o.eje(e[i], t.r())?;
        let (d, p) = (t.forma[k] as i64, p[i]);
        if p == 0 {
            return Err(o.falta("un paso de cero no avanza"));
        }
        if d == 0 {
            continue;
        }
        let pone = |x: i64, lo: i64, hi: i64| if x < 0 { x.saturating_add(d) } else { x }.clamp(lo, hi);
        // Hacia atrás, el principio no puede quedar antes del primero, y el final sí.
        let (x, y) = if p > 0 { (pone(a[i], 0, d), pone(b[i], 0, d)) } else { (pone(a[i], 0, d - 1), pone(b[i], -1, d - 1)) };
        let n = if p > 0 { (y - x + p - 1).div_euclid(p) } else { (x - y).saturating_add(p.saturating_neg() - 1) / p.saturating_neg() };
        let n = n.max(0) as u64;
        c[k] = (if n == 0 { 0 } else { x }, if n <= 1 { 1 } else { p }, n);
    }
    if let Some(v) = t.var
        && c[v.dim] != (0, 1, t.forma[v.dim])
    {
        return Err(o.falta("recorta una dimensión cuyo tamaño solo se sabe al ejecutar"));
    }
    uno(mueve_var(&t, corta(o.cx, &t, &c), |d| d))
}

/// Un trozo de `n` desde `a` en el eje `k`.
pub fn tajada(cx: &Cx, t: &Tensor, k: usize, a: u64, n: u64) -> Tensor {
    let c: Vec<_> = t.forma.iter().enumerate().map(|(i, &d)| if i == k { (a as i64, 1, n) } else { (0, 1, d) }).collect();
    corta(cx, t, &c)
}

fn split(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let k = o.eje(o.int("axis", 0), t.r())?;
    let d = t.forma[k];
    let partes = match o.ints("split") {
        Some(p) => Some(p),
        None => o.opt_enteros(1)?,
    };
    let partes = match partes {
        Some(p) => forma_de(o, &p)?,
        None => {
            let n = o.int("num_outputs", o.n_sal as i64).max(1) as u64;
            let g = d.div_ceil(n);
            (0..n).map(|i| g.min(d.saturating_sub(i * g))).collect()
        }
    };
    if partes.iter().sum::<u64>() != d {
        return Err(o.falta(format!("los trozos {partes:?} no suman {d}")));
    }
    let mut a = 0;
    Ok(partes
        .iter()
        .map(|&n| {
            a += n;
            Val::T(tajada(o.cx, &t, k, a - n, n))
        })
        .collect())
}

pub fn junta(cx: &mut Cx, ts: &[Tensor], k: usize, salida: Option<usize>) -> R<Tensor> {
    let dt = ts[0].dt;
    let mut forma = ts[0].forma.to_vec();
    forma[k] = ts.iter().map(|t| t.forma[k]).sum();
    let filas = producto(&forma[..k]);
    let ancho = producto(&forma[k..]);
    if ts.iter().all(Tensor::es_cte) || filas * ancho <= 8 {
        // Pocos elementos: se elige de cuál leer.
        let ts = ts.to_vec();
        return Ok(cx.em.vago(dt, forma, move |ix| {
            let c = ix.co(k);
            let r = ix.rango();
            let mut fin: u64 = ts.iter().map(|t| t.forma[k]).sum();
            let mut e: Option<Ex> = None;
            for t in ts.iter().rev().filter(|t| t.forma[k] > 0) {
                fin -= t.forma[k];
                let i = lin([(c, 1)], -(fin as i64));
                let seguro = i.min(u(t.forma[k] - 1));
                let v = t.lee(&Ix::de_tramos(&t.forma, vec![(0, k, ix.tramo(0, k)), (k, k + 1, seguro), (k + 1, r, ix.tramo(k + 1, r))]));
                e = Some(match e {
                    None => v,
                    // Los de más adelante ya están elegidos si `c` llega a ellos.
                    Some(a) => c.lt(u(fin + t.forma[k])).si(v, a),
                });
            }
            e.unwrap_or_else(|| k_cero(dt))
        }));
    }
    let g = ty_guarda(dt);
    let n = producto(&forma);
    let mut h = cx.em.hueco(g, n, salida);
    let partes: Vec<(u64, Calcula2)> = ts
        .iter()
        .map(|t| {
            let (t, w) = (t.clone(), producto(&t.forma[k..]));
            (w, Box::new(move |j: Ex, i: Ex| codifica(t.dt, t.lee_lin(lin([(j, w as i64), (i, 1)], 0)))) as Calcula2)
        })
        .collect();
    cx.em.llena_tramos(&mut h, filas, &partes);
    let f = cx.em.cierra(h);
    Ok(cx.em.tensor(dt, forma, f))
}

pub fn k_cero(dt: Dt) -> Ex {
    k(ty_cuenta(dt), 0.0)
}

fn concat(o: &mut Op) -> R<Vec<Val>> {
    let ts = (0..o.ent.len()).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let t0 = ts.first().ok_or_else(|| o.falta("hace falta al menos una entrada"))?;
    let k = o.eje(o.int("axis", 1), t0.r())?;
    let mal = ts.iter().any(|t| t.dt != t0.dt || t.r() != t0.r() || (0..t.r()).any(|i| i != k && t.forma[i] != t0.forma[i]));
    if mal {
        return Err(o.falta("los tensores solo pueden ser distintos en el eje por el que se juntan"));
    }
    if let Fuente::Textos(_) = t0.f {
        return textos_juntos(o, &ts, k);
    }
    let d = o.directa(0);
    uno(junta(o.cx, &ts, k, d)?)
}

fn textos_juntos(o: &mut Op, ts: &[Tensor], k: usize) -> R<Vec<Val>> {
    let mut forma = ts[0].forma.to_vec();
    forma[k] = ts.iter().map(|t| t.forma[k]).sum();
    let mut v = Vec::new();
    for j in 0..producto(&forma[..k]) {
        for t in ts {
            let Fuente::Textos(s) = &t.f else { return Err(o.falta("los textos tienen que ser constantes")) };
            let w = producto(&t.forma[k..]);
            v.extend_from_slice(&s[(j * w) as usize..((j + 1) * w) as usize]);
        }
    }
    uno(o.cx.em.tensor(Dt::Texto, forma, Fuente::Textos(Rc::new(v))))
}

pub fn expande(cx: &Cx, t: &Tensor, forma: Vec<u64>) -> Tensor {
    if *t.forma == forma {
        return t.clone();
    }
    if producto(&forma) == t.n() {
        return t.con_forma(forma);
    }
    let s = t.clone();
    cx.em.vago(t.dt, forma, move |ix| s.lee_difunde(ix))
}

fn expand(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let f = forma_de(o, &o.enteros(1)?)?;
    let f = super::difunde(&[&t.forma, &f]).map_err(|e| o.falta(e))?;
    uno(expande(o.cx, &t, f))
}

fn tile(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let rep = forma_de(o, &o.enteros(1)?)?;
    if rep.len() != t.r() {
        return Err(o.falta("hacen falta tantas repeticiones como dimensiones"));
    }
    // Cada dimensión que se repite, partida en (repetición, posición).
    let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
    for (&d, &r) in t.forma.iter().zip(&rep) {
        if r != 1 {
            a.push(1);
            b.push(r);
        }
        a.push(d);
        b.push(d);
        c.push(d * r);
    }
    elementos(&b)?;
    let e = expande(o.cx, &t.con_forma(a), b.clone());
    let mut e = e.con_forma(c);
    e.filas = Rc::new(b);
    uno(e)
}

/// Rellena alrededor. `pads` por eje: antes y después; negativo recorta.
pub fn rellena(cx: &mut Cx, t: &Tensor, pads: &[(i64, i64)], modo: &str, valor: &Tensor, salida: Option<usize>) -> R<Tensor> {
    let mal = || format!("ONNX: el relleno {pads:?} no vale para {:?} con el modo `{modo}`", t.forma);
    let mut forma = Vec::new();
    for (&d, &(a, b)) in t.forma.iter().zip(pads) {
        let n = i64::try_from(d).ok().and_then(|d| d.checked_add(a)).and_then(|d| d.checked_add(b)).filter(|&n| n >= 0).ok_or_else(mal)?;
        // Fuera de «constant» hacen falta datos que repetir.
        if modo != "constant" && n > 0 && d == 0 {
            return Err(mal());
        }
        forma.push(n as u64);
    }
    elementos(&forma)?;
    if pads.iter().all(|p| *p == (0, 0)) {
        return Ok(t.clone());
    }
    if modo != "constant" {
        // Lo que se quita se quita antes de repetir.
        let c: Vec<_> = t.forma.iter().zip(pads).map(|(&d, &(a, b))| ((-a).max(0), 1, (d as i64 + a.min(0) + b.min(0)).max(0) as u64)).collect();
        if c.iter().zip(&forma).any(|(c, &n)| c.2 == 0 && n > 0) {
            return Err(mal());
        }
        let p: Vec<_> = pads.iter().map(|&(a, b)| (a.max(0), b.max(0))).collect();
        let (s, modo) = (corta(cx, t, &c), modo.to_string());
        // La última dimensión que se rellena parte cada fila en tres: lo de en medio va seguido.
        let r = t.r();
        let k = pads.iter().rposition(|p| *p != (0, 0)).unwrap();
        if s.es_cte() || p[k] == (0, 0) || s.forma[k] == 1 {
            return Ok(cx.em.vago(t.dt, forma, move |ix| {
                let c: Vec<Ex> = (0..s.r()).map(|i| coordenada(ix.co(i), p[i].0, s.forma[i], &modo)).collect();
                s.lee_co(&c)
            }));
        }
        let s = if cx.em.es_vista(&s) { s } else { cx.em.fijo(&s) };
        let (w, d, dt) = (producto(&forma[k + 1..]), s.forma[k], t.dt);
        let (filas, n) = (producto(&forma[..k]), producto(&forma));
        let mut h = cx.em.hueco(ty_guarda(dt), n, salida);
        let (fr, p) = (Rc::new(forma[..k].to_vec()), Rc::new(p));
        // `de`: la primera posición del tramo en el eje `k`, o nada si se copia tal cual.
        let tramo = |de: Option<u64>| -> Calcula2 {
            let (s, fr, p, modo) = (s.clone(), fr.clone(), p.clone(), modo.clone());
            Box::new(move |j, i| {
                let ix = Ix::de_lin(&fr, j);
                let mut tr: Vec<_> = (0..k).map(|q| (q, q + 1, coordenada(ix.co(q), p[q].0, s.forma[q], &modo))).collect();
                match de {
                    None => tr.push((k, r, i)),
                    Some(a) => {
                        let dentro = Ix::de_co(&Rc::new(vec![i64::MAX as u64, w]), &[i / u(w), i % u(w)]);
                        tr.push((k, k + 1, coordenada(dentro.co(0) + u(a), p[k].0, d, &modo)));
                        if k + 1 < r {
                            tr.push((k + 1, r, dentro.co(1)));
                        }
                    }
                }
                codifica(dt, s.lee(&Ix::de_tramos(&s.forma, tr)))
            })
        };
        let (a, b) = (p[k].0 as u64, p[k].1 as u64);
        let partes = [(a * w, tramo(Some(0))), (d * w, tramo(None)), (b * w, tramo(Some(a + d)))];
        cx.em.llena_tramos(&mut h, filas, &partes);
        let f = cx.em.cierra(h);
        return Ok(cx.em.tensor(dt, forma, f));
    }
    let r = t.r();
    // La última dimensión que se rellena marca las filas: antes, dentro y después.
    let k = pads.iter().rposition(|p| *p != (0, 0)).unwrap();
    let w = producto(&forma[k + 1..]);
    let (filas, d) = (producto(&forma[..k]), t.forma[k] as i64);
    let (a, b) = pads[k];
    let total = d + a + b;
    let izq = a.clamp(0, total);
    let medio = (a + d).clamp(izq, total) - izq;
    let der = total - izq - medio;
    let g = ty_guarda(t.dt);
    let n = producto(&forma);
    let mut h = cx.em.hueco(g, n, salida);
    let (s, fr, p) = (t.clone(), Rc::new(forma[..k].to_vec()), pads.to_vec());
    let (v1, v2, v3) = (valor.clone(), valor.clone(), valor.clone());
    let dt = t.dt;
    let desde = (-a).max(0);
    let partes: Vec<(u64, Calcula2)> = vec![
        (izq as u64 * w, Box::new(move |_, _| codifica(dt, v1.lee_lin(u(0))))),
        (
            medio as u64 * w,
            Box::new(move |j, i| {
                let ix = Ix::de_lin(&fr, j);
                let mut dentro = si();
                let mut tr = Vec::new();
                for q in 0..k {
                    let c = ix.co(q);
                    let (d, (a, _)) = (s.forma[q], p[q]);
                    // Con envoltura, lo de antes del principio queda enorme.
                    let x = lin([(c, 1)], -a);
                    let ok = if p[q].0 <= 0 && p[q].1 <= 0 { si() } else { x.lt(u(d)) };
                    dentro = dentro & ok;
                    tr.push((q, q + 1, ok.si(x, u(0))));
                }
                if s.n() == 0 {
                    return codifica(dt, v2.lee_lin(u(0)));
                }
                tr.push((k, r, lin([(i, 1)], desde * w as i64)));
                dentro.si(codifica(dt, s.lee(&Ix::de_tramos(&s.forma, tr))), codifica(dt, v2.lee_lin(u(0))))
            }),
        ),
        (der as u64 * w, Box::new(move |_, _| codifica(dt, v3.lee_lin(u(0))))),
    ];
    cx.em.llena_tramos(&mut h, filas, &partes);
    let f = cx.em.cierra(h);
    Ok(cx.em.tensor(dt, forma, f))
}

/// La posición de donde sale `c` cuando se rellena repitiendo.
fn coordenada(c: Ex, antes: i64, d: u64, modo: &str) -> Ex {
    if antes == 0 && c.rango().1 < i128::from(d) {
        return c;
    }
    let i = |x: i64| ki(Ty::I64, i128::from(x));
    let (x, d) = (c.como(Ty::I64) - i(antes), d as i64);
    let r = match modo {
        "edge" => x.max(i(0)).min(i(d - 1)),
        "wrap" => {
            let m = x % i(d);
            m.lt(i(0)).si(m + i(d), m)
        }
        _ if d == 1 => i(0),
        _ => {
            // Va y vuelve: el periodo es dos veces el largo menos los extremos.
            let p = 2 * (d - 1);
            let m = x % i(p);
            let m = m.lt(i(0)).si(m + i(p), m);
            m.gt(i(d - 1)).si(i(p) - m, m)
        }
    };
    r.como(Ty::U64)
}

fn pad(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let modo = o.texto("mode", "constant");
    if !matches!(modo.as_str(), "constant" | "reflect" | "edge" | "wrap") {
        return Err(o.falta(format!("`mode` = `{modo}` no existe")));
    }
    let p = match o.ints("pads") {
        Some(p) => p,
        None => o.enteros(1)?,
    };
    let v = match o.opt(2)? {
        Some(v) => v,
        None => {
            let x = o.real("value", 0.0);
            let dt = t.dt;
            o.cx.em.vago(dt, vec![], move |_| k(ty_cuenta(dt), x))
        }
    };
    let e = match o.opt_enteros(3)? {
        Some(e) => {
            o.ejes(&e, t.r())?;
            e.iter().map(|&a| o.eje(a, t.r())).collect::<R<Vec<_>>>()?
        }
        None => (0..t.r()).collect(),
    };
    if p.len() != 2 * e.len() {
        return Err(o.falta(format!("hacen falta {} rellenos y hay {}", 2 * e.len(), p.len())));
    }
    let mut q = vec![(0, 0); t.r()];
    for (i, &k) in e.iter().enumerate() {
        q[k] = (p[i], p[i + e.len()]);
    }
    let d = o.directa(0);
    uno(rellena(o.cx, &t, &q, &modo, &v, d)?)
}

/// Un índice que puede contar desde el final. Fuera de rango, la lectura atrapa.
pub fn indice(x: Ex, d: u64) -> Ex {
    if x.ty() == Ty::U64 {
        return x;
    }
    let x = x.como(Ty::I64);
    x.lt(x.k(0.0)).si(x + ki(Ty::I64, i128::from(d)), x).como(Ty::U64)
}

/// Lee índices de `t`. Si son constantes y ninguno es negativo, no hay nada que corregir.
fn lee_indice(t: &Tensor, ix: &Ix, d: u64) -> Ex {
    let x = t.lee(ix);
    if t.enteros().is_some_and(|v| v.iter().all(|&i| i >= 0)) { x.como(Ty::U64) } else { indice(x, d) }
}

pub fn recoge(cx: &Cx, t: &Tensor, i: &Tensor, k: usize) -> Tensor {
    let q = i.r();
    let forma: Vec<u64> = t.forma[..k].iter().chain(i.forma.iter()).chain(&t.forma[k + 1..]).copied().collect();
    let (s, i) = (t.clone(), i.clone());
    cx.em.vago(t.dt, forma, move |ix| {
        let r = ix.rango();
        let x = lee_indice(&i, &Ix::de_lin(&i.forma, ix.tramo(k, k + q)), s.forma[k]);
        s.lee(&Ix::de_tramos(&s.forma, vec![(0, k, ix.tramo(0, k)), (k, k + 1, x), (k + 1, s.r(), ix.tramo(k + q, r))]))
    })
}

fn gather(o: &mut Op) -> R<Vec<Val>> {
    let (t, i) = (o.t(0)?, o.t(1)?);
    let k = o.eje(o.int("axis", 0), t.r())?;
    if let Fuente::Textos(s) = &t.f {
        let v = o.enteros(1)?;
        let (w, d) = (producto(&t.forma[k + 1..]), t.forma[k] as i64);
        let mut r = Vec::new();
        for j in 0..producto(&t.forma[..k]) {
            for &x in &v {
                let x = if x < 0 { x + d } else { x };
                if !(0..d).contains(&x) {
                    return Err(o.falta("índice fuera de rango"));
                }
                let a = ((j * d as u64 + x as u64) * w) as usize;
                r.extend_from_slice(&s[a..a + w as usize]);
            }
        }
        let forma = t.forma[..k].iter().chain(i.forma.iter()).chain(&t.forma[k + 1..]).copied().collect();
        return uno(o.cx.em.tensor(Dt::Texto, forma, Fuente::Textos(Rc::new(r))));
    }
    let mut r = recoge(o.cx, &t, &i, k);
    if let (Some(_), Some(_)) = (i.var, t.var) {
        return Err(o.falta("elige en un tensor de tamaño variable con índices de tamaño variable"));
    }
    if let Some(v) = i.var {
        r.var = Some(Variable { dim: v.dim + k, ..v });
    } else if let Some(v) = t.var {
        if v.dim == k {
            return Err(o.falta("elige en una dimensión cuyo tamaño solo se sabe al ejecutar"));
        }
        r.var = Some(Variable { dim: if v.dim < k { v.dim } else { v.dim + i.r() - 1 }, ..v });
    }
    uno(r)
}

fn gather_elements(o: &mut Op) -> R<Vec<Val>> {
    let (t, i) = (o.t(0)?, o.t(1)?);
    let k = o.eje(o.int("axis", 0), t.r())?;
    if i.r() != t.r() || (0..t.r()).any(|d| d != k && i.forma[d] > t.forma[d]) {
        return Err(o.falta(format!("los índices {:?} no caben en {:?}", i.forma, t.forma)));
    }
    let f = i.forma.to_vec();
    uno(o.cx.em.vago(t.dt, f, move |ix| {
        let mut c = ix.cos();
        c[k] = lee_indice(&i, ix, t.forma[k]);
        t.lee_co(&c)
    }))
}

fn gather_nd(o: &mut Op) -> R<Vec<Val>> {
    let (t, i) = (o.t(0)?, o.t(1)?);
    let b = o.int("batch_dims", 0) as usize;
    let q = i.r().checked_sub(1).ok_or_else(|| o.falta("los índices necesitan al menos una dimensión"))?;
    let m = i.forma[q] as usize;
    if b > q || b + m > t.r() || t.forma[..b] != i.forma[..b] {
        return Err(o.falta(format!("los índices {:?} no valen para {:?}", i.forma, t.forma)));
    }
    let f: Vec<u64> = i.forma[..q].iter().chain(&t.forma[b + m..]).copied().collect();
    if t.var.is_some() || i.var.is_some_and(|v| v.dim >= q || v.dim < b) {
        return Err(o.falta("elige con un tamaño que solo se sabe al ejecutar"));
    }
    let var = i.var;
    let mut r = o.cx.em.vago(t.dt, f, move |ix| {
        let mut tr = vec![(0, b, ix.tramo(0, b))];
        for z in 0..m {
            let x = lee_indice(&i, &Ix::de_tramos(&i.forma, vec![(0, q, ix.tramo(0, q)), (q, q + 1, u(z as u64))]), t.forma[b + z]);
            tr.push((b + z, b + z + 1, x));
        }
        tr.push((b + m, t.r(), ix.tramo(q, ix.rango())));
        t.lee(&Ix::de_tramos(&t.forma, tr))
    });
    r.var = var;
    uno(r)
}

/// Copia `t` y escribe encima `up` en las posiciones `sitio`, una detrás de otra.
pub fn dispersa(o: &mut Op, t: &Tensor, sitio: &Tensor, up: &Tensor, red: &str) -> R<Vec<Val>> {
    let g = ty_guarda(t.dt);
    let c = ty_cuenta(t.dt);
    if red == "mean" {
        return dispersa_media(o, t, sitio, up);
    }
    if !matches!(red, "none" | "add" | "mul" | "max" | "min") {
        return Err(o.falta(format!("`reduction` = `{red}` no existe")));
    }
    let d = o.directa(0);
    let em = &mut o.cx.em;
    let mut h = em.hueco(g, t.n(), d);
    em.llena(&mut h, t);
    let mut hs = vec![h];
    if up.n() > 0 {
        let (dt, up) = (t.dt, em.fijo(up));
        let sitio = em.fijo(sitio);
        (hs, ()) = em.guion(hs, |g, m| {
            g.veces(u(up.n()), &[], |g, k, _| {
                let (i, b) = (g.sea(sitio.lee_lin(k)), up.lee_lin(k));
                let r = if red == "none" {
                    b
                } else {
                    let a = decodifica(dt, g.lee(m[0], i));
                    match red {
                        "add" if c != Ty::Bool => a + b,
                        "mul" if c != Ty::Bool => a * b,
                        "add" | "max" if c == Ty::Bool => a | b,
                        "mul" | "min" if c == Ty::Bool => a & b,
                        _ => extremo(a, b, red == "max"),
                    }
                };
                g.pon(m[0], i, codifica(dt, r));
                vec![]
            });
        });
    }
    let f = em.cierra(hs.pop().unwrap());
    uno(o.cx.em.tensor(t.dt, t.forma.to_vec(), f))
}

/// La media de lo que había y de todo lo que cae encima.
fn dispersa_media(o: &mut Op, t: &Tensor, sitio: &Tensor, up: &Tensor) -> R<Vec<Val>> {
    // La suma, sin redondear en los flotantes y sin desbordar en los enteros.
    let sd = match ty_cuenta(t.dt) {
        Ty::F32 => Dt::F32,
        Ty::F64 => Dt::F64,
        Ty::Bool => return Err(o.falta("la media no se define para bool")),
        x if x.signo() => Dt::I64,
        _ => Dt::U64,
    };
    let s = ty_cuenta(sd);
    let em = &mut o.cx.em;
    let (t2, up, sitio) = (t.clone(), up.clone(), sitio.clone());
    let ini = em.vago(sd, t.forma.to_vec(), move |ix| t2.lee(ix).como(s));
    let ceros = em.vago(Dt::U64, t.forma.to_vec(), |_| u(0));
    let mut hs = vec![em.hueco(s, t.n(), None), em.hueco(Ty::U64, t.n(), None)];
    em.llena(&mut hs[0], &ini);
    em.llena(&mut hs[1], &ceros);
    let (hs, ()) = em.guion(hs, |g, m| {
        g.veces(u(up.n()), &[], |g, k, _| {
            let i = g.sea(sitio.lee_lin(k));
            let (a, c) = (g.lee(m[0], i), g.lee(m[1], i));
            g.pon(m[0], i, a + up.lee_lin(k).como(s));
            g.pon(m[1], i, c + u(1));
            vec![]
        });
    });
    let mut f = hs.into_iter().map(|h| em.cierra(h)).collect::<Vec<_>>().into_iter();
    let (a, c) = (em.tensor(sd, t.forma.to_vec(), f.next().unwrap()), em.tensor(Dt::U64, t.forma.to_vec(), f.next().unwrap()));
    let ty = ty_cuenta(t.dt);
    uno(em.vago(t.dt, t.forma.to_vec(), move |ix| {
        let (x, n) = (a.lee(ix), c.lee(ix) + u(1));
        let n = n.como(s);
        // Los enteros, hacia abajo.
        let r = if s.signo() && !s.flotante() { x.ge(x.k(0.0)).si(x, x - n + x.k(1.0)) / n } else { x / n };
        r.como(ty)
    }))
}

fn scatter_elements(o: &mut Op) -> R<Vec<Val>> {
    let (t, i, up) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let k = o.eje(o.int("axis", 0), t.r())?;
    if i.forma != up.forma || i.r() != t.r() || up.dt != t.dt {
        return Err(o.falta("los índices y los valores nuevos tienen que tener la misma forma"));
    }
    if (0..t.r()).any(|d| d != k && i.forma[d] > t.forma[d]) {
        return Err(o.falta(format!("los índices {:?} no caben en {:?}", i.forma, t.forma)));
    }
    let (f, tf) = (i.forma.to_vec(), t.forma.clone());
    let sitio = o.cx.em.vago(Dt::U64, f, move |ix| {
        let mut c = ix.cos();
        c[k] = lee_indice(&i, ix, tf[k]);
        // Un índice que se sale de su eje caería en otra fila: se manda fuera del todo.
        let ok = c[k].lt(u(tf[k]));
        ok.si(Ix::de_co(&tf, &c).lin(), u(u64::MAX))
    });
    let red = o.texto("reduction", "none");
    dispersa(o, &t, &sitio, &up, &red)
}

fn scatter_nd(o: &mut Op) -> R<Vec<Val>> {
    let (t, i, up) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let q = i.r().checked_sub(1).ok_or_else(|| o.falta("los índices necesitan al menos una dimensión"))?;
    let m = i.forma[q] as usize;
    if m > t.r() {
        return Err(o.falta("los índices tienen más coordenadas que el tensor"));
    }
    let f: Vec<u64> = i.forma[..q].iter().chain(&t.forma[m..]).copied().collect();
    if *up.forma != f || up.dt != t.dt {
        return Err(o.falta(format!("los valores nuevos tienen forma {:?} y hacía falta {f:?}", up.forma)));
    }
    let tf = t.forma.clone();
    let sitio = o.cx.em.vago(Dt::U64, f, move |ix| {
        let mut ok = si();
        let mut tr = Vec::new();
        for z in 0..m {
            let x = lee_indice(&i, &Ix::de_tramos(&i.forma, vec![(0, q, ix.tramo(0, q)), (q, q + 1, u(z as u64))]), tf[z]);
            ok = ok & x.lt(u(tf[z]));
            tr.push((z, z + 1, x));
        }
        tr.push((m, tf.len(), ix.tramo(q, ix.rango())));
        ok.si(Ix::de_tramos(&tf, tr).lin(), u(u64::MAX))
    });
    let red = o.texto("reduction", "none");
    dispersa(o, &t, &sitio, &up, &red)
}

fn tensor_scatter(o: &mut Op) -> R<Vec<Val>> {
    let (t, up) = (o.t(0)?, o.t(1)?);
    let w = o.opt(2)?;
    let k = o.eje(o.int("axis", -2), t.r())?;
    let circular = match o.texto("mode", "linear").as_str() {
        "linear" => false,
        "circular" => true,
        m => return Err(o.falta(format!("`mode` = `{m}` no existe"))),
    };
    if k == 0 || up.r() != t.r() || (0..t.r()).any(|d| if d == k { up.forma[d] > t.forma[d] } else { up.forma[d] != t.forma[d] }) {
        return Err(o.falta(format!("{:?} no cabe en {:?}", up.forma, t.forma)));
    }
    let (n, m) = (t.forma[k], up.forma[k]);
    let f = t.forma.to_vec();
    if m == 0 {
        return uno(t);
    }
    // Se mira desde la salida: cada posición sabe si le toca el dato nuevo.
    uno(o.cx.em.vago(t.dt, f, move |ix| {
        let c = ix.co(k);
        let w0 = w.as_ref().map_or(u(0), |w| indice(w.lee(&Ix::de_lin(&w.forma, ix.co(0))), n));
        let dist = if circular {
            let x = c + u(n) - w0 % u(n);
            x.ge(u(n)).si(x - u(n), x)
        } else {
            c - w0
        };
        let toca = dist.lt(u(m));
        let mut cu = ix.cos();
        cu[k] = toca.si(dist, u(0));
        toca.si(up.lee_co(&cu), t.lee(ix))
    }))
}

fn depth_to_space(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let b = o.int("blocksize", 0).max(0) as u64;
    if t.r() != 4 || b == 0 || t.forma[1] % (b * b) != 0 {
        return Err(o.falta("hace falta un tensor NCHW con los canales múltiplos de blocksize²"));
    }
    let (n, c, h, w) = (t.forma[0], t.forma[1] / (b * b), t.forma[2], t.forma[3]);
    let r = if o.texto("mode", "DCR") == "CRD" { traspone(o.cx, &t.con_forma(vec![n, c, b, b, h, w]), &[0, 1, 4, 2, 5, 3]) } else { traspone(o.cx, &t.con_forma(vec![n, b, b, c, h, w]), &[0, 3, 4, 1, 5, 2]) };
    uno(r.con_forma(vec![n, c, h * b, w * b]))
}

fn space_to_depth(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let b = o.int("blocksize", 0).max(0) as u64;
    if t.r() != 4 || b == 0 || t.forma[2] % b != 0 || t.forma[3] % b != 0 {
        return Err(o.falta("hace falta un tensor NCHW con alto y ancho múltiplos de blocksize"));
    }
    let (n, c, h, w) = (t.forma[0], t.forma[1], t.forma[2] / b, t.forma[3] / b);
    let p: &[usize] = match o.texto("mode", "DCR").as_str() {
        "DCR" => &[0, 3, 5, 1, 2, 4],
        "CRD" => &[0, 1, 3, 5, 2, 4],
        s => return Err(o.falta(format!("`mode` = `{s}` no existe"))),
    };
    let r = traspone(o.cx, &t.con_forma(vec![n, c, h, b, w, b]), p);
    uno(r.con_forma(vec![n, c * b * b, h, w]))
}

fn dt_attr(o: &Op, d: Dt) -> R<Dt> {
    o.hay_int("dtype").map_or(Ok(d), Dt::de)
}

fn eye_like(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    if t.r() != 2 {
        return Err(o.falta("hace falta una matriz"));
    }
    let (dt, d) = (dt_attr(o, t.dt)?, o.int("k", 0));
    uno(o.cx.em.vago(dt, t.forma.to_vec(), move |ix| {
        let e = lin([(ix.co(0), 1)], d).igual(ix.co(1));
        if dt == Dt::Bool { e } else { e.si(k(ty_cuenta(dt), 1.0), k_cero(dt)) }
    }))
}

fn range(o: &mut Op) -> R<Vec<Val>> {
    let (a, b, c) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let v: Vec<f64> = [0, 1, 2].iter().map(|&i| Ok(o.opt_reales(i)?.and_then(|v| v.first().copied()).unwrap_or(f64::NAN))).collect::<R<_>>()?;
    let n = if a.dt == Dt::I64 {
        let e: Vec<i128> = [&a, &b, &c].iter().map(|t| i128::from(t.enteros().unwrap()[0])).collect();
        // El cociente, redondeado hacia arriba.
        if e[2] == 0 { -1.0 } else { (-((e[0] - e[1]) * e[2].signum()).div_euclid(e[2].abs())).max(0) as f64 }
    } else {
        ((v[1] - v[0]) / v[2]).ceil().max(0.0)
    };
    if !(0.0..1e12).contains(&n) {
        return Err(o.falta("el paso no puede ser cero"));
    }
    uno(o.cx.em.vago(a.dt, vec![n as u64], move |ix| a.lee_lin(u(0)) + ix.lin().como(a.ty()) * c.lee_lin(u(0))))
}

fn one_hot(o: &mut Op) -> R<Vec<Val>> {
    let (i, v) = (o.t(0)?, o.t(2)?);
    let d = o.enteros(1)?.first().copied().filter(|&d| d >= 0).ok_or_else(|| o.falta("`depth` no puede ser negativo"))? as u64;
    let k = o.eje(o.int("axis", -1), i.r() + 1)?;
    let mut f = i.forma.to_vec();
    f.insert(k, d);
    elementos(&f)?;
    uno(o.cx.em.vago(v.dt, f, move |ix| {
        let r = ix.rango();
        let x = i.lee(&Ix::de_tramos(&i.forma, vec![(0, k, ix.tramo(0, k)), (k, r - 1, ix.tramo(k + 1, r))]));
        // Los índices pueden ser decimales. Lo que cae fuera de rango no marca nada.
        let x = if x.ty().flotante() { x.satura(Ty::I64) } else { x };
        indice(x, d).igual(ix.co(k)).si(v.lee_lin(u(1)), v.lee_lin(u(0)))
    }))
}

fn trilu(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let q = o.opt(1)?;
    let arriba = o.int("upper", 1) != 0;
    if t.r() < 2 {
        return Err(o.falta("hacen falta al menos dos dimensiones"));
    }
    let r = t.r();
    uno(o.cx.em.vago(t.dt, t.forma.to_vec(), move |ix| {
        let d = q.as_ref().map_or(ki(Ty::I64, 0), |q| q.lee_lin(u(0)).como(Ty::I64));
        let dif = ix.co(r - 1).como(Ty::I64) - ix.co(r - 2).como(Ty::I64);
        let ok = if arriba { dif.ge(d) } else { dif.le(d) };
        let x = t.lee(ix);
        ok.si(x, if x.ty() == Ty::Bool { no() } else { x.k(0.0) })
    }))
}

fn reverse_sequence(o: &mut Op) -> R<Vec<Val>> {
    let (t, l) = (o.t(0)?, o.t(1)?);
    let (b, s) = (o.eje(o.int("batch_axis", 1), t.r())?, o.eje(o.int("time_axis", 0), t.r())?);
    if b == s || l.r() != 1 || l.forma[0] != t.forma[b] {
        return Err(o.falta("hace falta un largo por cada elemento del lote"));
    }
    uno(o.cx.em.vago(t.dt, t.forma.to_vec(), move |ix| {
        let mut c = ix.cos();
        let n = l.lee_lin(c[b]).como(Ty::U64);
        c[s] = c[s].lt(n).si(n - c[s] - u(1), c[s]);
        t.lee_co(&c)
    }))
}

fn center_crop_pad(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let f = forma_de(o, &o.enteros(1)?)?;
    let e = match o.ints("axes") {
        Some(a) => {
            o.ejes(&a, t.r())?;
            a.iter().map(|&x| o.eje(x, t.r())).collect::<R<Vec<_>>>()?
        }
        None => (0..t.r()).collect(),
    };
    if e.len() != f.len() {
        return Err(o.falta("hace falta un tamaño por eje"));
    }
    let mut p = vec![(0, 0); t.r()];
    for (&k, &d) in e.iter().zip(&f) {
        let hay = t.forma[k] as i64;
        let dif = d as i64 - hay;
        // Lo que sobra al partir por la mitad va al final.
        let a = if dif < 0 { -((-dif) / 2) } else { dif / 2 };
        p[k] = (a, dif - a);
    }
    let cero = o.cx.em.vago(t.dt, vec![], move |_| k_cero(t.dt));
    let t = o.t(0)?;
    let d = o.directa(0);
    uno(rellena(o.cx, &t, &p, "constant", &cero, d)?)
}

// ----- Tamaño variable y orden -------------------------------------------------------------------

/// Los índices de los que cumplen, juntos, y cuántos son.
fn cuales(o: &mut Op, m: &Tensor) -> R<(Tensor, Variable)> {
    let em = &mut o.cx.em;
    let m = em.fijo(m);
    // Uno de más: se escribe siempre y solo se avanza si cumple, sin saltos.
    let h = em.hueco(Ty::U64, m.n() + 1, None);
    let (mut hs, n) = em.guion(vec![h], |g, z| {
        g.veces(u(m.n()), &[u(0)], |g, k, e| {
            g.pon(z[0], e[0], k);
            vec![e[0] + m.lee_lin(k).como(Ty::U64)]
        })[0]
    });
    let f = em.cierra(hs.pop().unwrap());
    let t = em.tensor(Dt::U64, vec![m.n() + 1], f);
    Ok((t, Variable { dim: 0, valor: n }))
}

fn non_zero(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let f = if t.r() == 0 { vec![1] } else { t.forma.to_vec() };
    let r = f.len();
    let dt = t.dt;
    let cumple = move |x: Ex| if dt == Dt::Bool { x } else { x.distinto(x.k(0.0)) };
    if let Some(b) = t.bits() {
        let v: Vec<u64> = (0..t.n()).filter(|&i| b[i as usize] != 0 && cumple(t.lee_lin(u(i))).cte() == Some(1)).collect();
        let n = v.len() as u64;
        let mut s = Vec::new();
        for d in 0..r {
            let p = producto(&f[d + 1..]);
            s.extend(v.iter().map(|&i| (i / p % f[d]) as i64));
        }
        return uno(o.cx.em.cte_i64(vec![r as u64, n], &s));
    }
    let m = t.n();
    let t2 = t.clone();
    let mas = o.cx.em.vago(Dt::Bool, vec![m], move |ix| cumple(t2.lee_lin(ix.lin())));
    let (i, v) = cuales(o, &mas)?;
    let mut s = o.cx.em.vago(Dt::I64, vec![r as u64, m], move |ix| {
        let x = i.lee_lin(ix.co(1));
        let mut e = None;
        for d in (0..r).rev() {
            let c = (x / u(producto(&f[d + 1..]))) % u(f[d]);
            e = Some(e.map_or(c, |a| ix.co(0).igual(u(d as u64)).si(c, a)));
        }
        e.unwrap().como(Ty::I64)
    });
    s.var = Some(Variable { dim: 1, ..v });
    uno(s)
}

fn compress(o: &mut Op) -> R<Vec<Val>> {
    let (mut t, c) = (o.t(0)?, o.t(1)?);
    let k = match o.hay_int("axis") {
        Some(a) => o.eje(a, t.r())?,
        None => {
            t = t.con_forma(vec![t.n()]);
            0
        }
    };
    let d = t.forma[k];
    if c.r() != 1 || c.forma[0] > d {
        return Err(o.falta("la condición tiene que ser una lista no más larga que el eje"));
    }
    if let Some(v) = c.enteros() {
        let v: Vec<i64> = (0..v.len() as i64).filter(|&i| v[i as usize] != 0).collect();
        let i = o.cx.em.cte_i64(vec![v.len() as u64], &v);
        return uno(recoge(o.cx, &t, &i, k));
    }
    let n = c.forma[0];
    let (i, v) = cuales(o, &c)?;
    // El hueco de más no se lee: la última posición se queda en la anterior.
    let i = o.cx.em.vago(Dt::U64, vec![n], move |ix| i.lee_lin(ix.lin()).min(u(d - 1)));
    let mut r = recoge(o.cx, &t, &i, k);
    r.var = Some(Variable { dim: k, ..v });
    uno(r)
}

/// Ordena `n` posiciones en cada fila, sin cambiar el orden de las que empatan. `va(g, fila, a, b)`
/// dice si `a` va antes que `b`. Da las `queda` primeras de cada fila.
pub fn ordena(cx: &mut Cx, filas: u64, n: u64, queda: u64, va: &dyn Fn(&mut Guion, Ex, Ex, Ex) -> Ex) -> Tensor {
    let em = &mut cx.em;
    if queda <= 32 && queda < n {
        // Pocas: cada una que mejora a la peor se inserta en su sitio.
        let h = em.hueco(Ty::U64, filas * queda, None);
        let (mut hs, ()) = em.guion(vec![h], |g, m| {
            g.por_filas(m[0], filas, |g, r, b| {
                g.veces(u(n), &[], |g, j, _| {
                    let entra = g.si(j.lt(u(queda)), |_| vec![si()], |g| {
                        let p = g.lee(b, u(queda - 1));
                        vec![va(g, r, j, p)]
                    })[0];
                    g.si(
                        entra,
                        |g| {
                            let h0 = j.min(u(queda - 1));
                            let h = g.mientras(h0, &[h0], |g, _, e| {
                                let ha = e[0] - u(1);
                                let p = g.lee(b, ha);
                                let m = va(g, r, j, p);
                                g.pon(b, e[0], m.si(p, j));
                                (m, vec![m.si(ha, e[0])])
                            })[0];
                            g.pon(b, h, j);
                            vec![]
                        },
                        |_| vec![],
                    );
                    vec![]
                });
            });
        });
        let f = em.cierra(hs.pop().unwrap());
        return em.tensor(Dt::U64, vec![filas, queda], f);
    }
    // Mezcla de abajo arriba, con dos copias que se turnan. Si el número de vueltas es impar, se
    // empieza en la segunda para acabar en la primera.
    let vueltas = 64 - u64::from((n - 1).leading_zeros());
    let h = em.hueco(Ty::U64, filas * 2 * n, None);
    let (mut hs, ()) = em.guion(vec![h], |g, m| {
        g.por_filas(m[0], filas, |g, r, b| {
            let ini = if vueltas % 2 == 1 { n } else { 0 };
            g.veces(u(n), &[], |g, j, _| {
                g.pon(b, j + u(ini), j);
                vec![]
            });
            g.veces(u(vueltas), &[u(ini), u(1)], |g, _, e| {
                let (de, paso) = (e[0], e[1]);
                let a_ = u(n) - de;
                let doble = paso + paso;
                // Cada pareja de tramos `[a, medio)` y `[medio, fin)`.
                g.mientras(u(n), &[u(0)], |g, _, e| {
                    let a = e[0];
                    let medio = (a + paso).min(u(n));
                    let fin = (a + doble).min(u(n));
                    let (medio, fin) = (g.sea(medio), g.sea(fin));
                    g.veces(fin - a, &[a, medio], |g, k, e| {
                        let (x, y) = (e[0], e[1]);
                        let toma = g.si(
                            x.ge(medio),
                            |_| vec![no()],
                            |g| {
                                g.si(y.ge(fin), |_| vec![si()], |g| {
                                    let (p, q) = (g.lee(b, de + x), g.lee(b, de + y));
                                    // Con empate, el de la izquierda.
                                    vec![!va(g, r, q, p)]
                                })
                            },
                        )[0];
                        let p = g.lee(b, de + toma.si(x, y));
                        g.pon(b, a_ + a + k, p);
                        let t = toma.como(Ty::U64);
                        vec![x + t, y + u(1) - t]
                    });
                    (fin.lt(u(n)), vec![fin])
                });
                vec![a_, doble]
            });
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    let t = em.tensor(Dt::U64, vec![filas, 2 * n], f);
    tajada(cx, &t, 1, 0, queda)
}

/// Un número de 32 bits o menos como un `u32` que se ordena igual. Los dos ceros son iguales y un
/// NaN es mayor que todo. `None` si no cabe.
pub fn clave(x: Ex) -> Option<Ex> {
    let t = Ty::U32;
    let alto = ki(t, 1 << 31);
    Some(match x.ty() {
        Ty::F16 | Ty::F32 => {
            let x = x.como(Ty::F32);
            let b = x.igual(x.k(0.0)).si(k(t, 0.0), x.a_bits());
            // Con signo, al revés; si no, detrás de todos los negativos.
            let m = b.como(Ty::I32).shr(31).como(t) | alto;
            x.es_nan().si(ki(t, i128::from(u32::MAX)), b ^ m)
        }
        Ty::I8 | Ty::I16 | Ty::I32 => x.como(Ty::I32).como(t) ^ alto,
        Ty::Bool | Ty::U8 | Ty::U16 | Ty::U32 => x.como(t),
        _ => return None,
    })
}

/// Como [`ordena`], de menor a mayor `clave(fila, posición)`, que es un `u32`. Se ordena la clave
/// y la posición juntas en un `u64`: sin saltos que adivinar y sin ir a buscar cada valor.
pub fn ordena_claves(cx: &mut Cx, filas: u64, n: u64, queda: u64, clave: &dyn Fn(Ex, Ex) -> Ex) -> Tensor {
    const TRAMO: u64 = 8;
    const BLOQUE: u64 = 64;
    let em = &mut cx.em;
    let junta = |r: Ex, j: Ex| clave(r, j).como(Ty::U64).shl(32) | j;
    let sin_clave = |t: Tensor, em: &super::emite::Emisor| em.vago(Dt::U64, t.forma.to_vec(), move |ix| t.lee(ix) & u(0xffff_ffff));
    if queda <= 32 && queda < n {
        // Pocas: cada una que mejora a la peor se inserta en su sitio, y los bloques en los que
        // ninguna la mejora se saltan enteros.
        let h = em.hueco(Ty::U64, filas * queda, None);
        let (mut hs, ()) = em.guion(vec![h], |g, m| {
            g.por_filas(m[0], filas, |g, r, b| {
                g.veces(u(queda), &[], |g, j, _| {
                    g.pon(b, j, u(u64::MAX));
                    vec![]
                });
                let mete = |g: &mut Guion, j: Ex| {
                    let q = g.sea(junta(r, j));
                    let peor = g.lee(b, u(queda - 1));
                    g.si(
                        q.lt(peor),
                        |g| {
                            let h = g.mientras(u(queda - 1), &[u(queda - 1)], |g, _, e| {
                                let ha = e[0] - u(1);
                                let p = g.lee(b, ha);
                                let m = q.lt(p);
                                g.pon(b, e[0], m.si(p, q));
                                (m, vec![m.si(ha, e[0])])
                            })[0];
                            g.pon(b, h, q);
                            vec![]
                        },
                        |_| vec![],
                    );
                };
                if n >= BLOQUE {
                    g.veces(u(n / BLOQUE), &[], |g, t, _| {
                        let peor = g.lee(b, u(queda - 1)).shr(32).como(Ty::U32);
                        let hay = fold(Bin::Or, BLOQUE, k(Ty::U32, 0.0), |i| clave(r, lin([(t, BLOQUE as i64), (i, 1)], 0)).le(peor).como(Ty::U32));
                        g.si(
                            hay.distinto(k(Ty::U32, 0.0)),
                            |g| {
                                g.veces(u(BLOQUE), &[], |g, i, _| {
                                    mete(g, lin([(t, BLOQUE as i64), (i, 1)], 0));
                                    vec![]
                                });
                                vec![]
                            },
                            |_| vec![],
                        );
                        vec![]
                    });
                }
                if !n.is_multiple_of(BLOQUE) {
                    g.veces(u(n % BLOQUE), &[], |g, i, _| {
                        mete(g, i + u(n / BLOQUE * BLOQUE));
                        vec![]
                    });
                }
            });
        });
        let f = em.cierra(hs.pop().unwrap());
        let t = em.tensor(Dt::U64, vec![filas, queda], f);
        return sin_clave(t, em);
    }
    // Tramos de 8 ya en orden, y luego mezcla de abajo arriba con dos copias que se turnan.
    let mut vueltas = 0;
    while TRAMO << vueltas < n {
        vueltas += 1;
    }
    let h = em.hueco(Ty::U64, filas * 2 * n, None);
    let (mut hs, ()) = em.guion(vec![h], |g, m| {
        g.por_filas(m[0], filas, |g, r, b| {
            let ini = if vueltas % 2 == 1 { n } else { 0 };
            // El sitio de cada una en su tramo es cuántas de él van antes.
            let pone = |g: &mut Guion, a: Ex, largo: u64| {
                g.veces(u(largo), &[], |g, i, _| {
                    let q = g.sea(junta(r, a + i));
                    let antes = fold(Bin::Add, largo, u(0), |j| junta(r, a + j).lt(q).como(Ty::U64));
                    g.pon(b, a + u(ini) + antes, q);
                    vec![]
                });
            };
            if n >= TRAMO {
                g.veces(u(n / TRAMO), &[], |g, t, _| {
                    pone(g, t * u(TRAMO), TRAMO);
                    vec![]
                });
            }
            if !n.is_multiple_of(TRAMO) {
                pone(g, u(n / TRAMO * TRAMO), n % TRAMO);
            }
            if vueltas == 0 {
                return;
            }
            g.veces(u(vueltas), &[u(ini), u(TRAMO)], |g, _, e| {
                let (de, paso) = (e[0], e[1]);
                let a_ = u(n) - de;
                let doble = paso + paso;
                g.mientras(u(n), &[u(0)], |g, _, e| {
                    let a = e[0];
                    let medio = g.sea((a + paso).min(u(n)));
                    let fin = g.sea((a + doble).min(u(n)));
                    // De cada tramo solo hacen falta las primeras.
                    g.veces((fin - a).min(u(queda)), &[a, medio], |g, k, e| {
                        let (x, y) = (e[0], e[1]);
                        let (p, q) = (g.lee(b, de + x.min(medio - u(1))), g.lee(b, de + y.min(fin - u(1))));
                        let toma = x.lt(medio) & (y.ge(fin) | p.lt(q));
                        g.pon(b, a_ + a + k, toma.si(p, q));
                        let t = toma.como(Ty::U64);
                        vec![x + t, y + u(1) - t]
                    });
                    (fin.lt(u(n)), vec![fin])
                });
                vec![a_, doble]
            });
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    let t = em.tensor(Dt::U64, vec![filas, 2 * n], f);
    let t = tajada(cx, &t, 1, 0, queda);
    sin_clave(t, &cx.em)
}

fn top_k(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let q = match o.hay_int("k") {
        Some(k) => k,
        None => o.enteros(1)?.first().copied().unwrap_or(-1),
    };
    let k = o.eje(o.int("axis", -1), t.r())?;
    let n = t.forma[k];
    let q = u64::try_from(q).ok().filter(|&q| q <= n).ok_or_else(|| o.falta(format!("k = {q} no vale en un eje de {n}")))?;
    let mayor = o.int("largest", 1) != 0;
    // El eje, al final y seguido.
    let r = t.r();
    let mut p: Vec<usize> = (0..r).filter(|&d| d != k).collect();
    p.push(k);
    let mut fuera: Vec<u64> = p[..r - 1].iter().map(|&d| t.forma[d]).collect();
    let mut inv = vec![0; r];
    for (i, &d) in p.iter().enumerate() {
        inv[d] = i;
    }
    let mut f = t.forma.to_vec();
    f[k] = q;
    if q == 0 || producto(&f) == 0 {
        let (a, b) = (o.cx.em.constante(t.dt, f.clone(), vec![]), o.cx.em.constante(Dt::I64, f, vec![]));
        return Ok(vec![Val::T(a), Val::T(b)]);
    }
    let x = o.cx.em.fijo(&traspone(o.cx, &t, &p));
    let filas = x.n() / n;
    let x1 = x.con_forma(vec![filas, n]);
    let i = if x1.ty().bits() <= 32 && n < 1 << 32 {
        ordena_claves(o.cx, filas, n, q, &|r, j| {
            let c = clave(x1.lee_co(&[r, j])).unwrap();
            if mayor { c ^ ki(Ty::U32, i128::from(u32::MAX)) } else { c }
        })
    } else {
        ordena(o.cx, filas, n, q, &|_, r, a, b| {
            let (a, b) = (x1.lee_co(&[r, a]), x1.lee_co(&[r, b]));
            if mayor { a.gt(b) } else { a.lt(b) }
        })
    };
    let i = o.cx.em.fijo(&i);
    let i1 = i.clone();
    let v = o.cx.em.vago(t.dt, vec![filas, q], move |ix| x1.lee_co(&[ix.co(0), i1.lee(ix)]));
    let i = o.cx.em.vago(Dt::I64, vec![filas, q], move |ix| i.lee(ix).como(Ty::I64));
    fuera.push(q);
    Ok([v, i].iter().map(|t| Val::T(traspone(o.cx, &t.con_forma(fuera.clone()), &inv))).collect())
}

fn unique(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let ord = o.int("sorted", 1) != 0;
    let (x, k) = match o.hay_int("axis") {
        Some(a) => (t.clone(), Some(o.eje(a, t.r())?)),
        None => (t.con_forma(vec![t.n()]), None),
    };
    let e = k.unwrap_or(0);
    let n = x.forma[e];
    // Cada elemento es un tramo de `w` seguidos.
    let mut p: Vec<usize> = vec![e];
    p.extend((0..x.r()).filter(|&d| d != e));
    let y = traspone(o.cx, &x, &p);
    let w = producto(&y.forma[1..]);
    if n == 0 {
        let vac = |o: &Op| Val::T(o.cx.em.constante(Dt::I64, vec![0], vec![]));
        return Ok(vec![Val::T(x), vac(o), vac(o), vac(o)]);
    }
    let y = o.cx.em.fijo(&y).con_forma(vec![n, w]);
    // Dos tramos: si el primero va antes, y si son iguales. Un NaN va el último e igual a otro.
    let mira = |g: &mut Guion, a: Ex, b: Ex| -> (Ex, Ex) {
        let r = g.mientras(u(w), &[no(), si()], |_, k, _| {
            let (x, y) = (y.lee_co(&[a, k]), y.lee_co(&[b, k]));
            let menor = if x.ty().flotante() { x.lt(y) | (!x.es_nan() & y.es_nan()) } else { x.lt(y) };
            let igual = if x.ty().flotante() { x.igual(y) | (x.es_nan() & y.es_nan()) } else { x.igual(y) };
            (igual, vec![menor, igual])
        });
        (r[0], r[1])
    };
    let orden = if w == 1 && y.ty().bits() <= 32 && n < 1 << 32 {
        ordena_claves(o.cx, 1, n, n, &|_, j| clave(y.lee_lin(j)).unwrap())
    } else {
        ordena(o.cx, 1, n, n, &|g, _, a, b| mira(g, a, b).0)
    };
    let orden = o.cx.em.fijo(&orden);
    let em = &mut o.cx.em;
    // Primeras apariciones, a cuál va cada uno, cuántos hay de cada, y una tabla de apoyo.
    let hs: Vec<_> = [n, n, n, 2 * n].iter().map(|&n| em.hueco(Ty::U64, n, None)).collect();
    let (mut hs, v) = em.guion(hs, |g, m| {
        let c = g.veces(u(n), &[u(0), u(0)], |g, s, e| {
            let p = g.sea(orden.lee_lin(s));
            let nuevo = g.si(s.igual(u(0)), |_| vec![si()], |g| vec![!mira(g, e[1], p).1])[0];
            let c = e[0] + nuevo.como(Ty::U64);
            let q = c - u(1);
            g.si(
                nuevo,
                |g| {
                    g.pon(m[0], q, p);
                    g.pon(m[2], q, u(0));
                    vec![]
                },
                |_| vec![],
            );
            g.pon(m[1], p, q);
            let k = g.lee(m[2], q);
            g.pon(m[2], q, k + u(1));
            vec![c, p]
        })[0];
        if !ord {
            // Se renumeran por orden de aparición.
            g.veces(u(n), &[], |g, i, _| {
                g.pon(m[3], i, u(u64::MAX));
                let k = g.lee(m[2], i.min(c - u(1)));
                g.pon(m[3], i + u(n), k);
                vec![]
            });
            g.veces(u(n), &[u(0)], |g, i, e| {
                let q = g.lee(m[1], i);
                let a = g.lee(m[3], q);
                let nuevo = a.igual(u(u64::MAX));
                let r = g.si(
                    nuevo,
                    |g| {
                        g.pon(m[3], q, e[0]);
                        g.pon(m[0], e[0], i);
                        let k = g.lee(m[3], q + u(n));
                        g.pon(m[2], e[0], k);
                        vec![e[0], e[0] + u(1)]
                    },
                    |_| vec![a, e[0]],
                );
                g.pon(m[1], i, r[0]);
                vec![r[1]]
            });
        }
        c
    });
    em.cierra(hs.pop().unwrap());
    let ts: Vec<Tensor> = hs
        .into_iter()
        .map(|h| {
            let f = em.cierra(h);
            em.tensor(Dt::U64, vec![n], f)
        })
        .collect();
    // Más allá de los que hay, la memoria no se ha escrito: el índice se acota.
    let pri = ts[0].clone();
    let idx = o.cx.em.vago(Dt::U64, vec![n], move |ix| pri.lee_lin(ix.lin()).min(u(n - 1)));
    let mut vals = recoge(o.cx, &x, &idx, e);
    vals.var = Some(Variable { dim: e, valor: v });
    let mut sale = vec![Val::T(vals)];
    for (j, t) in ts.into_iter().enumerate() {
        let mut s = o.cx.em.vago(Dt::I64, vec![n], move |ix| t.lee(ix).como(Ty::I64));
        if j != 1 {
            s.var = Some(Variable { dim: 0, valor: v });
        }
        sale.push(Val::T(s));
    }
    Ok(sale)
}
