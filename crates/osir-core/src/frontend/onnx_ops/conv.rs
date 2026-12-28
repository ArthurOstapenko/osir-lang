//! Convoluciones y agrupaciones (`Pool`), en cualquier número de dimensiones.

use super::elem::{k_de, mapa};
use super::emite::{Ix, Tensor, producto, ty_cuenta, ty_guarda};
use super::expr::{Bin, Ex, Ty, fold, k, lin, u};
use super::forma::{junta, rellena, tajada, traspone};
use super::linear::{por, recuantiza};
use super::mates as m;
use super::modelo::{Dt, elementos};
use super::reduce::{ancho, borde, como, neutro, reduce};
use super::{Cx, Hace, Op, R, Val, uno};
use std::rc::Rc;

/// Una copia de los datos en columnas de más de estos elementos se hace por partes: así cabe en
/// la L2 y se reutiliza.
const COLUMNAS: u64 = 1 << 18;
/// Hasta cuántos elementos de una ventana se escriben uno a uno, sin bucle.
const SUELTOS: u64 = 32;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "Conv" => |o| {
            let (x, w, b) = (o.t(0)?, o.t(1)?, o.opt(2)?);
            let v = ventana(o, &x, &w, false)?;
            uno(conv(o, &x, &w, b.as_ref(), &v, x.dt)?)
        },
        "ConvInteger" => conv_entera,
        "QLinearConv" => conv_q,
        "ConvTranspose" => conv_traspuesta,
        "Col2Im" => col2im_op,
        "DeformConv" => deformable,
        "CausalConvWithState" => causal,
        "MaxPool" => max_pool,
        "AveragePool" | "LpPool" => suma_pool,
        "GlobalAveragePool" | "GlobalMaxPool" | "GlobalLpPool" => global,
        "MaxUnpool" => max_unpool,
        _ => return None,
    })
}

/// Cómo se mueve el núcleo por cada dimensión.
#[derive(Clone, Debug)]
pub struct Ventana {
    pub k: Vec<u64>,
    pub s: Vec<u64>,
    pub d: Vec<u64>,
    pub p: Vec<(u64, u64)>,
    pub sal: Vec<u64>,
}

fn lista(o: &Op, n: &str, q: usize, d: i64, minimo: i64) -> R<Vec<u64>> {
    let v = o.ints(n).unwrap_or_else(|| vec![d; q]);
    if v.len() != q || v.iter().any(|&x| x < minimo || x > 1 << 40) {
        return Err(o.falta(format!("`{n}` = {v:?} no vale para {q} dimensiones")));
    }
    Ok(v.iter().map(|&x| x as u64).collect())
}

/// Pasos, dilataciones y relleno para datos de tamaño `ent`.
fn mueve(o: &Op, ent: &[u64], nucleo: &[u64], techo: bool) -> R<Ventana> {
    let q = ent.len();
    let (s, d) = (lista(o, "strides", q, 1, 1)?, lista(o, "dilations", q, 1, 1)?);
    let pads = lista(o, "pads", 2 * q, 0, 0)?;
    let modo = o.texto("auto_pad", "NOTSET");
    let mut v = Ventana { k: nucleo.to_vec(), s, d, p: vec![], sal: vec![] };
    for i in 0..q {
        if v.k[i] == 0 || v.k[i] > 1 << 40 {
            return Err(o.falta(format!("un núcleo de tamaño {nucleo:?} no vale")));
        }
        let (n, s, e) = (ent[i], v.s[i], (v.k[i] - 1) * v.d[i] + 1);
        let (p, sal) = match modo.as_str() {
            "NOTSET" | "" => {
                let p = (pads[i], pads[i + q]);
                let t = n + p.0 + p.1;
                if t < e {
                    return Err(o.falta(format!("el núcleo ocupa {e} y solo hay {t}")));
                }
                let mut r = if techo { (t - e).div_ceil(s) } else { (t - e) / s } + 1;
                // Una ventana que empiece ya en el relleno del final no cuenta.
                if techo && (r - 1) * s >= n + p.0 {
                    r -= 1;
                }
                (p, r)
            }
            "VALID" => {
                if n < e {
                    return Err(o.falta(format!("el núcleo ocupa {e} y solo hay {n}")));
                }
                ((0, 0), if techo { (n - e + 1).div_ceil(s) } else { (n - e) / s + 1 })
            }
            "SAME_UPPER" | "SAME_LOWER" => {
                let r = n.div_ceil(s);
                let t = (r.saturating_sub(1) * s + e).saturating_sub(n);
                (if modo == "SAME_UPPER" { (t / 2, t - t / 2) } else { (t - t / 2, t / 2) }, r)
            }
            _ => return Err(o.falta(format!("`auto_pad` = `{modo}` no existe"))),
        };
        v.p.push(p);
        v.sal.push(sal);
    }
    Ok(v)
}

fn ventana(o: &Op, x: &Tensor, w: &Tensor, techo: bool) -> R<Ventana> {
    if x.r() < 3 || w.r() != x.r() {
        return Err(o.falta(format!("los datos {:?} y el núcleo {:?} no van juntos", x.forma, w.forma)));
    }
    if o.ints("kernel_shape").is_some_and(|k| k.iter().map(|&x| x as u64).ne(w.forma[2..].iter().copied())) {
        return Err(o.falta("`kernel_shape` no coincide con el núcleo"));
    }
    mueve(o, &x.forma[2..], &w.forma[2..], techo)
}

/// Rellena las dimensiones espaciales con `valor`, y lo que haga falta de más al final para que
/// la última ventana no se salga.
fn con_relleno(cx: &mut Cx, x: &Tensor, v: &Ventana, valor: &Tensor) -> R<Tensor> {
    let mut p = vec![(0, 0), (0, 0)];
    for i in 0..v.k.len() {
        let n = x.forma[2 + i];
        let hasta = if v.sal[i] == 0 { 0 } else { (v.sal[i] - 1) * v.s[i] + (v.k[i] - 1) * v.d[i] + 1 };
        let hay = n + v.p[i].0 + v.p[i].1;
        p.push((v.p[i].0 as i64, (v.p[i].1 + hasta.saturating_sub(hay)) as i64));
    }
    if p.iter().all(|x| *x == (0, 0)) {
        return Ok(x.clone());
    }
    let r = rellena(cx, x, &p, "constant", valor, None)?;
    Ok(if r.trozo().is_some() { r } else { cx.em.fijo(&r) })
}

/// Convolución. `dt` es el tipo de la salida y en el que se suma.
fn conv(o: &mut Op, x: &Tensor, w: &Tensor, b: Option<&Tensor>, v: &Ventana, dt: Dt) -> R<Tensor> {
    let cero = {
        let d = x.dt;
        o.cx.em.vago(d, vec![], move |_| k_de(d, 0.0))
    };
    let g = o.int("group", 1).max(0) as u64;
    let (n, c, mm) = (x.forma[0], x.forma[1], w.forma[0]);
    if g == 0 || c % g != 0 || mm % g != 0 || w.forma[1] != c / g || b.is_some_and(|b| b.n() != mm) {
        return Err(o.falta(format!("con {g} grupos, {:?} y {:?} no van juntos", x.forma, w.forma)));
    }
    let xp = con_relleno(o.cx, x, v, &cero)?;
    conv_ya(o, &xp, w, b, v, g, dt, n, c, mm)
}

#[allow(clippy::too_many_arguments)]
fn conv_ya(o: &mut Op, xp: &Tensor, w: &Tensor, b: Option<&Tensor>, v: &Ventana, g: u64, dt: Dt, n: u64, c: u64, mm: u64) -> R<Tensor> {
    let q = v.k.len();
    let (l, kk) = (producto(&v.sal), producto(&v.k));
    let (cg, mg, ty) = (c / g, mm / g, ty_cuenta(dt));
    let mut forma = vec![n, mm];
    forma.extend(&v.sal);
    elementos(&forma)?;
    if producto(&forma) == 0 {
        return Ok(o.cx.em.constante(dt, forma, vec![]));
    }
    let xp = o.cx.em.fijo(xp);
    let w = o.cx.em.fijo(w);
    let sesgo = |o: &mut Op, t: &Tensor, f: Vec<u64>| match b {
        Some(b) => {
            let b = b.con_forma(f);
            mapa(o, dt, &[t, &b], |v| v[0] + v[1])
        }
        None => Ok(t.clone()),
    };
    if cg == 1 && kk <= SUELTOS {
        // Cada canal por su lado: los pocos productos de cada elemento se escriben uno a uno y el
        // bucle va por la fila.
        let (v2, x2) = (v.clone(), xp.clone());
        let t = o.cx.em.vago(dt, forma.clone(), move |ix| {
            let ch = ix.co(1);
            let mut s: Option<Ex> = None;
            for t in 0..kk {
                let co = toma(&v2, ix, 2, t);
                let mut a = vec![ix.co(0), ch / u(mg)];
                a.extend(co);
                let p = x2.lee_co(&a).como(ty) * w.lee_lin(lin([(ch, kk as i64)], t as i64)).como(ty);
                s = Some(s.map_or(p, |s| s + p));
            }
            s.unwrap()
        });
        let mut f = vec![1; 2 + q];
        f[1] = mm;
        return sesgo(o, &t, f);
    }
    let w = w.con_forma(vec![g, mg, cg * kk]);
    if kk == 1 && v.s.iter().all(|&s| s == 1) {
        let p = por(o.cx, &w, &xp.con_forma(vec![n, g, cg, l]), dt)?;
        return Ok(sesgo(o, &p, vec![1, g, mg, 1])?.con_forma(forma));
    }
    // Los datos de cada ventana, en columnas: `[grupos, canales · núcleo, posiciones]`.
    let columnas = |cx: &mut Cx, nn: Ex, desde: Ex, alto: u64| {
        let (v2, x2) = (v.clone(), xp.clone());
        let mut f = vec![g, cg];
        f.extend(&v.k);
        f.push(alto);
        f.extend(&v.sal[1..]);
        let t = cx.em.vago(x2.dt, f, move |ix| {
            let mut a = vec![nn, ix.tramo(0, 2)];
            for i in 0..q {
                let s = ix.co(2 + q + i);
                let s = if i == 0 { s + desde } else { s };
                a.push(lin([(s, v2.s[i] as i64), (ix.co(2 + i), v2.d[i] as i64)], 0));
            }
            x2.lee_co(&a)
        });
        cx.em.fijo(&t).con_forma(vec![g, cg * kk, alto * l / v.sal[0]])
    };
    let total = c * kk * l;
    if n == 1 && total <= COLUMNAS {
        let im = columnas(o.cx, u(0), u(0), v.sal[0]);
        let p = por(o.cx, &w, &im, dt)?;
        return Ok(sesgo(o, &p, vec![g, mg, 1])?.con_forma(forma));
    }
    // Por franjas de la primera dimensión espacial, las más altas que quepan.
    let h = v.sal[0];
    let alto = (1..=h).rev().find(|a| h.is_multiple_of(*a) && (total / h * a <= COLUMNAS || *a == 1)).unwrap();
    let fr = h / alto;
    let ls = alto * l / h;
    let mut hu = o.cx.em.hueco(ty_guarda(dt), producto(&forma), None);
    let nada = std::collections::BTreeMap::new();
    let b2 = b.cloned();
    o.cx.por_partes(&mut hu, n * fr, |cx, p| {
        let im = columnas(cx, p / u(fr), lin([(p % u(fr), alto as i64)], 0), alto);
        let r = por(cx, &w, &im, dt)?;
        let mut o = Op { cx, nombre: "Conv".into(), attrs: &nada, ent: vec![], n_sal: 1, directas: vec![], usadas: vec![] };
        match &b2 {
            Some(b) => mapa(&mut o, dt, &[&r, &b.con_forma(vec![g, mg, 1])], |v| v[0] + v[1]),
            None => Ok(r),
        }
    })?;
    let f = o.cx.em.cierra(hu);
    let t = o.cx.em.tensor(dt, vec![n, fr, mm, ls], f);
    Ok(traspone(o.cx, &t, &[0, 2, 1, 3]).con_forma(forma))
}

/// Las coordenadas espaciales de los datos para el elemento `t` del núcleo en la posición `ix`.
fn toma(v: &Ventana, ix: &Ix, a: usize, t: u64) -> Vec<Ex> {
    let q = v.k.len();
    let mut t = t;
    let mut co = vec![u(0); q];
    for i in (0..q).rev() {
        co[i] = lin([(ix.co(a + i), v.s[i] as i64)], (t % v.k[i] * v.d[i]) as i64);
        t /= v.k[i];
    }
    co
}

// ----- Enteros ----------------------------------------------------------------------------------

/// Suma de `(x − zx)·(w − zw)` en `i32`.
fn conv_i32(o: &mut Op, x: &Tensor, zx: Option<&Tensor>, w: &Tensor, zw: Option<&Tensor>, b: Option<&Tensor>) -> R<Tensor> {
    let v = ventana(o, x, w, false)?;
    let g = o.int("group", 1).max(0) as u64;
    let (n, c, mm) = (x.forma[0], x.forma[1], w.forma[0]);
    if g == 0 || c % g != 0 || mm % g != 0 || w.forma[1] != c / g {
        return Err(o.falta(format!("con {g} grupos, {:?} y {:?} no van juntos", x.forma, w.forma)));
    }
    let kk = w.n() / (mm.max(1));
    let (x, zx) = super::linear::en_i8(o.cx, x, zx).map_err(|e| o.falta(e))?;
    let (w, zw) = super::linear::en_i8(o.cx, w, zw).map_err(|e| o.falta(e))?;
    let relleno = match &zx {
        Some(z) => {
            let z = z.clone();
            o.cx.em.vago(Dt::I8, vec![], move |_| z.lee_lin(u(0)).como(Ty::I8))
        }
        None => o.cx.em.vago(Dt::I8, vec![], |_| k(Ty::I8, 0.0)),
    };
    let xp = con_relleno(o.cx, &x, &v, &relleno)?;
    // `Σ(x − zx)(w − zw) = Σx·w − zx·Σw − zw·Σx + K·zx·zw`. Todo lo que no lleva `x` es igual en
    // el canal, y se suma con el sesgo.
    let mut suma = b.cloned();
    if let Some(z) = &zx {
        let e: Vec<usize> = (1..w.r()).collect();
        let s = reduce(o.cx, &w, &e, Dt::I32, Bin::Add, |x| x.como(Ty::I32)).con_forma(vec![mm]);
        let z = z.con_forma(vec![]);
        let mut t = mapa(o, Dt::I32, &[&s, &z], |v| -v[0] * v[1])?;
        if let Some(q) = &zw {
            t = mapa(o, Dt::I32, &[&t, &z, &q.con_forma(vec![q.n()])], move |v| v[0] + v[1] * v[2] * k(Ty::I32, kk as f64))?;
        }
        if let Some(b) = &suma {
            t = mapa(o, Dt::I32, &[&t, b], |v| v[0] + v[1])?;
        }
        suma = Some(match o.cx.em.prueba(&t)? {
            Some(t) => t,
            None => o.cx.em.fijo(&t),
        });
    }
    let r = conv_ya(o, &xp, &w, suma.as_ref(), &v, g, Dt::I32, n, c, mm)?;
    let Some(zw) = zw else { return Ok(r) };
    // La suma de los datos de cada ventana es otra convolución, con unos.
    let mut f = w.forma.to_vec();
    f[0] = g;
    let unos = o.cx.em.constante(Dt::I8, f.clone(), vec![1; producto(&f) as usize]);
    let s = conv_ya(o, &xp, &unos, None, &v, g, Dt::I32, n, c, g)?;
    let l = producto(&v.sal);
    let (forma, por_canal) = (r.forma.to_vec(), zw.n() == mm);
    let s = o.cx.em.fijo(&s).con_forma(vec![n, g, 1, l]);
    let zw = zw.con_forma(if por_canal { vec![g, mm / g, 1] } else { vec![] });
    let r = mapa(o, Dt::I32, &[&r.con_forma(vec![n, g, mm / g, l]), &s, &zw], |v| v[0] - v[1] * v[2])?;
    Ok(r.con_forma(forma))
}

fn conv_entera(o: &mut Op) -> R<Vec<Val>> {
    let (x, w, zx, zw) = (o.t(0)?, o.t(1)?, o.opt(2)?, o.opt(3)?);
    uno(conv_i32(o, &x, zx.as_ref(), &w, zw.as_ref(), None)?)
}

fn conv_q(o: &mut Op) -> R<Vec<Val>> {
    let t = (0..8).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let b = o.opt(8)?;
    let r = conv_i32(o, &t[0], Some(&t[2]), &t[3], Some(&t[5]), b.as_ref())?;
    let canal = |t: &Tensor| {
        let mut f = vec![1; r.r()];
        f[1] = t.n();
        t.con_forma(f)
    };
    let sw = canal(&t[4]);
    uno(recuantiza(o, &r, &t[1].con_forma(vec![]), &sw, &t[6].con_forma(vec![]), &t[7].con_forma(vec![]))?)
}

// ----- Al revés: cada dato reparte --------------------------------------------------------------

/// Suma las columnas `[q, núcleo, posiciones]` en su sitio: `[q, tamaño entero…]`. `ent` son las
/// posiciones por dimensión.
fn reparte(cx: &mut Cx, col: &Tensor, v: &Ventana, ent: &[u64], tam: &[u64]) -> Tensor {
    let (q, kk, l) = (col.forma[0], col.forma[1], producto(ent));
    let n = producto(tam);
    let ty = ty_guarda(col.dt);
    let nd = ent.len();
    let em = &mut cx.em;
    let col = em.fijo(col);
    let h = em.hueco(ty, q * n, None);
    let w = ent[nd - 1];
    let filas = Rc::new(ent[..nd - 1].to_vec());
    let nk = Rc::new(v.k.clone());
    let tam2 = Rc::new(tam.to_vec());
    let (mut hs, ()) = em.guion(vec![h], |g, z| {
        g.por_filas(z[0], q, |g, j, b| {
            g.veces(u(n), &[], |g, i, _| {
                g.pon(b, i, k(ty, 0.0));
                vec![]
            });
            if l == 0 {
                return;
            }
            g.veces(u(kk), &[], |g, t, _| {
                let ik = Ix::de_lin(&nk, t);
                g.veces(u(l / w), &[], |g, r, _| {
                    let ir = Ix::de_lin(&filas, r);
                    let mut co: Vec<Ex> = (0..nd - 1).map(|d| lin([(ir.co(d), v.s[d] as i64), (ik.co(d), v.d[d] as i64)], 0)).collect();
                    co.push(lin([(ik.co(nd - 1), v.d[nd - 1] as i64)], 0));
                    let base = g.sea(Ix::de_co(&tam2, &co).lin());
                    g.veces(u(w), &[], |g, i, _| {
                        let p = lin([(base, 1), (i, v.s[nd - 1] as i64)], 0);
                        let x = col.lee_lin(lin([(j, (kk * l) as i64), (t, l as i64), (r, w as i64), (i, 1)], 0));
                        let y = g.lee(b, p);
                        g.pon(b, p, y + x);
                        vec![]
                    });
                    vec![]
                });
                vec![]
            });
        });
    });
    let f = em.cierra(hs.pop().unwrap());
    let mut forma = vec![q];
    forma.extend(tam);
    em.tensor(col.dt, forma, f)
}

fn conv_traspuesta(o: &mut Op) -> R<Vec<Val>> {
    let (x0, w0, b) = (o.t(0)?, o.t(1)?, o.opt(2)?);
    if x0.r() < 3 || w0.r() != x0.r() {
        return Err(o.falta(format!("los datos {:?} y el núcleo {:?} no van juntos", x0.forma, w0.forma)));
    }
    let q = x0.r() - 2;
    let g = o.int("group", 1).max(0) as u64;
    let (n, c) = (x0.forma[0], x0.forma[1]);
    if g == 0 || c % g != 0 || w0.forma[0] != c {
        return Err(o.falta(format!("con {g} grupos, {:?} y {:?} no van juntos", x0.forma, w0.forma)));
    }
    let ent = x0.forma[2..].to_vec();
    let (mg, kn) = (w0.forma[1], w0.forma[2..].to_vec());
    let mm = mg * g;
    let (s, d, op) = (lista(o, "strides", q, 1, 1)?, lista(o, "dilations", q, 1, 1)?, lista(o, "output_padding", q, 0, 0)?);
    let pads = lista(o, "pads", 2 * q, 0, 0)?;
    let modo = o.texto("auto_pad", "NOTSET");
    let dada = o.ints("output_shape");
    let (mut tam, mut p, mut sal) = (vec![], vec![], vec![]);
    for i in 0..q {
        if ent[i] == 0 || kn[i] == 0 {
            return Err(o.falta("no hay datos"));
        }
        let t = s[i] * (ent[i] - 1) + (kn[i] - 1) * d[i] + 1;
        let lleno = (t + op[i]) as i64;
        let y = match (&dada, modo.as_str()) {
            (Some(f), _) => Some(*f.get(i + f.len().saturating_sub(q)).ok_or_else(|| o.falta("`output_shape` es corto"))?),
            (None, "SAME_UPPER" | "SAME_LOWER") => Some((ent[i] * s[i]) as i64),
            _ => None,
        };
        let (a, z) = match y {
            Some(y) => {
                let t = lleno - y;
                let medio = t.div_euclid(2);
                if modo == "SAME_UPPER" { (medio, t - medio) } else { (t - medio, medio) }
            }
            None if modo == "VALID" => (0, 0),
            None => (pads[i] as i64, pads[i + q] as i64),
        };
        let y = lleno - a - z;
        if y < 1 {
            return Err(o.falta("la salida se queda sin tamaño"));
        }
        tam.push(t);
        p.push((-a, op[i] as i64 - z));
        sal.push(y as u64);
    }
    let (kk, l) = (producto(&kn), producto(&ent));
    let mut forma = vec![n, mm];
    forma.extend(&sal);
    elementos(&forma)?;
    let v = Ventana { k: kn, s, d, p: vec![], sal: vec![] };
    let (x, w) = (ancho(o.cx, &x0), ancho(o.cx, &w0));
    let (x, w) = (o.cx.em.fijo(&x), o.cx.em.fijo(&w));
    let b = b.map(|b| ancho(o.cx, &b));
    let cg = c / g;
    // Por canales de salida, los que quepan a la vez.
    let jun = (1..=mg).rev().find(|j| mg % j == 0 && (j * kk * l <= COLUMNAS || *j == 1)).unwrap();
    let partes = n * mm / jun;
    let mut h = o.cx.em.hueco(ty_guarda(x.dt), producto(&forma), None);
    let dt = x.dt;
    o.cx.por_partes(&mut h, partes, |cx, pa| {
        let canal = lin([(pa % u(mm / jun), jun as i64)], 0);
        let nn = pa / u(mm / jun);
        let (gr, m0) = (canal / u(mg), canal % u(mg));
        let (x2, w2) = (x.con_forma(vec![n, g, cg, l]), w.con_forma(vec![g, cg, mg, kk]));
        // Traspuesto: `[canales · núcleo, entradas] × [entradas, posiciones]`.
        let a = cx.em.vago(dt, vec![jun, kk, cg], move |ix| w2.lee_co(&[gr, ix.co(2), m0 + ix.co(0), ix.co(1)]));
        let a = if cg == 1 { a } else { cx.em.fijo(&a) };
        let y = cx.em.vago(dt, vec![cg, l], move |ix| x2.lee_co(&[nn, gr, ix.co(0), ix.co(1)]));
        let col = por(cx, &a.con_forma(vec![jun * kk, cg]), &y, dt)?.con_forma(vec![jun, kk, l]);
        let t = reparte(cx, &col, &v, &ent, &tam);
        let mut pp = vec![(0, 0)];
        pp.extend(&p);
        let cero = cx.em.vago(dt, vec![], move |_| k_de(dt, 0.0));
        let t = if pp.iter().all(|x| x.0 <= 0 && x.1 <= 0) {
            let c: Vec<_> = t.forma.iter().zip(&pp).map(|(&d, &(a, b))| (-a, 1, (d as i64 + a + b) as u64)).collect();
            super::forma::corta(cx, &t, &c)
        } else {
            rellena(cx, &t, &pp, "constant", &cero, None)?
        };
        Ok(match &b {
            Some(b) => {
                let (t, b) = (t.clone(), b.clone());
                cx.em.vago(dt, t.forma.to_vec(), move |ix| t.lee(ix) + b.lee_lin(canal + ix.co(0)))
            }
            None => t,
        })
    })?;
    let f = o.cx.em.cierra(h);
    let t = o.cx.em.tensor(dt, forma, f);
    uno(como(o.cx, &t, x0.dt))
}

fn col2im_op(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let (im, bl) = (o.enteros(1)?, o.enteros(2)?);
    let q = im.len();
    if bl.len() != q || t0.r() != 3 || im.iter().chain(&bl).any(|&x| x < 1) {
        return Err(o.falta("formas que no valen"));
    }
    let (im, bl): (Vec<u64>, Vec<u64>) = (im.iter().map(|&x| x as u64).collect(), bl.iter().map(|&x| x as u64).collect());
    let v = mueve(o, &im, &bl, false)?;
    let (kk, l) = (producto(&bl), producto(&v.sal));
    if t0.forma[1] % kk != 0 || t0.forma[2] != l {
        return Err(o.falta(format!("{:?} no son {l} bloques de {bl:?}", t0.forma)));
    }
    let (n, c) = (t0.forma[0], t0.forma[1] / kk);
    let t = ancho(o.cx, &t0).con_forma(vec![n * c, kk, l]);
    let tam: Vec<u64> = im.iter().zip(&v.p).map(|(&d, p)| d + p.0 + p.1).collect();
    let r = reparte(o.cx, &t, &v, &v.sal, &tam);
    let mut c2 = vec![(0, 1, n * c)];
    c2.extend(im.iter().zip(&v.p).map(|(&d, p)| (p.0 as i64, 1, d)));
    let mut f = vec![n, c];
    f.extend(&im);
    let r = super::forma::corta(o.cx, &r, &c2).con_forma(f);
    uno(como(o.cx, &r, t0.dt))
}

/// El valor de `lee(coordenadas)` entre los enteros de alrededor, por interpolación lineal en
/// cada dimensión. Fuera de los datos vale cero.
pub fn entre_vecinos(tam: &[u64], co: &[Ex], ty: Ty, lee: &dyn Fn(&[Ex]) -> Ex) -> Ex {
    let q = tam.len();
    let piso: Vec<Ex> = co.iter().map(|c| c.suelo()).collect();
    let mut s = k(ty, 0.0);
    for e in 0..1u64 << q {
        let mut p = k(ty, 1.0);
        let mut ok = super::expr::si();
        let mut a = Vec::new();
        for i in 0..q {
            let arriba = e >> i & 1 == 1;
            let f = co[i] - piso[i];
            p = p * if arriba { f } else { 1.0 - f };
            let j = piso[i].satura(Ty::I64);
            let j = if arriba { j + j.k(1.0) } else { j }.como(Ty::U64);
            let d = j.lt(u(tam[i]));
            ok = ok & d;
            a.push(d.si(j, u(0)));
        }
        s = s + ok.si(lee(&a) * p, k(ty, 0.0));
    }
    s
}

fn deformable(o: &mut Op) -> R<Vec<Val>> {
    let (x0, w0, of, b, ma) = (o.t(0)?, o.t(1)?, o.t(2)?, o.opt(3)?, o.opt(4)?);
    let v = ventana(o, &x0, &w0, false)?;
    let q = v.k.len();
    let (g, og) = (o.int("group", 1).max(0) as u64, o.int("offset_group", 1).max(0) as u64);
    let (n, c, mm) = (x0.forma[0], x0.forma[1], w0.forma[0]);
    let (kk, l) = (producto(&v.k), producto(&v.sal));
    if g == 0 || og == 0 || c % g != 0 || mm % g != 0 || c % og != 0 || w0.forma[1] != c / g || of.n() != n * og * kk * q as u64 * l || ma.as_ref().is_some_and(|m| m.n() != n * og * kk * l) {
        return Err(o.falta("las formas no van juntas"));
    }
    let tam = x0.forma[2..].to_vec();
    if producto(&tam) == 0 {
        return Err(o.falta("no hay datos"));
    }
    let (x, w, of) = (ancho(o.cx, &x0), ancho(o.cx, &w0), ancho(o.cx, &of));
    let (x, of) = (o.cx.em.fijo(&x), o.cx.em.fijo(&of).con_forma(vec![n, og, kk, q as u64, l]));
    let ma = ma.map(|m| ancho(o.cx, &m).con_forma(vec![n, og, kk, l]));
    let (dt, ty) = (x.dt, x.ty());
    let v2 = v.clone();
    let im = o.cx.em.vago(dt, vec![n, c, kk, l], move |ix| {
        let (nn, ch, t, p) = (ix.co(0), ix.co(1), ix.co(2), ix.co(3));
        let gr = ch / u(c / og);
        let (it, ip) = (Ix::de_lin(&Rc::new(v2.k.clone()), t), Ix::de_lin(&Rc::new(v2.sal.clone()), p));
        let co: Vec<Ex> = (0..q)
            .map(|i| {
                let e = lin([(ip.co(i), v2.s[i] as i64), (it.co(i), v2.d[i] as i64)], 0).como(ty);
                e - e.k(v2.p[i].0 as f64) + of.lee_co(&[nn, gr, t, u(i as u64), p])
            })
            .collect();
        let y = entre_vecinos(&tam, &co, ty, &|a| {
            let mut z = vec![nn, ch];
            z.extend(a);
            x.lee_co(&z)
        });
        ma.as_ref().map_or(y, |m| y * m.lee_co(&[nn, gr, t, p]))
    });
    let im = o.cx.em.fijo(&im).con_forma(vec![n, g, c / g * kk, l]);
    let r = por(o.cx, &w.con_forma(vec![g, mm / g, c / g * kk]), &im, dt)?;
    let r = match b {
        Some(b) => {
            let b = ancho(o.cx, &b).con_forma(vec![g, mm / g, 1]);
            mapa(o, dt, &[&r, &b], |v| v[0] + v[1])?
        }
        None => r,
    };
    let mut f = vec![n, mm];
    f.extend(&v.sal);
    let plano = r.plano;
    let mut r = como(o.cx, &r.con_forma(f), x0.dt);
    r.plano = plano;
    uno(r)
}

fn causal(o: &mut Op) -> R<Vec<Val>> {
    let (x, w, b, pas) = (o.t(0)?, o.t(1)?, o.opt(2)?, o.opt(3)?);
    if x.r() != 3 || w.r() != 3 || w.forma[1] != 1 || w.forma[0] != x.forma[1] || w.forma[2] == 0 {
        return Err(o.falta("formas que no valen"));
    }
    let (n, c, l, kk) = (x.forma[0], x.forma[1], x.forma[2], w.forma[2]);
    let d = o.int("dilation", 1);
    if !(1..=1 << 40).contains(&d) {
        return Err(o.falta("`dilation` tiene que ser al menos 1"));
    }
    let d = d as u64;
    let h = (kk - 1) * d;
    let dt = x.dt;
    elementos(&[n, c, h + l])?;
    let pas = match pas {
        Some(p) if *p.forma == [n, c, h] => p,
        Some(p) => return Err(o.falta(format!("el estado tiene forma {:?} y hacía falta [{n}, {c}, {h}]", p.forma))),
        None => o.cx.em.vago(dt, vec![n, c, h], move |_| k_de(dt, 0.0)),
    };
    let p = if h == 0 { x.clone() } else { junta(o.cx, &[pas, x.clone()], 2, None)? };
    let p = o.cx.em.fijo(&p);
    let act = match o.texto("activation", "none").as_str() {
        "none" => false,
        "silu" | "swish" => true,
        s => return Err(o.falta(format!("la activación `{s}` no existe"))),
    };
    let v = Ventana { k: vec![kk], s: vec![1], d: vec![d], p: vec![(0, 0)], sal: vec![l] };
    // Entre la convolución y la activación no se redondea.
    let medio = if act && matches!(dt, Dt::F16 | Dt::Bf16) { Dt::F32 } else { dt };
    let r = if l == 0 { x.clone() } else { conv_ya(o, &p, &w, b.as_ref(), &v, c, medio, n, c, c)? };
    let r = if act { mapa(o, dt, &[&r], |v| v[0] * m::sigmoide(v[0]))? } else { r };
    let e = tajada(o.cx, &p, 2, l, h);
    Ok(vec![Val::T(r), Val::T(e)])
}

// ----- Agrupaciones -----------------------------------------------------------------------------

/// Reduce cada ventana de `xp`, ya rellenado.
fn agrupa(cx: &mut Cx, xp: &Tensor, v: &Ventana, op: Bin, ini: Ex) -> Tensor {
    let q = v.k.len();
    let kk = producto(&v.k);
    if q > 1 && kk > 12 {
        // Dimensión a dimensión: el trabajo va con la suma de los lados y no con su producto.
        let mut t = xp.clone();
        for i in (0..q).rev() {
            if v.k[i] == 1 && v.s[i] == 1 && t.forma[2 + i] == v.sal[i] {
                continue;
            }
            let uno_ = |x: &[u64], d: u64| (0..q).map(|j| if j == i { x[j] } else { d }).collect::<Vec<_>>();
            let sal = (0..q).map(|j| if j == i { v.sal[j] } else { t.forma[2 + j] }).collect();
            let v1 = Ventana { k: uno_(&v.k, 1), s: uno_(&v.s, 1), d: uno_(&v.d, 1), p: vec![], sal };
            let r = ventana_a_ventana(cx, &t, &v1, op, ini);
            t = if i > 0 { cx.em.fijo(&r) } else { r };
        }
        return t;
    }
    ventana_a_ventana(cx, xp, v, op, ini)
}

fn ventana_a_ventana(cx: &mut Cx, xp: &Tensor, v: &Ventana, op: Bin, ini: Ex) -> Tensor {
    let mut forma = xp.forma[..2].to_vec();
    forma.extend(&v.sal);
    let (x, v) = (xp.clone(), v.clone());
    let kk = producto(&v.k);
    cx.em.vago(xp.dt, forma, move |ix| {
        if kk <= SUELTOS {
            let mut s: Option<Ex> = None;
            for t in 0..kk {
                let mut a = vec![ix.co(0), ix.co(1)];
                a.extend(toma(&v, ix, 2, t));
                let y = x.lee_co(&a);
                s = Some(s.map_or(y, |s| s.bin(op, y)));
            }
            return s.unwrap();
        }
        fn baja(x: &Tensor, v: &Ventana, ix: &Ix, a: &[Ex], op: Bin, ini: Ex) -> Ex {
            let i = a.len() - 2;
            if i == v.k.len() {
                return x.lee_co(a);
            }
            fold(op, v.k[i], ini, |t| {
                let mut a = a.to_vec();
                a.push(lin([(ix.co(2 + i), v.s[i] as i64), (t, v.d[i] as i64)], 0));
                baja(x, v, ix, &a, op, ini)
            })
        }
        baja(&x, &v, ix, &[ix.co(0), ix.co(1)], op, ini)
    })
}

fn datos_pool(o: &Op) -> R<(Tensor, Ventana)> {
    let x = o.t(0)?;
    let n = o.ints("kernel_shape").ok_or_else(|| o.falta("falta `kernel_shape`"))?;
    if x.r() < 3 || n.len() != x.r() - 2 || n.iter().any(|&x| x < 1) {
        return Err(o.falta(format!("un núcleo {n:?} no vale para {:?}", x.forma)));
    }
    let n: Vec<u64> = n.iter().map(|&x| x as u64).collect();
    let v = mueve(o, &x.forma[2..], &n, o.int("ceil_mode", 0) != 0)?;
    elementos(&v.sal)?;
    Ok((x, v))
}

fn max_pool(o: &mut Op) -> R<Vec<Val>> {
    let (x, v) = datos_pool(o)?;
    let dt = x.dt;
    let ini = borde(x.ty(), true);
    let val = o.cx.em.vago(dt, vec![], move |_| ini);
    let xf = o.cx.em.fijo(&x);
    let xp = con_relleno(o.cx, &xf, &v, &val)?;
    let y = agrupa(o.cx, &xp, &v, Bin::Max, ini);
    if !o.usada(1) {
        return uno(y);
    }
    let y = o.cx.em.fijo(&y);
    let q = v.k.len();
    let columna = o.int("storage_order", 0) != 0;
    // El sitio del primero que vale lo mismo que el mayor, contando sin el relleno.
    let (y2, kk) = (y.clone(), producto(&v.k));
    let nk = Rc::new(v.k.clone());
    let i = o.cx.em.vago(Dt::I64, y.forma.to_vec(), move |ix| {
        let m = y2.lee(ix);
        let r = fold(Bin::Min, kk, borde(Ty::U64, false), |t| {
            let it = Ix::de_lin(&nk, t);
            let mut ok = super::expr::si();
            let mut co = vec![ix.co(0), ix.co(1)];
            for i in 0..q {
                let c = lin([(ix.co(2 + i), v.s[i] as i64), (it.co(i), v.d[i] as i64)], -(v.p[i].0 as i64));
                let d = c.lt(u(x.forma[2 + i]));
                ok = ok & d;
                co.push(d.si(c, u(0)));
            }
            let z = x.lee_co(&co);
            let sitio = if columna {
                // Con la primera dimensión espacial la más seguida.
                let mut p = 1;
                let mut l = vec![];
                for i in 0..q {
                    l.push((co[2 + i], p as i64));
                    p *= x.forma[2 + i];
                }
                l.push((co[1], p as i64));
                l.push((co[0], (p * x.forma[1]) as i64));
                lin(l, 0)
            } else {
                Ix::de_co(&x.forma, &co).lin()
            };
            (ok & z.igual(m)).si(sitio, borde(Ty::U64, false))
        });
        r.como(Ty::I64)
    });
    Ok(vec![Val::T(y), Val::T(i)])
}

fn suma_pool(o: &mut Op) -> R<Vec<Val>> {
    let media = o.quien() == "AveragePool";
    let (x0, v) = datos_pool(o)?;
    let x = ancho(o.cx, &x0);
    let (dt, ty) = (x.dt, x.ty());
    let p = o.int("p", 2);
    if !media && p < 1 {
        return Err(o.falta("`p` tiene que ser al menos 1"));
    }
    let x = if media {
        x
    } else {
        o.cx.em.vago(dt, x.forma.to_vec(), move |ix| potencia(x.lee(ix).abs(), p))
    };
    let x = o.cx.em.fijo(&x);
    let val = o.cx.em.vago(dt, vec![], move |_| k(ty, 0.0));
    let xp = con_relleno(o.cx, &x, &v, &val)?;
    let y = agrupa(o.cx, &xp, &v, Bin::Add, neutro(Bin::Add, ty));
    let forma = y.forma.to_vec();
    let f = if !media {
        o.cx.em.vago(x0.dt, forma, move |ix| raiz_p(y.lee(ix), p))
    } else {
        // Entre cuántos se divide depende de cada dimensión por separado.
        let con = o.int("count_include_pad", 0) != 0;
        let q = v.k.len();
        let mut fac = Vec::new();
        for i in 0..q {
            let n = x.forma[2 + i];
            let (lo, hi) = if con { (0, n + v.p[i].0 + v.p[i].1) } else { (v.p[i].0, v.p[i].0 + n) };
            let c: Vec<u64> = (0..v.sal[i]).map(|j| (0..v.k[i]).filter(|t| (lo..hi).contains(&(j * v.s[i] + t * v.d[i]))).count() as u64).collect();
            fac.push(o.cx.em.constante(Dt::F32, vec![c.len() as u64], c.iter().map(|&c| u64::from((c as f32).to_bits())).collect()));
        }
        o.cx.em.vago(x0.dt, forma, move |ix| {
            let mut d = k(ty, 1.0);
            for (i, f) in fac.iter().enumerate() {
                d = d * f.lee_lin(ix.co(2 + i)).como(ty);
            }
            y.lee(ix) / d
        })
    };
    uno(f)
}

fn potencia(x: Ex, p: i64) -> Ex {
    match p {
        1 => x,
        2 => x * x,
        3 => x * x * x,
        _ => m::pow(x, x.k(p as f64)),
    }
}

fn raiz_p(x: Ex, p: i64) -> Ex {
    match p {
        1 => x,
        2 => x.raiz(),
        _ => m::pow(x, x.k(1.0 / p as f64)),
    }
}

fn global(o: &mut Op) -> R<Vec<Val>> {
    let q = o.quien();
    let x0 = o.t(0)?;
    if x0.r() < 3 {
        return Err(o.falta("hacen falta al menos tres dimensiones"));
    }
    let x = ancho(o.cx, &x0);
    let e: Vec<usize> = (2..x.r()).collect();
    let n = producto(&x.forma[2..]) as f64;
    let p = o.int("p", 2);
    let cx = &mut *o.cx;
    let r = match q.as_str() {
        "GlobalMaxPool" => reduce(cx, &x, &e, x0.dt, Bin::Max, |x| x),
        "GlobalAveragePool" => {
            let s = reduce(cx, &x, &e, x.dt, Bin::Add, |x| x);
            cx.em.vago(x0.dt, s.forma.to_vec(), move |ix| {
                let y = s.lee(ix);
                y / y.k(n)
            })
        }
        _ => {
            let s = reduce(cx, &x, &e, x.dt, Bin::Add, move |x| potencia(x.abs(), p));
            cx.em.vago(x0.dt, s.forma.to_vec(), move |ix| raiz_p(s.lee(ix), p))
        }
    };
    uno(r)
}

fn max_unpool(o: &mut Op) -> R<Vec<Val>> {
    let (x, i) = (o.t(0)?, o.t(1)?);
    if x.forma != i.forma || x.r() < 3 {
        return Err(o.falta("los datos y los índices tienen que tener la misma forma"));
    }
    let q = x.r() - 2;
    let n = lista(o, "kernel_shape", q, 0, 1)?;
    let (s, p) = (lista(o, "strides", q, 1, 1)?, lista(o, "pads", 2 * q, 0, 0)?);
    let mut ind = x.forma[..2].to_vec();
    for j in 0..q {
        let t = ((x.forma[2 + j].max(1) - 1) * s[j] + n[j]).checked_sub(p[j] + p[j + q]).ok_or_else(|| o.falta("la salida se queda sin tamaño"))?;
        ind.push(t);
    }
    let forma = match o.opt_enteros(2)? {
        Some(f) if f.len() == x.r() && f.iter().all(|&d| d >= 0) => f.iter().map(|&d| d as u64).collect(),
        Some(f) => return Err(o.falta(format!("`output_shape` = {f:?} no vale"))),
        None => ind,
    };
    elementos(&forma)?;
    let dt = x.dt;
    let base = o.cx.em.vago(dt, forma, move |_| k_de(dt, 0.0));
    let sitio = o.cx.em.vago(Dt::U64, i.forma.to_vec(), move |ix| i.lee(ix).como(Ty::U64));
    super::forma::dispersa(o, &base, &sitio, &x, "none")
}
