//! Productos de matrices, con lotes, enteros y `Einsum`, y determinantes.

use super::elem::mapa;
use super::emite::{Fuente, Ix, Tensor, producto, ty_cuenta, ty_guarda};
use super::expr::{Bin, Ex, Ty, fold, k, lin, mira_trozo, u};
use super::forma::traspone;
use super::modelo::Dt;
use super::reduce::reduce;
use super::{Cx, Hace, Op, R, Val, difunde, uno};

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "MatMul" => |o| {
            let (a, b) = (o.t(0)?, o.t(1)?);
            uno(matmul(o.cx, &a, &b).map_err(|e| o.falta(e))?)
        },
        "Gemm" => gemm,
        "MatMulInteger" => matmul_entero,
        "QLinearMatMul" => matmul_q,
        "GroupedMatMul" => agrupado,
        "Einsum" => einsum,
        "Det" => det,
        _ => return None,
    })
}

/// En memoria, o como una vista con pasos fijos: lo que el compilador sabe empaquetar.
pub fn util(cx: &mut Cx, t: &Tensor) -> Tensor {
    if cx.em.es_afin(t) { t.clone() } else { cx.em.fijo(t) }
}

/// Lee una matriz de `t` (`[lotes…, i, j]`) para el lote `ix`, repitiendo donde mida 1. `nl` son
/// los ejes de lote de `ix`.
fn lee_lote(t: &Tensor, ix: &Ix, nl: usize, i: Ex, j: Ex) -> Ex {
    let l = t.r() - 2;
    let mut tr = Vec::new();
    let mut a = 0;
    while a < l {
        if t.forma[a] == 1 {
            tr.push((a, a + 1, u(0)));
            a += 1;
            continue;
        }
        let b = (a..l).find(|&k| t.forma[k] == 1).unwrap_or(l);
        tr.push((a, b, ix.tramo(a + nl - l, b + nl - l)));
        a = b;
    }
    tr.push((l, l + 1, i));
    tr.push((l + 1, l + 2, j));
    t.lee(&Ix::de_tramos(&t.forma, tr))
}

/// `a × b` con lotes, sumando en el tipo de `dt`.
pub fn por(cx: &mut Cx, a: &Tensor, b: &Tensor, dt: Dt) -> R<Tensor> {
    let (ra, rb) = (a.r(), b.r());
    let kk = a.forma[ra - 1];
    if b.forma[rb - 2] != kk {
        return Err(format!("no se pueden multiplicar {:?} y {:?}", a.forma, b.forma));
    }
    // Contra una sola matriz, todos los lotes de `a` son filas del mismo producto.
    if ra > 2 && b.n() == kk * b.forma[rb - 1] && a.n() > 0 && b.n() > 0 {
        let mut forma = difunde(&[&a.forma[..ra - 2], &b.forma[..rb - 2]])?;
        forma.extend([a.forma[ra - 2], b.forma[rb - 1]]);
        let a = a.con_forma(vec![a.n() / kk, kk]);
        return Ok(por(cx, &a, &b.con_forma(vec![kk, b.forma[rb - 1]]), dt)?.con_forma(forma));
    }
    let mut forma = difunde(&[&a.forma[..ra - 2], &b.forma[..rb - 2]])?;
    let nl = forma.len();
    forma.extend([a.forma[ra - 2], b.forma[rb - 1]]);
    super::modelo::elementos(&forma)?;
    let (a, b) = (util(cx, a), util(cx, b));
    let ty = ty_cuenta(dt);
    if !(a.es_cte() && b.es_cte()) && ty.flotante() && ty_guarda(dt) == ty && kk > 0 && producto(&forma) > 0 {
        let col = forma[nl + 1];
        if forma[nl] == 1 && col >= 8 && cx.em.afin(&b).is_some_and(|b| b.2[rb - 1] == 1) {
            return Ok(fila(cx, &a, &b, dt, &forma));
        }
        if forma[nl] > 1
            && let Some(b) = en_paneles(cx, &b, dt)?
        {
            let mut r = cx.em.vago(dt, forma, move |ix| {
                let (i, j) = (ix.co(nl), ix.co(nl + 1));
                let en = lin([(j / u(PANEL), kk as i64 * PANEL as i64), (j % u(PANEL), 1)], 0);
                fold(Bin::Add, kk, k(ty, 0.0), |q| lee_lote(&a, ix, nl, i, q).como(ty) * b.lee_lin(lin([(en, 1), (q, PANEL as i64)], 0)))
            });
            r.plano = true;
            return Ok(r);
        }
    }
    let mut r = cx.em.vago(dt, forma, move |ix| {
        let (i, j) = (ix.co(nl), ix.co(nl + 1));
        fold(Bin::Add, kk, k(ty, 0.0), |q| lee_lote(&a, ix, nl, i, q).como(ty) * lee_lote(&b, ix, nl, q, j).como(ty))
    });
    let lotes = producto(&r.forma[..nl]);
    if cx.em.sem == "ieee754" && ty.flotante() && lotes > 1 && r.n() > 0 {
        // Con las sumas en orden, cada lote en su bucle: así se reconoce el producto por filas.
        r.filas = std::rc::Rc::new(vec![lotes, r.n() / lotes]);
    } else {
        r.plano = true;
    }
    Ok(r)
}

/// Columnas de cada panel de la segunda matriz.
const PANEL: u64 = 16;

/// Los pesos `[k, n]` ya como los lee el producto por bloques: `[n/16, k, 16]`. Sin esto se
/// colocan otra vez en cada llamada, y con pocas filas eso cuesta más que el producto.
fn en_paneles(cx: &mut Cx, b: &Tensor, dt: Dt) -> R<Option<Tensor>> {
    let (kk, n) = (b.forma[b.r() - 2], b.forma[b.r() - 1]);
    if b.dt != Dt::F32 || dt != Dt::F32 || n % PANEL != 0 || n == PANEL || b.n() != kk * n {
        return Ok(None);
    }
    let Some((z, base, paso)) = cx.em.afin(b) else { return Ok(None) };
    let Some(v) = mira_trozo(z).cte else { return Ok(None) };
    let (pq, pj) = (paso[b.r() - 2], paso[b.r() - 1]);
    let lee = |q: u64, j: u64| v[(base + q as i64 * pq + j as i64 * pj) as usize];
    let p = (0..n / PANEL).flat_map(|j| (0..kk).flat_map(move |q| (0..PANEL).map(move |i| (q, j * PANEL + i)))).map(|(q, j)| lee(q, j)).collect();
    let t = cx.em.constante(Dt::F32, vec![n / PANEL, kk, PANEL], p);
    let de = cx.nombres.get(&z).map_or("un producto".to_string(), Clone::clone);
    let trozo = if b.n() == v.len() as u64 { "" } else { "parte del " };
    cx.nombres.insert(t.trozo().unwrap(), format!("{trozo}{de}, en paneles de {PANEL} columnas: [{}, {kk}, {PANEL}]", n / PANEL));
    Ok(Some(t))
}

/// Una sola fila por una matriz con las columnas seguidas: se suman filas de la matriz, de ocho en
/// ocho, en el mismo orden que con un producto escalar por columna.
fn fila(cx: &mut Cx, a: &Tensor, b: &Tensor, dt: Dt, forma: &[u64]) -> Tensor {
    const FILAS: u64 = 8;
    let nl = forma.len() - 2;
    let (kk, n) = (b.forma[b.r() - 2], forma[nl + 1]);
    let lotes = producto(&forma[..nl]);
    // Un trozo de la salida que quepa en la L1, y que además se pueda dar a otro hilo.
    let w = if n <= 2048 { n } else { (256..=2048).rev().find(|w| n % w == 0).unwrap_or(n) };
    let ty = ty_cuenta(dt);
    let junto = cx.em.sem != "ieee754";
    let h = cx.em.hueco(ty_guarda(dt), lotes * n, None);
    let f = std::rc::Rc::new(forma.to_vec());
    let (mut hs, ()) = cx.em.guion(vec![h], |g, m| {
        g.por_filas(m[0], lotes * n / w, |g, t, y| {
            let (l, c) = (t / u(n / w), t % u(n / w));
            let suma = |g: &mut super::guion::Guion, q: Ex, cuantas: u64| {
                let ix = Ix::de_tramos(&f, vec![(0, nl, l), (nl, nl + 1, u(0)), (nl + 1, nl + 2, u(0))]);
                let xs: Vec<Ex> = (0..cuantas).map(|d| g.sea(lee_lote(a, &ix, nl, u(0), q + u(d)).como(ty))).collect();
                g.veces(u(w), &[], |g, j, _| {
                    let mut s = g.lee(y, j);
                    for (d, &x) in xs.iter().enumerate() {
                        let v = lee_lote(b, &ix, nl, q + u(d as u64), lin([(c, w as i64), (j, 1)], 0)).como(ty);
                        s = if junto { x.fma(v, s) } else { s + x * v };
                    }
                    g.pon(y, j, s);
                    vec![]
                });
            };
            g.veces(u(w), &[], |g, j, _| {
                g.pon(y, j, k(ty, 0.0));
                vec![]
            });
            if kk / FILAS > 0 {
                g.veces(u(kk / FILAS), &[], |g, q, _| {
                    suma(g, q * u(FILAS), FILAS);
                    vec![]
                });
            }
            if kk % FILAS > 0 {
                suma(g, u(kk / FILAS * FILAS), kk % FILAS);
            }
        });
    });
    let r = cx.em.cierra(hs.pop().unwrap());
    cx.em.tensor(dt, forma.to_vec(), r)
}

pub fn matmul(cx: &mut Cx, a: &Tensor, b: &Tensor) -> R<Tensor> {
    if a.r() == 0 || b.r() == 0 {
        return Err("un número suelto no es una matriz".into());
    }
    if a.dt != b.dt {
        return Err(format!("los tipos son distintos: {} y {}", a.dt.nombre(), b.dt.nombre()));
    }
    let x = if a.r() == 1 { a.con_forma(vec![1, a.n()]) } else { a.clone() };
    let y = if b.r() == 1 { b.con_forma(vec![b.n(), 1]) } else { b.clone() };
    let r = por(cx, &x, &y, a.dt)?;
    Ok(sin_unos(r, a.r() == 1, b.r() == 1))
}

/// Quita las dimensiones que se pusieron a los vectores.
fn sin_unos(r: Tensor, fila: bool, col: bool) -> Tensor {
    let mut f = r.forma.to_vec();
    let n = f.len();
    if col {
        f.remove(n - 1);
    }
    if fila {
        f.remove(n - 2);
    }
    r.con_forma(f)
}

fn gira(cx: &Cx, t: &Tensor, si: bool) -> Tensor {
    let n = t.r();
    let mut p: Vec<usize> = (0..n).collect();
    if si {
        p.swap(n - 1, n - 2);
    }
    traspone(cx, t, &p)
}

fn gemm(o: &mut Op) -> R<Vec<Val>> {
    let (a, b, c) = (o.t(0)?, o.t(1)?, o.opt(2)?);
    let (al, be) = (o.real("alpha", 1.0), o.real("beta", 1.0));
    if a.r() == 0 || b.r() != 2 || a.dt != b.dt || c.as_ref().is_some_and(|c| c.dt != a.dt) {
        return Err(o.falta("hace falta una matriz, y los tipos iguales"));
    }
    let (ta, tb) = (o.int("transA", 0) != 0 && a.r() > 1, o.int("transB", 0) != 0);
    let (a2, b2) = (gira(o.cx, &a, ta), gira(o.cx, &b, tb));
    // Todas las filas de `A` van contra la misma matriz: es un solo producto.
    let col = *a2.forma.last().unwrap();
    let a2 = if ta && a.r() > 2 { a2 } else { a2.con_forma(vec![a2.n() / col.max(1), col]) };
    let mut fy = gira(o.cx, &a, ta).forma[..a.r() - 1].to_vec();
    fy.push(b2.forma[1]);
    if col == 0 {
        let (d, t) = (a.dt, a.ty());
        let z = o.cx.em.vago(d, fy.clone(), move |_| k(t, 0.0));
        return match &c {
            Some(c) => uno(mapa(o, d, &[&z, c], move |v| v[1] * be)?),
            None => uno(z),
        };
    }
    let p = por(o.cx, &a2, &b2, a.dt).map_err(|e| o.falta(e))?.con_forma(fy);
    // Con enteros, los factores decimales no tienen sentido salvo que sean enteros.
    let esc = |x: Ex, q: f64| if q == 1.0 { x } else if x.ty().flotante() || q.fract() == 0.0 { x * q } else { (x.como(Ty::F64) * q).satura(x.ty()) };
    let forma = p.forma.clone();
    let r = match &c {
        Some(c) => mapa(o, a.dt, &[&p, c], move |v| esc(v[0], al) + esc(v[1], be))?,
        None if al == 1.0 => p,
        None => mapa(o, a.dt, &[&p], move |v| esc(v[0], al))?,
    };
    if r.forma != forma {
        return Err(o.falta("la suma no cabe en el resultado"));
    }
    uno(r)
}

/// El cero de una cuantización, o nada si no hace falta restarlo. `por_fila`: uno por fila de la
/// matriz; si no, uno por columna.
fn cero(t: Option<&Tensor>, por_fila: bool) -> Option<Tensor> {
    let t = t?;
    if t.enteros().is_some_and(|v| v.iter().all(|&x| x == 0)) {
        return None;
    }
    Some(if t.r() == 1 && t.n() > 1 && por_fila { t.con_forma(vec![t.n(), 1]) } else { t.clone() })
}

/// El tensor en `i8`, que es lo que multiplican SME, `sdot` y compañía, y su cero en `i32`: a los
/// `u8` se les resta 128, que da lo mismo si también se le resta al cero.
pub fn en_i8(cx: &mut Cx, t: &Tensor, cero: Option<&Tensor>) -> R<(Tensor, Option<Tensor>)> {
    let sin = t.dt == Dt::U8;
    let c = cero.cloned().unwrap_or_else(|| cx.em.constante(t.dt, vec![], vec![0]));
    let z = {
        let d = c.clone();
        let z = cx.em.vago(Dt::I32, c.forma.to_vec(), move |ix| d.lee(ix).como(Ty::I32) - k(Ty::I32, if sin { 128.0 } else { 0.0 }));
        if c.es_cte() || cero.is_none() { cx.em.resuelve(&z)? } else { z }
    };
    let z = if z.enteros().is_some_and(|v| v.iter().all(|&x| x == 0)) { None } else { Some(z) };
    if !sin {
        return Ok((t.clone(), z));
    }
    let s = t.clone();
    let r = cx.em.vago(Dt::I8, t.forma.to_vec(), move |ix| s.lee(ix).bin(Bin::Xor, k(Ty::U8, 128.0)).como(Ty::I8));
    let r = if t.es_cte() && t.n() <= 1 << 24 { cx.em.resuelve(&r)? } else { r };
    Ok((cx.em.fijo(&r), z))
}

/// `(a − za) × (b − zb)` en `i32`. El producto se hace con los bytes tal cual y los ceros se
/// corrigen después con las sumas de filas y columnas.
pub fn por_enteros(o: &mut Op, a: &Tensor, za: Option<&Tensor>, b: &Tensor, zb: Option<&Tensor>) -> R<Tensor> {
    let x = if a.r() == 1 { a.con_forma(vec![1, a.n()]) } else { a.clone() };
    let y = if b.r() == 1 { b.con_forma(vec![b.n(), 1]) } else { b.clone() };
    let kk = *x.forma.last().unwrap();
    let (x, za) = en_i8(o.cx, &x, za).map_err(|e| o.falta(e))?;
    let (y, zb) = en_i8(o.cx, &y, zb).map_err(|e| o.falta(e))?;
    let p = por(o.cx, &x, &y, Dt::I32).map_err(|e| o.falta(e))?;
    let (za, zb) = (cero(za.as_ref(), true), cero(zb.as_ref(), false));
    let suma = |cx: &mut Cx, t: &Tensor, e: usize| {
        let s = reduce(cx, t, &[e], Dt::I32, Bin::Add, |x| x.como(Ty::I32));
        // Con los pesos conocidos se suman al importar.
        match cx.em.prueba(&s) {
            Ok(Some(s)) => s,
            _ => cx.em.fijo(&s),
        }
    };
    let mut r = p;
    if let Some(za) = &za {
        let s = suma(o.cx, &y, y.r() - 2);
        r = mapa(o, Dt::I32, &[&r, za, &s], |v| v[0] - v[1].como(Ty::I32) * v[2])?;
    }
    if let Some(zb) = &zb {
        let s = suma(o.cx, &x, x.r() - 1);
        r = mapa(o, Dt::I32, &[&r, zb, &s], |v| v[0] - v[1].como(Ty::I32) * v[2])?;
        if let Some(za) = &za {
            r = mapa(o, Dt::I32, &[&r, za, zb], move |v| v[0] + v[1].como(Ty::I32) * v[2].como(Ty::I32) * k(Ty::I32, kk as f64))?;
        }
    }
    Ok(sin_unos(r, a.r() == 1, b.r() == 1))
}

fn matmul_entero(o: &mut Op) -> R<Vec<Val>> {
    let (a, b, za, zb) = (o.t(0)?, o.t(1)?, o.opt(2)?, o.opt(3)?);
    uno(por_enteros(o, &a, za.as_ref(), &b, zb.as_ref())?)
}

fn matmul_q(o: &mut Op) -> R<Vec<Val>> {
    let t = (0..8).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let p = por_enteros(o, &t[0], Some(&t[2]), &t[3], Some(&t[5]))?;
    let sa = if t[1].r() == 1 && t[1].n() > 1 { t[1].con_forma(vec![t[1].n(), 1]) } else { t[1].clone() };
    let zy = t[7].clone();
    uno(recuantiza(o, &p, &sa, &t[4], &t[6], &zy)?)
}

/// De `i32` a bytes: `x · sa · sb / sy + zy`, al par más cercano.
pub fn recuantiza(o: &mut Op, p: &Tensor, sa: &Tensor, sb: &Tensor, sy: &Tensor, zy: &Tensor) -> R<Tensor> {
    let (sa, sb, sy) = (super::reduce::ancho(o.cx, sa), super::reduce::ancho(o.cx, sb), super::reduce::ancho(o.cx, sy));
    // La escala junta se calcula una vez; con constantes, al importar.
    let mut e = mapa(o, Dt::F64, &[&sa, &sb, &sy], |v| v[0].como(Ty::F64) * v[1].como(Ty::F64) / v[2].como(Ty::F64))?;
    if [&sa, &sb, &sy].iter().all(|t| t.es_cte()) {
        e = o.cx.em.resuelve(&e)?;
    }
    let a = o.cx.em.vago(Dt::F32, e.forma.to_vec(), move |ix| e.lee(ix).como(Ty::F32));
    let a = if a.n() == 0 || !(sa.es_cte() && sb.es_cte() && sy.es_cte()) { a } else { o.cx.em.resuelve(&a)? };
    let ty = zy.ty();
    mapa(o, zy.dt, &[p, &a, zy], move |v| {
        let r = super::mates::redondea_par(v[0].como(Ty::F32) * v[1]);
        (r + v[2].como(Ty::F32)).satura(ty)
    })
}

fn agrupado(o: &mut Op) -> R<Vec<Val>> {
    let (x, w, g, b) = (o.t(0)?, o.t(1)?, o.t(2)?, o.opt(3)?);
    if x.r() != 2 || w.r() != 3 || g.r() != 2 || g.forma[0] != x.forma[0] {
        return Err(o.falta("formas que no valen"));
    }
    let w = if o.int("transB", 0) != 0 { traspone(o.cx, &w, &[0, 2, 1]) } else { w };
    let (kk, n) = (w.forma[1], w.forma[2]);
    if x.forma[1] != kk || b.as_ref().is_some_and(|b| *b.forma != [w.forma[0], n]) {
        return Err(o.falta(format!("{:?} no vale para {:?}", x.forma, w.forma)));
    }
    let (dt, ty) = (x.dt, x.ty());
    let (x, w) = (util(o.cx, &x), util(o.cx, &w));
    let f = vec![g.forma[0], g.forma[1], n];
    uno(o.cx.em.vago(dt, f, move |ix| {
        let (i, j) = (ix.co(0), ix.co(2));
        let e = g.lee(&Ix::de_lin(&g.forma, ix.tramo(0, 2))).como(Ty::U64);
        let s = fold(Bin::Add, kk, k(ty, 0.0), |q| x.lee_co(&[i, q]) * w.lee_co(&[e, q, j]));
        b.as_ref().map_or(s, |b| s + b.lee_co(&[e, j]))
    }))
}

// ----- Einsum -----------------------------------------------------------------------------------

fn einsum(o: &mut Op) -> R<Vec<Val>> {
    let ec: String = o.texto("equation", "").chars().filter(|c| !c.is_whitespace()).collect();
    let ts = (0..o.ent.len()).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let mal = |o: &Op, q: &str| o.falta(format!("la ecuación `{ec}` {q}"));
    let (izq, der) = match ec.split_once("->") {
        Some((a, b)) => (a, Some(b)),
        None => (ec.as_str(), None),
    };
    let term: Vec<&str> = izq.split(',').collect();
    if term.len() != ts.len() || ts.is_empty() {
        return Err(mal(o, "no tiene un término por entrada"));
    }
    // Los puntos se cambian por letras de fuera del abecedario, alineadas por la derecha.
    let mut puntos = 0;
    for (t, x) in term.iter().zip(&ts) {
        let l = t.replace("...", "");
        if !l.chars().all(|c| c.is_ascii_alphabetic()) || t.matches("...").count() > 1 || l.len() > x.r() || (!t.contains("...") && l.len() != x.r()) {
            return Err(mal(o, &format!("no vale para una entrada de forma {:?}", x.forma)));
        }
        if t.contains("...") {
            puntos = puntos.max(x.r() - l.len());
        }
    }
    let letra = |i: usize| char::from_u32(0x100 + i as u32).unwrap();
    let abre = |t: &str, n: usize| t.replace("...", &(puntos - n..puntos).map(letra).collect::<String>());
    let mut ops: Vec<(Vec<char>, Tensor)> = Vec::new();
    for (t, x) in term.iter().zip(&ts) {
        let n = if t.contains("...") { x.r() + 3 - t.len() } else { 0 };
        ops.push(diagonal(o.cx, abre(t, n).chars().collect(), x));
    }
    let mut todas: Vec<char> = ops.iter().flat_map(|x| x.0.clone()).collect();
    let fin: Vec<char> = match der {
        Some(d) => {
            if d.replace("...", "").chars().any(|c| !c.is_ascii_alphabetic()) {
                return Err(mal(o, "tiene un resultado que no se entiende"));
            }
            abre(d, puntos).chars().collect()
        }
        None => {
            // Los puntos, y las letras que salen una sola vez en toda la ecuación.
            let mut v: Vec<char> = (0..puntos).map(letra).collect();
            let mut l: Vec<char> = izq.chars().filter(|c| c.is_ascii_alphabetic() && izq.matches(*c).count() == 1).collect();
            l.sort_unstable();
            v.extend(l);
            v
        }
    };
    todas.sort_unstable();
    todas.dedup();
    let mut unicas = fin.clone();
    unicas.sort_unstable();
    unicas.dedup();
    if unicas.len() != fin.len() || fin.iter().any(|c| !todas.contains(c) && *c < '\u{100}') {
        return Err(mal(o, "repite letras en el resultado, o usa una que no está"));
    }
    let mut tam = std::collections::BTreeMap::new();
    for (l, t) in &ops {
        for (&c, &d) in l.iter().zip(t.forma.iter()) {
            let e = tam.entry(c).or_insert(d);
            if *e == 1 {
                *e = d;
            } else if d != 1 && d != *e {
                return Err(mal(o, "usa la misma letra para tamaños distintos"));
            }
        }
    }
    let mut ops: std::collections::VecDeque<_> = ops.into();
    while ops.len() > 1 {
        let (a, b) = (ops.pop_front().unwrap(), ops.pop_front().unwrap());
        // Lo que aún hace falta después de juntar estos dos.
        let hace = |c: &char| fin.contains(c) || ops.iter().any(|x| x.0.contains(c));
        let r = junta_dos(o, a, b, &hace, &tam)?;
        ops.push_front(r);
    }
    let (l, t) = ops.pop_front().unwrap();
    let (l, t) = suma_sobrantes(o.cx, l, &t, &|c| fin.contains(c));
    // Letras de los puntos que no trae nadie: miden 1.
    let mut l2 = l.clone();
    let mut f = t.forma.to_vec();
    for &c in &fin {
        if !l2.contains(&c) {
            l2.push(c);
            f.push(1);
        }
    }
    let t = t.con_forma(f);
    let p: Vec<usize> = fin.iter().map(|c| l2.iter().position(|x| x == c).unwrap()).collect();
    let t = if p.iter().enumerate().all(|(i, &p)| i == p) {
        t
    } else {
        let f = o.cx.em.fijo(&t);
        traspone(o.cx, &f, &p)
    };
    uno(super::forma::expande(o.cx, &t, fin.iter().map(|c| tam[c]).collect()))
}

/// Una letra repetida en un término es la diagonal.
fn diagonal(cx: &Cx, l: Vec<char>, t: &Tensor) -> (Vec<char>, Tensor) {
    let mut u_: Vec<char> = Vec::new();
    for &c in &l {
        if !u_.contains(&c) {
            u_.push(c);
        }
    }
    if u_.len() == l.len() {
        return (l, t.clone());
    }
    let forma = u_.iter().map(|c| l.iter().zip(t.forma.iter()).filter(|x| x.0 == c).map(|x| *x.1).min().unwrap()).collect();
    let (s, u2) = (t.clone(), u_.clone());
    (u_, cx.em.vago(t.dt, forma, move |ix| s.lee_co(&l.iter().map(|c| ix.co(u2.iter().position(|x| x == c).unwrap())).collect::<Vec<_>>())))
}

fn suma_sobrantes(cx: &mut Cx, l: Vec<char>, t: &Tensor, hace: &dyn Fn(&char) -> bool) -> (Vec<char>, Tensor) {
    let e: Vec<usize> = (0..l.len()).filter(|&i| !hace(&l[i])).collect();
    if e.is_empty() {
        return (l, t.clone());
    }
    let r = reduce(cx, t, &e, t.dt, Bin::Add, |x| x);
    let r = cx.em.fijo(&r);
    let f = (0..l.len()).filter(|i| !e.contains(i)).map(|i| t.forma[i]).collect();
    (l.iter().enumerate().filter(|(i, _)| !e.contains(i)).map(|x| *x.1).collect(), r.con_forma(f))
}

fn junta_dos(o: &mut Op, a: (Vec<char>, Tensor), b: (Vec<char>, Tensor), hace: &dyn Fn(&char) -> bool, tam: &std::collections::BTreeMap<char, u64>) -> R<(Vec<char>, Tensor)> {
    let cx = &mut *o.cx;
    let (la, ta) = suma_sobrantes(cx, a.0.clone(), &a.1, &|c| hace(c) || b.0.contains(c));
    let (lb, tb) = suma_sobrantes(cx, b.0.clone(), &b.1, &|c| hace(c) || la.contains(c));
    // Las que se suman tienen que estar enteras en los dos; si una mide 1, se repite.
    let mitad = |cx: &Cx, l: &[char], t: &Tensor| super::forma::expande(cx, t, l.iter().zip(t.forma.iter()).map(|(c, &d)| if hace(c) { d } else { tam[c] }).collect());
    let (ta, tb) = (mitad(cx, &la, &ta), mitad(cx, &lb, &tb));
    let lote: Vec<char> = la.iter().copied().filter(|c| lb.contains(c) && hace(c)).collect();
    let sm: Vec<char> = la.iter().copied().filter(|c| lb.contains(c) && !hace(c)).collect();
    let fa: Vec<char> = la.iter().copied().filter(|c| !lb.contains(c)).collect();
    let fb: Vec<char> = lb.iter().copied().filter(|c| !la.contains(c)).collect();
    // `[lotes…, filas, sumas] × [lotes…, sumas, columnas]`.
    let pone = |cx: &mut Cx, l: &[char], t: &Tensor, x: &[char], y: &[char]| {
        let orden: Vec<usize> = lote.iter().chain(x).chain(y).map(|c| l.iter().position(|z| z == c).unwrap()).collect();
        let g = traspone(cx, t, &orden);
        let d = |v: &[char]| v.iter().map(|c| t.forma[l.iter().position(|z| z == c).unwrap()]).product::<u64>();
        let mut f: Vec<u64> = lote.iter().map(|c| t.forma[l.iter().position(|z| z == c).unwrap()]).collect();
        f.extend([d(x), d(y)]);
        g.con_forma(f)
    };
    let (ma, mb) = (pone(cx, &la, &ta, &fa, &sm), pone(cx, &lb, &tb, &sm, &fb));
    let p = por(cx, &ma, &mb, ta.dt).map_err(|e| o.falta(e))?;
    let l: Vec<char> = lote.iter().chain(&fa).chain(&fb).copied().collect();
    let mut f = p.forma[..lote.len()].to_vec();
    f.extend(fa.iter().map(|c| ta.forma[la.iter().position(|z| z == c).unwrap()]));
    f.extend(fb.iter().map(|c| tb.forma[lb.iter().position(|z| z == c).unwrap()]));
    let p = o.cx.em.fijo(&p);
    Ok((l, p.con_forma(f)))
}

// ----- Determinante -----------------------------------------------------------------------------

fn det(o: &mut Op) -> R<Vec<Val>> {
    let t0 = o.t(0)?;
    let r = t0.r();
    if r < 2 || t0.forma[r - 1] != t0.forma[r - 2] {
        return Err(o.falta("hacen falta matrices cuadradas"));
    }
    let t = super::reduce::ancho(o.cx, &t0);
    let (n, forma) = (t.forma[r - 1], t.forma[..r - 2].to_vec());
    let lotes = producto(&forma);
    let ty = t.ty();
    if n == 0 {
        return uno(o.cx.em.vago(t0.dt, forma, move |_| k(ty, 1.0)));
    }
    let em = &mut o.cx.em;
    let hs = vec![em.hueco(ty, lotes, None), em.hueco(ty, n * n, None)];
    let t = t.con_forma(vec![lotes, n * n]);
    // Eliminación con el mayor de cada columna como pivote.
    let (hs, ()) = em.guion(hs, |g, m| {
        g.veces(u(lotes), &[], |g, b, _| {
            g.veces(u(n * n), &[], |g, i, _| {
                g.pon(m[1], i, t.lee_co(&[b, i]));
                vec![]
            });
            let en = |i: Ex, j: Ex| super::expr::lin([(i, n as i64), (j, 1)], 0);
            let d = g.veces(u(n), &[k(ty, 1.0)], |g, c, e| {
                let p = g.veces(u(n) - c, &[c, k(ty, -1.0)], |g, i, e| {
                    let i = i + c;
                    let x = g.lee(m[1], en(i, c)).abs();
                    let mejor = x.gt(e[1]);
                    vec![mejor.si(i, e[0]), mejor.si(x, e[1])]
                })[0];
                let piv = g.lee(m[1], en(p, c));
                g.si(
                    p.distinto(c),
                    |g| {
                        g.veces(u(n), &[], |g, j, _| {
                            let (x, y) = (g.lee(m[1], en(p, j)), g.lee(m[1], en(c, j)));
                            g.pon(m[1], en(p, j), y);
                            g.pon(m[1], en(c, j), x);
                            vec![]
                        });
                        vec![]
                    },
                    |_| vec![],
                );
                let cero = piv.igual(piv.k(0.0));
                let q = g.sea(cero.si(piv.k(1.0), piv));
                g.veces(u(n) - c - u(1), &[], |g, i, _| {
                    let i = i + c + u(1);
                    let x = g.lee(m[1], en(i, c));
                    let f = g.sea(x / q);
                    g.veces(u(n) - c, &[], |g, j, _| {
                        let j = j + c;
                        let (x, y) = (g.lee(m[1], en(i, j)), g.lee(m[1], en(c, j)));
                        g.pon(m[1], en(i, j), x - f * y);
                        vec![]
                    });
                    vec![]
                });
                vec![e[0] * p.distinto(c).si(-piv, piv)]
            })[0];
            g.pon(m[0], b, d);
            vec![]
        });
    });
    let mut hs = hs.into_iter();
    let f: Fuente = em.cierra(hs.next().unwrap());
    em.cierra(hs.next().unwrap());
    let r = em.tensor(t.dt, forma, f);
    uno(super::reduce::como(o.cx, &r, t0.dt))
}
