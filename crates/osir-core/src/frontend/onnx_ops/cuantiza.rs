//! Cuantización: de flotantes a enteros y al revés, códigos empaquetados y los bloques de GGUF.

use super::elem::{mapa, mini_a_f32, pasa};
use super::emite::{Ix, Tensor, redondea, ty_cuenta};
use super::expr::{Bin, Ex, Ty, cte, lin, u};
use super::mates::redondea_par;
use super::modelo::Dt;
use super::reduce::reduce;
use super::{Cx, Hace, Op, R, Val, uno};
use std::rc::Rc;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "QuantizeLinear" => cuantiza,
        "DequantizeLinear" => descuantiza,
        "DynamicQuantizeLinear" => cuantiza_al_vuelo,
        "Pack" => empaqueta,
        "Unpack" => desempaqueta,
        "DequantizePacked" => bloques,
        _ => return None,
    })
}

/// La escala o el cero, listo para repetirse sobre `x`: uno para todo, uno por posición de un eje
/// o uno por bloque.
fn grano(o: &Op, x: &Tensor, t: &Tensor) -> R<Tensor> {
    if t.n() == 1 {
        return Ok(t.con_forma(vec![]));
    }
    let e = if x.r() == 1 { 0 } else { o.eje(o.int("axis", 1), x.r())? };
    let d = x.forma[e];
    if t.r() == 1 && t.n() == d && o.int("block_size", 0) == 0 {
        let mut f = vec![1; x.r()];
        f[e] = d;
        return Ok(t.con_forma(f));
    }
    let b = o.int("block_size", 0).max(0) as u64;
    if b == 0 || t.r() != x.r() || t.forma.iter().enumerate().any(|(i, &n)| n != if i == e { d.div_ceil(b) } else { x.forma[i] }) {
        return Err(o.falta(format!("una escala de forma {:?} no vale para {:?} con bloques de {b}", t.forma, x.forma)));
    }
    let (t, r) = (t.clone(), x.r());
    Ok(o.cx.em.vago(t.dt, x.forma.to_vec(), move |ix| t.lee(&Ix::de_tramos(&t.forma, vec![(0, e, ix.tramo(0, e)), (e, e + 1, ix.co(e) / u(b)), (e + 1, r, ix.tramo(e + 1, r))]))))
}

/// Entre qué valores se queda un entero.
fn limites(d: Dt) -> (f64, f64) {
    match d {
        Dt::U2 => (0.0, 3.0),
        Dt::I2 => (-2.0, 1.0),
        Dt::U4 => (0.0, 15.0),
        Dt::I4 => (-8.0, 7.0),
        _ => {
            let (n, s) = (ty_cuenta(d).bits() as i32, ty_cuenta(d).signo());
            if s { (-(2f64.powi(n - 1)), 2f64.powi(n - 1) - 1.0) } else { (0.0, 2f64.powi(n) - 1.0) }
        }
    }
}

fn a_entero(d: Dt, x: Ex) -> Ex {
    let (a, b) = limites(d);
    let x = if matches!(d, Dt::U2 | Dt::I2 | Dt::U4 | Dt::I4) { x.max(x.k(a)).min(x.k(b)) } else { x };
    x.satura(ty_cuenta(d))
}

fn cuantiza(o: &mut Op) -> R<Vec<Val>> {
    let (x, s, z) = (o.t(0)?, o.t(1)?, o.opt(2)?);
    let dt = match (o.int("output_dtype", 0), &z) {
        (0, Some(z)) => z.dt,
        (0, None) => Dt::U8,
        (n, _) => Dt::de(n)?,
    };
    if z.as_ref().is_some_and(|z| z.dt != dt || z.forma != s.forma && (z.n() != 1 || s.n() != 1)) {
        return Err(o.falta("el cero tiene que ser como la escala y del tipo de la salida"));
    }
    let prec = match o.int("precision", 0) {
        0 => s.dt,
        n => Dt::de(n)?,
    };
    if !prec.es_flotante() || dt.es_flotante() {
        return Err(o.falta(format!("no se cuantiza a {} con escala {}", dt.nombre(), prec.nombre())));
    }
    let sg = grano(o, &x, &s)?;
    let t = ty_cuenta(prec);
    let sat = o.int("saturate", 1) != 0;
    // Con flotantes pequeños no hay cero que sumar.
    let entre = move |a: Ex, b: Ex| redondea(prec, redondea(prec, a.como(t)) / redondea(prec, b.como(t)));
    if dt.es_minifloat() {
        return uno(mapa(o, dt, &[&x, &sg], move |v| pasa(prec, dt, entre(v[0], v[1]), sat, "up"))?);
    }
    match z.filter(|z| !z.enteros().is_some_and(|v| v.iter().all(|&x| x == 0))) {
        Some(z) => {
            let zg = grano(o, &x, &z)?;
            uno(mapa(o, dt, &[&x, &sg, &zg], move |v| a_entero(dt, redondea_par(entre(v[0], v[1])) + v[2].como(t)))?)
        }
        None => uno(mapa(o, dt, &[&x, &sg], move |v| a_entero(dt, redondea_par(entre(v[0], v[1]))))?),
    }
}

fn descuantiza(o: &mut Op) -> R<Vec<Val>> {
    let (x, s, z) = (o.t(0)?, o.t(1)?, o.opt(2)?);
    let dt = match o.int("output_dtype", 0) {
        0 => s.dt,
        n => Dt::de(n)?,
    };
    if z.as_ref().is_some_and(|z| z.dt != x.dt || z.forma != s.forma && (z.n() != 1 || s.n() != 1)) || !dt.es_flotante() || x.dt.es_flotante() && !x.dt.es_minifloat() {
        return Err(o.falta("los tipos o las formas no van juntos"));
    }
    let sg = grano(o, &x, &s)?;
    let (t, de) = (ty_cuenta(dt), x.dt);
    if de.es_minifloat() {
        return uno(mapa(o, dt, &[&x, &sg], move |v| mini_a_f32(de, v[0]).como(t) * v[1].como(t))?);
    }
    // El par más cercano de la resta en `i32` es exacto; un `i32` ya no tiene cero.
    match z.filter(|z| !z.enteros().is_some_and(|v| v.iter().all(|&x| x == 0))) {
        Some(z) => {
            let zg = grano(o, &x, &z)?;
            uno(mapa(o, dt, &[&x, &sg, &zg], move |v| (v[0].como(Ty::I32) - v[2].como(Ty::I32)).como(t) * v[1].como(t))?)
        }
        None => uno(mapa(o, dt, &[&x, &sg], move |v| v[0].como(t) * v[1].como(t))?),
    }
}

fn cuantiza_al_vuelo(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    if x.dt != Dt::F32 {
        return Err(o.falta("solo se define para float32"));
    }
    let todos: Vec<usize> = (0..x.r()).collect();
    let cero = |cx: &mut Cx, x: &Tensor, op| {
        let r = reduce(cx, x, &todos, Dt::F32, op, |x| x).con_forma(vec![]);
        cx.em.fijo(&r)
    };
    let x = if o.cx.em.es_vista(&x) { x } else { o.cx.em.fijo(&x) };
    let (a, b) = if x.n() == 0 {
        let c = o.cx.em.constante(Dt::F32, vec![], vec![0]);
        (c.clone(), c)
    } else {
        (cero(o.cx, &x, Bin::Min), cero(o.cx, &x, Bin::Max))
    };
    let s = mapa(o, Dt::F32, &[&a, &b], |v| {
        let c = v[0].k(0.0);
        let r = (v[1].max(c) - v[0].min(c)) / 255.0;
        r.igual(c).si(c.k(1.0), r)
    })?;
    let s = o.cx.em.fijo(&s);
    let z = mapa(o, Dt::U8, &[&a, &s], |v| {
        let c = v[0].k(0.0);
        redondea_par((c - v[0].min(c) / v[1]).max(c).min(c.k(255.0))).satura(Ty::U8)
    })?;
    let z = o.cx.em.fijo(&z);
    let y = mapa(o, Dt::U8, &[&x, &s, &z], |v| (redondea_par(v[0] / v[1]) + v[2].como(Ty::F32)).satura(Ty::U8))?;
    Ok(vec![Val::T(y), Val::T(s), Val::T(z)])
}

// ----- Códigos empaquetados ---------------------------------------------------------------------

/// Los códigos van de `g` en `g`, en base `r`, y cada grupo ocupa `w` bits.
struct Paquete {
    r: u64,
    g: u64,
    w: u64,
}

fn paquete(o: &Op) -> R<Paquete> {
    let (b, r, g) = (o.hay_int("bits"), o.hay_int("radix"), o.hay_int("group_size"));
    let (r, g) = match (b, r, g) {
        (Some(b), None, None) if (1..=8).contains(&b) => (1u64 << b, 1),
        (None, Some(r), Some(g)) if (2..=256).contains(&r) && (1..=63).contains(&g) => (r as u64, g as u64),
        _ => return Err(o.falta("hace falta `bits` (de 1 a 8), o `radix` (de 2 a 256) y `group_size`")),
    };
    let t = (r as u128).checked_pow(g as u32).filter(|&t| t <= i64::MAX as u128).ok_or_else(|| o.falta("`radix` elevado a `group_size` no cabe en 63 bits"))?;
    Ok(Paquete { r, g, w: u64::from(128 - (t - 1).leading_zeros()) })
}

fn mcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { mcd(b, a % b) }
}

/// `x` desplazado `d` bits a la izquierda, o a la derecha si es al revés. Cero si se sale.
fn mueve(x: Ex, d: Ex, izq: bool) -> Ex {
    let ok = d.lt(u(64));
    let y = x.bin(if izq { Bin::Shl } else { Bin::Shr }, ok.si(d, u(0)));
    ok.si(y, u(0))
}

/// `t[ix]`, con la posición `i` en el eje `e`. Cero si se sale.
fn en_eje(t: &Tensor, ix: &Ix, e: usize, i: Ex) -> Ex {
    let r = t.r();
    let ok = i.lt(u(t.forma[e]));
    let v = t.lee(&Ix::de_tramos(&t.forma, vec![(0, e, ix.tramo(0, e)), (e, e + 1, ok.si(i, u(0))), (e + 1, r, ix.tramo(e + 1, r))])).como(Ty::U64);
    ok.si(v, u(0))
}

fn empaqueta(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    let p = paquete(o)?;
    if x.r() == 0 || x.dt != Dt::U8 {
        return Err(o.falta("hace falta un tensor de uint8 con al menos una dimensión"));
    }
    let e = o.eje(o.int("axis", -1), x.r())?;
    let dt = Dt::de(o.int("output_type", 2))?;
    let bits: u64 = match dt {
        Dt::U8 => 8,
        Dt::U32 => 32,
        _ => return Err(o.falta("solo se guarda en uint8 o en uint32")),
    };
    let mut forma = x.forma.to_vec();
    forma[e] = (forma[e].div_ceil(p.g) * p.w).div_ceil(bits);
    let x = o.cx.em.fijo(&x);
    let c = mcd(p.w, bits);
    let grupos = (bits + p.w - c).div_ceil(p.w);
    uno(o.cx.em.vago(dt, forma, move |ix| {
        let en = ix.co(e) * u(bits);
        let (j, sobra) = (en / u(p.w), en % u(p.w));
        let mut s = u(0);
        for t in 0..grupos {
            let mut v = u(0);
            for d in (0..p.g).rev() {
                v = v * u(p.r) + en_eje(&x, ix, e, lin([(j, p.g as i64)], (t * p.g + d) as i64));
            }
            s = s | if t == 0 { mueve(v, sobra, false) } else { mueve(v, u(t * p.w) - sobra, true) };
        }
        (s & u((1 << bits) - 1)).como(ty_cuenta(dt))
    }))
}

fn desempaqueta(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    let n = o.enteros(1)?;
    let p = paquete(o)?;
    let bits: u64 = match x.dt {
        Dt::U8 => 8,
        Dt::U32 => 32,
        _ => return Err(o.falta("solo se lee de uint8 o de uint32")),
    };
    if x.r() == 0 || n.len() != 1 || n[0] < 0 {
        return Err(o.falta("formas que no valen"));
    }
    let (e, n) = (o.eje(o.int("axis", -1), x.r())?, n[0] as u64);
    if u128::from(x.forma[e]) != (u128::from(n.div_ceil(p.g)) * u128::from(p.w)).div_ceil(u128::from(bits)) {
        return Err(o.falta(format!("{} palabras no guardan {n} códigos", x.forma[e])));
    }
    let mut forma = x.forma.to_vec();
    forma[e] = n;
    super::modelo::elementos(&forma)?;
    let x = o.cx.em.fijo(&x);
    let trozos = (p.w + bits - mcd(p.w, bits)).div_ceil(bits);
    let mask = if p.w == 63 { i64::MAX as u64 } else { (1 << p.w) - 1 };
    // Cuánto pesa cada código dentro de su grupo.
    let pot = o.cx.em.constante(Dt::U64, vec![p.g], (0..p.g).map(|d| p.r.pow(d as u32)).collect());
    uno(o.cx.em.vago(Dt::U8, forma, move |ix| {
        let i = ix.co(e);
        let en = (i / u(p.g)) * u(p.w);
        let (w, sobra) = (en / u(bits), en % u(bits));
        let mut v = u(0);
        for t in 0..trozos {
            let y = en_eje(&x, ix, e, lin([(w, 1)], t as i64));
            v = v | if t == 0 { mueve(y, sobra, false) } else { mueve(y, u(t * bits) - sobra, true) };
        }
        let v = v & u(mask);
        let v = if p.g == 1 { v } else { (v / pot.lee_lin(i % u(p.g))) % u(p.r) };
        v.como(Ty::U8)
    }))
}

// ----- GGUF -------------------------------------------------------------------------------------

/// Elementos y bytes por bloque de los formatos que se saben leer.
fn formato(n: &str) -> Option<(u64, u64)> {
    Some(match n {
        "q4_0" | "iq4_nl" => (32, 18),
        "q4_1" => (32, 20),
        "q5_0" => (32, 22),
        "q5_1" => (32, 24),
        "q8_0" => (32, 34),
        "q8_1" => (32, 36),
        "q2_k" => (256, 84),
        "q3_k" => (256, 110),
        "q4_k" => (256, 144),
        "q5_k" => (256, 176),
        "q6_k" => (256, 210),
        "q8_k" => (256, 292),
        "iq4_xs" => (256, 136),
        "tq1_0" => (256, 54),
        "tq2_0" => (256, 66),
        "mxfp4" => (32, 17),
        _ => return None,
    })
}

fn bloques(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    let f = o.texto("format", "");
    let n = f.strip_prefix("gguf:").unwrap_or("").to_string();
    let (el, by) = formato(&n).ok_or_else(|| o.falta(format!("el formato `{f}` no está admitido: necesita tablas que aquí no están")))?;
    let forma = o.ints("shape").unwrap_or_default();
    if forma.is_empty() || forma.iter().any(|&d| d < 0) || !(forma[forma.len() - 1] as u64).is_multiple_of(el) || x.dt != Dt::U8 {
        return Err(o.falta(format!("la forma {forma:?} no vale para bloques de {el}")));
    }
    let forma: Vec<u64> = forma.iter().map(|&d| d as u64).collect();
    let nb = super::modelo::elementos(&forma)? / el;
    if x.n() != nb * by {
        return Err(o.falta(format!("{} bytes no son {nb} bloques de {by}", x.n())));
    }
    let dt = Dt::de(o.int("output_dtype", 1))?;
    if !dt.es_flotante() {
        return Err(o.falta(format!("no se define para {}", dt.nombre())));
    }
    let x = o.cx.em.fijo(&x);
    let cx = &*o.cx;
    let tabla = |v: Vec<f32>| cx.em.constante(Dt::F32, vec![v.len() as u64], v.iter().map(|x| u64::from(x.to_bits())).collect());
    let nl = tabla([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113].iter().map(|&x| x as f32).collect());
    // De `tq1_0`: qué byte y qué potencia de tres le toca a cada elemento.
    let mut tres = (vec![], vec![]);
    for (ini, ancho, veces) in [(0u64, 32u64, 5u32), (32, 16, 5), (48, 4, 4)] {
        for t in 0..veces {
            for m in 0..ancho {
                tres.0.push(ini + m);
                tres.1.push(3u64.pow(t));
            }
        }
    }
    let (tb, tp) = (cx.em.constante(Dt::U8, vec![256], tres.0), cx.em.constante(Dt::U8, vec![256], tres.1));
    let ty = ty_cuenta(dt);
    // Los de 16 seguidos comparten escala y desplazamiento: esa es la fila.
    let mut r = cx.em.vago(dt, vec![nb, el / 16, 16], move |ix| {
        let (b, j, i) = (ix.co(0), ix.co(1), ix.co(2));
        let byte = |p: Ex| x.lee_lin(lin([(b, by as i64), (p, 1)], 0)).como(Ty::U32);
        let en = |c: u64| byte(u(c));
        let mitad = |c: u64| (en(c) | en(c + 1).shl(8)).como(Ty::U16).de_bits(Ty::F16).como(Ty::F32);
        // `elemento / m` y `elemento % m`, con `m` múltiplo de 16.
        let div = |m: u64| j / u(m / 16);
        let rem = |m: u64| lin([(j % u(m / 16), 16), (i, 1)], 0);
        let tira = |x: Ex, d: Ex, bits: u32| x.bin(Bin::Shr, d.como(Ty::U32)) & x.k(f64::from((1u32 << bits) - 1));
        let fl = |x: Ex| x.como(Ty::F32);
        let nib = |c: u64| tira(byte(lin([(i, 1)], c as i64)), j * u(4), 4);
        // Dos bits de cada byte por vuelta de 32.
        let dos = |c: u64| tira(byte(lin([(div(128), 32), (rem(32), 1)], c as i64)), (div(32) % u(4)) * u(2), 2);
        let alto = |c: u64| tira(byte(lin([(rem(32), 1)], c as i64)), div(32), 1);
        let con_signo = |x: Ex| x.como(Ty::U8).como(Ty::I8).como(Ty::I32);
        // Escala y mínimo de seis bits de `q4_k` y `q5_k`.
        let seis = |c: u64| {
            let s = div(32);
            let b4 = |d: u64| byte(lin([(s % u(4), 1)], (c + d) as i64));
            let baja = s.lt(u(4));
            let una = |d: u64, t: u32| baja.si(b4(d) & b4(d).k(63.0), tira(b4(8), u(u64::from(t)), 4) | (b4(d).shr(2) & b4(d).k(48.0)));
            (una(0, 0), una(4, 4))
        };
        let v = match n.as_str() {
            "q4_0" => (fl(nib(2)) - 8.0) * mitad(0),
            "q4_1" => fl(nib(4)) * mitad(0) + mitad(2),
            "q5_0" | "q5_1" => {
                let c = if n == "q5_0" { 2 } else { 4 };
                let h = tira(byte(lin([(j, 2), (i / u(8), 1)], c as i64)), i % u(8), 1).shl(4);
                let q = fl(nib(c + 4) | h);
                if n == "q5_0" { (q - 16.0) * mitad(0) } else { q * mitad(0) + mitad(2) }
            }
            "q8_0" => con_signo(byte(lin([(j, 16), (i, 1)], 2))).como(Ty::F32) * mitad(0),
            "q8_1" => con_signo(byte(lin([(j, 16), (i, 1)], 4))).como(Ty::F32) * mitad(0),
            "q8_k" => {
                let d = (en(0) | en(1).shl(8) | en(2).shl(16) | en(3).shl(24)).de_bits(Ty::F32);
                con_signo(byte(lin([(j, 16), (i, 1)], 4))).como(Ty::F32) * d
            }
            "q2_k" => {
                let s = byte(lin([(j, 1)], 0));
                fl(s & s.k(15.0)) * mitad(80) * fl(dos(16)) - fl(s.shr(4)) * mitad(82)
            }
            "q3_k" => {
                let l = tira(byte(lin([(j % u(8), 1)], 96)), (j / u(8)) * u(4), 4);
                let h = tira(byte(lin([(j % u(4), 1)], 104)), (j / u(4)) * u(2), 2);
                let s = fl((l | h.shl(4)).como(Ty::I32)) - 32.0;
                (fl(dos(32)) - 4.0 + fl(alto(0)) * 4.0) * (s * mitad(108))
            }
            "q4_k" | "q5_k" => {
                let (s, m) = seis(4);
                let c = if n == "q4_k" { 16 } else { 48 };
                let q = tira(byte(lin([(div(64), 32), (rem(32), 1)], c)), (div(32) % u(2)) * u(4), 4);
                let q = if n == "q4_k" { q } else { q | alto(16).shl(4) };
                fl(q) * (fl(s) * mitad(0)) - fl(m) * mitad(2)
            }
            "q6_k" => {
                let l = tira(byte(lin([(div(128), 64), (rem(64), 1)], 0)), (div(64) % u(2)) * u(4), 4);
                let q = fl(l | dos(128).shl(4)) - 32.0;
                q * (con_signo(byte(lin([(j, 1)], 192))).como(Ty::F32) * mitad(208))
            }
            "iq4_nl" => nl.lee_lin(nib(2).como(Ty::U64)) * mitad(0),
            "iq4_xs" => {
                let ib = div(32);
                let l = tira(byte(lin([(ib / u(2), 1)], 4)), (ib % u(2)) * u(4), 4);
                let h = tira(en(2) | en(3).shl(8), ib * u(2), 2);
                let q = tira(byte(lin([(ib, 16), (i, 1)], 8)), (j % u(2)) * u(4), 4);
                nl.lee_lin(q.como(Ty::U64)) * ((fl(l | h.shl(4)) - 32.0) * mitad(0))
            }
            "tq1_0" => {
                let e = lin([(j, 16), (i, 1)], 0);
                let q = (byte(tb.lee_lin(e).como(Ty::U64)) * tp.lee_lin(e).como(Ty::U32)) & cte(Ty::U32, 255);
                (fl((q * q.k(3.0)).shr(8)) - 1.0) * mitad(52)
            }
            "tq2_0" => (fl(dos(0)) - 1.0) * mitad(64),
            _ => mini_a_f32(Dt::F4E2M1, nib(1).como(Ty::U8)) * mini_a_f32(Dt::F8E8M0, en(0).como(Ty::U8)),
        };
        v.como(ty)
    });
    r.filas = Rc::new(vec![nb, el / 16, 16]);
    uno(r.con_forma(forma))
}

