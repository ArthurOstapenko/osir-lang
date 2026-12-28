//! Números al azar.
//!
//! El número `i` de cada operación sale de mezclar `i` con una clave, sin estado que llevar de uno
//! a otro: cada elemento se calcula por su cuenta y muchos a la vez. La clave la da quien llama:
//! con la misma, salen los mismos números.

use super::elem::{k_de, mapa};
use super::emite::{Fuente, Tensor};
use super::expr::{Bin, Ex, Trozo, Ty, fold, k, ki, trozo, u};
use super::mates as m;
use super::modelo::{Attr, Dt, elementos};
use super::{Cx, Hace, Op, R, Val, uno};
use std::f64::consts::PI;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "RandomNormal" | "RandomNormalLike" | "RandomUniform" | "RandomUniformLike" => sortea,
        "Bernoulli" => moneda,
        "Multinomial" => elige,
        "Dropout" => apaga,
        _ => return None,
    })
}

/// La semilla de una operación: su tensor con la clave y lo que la distingue de las demás.
struct Semilla {
    clave: Tensor,
    sal: u64,
}

/// Mezcla los 32 bits de `x`: distintos entran, distintos salen.
fn mezcla(x: Ex) -> Ex {
    let por = |x: Ex, y: Ex| x.bin(Bin::Xor, y);
    let x = por(x, x.shr(16)) * ki(Ty::U32, 0x85eb_ca6b);
    let x = por(x, x.shr(13)) * ki(Ty::U32, 0xc2b2_ae35);
    por(x, x.shr(16))
}

/// La misma idea con 64 bits, para las claves.
fn mezcla64(x: Ex) -> Ex {
    let por = |x: Ex, y: Ex| x.bin(Bin::Xor, y);
    let x = por(x, x.shr(30)) * ki(Ty::U64, 0xbf58_476d_1ce4_e5b9);
    let x = por(x, x.shr(27)) * ki(Ty::U64, 0x94d0_49bb_1331_11eb);
    por(x, x.shr(31))
}

impl Semilla {
    fn nueva(o: &mut Op) -> Semilla {
        let sal = match o.attr("seed") {
            Some(Attr::F(x)) => u64::from(x.to_bits()) << 1 | 1,
            Some(Attr::I(x)) => (*x as u64) << 1 | 1,
            _ => u64::from(o.cx.em.numero()) << 1,
        };
        Semilla { clave: clave(o.cx), sal: sal.wrapping_mul(0x9e37_79b9_7f4a_7c15) }
    }

    /// 32 bits al azar para el elemento `i`; con otro `j`, otros.
    fn bits(&self, i: Ex, j: u64) -> Ex {
        let c = mezcla64(self.clave.lee_lin(u(0)) + ki(Ty::U64, i128::from(self.sal.wrapping_add(j.wrapping_mul(0xd1b5_4a32_d192_ed03)))));
        let (a, b) = (c.como(Ty::U32), c.shr(32).como(Ty::U32));
        let x = i.como(Ty::U32) * ki(Ty::U32, 0x9e37_79b1) + a;
        let y = mezcla(x) + b;
        let y = if i.rango().1 >> 32 > 0 { y + i.shr(32).como(Ty::U32) * ki(Ty::U32, 0x27d4_eb2f) } else { y };
        mezcla(y)
    }

    /// Entre cero, que puede salir, y uno, que no.
    fn entre(&self, i: Ex, j: u64, ty: Ty) -> Ex {
        if ty == Ty::F64 {
            let a = self.bits(i, 2 * j).como(Ty::U64).shl(21);
            let b = self.bits(i, 2 * j + 1).como(Ty::U64).shr(11);
            return a.bin(Bin::Xor, b).como(ty) * (0.5f64).powi(53);
        }
        // 23 bits: ni al multiplicar se llega al borde de arriba.
        self.bits(i, 2 * j).shr(9).como(ty) * (0.5f64).powi(23)
    }

    fn normal(&self, i: Ex, ty: Ty) -> Ex {
        let (a, b) = (1.0 - self.entre(i, 0, ty), self.entre(i, 1, ty));
        (m::ln(a) * -2.0).raiz() * m::cos(b * (2.0 * PI))
    }
}

/// La clave que toca aquí. La primera vez se pide como parámetro.
fn clave(cx: &mut Cx) -> Tensor {
    if let Some(t) = &cx.azar {
        return t.clone();
    }
    let t = cx.em.tensor(Dt::U64, vec![1], Fuente::Trozo(trozo(Trozo { ty: Ty::U64, n: 1, cte: None })));
    cx.azar = Some(t.clone());
    t
}

/// Al entrar en un bucle, otra clave por vuelta. Devuelve la de fuera, para dejarla al salir.
pub fn en_vuelta(cx: &mut Cx, p: Ex) -> Option<Tensor> {
    let fuera = clave(cx);
    let (f2, n) = (fuera.clone(), cx.em.numero());
    let t = cx.em.vago(Dt::U64, vec![1], move |_| mezcla64(f2.lee_lin(u(0)) + (p + u(1)) * ki(Ty::U64, 0x9e37_79b9_7f4a_7c15) + u(u64::from(n) << 40)));
    cx.azar = Some(cx.em.fijo(&t));
    Some(fuera)
}

/// Si un grafo usa el azar en algún sitio.
pub fn usa(nodos: &[super::modelo::Nodo], cx: &Cx) -> bool {
    nodos.iter().any(|n| {
        n.op.starts_with("Random")
            || matches!(n.op.as_str(), "Bernoulli" | "Multinomial")
            || (n.op == "Dropout" && n.entradas.get(2).is_some_and(|e| !e.is_empty()))
            || n.attrs.values().any(|a| matches!(a, Attr::G(g) if usa(&g.nodos, cx)))
            || cx.funciones.get(&(n.dominio.clone(), n.op.clone())).is_some_and(|f| usa(&f.nodos, cx))
    })
}

fn sortea(o: &mut Op) -> R<Vec<Val>> {
    let como = if o.quien().ends_with("Like") { Some(o.t(0)?) } else { None };
    let forma = match &como {
        Some(t) => t.forma.to_vec(),
        None => o.ints("shape").filter(|v| v.iter().all(|&x| x >= 0)).ok_or_else(|| o.falta("falta `shape`"))?.iter().map(|&x| x as u64).collect(),
    };
    elementos(&forma)?;
    let dt = match (o.hay_int("dtype"), &como) {
        (Some(d), _) => Dt::de(d)?,
        (None, Some(t)) => t.dt,
        _ => Dt::F32,
    };
    if !dt.es_flotante() {
        return Err(o.falta(format!("no se sortean números {}", dt.nombre())));
    }
    let (normal, ty) = (o.quien().starts_with("RandomNormal"), super::ty_cuenta_de(dt));
    let (a, b) = if normal { (o.real("mean", 0.0), o.real("scale", 1.0)) } else { (o.real("low", 0.0), o.real("high", 1.0)) };
    let s = Semilla::nueva(o);
    uno(o.cx.em.vago(dt, forma, move |ix| {
        let i = ix.lin();
        if normal { s.normal(i, ty) * b + a } else { s.entre(i, 0, ty) * (b - a) + a }
    }))
}

fn moneda(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let dt = o.hay_int("dtype").map_or(Ok(t.dt), Dt::de)?;
    let s = Semilla::nueva(o);
    uno(o.cx.em.vago(dt, t.forma.to_vec(), move |ix| {
        let p = t.lee(ix);
        s.entre(ix.lin(), 0, p.ty()).lt(p).si(k_de(dt, 1.0), k_de(dt, 0.0))
    }))
}

fn elige(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let n = o.int("sample_size", 1);
    let dt = Dt::de(o.int("dtype", 6))?;
    if t.r() != 2 || t.forma[1] == 0 || n < 0 || !matches!(dt, Dt::I32 | Dt::I64) {
        return Err(o.falta(format!("no se puede elegir entre {:?}", t.forma)));
    }
    let (b, c) = (t.forma[0], t.forma[1]);
    // Las probabilidades acumuladas de cada fila.
    let p = super::reduce::ancho(o.cx, &t);
    let p = super::reduce::reparto(o.cx, &p, 1, p.dt, false, None);
    let eje = o.cx.em.cte_i64(vec![], &[1]);
    let p = o.op("CumSum", &[&p, &eje], &[])?;
    let (p, s) = (o.cx.em.fijo(&p), Semilla::nueva(o));
    uno(o.cx.em.vago(dt, vec![b, n as u64], move |ix| {
        let f = ix.co(0);
        let x = s.entre(ix.lin(), 0, p.ty()) * p.lee_co(&[f, u(c - 1)]);
        let i = fold(Bin::Add, c, u(0), |j| p.lee_co(&[f, j]).le(x).si(u(1), u(0)));
        i.min(u(c - 1)).como(super::ty_cuenta_de(dt))
    }))
}

fn apaga(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let ops = o.cx.opset();
    let entrena = if ops >= 12 { o.opt(2)? } else { None };
    let siempre = entrena.as_ref().and_then(|t| t.enteros()).map(|v| v.first() == Some(&1));
    let mascara = if ops < 10 { t.dt } else { Dt::Bool };
    if entrena.is_none() || siempre == Some(false) {
        let si = o.cx.em.vago(mascara, t.forma.to_vec(), move |_| k_de(mascara, 1.0));
        return Ok(vec![Val::T(t), Val::T(si)]);
    }
    let razon = match o.opt(1)? {
        Some(r) => r,
        None => o.cx.em.constante(Dt::F32, vec![], vec![u64::from(0.5f32.to_bits())]),
    };
    let entrena = entrena.unwrap();
    let s = Semilla::nueva(o);
    let r2 = razon.clone();
    let queda = o.cx.em.vago(Dt::Bool, t.forma.to_vec(), move |ix| {
        let si = s.entre(ix.lin(), 0, Ty::F32).ge(r2.lee_lin(u(0)).como(Ty::F32));
        if siempre.is_some() { si } else { entrena.lee_lin(u(0)).si(si, super::expr::si()) }
    });
    let queda = if o.usada(1) { o.cx.em.fijo(&queda) } else { queda };
    let entrena = o.t(2)?;
    let y = mapa(o, t.dt, &[&t, &queda], move |v| {
        let r = razon.lee_lin(u(0)).como(v[0].ty());
        let e = 1.0 / (1.0 - r);
        let e = if siempre.is_some() { e } else { entrena.lee_lin(u(0)).si(e, e.k(1.0)) };
        v[1].si(v[0] * e, k(v[0].ty(), 0.0))
    })?;
    Ok(vec![Val::T(y), Val::T(queda)])
}
