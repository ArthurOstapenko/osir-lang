//! Contrasta `osirc run` (`osir-run`) con el intérprete de referencia.
use osir_core::{Module, TypeExpr};
use osir_eval::{EvalError, EvalResult, Value};
use osir_run::{Arg, Datos, K, Param, Programa, prepara};
use std::collections::HashMap;

pub fn a_registro(v: &Value) -> u64 {
    match v {
        Value::Bool(b) => *b as u64,
        Value::Int { bits, .. } => *bits as u64,
        Value::F32(x) => x.to_bits() as u64,
        Value::F64(x) => x.to_bits(),
        v => panic!("{v:?} no cabe en un registro"),
    }
}

/// El registro sin la extensión de signo, como guarda `Value` los enteros.
fn sin_signo(k: K, v: u64) -> u64 {
    if k.bytes() == 8 { v } else { v & ((1 << (8 * k.bytes())) - 1) }
}

/// Ejecuta `f`, pasada a código de la CPU e interpretada, y compara con `esperado`: los valores
/// devueltos, los slices que escribe y si atrapa. `iguales(referencia, bits)` decide si dos valores
/// coinciden. `Ok(Err(motivo))`: `osirc run` no admite la función.
pub fn compara(
    m: &Module,
    f: &str,
    args: &HashMap<String, Value>,
    esperado: &Result<EvalResult, EvalError>,
    iguales: impl Fn(&Value, u64) -> bool,
) -> Result<Result<(), String>, String> {
    let mut p = match prepara(m, f) {
        Ok(p) => p,
        Err(e) => return Ok(Err(e)),
    };
    // Como lo hace `osirc run`, pero pasándolo a código de la CPU mucho antes: a mitad de un bucle.
    p.traduce_tras(60);
    una(&p, f, args, esperado, &iguales).map_err(|e| format!("a medias: {e}"))?;
    if p.traduce() {
        una(&p, f, args, esperado, &iguales).map_err(|e| format!("traducida: {e}"))?;
        p.sin_traducir();
        una(&p, f, args, esperado, &iguales).map_err(|e| format!("interpretada: {e}"))?;
    }
    Ok(Ok(()))
}

fn una(
    p: &Programa,
    f: &str,
    args: &HashMap<String, Value>,
    esperado: &Result<EvalResult, EvalError>,
    iguales: &impl Fn(&Value, u64) -> bool,
) -> Result<(), String> {
    enum V {
        E(u64),
        S(Datos),
    }
    let mut vs: Vec<V> = p
        .params()
        .map(|q| match (q, &args[q.nombre()]) {
            (Param::Slice { k, .. }, Value::Slice(xs)) => {
                let mut d = Datos::ceros(*k, xs.len());
                xs.iter().enumerate().for_each(|(i, x)| d.pon(i, a_registro(x)));
                V::S(d)
            }
            (_, v) => V::E(a_registro(v)),
        })
        .collect();
    let mut ps: Vec<Arg> = vs
        .iter_mut()
        .map(|v| match v {
            V::E(v) => Arg::Escalar(*v),
            V::S(d) => Arg::Slice(d),
        })
        .collect();
    let (r, e) = match (p.ejecuta(&mut ps), esperado) {
        (_, Err(EvalError::Unsupported(e))) => return Err(format!("la referencia no admite `{f}`: {e}")),
        (Err(_), Err(EvalError::Trap(_))) => return Ok(()),
        (Err(t), Ok(_)) => return Err(format!("`{f}` atrapa ({t}) y la referencia no")),
        (Ok(_), Err(t)) => return Err(format!("`{f}` no atrapa y la referencia sí: {t}")),
        (Ok(r), Ok(e)) => (r, e),
    };
    let hay: Vec<&Value> = e.returns.iter().filter(|v| !matches!(v, Value::Token | Value::Unit)).collect();
    if hay.len() != r.len() {
        return Err(format!("`{f}` devuelve {} valores y la referencia {}", r.len(), hay.len()));
    }
    for (i, ((k, v), e)) in r.iter().zip(hay).enumerate() {
        if !iguales(e, sin_signo(*k, *v)) {
            return Err(format!("`{f}`, valor {i}: {v:#x} y la referencia {e:?}"));
        }
    }
    for (q, v) in p.params().zip(&vs) {
        let V::S(d) = v else { continue };
        for (i, e) in e.out_slices[q.nombre()].iter().enumerate() {
            let v = sin_signo(d.k(), d.lee(i));
            if !iguales(e, v) {
                return Err(format!("`{f}`, {}[{i}]: {v:#x} y la referencia {e:?}", q.nombre()));
            }
        }
    }
    Ok(())
}

/// Tipos que `osirc run` aún no admite: con ellos, el rechazo es lo esperado.
#[allow(dead_code)]
pub fn tipo_admitido(t: &TypeExpr) -> bool {
    use osir_core::{FloatWidth, IntWidth};
    match t {
        TypeExpr::Slice { elem, .. } => tipo_admitido(elem),
        TypeExpr::Int { width, .. } => *width != IntWidth::W128,
        TypeExpr::Float { width, .. } => *width != FloatWidth::F16,
        TypeExpr::Named(_) => false,
        _ => true,
    }
}

/// Igual bit a bit, los dos NaN, o a menos de `rel` si son de coma flotante.
#[allow(dead_code)]
pub fn parecidos(e: &Value, v: u64, rel: f64) -> bool {
    let (x, y) = match e {
        Value::F32(x) => (*x as f64, f32::from_bits(v as u32) as f64),
        Value::F64(x) => (*x, f64::from_bits(v)),
        e => return a_registro(e) == v,
    };
    x.is_nan() && y.is_nan() || a_registro(e) == v || rel > 0.0 && (x == y || (x - y).abs() <= rel * (x.abs() + y.abs()))
}
