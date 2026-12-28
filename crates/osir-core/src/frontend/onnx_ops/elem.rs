//! Operaciones elemento a elemento: aritmética, comparaciones, conversiones y activaciones.

use super::emite::{Fuente, Ix, Tensor, decodifica, redondea, ty_cuenta};
use super::expr::{Bin, Cmp, Ex, Ty, Un, cte, k, ki};
use super::mates as m;
use super::modelo::Dt;
use super::{Hace, Op, R, Val, uno};

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "Abs" | "Acos" | "Acosh" | "Asin" | "Asinh" | "Atan" | "Atanh" | "Ceil" | "Cos" | "Cosh" | "Erf" | "Exp" | "Expm1" | "Floor" | "Log" | "Log1p" | "Neg" | "Reciprocal" | "Round" | "Sigmoid" | "Sign" | "Sin" | "Sinh" | "Softplus" | "Softsign" | "Sqrt"
        | "Tan" | "Tanh" | "Relu" | "Not" | "BitwiseNot" | "HardSwish" | "Mish" | "Identity" => |o| unaria(o),
        "Celu" | "Elu" | "Gelu" | "HardSigmoid" | "LeakyRelu" | "Selu" | "Shrink" | "Swish" | "ThresholdedRelu" | "Silu" => |o| activacion(o),
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Pow" | "BitShift" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "And" | "Or" | "Xor" | "PRelu" => |o| binaria(o),
        "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" => |o| compara(o),
        "Max" | "Min" | "Sum" | "Mean" => |o| varias(o),
        "IsInf" => es_inf,
        "IsNaN" => es_nan,
        "Where" => donde,
        "Clip" => recorta,
        "Cast" | "CastLike" => convierte,
        "BitCast" => bits,
        "GeGLU" | "SwiGLU" => glu,
        _ => return None,
    })
}

/// Si es de las que solo miran el mismo elemento de cada entrada.
pub fn por_elemento(op: &str) -> bool {
    busca(op).is_some() && op != "GeGLU" && op != "SwiGLU"
}

/// `f` aplicada a cada elemento. Las formas se repiten donde haga falta.
pub fn mapa(o: &mut Op, dt: Dt, ts: &[&Tensor], f: impl Fn(&[Ex]) -> Ex + 'static) -> R<Tensor> {
    let forma = o.difunde(ts)?;
    let n: u64 = forma.iter().product();
    // Lo que se repite se calcula una vez.
    let ts: Vec<Tensor> = ts.iter().map(|t| if t.n() < n && t.n() > 1 && !o.cx.em.es_vista(t) || t.n() < n && o.cx.em.es_caro(t) { o.cx.em.fijo(t) } else { (*t).clone() }).collect();
    let plano = ts.iter().any(|t| t.plano && t.n() == n);
    // Un tamaño que solo se sabe al ejecutar pasa al resultado si es el mismo en todos.
    let mut var = None;
    for t in &ts {
        if let Some(v) = t.var {
            let v = super::emite::Variable { dim: v.dim + forma.len() - t.r(), ..v };
            if var.is_some_and(|w: super::emite::Variable| w.dim != v.dim || w.valor != v.valor) {
                return Err(o.falta("junta tensores cuyos tamaños solo se saben al ejecutar y pueden ser distintos"));
            }
            var = Some(v);
        }
    }
    if let Some(v) = var
        && ts.iter().any(|t| t.var.is_none() && v.dim + t.r() >= forma.len() && t.forma[v.dim + t.r() - forma.len()] != 1)
    {
        return Err(o.falta("junta un tensor cuyo tamaño solo se sabe al ejecutar con otro de tamaño fijo"));
    }
    let filas = ts.iter().filter(|t| t.n() == n).map(|t| t.filas.clone()).max_by_key(|f| f.len());
    let mut r = o.cx.em.vago(dt, forma, move |ix: &Ix| {
        let v: Vec<Ex> = ts.iter().map(|t| t.lee_difunde(ix)).collect();
        f(&v)
    });
    if let Some(f) = filas
        && f.len() > r.forma.len()
    {
        r.filas = f;
    }
    r.var = var;
    r.plano = plano;
    Ok(r)
}

fn necesita(o: &Op, t: &Tensor, vale: bool) -> R<()> {
    if vale { Ok(()) } else { Err(o.falta(format!("no se define para {}", t.dt.nombre()))) }
}

fn unaria(o: &mut Op) -> R<Vec<Val>> {
    let n = o.quien();
    if n == "Identity" {
        return Ok(vec![o.val(0)?]);
    }
    let t = o.t(0)?;
    let (fl, entero) = (t.dt.es_flotante(), !t.dt.es_flotante() && t.dt != Dt::Bool && t.dt != Dt::Texto && !t.dt.es_minifloat());
    let f: fn(Ex) -> Ex = match n.as_str() {
        "Abs" => Ex::abs,
        "Neg" => |x| -x,
        // Así un NaN sigue siéndolo.
        "Relu" => |x| x.lt(x.k(0.0)).si(x.k(0.0), x),
        "Sign" => |x| {
            let c = x.k(0.0);
            let r = x.gt(c).si(x.k(1.0), c);
            if x.ty().flotante() { x.es_nan().si(x, x.lt(c).si(x.k(-1.0), r)) } else if x.ty().signo() { x.lt(c).si(x.k(-1.0), r) } else { r }
        },
        "Not" => {
            necesita(o, &t, t.dt == Dt::Bool)?;
            |x| !x
        }
        "BitwiseNot" => {
            necesita(o, &t, entero)?;
            |x| !x
        }
        _ => {
            necesita(o, &t, fl)?;
            match n.as_str() {
                "Acos" => m::acos,
                "Acosh" => m::acosh,
                "Asin" => m::asin,
                "Asinh" => m::asinh,
                "Atan" => m::atan,
                "Atanh" => m::atanh,
                "Ceil" => Ex::techo,
                "Cos" => m::cos,
                "Cosh" => m::cosh,
                "Erf" => m::erf,
                "Exp" => m::exp,
                "Expm1" => m::expm1,
                "Floor" => Ex::suelo,
                "Log" => m::ln,
                "Log1p" => m::log1p,
                "Reciprocal" => |x| 1.0 / x,
                "Round" => m::redondea_par,
                "Sigmoid" => m::sigmoide,
                "Sin" => m::sin,
                "Sinh" => m::sinh,
                "Softplus" => m::softplus,
                "Softsign" => |x| x / (x.abs() + 1.0),
                "Sqrt" => Ex::raiz,
                "Tan" => m::tan,
                "Tanh" => m::tanh,
                "HardSwish" => |x| x * hard_sigmoid(x, 1.0 / 6.0, 0.5),
                _ => |x| x * m::tanh(m::softplus(x)),
            }
        }
    };
    let dt = t.dt;
    if matches!(n.as_str(), "Sin" | "Cos" | "Tan") && dt != Dt::F16 && !t.es_cte() {
        // La vía rápida no vale con números enormes. Se mira una vez para todo el tensor.
        let t = o.cx.em.fijo(&t);
        let l = m::tope_angulo(t.ty());
        let ejes: Vec<usize> = (0..t.r()).collect();
        let g = super::reduce::reduce(o.cx, &t, &ejes, dt, Bin::Max, move |x| x.abs().gt(x.k(l)).si(x.k(1.0), x.k(0.0)));
        let hay = g.lee_lin(super::expr::u(0)).gt(k(g.ty(), 0.0));
        let (a, b) = (mapa(o, dt, &[&t], move |x| m::trigonometrica(x[0], &n))?, mapa(o, dt, &[&t], move |x| f(x[0]))?);
        let h = o.cx.em.hueco(super::emite::ty_guarda(dt), t.n(), o.directa(0));
        let (mut hs, ()) = o.cx.em.guion(vec![h], |g, m| {
            g.si(hay, |g| (g.llena(m[0], &a), vec![]).1, |g| (g.llena(m[0], &b), vec![]).1);
        });
        let r = o.cx.em.cierra(hs.pop().unwrap());
        return uno(o.cx.em.tensor(dt, t.forma.to_vec(), r));
    }
    uno(mapa(o, dt, &[&t], move |x| f(x[0]))?)
}

fn hard_sigmoid(x: Ex, a: f64, b: f64) -> Ex {
    x.k(0.0).max(x.k(1.0).min(x * a + b))
}

/// Las activaciones con parámetros, también las de RNN, GRU y LSTM. `a` y `b`, si se dan.
pub fn activa(n: &str, a: Option<f64>, b: Option<f64>) -> Option<Box<dyn Fn(Ex) -> Ex>> {
    Some(match n.to_ascii_lowercase().as_str() {
        "relu" => Box::new(|x| x.max(x.k(0.0))),
        "tanh" => Box::new(m::tanh),
        "sigmoid" => Box::new(m::sigmoide),
        "affine" => {
            let (a, b) = (a.unwrap_or(1.0), b.unwrap_or(0.0));
            Box::new(move |x| x * a + b)
        }
        "scaledtanh" => {
            let (a, b) = (a.unwrap_or(1.0), b.unwrap_or(1.0));
            Box::new(move |x| m::tanh(x * b) * a)
        }
        "hardsigmoid" => {
            let (a, b) = (a.unwrap_or(0.2), b.unwrap_or(0.5));
            Box::new(move |x| hard_sigmoid(x, a, b))
        }
        "leakyrelu" => {
            let a = a.unwrap_or(0.01);
            Box::new(move |x| x.lt(x.k(0.0)).si(x * a, x))
        }
        "thresholdedrelu" => {
            let a = a.unwrap_or(1.0);
            Box::new(move |x| x.gt(x.k(a)).si(x, x.k(0.0)))
        }
        "elu" => {
            let a = a.unwrap_or(1.0);
            Box::new(move |x| x.lt(x.k(0.0)).si(m::expm1(x) * a, x))
        }
        "celu" => {
            let a = a.unwrap_or(1.0);
            Box::new(move |x| x.max(x.k(0.0)) + x.k(0.0).min(m::expm1(x / x.k(a)) * a))
        }
        "selu" => {
            let (a, g) = (a.unwrap_or(1.673_263_192_176_818_8), b.unwrap_or(1.050_701_022_148_132_3));
            Box::new(move |x| x.gt(x.k(0.0)).si(x, m::expm1(x) * a) * g)
        }
        "swish" => {
            let a = a.unwrap_or(1.0);
            Box::new(move |x| x * m::sigmoide(x * a))
        }
        "softsign" => Box::new(|x| x / (x.abs() + 1.0)),
        "softplus" => Box::new(m::softplus),
        _ => return None,
    })
}

fn activacion(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let n = o.quien();
    let dt = t.dt;
    if n == "Shrink" {
        let (l, b) = (o.real("lambd", 0.5), o.real("bias", 0.0));
        return uno(mapa(o, dt, &[&t], move |v| {
            let x = v[0];
            let y = if x.ty().flotante() { x } else { x.como(Ty::F64) };
            let c = y.k(0.0);
            y.lt(y.k(-l)).si(y + b, y.gt(y.k(l)).si(y - b, c)).satura(x.ty())
        })?);
    }
    necesita(o, &t, dt.es_flotante())?;
    let r = |k: &str| if o.attr(k).is_some() { Some(o.real(k, 0.0)) } else { None };
    let f = if n == "Gelu" {
        let tang = match o.texto("approximate", "none").as_str() {
            "none" => false,
            "tanh" => true,
            s => return Err(o.falta(format!("`approximate` = `{s}` no existe"))),
        };
        Box::new(move |x| m::gelu(x, tang))
    } else {
        let b = if n == "Selu" { r("gamma") } else { r("beta") };
        activa(if n == "Silu" { "swish" } else { &n }, r("alpha"), b).ok_or_else(|| o.falta("activación desconocida"))?
    };
    uno(mapa(o, dt, &[&t], move |v| f(v[0]))?)
}

fn glu(o: &mut Op) -> R<Vec<Val>> {
    let (a, b) = (o.t(0)?, o.t(1)?);
    if a.forma != b.forma {
        return Err(o.falta(format!("las dos entradas tienen que tener la misma forma, y son {:?} y {:?}", a.forma, b.forma)));
    }
    let tang = o.texto("approximate", "none") == "tanh";
    let alfa = o.real("alpha", 1.0);
    let ge = o.quien() == "GeGLU";
    uno(mapa(o, a.dt, &[&a, &b], move |v| if ge { m::gelu(v[0], tang) } else { v[0] * m::sigmoide(v[0] * alfa) } * v[1])?)
}

/// Resto con el signo del divisor, como en Python. Un divisor cero atrapa.
fn modulo(a: Ex, b: Ex) -> Ex {
    if !a.ty().signo() {
        return a % b;
    }
    // `MIN % -1` atraparía; con divisor ±1 el resto es cero.
    let menos = b.igual(b.k(-1.0));
    let r = a % menos.si(b.k(1.0), b);
    let c = r.k(0.0);
    (r.distinto(c) & r.lt(c).distinto(b.lt(c))).si(r + b, r)
}

fn binaria(o: &mut Op) -> R<Vec<Val>> {
    let (a, b) = (o.t(0)?, o.t(1)?);
    let n = o.quien();
    let dt = a.dt;
    if n == "Pow" {
        let (ta, tb) = (a.ty(), b.ty());
        return uno(mapa(o, dt, &[&a, &b], move |v| match (ta.flotante(), tb.flotante()) {
            (true, _) => {
                let y = v[1];
                m::pow(v[0], y.como(ta))
            }
            (false, true) => m::pow(v[0].como(Ty::F64), v[1].como(Ty::F64)).satura(ta),
            (false, false) => potencia(v[0], v[1]),
        })?);
    }
    if a.dt != b.dt {
        return Err(o.falta(format!("los dos tensores tienen que ser del mismo tipo, y son {} y {}", a.dt.nombre(), b.dt.nombre())));
    }
    let f: Box<dyn Fn(Ex, Ex) -> Ex> = match n.as_str() {
        "Add" => Box::new(|a, b| a + b),
        "Sub" => Box::new(|a, b| a - b),
        "Mul" => Box::new(|a, b| a * b),
        "Div" => Box::new(|a, b| a / b),
        "And" | "BitwiseAnd" => Box::new(|a, b| a & b),
        "Or" | "BitwiseOr" => Box::new(|a, b| a | b),
        "Xor" | "BitwiseXor" => Box::new(|a, b| a ^ b),
        "PRelu" => Box::new(|a, b| a.lt(a.k(0.0)).si(a * b, a)),
        "BitShift" => {
            let izq = match o.texto("direction", "").as_str() {
                "LEFT" => true,
                "RIGHT" => false,
                s => return Err(o.falta(format!("`direction` = `{s}` no existe"))),
            };
            // Fuera de `0..bits` solo queda lo que entra por el lado: ceros, o el signo.
            Box::new(move |a, b| {
                let n = ki(b.ty(), i128::from(b.ty().bits()));
                let ok = if b.ty().signo() { b.ge(b.k(0.0)) & b.lt(n) } else { b.lt(n) };
                let c = a.k(0.0);
                let resto = if !izq && a.ty().signo() { a.lt(c).si(a.k(-1.0), c) } else { c };
                ok.si(a.bin(if izq { Bin::Shl } else { Bin::Shr }, b), resto)
            })
        }
        _ => {
            let resto_c = o.int("fmod", 0) != 0;
            if dt.es_flotante() && !resto_c {
                Box::new(|a, b| {
                    let (r, c) = (a % b, a.k(0.0));
                    let ajusta = (r.lt(c) & b.gt(c)) | (r.gt(c) & b.lt(c));
                    r.igual(c).si(b.lt(c).si(a.k(-0.0), c), ajusta.si(r + b, r))
                })
            } else if resto_c {
                Box::new(|a, b| if a.ty().signo() { a % b.igual(b.k(-1.0)).si(b.k(1.0), b) } else { a % b })
            } else {
                Box::new(modulo)
            }
        }
    };
    let logica = matches!(n.as_str(), "And" | "Or" | "Xor");
    if logica != (dt == Dt::Bool) || matches!(n.as_str(), "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "BitShift") && dt.es_flotante() {
        return Err(o.falta(format!("no se define para {}", dt.nombre())));
    }
    uno(mapa(o, dt, &[&a, &b], move |v| f(v[0], v[1]))?)
}

/// `a^b` con enteros, por cuadrados. Un exponente negativo da 0, salvo con base ±1.
fn potencia(a: Ex, b: Ex) -> Ex {
    if let Some(e) = b.cte()
        && (0..64).contains(&e)
    {
        let (mut r, mut p, mut e) = (a.k(1.0), a, e);
        while e > 0 {
            if e & 1 == 1 {
                r = r * p;
            }
            p = p * p;
            e >>= 1;
        }
        return r;
    }
    let bits = b.ty().bits() - u32::from(b.ty().signo());
    let (mut r, mut p) = (a.k(1.0), a);
    for i in 0..bits.min(6) {
        let bit = (b.shr(i) & b.k(1.0)).distinto(b.k(0.0));
        r = bit.si(r * p, r);
        p = p * p;
    }
    // A partir de 64 solo no se desborda con 0, 1 y −1.
    let (c, u) = (a.k(0.0), a.k(1.0));
    let par = (b & b.k(1.0)).igual(b.k(0.0));
    let chica = if a.ty().signo() { a.igual(a.k(-1.0)).si(par.si(u, a), a.igual(u).si(u, c)) } else { a.igual(u).si(u, c) };
    if b.ty().signo() { (b.lt(b.k(0.0)) | b.ge(b.k(64.0))).si(chica, r) } else { b.ge(b.k(64.0)).si(chica, r) }
}

fn compara(o: &mut Op) -> R<Vec<Val>> {
    if let (Fuente::Textos(a), Fuente::Textos(b)) = (&o.t(0)?.f, &o.t(1)?.f)
        && o.quien() == "Equal"
    {
        // Los textos son constantes: se comparan ya. Primero se numeran los distintos.
        let mut v: Vec<&Vec<u8>> = a.iter().chain(b.iter()).collect();
        v.sort_unstable();
        v.dedup();
        let nums = |t: &[Vec<u8>]| t.iter().map(|x| v.binary_search(&x).unwrap() as i64).collect::<Vec<_>>();
        let (x, y) = (o.cx.em.cte_i64(o.t(0)?.forma.to_vec(), &nums(a)), o.cx.em.cte_i64(o.t(1)?.forma.to_vec(), &nums(b)));
        let r = mapa(o, Dt::Bool, &[&x, &y], |v| v[0].igual(v[1]))?;
        return uno(o.cx.em.resuelve(&r)?);
    }
    let c = match o.quien().as_str() {
        "Equal" => Cmp::Eq,
        "Greater" => Cmp::Gt,
        "GreaterOrEqual" => Cmp::Ge,
        "Less" => Cmp::Lt,
        _ => Cmp::Le,
    };
    let (a, b) = (o.t(0)?, o.t(1)?);
    if a.dt != b.dt {
        return Err(o.falta(format!("los dos tensores tienen que ser del mismo tipo, y son {} y {}", a.dt.nombre(), b.dt.nombre())));
    }
    uno(mapa(o, Dt::Bool, &[&a, &b], move |v| v[0].cmp(c, v[1]))?)
}

fn varias(o: &mut Op) -> R<Vec<Val>> {
    let n = o.quien();
    let ts = (0..o.ent.len()).map(|i| o.t(i)).collect::<R<Vec<_>>>()?;
    let dt = ts.first().ok_or_else(|| o.falta("hace falta al menos una entrada"))?.dt;
    if ts.iter().any(|t| t.dt != dt) {
        return Err(o.falta("todas las entradas tienen que ser del mismo tipo"));
    }
    let r: Vec<&Tensor> = ts.iter().collect();
    uno(mapa(o, dt, &r, move |v| {
        let f: fn(Ex, Ex) -> Ex = match n.as_str() {
            "Max" => |a, b| extremo(a, b, true),
            "Min" => |a, b| extremo(a, b, false),
            _ => |a, b| a + b,
        };
        let s = v[1..].iter().fold(v[0], |a, &b| f(a, b));
        if n == "Mean" { s / s.k(v.len() as f64) } else { s }
    })?)
}

/// Mayor o menor de dos; un NaN gana siempre, como en numpy.
pub fn extremo(a: Ex, b: Ex, mayor: bool) -> Ex {
    let r = if mayor { a.max(b) } else { a.min(b) };
    if a.ty().flotante() { a.es_nan().si(a, b.es_nan().si(b, r)) } else { r }
}

fn es_inf(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let (n, p) = (o.int("detect_negative", 1) != 0, o.int("detect_positive", 1) != 0);
    if t.dt.es_minifloat() {
        return uno(mapa(o, Dt::Bool, &[&t], |_| super::expr::no())?);
    }
    uno(mapa(o, Dt::Bool, &[&t], move |v| {
        let (x, c) = (v[0], v[0].k(0.0));
        match (n, p) {
            (true, true) => x.un(Un::EsInf),
            (true, false) => x.un(Un::EsInf) & x.lt(c),
            (false, true) => x.un(Un::EsInf) & x.gt(c),
            _ => super::expr::no(),
        }
    })?)
}

fn es_nan(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let dt = t.dt;
    uno(mapa(o, Dt::Bool, &[&t], move |v| if dt.es_minifloat() { mini_a_f32(dt, v[0]).es_nan() } else { v[0].es_nan() })?)
}

fn donde(o: &mut Op) -> R<Vec<Val>> {
    let (c, a, b) = (o.t(0)?, o.t(1)?, o.t(2)?);
    if a.dt != b.dt || c.dt != Dt::Bool {
        return Err(o.falta("la condición tiene que ser `bool`, y los otros dos, del mismo tipo"));
    }
    uno(mapa(o, a.dt, &[&c, &a, &b], |v| v[0].si(v[1], v[2]))?)
}

fn recorta(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let (mut lo, mut hi) = (o.opt(1)?, o.opt(2)?);
    // Hasta la versión 6 los límites eran atributos.
    for (k, l) in [("min", &mut lo), ("max", &mut hi)] {
        if l.is_none() && o.attr(k).is_some() {
            let x = o.real(k, 0.0);
            *l = Some(o.cx.em.vago(t.dt, vec![], move |_| k_de(t.dt, x)));
        }
    }
    let t = o.t(0)?;
    let mut ts = vec![&t];
    let (a, b) = (lo.is_some(), hi.is_some());
    ts.extend(lo.iter());
    ts.extend(hi.iter());
    uno(mapa(o, t.dt, &ts, move |v| {
        let mut x = v[0];
        if a {
            x = x.lt(v[1]).si(v[1], x);
        }
        if b {
            let h = v[1 + usize::from(a)];
            x = x.gt(h).si(h, x);
        }
        x
    })?)
}

pub fn k_de(dt: Dt, x: f64) -> Ex {
    k(ty_cuenta(dt), x)
}

// ----- Conversiones ---------------------------------------------------------------------------

/// Exponente, mantisa y sesgo de los flotantes pequeños, y si tienen infinito y −0.
struct Mini {
    e: u32,
    m: u32,
    sesgo: i32,
    inf: bool,
    fnuz: bool,
    maximo: u32,
}

fn mini(dt: Dt) -> Mini {
    let (e, m, sesgo, inf, fnuz, maximo) = match dt {
        Dt::F8E4M3Fn => (4, 3, 7, false, false, 0x7e),
        Dt::F8E4M3Fnuz => (4, 3, 8, false, true, 0x7f),
        Dt::F8E5M2 => (5, 2, 15, true, false, 0x7b),
        Dt::F8E5M2Fnuz => (5, 2, 16, false, true, 0x7f),
        _ => (2, 1, 1, false, false, 0x7),
    };
    Mini { e, m, sesgo, inf, fnuz, maximo }
}

pub fn mini_a_f32(dt: Dt, x: Ex) -> Ex {
    let b = x.como(Ty::U32);
    let nan = cte(Ty::F32, 0x7fc0_0000);
    if dt == Dt::F8E8M0 {
        // Solo exponente: `2^(x − 127)`.
        let r = x.igual(x.k(0.0)).si(cte(Ty::F32, 0x0040_0000), b.shl(23).de_bits(Ty::F32));
        return x.igual(x.k(255.0)).si(nan, r);
    }
    let f = mini(dt);
    let w = f.e + f.m;
    let mag = b & b.k(f64::from((1u32 << w) - 1));
    let exp = mag.shr(f.m);
    // Normales: se mueve la mantisa y se cambia el sesgo. Subnormales: un entero por una escala.
    let normal = (mag.shl(23 - f.m) + b.k(f64::from((127 - f.sesgo) << 23))).de_bits(Ty::F32);
    let sub = mag.como(Ty::F32) * 2f64.powi(1 - f.sesgo - f.m as i32);
    let r = exp.igual(exp.k(0.0)).si(sub, normal);
    let signo = b.shr(w) & b.k(1.0);
    let raro = match dt {
        Dt::F8E4M3Fn => mag.igual(b.k(127.0)).si(nan, r),
        Dt::F8E5M2 => mag.gt(b.k(124.0)).si(nan, mag.igual(b.k(124.0)).si(cte(Ty::F32, 0x7f80_0000), r)),
        _ => r,
    };
    let r = signo.distinto(b.k(0.0)).si(-raro, raro);
    if f.fnuz { x.igual(x.k(128.0)).si(nan, r) } else { r }
}

/// De `f32` a un flotante pequeño, al más cercano y en el empate al par.
pub fn f32_a_mini(dt: Dt, x: Ex, satura: bool) -> Ex {
    let b = x.a_bits();
    if dt == Dt::F8E8M0 {
        // Potencia de dos más cercana, hacia arriba en el empate, según `round_mode`.
        return e8m0(x, "up", satura);
    }
    let f = mini(dt);
    let a = x.abs();
    let w = f.e + f.m;
    // El exponente del menor normal decide la unidad con la que se redondea.
    let minimo = 1 - f.sesgo;
    let eb = (a.a_bits().shr(23)).como(Ty::I32) - ki(Ty::I32, 127);
    let e = eb.max(ki(Ty::I32, i128::from(minimo)));
    let esc = (ki(Ty::I32, 127 + i128::from(f.m)) - e).como(Ty::U32).shl(23).de_bits(Ty::F32);
    // Los muy grandes ya se tratan aparte: que la escala no se salga.
    let q = m::redondea_par(a * esc).satura(Ty::I32);
    let sub = (e - ki(Ty::I32, i128::from(minimo))).shl(f.m);
    // `q` lleva el uno implícito: sumarlo pasa solo al exponente siguiente si hace falta.
    let mag = (q + sub).como(Ty::U32);
    let tope = f.maximo;
    let mayor = decodifica(dt, cte(Ty::U8, u64::from(tope)));
    let _ = mayor;
    let pasa = mag.gt(b.k(f64::from(tope))) | a.ge(x.k(1e30));
    let nan = match dt {
        Dt::F8E4M3Fn => 0x7f,
        Dt::F8E5M2 => 0x7e,
        Dt::F4E2M1 => 0x7,
        _ => 0x80,
    };
    let fuera = if satura || dt == Dt::F4E2M1 { tope } else if f.inf { 0x7c } else { nan };
    let r = pasa.si(b.k(f64::from(fuera)), mag);
    let s = b.shr(31).shl(w);
    // Sin −0, el cero no lleva signo; y el NaN de los `fnuz` es justo el −0.
    let con = if f.fnuz { r.igual(r.k(0.0)).si(r, if fuera == 0x80 { pasa.si(r, r | s) } else { r | s }) } else { r | s };
    let n = if f.fnuz { b.k(128.0) } else { b.k(f64::from(nan)) | s };
    x.es_nan().si(n, con).como(Ty::U8)
}

pub fn e8m0(x: Ex, modo: &str, satura: bool) -> Ex {
    let b = x.a_bits();
    let e = b.shr(23) & b.k(255.0);
    let m_ = b & b.k(f64::from(0x7f_ffff));
    let c = b.k(0.0);
    // Los subnormales de `f32` valen 2^−127 (0) o 2^−126 (1).
    let sube = match modo {
        "down" => super::expr::no(),
        "up" => m_.gt(c),
        _ => m_.ge(b.k(f64::from(0x40_0000))) & (m_.gt(b.k(f64::from(0x40_0000))) | e.gt(c) | m_.gt(c)),
    };
    let sube = if modo == "up" { e.igual(c).si(m_.gt(b.k(f64::from(0x40_0000))), sube) } else { sube };
    let r = sube.si(e + 1.0, e);
    let tope = if satura { b.k(254.0) } else { b.k(255.0) };
    let r = r.gt(b.k(254.0)).si(tope, r);
    (x.es_nan() | x.lt(x.k(0.0))).si(b.k(255.0), r).como(Ty::U8)
}

/// Un elemento de `a` convertido a `b`.
pub fn pasa(a: Dt, b: Dt, x: Ex, satura: bool, modo: &str) -> Ex {
    if a == b {
        return x;
    }
    let x = if a.es_minifloat() { mini_a_f32(a, x) } else { x };
    if b.es_minifloat() {
        let y = if x.ty() == Ty::Bool { x.como(Ty::U8).como(Ty::F32) } else { x.como(Ty::F32) };
        return if b == Dt::F8E8M0 { e8m0(y, modo, satura) } else { f32_a_mini(b, y, satura) };
    }
    let t = ty_cuenta(b);
    match b {
        Dt::Bool => x.distinto(x.k(0.0)),
        // Los de menos de 8 bits se quedan con los bits de abajo.
        Dt::I4 | Dt::I2 | Dt::U4 | Dt::U2 => {
            let y = if x.ty().flotante() { x.satura(Ty::I32) } else { x };
            redondea(b, y.como(t))
        }
        _ if x.ty().flotante() && !t.flotante() => x.satura(t),
        _ if x.ty() == Ty::Bool && t.flotante() => x.si(k(t, 1.0), k(t, 0.0)),
        _ => x.como(t),
    }
}

fn convierte(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let a = if o.quien() == "CastLike" { o.t(1)?.dt } else { Dt::de(o.hay_int("to").ok_or_else(|| o.falta("falta `to`"))?)? };
    if t.dt == a {
        return uno(t);
    }
    if a == Dt::Texto || t.dt == Dt::Texto {
        return textos(o, &t, a);
    }
    let (de, sat, modo) = (t.dt, o.int("saturate", 1) != 0, o.texto("round_mode", "up"));
    uno(mapa(o, a, &[&t], move |v| pasa(de, a, v[0], sat, &modo))?)
}

fn textos(o: &mut Op, t: &Tensor, a: Dt) -> R<Vec<Val>> {
    let super::Fuente::Textos(v) = &t.f else {
        return Err(o.falta("convertir números en textos todavía no se admite"));
    };
    let ty = super::ty_guarda(a);
    let bits = v
        .iter()
        .map(|s| {
            let s = String::from_utf8_lossy(s);
            let s = s.trim();
            let x: f64 = match s.to_ascii_lowercase().trim_start_matches('+') {
                "inf" | "infinity" => f64::INFINITY,
                "-inf" | "-infinity" => f64::NEG_INFINITY,
                "nan" => f64::NAN,
                l => l.parse().map_err(|_| o.falta(format!("`{s}` no es un número")))?,
            };
            if !ty.flotante()
                && a != Dt::Bf16
                && let Ok(i) = s.parse::<i128>()
            {
                return Ok(super::expr::de_i128(ty, i));
            }
            if a == Dt::Bf16 {
                let e = super::emite::codifica(a, k(Ty::F32, x));
                return Ok(e.bits_cte().unwrap());
            }
            Ok(super::expr::de_f64(ty, x))
        })
        .collect::<R<Vec<u64>>>()?;
    uno(o.cx.em.constante(a, t.forma.to_vec(), bits))
}

fn bits(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let a = Dt::de(o.hay_int("to").ok_or_else(|| o.falta("falta `to`"))?)?;
    let (g, h) = (super::ty_guarda(t.dt), super::ty_guarda(a));
    let ancho = |d: Dt| if matches!(d, Dt::U4 | Dt::I4 | Dt::F4E2M1) { 4 } else if matches!(d, Dt::U2 | Dt::I2) { 2 } else { super::ty_guarda(d).bits() };
    if ancho(t.dt) != ancho(a) {
        return Err(o.falta(format!("{} y {} no ocupan lo mismo", t.dt.nombre(), a.nombre())));
    }
    let de = t.dt;
    uno(mapa(o, a, &[&t], move |v| {
        let x = super::emite::codifica(de, v[0]);
        let b = if g.flotante() { x.a_bits() } else { x.como(g.uint()) };
        decodifica(a, if h.flotante() { b.de_bits(h) } else { b.como(h) })
    })?)
}

