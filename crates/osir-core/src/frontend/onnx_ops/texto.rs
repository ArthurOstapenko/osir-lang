//! Textos. Tienen que conocerse al importar: al ejecutar solo hay números.

use super::emite::{Fuente, Tensor, producto};
use super::expr::{Ty, k, lin, u};
use super::modelo::{Attr, Dt};
use super::{Hace, Op, R, Val, uno};
use std::collections::HashMap;
use std::rc::Rc;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "StringConcat" => |o| {
            let ((a, x), (b, y)) = (textos(o, 0)?, textos(o, 1)?);
            let f = o.difunde(&[&a, &b])?;
            let r = super::modelo::elementos(&f)?;
            let v = (0..r).map(|i| [&x[donde(&a.forma, &f, i)][..], &y[donde(&b.forma, &f, i)][..]].concat()).collect();
            uno(da(o, f, v))
        },
        "StringNormalizer" => normaliza,
        "StringSplit" => parte,
        "RegexFullMatch" => |o| {
            let (t, v) = textos(o, 0)?;
            let p = Patron::nuevo(&o.texto("pattern", "")).map_err(|e| o.falta(format!("la expresión no vale: {e}")))?;
            let r = v.iter().map(|x| u64::from(p.casa(&String::from_utf8_lossy(x)))).collect();
            uno(o.cx.em.constante(Dt::Bool, t.forma.to_vec(), r))
        },
        "TfIdfVectorizer" => cuenta_grupos,
        _ => return None,
    })
}

type Textos = Rc<Vec<Vec<u8>>>;

fn textos(o: &Op, i: usize) -> R<(Tensor, Textos)> {
    let t = o.t(i)?;
    match &t.f {
        Fuente::Textos(v) => Ok((t.clone(), v.clone())),
        _ => Err(o.falta(format!("la entrada {i} tiene que ser de textos"))),
    }
}

fn da(o: &Op, forma: Vec<u64>, v: Vec<Vec<u8>>) -> Tensor {
    o.cx.em.tensor(Dt::Texto, forma, Fuente::Textos(Rc::new(v)))
}

/// El elemento de un tensor de forma `f` que toca en la posición `i` de la forma común `g`.
fn donde(f: &[u64], g: &[u64], mut i: u64) -> usize {
    let (mut r, mut paso) = (0, 1);
    for k in (0..g.len()).rev() {
        let c = i % g[k];
        i /= g[k];
        if let Some(q) = (k + f.len()).checked_sub(g.len()) {
            if f[q] != 1 {
                r += c * paso;
            }
            paso *= f[q];
        }
    }
    r as usize
}

fn normaliza(o: &mut Op) -> R<Vec<Val>> {
    let (t, v) = textos(o, 0)?;
    if !(t.r() == 1 || t.r() == 2 && t.forma[0] == 1) {
        return Err(o.falta(format!("la forma {:?} tiene que ser [C] o [1, C]", t.forma)));
    }
    let igual = o.int("is_case_sensitive", 0) != 0;
    let baja = |s: &[u8]| String::from_utf8_lossy(s).to_lowercase();
    let paradas: Vec<Vec<u8>> = if let Some(Attr::Ss(v)) = o.attr("stopwords") { v.clone() } else { vec![] };
    let bajas: Vec<String> = paradas.iter().map(|p| baja(p)).collect();
    let caso = o.texto("case_change_action", "NONE");
    let mut r: Vec<Vec<u8>> = v
        .iter()
        .filter(|x| if igual { !paradas.contains(x) } else { !bajas.contains(&baja(x)) })
        .map(|x| match caso.as_str() {
            "LOWER" => baja(x).into_bytes(),
            "UPPER" => String::from_utf8_lossy(x).to_uppercase().into_bytes(),
            _ => x.clone(),
        })
        .collect();
    if r.is_empty() {
        r.push(vec![]);
    }
    let n = r.len() as u64;
    uno(da(o, if t.r() == 1 { vec![n] } else { vec![1, n] }, r))
}

fn parte(o: &mut Op) -> R<Vec<Val>> {
    let (t, v) = textos(o, 0)?;
    let (sep, max) = (o.texto("delimiter", ""), o.hay_int("maxsplit").filter(|&m| m >= 0).map_or(usize::MAX, |m| m as usize));
    let trozos: Vec<Vec<String>> = v
        .iter()
        .map(|x| {
            let x = String::from_utf8_lossy(x);
            if !sep.is_empty() {
                return x.splitn(max.saturating_add(1), sep.as_str()).map(Into::into).collect();
            }
            let (mut r, mut s) = (Vec::new(), x.trim_start());
            while !s.is_empty() {
                let fin = if r.len() == max { None } else { s.find(char::is_whitespace) };
                let (a, b) = s.split_at(fin.unwrap_or(s.len()));
                r.push(a.to_string());
                s = b.trim_start();
            }
            r
        })
        .collect();
    let n = trozos.iter().map(Vec::len).max().unwrap_or(0);
    let mut f = t.forma.to_vec();
    let cuantos = o.cx.em.cte_i64(f.clone(), &trozos.iter().map(|x| x.len() as i64).collect::<Vec<_>>());
    f.push(n as u64);
    let v = trozos.into_iter().flat_map(|mut x| {
        x.resize(n, String::new());
        x.into_iter().map(String::into_bytes)
    });
    let y = da(o, f, v.collect());
    Ok(vec![Val::T(y), Val::T(cuantos)])
}

// ----- Grupos de palabras ------------------------------------------------------------------------

fn cuenta_grupos(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    if t.r() == 0 || t.r() > 2 {
        return Err(o.falta(format!("la forma {:?} tiene que ser [C] o [N, C]", t.forma)));
    }
    let lista = |k: &str| o.ints(k).ok_or_else(|| o.falta(format!("falta `{k}`")));
    let (inis, sitios) = (lista("ngram_counts")?, lista("ngram_indexes")?);
    let (nmin, nmax, salta) = (o.int("min_gram_length", 0), o.int("max_gram_length", 0), o.int("max_skip_count", 0));
    let modo = o.texto("mode", "TF");
    if nmin < 1 || nmax < nmin || salta < 0 || nmax as usize > inis.len() || sitios.iter().any(|&i| !(0..1 << 32).contains(&i)) || !matches!(modo.as_str(), "TF" | "IDF" | "TFIDF") {
        return Err(o.falta("los atributos no van juntos"));
    }
    // Las palabras, como números: las que son textos, por orden de aparición.
    let mut ids: HashMap<Vec<u8>, i64> = HashMap::new();
    let bolsa: Vec<i64> = match (o.attr("pool_strings"), o.ints("pool_int64s")) {
        (Some(Attr::Ss(v)), _) if !v.is_empty() => {
            v.iter().map(|s| {
                let n = ids.len() as i64;
                *ids.entry(s.clone()).or_insert(n)
            }).collect()
        }
        (_, Some(v)) => v,
        _ => return Err(o.falta("falta la bolsa de grupos")),
    };
    // Por largo: los grupos ordenados y a qué salida suma cada uno.
    let mut grupos: Vec<Vec<(Vec<i64>, u64)>> = Vec::new();
    let mut q = 0;
    for n in 1..=inis.len() {
        let a = inis[n - 1];
        let b = inis.get(n).copied().unwrap_or(bolsa.len() as i64);
        if a < 0 || b < a || b > bolsa.len() as i64 || (b - a) % n as i64 != 0 {
            return Err(o.falta("`ngram_counts` no va con la bolsa"));
        }
        let mut v = Vec::new();
        for g in bolsa[a as usize..b as usize].chunks(n) {
            let s = *sitios.get(q).ok_or_else(|| o.falta("faltan índices de grupos"))?;
            v.push((g.to_vec(), s as u64));
            q += 1;
        }
        v.sort();
        v.dedup_by(|b, a| a.0 == b.0);
        grupos.push(v);
    }
    let sal = sitios.iter().max().map_or(0, |&m| m as u64 + 1);
    let pesos = match o.attr("weights") {
        Some(Attr::Fs(w)) if modo != "TF" => {
            if w.len() != sitios.len() {
                return Err(o.falta("tiene que haber un peso por grupo"));
            }
            // La definición da el peso `i` al grupo `i`, y la implementación de referencia, a la
            // salida `i`. Solo se admite si las dos cosas son la misma.
            if sitios.iter().enumerate().any(|(i, &s)| w[i] != *w.get(s as usize).unwrap_or(&f32::NAN)) {
                return Err(o.falta("`weights` se puede leer de dos maneras que aquí no dan lo mismo: por grupo o por salida"));
            }
            Some(w.clone())
        }
        _ => None,
    };
    let (filas, c) = if t.r() == 1 { (1, t.forma[0]) } else { (t.forma[0], t.forma[1]) };
    let forma = if t.r() == 1 { vec![sal] } else { vec![filas, sal] };
    let peso = |s: usize, x: f32| match (modo.as_str(), &pesos) {
        ("TF", _) | ("TFIDF", None) => x,
        ("IDF", w) => if x > 0.0 { w.as_ref().map_or(1.0, |w| w[s]) } else { 0.0 },
        (_, Some(w)) => x * w[s],
        _ => x,
    };
    let datos: Option<Vec<i64>> = match &t.f {
        Fuente::Textos(v) => Some(v.iter().map(|s| ids.get(s).copied().unwrap_or(-1)).collect()),
        _ => t.enteros(),
    };
    let saltos = |n: usize| if n == 1 { 1 } else { salta as u64 + 1 };
    if let Some(d) = datos {
        let mapa: Vec<HashMap<&[i64], u64>> = grupos.iter().map(|g| g.iter().map(|x| (&x.0[..], x.1)).collect()).collect();
        let mut y = vec![0f32; (filas * sal) as usize];
        let mut g = Vec::new();
        for f in 0..filas {
            for n in nmin as usize..=nmax as usize {
                for s in 1..=saltos(n) {
                    for i in 0..c.saturating_sub(s * (n as u64 - 1)) {
                        g.clear();
                        g.extend((0..n as u64).map(|j| d[(f * c + i + j * s) as usize]));
                        if let Some(p) = mapa[n - 1].get(&g[..]) {
                            y[(f * sal + p) as usize] += 1.0;
                        }
                    }
                }
            }
        }
        let y = y.iter().enumerate().map(|(i, &x)| u64::from(peso(i % sal as usize, x).to_bits())).collect();
        return uno(o.cx.em.constante(Dt::F32, forma, y));
    }
    if producto(&forma) == 0 || c == 0 {
        return uno(super::control::ceros(o.cx, Dt::F32, forma));
    }
    if !matches!(t.dt, Dt::I32 | Dt::I64) {
        return Err(o.falta("la entrada tiene que ser de enteros o de textos"));
    }
    let t = o.cx.em.fijo(&t);
    let tablas: Vec<_> = grupos
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let n = i as u64 + 1;
            let k = g.len() as u64;
            let palabras = o.cx.em.cte_i64(vec![k, n], &g.iter().flat_map(|x| x.0.clone()).collect::<Vec<_>>());
            (palabras, o.cx.em.constante(Dt::U64, vec![k], g.iter().map(|x| x.1).collect()))
        })
        .collect();
    let h = o.cx.em.hueco(Ty::F32, filas * sal, None);
    let (mut hs, ()) = o.cx.em.guion(vec![h], |g, z| {
        g.por_filas(z[0], filas, |g, f, y| {
            g.veces(u(sal), &[], |g, i, _| {
                g.pon(y, i, k(Ty::F32, 0.0));
                vec![]
            });
            for n in nmin as u64..=nmax as u64 {
                let (palabras, sitio) = &tablas[n as usize - 1];
                let total = sitio.n();
                if total == 0 {
                    continue;
                }
                for s in 1..=saltos(n as usize) {
                    let Some(inicios) = c.checked_sub(s * (n - 1)).filter(|&x| x > 0) else { break };
                    g.veces(u(inicios), &[], |g, i, _| {
                        let v: Vec<_> = (0..n).map(|j| g.sea(t.lee_lin(lin([(f, c as i64), (i, 1)], (j * s) as i64)).como(Ty::I64))).collect();
                        // El primero que no va antes, por mitades.
                        let vueltas = u64::from(64 - total.leading_zeros());
                        let e = g.mientras(u(vueltas), &[u(0), u(total)], |g, _, e| {
                            let mitad = g.sea((e[0] + e[1]) / u(2));
                            let m2 = mitad.min(u(total - 1));
                            let mut antes = super::expr::no();
                            for j in (0..n).rev() {
                                let p = palabras.lee_co(&[m2, u(j)]);
                                antes = p.lt(v[j as usize]) | (p.igual(v[j as usize]) & antes);
                            }
                            let sigue = e[0].lt(e[1]);
                            let antes = g.sea(antes);
                            (sigue, vec![(sigue & antes).si(mitad + u(1), e[0]), (sigue & !antes).si(mitad, e[1])])
                        });
                        let p = e[0].min(u(total - 1));
                        let es = (0..n).fold(e[0].lt(u(total)), |a, j| a & palabras.lee_co(&[p, u(j)]).igual(v[j as usize]));
                        g.si(
                            es,
                            |g| {
                                let d = sitio.lee_lin(p).min(u(sal - 1));
                                let x = g.lee(y, d);
                                g.pon(y, d, x + 1.0);
                                vec![]
                            },
                            |_| vec![],
                        );
                        vec![]
                    });
                }
            }
        });
    });
    let f = o.cx.em.cierra(hs.pop().unwrap());
    let y = o.cx.em.tensor(Dt::F32, forma.clone(), f);
    if modo == "TF" || (modo == "TFIDF" && pesos.is_none()) {
        return uno(y);
    }
    let w = pesos.unwrap_or_else(|| vec![1.0; sal as usize]);
    let w = o.cx.em.constante(Dt::F32, vec![sal], (0..sal as usize).map(|i| u64::from(w.get(i).copied().unwrap_or(0.0).to_bits())).collect());
    let idf = modo == "IDF";
    uno(o.cx.em.vago(Dt::F32, forma, move |ix| {
        let (x, w) = (y.lee(ix), w.lee_difunde(ix));
        if idf { x.gt(x.k(0.0)).si(w, x.k(0.0)) } else { x * w }
    }))
}

// ----- Expresiones regulares ---------------------------------------------------------------------

/// Lo que admite RE2 y hace falta para saber si una expresión casa con un texto entero. No vuelve
/// atrás: lleva a la vez todos los caminos posibles, así que tarda en proporción al texto.
struct Patron {
    prog: Vec<Paso>,
}

#[derive(Clone, Debug)]
enum Paso {
    /// Un carácter de estos intervalos (o de ninguno, si es al revés).
    Uno(Vec<(u32, u32)>, bool),
    Salta(usize),
    Parte(usize, usize),
    Cumple(Donde),
    Fin,
}

#[derive(Clone, Copy, Debug)]
enum Donde {
    Inicio,
    Final,
    InicioLinea,
    FinalLinea,
    Borde,
    NoBorde,
}

#[derive(Clone, Copy, Default)]
struct Modos {
    igual: bool,
    lineas: bool,
    punto: bool,
}

#[derive(Clone)]
enum Nodo {
    Nada,
    Uno(Vec<(u32, u32)>, bool),
    Cumple(Donde),
    Seguidos(Vec<Nodo>),
    Alguno(Vec<Nodo>),
    Veces(Box<Nodo>, u32, Option<u32>),
}

/// Hasta cuántos pasos puede tener un programa.
const PASOS: usize = 1 << 20;

struct Lector<'a> {
    s: std::iter::Peekable<std::str::Chars<'a>>,
    m: Modos,
    hondo: u32,
}

const DIGITO: &[(u32, u32)] = &[(48, 57)];
const LETRA: &[(u32, u32)] = &[(48, 57), (65, 90), (95, 95), (97, 122)];
const HUECO: &[(u32, u32)] = &[(9, 10), (12, 13), (32, 32)];

/// Lo que no está en unos intervalos.
fn sin(v: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut v = v.to_vec();
    v.sort_unstable();
    let (mut r, mut a) = (Vec::new(), 0);
    for (x, y) in v {
        if x > a {
            r.push((a, x - 1));
        }
        a = a.max(y + 1);
    }
    r.push((a, 0x10_ffff));
    r
}

impl Lector<'_> {
    fn come(&mut self, c: char) -> bool {
        self.s.next_if_eq(&c).is_some()
    }

    fn alternativas(&mut self) -> R<Nodo> {
        self.hondo += 1;
        if self.hondo > 200 {
            return Err("demasiados paréntesis".into());
        }
        let m = self.m;
        let mut v = vec![self.seguidos()?];
        while self.come('|') {
            v.push(self.seguidos()?);
        }
        self.m = m;
        self.hondo -= 1;
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Nodo::Alguno(v) })
    }

    fn seguidos(&mut self) -> R<Nodo> {
        let mut v = Vec::new();
        while let Some(&c) = self.s.peek() {
            if c == '|' || c == ')' {
                break;
            }
            if c == '\\' && self.s.clone().nth(1) == Some('Q') {
                // Todo literal hasta `\E`; lo que venga después repite solo el último.
                self.s.next(); self.s.next();
                while let Some(c) = self.s.next() {
                    if c == '\\' && self.come('E') {
                        break;
                    }
                    v.push(self.letra(c));
                }
                if let Some(a) = v.pop() {
                    v.push(self.veces(a)?);
                }
                continue;
            }
            let a = self.atomo()?;
            v.push(self.veces(a)?);
        }
        Ok(Nodo::Seguidos(v))
    }

    fn veces(&mut self, mut a: Nodo) -> R<Nodo> {
        let mut ya = false;
        loop {
            let (min, max) = match self.s.peek() {
                Some('*') => (0, None),
                Some('+') => (1, None),
                Some('?') => (0, Some(1)),
                Some('{') => {
                    // Si no es `{n}`, `{n,}` o `{n,m}`, la llave es un carácter más.
                    let t: String = self.s.clone().skip(1).take_while(|&c| c != '}').take(12).collect();
                    let cierra = self.s.clone().nth(t.chars().count() + 1) == Some('}');
                    let n = |x: &str| if x.len() <= 6 && !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit()) { x.parse::<u32>().ok() } else { None };
                    let r = match t.split_once(',') {
                        None => n(&t).map(|a| (a, Some(a))),
                        Some((a, "")) => n(a).map(|a| (a, None)),
                        Some((a, b)) => n(a).zip(n(b)).map(|(a, b)| (a, Some(b))),
                    };
                    match r.filter(|_| cierra) {
                        Some((a, b)) if a > 1000 || b.is_some_and(|b| b > 1000 || b < a) => return Err(format!("la repetición {{{t}}} no vale")),
                        Some(r) => {
                            (0..=t.chars().count()).for_each(|_| {
                                self.s.next();
                            });
                            r
                        }
                        None => return Ok(a),
                    }
                }
                _ => return Ok(a),
            };
            if ya {
                return Err("dos repeticiones seguidas".into());
            }
            ya = true;
            self.s.next();
            // Que prefiera más o menos da igual: aquí casa el texto entero o no casa.
            self.come('?');
            a = Nodo::Veces(Box::new(a), min, max);
        }
    }

    fn letra(&self, c: char) -> Nodo {
        let mut v = vec![(c as u32, c as u32)];
        self.pliega(&mut v);
        Nodo::Uno(v, false)
    }

    /// Sin distinguir mayúsculas, entran también las parejas de cada letra.
    fn pliega(&self, v: &mut Vec<(u32, u32)>) {
        if !self.m.igual {
            return;
        }
        for (a, b) in v.clone() {
            for c in (a..=b.min(a.saturating_add(0x3000))).filter_map(char::from_u32) {
                for d in c.to_lowercase().chain(c.to_uppercase()) {
                    v.push((d as u32, d as u32));
                }
            }
        }
    }

    fn atomo(&mut self) -> R<Nodo> {
        Ok(match self.s.next().unwrap() {
            '.' => Nodo::Uno(if self.m.punto { vec![] } else { vec![(10, 10)] }, true),
            '^' => Nodo::Cumple(if self.m.lineas { Donde::InicioLinea } else { Donde::Inicio }),
            '$' => Nodo::Cumple(if self.m.lineas { Donde::FinalLinea } else { Donde::Final }),
            '[' => self.clase()?,
            '(' => return self.grupo(),
            '\\' => return self.escapado(),
            c @ ('*' | '+' | '?') => return Err(format!("`{c}` no tiene nada que repetir")),
            c => self.letra(c),
        })
    }

    fn grupo(&mut self) -> R<Nodo> {
        let fuera = self.m;
        if self.come('?') {
            if self.come('P') || self.s.peek() == Some(&'<') {
                if !self.come('<') {
                    return Err("grupo con nombre mal escrito".into());
                }
                let mut n = 0;
                while self.s.next_if(|c| c.is_alphanumeric() || *c == '_').is_some() {
                    n += 1;
                }
                if n == 0 || !self.come('>') {
                    return Err("grupo con nombre mal escrito".into());
                }
            } else {
                let mut si = true;
                loop {
                    match self.s.next() {
                        Some('-') if si => si = false,
                        Some('i') => self.m.igual = si,
                        Some('m') => self.m.lineas = si,
                        Some('s') => self.m.punto = si,
                        Some('U') => {}
                        Some(':') => break,
                        // Vale hasta que se cierre el grupo de fuera.
                        Some(')') => return Ok(Nodo::Nada),
                        _ => return Err("grupo que RE2 no admite".into()),
                    }
                }
            }
        }
        let r = self.alternativas()?;
        self.m = fuera;
        if self.come(')') { Ok(r) } else { Err("falta un paréntesis".into()) }
    }

    /// Un carácter escrito con barra, si es solo un carácter.
    fn caracter(&mut self, c: char) -> R<Option<char>> {
        Ok(Some(match c {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'f' => '\x0c',
            'v' => '\x0b',
            'a' => '\x07',
            'x' => {
                let t: String = if self.come('{') {
                    let t = std::iter::from_fn(|| self.s.next_if(|c| c.is_ascii_hexdigit())).collect();
                    if !self.come('}') {
                        return Err("`\\x{` sin cerrar".into());
                    }
                    t
                } else {
                    (0..2).filter_map(|_| self.s.next_if(|c| c.is_ascii_hexdigit())).collect()
                };
                u32::from_str_radix(&t, 16).ok().and_then(char::from_u32).ok_or("`\\x` mal escrito")?
            }
            '0'..='7' => {
                let mut n = c as u32 - 48;
                if c != '0' && !self.s.peek().is_some_and(|c| ('0'..='7').contains(c)) {
                    return Err("RE2 no admite volver a un grupo".into());
                }
                for _ in 0..2 {
                    if let Some(d) = self.s.next_if(|c| ('0'..='7').contains(c)) {
                        n = n * 8 + d as u32 - 48;
                    }
                }
                char::from_u32(n).ok_or("octal mal escrito")?
            }
            c if c.is_ascii_punctuation() || !c.is_ascii() => c,
            _ => return Ok(None),
        }))
    }

    /// `\d` y las demás clases con letra.
    fn con_letra(c: char) -> Option<Vec<(u32, u32)>> {
        Some(match c {
            'd' => DIGITO.to_vec(),
            'D' => sin(DIGITO),
            'w' => LETRA.to_vec(),
            'W' => sin(LETRA),
            's' => HUECO.to_vec(),
            'S' => sin(HUECO),
            _ => return None,
        })
    }

    fn escapado(&mut self) -> R<Nodo> {
        let c = self.s.next().ok_or("barra al final")?;
        if let Some(v) = Self::con_letra(c) {
            return Ok(Nodo::Uno(v, false));
        }
        Ok(match c {
            'A' => Nodo::Cumple(Donde::Inicio),
            'z' => Nodo::Cumple(Donde::Final),
            'b' => Nodo::Cumple(Donde::Borde),
            'B' => Nodo::Cumple(Donde::NoBorde),
            c => match self.caracter(c)? {
                Some(c) => self.letra(c),
                None => return Err(format!("`\\{c}` no está admitido")),
            },
        })
    }

    fn clase(&mut self) -> R<Nodo> {
        let al_reves = self.come('^');
        let mut v: Vec<(u32, u32)> = Vec::new();
        let mut primero = true;
        loop {
            let c = self.s.next().ok_or("falta `]`")?;
            if c == ']' && !primero {
                break;
            }
            primero = false;
            if c == '[' && self.s.peek() == Some(&':') {
                let t: String = self.s.clone().skip(1).take_while(|&c| c != ']').collect();
                let n = t.strip_suffix(':').ok_or("clase con nombre mal escrita")?;
                let (menos, n) = n.strip_prefix('^').map_or((false, n), |n| (true, n));
                let r: &[(u32, u32)] = match n {
                    "alnum" => &[(48, 57), (65, 90), (97, 122)],
                    "alpha" => &[(65, 90), (97, 122)],
                    "ascii" => &[(0, 127)],
                    "blank" => &[(9, 9), (32, 32)],
                    "cntrl" => &[(0, 31), (127, 127)],
                    "digit" => DIGITO,
                    "graph" => &[(33, 126)],
                    "lower" => &[(97, 122)],
                    "print" => &[(32, 126)],
                    "punct" => &[(33, 47), (58, 64), (91, 96), (123, 126)],
                    "space" => &[(9, 13), (32, 32)],
                    "upper" => &[(65, 90)],
                    "word" => LETRA,
                    "xdigit" => &[(48, 57), (65, 70), (97, 102)],
                    _ => return Err(format!("la clase `{n}` no existe")),
                };
                (0..t.chars().count() + 2).for_each(|_| {
                    self.s.next();
                });
                v.extend(if menos { sin(r) } else { r.to_vec() });
                continue;
            }
            let mut suelto = |s: &mut Self, c: char| -> R<Option<char>> {
                if c != '\\' {
                    return Ok(Some(c));
                }
                let c = s.s.next().ok_or("barra al final")?;
                if let Some(r) = Self::con_letra(c) {
                    v.extend(r);
                    return Ok(None);
                }
                s.caracter(c)?.map(Some).ok_or_else(|| format!("`\\{c}` no está admitido"))
            };
            let Some(a) = suelto(self, c)? else { continue };
            let mut resto = self.s.clone();
            let hasta = resto.next() == Some('-') && resto.next().is_some_and(|c| c != ']');
            let b = if hasta {
                self.s.next();
                let c = self.s.next().unwrap();
                suelto(self, c)?.ok_or("intervalo mal escrito")?
            } else {
                a
            };
            if b < a {
                return Err(format!("el intervalo `{a}-{b}` está al revés"));
            }
            v.push((a as u32, b as u32));
        }
        self.pliega(&mut v);
        Ok(Nodo::Uno(v, al_reves))
    }
}

impl Patron {
    fn nuevo(s: &str) -> R<Patron> {
        let mut l = Lector { s: s.chars().peekable(), m: Modos::default(), hondo: 0 };
        let n = l.alternativas()?;
        if l.s.next().is_some() {
            return Err("sobra un paréntesis".into());
        }
        let mut p = Patron { prog: Vec::new() };
        p.pon(&n)?;
        p.prog.push(Paso::Fin);
        Ok(p)
    }

    fn pon(&mut self, n: &Nodo) -> R<()> {
        if self.prog.len() > PASOS {
            return Err("es demasiado larga".into());
        }
        match n {
            Nodo::Nada => {}
            Nodo::Uno(v, r) => self.prog.push(Paso::Uno(v.clone(), *r)),
            Nodo::Cumple(d) => self.prog.push(Paso::Cumple(*d)),
            Nodo::Seguidos(v) => v.iter().try_for_each(|n| self.pon(n))?,
            Nodo::Alguno(v) => {
                let mut fines = Vec::new();
                for (i, n) in v.iter().enumerate() {
                    if i + 1 == v.len() {
                        self.pon(n)?;
                        break;
                    }
                    let a = self.prog.len();
                    self.prog.push(Paso::Fin);
                    self.pon(n)?;
                    fines.push(self.prog.len());
                    self.prog.push(Paso::Fin);
                    self.prog[a] = Paso::Parte(a + 1, self.prog.len());
                }
                let z = self.prog.len();
                fines.into_iter().for_each(|f| self.prog[f] = Paso::Salta(z));
            }
            Nodo::Veces(n, min, max) => {
                (0..*min).try_for_each(|_| self.pon(n))?;
                match max {
                    None => {
                        let a = self.prog.len();
                        self.prog.push(Paso::Fin);
                        self.pon(n)?;
                        self.prog.push(Paso::Salta(a));
                        self.prog[a] = Paso::Parte(a + 1, self.prog.len());
                    }
                    Some(m) => {
                        let mut fines = Vec::new();
                        for _ in *min..*m {
                            fines.push(self.prog.len());
                            self.prog.push(Paso::Fin);
                            self.pon(n)?;
                        }
                        let z = self.prog.len();
                        fines.into_iter().for_each(|f| self.prog[f] = Paso::Parte(f + 1, z));
                    }
                }
            }
        }
        Ok(())
    }

    fn casa(&self, s: &str) -> bool {
        let v: Vec<u32> = s.chars().map(|c| c as u32).collect();
        let en = |r: &[(u32, u32)], c: u32| r.iter().any(|&(a, b)| (a..=b).contains(&c));
        let palabra = |i: usize| v.get(i).is_some_and(|&c| en(LETRA, c));
        // Los pasos vivos, sin repetir: `visto[p]` es la última posición en que se pasó por `p`.
        let mut visto = vec![usize::MAX; self.prog.len()];
        let mut vivos = vec![0];
        for i in 0..=v.len() {
            let (mut pila, mut sigue) = (std::mem::take(&mut vivos), Vec::new());
            while let Some(p) = pila.pop() {
                if std::mem::replace(&mut visto[p], i) == i {
                    continue;
                }
                match &self.prog[p] {
                    Paso::Fin if i == v.len() => return true,
                    Paso::Fin => {}
                    Paso::Salta(a) => pila.push(*a),
                    Paso::Parte(a, b) => pila.extend([*a, *b]),
                    Paso::Uno(r, n) => {
                        if i < v.len() && en(r, v[i]) != *n {
                            sigue.push(p + 1);
                        }
                    }
                    Paso::Cumple(d) => {
                        let borde = (i > 0 && palabra(i - 1)) != palabra(i);
                        let ok = match d {
                            Donde::Inicio => i == 0,
                            Donde::Final => i == v.len(),
                            Donde::InicioLinea => i == 0 || v[i - 1] == 10,
                            Donde::FinalLinea => i == v.len() || v[i] == 10,
                            Donde::Borde => borde,
                            Donde::NoBorde => !borde,
                        };
                        if ok {
                            pila.push(p + 1);
                        }
                    }
                }
            }
            vivos = sigue;
        }
        false
    }
}

#[cfg(test)]
mod pruebas {
    use super::Patron;

    #[test]
    fn expresiones() {
        for (p, si, no) in [
            ("", &[""][..], &["a"][..]),
            ("a|bc|", &["a", "bc", ""], &["ab", "b"]),
            ("(?i)señal[0-9a-f]{2,3}", &["SEÑAL0F", "señalabc"], &["señal0", "señal0123"]),
            (r"\d+(\.\d*)?", &["1", "10.", "3.14"], &["", ".5", "1.2.3"]),
            (r"[^\s,]+(, *[^\s,]+)*", &["a", "a, b,c"], &["a,", " a"]),
            (r"\bfoo\b.*", &["foo", "foo bar"], &["foobar"]),
            ("(?:a*)*b", &["b", "aaaab"], &["aaaa"]),
            (r"[[:upper:]][[:^digit:]]-?[]x-]", &["Aa]", "Zz--"], &["aa]", "A1]"]),
            (r"\Qa.b\E{2}", &["a.bb"], &["a.b", "axbb"]),
            ("a{,2}", &["a{,2}"], &["a", "aa"]),
            ("(?m)^a$\n^b$", &["a\nb"], &["ab"]),
            ("x.y", &["xay", "xñy"], &["x\ny", "xy"]),
            ("(?s)x.y", &["x\ny"], &[]),
            (r"\x41\x{e1}\n", &["Aá\n"], &["A"]),
        ] {
            let q = Patron::nuevo(p).unwrap();
            si.iter().for_each(|s| assert!(q.casa(s), "{p} con {s:?}"));
            no.iter().for_each(|s| assert!(!q.casa(s), "{p} con {s:?}"));
        }
        for p in ["(", ")", "a**", "[a", "[z-a]", "*a", r"(a)\1", "a{2,1}", r"\p{L}", "(?=a)", "a{1001}", "\\"] {
            assert!(Patron::nuevo(p).is_err(), "{p}");
        }
        // Lo que a otros motores les cuesta un tiempo exponencial.
        assert!(!Patron::nuevo("(a|a?)+b").unwrap().casa(&"a".repeat(5000)));
    }
}
