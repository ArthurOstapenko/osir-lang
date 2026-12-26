//! `--count`: el programa cuenta cuántas veces pasa por las líneas pedidas y con qué valores
//! (spec/observe.md).
//!
//! Los avisos son nodos del módulo ([`osir_core::counts`]) y se ponen después de optimizarlo. Los
//! recoge `runtime/osir_cuenta.c`, que solo se enlaza en estos programas. Junto al programa,
//! `<salida>.counts` dice qué es cada cuenta.
use crate::lineas::Textos;
use osir_core::Module;
use osir_core::counts::{CondOp, PairSpec, Point, PointKind, Threshold, ValueCond, instrument_ext};
use std::path::{Path, PathBuf};
use std::{fs, io};

pub const RUNTIME: &str = include_str!("../../../runtime/osir_cuenta.c");

/// Lo que se pide con `--count`: uno o varios, separados por comas.
#[derive(Debug, PartialEq)]
enum Pide {
    Todo,
    Funcion(String),
    /// Un valor de una función, y las líneas donde lo toma; con condición opcional (`si %x < 16`).
    Valor(String, String, Option<ValueCond>),
    /// Un par de valores de la misma función (`FUNCIÓN:%a/%b`) en tabla 2D.
    Par(String, String, String),
    /// Unas líneas, de un fichero o del programa.
    Lineas(Option<String>, usize, usize),
}

/// Un parámetro no lleva `%`, y los demás nombres sí: se aceptan de las dos maneras.
fn sin_signo(nombre: &str) -> &str {
    nombre.trim_start_matches('%')
}

fn lee_cond(texto: &str) -> Result<ValueCond, String> {
    let t = texto.trim();
    for (tok, op) in [("<=", CondOp::Le), (">=", CondOp::Ge), ("==", CondOp::Eq), ("!=", CondOp::Ne), ("<", CondOp::Lt), (">", CondOp::Gt)] {
        if let Some((var, val)) = t.split_once(tok) {
            let var = sin_signo(var.trim());
            let val = val.trim();
            let real = || val.parse::<f64>().ok().filter(|x| x.is_finite()).map(|x| Threshold::Real(x.to_bits()));
            let imm = val.parse().ok().map(Threshold::Int).or_else(real).ok_or_else(|| format!("--count: condición «{t}» necesita un número tras {tok}"))?;
            if !var.is_empty() {
                return Ok(ValueCond { var: var.into(), op, imm });
            }
        }
    }
    Err(format!("--count: condición «{t}» inválida; usa por ejemplo «si %x < 16» (operadores <, <=, ==, !=, >, >=)"))
}

impl Pide {
    fn de(t: &str) -> Result<Self, String> {
        let (base, cond) = match t.split_once(" si ") {
            Some((a, b)) => (a.trim(), Some(lee_cond(b)?)),
            None => (t, None),
        };
        let lineas = |t: &str| {
            let (a, b) = t.split_once('-').unwrap_or((t, t));
            let (a, b) = (a.parse().ok()?, b.parse().ok()?);
            (1..=b).contains(&a).then_some((a, b))
        };
        if base == "all" && cond.is_none() {
            return Ok(Pide::Todo);
        }
        if cond.is_none()
            && let Some((a, b)) = lineas(base)
        {
            return Ok(Pide::Lineas(None, a, b));
        }
        Ok(match base.rsplit_once(':') {
            Some((de, que)) if !de.is_empty() && !que.is_empty() => {
                if cond.is_none()
                    && let Some((a, b)) = lineas(que)
                {
                    Pide::Lineas(Some(de.into()), a, b)
                } else if cond.is_none()
                    && let Some((va, vb)) = que.split_once('/')
                    && !va.is_empty()
                    && !vb.is_empty()
                {
                    Pide::Par(de.into(), sin_signo(va).into(), sin_signo(vb).into())
                } else {
                    Pide::Valor(de.into(), sin_signo(que).into(), cond)
                }
            }
            None if !base.is_empty() && cond.is_none() => Pide::Funcion(base.into()),
            _ => return Err("--count: se pide, separado por comas, FUNCIÓN, FUNCIÓN:%VALOR [si %COND < N], FUNCIÓN:%A/%B, LÍNEA, LÍNEA-LÍNEA, FICHERO:LÍNEA o all".into()),
        })
    }

    /// `hay` son todos los puntos del programa.
    fn vale(&self, p: &Point, hay: &[Point], sitio: &(String, usize), programa: &str) -> bool {
        let es = |p: &Point, f: &str, v: &str| p.function == *f && p.kind == PointKind::Value && sin_signo(&p.name) == v;
        match self {
            Pide::Todo => p.kind != PointKind::Pair,
            Pide::Funcion(f) => p.function == *f && p.kind != PointKind::Pair,
            Pide::Valor(f, v, _) => es(p, f, v) || p.function == *f && !matches!(p.kind, PointKind::Value | PointKind::Pair) && hay.iter().any(|q| q.line == p.line && es(q, f, v)),
            Pide::Par(f, a, b) => p.function == *f && p.kind == PointKind::Pair && p.name == format!("{a}/{b}"),
            Pide::Lineas(fichero, a, b) => p.kind != PointKind::Pair && (*a..=*b).contains(&sitio.1) && Path::new(&sitio.0).ends_with(fichero.as_deref().unwrap_or(programa)),
        }
    }
}

pub struct Cuentas {
    puntos: Vec<Point>,
    /// Lo que dice el fichero de al lado.
    indice: String,
}

impl Cuentas {
    /// Pone en el módulo los avisos de `pedido`.
    pub fn poner(m: &mut Module, pedido: &str, programa: &str, recetas: Option<&str>) -> Result<Self, String> {
        let pide: Vec<Pide> = pedido.split(',').map(|p| Pide::de(p.trim())).collect::<Result<_, _>>()?;
        let textos = Textos::de(m, programa, recetas);
        let programa = fs::canonicalize(programa).unwrap_or_else(|_| programa.into()).display().to_string();
        let pairs: Vec<PairSpec> = pide.iter().filter_map(|p| match p {
            Pide::Par(f, a, b) => Some(PairSpec { function: f.clone(), a: a.clone(), b: b.clone() }),
            _ => None,
        }).collect();
        // Sobre una copia: solo para saber qué hay.
        let (hay, _) = instrument_ext(&mut m.clone(), |_| true, |_| vec![None], &pairs);
        let vale = |q: &Pide, p: &Point| q.vale(p, &hay, &textos.sitio(&p.function, p.line), &programa);
        if let Some(q) = pide.iter().find(|q| !hay.iter().any(|p| vale(q, p))) {
            return Err(Self::no_hay(q, &hay, m));
        }
        // De cada valor, una cuenta por cada condición distinta que se pida.
        let conds_for = |p: &Point| {
            let mut v: Vec<Option<ValueCond>> = vec![];
            for q in pide.iter().filter(|q| vale(q, p)) {
                let c = if let Pide::Valor(_, _, c) = q { c.clone() } else { None };
                if !v.contains(&c) {
                    v.push(c);
                }
            }
            v
        };
        let (puntos, faltan) = instrument_ext(m, |p| pide.iter().any(|q| vale(q, p)), conds_for, &pairs);
        // Vale si el nombre existe en alguno de los sitios donde se toma el valor.
        if let Some((p, c, hay)) = faltan.iter().find(|(p, c, _)| !puntos.iter().any(|q| q.function == p.function && q.name == format!("{} si {c}", p.name))) {
            let hay = hay.iter().map(|v| format!("%{}", sin_signo(v))).collect::<Vec<_>>();
            let hay = if hay.is_empty() { "ninguno".into() } else { hay.join(", ") };
            return Err(format!("--count: en {}, «%{}» no existe todavía donde se toma {} (línea {}); allí se puede usar {hay}", p.function, c.var, p.name, p.line));
        }
        let indice = Self::indice(&puntos, &textos);
        Ok(Self { puntos, indice })
    }

    fn no_hay(q: &Pide, hay: &[Point], m: &Module) -> String {
        match q {
            Pide::Valor(f, v, _) if hay.iter().any(|p| p.function == *f) => {
                let mut otros: Vec<&str> = hay.iter().filter(|p| p.function == *f && p.kind == PointKind::Value).map(|p| p.name.as_str()).collect();
                otros.sort_unstable();
                otros.dedup();
                // Primero los que se parecen.
                otros.sort_by_key(|o| !(sin_signo(o).contains(v.as_str()) || v.contains(sin_signo(o))));
                let mas = if otros.len() > 40 { format!(" y {} más", otros.len() - 40) } else { String::new() };
                otros.truncate(40);
                format!("--count: en {f} no queda ningún valor «{v}» al optimizar; quedan {}{mas}", otros.join(", "))
            }
            Pide::Par(f, a, b) if hay.iter().any(|p| p.function == *f) => {
                format!("--count: en {f} no coinciden en ámbito los valores «{a}» y «{b}» al optimizar")
            }
            Pide::Funcion(f) | Pide::Valor(f, _, _) | Pide::Par(f, _, _) => {
                let parecidas: Vec<&str> = m.functions.iter().map(|g| g.name.as_str()).filter(|g| g.contains(f.as_str()) || f.contains(g)).take(8).collect();
                let otras = if parecidas.is_empty() { String::new() } else { format!("; hay {}", parecidas.join(", ")) };
                format!("--count: el programa no tiene ninguna función «{f}»{otras}")
            }
            Pide::Lineas(f, a, b) => {
                let donde = f.as_ref().map_or(String::new(), |f| format!(" de {f}"));
                let que = if a == b { format!("la línea {a}{donde} no tiene") } else { format!("las líneas {a}-{b}{donde} no tienen") };
                format!("--count: {que} nada que contar: o no hay código, o el compilador lo quitó al optimizar")
            }
            Pide::Todo => format!("--count: el programa no tiene nada que contar ({} avisos)", hay.len()),
        }
    }

    fn cuantos(&self, clase: impl Fn(PointKind) -> bool) -> usize {
        self.puntos.iter().filter(|p| clase(p.kind)).count()
    }

    /// Lo que hay que decirle a clang para compilar [`RUNTIME`].
    pub fn opciones(&self) -> Vec<String> {
        let mut o = vec![
            format!("-DOSIR_CUAL={}", cual(&self.indice)),
            format!("-DOSIR_PASOS={}", self.cuantos(|k| matches!(k, PointKind::Line | PointKind::Turn)).max(1)),
            format!("-DOSIR_VALORES={}", self.cuantos(|k| k == PointKind::Value).max(1)),
        ];
        let pares = self.cuantos(|k| k == PointKind::Pair);
        if pares > 0 {
            o.push(format!("-DOSIR_PARES={pares}"));
        }
        if cfg!(target_os = "linux") {
            o.push("-ldl".into());
        }
        o
    }

    /// Qué es cada cuenta, en el orden en que el programa las numera.
    pub fn guardar(&self, salida: &Path) -> io::Result<()> {
        fs::write(junto(salida), &self.indice)
    }

    fn indice(puntos: &[Point], textos: &Textos) -> String {
        let mut out = String::from(CABECERA);
        for p in puntos {
            let clase = match p.kind {
                PointKind::Line => "linea",
                PointKind::Turn => "vuelta",
                PointKind::Value => "valor",
                PointKind::Pair => "par",
            };
            let (fichero, linea) = textos.sitio(&p.function, p.line);
            let texto = textos.linea(&p.function, p.line).replace('\t', " ");
            out.push_str(&format!("{clase}\t{}\t{fichero}\t{linea}\t{}\t{texto}\n", p.function, p.name));
        }
        out
    }
}

/// Quita el de una compilación anterior con `--count`: el programa de ahora no cuenta.
pub fn olvidar(salida: &Path) {
    let f = junto(salida);
    if fs::read_to_string(&f).is_ok_and(|t| t.starts_with(CABECERA)) {
        let _ = fs::remove_file(f);
    }
}

/// Qué programa o biblioteca escribe unas cuentas: en un proceso puede haber varios.
fn cual(indice: &str) -> String {
    let h = indice.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    format!("{h:016x}")
}

const CABECERA: &str = "osir-counts 1\n";

pub fn junto(programa: &Path) -> PathBuf {
    let mut r = programa.as_os_str().to_owned();
    r.push(".counts");
    r.into()
}

/// Un sitio donde un programa cuenta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Punto {
    pub clase: PointKind,
    pub funcion: String,
    pub fichero: String,
    pub linea: usize,
    pub nombre: String,
    pub texto: String,
}

/// Los de un programa compilado con `--count`, y cuál es; nada si se compiló sin él.
pub fn leer(programa: &Path) -> Option<(String, Vec<Punto>)> {
    let t = fs::read_to_string(junto(programa)).ok()?;
    let puntos = t.strip_prefix(CABECERA)?
        .lines()
        .filter_map(|l| {
            let c: Vec<&str> = l.splitn(6, '\t').collect();
            let [clase, funcion, fichero, linea, nombre, texto] = c[..] else { return None };
            let clase = match clase {
                "linea" => PointKind::Line,
                "vuelta" => PointKind::Turn,
                "par" => PointKind::Pair,
                _ => PointKind::Value,
            };
            Some(Punto { clase, funcion: funcion.into(), fichero: fichero.into(), linea: linea.parse().ok()?, nombre: nombre.into(), texto: texto.into() })
        })
        .collect();
    Some((cual(&t), puntos))
}

#[test]
fn lo_que_se_puede_pedir() {
    let l = |f: Option<&str>, a, b| Ok(Pide::Lineas(f.map(String::from), a, b));
    assert_eq!(Pide::de("all"), Ok(Pide::Todo));
    assert_eq!(Pide::de("f"), Ok(Pide::Funcion("f".into())));
    assert_eq!(Pide::de("f:%x"), Ok(Pide::Valor("f".into(), "x".into(), None)));
    assert_eq!(Pide::de("f:x"), Pide::de("f:%x"));
    assert_eq!(
        Pide::de("f:%x si %d < 16"),
        Ok(Pide::Valor("f".into(), "x".into(), Some(ValueCond { var: "d".into(), op: CondOp::Lt, imm: Threshold::Int(16) })))
    );
    let Ok(Pide::Valor(_, _, Some(c))) = Pide::de("f:%x si d >= -0.5") else { panic!() };
    assert_eq!((c.imm, c.to_string().as_str()), (Threshold::Real((-0.5f64).to_bits()), "%d >= -0.5"));
    assert!(Pide::de("f:%x si %d < nada").is_err() && Pide::de("f:%x si %d").is_err());
    assert_eq!(Pide::de("f:%mlen/%dist"), Ok(Pide::Par("f".into(), "mlen".into(), "dist".into())));
    assert_eq!(Pide::de("12"), l(None, 12, 12));
    assert_eq!(Pide::de("12-15"), l(None, 12, 15));
    assert_eq!(Pide::de("a/b.osir:12-15"), l(Some("a/b.osir"), 12, 15));
    assert!([":", "", "f:", ":3"].iter().all(|t| Pide::de(t).is_err()));
}
