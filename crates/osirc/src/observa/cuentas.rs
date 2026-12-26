//! Lo que ha contado un programa compilado con `--count`: lee `PID.cuentas`, que escribe
//! `runtime/osir_cuenta.c`, y lo resume línea a línea.
use super::json::{J, obj};
use super::vista::{corto, n, pct, recorta};
use crate::cuentas::{Punto, leer};
use osir_core::counts::PointKind;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const PAGINA: usize = 1 << 16;
const CUBOS: usize = 131;
const FRECUENTES: usize = 16;
const PAR_LADO: usize = 32;
/// Palabras de 64 bits de un `struct valor`.
const VALOR: usize = 8 + 2 * CUBOS + 3 * FRECUENTES;
const MARCA: u64 = 0x73_6174;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Clase {
    Natural,
    Signo,
    Real,
    Bool,
    Largo,
}

/// Los valores que ha tomado un nombre, sumando todos los hilos.
#[derive(Clone, Debug, PartialEq)]
struct Valores {
    clase: Clase,
    n: u64,
    menor: f64,
    mayor: f64,
    suma: f64,
    /// Cuántos valores hay en cada potencia de dos, y lo que suman.
    cubos: Vec<(u64, f64)>,
    /// Los más repetidos: cuántas veces como poco.
    frecuentes: BTreeMap<u64, u64>,
}

/// Una potencia de dos en orden: del número más pequeño al más grande.
struct Grupo {
    desde: f64,
    hasta: f64,
    n: u64,
    suma: f64,
}

impl Valores {
    fn de(p: &[u64]) -> Option<Self> {
        let clase = match p[1] {
            1 => Clase::Natural,
            2 => Clase::Signo,
            3 => Clase::Real,
            4 => Clase::Bool,
            5 => Clase::Largo,
            _ => return None,
        };
        let numero = |b: u64| match clase {
            Clase::Signo => b as i64 as f64,
            Clase::Real => f64::from_bits(b),
            _ => b as f64,
        };
        let suma = if clase == Clase::Real { f64::from_bits(p[4]) } else { ((p[5] as u128) << 64 | p[4] as u128) as i128 as f64 };
        let (veces, suman) = (&p[8..][..CUBOS], &p[8 + CUBOS..][..CUBOS]);
        let finitos: u64 = veces[..NO_ES_NUMERO].iter().sum();
        let nada = finitos == 0;
        Some(Self {
            clase,
            n: p[0],
            menor: if nada { f64::INFINITY } else { numero(p[2]) },
            mayor: if nada { f64::NEG_INFINITY } else { numero(p[3]) },
            suma,
            cubos: veces.iter().zip(suman).map(|(n, s)| (*n, f64::from_bits(*s))).collect(),
            frecuentes: (0..FRECUENTES)
                .map(|i| [0, 1, 2].map(|k| p[8 + 2 * CUBOS + k * FRECUENTES + i]))
                .filter(|[_, veces, error]| veces > error)
                .map(|[valor, veces, error]| (valor, veces - error))
                .collect(),
        })
    }

    fn junta(&mut self, o: &Self) {
        self.n += o.n;
        self.menor = self.menor.min(o.menor);
        self.mayor = self.mayor.max(o.mayor);
        self.suma += o.suma;
        for (a, b) in self.cubos.iter_mut().zip(&o.cubos) {
            a.0 += b.0;
            a.1 += b.1;
        }
        for (v, k) in &o.frecuentes {
            *self.frecuentes.entry(*v).or_default() += k;
        }
    }

    /// Los enteros, por potencias de dos y de menor a mayor.
    fn grupos(&self) -> Vec<Grupo> {
        let grupo = |i: usize, desde: f64, hasta: f64| {
            let (n, suma) = self.cubos[i];
            (n > 0).then(|| Grupo { desde: desde.max(self.menor), hasta: hasta.min(self.mayor), n, suma })
        };
        let tope = |b: usize| (2f64.powi(b as i32) - 1.0).max(0.0);
        let negativos = (1..=64).rev().filter_map(|b| grupo(NEGATIVOS - 1 + b, -tope(b), -2f64.powi(b as i32 - 1)));
        let otros = (0..=64).filter_map(|b| grupo(b, if b == 0 { 0.0 } else { 2f64.powi(b as i32 - 1) }, tope(b)));
        negativos.chain(otros).collect()
    }

    fn valor(&self, bits: u64) -> String {
        match self.clase {
            Clase::Signo => entero(bits as i64 as f64),
            Clase::Real => real(f64::from_bits(bits)),
            _ => entero(bits as f64),
        }
    }

    fn numero(&self, x: f64) -> String {
        if self.clase == Clase::Real { real(x) } else { entero(x) }
    }

    /// Los más repetidos que salen al menos una de cada veinte veces.
    fn repetidos(&self) -> Vec<(u64, u64)> {
        let mut v: Vec<(u64, u64)> = self.frecuentes.iter().map(|(v, k)| (*v, *k)).filter(|(_, k)| k * 20 >= self.n && *k > 1).collect();
        v.sort_by_key(|(v, k)| (std::cmp::Reverse(*k), *v));
        v.truncate(4);
        v
    }

    /// Unos pocos valores grandes que juntos hacen la mitad de la suma: desde cuál, qué parte de
    /// las veces y qué parte de la suma.
    fn pesan(&self) -> Option<(f64, u64, f64)> {
        let (mut veces, mut suma) = (0, 0.0);
        if self.clase == Clase::Real || self.menor < 0.0 || self.suma <= 0.0 {
            return None;
        }
        for g in self.grupos().iter().rev() {
            veces += g.n;
            suma += g.suma;
            if suma * 2.0 >= self.suma {
                return (veces * 10 <= self.n).then_some((g.desde, veces, 100.0 * suma / self.suma));
            }
        }
        None
    }

    fn texto(&self) -> String {
        if self.clase == Clase::Bool {
            return match self.cubos[1].0 {
                0 => "nunca se cumple".into(),
                k if k == self.n => "se cumple siempre".into(),
                k => format!("se cumple {} de las veces", parte(k, self.n)),
            };
        }
        let mut s = vec![];
        let raros = [(NO_ES_NUMERO, "NaN"), (INFINITO, "infinito")].map(|(i, que)| (self.cubos[i].0, que));
        if self.menor <= self.mayor {
            if self.menor == self.mayor {
                s.push(format!("siempre {}", self.numero(self.menor)));
            } else {
                let finitos = self.n - raros[0].0 - raros[1].0;
                s.push(format!("de {} a {}, media {}", self.numero(self.menor), self.numero(self.mayor), real(self.suma / finitos.max(1) as f64)));
                let repetidos = self.repetidos();
                // Con dos o tres valores ya está todo dicho.
                let pocos = repetidos.iter().map(|r| r.1).sum::<u64>() * 100 >= self.n * 99;
                if self.clase != Clase::Real && !pocos {
                    let hasta = |parte: f64| {
                        let mut van = 0;
                        self.grupos().iter().find(|g| {
                            van += g.n;
                            van as f64 >= parte * self.n as f64
                        }).map_or(self.mayor, |g| g.hasta)
                    };
                    let (medio, casi) = (hasta(0.5), hasta(0.9));
                    if casi < self.mayor {
                        s.push(if medio < casi { format!("la mitad ≤ {} y el 90 % ≤ {}", entero(medio), entero(casi)) } else { format!("el 90 % ≤ {}", entero(casi)) });
                    } else if medio < self.mayor {
                        s.push(format!("la mitad ≤ {}", entero(medio)));
                    }
                }
                let r: Vec<String> = repetidos.iter().map(|(v, k)| format!("{} ({})", self.valor(*v), porciento(*k, self.n))).collect();
                if !r.is_empty() {
                    s.push(format!("lo más repetido: {}", r.join(", ")));
                }
                if let Some((desde, veces, suma)) = self.pesan() {
                    s.push(format!("{} de las veces, con {} o más, suma el {} % del total", parte(veces, self.n), entero(desde), n(suma, 0)));
                }
            }
        }
        s.extend(raros.iter().filter(|r| r.0 > 0).map(|(k, que)| format!("{que} {} de las veces", parte(*k, self.n))));
        s.join("; ")
    }

    fn json(&self) -> J {
        if self.clase == Clase::Bool {
            return obj! {"tipo": "bool", "veces": self.n, "se_cumple": self.cubos[1].0};
        }
        let hay = self.menor <= self.mayor;
        let grupos = if self.clase == Clase::Real { vec![] } else { self.grupos() };
        obj! {
            "tipo": match self.clase { Clase::Real => "real", Clase::Largo => "largo", _ => "entero" },
            "veces": self.n, "menor": hay.then_some(self.menor), "mayor": hay.then_some(self.mayor), "suma": self.suma,
            "nan": Some(self.cubos[NO_ES_NUMERO].0).filter(|k| *k > 0), "infinito": Some(self.cubos[INFINITO].0).filter(|k| *k > 0),
            "mas_repetidos": J::Lista(self.repetidos().iter().map(|(v, k)| obj! {"valor": self.valor(*v), "veces_al_menos": *k}).collect()),
            "reparto": J::Lista(grupos.iter().map(|g| obj! {"desde": g.desde, "hasta": g.hasta, "veces": g.n, "suma": g.suma}).collect()),
        }
    }
}

const NEGATIVOS: usize = 65;
const NO_ES_NUMERO: usize = 129;
const INFINITO: usize = 130;

/// `65.535`, y a partir de quince cifras, con exponente.
fn entero(x: f64) -> String {
    if x.abs() >= 1e15 {
        return format!("{x:.3e}").replace('.', ",");
    }
    let cifras = format!("{:.0}", x.abs());
    let mut s = String::from(if x < 0.0 { "-" } else { "" });
    for (i, c) in cifras.chars().enumerate() {
        if i > 0 && (cifras.len() - i).is_multiple_of(3) {
            s.push('.');
        }
        s.push(c);
    }
    s
}

fn real(x: f64) -> String {
    let a = x.abs();
    if a < 1e15 && (x == x.trunc() || a >= 1000.0) {
        entero(x)
    } else if (0.001..1000.0).contains(&a) {
        let cifras = if a >= 100.0 { 1 } else if a >= 1.0 { 2 } else { 4 };
        n(x, cifras)
    } else {
        format!("{x:.3e}").replace('.', ",")
    }
}

/// Un porcentaje que no dice 0 ni 100 si no lo es.
fn porciento(k: u64, total: u64) -> String {
    parte(k, total).trim_start_matches("el ").to_string()
}

/// `el 12 %`, `más del 99 %`.
fn parte(k: u64, total: u64) -> String {
    let p = pct(k, total);
    match n(p, if p < 10.0 { 1 } else { 0 }).as_str() {
        "0,0" if k > 0 => "menos del 0,1 %".into(),
        "100" if k < total => "más del 99 %".into(),
        t => format!("el {t} %"),
    }
}

/// Tabla 2D de dos valores `(a, b)`, por potencias de dos (0, 1, 2..3, 4..7, …) y, en la otra mitad, los negativos.
#[derive(Clone, Debug, PartialEq)]
struct Par2D {
    celdas: [[u64; PAR_LADO]; PAR_LADO],
}

impl Default for Par2D {
    fn default() -> Self {
        Self { celdas: [[0; PAR_LADO]; PAR_LADO] }
    }
}

impl Par2D {
    fn total(&self) -> u64 {
        self.celdas.iter().flatten().sum()
    }

    fn junta(&mut self, o: &Self) {
        for i in 0..PAR_LADO {
            for j in 0..PAR_LADO {
                self.celdas[i][j] += o.celdas[i][j];
            }
        }
    }

    fn tramo(b: usize) -> String {
        let (menos, b) = if b < PAR_LADO / 2 { ("", b) } else { ("−", b - PAR_LADO / 2) };
        match b {
            0 | 1 => format!("{menos}{b}"),
            k if k + 1 == PAR_LADO / 2 => format!("{}{menos}{}", if menos.is_empty() { "≥" } else { "≤" }, 1u64 << (k - 1)),
            k if menos.is_empty() => format!("{}–{}", 1u64 << (k - 1), (1u64 << k) - 1),
            k => format!("de {menos}{} a {menos}{}", (1u64 << k) - 1, 1u64 << (k - 1)),
        }
    }

    fn principales(&self, max: usize) -> Vec<(usize, usize, u64)> {
        let mut v = vec![];
        for i in 0..PAR_LADO {
            for j in 0..PAR_LADO {
                if self.celdas[i][j] > 0 {
                    v.push((i, j, self.celdas[i][j]));
                }
            }
        }
        v.sort_by_key(|x| std::cmp::Reverse(x.2));
        v.truncate(max);
        v
    }

    fn texto(&self) -> String {
        let tot = self.total();
        if tot == 0 {
            return "sin muestras".into();
        }
        let top: Vec<String> = self
            .principales(6)
            .into_iter()
            .map(|(a, b, k)| format!("({} / {}): {}", Self::tramo(a), Self::tramo(b), porciento(k, tot)))
            .collect();
        format!("{} pares; mayores: {}", entero(tot as f64), top.join(", "))
    }

    fn json(&self) -> J {
        let tot = self.total();
        obj! {
            "total": tot,
            "celdas": J::Lista(
                self.principales(32)
                    .into_iter()
                    .map(|(a, b, k)| obj! {"a": Self::tramo(a), "b": Self::tramo(b), "veces": k, "porcentaje": pct(k, tot)})
                    .collect()
            ),
        }
    }
}

/// Lo que ha pasado en una línea.
#[derive(Default)]
struct Linea {
    texto: String,
    veces: Option<u64>,
    vueltas: Option<u64>,
    /// Por su nombre, en el orden del programa.
    valores: Vec<(String, Option<Valores>)>,
    /// Pares 2D (`a/b`), en el orden del programa.
    pares: Vec<(String, Option<Par2D>)>,
}

/// Añade lo contado de un nombre a lo que ya hay de él.
fn pon<T>(todos: &mut Vec<(String, Option<T>)>, nombre: String, nuevo: Option<T>, junta: fn(&mut T, &T)) {
    match todos.iter_mut().find(|v| v.0 == nombre) {
        Some((_, Some(v))) => nuevo.iter().for_each(|n| junta(v, n)),
        Some((_, v)) => *v = nuevo,
        None => todos.push((nombre, nuevo)),
    }
}

/// Todas las cuentas de un programa, por función, fichero y línea.
pub struct Cuentas {
    lineas: BTreeMap<(String, String, usize), Linea>,
    /// Las funciones, en el orden del programa.
    funciones: Vec<String>,
    /// Hilos que no pudieron apuntar.
    perdidos: u64,
    procesos: usize,
}

struct Bloques {
    paso: Vec<u64>,
    valor: Vec<Option<Valores>>,
    par: Vec<Option<Par2D>>,
}

impl Bloques {
    fn suma(&mut self, b: &[u8]) -> Option<u64> {
        let en = |i: usize| b.get(i * 8..i * 8 + 8).map(|x| u64::from_le_bytes(x.try_into().expect("ocho bytes")));
        let ver = en(1)?;
        let (pasos, valores, bloque, bloques) = (en(2)? as usize, en(3)? as usize, en(4)? as usize, en(5)? as usize);
        let pares = if ver == 3 { en(7)? as usize } else { 0 };
        if en(0)? != MARCA || (ver != 1 && ver != 3) || pasos != self.paso.len().max(1) || valores != self.valor.len().max(1) || pares != self.par.len() {
            return None;
        }
        for k in 0..bloques {
            let de = (PAGINA + k * bloque) / 8;
            for (i, p) in self.paso.iter_mut().enumerate() {
                *p += en(de + i)?;
            }
            for (i, v) in self.valor.iter_mut().enumerate() {
                let de = de + pasos + i * VALOR;
                if en(de)? == 0 {
                    continue;
                }
                let p: Vec<u64> = (0..VALOR).map(|j| en(de + j)).collect::<Option<_>>()?;
                let Some(nuevo) = Valores::de(&p) else { continue };
                match v {
                    Some(v) => v.junta(&nuevo),
                    None => *v = Some(nuevo),
                }
            }
            let base_pares = de + pasos + valores * VALOR;
            for (i, par) in self.par.iter_mut().enumerate() {
                let off = base_pares + i * PAR_LADO * PAR_LADO;
                let mut nuevo = Par2D::default();
                let mut alguno = false;
                for r in 0..PAR_LADO {
                    for c in 0..PAR_LADO {
                        let val = en(off + r * PAR_LADO + c)?;
                        nuevo.celdas[r][c] = val;
                        alguno |= val > 0;
                    }
                }
                if alguno {
                    match par {
                        Some(p) => p.junta(&nuevo),
                        None => *par = Some(nuevo),
                    }
                }
            }
        }
        en(6)
    }
}

impl Cuentas {
    /// Las de los procesos de una sesión, sumadas: las del programa y las de cada biblioteca que cuente. Nada si no cuenta ninguno.
    pub fn leer_imagenes(dir: &Path, imagenes: &[PathBuf], pid: Option<u32>) -> Option<Self> {
        let empieza = pid.map(|p| format!("{p}."));
        let ficheros: Vec<PathBuf> = fs::read_dir(dir).ok()?.flatten()
            .filter(|e| empieza.as_ref().is_none_or(|p| e.file_name().to_string_lossy().starts_with(p.as_str())))
            .map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "cuentas")).collect();
        let mut todas: Option<Self> = None;
        let mut vistas = vec![];
        // Cada fichero dice de quién es. Los demás, por si ahora está en otro sitio.
        let suyos = ficheros.iter().filter_map(|f| {
            let mut b = vec![0; 4096];
            fs::File::open(f).ok()?.read_exact_at(&mut b, 64).ok()?;
            let ruta = b.split(|c| *c == 0).next().filter(|r| !r.is_empty())?;
            Some(PathBuf::from(OsStr::from_bytes(ruta)))
        });
        for (cual, puntos) in suyos.chain(imagenes.iter().cloned()).filter_map(|i| leer(&i)) {
            if vistas.contains(&cual) {
                continue;
            }
            let cuantos = |que: &[PointKind]| puntos.iter().filter(|p| que.contains(&p.clase)).count();
            let mut t = Bloques { paso: vec![0; cuantos(&[PointKind::Line, PointKind::Turn])], valor: vec![None; cuantos(&[PointKind::Value])], par: vec![None; cuantos(&[PointKind::Pair])] };
            // Otro programa que haya lanzado este puede contar otras cosas: no se mezcla.
            let suyo = format!(".{cual}.cuentas");
            let vistos: Vec<u64> = ficheros.iter().filter(|f| f.to_string_lossy().ends_with(&suyo)).filter_map(|f| t.suma(&fs::read(f).ok()?)).collect();
            let c = Self::de(puntos, t, vistos.iter().sum(), vistos.len());
            match &mut todas {
                Some(a) => a.junta(c),
                None => todas = Some(c),
            }
            vistas.push(cual);
        }
        todas
    }

    /// Las de otra biblioteca del mismo proceso.
    fn junta(&mut self, o: Self) {
        self.perdidos += o.perdidos;
        self.procesos = self.procesos.max(o.procesos);
        self.funciones.extend(o.funciones.into_iter().filter(|f| !self.funciones.contains(f)).collect::<Vec<_>>());
        for (donde, l) in o.lineas {
            let mia = self.lineas.entry(donde).or_default();
            if mia.texto.is_empty() {
                *mia = l;
                continue;
            }
            for (a, b) in [(&mut mia.veces, l.veces), (&mut mia.vueltas, l.vueltas)] {
                if let Some(b) = b {
                    *a.get_or_insert(0) += b;
                }
            }
            for (nombre, v) in l.valores {
                pon(&mut mia.valores, nombre, v, Valores::junta);
            }
            for (nombre, p) in l.pares {
                pon(&mut mia.pares, nombre, p, Par2D::junta);
            }
        }
    }

    /// Mapa `(función, línea) -> pasadas` (vueltas si es bucle, si no veces), para cruzar con muestras de CPU.
    pub fn pasadas_por_linea(&self) -> BTreeMap<(String, usize), u64> {
        self.lineas
            .iter()
            .filter_map(|((func, _, linea), l)| {
                let n = l.vueltas.or(l.veces).filter(|&n| n > 0)?;
                Some(((func.clone(), *linea), n))
            })
            .collect()
    }

    fn de(puntos: Vec<Punto>, t: Bloques, perdidos: u64, procesos: usize) -> Self {
        let (mut paso, mut valor, mut par) = (t.paso.into_iter(), t.valor.into_iter(), t.par.into_iter());
        let mut c = Self { lineas: BTreeMap::new(), funciones: vec![], perdidos, procesos };
        for p in puntos {
            if !c.funciones.contains(&p.funcion) {
                c.funciones.push(p.funcion.clone());
            }
            let l = c.lineas.entry((p.funcion, p.fichero, p.linea)).or_default();
            l.texto = p.texto;
            // Una línea de una plantilla puede estar copiada en varios sitios de la función.
            match p.clase {
                PointKind::Line => *l.veces.get_or_insert(0) += paso.next().unwrap_or(0),
                PointKind::Turn => *l.vueltas.get_or_insert(0) += paso.next().unwrap_or(0),
                PointKind::Value => pon(&mut l.valores, p.nombre, valor.next().flatten(), Valores::junta),
                PointKind::Pair => pon(&mut l.pares, p.nombre, par.next().flatten(), Par2D::junta),
            }
        }
        c
    }

    fn de_funcion(&self, f: &str) -> impl Iterator<Item = (&str, usize, &Linea)> {
        self.lineas.iter().filter(move |((g, ..), _)| g == f).map(|((_, fichero, n), l)| (fichero.as_str(), *n, l))
    }

    /// `max` es cuántas líneas de cada función; sin pedirlo, 40.
    pub fn texto(&self, max: usize) -> String {
        let max = if max == 0 { 40 } else { max };
        let mut s = String::from("\nCUÁNTAS VECES PASA POR CADA LÍNEA, Y CON QUÉ VALORES\n  Desde el arranque. Contar frena el programa, así que aquí no se dice dónde se va el tiempo: para eso, sin contar.\n");
        if self.procesos == 0 {
            s.push_str("  Todavía no ha pasado por ninguna de las líneas pedidas.\n");
            return s;
        }
        if self.perdidos > 0 {
            let _ = writeln!(s, "  Faltan las cuentas de {} hilos: no se pudo escribir en la carpeta de la sesión.", self.perdidos);
        }
        for f in &self.funciones {
            let fichero = self.de_funcion(f).next().map_or("", |l| corto(l.0));
            let (si, no): (Vec<_>, Vec<_>) = self.de_funcion(f).partition(|(.., l)| l.pasa());
            let _ = writeln!(s, "\n  {f} ({fichero})");
            if si.is_empty() {
                s.push_str("    No pasa nunca por aquí.\n");
                continue;
            }
            // Si no caben, las que más se repiten. De un bucle cuentan las vueltas: puede empezar
            // pocas veces y llevarse todo el trabajo.
            let mut orden: Vec<usize> = (0..si.len()).collect();
            orden.sort_by_key(|&i| std::cmp::Reverse(si[i].2.veces.max(si[i].2.vueltas)));
            orden.truncate(max);
            orden.sort_unstable();
            let mut vistos: Vec<(&str, &Valores)> = vec![];
            for (_, numero, l) in orden.iter().map(|&i| &si[i]) {
                let vueltas = match (l.vueltas, l.veces) {
                    (Some(v), Some(k)) if k > 0 => format!("  [{} vueltas, {} de media]", entero(v as f64), real(v as f64 / k as f64)),
                    (Some(v), _) => format!("  [{} vueltas]", entero(v as f64)),
                    _ => String::new(),
                };
                let _ = writeln!(s, "  {:>15}  {numero:>5} | {}{vueltas}", l.veces.map_or(String::new(), |v| entero(v as f64)), recorta(&l.texto));
                for (nombre, v) in l.valores.iter().filter_map(|(n, v)| Some((n, v.as_ref()?))) {
                    let igual = vistos.iter().find(|(_, o)| *o == v && v.clase != Clase::Bool && v.menor < v.mayor);
                    let _ = match igual {
                        Some((otro, _)) => writeln!(s, "{:>26}{nombre}: los mismos que {otro}", ""),
                        None => writeln!(s, "{:>26}{nombre}: {}", "", v.texto()),
                    };
                    vistos.push((nombre, v));
                }
                for (nombre, p2d) in l.pares.iter().filter_map(|(n, p)| Some((n, p.as_ref()?))) {
                    let _ = writeln!(s, "{:>26}{nombre} (2D): {}", "", p2d.texto());
                }
            }
            if si.len() > max {
                let _ = writeln!(s, "    Hay {} líneas más por las que pasa menos. Con --top=N (lineas, en el MCP) salen más.", si.len() - max);
            }
            if !no.is_empty() {
                let _ = writeln!(s, "    No pasa nunca por: {}.", tramos(no.iter().map(|(_, n, _)| *n)));
            }
        }
        s
    }

    pub fn json(&self) -> J {
        obj! {
            "hilos_sin_cuenta": self.perdidos,
            "funciones": J::Lista(self.funciones.iter().map(|f| obj! {
                "funcion": f.clone(),
                "lineas": J::Lista(self.de_funcion(f).map(|(fichero, numero, l)| obj! {
                    "fichero": fichero, "linea": numero, "texto": l.texto.clone(), "veces": l.veces, "vueltas": l.vueltas,
                    "valores": J::Obj(l.valores.iter().filter_map(|(k, v)| Some((k.clone(), v.as_ref()?.json()))).collect()),
                    "pares": J::Obj(l.pares.iter().filter_map(|(k, v)| Some((k.clone(), v.as_ref()?.json()))).collect()),
                }).collect())}).collect()),
        }
    }
}

impl Linea {
    fn pasa(&self) -> bool {
        self.veces.unwrap_or(0) + self.vueltas.unwrap_or(0) > 0
            || self.valores.iter().any(|v| v.1.is_some())
            || self.pares.iter().any(|v| v.1.is_some())
    }
}

/// `3-7, 12, 20-21`: números seguidos juntos. Entre dos líneas con código puede haber otras sin él.
fn tramos(n: impl Iterator<Item = usize>) -> String {
    let mut v: Vec<(usize, usize)> = vec![];
    for n in n {
        match v.last_mut() {
            Some(u) if u.1 + 1 == n => u.1 = n,
            _ => v.push((n, n)),
        }
    }
    v.iter().map(|(a, b)| if a == b { a.to_string() } else { format!("{a}-{b}") }).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Lo que apuntaría el programa con estos valores.
    fn valores(v: &[u64]) -> Valores {
        let mut p = vec![0u64; VALOR];
        (p[0], p[1]) = (v.len() as u64, 1);
        p[2] = *v.iter().min().unwrap();
        p[3] = *v.iter().max().unwrap();
        p[4] = v.iter().sum();
        let mut veces = BTreeMap::<u64, u64>::new();
        for x in v {
            let b = (64 - x.leading_zeros()) as usize;
            p[8 + b] += 1;
            p[8 + CUBOS + b] = (f64::from_bits(p[8 + CUBOS + b]) + *x as f64).to_bits();
            *veces.entry(*x).or_default() += 1;
        }
        for (i, (x, k)) in veces.into_iter().take(FRECUENTES).enumerate() {
            (p[8 + 2 * CUBOS + i], p[8 + 2 * CUBOS + FRECUENTES + i]) = (x, k);
        }
        Valores::de(&p).unwrap()
    }

    #[test]
    fn pocos_valores_grandes_que_lo_suman_casi_todo() {
        let mut v = vec![4; 98];
        v.extend([10_000, 12_000]);
        assert_eq!(valores(&v).texto(), "de 4 a 12.000, media 223,9; el 90 % ≤ 7; lo más repetido: 4 (98 %); el 2,0 % de las veces, con 8.192 o más, suma el 98 % del total");
        assert_eq!(valores(&[7, 7]).texto(), "siempre 7");
        assert_eq!(valores(&[0, 1, 1, 1]).texto(), "de 0 a 1, media 0,7500; lo más repetido: 1 (75 %)");
        let dos = |a: &[u64], b: &[u64]| {
            let mut x = valores(a);
            x.junta(&valores(b));
            x.texto()
        };
        assert_eq!(dos(&v[..50], &v[50..]), valores(&v).texto());
    }

    #[test]
    fn numeros_y_tramos() {
        assert_eq!([0.0, 999.0, 1000.0, -1234567.0].map(entero), ["0", "999", "1.000", "-1.234.567"]);
        assert_eq!([0.5, 2.25, 1e-9, 123.456].map(real), ["0,5000", "2,25", "1,000e-9", "123,5"]);
        assert_eq!([(0, 10), (1, 100_000), (99_999, 100_000), (5, 10)].map(|(a, b)| porciento(a, b)), ["0,0 %", "menos del 0,1 %", "más del 99 %", "50 %"]);
        assert_eq!(tramos([1, 2, 3, 7, 9, 10].into_iter()), "1-3, 7, 9-10");
    }
}
