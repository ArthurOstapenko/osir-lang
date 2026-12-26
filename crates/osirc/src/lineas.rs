//! `--lines`: a qué línea de OSIR corresponde cada instrucción (spec/observe.md).
//!
//! El código máquina es el mismo que sin la opción. Las líneas van aparte: en macOS, en
//! `<salida>.dSYM`, y en Linux, en secciones que no se cargan al ejecutar. En los dos,
//! `<salida>.lines` guarda el texto con el que se compiló.
use osir_core::{Module, Span};
use osir_llvm::lines::{Lines, record};
use osir_llvm::{LowerError, emit_llvm_ir};
use osir_plan::ModulePlan;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{fs, io};

pub struct Lineas {
    lineas: Lines,
    textos: Textos,
}

/// El programa y las bibliotecas de `--recipes`, cada uno con sus números de línea.
pub struct Textos {
    /// Funciones que vienen de `--recipes`.
    de_recetas: BTreeSet<String>,
    programa: Texto,
    recetas: Texto,
}

impl Textos {
    pub fn de(module: &Module, programa: &str, recetas: Option<&str>) -> Self {
        Self { de_recetas: module.library_functions.clone(), ..Self::sin_leer(programa, recetas) }
    }

    /// Los mismos textos cuando todavía no hay un módulo.
    pub fn sin_leer(programa: &str, recetas: Option<&str>) -> Self {
        Self { de_recetas: BTreeSet::new(), programa: Texto::de(&[programa]), recetas: Texto::de(&ficheros(recetas)) }
    }

    /// El fichero, como lo escribió quien compila, y la posición en él.
    pub fn donde(&self, receta: bool, span: Span) -> (String, Span) {
        let texto = if receta { &self.recetas } else { &self.programa };
        match texto.trozo(span.line) {
            Some(t) => (t.ruta.clone(), Span { line: span.line - t.desde + t.primera, ..span }),
            None => (String::new(), span),
        }
    }

    /// En qué fichero está la línea `linea` de una función, y cuál es en él.
    pub fn sitio(&self, funcion: &str, linea: usize) -> (String, usize) {
        self.texto(funcion).sitio(linea).unwrap_or_default()
    }

    /// Lo que pone en esa línea.
    pub fn linea(&self, funcion: &str, linea: usize) -> &str {
        self.texto(funcion).texto.lines().nth(linea.wrapping_sub(1)).unwrap_or_default().trim()
    }

    fn texto(&self, funcion: &str) -> &Texto {
        if self.de_recetas.contains(funcion) { &self.recetas } else { &self.programa }
    }
}

/// Un texto hecho de varios ficheros: en qué línea empieza cada uno, cuál es y por qué línea suya.
struct Texto {
    trozos: Vec<Trozo>,
    texto: String,
}

struct Trozo {
    desde: usize,
    ruta: String,
    absoluta: String,
    /// Qué línea del fichero es la primera.
    primera: usize,
}

impl Trozo {
    fn nuevo(desde: usize, ruta: &str, primera: usize) -> Self {
        Self { desde, ruta: ruta.to_string(), absoluta: absoluta(ruta), primera }
    }
}

/// `;@file RUTA LÍNEA`: lo que sigue es de ese fichero desde esa línea. Lo ponen los guiones que
/// juntan un programa con sus bibliotecas antes de compilarlo.
pub const MARCA: &str = ";@file ";

impl Texto {
    /// `ficheros` van uno detrás de otro, separados por un salto de línea.
    fn de(ficheros: &[&str]) -> Self {
        let mut t = Texto { trozos: vec![], texto: String::new() };
        let mut n = 1;
        for f in ficheros {
            t.trozos.push(Trozo::nuevo(n, f, 1));
            let texto = fs::read_to_string(f).unwrap_or_default();
            for (i, l) in texto.lines().enumerate() {
                if let Some((ruta, linea)) = l.strip_prefix(MARCA).and_then(|r| r.trim().rsplit_once(' '))
                    && let Ok(linea) = linea.parse()
                {
                    t.trozos.push(Trozo::nuevo(n + i + 1, ruta, linea));
                }
            }
            n += texto.matches('\n').count() + 1;
            t.texto.push_str(&texto);
            t.texto.push('\n');
        }
        t
    }

    fn sitio(&self, linea: usize) -> Option<(String, usize)> {
        let t = self.trozo(linea)?;
        Some((t.absoluta.clone(), linea - t.desde + t.primera))
    }

    fn trozo(&self, linea: usize) -> Option<&Trozo> {
        self.trozos.iter().rev().find(|t| t.desde <= linea)
    }

    /// El texto de cada fichero, con cada línea en su número.
    fn por_fichero(&self, salen: &mut BTreeMap<String, Vec<String>>) {
        for (i, l) in self.texto.lines().enumerate() {
            let Some((ruta, n)) = self.sitio(i + 1) else { continue };
            let lineas = salen.entry(ruta).or_default();
            if lineas.len() < n {
                lineas.resize(n, String::new());
            }
            lineas[n - 1] = l.to_string();
        }
    }
}

fn absoluta(ruta: &str) -> String {
    fs::canonicalize(ruta).unwrap_or_else(|_| PathBuf::from(ruta)).to_string_lossy().into_owned()
}

/// Los ficheros de `--recipes=A,B`, como los separa `main`.
pub fn ficheros(recetas: Option<&str>) -> Vec<&str> {
    match recetas {
        None => vec![],
        Some(uno) if Path::new(uno).exists() => vec![uno],
        Some(varios) => varios.split(',').collect(),
    }
}

/// Baja el módulo a LLVM y, si se pidió, apunta las líneas.
pub fn bajar(
    module: &Module, plan: &ModulePlan, pedidas: bool, programa: &str, recetas: Option<&str>,
) -> Result<(String, Option<Lineas>), LowerError> {
    if !pedidas {
        return Ok((emit_llvm_ir(module, plan)?, None));
    }
    let (ll, lineas) = record(|| emit_llvm_ir(module, plan));
    Ok((ll?, Some(Lineas { lineas, textos: Textos::de(module, programa, recetas) })))
}

impl Lineas {
    pub fn anotar(&self, ll: &str, renombrados: &[(&str, &str)]) -> String {
        self.lineas.annotate(ll, renombrados, |funcion, linea| self.textos.sitio(funcion, linea))
    }

    /// Guarda junto al binario el texto con el que se compiló: mientras se observa un programa, su
    /// fuente puede estar cambiando.
    pub fn guardar(&self, salida: &Path) -> io::Result<()> {
        let mut ficheros = BTreeMap::new();
        self.textos.recetas.por_fichero(&mut ficheros);
        self.textos.programa.por_fichero(&mut ficheros);
        let mut out = String::from(CABECERA);
        for (ruta, lineas) in ficheros {
            out.push_str(&format!("{} {ruta}\n", lineas.len()));
            for l in lineas {
                out.push_str(&l);
                out.push('\n');
            }
        }
        fs::write(junto(salida), out)
    }
}

const CABECERA: &str = "osir-lines 1\n";

fn junto(binario: &Path) -> PathBuf {
    let mut r = binario.as_os_str().to_owned();
    r.push(".lines");
    r.into()
}

/// Las líneas de cada fichero con el que se compiló `binario`.
pub fn leer(binario: &Path) -> BTreeMap<String, Vec<String>> {
    let mut salen = BTreeMap::new();
    let Ok(texto) = fs::read_to_string(junto(binario)) else { return salen };
    let Some(resto) = texto.strip_prefix(CABECERA) else { return salen };
    let mut l = resto.lines();
    while let Some((n, ruta)) = l.next().and_then(|c| c.split_once(' ')) {
        let Ok(n) = n.parse() else { break };
        salen.insert(ruta.to_string(), l.by_ref().take(n).map(str::to_string).collect());
    }
    salen
}

/// En macOS el ejecutable solo apunta a los objetos: hay que juntar sus líneas en el `.dSYM`
/// antes de borrarlos.
pub fn recoger(lineas: &Lineas, salida: &Path) -> io::Result<()> {
    lineas.guardar(salida)?;
    if !cfg!(target_os = "macos") {
        return Ok(());
    }
    let mut dsym = salida.as_os_str().to_owned();
    dsym.push(".dSYM");
    let out = Command::new("dsymutil").arg(salida).arg("-o").arg(&dsym).output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!("dsymutil: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(())
}
