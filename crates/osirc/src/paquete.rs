//! Manifiesto de un paquete OSIR, `osir.json` en la raíz del repositorio
//! (spec/paquetes.md): qué bibliotecas y qué programas instala `osirc install`.
//! Sin manifiesto, cada `.osir` de la raíz o de `src/` es una biblioteca.

use crate::cli::java_identifier;
use osir_plan::json::{self, Json, Key, Node, Pos};
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

pub const FILE: &str = "osir.json";
const PACKAGE_VERSION: u64 = 1;
const MAX_THREADS: u64 = 64;

#[derive(Debug)]
pub struct Package {
    pub name: String,
    pub version: Option<String>,
    pub description: Option<String>,
    pub libraries: Vec<Library>,
    pub programs: Vec<Program>,
    /// No había `osir.json`: las bibliotecas salen de buscar ficheros `.osir`.
    pub discovered: bool,
}

#[derive(Debug)]
pub struct Library {
    pub name: String,
    /// Relativas a la raíz del repositorio, ya comprobadas. Varias forman un solo módulo,
    /// como en un programa OSIR.
    pub sources: Vec<PathBuf>,
    pub threads: Threads,
    /// `"target": "auto"`: los bucles se reparten entre la CPU y la GPU (`build-lib --target=auto`).
    pub auto: Option<bool>,
    /// `config` y `scenario`: el código de ese escenario, que fija hilos y destino.
    pub scenario: Option<(PathBuf, String)>,
    /// Clase Java FFM; `None` con `"java": false`.
    pub java_class: Option<String>,
    pub java_package: Option<String>,
    /// Tipo del crate de Rust (`rust/<nombre>/`); `None` con `"rust": false`.
    pub rust_struct: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threads {
    /// Los de `osirc install --threads`, o 1.
    Default,
    Fixed(u32),
    /// Los núcleos de la máquina donde se instala (hasta 64).
    Auto,
}

#[derive(Debug)]
pub enum Build {
    Java { sources: Vec<PathBuf>, main: String },
    /// Programa C enlazado con bibliotecas del paquete.
    C { sources: Vec<PathBuf>, libraries: Vec<String> },
    /// Ejecutable de un paquete de cargo del repositorio (`cargo build --release`).
    Cargo { package: String },
    /// Programa OSIR (`osirc build-exe`). Varios ficheros forman un solo módulo: el
    /// último (el del `main`) pone la línea `module`, y los demás aportan sus funciones.
    /// Con `"target": "auto"`, sus bucles se reparten entre la CPU y la GPU, como en una biblioteca.
    /// Las funciones de `overrides` sustituyen a las del mismo nombre de `sources` (`instalar::override_functions`).
    Osir { sources: Vec<PathBuf>, overrides: Vec<PathBuf>, threads: Threads, auto: bool },
    /// Guion de Python que usa las bibliotecas del paquete. Se instala como fuente, con
    /// sus módulos y los otros ficheros que lee a su lado (`files`), y `bin/<name>` lo lanza pasándole la ruta instalada de cada
    /// biblioteca con su opción (`--gemv=…/libllm_gemv.so`).
    Python { script: PathBuf, modules: Vec<PathBuf>, files: Vec<PathBuf>, library_args: Vec<(String, String)> },
}

#[derive(Debug)]
pub struct Program {
    pub name: String,
    pub build: Build,
}

impl Package {
    /// Los ficheros de los que sale todo, con las rutas del manifiesto. Los de un programa de cargo no se saben.
    pub fn ficheros(&self) -> Result<Vec<&Path>, String> {
        let mut v: Vec<&PathBuf> = Vec::new();
        for l in &self.libraries {
            v.extend(&l.sources);
            v.extend(l.scenario.iter().map(|(config, _)| config));
        }
        for p in &self.programs {
            match &p.build {
                Build::Java { sources, .. } | Build::C { sources, .. } => v.extend(sources),
                Build::Osir { sources, overrides, .. } => v.extend(sources.iter().chain(overrides)),
                Build::Python { script, modules, files, .. } => v.extend(std::iter::once(script).chain(modules).chain(files)),
                Build::Cargo { .. } => return Err(format!("El programa «{}» es de cargo: ese paquete no se puede arrancar con --path", p.name)),
            }
        }
        Ok(v.into_iter().map(PathBuf::as_path).collect())
    }
}

/// Lee `osir.json` de `root` o, si no hay, busca las bibliotecas. `default_name` es el
/// nombre del paquete sin manifiesto (el del repositorio).
#[cfg(test)]
pub fn load(root: &Path, default_name: &str) -> Result<Package, String> {
    load_in(root, root, default_name)
}

/// Como [`load`], para el paquete del subdirectorio `root` de `repo` (`--path`): sus
/// rutas pueden subir con `..` mientras no salgan de `repo`.
pub fn load_in(root: &Path, repo: &Path, default_name: &str) -> Result<Package, String> {
    match fs::read_to_string(root.join(FILE)) {
        Ok(text) => parse_in(&text, (root, repo)).map_err(|(pos, m)| format!("{FILE}:{pos}: {m}")),
        Err(e) if e.kind() == ErrorKind::NotFound => discover(root, default_name),
        Err(e) => Err(format!("No se pudo leer {FILE}: {e}")),
    }
}

pub(crate) type R<T> = Result<T, (Pos, String)>;

/// El directorio del paquete y la raíz del repositorio (la misma sin `--path`).
type Base<'a> = (&'a Path, &'a Path);

#[cfg(test)]
pub fn parse(text: &str, root: &Path) -> R<Package> {
    parse_in(text, (root, root))
}

fn parse_in(text: &str, base: Base) -> R<Package> {
    let doc = json::parse(text)?;
    let top = object(&doc, "el manifiesto")?;
    let v = get(top, "osir_package").ok_or_else(|| {
        (doc.pos, format!("falta «osir_package», la versión del esquema (hoy, {PACKAGE_VERSION})"))
    })?;
    let n = uint(v, "osir_package")?;
    if n != PACKAGE_VERSION {
        return Err((v.pos, format!("este osirc solo entiende osir_package {PACKAGE_VERSION}, no {n}")));
    }
    check_keys(top, &["osir_package", "name", "version", "description", "libraries", "programs"], "el manifiesto")?;
    let name_node = get(top, "name").ok_or_else(|| (doc.pos, "falta «name», el nombre del paquete".to_string()))?;
    let name = string(name_node, "name")?;
    check_name(name, name_node.pos, "El paquete")?;
    let version = match get(top, "version") {
        Some(n) => {
            let v = string(n, "version")?;
            if v.is_empty() || !v.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c)) {
                return Err((n.pos, format!("versión «{v}» no válida: usa cifras, letras, «.», «-», «+» o «_», como 1.2.0")));
            }
            Some(v.to_string())
        }
        None => None,
    };
    let description = get(top, "description").map(|n| string(n, "description").map(str::to_string)).transpose()?;

    let mut libraries: Vec<Library> = Vec::new();
    if let Some(n) = get(top, "libraries") {
        for item in array(n, "libraries")? {
            let lib = library(item, base)?;
            if libraries.iter().any(|l| l.name == lib.name) {
                return Err((item.pos, format!("hay dos bibliotecas «{}»", lib.name)));
            }
            if let Some(class) = &lib.java_class
                && let Some(other) = libraries.iter().find(|l| {
                    l.java_class.as_ref() == Some(class) && l.java_package == lib.java_package
                })
            {
                return Err((
                    item.pos,
                    format!("la clase Java «{class}» ya es de la biblioteca «{}»: usa «java_class»", other.name),
                ));
            }
            libraries.push(lib);
        }
    }
    let mut programs: Vec<Program> = Vec::new();
    if let Some(n) = get(top, "programs") {
        for item in array(n, "programs")? {
            let p = program(item, base, &libraries)?;
            if programs.iter().any(|q| q.name == p.name) {
                return Err((item.pos, format!("hay dos programas «{}»", p.name)));
            }
            programs.push(p);
        }
    }
    if libraries.is_empty() && programs.is_empty() {
        return Err((doc.pos, "el paquete no tiene ni «libraries» ni «programs»: no hay nada que instalar".into()));
    }
    Ok(Package { name: name.to_string(), version, description, libraries, programs, discovered: false })
}

fn library(item: &Node, base: Base) -> R<Library> {
    let body = object(item, "cada biblioteca")?;
    check_keys(
        body,
        &["name", "source", "sources", "threads", "target", "config", "scenario", "java", "java_class", "java_package", "rust"],
        "la biblioteca",
    )?;
    let name_node = get(body, "name").ok_or_else(|| (item.pos, "a la biblioteca le falta «name»".to_string()))?;
    let name = string(name_node, "name")?;
    check_name(name, name_node.pos, "La biblioteca")?;
    let sources = match (get(body, "source"), get(body, "sources")) {
        (Some(_), Some(n)) => return Err((n.pos, "«sources» sobra con «source»: es un fichero o una lista".into())),
        (Some(n), None) => vec![rel_file(n, "source", base, "osir")?],
        (None, Some(n)) => osir_files(n, "sources", base)?,
        (None, None) => {
            return Err((item.pos, format!("a la biblioteca «{name}» le falta «source», su fichero .osir (o «sources», varios)")));
        }
    };
    let threads = threads(body)?;
    let auto = match get(body, "target") {
        None => None,
        Some(n) if get(body, "scenario").is_some() => {
            return Err((n.pos, "«target» sobra con «scenario»: el destino lo fija el escenario".into()));
        }
        Some(_) => target(body)?,
    };
    let scenario = match (get(body, "config"), get(body, "scenario")) {
        (None, None) => None,
        (Some(c), Some(s)) => {
            if let Some(t) = get(body, "threads") {
                return Err((t.pos, "«threads» sobra con «scenario»: los hilos los fija el escenario (machine.threads)".into()));
            }
            let config = rel_file(c, "config", base, "json")?;
            let scenario = string(s, "scenario")?;
            if scenario.is_empty() {
                return Err((s.pos, "«scenario» está vacío".into()));
            }
            Some((config, scenario.to_string()))
        }
        (Some(n), None) => return Err((n.pos, "«config» necesita «scenario»: el código es de un escenario".into())),
        (None, Some(n)) => return Err((n.pos, "«scenario» necesita «config», el fichero de escenarios".into())),
    };
    let java = match get(body, "java") {
        Some(Node { value: Json::Bool(b), .. }) => *b,
        Some(n) => return Err((n.pos, format!("«java» es true o false, no {}", n.value.kind()))),
        None => true,
    };
    let java_class = match get(body, "java_class") {
        Some(n) if !java => return Err((n.pos, "«java_class» sobra con \"java\": false".into())),
        Some(n) => {
            let class = string(n, "java_class")?;
            if !java_identifier(class) {
                return Err((n.pos, format!("«{class}» no es un nombre de clase Java")));
            }
            Some(class.to_string())
        }
        None if java => Some(java_class_for(name)),
        None => None,
    };
    let java_package = match get(body, "java_package") {
        Some(n) if !java => return Err((n.pos, "«java_package» sobra con \"java\": false".into())),
        Some(n) => {
            let package = string(n, "java_package")?;
            if !package.split('.').all(java_identifier) {
                return Err((n.pos, format!("«{package}» no es un nombre de paquete Java, como org.ejemplo.osir")));
            }
            Some(package.to_string())
        }
        None => None,
    };
    let rust = match get(body, "rust") {
        Some(Node { value: Json::Bool(b), .. }) => *b,
        Some(n) => return Err((n.pos, format!("«rust» es true o false, no {}", n.value.kind()))),
        None => true,
    };
    // El tipo de Rust se llama como la clase Java (CamelCase) si la hay.
    let rust_struct = rust.then(|| java_class.clone().unwrap_or_else(|| java_class_for(name)));
    Ok(Library { name: name.to_string(), sources, threads, auto, scenario, java_class, java_package, rust_struct })
}

/// Una lista de ficheros `.osir`, que no puede estar vacía.
fn osir_files(list: &Node, key: &str, base: Base) -> R<Vec<PathBuf>> {
    let files = array(list, key)?.iter().map(|n| rel_file(n, key, base, "osir")).collect::<R<Vec<_>>>()?;
    if files.is_empty() {
        return Err((list.pos, format!("«{key}» está vacío")));
    }
    Ok(files)
}

/// `threads`: de 1 a 64, o `"auto"`; sin él, los de `--threads`.
/// `target`: si es `"auto"`, o `None` si no está.
fn target(body: &[(Key, Node)]) -> R<Option<bool>> {
    let Some(n) = get(body, "target") else { return Ok(None) };
    match string(n, "target")? {
        "cpu" => Ok(Some(false)),
        "auto" => Ok(Some(true)),
        t => Err((n.pos, format!("«target» es \"cpu\" o \"auto\" (la CPU y la GPU), no \"{t}\""))),
    }
}

fn threads(body: &[(Key, Node)]) -> R<Threads> {
    Ok(match get(body, "threads") {
        None => Threads::Default,
        Some(n @ Node { value: Json::Str(s), .. }) => {
            if s != "auto" {
                return Err((n.pos, format!("«threads» es un número de 1 a {MAX_THREADS} o \"auto\", no \"{s}\"")));
            }
            Threads::Auto
        }
        Some(n) => {
            let t = uint(n, "threads")?;
            if !(1..=MAX_THREADS).contains(&t) {
                return Err((n.pos, format!("«threads» va de 1 a {MAX_THREADS}, no {t}")));
            }
            Threads::Fixed(t as u32)
        }
    })
}

fn program(item: &Node, base: Base, libraries: &[Library]) -> R<Program> {
    let body = object(item, "cada programa")?;
    check_keys(
        body,
        &["name", "sources", "libraries", "cargo_package", "osir", "overrides", "threads", "target", "python", "modules", "files", "library_args", "java", "main_class"],
        "el programa",
    )?;
    let name_node = get(body, "name").ok_or_else(|| (item.pos, "al programa le falta «name»".to_string()))?;
    let name = string(name_node, "name")?;
    check_name(name, name_node.pos, "El programa")?;
    if let Some(j) = get(body, "java") {
        check_keys(body, &["name", "java", "main_class"], "el programa Java")?;
        let entry = get(body, "main_class").ok_or_else(|| (j.pos, "falta «main_class» para Java".to_string()))?;
        let main = string(entry, "main_class")?;
        if !main.split('.').all(java_identifier) {
            return Err((entry.pos, format!("Clase principal de Java no válida «{main}»")));
        }
        let sources = array(j, "java")?.iter()
            .map(|n| rel_file(n, "java", base, "java")).collect::<R<Vec<_>>>()?;
        if sources.is_empty() {
            return Err((j.pos, "«java» está vacío".into()));
        }
        return Ok(Program { name: name.into(), build: Build::Java { sources, main: main.into() } });
    }
    if let Some(entry) = get(body, "main_class") {
        return Err((entry.pos, "«main_class» requiere «java»".into()));
    }
    if let Some(py) = get(body, "python") {
        if let Some((k, n)) = body
            .iter()
            .find(|(k, _)| ["sources", "libraries", "cargo_package", "osir", "overrides", "threads", "target"].contains(&k.name.as_str()))
        {
            return Err((n.pos, format!("«{}» sobra en un programa de Python («python»)", k.name)));
        }
        let script = rel_file(py, "python", base, "py")?;
        // Todos van al mismo directorio: dos ficheros con el mismo nombre chocarían.
        let (mut modules, mut files): (Vec<PathBuf>, Vec<PathBuf>) = (Vec::new(), Vec::new());
        for (key, ext) in [("modules", Some("py")), ("files", None)] {
            let Some(m) = get(body, key) else { continue };
            for n in array(m, key)? {
                let f = rel_file(n, key, base, ext)?;
                if std::iter::once(&script).chain(&modules).chain(&files).any(|x| x.file_name() == f.file_name()) {
                    return Err((n.pos, format!("«{}» se llama como otro fichero del programa", f.display())));
                }
                if ext.is_some() { modules.push(f) } else { files.push(f) }
            }
        }
        let mut library_args = Vec::new();
        if let Some(a) = get(body, "library_args") {
            for (k, n) in object(a, "library_args")? {
                let opt = &k.name;
                let ok = opt.len() > 2
                    && opt.starts_with("--")
                    && opt[2..].chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
                if !ok {
                    return Err((n.pos, format!("«{opt}» no es una opción como --gemv")));
                }
                let lib = string(n, "library_args")?;
                if !libraries.iter().any(|l| l.name == lib) {
                    return Err((n.pos, format!("«{lib}» no es una biblioteca del paquete")));
                }
                library_args.push((opt.clone(), lib.to_string()));
            }
        }
        return Ok(Program { name: name.to_string(), build: Build::Python { script, modules, files, library_args } });
    }
    for k in ["modules", "files", "library_args"] {
        if let Some(n) = get(body, k) {
            return Err((n.pos, format!("«{k}» es para programas de Python («python»)")));
        }
    }
    if let Some(o) = get(body, "osir") {
        if let Some((k, n)) = body.iter().find(|(k, _)| ["sources", "libraries", "cargo_package"].contains(&k.name.as_str())) {
            return Err((n.pos, format!("«{}» sobra en un programa OSIR («osir»)", k.name)));
        }
        let sources = osir_files(o, "osir", base)?;
        let overrides = get(body, "overrides").map_or(Ok(Vec::new()), |c| osir_files(c, "overrides", base))?;
        let build = Build::Osir { sources, overrides, threads: threads(body)?, auto: target(body)? == Some(true) };
        return Ok(Program { name: name.to_string(), build });
    }
    for k in ["overrides", "threads", "target"] {
        if let Some(t) = get(body, k) {
            return Err((t.pos, format!("«{k}» es para programas OSIR («osir»)")));
        }
    }
    let build = match (get(body, "sources"), get(body, "cargo_package")) {
        (Some(s), None) => {
            let mut sources = Vec::new();
            for n in array(s, "sources")? {
                sources.push(rel_file(n, "sources", base, "c")?);
            }
            if sources.is_empty() {
                return Err((s.pos, "«sources» está vacío".into()));
            }
            let libs = match get(body, "libraries") {
                Some(l) => {
                    let mut names = Vec::new();
                    for n in array(l, "libraries")? {
                        let lib = string(n, "libraries")?;
                        if !libraries.iter().any(|x| x.name == lib) {
                            let known: Vec<&str> = libraries.iter().map(|x| x.name.as_str()).collect();
                            return Err((
                                n.pos,
                                format!(
                                    "«{lib}» no es una biblioteca del paquete{}",
                                    if known.is_empty() { String::new() } else { format!(" (hay {})", known.join(", ")) }
                                ),
                            ));
                        }
                        names.push(lib.to_string());
                    }
                    names
                }
                None => libraries.iter().map(|l| l.name.clone()).collect(),
            };
            Build::C { sources, libraries: libs }
        }
        (None, Some(c)) => {
            if let Some(l) = get(body, "libraries") {
                return Err((l.pos, "«libraries» es para programas C: un paquete de cargo enlaza lo que dice su Cargo.toml".into()));
            }
            let package = string(c, "cargo_package")?;
            if package.is_empty() || !package.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-') {
                return Err((c.pos, format!("«{package}» no es un nombre de paquete de cargo")));
            }
            Build::Cargo { package: package.to_string() }
        }
        (Some(_), Some(c)) => {
            return Err((c.pos, "un programa es C («sources») o de cargo («cargo_package»), no las dos cosas".into()));
        }
        (None, None) => {
            return Err((
                item.pos,
                format!("al programa «{name}» le falta «osir» (OSIR), «sources» (C), «cargo_package» (Rust), «java» o «python»"),
            ));
        }
    };
    Ok(Program { name: name.to_string(), build })
}

/// Sin `osir.json`: cada `.osir` de la raíz y de `src/` es una biblioteca con su nombre.
fn discover(root: &Path, name: &str) -> Result<Package, String> {
    check_name(name, Pos { line: 1, col: 1 }, "El paquete").map_err(|(_, m)| {
        format!("{m}. Sin {FILE} el paquete se llama como el repositorio: añade {FILE} con «name».")
    })?;
    let mut libraries: Vec<Library> = Vec::new();
    for dir in [root.to_path_buf(), root.join("src")] {
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "osir") && p.is_file())
            .collect();
        files.sort();
        for f in files {
            let rel = f.strip_prefix(root).unwrap_or(&f).to_path_buf();
            let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
            check_name(&stem, Pos { line: 1, col: 1 }, "La biblioteca").map_err(|(_, m)| {
                format!("{}: {m}. Renómbralo o declara la biblioteca en {FILE}.", rel.display())
            })?;
            if libraries.iter().any(|l| l.name == stem) {
                return Err(format!(
                    "Hay dos ficheros {stem}.osir (en la raíz y en src/): declara las bibliotecas en {FILE}."
                ));
            }
            libraries.push(Library {
                rust_struct: Some(java_class_for(&stem)),
                java_class: Some(java_class_for(&stem)),
                name: stem,
                sources: vec![rel],
                threads: Threads::Default,
                auto: None,
                scenario: None,
                java_package: None,
            });
        }
    }
    if libraries.is_empty() {
        return Err(format!(
            "El repositorio no tiene {FILE} ni ficheros .osir en la raíz o en src/: no hay nada que instalar."
        ));
    }
    Ok(Package {
        name: name.to_string(),
        version: None,
        description: None,
        libraries,
        programs: Vec::new(),
        discovered: true,
    })
}

/// Nombre de un paquete, biblioteca o programa: sirve de nombre de fichero (`lib<x>.so`,
/// `bin/<x>`, el recibo) y para `-l<x>` y pkg-config.
pub fn valid_name(name: &str) -> bool {
    name.len() <= 64
        && name.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
}

fn check_name(name: &str, pos: Pos, what: &str) -> R<()> {
    if valid_name(name) {
        Ok(())
    } else {
        Err((
            pos,
            format!("{what} «{name}» no tiene un nombre válido: empieza por letra o cifra y sigue con letras, cifras, «_», «.» o «-» (hasta 64)"),
        ))
    }
}

/// Clase Java por defecto: `float_exp3` → `FloatExp3`.
fn java_class_for(name: &str) -> String {
    let mut out = String::new();
    for part in name.split(['_', '-', '.']).filter(|p| !p.is_empty()) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    if !out.starts_with(|c: char| c.is_alphabetic()) {
        out.insert_str(0, "Osir");
    }
    out
}

/// Ruta relativa a un fichero `.ext` del repositorio. No puede salir de él, ni con
/// `..` ni con un enlace simbólico.
/// Un fichero del repositorio, con la extensión `ext` si se pide una.
fn rel_file<'e>(n: &Node, what: &str, (root, repo): Base, ext: impl Into<Option<&'e str>>) -> R<PathBuf> {
    let s = string(n, what)?;
    let p = Path::new(s);
    // En un subdirectorio (`--path`) se puede subir con `..`, sin salir del repositorio.
    let up = root != repo;
    if s.is_empty()
        || !p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir) || (up && c == Component::ParentDir))
    {
        let rule = if up { "sin salir del repositorio" } else { "sin «..»" };
        return Err((n.pos, format!("«{what}» es una ruta relativa dentro del repositorio, {rule}: no «{s}»")));
    }
    if let Some(ext) = ext.into().filter(|e| p.extension().is_none_or(|x| x != *e)) {
        return Err((n.pos, format!("«{what}» debe ser un fichero .{ext}, no «{s}»")));
    }
    let outside = || (n.pos, format!("«{s}» sale del repositorio"));
    let real = root.join(p).canonicalize().map_err(|_| (n.pos, format!("no existe «{s}» en el repositorio")))?;
    let base = repo.canonicalize().map_err(|_| outside())?;
    if !real.starts_with(&base) {
        return Err(outside());
    }
    if !real.is_file() {
        return Err((n.pos, format!("«{s}» no es un fichero")));
    }
    Ok(p.to_path_buf())
}

pub(crate) fn get<'a>(obj: &'a [(Key, Node)], key: &str) -> Option<&'a Node> {
    obj.iter().find(|(k, _)| k.name == key).map(|(_, v)| v)
}

pub(crate) fn object<'a>(n: &'a Node, what: &str) -> R<&'a [(Key, Node)]> {
    match &n.value {
        Json::Obj(o) => Ok(o),
        v => Err((n.pos, format!("{what} debe ser un objeto JSON y es {}", v.kind()))),
    }
}

pub(crate) fn array<'a>(n: &'a Node, what: &str) -> R<&'a [Node]> {
    match &n.value {
        Json::Arr(a) => Ok(a),
        v => Err((n.pos, format!("«{what}» debe ser una lista y es {}", v.kind()))),
    }
}

pub(crate) fn string<'a>(n: &'a Node, what: &str) -> R<&'a str> {
    match &n.value {
        Json::Str(s) => Ok(s),
        v => Err((n.pos, format!("«{what}» debe ser una cadena y es {}", v.kind()))),
    }
}

pub(crate) fn uint(n: &Node, what: &str) -> R<u64> {
    match &n.value {
        Json::Num(s) => s.parse().map_err(|_| (n.pos, format!("«{what}» debe ser un entero no negativo, no {s}"))),
        v => Err((n.pos, format!("«{what}» debe ser un número y es {}", v.kind()))),
    }
}

pub(crate) fn check_keys(obj: &[(Key, Node)], known: &[&str], what: &str) -> R<()> {
    match obj.iter().find(|(k, _)| !known.contains(&k.name.as_str())) {
        Some((k, _)) => Err((k.pos, format!("clave desconocida «{}» en {what}: se admiten {}", k.name, known.join(", ")))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        for f in ["src/a.osir", "src/b.osir", "demo.c", "esc.json", "run.py", "src/run.py"] {
            fs::write(dir.path().join(f), "").unwrap();
        }
        dir
    }

    fn err(text: &str) -> String {
        let dir = repo();
        let (pos, m) = parse(text, dir.path()).unwrap_err();
        format!("{pos}: {m}")
    }

    #[test]
    fn manifiesto_completo() {
        let dir = repo();
        let p = parse(
            r#"{"osir_package": 1, "name": "demo", "version": "0.2.0",
                "libraries": [
                  {"name": "float_exp3", "source": "src/a.osir", "threads": 8},
                  {"name": "b", "source": "./src/b.osir", "config": "esc.json", "scenario": "grande",
                   "java_class": "Bee", "java_package": "org.demo"},
                  {"name": "c", "source": "src/a.osir", "threads": "auto", "java": false}],
                "programs": [
                  {"name": "demo", "sources": ["demo.c"], "libraries": ["b"]},
                  {"name": "todo", "sources": ["demo.c"]},
                  {"name": "osirc", "cargo_package": "osirc"}]}"#,
            dir.path(),
        )
        .unwrap();
        assert_eq!(p.name, "demo");
        assert_eq!(p.version.as_deref(), Some("0.2.0"));
        let [a, b, c] = &p.libraries[..] else { panic!() };
        assert_eq!((a.threads, a.java_class.as_deref()), (Threads::Fixed(8), Some("FloatExp3")));
        assert_eq!(b.scenario, Some((PathBuf::from("esc.json"), "grande".into())));
        assert_eq!((b.java_class.as_deref(), b.java_package.as_deref()), (Some("Bee"), Some("org.demo")));
        assert_eq!((c.threads, c.java_class.as_deref()), (Threads::Auto, None));
        let [d, t, o] = &p.programs[..] else { panic!() };
        assert!(matches!(&d.build, Build::C { libraries, .. } if libraries == &["b"]));
        assert!(matches!(&t.build, Build::C { libraries, .. } if libraries.len() == 3));
        assert!(matches!(&o.build, Build::Cargo { package } if package == "osirc"));
    }

    #[test]
    fn errores_con_posicion() {
        let head = r#"{"osir_package": 1, "name": "p", "#;
        for (body, expected) in [
            (r#""libraries": [{"name": "a", "source": "../a.osir"}]}"#, "1:72: «source» es una ruta relativa dentro del repositorio, sin «..»"),
            (r#""libraries": [{"name": "a", "source": "/etc/a.osir"}]}"#, "sin «..»"),
            (r#""libraries": [{"name": "a", "source": "demo.c"}]}"#, "debe ser un fichero .osir"),
            (r#""libraries": [{"name": "a", "source": "src/z.osir"}]}"#, "no existe «src/z.osir»"),
            (r#""libraries": [{"name": "a b", "source": "src/a.osir"}]}"#, "La biblioteca «a b» no tiene un nombre válido"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "threads": 0}]}"#, "«threads» va de 1 a 64"),
            (r#""libraries": [{"name": "a"}]}"#, "le falta «source»"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "sources": ["src/b.osir"]}]}"#, "«sources» sobra con «source»"),
            (r#""libraries": [{"name": "a", "sources": []}]}"#, "«sources» está vacío"),
            (r#""libraries": [{"name": "a", "sources": ["../a.osir"]}]}"#, "sin «..»"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "target": "gpu"}]}"#, "«target» es \"cpu\" o \"auto\""),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "target": "auto", "config": "esc.json", "scenario": "x"}]}"#, "«target» sobra con «scenario»"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "threads": "todos"}]}"#, "o \"auto\""),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "threads": 2, "config": "esc.json", "scenario": "x"}]}"#, "«threads» sobra con «scenario»"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "config": "esc.json"}]}"#, "«config» necesita «scenario»"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "java": false, "java_class": "A"}]}"#, "«java_class» sobra"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "java_class": "int"}]}"#, "«int» no es un nombre de clase Java"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir", "hilos": 2}]}"#, "clave desconocida «hilos» en la biblioteca"),
            (r#""libraries": [{"name": "a", "source": "src/a.osir"}, {"name": "a", "source": "src/b.osir"}]}"#, "hay dos bibliotecas «a»"),
            (r#""libraries": [{"name": "a_b", "source": "src/a.osir"}, {"name": "a-b", "source": "src/b.osir"}]}"#, "la clase Java «AB» ya es de la biblioteca «a_b»"),
            (r#""programs": [{"name": "x", "sources": ["demo.c"], "libraries": ["z"]}]}"#, "«z» no es una biblioteca del paquete"),
            (r#""programs": [{"name": "x", "sources": ["demo.c"], "cargo_package": "y"}]}"#, "no las dos cosas"),
            (r#""programs": [{"name": "x"}]}"#, "le falta «osir» (OSIR), «sources» (C), «cargo_package» (Rust), «java» o «python»"),
            (r#""programs": [{"name": "x", "python": "demo.c"}]}"#, "«python» debe ser un fichero .py"),
            (r#""programs": [{"name": "x", "python": "run.py", "osir": []}]}"#, "«osir» sobra en un programa de Python"),
            (r#""programs": [{"name": "x", "python": "run.py", "modules": ["src/run.py"]}]}"#, "se llama como otro fichero"),
            (r#""programs": [{"name": "x", "python": "run.py", "library_args": {"gemv": "a"}}]}"#, "no es una opción como --gemv"),
            (r#""programs": [{"name": "x", "python": "run.py", "library_args": {"--gemv": "z"}}]}"#, "«z» no es una biblioteca del paquete"),
            (r#""programs": [{"name": "x", "sources": ["demo.c"], "modules": []}]}"#, "«modules» es para programas de Python"),
            (r#""programs": [{"name": "x", "sources": ["demo.c"], "files": []}]}"#, "«files» es para programas de Python"),
            (r#""programs": [{"name": "x", "python": "run.py", "files": ["src/run.py"]}]}"#, "se llama como otro fichero"),
            (r#""programs": [{"name": "x", "python": "run.py", "files": ["../demo.c"]}]}"#, "sin «..»"),
            (r#""programs": [{"name": "x", "python": "run.py", "files": ["nada.cu"]}]}"#, "no existe «nada.cu»"),
            (r#""programs": [{"name": "x", "osir": ["a.c"]}]}"#, "«osir» debe ser un fichero .osir"),
            (r#""programs": [{"name": "x", "osir": [], "sources": []}]}"#, "«sources» sobra en un programa OSIR"),
            (r#""programs": [{"name": "x", "sources": ["a.c"], "threads": 2}]}"#, "«threads» es para programas OSIR"),
            (r#""programs": [{"name": "x", "sources": ["a.c"], "target": "auto"}]}"#, "«target» es para programas OSIR"),
            (r#""programs": [{"name": "x", "osir": ["src/a.osir"], "target": "gpu"}]}"#, "«target» es \"cpu\" o \"auto\""),
            (r#""programs": [{"name": "x", "python": "run.py", "target": "auto"}]}"#, "«target» sobra en un programa de Python"),
            (r#""programs": [{"name": "x", "sources": ["demo.c"], "overrides": ["src/a.osir"]}]}"#, "«overrides» es para programas OSIR"),
            (r#""programs": [{"name": "x", "osir": ["src/a.osir"], "overrides": ["src/no.osir"]}]}"#, "src/no.osir"),
            (r#""libraries": [{"name": "x", "source": "src/a.osir", "rust": 1}]}"#, "«rust» es true o false"),
            (r#""programs": []}"#, "no hay nada que instalar"),
        ] {
            let e = err(&format!("{head}{body}"));
            assert!(e.contains(expected), "{body}\n  → {e}");
        }
        // Un programa OSIR de varios ficheros, con sus hilos; sin «rust» hay crate.
        let ok = parse(
            &format!(r#"{head}"libraries": [{{"name": "a", "source": "src/a.osir", "rust": false}}, {{"name": "b", "source": "src/b.osir"}}], "programs": [{{"name": "x", "osir": ["src/a.osir", "src/b.osir"], "threads": "auto"}}, {{"name": "y", "osir": ["src/a.osir"], "target": "auto"}}]}}"#),
            repo().path(),
        )
        .unwrap();
        assert_eq!((ok.libraries[0].rust_struct.as_deref(), ok.libraries[1].rust_struct.as_deref()), (None, Some("B")));
        assert!(matches!(&ok.programs[0].build, Build::Osir { sources, threads: Threads::Auto, auto: false, .. } if sources.len() == 2));
        assert!(matches!(&ok.programs[1].build, Build::Osir { auto: true, .. }));
        // El mismo programa con unas funciones de otro fichero en lugar de las suyas.
        let otro = parse(&format!(r#"{head}"programs": [{{"name": "x", "osir": ["src/a.osir"], "overrides": ["src/b.osir"]}}]}}"#), repo().path()).unwrap();
        assert!(matches!(&otro.programs[0].build, Build::Osir { sources, overrides, .. } if sources.len() == 1 && overrides.len() == 1));
        assert_eq!(otro.ficheros().unwrap().len(), 2);
        assert_eq!((ok.libraries[0].auto, ok.libraries[0].sources.len()), (None, 1));
        // Una biblioteca de varios ficheros, para la CPU y la GPU.
        let ok = parse(
            &format!(r#"{head}"libraries": [{{"name": "a", "sources": ["src/a.osir", "src/b.osir"], "target": "auto"}}]}}"#),
            repo().path(),
        )
        .unwrap();
        assert_eq!((ok.libraries[0].auto, ok.libraries[0].sources.len()), (Some(true), 2));
        assert!(err(r#"{"name": "p"}"#).contains("falta «osir_package»"));
        assert!(err(r#"{"osir_package": 2, "name": "p"}"#).contains("solo entiende osir_package 1, no 2"));
        assert!(err(r#"{"osir_package": 1, "libraries": []}"#).contains("falta «name»"));
    }

    #[test]
    fn sin_manifiesto_cada_osir_es_una_biblioteca() {
        let dir = repo();
        fs::write(dir.path().join("raiz.osir"), "").unwrap();
        let p = load(dir.path(), "mi-repo").unwrap();
        assert!(p.discovered);
        assert_eq!(p.name, "mi-repo");
        let names: Vec<(&str, &str)> = p
            .libraries
            .iter()
            .map(|l| (l.name.as_str(), l.java_class.as_deref().unwrap()))
            .collect();
        assert_eq!(names, [("raiz", "Raiz"), ("a", "A"), ("b", "B")]);
        let vacio = tempfile::tempdir().unwrap();
        assert!(load(vacio.path(), "x").unwrap_err().contains("no hay nada que instalar"));
    }

    /// El propio repositorio es un paquete: `osirc install .` instala osirc.
    #[test]
    fn el_repositorio_es_un_paquete() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let p = load(&root, "otro-nombre").unwrap();
        assert!(!p.discovered);
        assert_eq!(p.name, "osir");
        assert!(p.libraries.is_empty());
        assert_eq!(p.programs.len(), 1);
        assert!(matches!(&p.programs[0].build, Build::Cargo { package } if package == "osirc"));
        for (dir, name) in [("engine", "osir-llm"), ("engine/cluster", "osir-llm-cluster")] {
            let root = root.canonicalize().unwrap();
            let package = load_in(&root.join(dir), &root, "").unwrap();
            assert!(package.programs.iter().any(|p| p.name == name));
        }
    }

    #[test]
    fn clase_java_por_defecto() {
        assert_eq!(java_class_for("float_exp3"), "FloatExp3");
        assert_eq!(java_class_for("lz4osir"), "Lz4osir");
        assert_eq!(java_class_for("2d-conv"), "Osir2dConv");
        assert_eq!(java_class_for("a.b-c_d"), "ABCD");
    }
}
