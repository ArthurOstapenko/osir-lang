//! `osirc install` y `osirc uninstall` (spec/paquetes.md). `install` baja un paquete
//! OSIR de GitHub (o de otro repositorio git, o de un directorio local), compila sus
//! bibliotecas con `osirc build-lib` y sus programas, y lo deja en un prefijo
//! (`~/.osir` por defecto):
//!
//! - `bin/`: los programas;
//! - `lib/`: las bibliotecas nativas, y en `lib/pkgconfig/` su `.pc` para compilar en C;
//! - `include/`: la cabecera C de cada biblioteca;
//! - `java/`: la clase Java FFM de cada biblioteca, en fuente y en `.jar`;
//! - `env`: lo que hay que cargar en la shell (`PATH`, `PKG_CONFIG_PATH`, `CLASSPATH`);
//! - `share/osir/paquetes/<paquete>.json`: el recibo, con los ficheros instalados.
//!
//! Todo se compila antes en un directorio de preparación dentro del prefijo. Solo si
//! todo sale bien se mueve a su sitio, con `rename`: no quedan ficheros a medias, y un
//! programa que esté usando la biblioteca anterior sigue con ella.

use crate::paquete::{self, Build, Library, Package, Program, Threads};
use crate::tiempos::Tiempos;
use crate::tune::arch_flags;
use osir_plan::json::{self, Json};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

const RECEIPTS: &str = "share/osir/paquetes";
const RECEIPT_VERSION: u64 = 1;
const LIB_EXT: &str = if cfg!(target_os = "macos") { "dylib" } else { "so" };

/// De dónde sale el paquete.
#[derive(Debug, PartialEq, Eq)]
enum Origin {
    Local(PathBuf),
    Git(String),
}

#[allow(clippy::too_many_arguments)]
pub fn install(
    repo: &str,
    git_ref: Option<&str>,
    path: Option<&str>,
    prefix: Option<&str>,
    threads: Option<u32>,
    target: Option<&str>,
    precalculo: Option<&[String]>,
    tiempos: &Tiempos,
) -> Result<(), String> {
    let default_auto = match target {
        None | Some("cpu") => false,
        Some("auto") => true,
        Some(_) => return Err("install admite --target=cpu o --target=auto".into()),
    };
    let (origin, repo_name, at_ref, inline_path) = resolve(repo)?;
    let path = match (path, inline_path.as_deref()) {
        (Some(_), Some(_)) => return Err("El subdirectorio va en propietario/repositorio/DIR o en --path, no en los dos.".into()),
        (p, i) => p.or(i),
    };
    let git_ref = match (git_ref, at_ref.as_deref()) {
        (Some(_), Some(_)) => return Err("La versión va en @REV o en --ref, no en los dos.".into()),
        (r, a) => r.or(a),
    };
    if let Some(r) = git_ref
        && !valid_ref(r)
    {
        return Err(format!("«{r}» no es un nombre de rama o etiqueta"));
    }
    let work = tempfile::Builder::new()
        .prefix("osirc-install-")
        .tempdir()
        .map_err(|e| format!("No se pudo crear un directorio temporal: {e}"))?;
    let (repo_root, source, git_ref) = match &origin {
        Origin::Local(dir) => {
            if git_ref.is_some() {
                return Err("--ref es para un repositorio remoto (también @REV): en un directorio local, cambia tú de rama.".into());
            }
            (dir.clone(), dir.display().to_string(), None)
        }
        Origin::Git(url) => {
            let dir = work.path().join("repo");
            eprintln!("Clonando {url}{}…", git_ref.map(|r| format!(" ({r})")).unwrap_or_default());
            let used = tiempos.medir("clonar", || clone_version(url, git_ref, &dir))?;
            (dir, url.clone(), used)
        }
    };
    let git_ref = git_ref.as_deref();
    let repo_root = repo_root.canonicalize().map_err(|e| format!("No se puede abrir {}: {e}", repo_root.display()))?;
    let (root, default_name) = match path {
        Some(p) => subdir(&repo_root, p)?,
        None => (repo_root.clone(), repo_name),
    };
    let commit = git_commit(&repo_root);
    // `--path` tal como queda dentro del repositorio, para el recibo y el resumen.
    let path = path.map(|_| root.strip_prefix(&repo_root).unwrap_or(&root).to_string_lossy().replace('\\', "/"));
    let pkg = paquete::load_in(&root, &repo_root, &default_name)?;
    // Lo que se precalcula se comprueba antes de compilar nada.
    let precalculo = match precalculo {
        Some([programa, args @ ..]) if pkg.programs.iter().any(|p| p.name == *programa) => Some((programa, args)),
        Some([programa, ..]) => {
            let names: Vec<&str> = pkg.programs.iter().map(|p| p.name.as_str()).collect();
            return Err(format!("«{programa}» no es un programa de {}: después de -- va uno de los suyos ({}).", pkg.name, names.join(", ")));
        }
        Some([]) => return Err("Falta el programa del paquete después de --.".into()),
        None => None,
    };
    // El prefijo se crea cuando ya hay algo que instalar.
    let prefix = prefix_dir(prefix, true)?;
    if pkg.discovered {
        let names: Vec<&str> = pkg.libraries.iter().map(|l| l.name.as_str()).collect();
        eprintln!(
            "Sin {}: cada .osir de la raíz y de src/ es una biblioteca ({}).",
            paquete::FILE,
            names.join(", ")
        );
    }

    let stage = tempfile::Builder::new()
        .prefix(".instalando-")
        .tempdir_in(&prefix)
        .map_err(|e| format!("No se pudo preparar la instalación en {}: {e}", prefix.display()))?;
    for dir in ["bin", "lib/pkgconfig", "include", "java", "rust"] {
        fs::create_dir_all(stage.path().join(dir)).map_err(|e| format!("No se pudo crear {dir}: {e}"))?;
    }
    let ctx = Ctx {
        default_auto,
        osirc: env::current_exe().map_err(|e| format!("No se encuentra el propio osirc: {e}"))?,
        root,
        stage,
        work,
        prefix,
        ffm: tool("jar") && Command::new("javac").arg("--version").output()
            .is_ok_and(|o| o.status.success() && supports_ffm(&String::from_utf8_lossy(&o.stdout))),
    };
    if !ctx.ffm && pkg.libraries.iter().any(|l| l.java_class.is_some()) {
        eprintln!("Las clases Java FFM requieren javac 22 o superior y jar. Se instalan solo en fuente.");
    }
    let mut built = Vec::new();
    tiempos.medir("compilar bibliotecas", || -> Result<(), String> {
        for lib in &pkg.libraries {
            built.push(ctx.library(lib, pkg.version.as_deref(), threads)?);
        }
        Ok(())
    })?;
    tiempos.medir("compilar programas", || -> Result<(), String> {
        for p in &pkg.programs {
            ctx.program(p, &pkg.name, &built, threads)?;
        }
        Ok(())
    })?;
    for lib in &pkg.libraries {
        ctx.pkg_config(&pkg, lib)?;
    }
    let files = staged_files(ctx.stage.path())?;
    let receipt =
        Receipt { pkg: &pkg, source: &source, git_ref, path: path.as_deref(), commit: commit.as_deref(), files: &files };
    let removed = tiempos.medir("instalar", || commit_files(&ctx.prefix, ctx.stage.path(), &receipt))?;
    write_env(&ctx.prefix)?;
    let origin = match &path {
        Some(p) => format!("{source} ({p})"),
        None => source.clone(),
    };
    print!("{}", summary(&ctx, &pkg, &built, &origin, git_ref, commit.as_deref(), removed));
    // Con las bibliotecas ya en su sitio: lo que se calcula puede depender de ellas.
    if let Some((programa, args)) = precalculo {
        let bin = ctx.prefix.join("bin").join(programa);
        tiempos
            .medir("precalcular", || run(Command::new(&bin).args(args), "precalcular"))
            .map_err(|e| format!("{} queda instalado, pero sin lo precalculado. {e}", pkg.name))?;
        println!("Precalculado con {programa}.");
    }
    Ok(())
}

pub fn list(prefix: Option<&str>) -> Result<(), String> {
    for (name, _) in installed(&prefix_path(prefix)?)? {
        println!("{name}");
    }
    Ok(())
}

pub fn environment(prefix: Option<&str>, profile: Option<&str>) -> Result<(), String> {
    use std::io::Write;
    let env = prefix_dir(prefix, false)?.join("env");
    if !env.is_file() {
        return Err(format!("No se encuentra el entorno {}", env.display()));
    }
    let line = format!(". {}", sh_quoted(&env.display().to_string()));
    let Some(profile) = profile else {
        println!("{line}");
        return Ok(());
    };
    let path = Path::new(profile);
    let text = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("No se pudo leer {profile}: {e}")),
    };
    if path.canonicalize().ok().as_ref() == Some(&env) {
        return Err("El perfil no puede ser el propio entorno.".into());
    }
    if !text.lines().any(|s| s == line) {
        let sep = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
        fs::OpenOptions::new().append(true).create(true).open(path)
            .and_then(|mut file| file.write_all(format!("{sep}{line}\n").as_bytes()))
            .map_err(|e| format!("No se pudo añadir la línea a {profile}: {e}"))?;
    }
    Ok(())
}

pub fn uninstall(name: &str, prefix: Option<&str>) -> Result<(), String> {
    if !paquete::valid_name(name) {
        return Err(format!("«{name}» no es un nombre de paquete"));
    }
    let prefix = prefix_dir(prefix, false)?;
    let path = prefix.join(RECEIPTS).join(format!("{name}.json"));
    if !path.exists() {
        let installed = installed(&prefix)?;
        let list = if installed.is_empty() {
            "no hay ninguno".to_string()
        } else {
            format!("hay {}", installed.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "))
        };
        return Err(format!("No hay ningún paquete «{name}» instalado en {} ({list}).", prefix.display()));
    }
    let files = read_receipt(&path)?;
    for f in &files {
        remove(&prefix.join(f))?;
    }
    remove(&path)?;
    println!("Desinstalado {name}: {} ficheros quitados de {}.", files.len(), prefix.display());
    Ok(())
}

/// `owner/name`, `github.com/owner/name` o `https://github.com/owner/name` van a GitHub;
/// otra URL de git se clona tal cual; `.`, `./dir`, `../dir`, `/dir` y `~/dir` son
/// directorios locales. Devuelve también el nombre del repositorio y la versión de la
/// forma compacta `propietario/repositorio@1.2.0`: la `@` solo cuenta en la forma de
/// GitHub y en las URL `https://`/`http://`, tras la última `/`, para no confundirla
/// con la de `git@host:ruta` ni con la de un usuario en la URL. En la forma de GitHub,
/// lo que sigue a `propietario/repositorio/` es el subdirectorio (`--path`):
/// `ploybot-ai/osir-lang/engine/cluster@1.2.0`.
type Resolved = (Origin, String, Option<String>, Option<String>);

/// Los paquetes de este repositorio que se pueden pedir por su nombre, el de su `osir.json`.
/// `osir-zstd` es otro nombre de `osir-lz4`, que trae los dos programas.
const PROPIOS: &[(&str, &str)] = &[
    ("osir-llm", "ploybot-ai/osir-lang/engine"),
    ("osir-llm-cluster", "ploybot-ai/osir-lang/engine/cluster"),
    ("osir-lz4", "ploybot-ai/osir-lang/lib/compress"),
    ("osir-zstd", "ploybot-ai/osir-lang/lib/compress"),
];

fn resolve(repo: &str) -> Result<Resolved, String> {
    let base = |s: &str| {
        let s = s.trim_end_matches('/');
        let s = s.strip_suffix(".git").unwrap_or(s);
        s.rsplit(['/', ':']).next().unwrap_or(s).to_string()
    };
    let local = repo == "." || repo == ".." || ["/", "./", "../", "~/"].iter().any(|p| repo.starts_with(p));
    if local {
        let path = match repo.strip_prefix("~/") {
            Some(rest) => home()?.join(rest),
            None => PathBuf::from(repo),
        };
        let dir = path
            .canonicalize()
            .map_err(|e| format!("No se puede abrir el directorio {repo}: {e}"))?;
        if !dir.is_dir() {
            return Err(format!("{repo} no es un directorio"));
        }
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        return Ok((Origin::Local(dir), name, None, None));
    }
    // Un paquete de OSIR, por su nombre: `osir-llm`, `osir-llm@1.2.0`.
    if let Some((nombre, donde)) = PROPIOS.iter().find(|(n, _)| repo.strip_prefix(n).is_some_and(|r| r.is_empty() || r.starts_with('@'))) {
        return resolve(&format!("{donde}{}", &repo[nombre.len()..]));
    }
    let github_path = repo
        .strip_prefix("https://github.com/")
        .or_else(|| repo.strip_prefix("http://github.com/"))
        .or_else(|| repo.strip_prefix("github.com/"))
        .or_else(|| (!repo.contains(':') && !repo.starts_with('-')).then_some(repo));
    if let Some(path) = github_path {
        let (path, at) = split_version(path)?;
        let path = path.trim_end_matches('/');
        let path = path.strip_suffix(".git").unwrap_or(path);
        let parts: Vec<&str> = path.split('/').collect();
        let ok = |s: &str| !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
        return match parts[..] {
            [owner, name] if ok(owner) && ok(name) => {
                Ok((Origin::Git(format!("https://github.com/{owner}/{name}.git")), name.to_string(), at, None))
            }
            // Una URL copiada del navegador (`/tree/dev/...`, `/blob/...`): la rama no se
            // adivina, porque puede llevar `/`.
            [owner, name, "tree" | "blob", ..] if ok(owner) && ok(name) => Err(format!(
                "{repo} es una página de GitHub: usa {owner}/{name}@RAMA y, para un subdirectorio, \
                 {owner}/{name}/DIR@RAMA (o --ref y --path)"
            )),
            [owner, name, ref sub @ ..] if ok(owner) && ok(name) && sub.iter().all(|s| ok(s)) => Ok((
                Origin::Git(format!("https://github.com/{owner}/{name}.git")),
                name.to_string(),
                at,
                Some(sub.join("/")),
            )),
            _ => Err(format!(
                "No entiendo «{repo}»: usa propietario/repositorio (GitHub), una URL de git o un directorio (./dir)"
            )),
        };
    }
    let url_like = ["https://", "http://", "ssh://", "git://", "file://"].iter().any(|p| repo.starts_with(p))
        || (repo.contains('@') && repo.contains(':') && !repo.starts_with('-'));
    if url_like {
        if repo.starts_with("https://") || repo.starts_with("http://") {
            let (url, at) = split_version(repo)?;
            return Ok((Origin::Git(url.to_string()), base(url), at, None));
        }
        return Ok((Origin::Git(repo.to_string()), base(repo), None, None));
    }
    Err(format!("No entiendo «{repo}»: usa propietario/repositorio (GitHub), una URL de git o un directorio (./dir)"))
}

/// Separa `@REV` del final (tras la última `/`).
fn split_version(s: &str) -> Result<(&str, Option<String>), String> {
    let start = s.rfind('/').map_or(0, |i| i + 1);
    match s[start..].rfind('@') {
        None => Ok((s, None)),
        Some(i) => {
            let (base, rev) = (&s[..start + i], &s[start + i + 1..]);
            if rev.is_empty() || base.ends_with('/') || start + i == 0 {
                return Err(format!("«{s}»: tras la @ va la rama o etiqueta, como en propietario/repositorio@1.2.0"));
            }
            Ok((base, Some(rev.to_string())))
        }
    }
}

fn valid_ref(r: &str) -> bool {
    !r.is_empty() && !r.starts_with('-') && !r.chars().any(|c| c.is_whitespace() || c.is_control())
}

/// `--path`: un subdirectorio de `repo`, relativo, sin `..` y que no salga del
/// repositorio por un enlace. Devuelve su ruta real y el nombre del paquete si no
/// tiene manifiesto (el del subdirectorio).
pub(crate) fn subdir(repo: &Path, p: &str) -> Result<(PathBuf, String), String> {
    let rel = Path::new(p);
    if p.is_empty() || !rel.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
        return Err(format!("--path=«{p}» es un subdirectorio relativo del repositorio, sin «..»"));
    }
    let base = repo.canonicalize().map_err(|e| format!("No se puede abrir {}: {e}", repo.display()))?;
    let dir = base.join(rel).canonicalize().map_err(|_| format!("No existe el directorio «{p}» en el repositorio"))?;
    if !dir.starts_with(&base) {
        return Err(format!("--path=«{p}» sale del repositorio"));
    }
    if !dir.is_dir() {
        return Err(format!("--path=«{p}» no es un directorio"));
    }
    let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    Ok((dir, name))
}

fn home() -> Result<PathBuf, String> {
    env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "No está definida HOME: usa --prefix=DIR".to_string())
}

/// `--prefix`, si no `OSIR_HOME`, si no `~/.osir`; absoluto y, al instalar, creado.
fn prefix_path(prefix: Option<&str>) -> Result<PathBuf, String> {
    Ok(match prefix {
        // zsh no expande `~` tras `=`: `--prefix=~/.osir-1.2.0` llega tal cual.
        Some("~") => home()?,
        Some(p) if p.starts_with("~/") => home()?.join(&p[2..]),
        Some(p) => PathBuf::from(p),
        None => match env::var_os("OSIR_HOME").filter(|h| !h.is_empty()) {
            Some(h) => PathBuf::from(h),
            None => home()?.join(".osir"),
        },
    })
}

fn prefix_dir(prefix: Option<&str>, create: bool) -> Result<PathBuf, String> {
    let dir = prefix_path(prefix)?;
    if create {
        fs::create_dir_all(&dir).map_err(|e| format!("No se pudo crear {}: {e}", dir.display()))?;
    }
    let dir = dir.canonicalize().map_err(|e| format!("No se puede abrir {}: {e}", dir.display()))?;
    if dir.to_str().is_none() {
        return Err(format!("La ruta {} no es UTF-8: usa --prefix con otra", dir.display()));
    }
    Ok(dir)
}

/// Clona `git_ref`; si no existe y es una versión (empieza por cifra), prueba con
/// `v` delante: `@1.2.0` encuentra la etiqueta `v1.2.0`. Devuelve la que se usó.
fn clone_version(url: &str, git_ref: Option<&str>, dir: &Path) -> Result<Option<String>, String> {
    let Some(r) = git_ref else { return clone(url, None, dir).map(|()| None) };
    // Una revisión completa fija el origen aunque haya avanzado la rama.
    if r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()) {
        run(Command::new("git").args(["init", "--quiet"]).arg(dir), "crear el repositorio temporal")?;
        let git = |args: &[&str]| {
            let mut cmd = Command::new("git");
            cmd.current_dir(dir).env("GIT_TERMINAL_PROMPT", "0").stdin(Stdio::null()).args(args);
            cmd
        };
        run(&mut git(&["fetch", "--quiet", "--depth=1", "--no-tags", "--", url, r]), "obtener el commit")?;
        run(&mut git(&["checkout", "--quiet", "--detach", "FETCH_HEAD"]), "seleccionar el commit")?;
        if git_commit(dir).as_deref() != Some(&r.to_ascii_lowercase()) {
            return Err("La revisión obtenida no coincide con el commit solicitado.".into());
        }
        return Ok(Some(r.to_owned()));
    }
    let first = clone(url, Some(r), dir);
    if first.is_ok() || !r.starts_with(|c: char| c.is_ascii_digit()) {
        return first.map(|()| Some(r.to_string()));
    }
    let _ = fs::remove_dir_all(dir);
    let v = format!("v{r}");
    match clone(url, Some(&v), dir) {
        Ok(()) => {
            eprintln!("No hay rama ni etiqueta «{r}»: se usa la etiqueta «{v}».");
            Ok(Some(v))
        }
        Err(_) => Err(format!("git no pudo clonar {url} en la rama o etiqueta «{r}» ni en «{v}».")),
    }
}

fn clone(url: &str, git_ref: Option<&str>, dir: &Path) -> Result<(), String> {
    let mut git = Command::new("git");
    git.args(["-c", "advice.detachedHead=false", "clone", "--depth=1", "--quiet"]);
    if let Some(r) = git_ref {
        git.arg(format!("--branch={r}"));
    }
    // Sin terminal: un repositorio privado o que no existe falla en vez de pedir clave.
    let status = git
        .arg("--")
        .arg(url)
        .arg(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .output()
        .map_err(|e| format!("No se pudo ejecutar git: {e}. Instálalo y vuelve a probar."))?;
    if !status.status.success() {
        let what = git_ref.map(|r| format!(" en la rama o etiqueta «{r}»")).unwrap_or_default();
        let why = String::from_utf8_lossy(&status.stderr).trim().to_string();
        let why = if why.is_empty() { String::new() } else { format!("\n{why}") };
        return Err(format!("git no pudo clonar {url}{what}.{why}"));
    }
    Ok(())
}

/// El commit de lo que se instala. Solo si `root` es la raíz de su repositorio y no
/// tiene cambios sin guardar: un directorio dentro de otro repositorio (o con cambios)
/// no es ese commit, y el recibo no debe decir que lo es.
fn git_commit(root: &Path) -> Option<String> {
    let git = |args: &[&str]| {
        let out = Command::new("git").arg("-C").arg(root).args(args).stderr(Stdio::null()).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let top = PathBuf::from(git(&["rev-parse", "--show-toplevel"])?).canonicalize().ok()?;
    if top != root.canonicalize().ok()? || !git(&["status", "--porcelain"])?.is_empty() {
        return None;
    }
    git(&["rev-parse", "HEAD"]).filter(|h| !h.is_empty())
}

// FFM was a preview API through Java 21. Do not opt applications into
// preview features, or block installation of unrelated native libraries.
fn supports_ffm(version: &str) -> bool {
    version.lines().filter_map(|s| s.trim().strip_prefix("javac ")).any(|v| {
        v.split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n >= 22)
    })
}

fn tool(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn run(cmd: &mut Command, what: &str) -> Result<(), String> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    let status = cmd.status().map_err(|e| format!("No se pudo ejecutar {program} para {what}: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("Falló {program} al {what} ({status}).")) }
}

/// Lo que se ha construido de una biblioteca, para el resumen.
struct Built {
    name: String,
    detail: String,
    java: Option<(String, bool)>,
    /// Crate y tipo de Rust.
    rust: Option<(String, String)>,
}

struct Ctx {
    default_auto: bool,
    osirc: PathBuf,
    root: PathBuf,
    stage: TempDir,
    /// Clon del repositorio y clases Java a medio compilar.
    work: TempDir,
    prefix: PathBuf,
    /// Hay herramientas para compilar las clases FFM sin opciones de preview.
    ffm: bool,
}

impl Ctx {
    fn staged(&self, rel: &str) -> PathBuf {
        self.stage.path().join(rel)
    }

    /// El `.osir` que se compila: el del repositorio o, si son varios, todos en un módulo.
    fn module(&self, sources: &[PathBuf], kind: &str, name: &str) -> Result<PathBuf, String> {
        if let [one] = sources {
            return Ok(self.root.join(one));
        }
        let joined = self.work.path().join(format!("{kind}-{name}.osir"));
        fs::write(&joined, join_modules(&self.root, sources)?)
            .map_err(|e| format!("No se pudo escribir {}: {e}", joined.display()))?;
        Ok(joined)
    }

    fn library(&self, lib: &Library, version: Option<&str>, default_threads: Option<u32>) -> Result<Built, String> {
        let file = format!("lib{}.{LIB_EXT}", lib.name);
        let out = self.staged(&format!("lib/{file}"));
        let final_path = self.prefix.join("lib").join(&file);
        let mut cmd = Command::new(&self.osirc);
        cmd.args(["build-lib", "--advice=off"]).arg(self.module(&lib.sources, "biblioteca", &lib.name)?).arg("-o").arg(&out);
        let auto = lib.scenario.is_none() && lib.auto.unwrap_or(self.default_auto);
        if auto {
            cmd.arg("--target=auto");
        }
        let detail = match &lib.scenario {
            Some((config, scenario)) => {
                let mut c = std::ffi::OsString::from("--config=");
                c.push(self.root.join(config));
                cmd.arg(c).arg(format!("--scenario={scenario}"));
                format!("escenario {scenario}")
            }
            None => {
                let n = lib.threads.resolve(default_threads);
                cmd.arg(format!("--threads={n}"));
                hilos(n)
            }
        };
        if let Some(class) = lib.java_class.as_ref().or(lib.rust_struct.as_ref()) {
            cmd.arg(format!("--class={class}"));
        }
        if lib.java_class.is_some() {
            // El prefijo es UTF-8 (prefix_dir).
            cmd.arg("--java").arg(format!("--java-library={}", final_path.display()));
            if let Some(package) = &lib.java_package {
                cmd.arg(format!("--java-package={package}"));
            }
        }
        if lib.rust_struct.is_some() {
            cmd.arg("--rust").arg(format!("--rust-library={}", final_path.display()));
        }
        let detail = if auto { format!("{detail} y la GPU") } else { detail };
        let from: Vec<_> = lib.sources.iter().map(|s| s.display().to_string()).collect();
        eprintln!("Compilando la biblioteca {} ({}, {detail})…", lib.name, from.join(" + "));
        // build-lib escribe en stdout la ruta de preparación, que no le dice nada a nadie.
        cmd.stdout(Stdio::null());
        run(&mut cmd, &format!("compilar la biblioteca «{}»", lib.name))?;
        let move_to = |from: PathBuf, to: &str| {
            fs::rename(&from, self.staged(to)).map_err(|e| format!("No se pudo mover {}: {e}", from.display()))
        };
        let header = format!("lib{}.h", lib.name);
        move_to(self.staged(&format!("lib/{header}")), &format!("include/{header}"))?;
        if cfg!(target_os = "macos") {
            self.relocatable(&out, &file)?;
        }
        let rust = match &lib.rust_struct {
            Some(name) => {
                let krate = rust_crate(&lib.name);
                fs::create_dir_all(self.staged(&format!("rust/{krate}/src")))
                    .map_err(|e| format!("No se pudo crear rust/{krate}: {e}"))?;
                move_to(self.staged(&format!("lib/lib{}.rs", lib.name)), &format!("rust/{krate}/src/lib.rs"))?;
                let toml = self.staged(&format!("rust/{krate}/Cargo.toml"));
                fs::write(&toml, cargo_toml(&krate, version, &lib.name))
                    .map_err(|e| format!("No se pudo escribir {}: {e}", toml.display()))?;
                Some((krate, name.clone()))
            }
            None => None,
        };
        let java = match &lib.java_class {
            Some(class) => {
                move_to(self.staged(&format!("lib/{class}.java")), &format!("java/{class}.java"))?;
                if self.ffm {
                    self.jar(lib, class)?;
                }
                Some((class.clone(), self.ffm))
            }
            None => None,
        };
        Ok(Built { name: lib.name.clone(), detail, java, rust })
    }

    /// En macOS la biblioteca guarda como nombre la ruta con que se creó, que es la de
    /// preparación: pasa a `@rpath/lib<x>.dylib`, y los programas llevan el `rpath` del
    /// prefijo. Cambiar el nombre invalida la firma ad hoc en ARM64 si `install_name_tool`
    /// no la rehace; sin firma válida, la biblioteca no carga.
    fn relocatable(&self, lib: &Path, file: &str) -> Result<(), String> {
        run(
            Command::new("install_name_tool").arg("-id").arg(format!("@rpath/{file}")).arg(lib),
            "cambiar el nombre de instalación de la biblioteca",
        )?;
        let signed = Command::new("codesign")
            .arg("-v")
            .arg(lib)
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !signed {
            run(Command::new("codesign").args(["--force", "--sign", "-"]).arg(lib), "firmar la biblioteca")?;
        }
        Ok(())
    }

    fn jar(&self, lib: &Library, class: &str) -> Result<(), String> {
        let classes = self.work.path().join(format!("clases-{}", lib.name));
        run(
            Command::new("javac")
                .arg("-d")
                .arg(&classes)
                .arg(self.staged(&format!("java/{class}.java"))),
            &format!("compilar la clase Java {class}"),
        )?;
        run(
            Command::new("jar")
                .arg("--create")
                .arg(format!("--file={}", self.staged(&format!("java/{}.jar", lib.name)).display()))
                .arg("-C")
                .arg(&classes)
                .arg("."),
            &format!("empaquetar {}.jar", lib.name),
        )
    }

    fn program(&self, p: &Program, pkg: &str, built: &[Built], default_threads: Option<u32>) -> Result<(), String> {
        let exe = self.staged(&format!("bin/{}", p.name));
        match &p.build {
            Build::Java { sources, main } => {
                use std::os::unix::fs::PermissionsExt;
                if !tool("javac") || !tool("jar") || !tool("java") {
                    return Err("Un programa Java requiere java, javac y jar.".into());
                }
                let classes = self.work.path().join(format!("program-{}", p.name));
                fs::create_dir(&classes).map_err(|e| e.to_string())?;
                let jars = self.staged("java/*");
                run(Command::new("javac").args(["-proc:none", "-encoding", "UTF-8", "-cp"]).arg(&jars)
                    .arg("-d").arg(&classes).args(sources.iter().map(|s| self.root.join(s))),
                    &format!("compilar el programa Java {}", p.name))?;
                if !classes.join(main.replace('.', "/")).with_extension("class").is_file() {
                    return Err(format!("No se generó la clase principal {main}."));
                }
                let rel = format!("share/osir/java/{pkg}/{}.jar", p.name);
                let jar = self.staged(&rel);
                fs::create_dir_all(jar.parent().unwrap()).map_err(|e| e.to_string())?;
                run(Command::new("jar").args(["--create", "--file"]).arg(&jar)
                    .args(["--main-class", main, "-C"]).arg(&classes).arg("."), "empaquetar el programa Java")?;
                let deps = built.iter().filter(|lib| matches!(lib.java, Some((_, true))))
                    .map(|lib| self.prefix.join(format!("java/{}.jar", lib.name)));
                let cp = env::join_paths(std::iter::once(self.prefix.join(&rel)).chain(deps))
                    .map_err(|e| e.to_string())?;
                let text = format!("#!/bin/sh\nexec java --enable-native-access=ALL-UNNAMED -cp {} {} \"$@\"\n",
                    sh_quoted(&cp.to_string_lossy()), sh_quoted(main));
                fs::write(&exe, text).map_err(|e| e.to_string())?;
                fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())
            }
            Build::Python { script, modules, files, library_args } => {
                // Las fuentes van tal cual (Python no se compila); lo compilado aquí son
                // las bibliotecas, y el lanzador le pasa las de este prefijo.
                let rel = format!("share/osir/python/{pkg}");
                fs::create_dir_all(self.staged(&rel)).map_err(|e| format!("No se pudo crear {rel}: {e}"))?;
                for f in std::iter::once(script).chain(modules).chain(files) {
                    let name = f.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                    let to = self.staged(&format!("{rel}/{name}"));
                    // Otro programa del paquete puede haber copiado ya el mismo fichero.
                    if !to.exists() {
                        fs::copy(self.root.join(f), &to).map_err(|e| format!("No se pudo copiar {}: {e}", f.display()))?;
                    }
                }
                let script_name = script.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                let mut line = format!(
                    "exec \"${{OSIR_PYTHON:-python3}}\" {}",
                    sh_quoted(&self.prefix.join(&rel).join(script_name).display().to_string())
                );
                for (opt, lib) in library_args {
                    let path = self.prefix.join("lib").join(format!("lib{lib}.{LIB_EXT}"));
                    line.push_str(&format!(" {}", sh_quoted(&format!("{opt}={}", path.display()))));
                }
                let text = format!(
                    "#!/bin/sh\n# Generado por osirc install (paquete {pkg}): {script_name} con las bibliotecas de este \
                     prefijo.\n# Las opciones que se pasen después mandan. OSIR_PYTHON elige el intérprete.\n{line} \"$@\"\n"
                );
                eprintln!("Instalando el programa {} (Python, {script_name})…", p.name);
                fs::write(&exe, text).map_err(|e| format!("No se pudo escribir {}: {e}", exe.display()))?;
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&exe, fs::Permissions::from_mode(0o755))
                    .map_err(|e| format!("No se pudo hacer ejecutable {}: {e}", exe.display()))
            }
            Build::C { sources, libraries } => {
                eprintln!("Compilando el programa {}…", p.name);
                let mut cc = Command::new("clang");
                cc.arg("-O2").args(arch_flags());
                for s in sources {
                    cc.arg(s);
                }
                cc.arg("-I").arg(self.staged("include")).arg("-L").arg(self.staged("lib"));
                for l in libraries {
                    cc.arg(format!("-l{l}"));
                }
                cc.arg(format!("-Wl,-rpath,{}", self.prefix.join("lib").display()));
                if cfg!(target_os = "linux") {
                    cc.arg("-lm");
                }
                // Desde la raíz: las rutas de `sources` y sus `#include` son del repositorio.
                cc.arg("-o").arg(&exe).current_dir(&self.root);
                run(&mut cc, &format!("compilar el programa «{}»", p.name))
            }
            Build::Osir { sources, overrides, threads, auto } => {
                let n = threads.resolve(default_threads);
                eprintln!("Compilando el programa {} con osirc build-exe ({})…", p.name, hilos(n));
                let src = if overrides.is_empty() {
                    self.module(sources, "programa", &p.name)?
                } else {
                    let joined = self.work.path().join(format!("programa-{}.osir", p.name));
                    let text = override_functions(join_modules(&self.root, sources)?, &self.root, overrides)?;
                    fs::write(&joined, text).map_err(|e| format!("No se pudo escribir {}: {e}", joined.display()))?;
                    joined
                };
                let mut cmd = Command::new(&self.osirc);
                cmd.args(["build-exe", "--advice=off"]).arg(&src).arg(format!("--threads={n}")).arg("-o").arg(&exe);
                if *auto {
                    cmd.arg("--target=auto");
                }
                cmd.stdout(Stdio::null());
                run(&mut cmd, &format!("compilar el programa «{}»", p.name))
            }
            Build::Cargo { package } => {
                eprintln!("Compilando el programa {} con cargo (paquete {package})…", p.name);
                let out = Command::new("cargo")
                    .args(["build", "--release", "--message-format=json-render-diagnostics", "-p"])
                    .arg(package)
                    .arg("--bin")
                    .arg(&p.name)
                    .current_dir(&self.root)
                    .stderr(Stdio::inherit())
                    .output()
                    .map_err(|e| format!("No se pudo ejecutar cargo para «{}»: {e}. Instala Rust (rustup).", p.name))?;
                if !out.status.success() {
                    return Err(format!("Falló cargo al compilar el programa «{}» ({}).", p.name, out.status));
                }
                let built = cargo_executable(&String::from_utf8_lossy(&out.stdout), &p.name)
                    .ok_or_else(|| format!("cargo no dijo dónde dejó el ejecutable «{}»", p.name))?;
                fs::copy(&built, &exe).map_err(|e| format!("No se pudo copiar {}: {e}", built.display()))?;
                Ok(())
            }
        }
    }

    fn pkg_config(&self, pkg: &Package, lib: &Library) -> Result<(), String> {
        let description = pkg.description.clone().unwrap_or_else(|| format!("Biblioteca OSIR {}", lib.name));
        let text = format!(
            "# Generado por osirc install (paquete {pkg_name})\n\
             prefix={prefix}\n\
             libdir=${{prefix}}/lib\n\
             includedir=${{prefix}}/include\n\n\
             Name: {name}\n\
             Description: {description}\n\
             Version: {version}\n\
             Cflags: -I${{includedir}}\n\
             Libs: -L${{libdir}} -l{name} -Wl,-rpath,${{libdir}}\n",
            pkg_name = pkg.name,
            prefix = self.prefix.display(),
            name = lib.name,
            description = description.replace('\n', " "),
            version = pkg.version.as_deref().unwrap_or("0"),
        );
        let path = self.staged(&format!("lib/pkgconfig/{}.pc", lib.name));
        fs::write(&path, text).map_err(|e| format!("No se pudo escribir {}: {e}", path.display()))
    }
}

/// Nombre del crate de una biblioteca: cargo no admite `.`.
fn rust_crate(lib: &str) -> String {
    lib.replace('.', "_")
}

/// `Cargo.toml` del crate de una biblioteca. Sin dependencias ni `build.rs`: el
/// módulo carga la biblioteca instalada con `dlopen`. Cargo exige SemVer: una versión
/// del paquete que no lo sea se queda en 0.0.0.
fn cargo_toml(krate: &str, version: Option<&str>, lib: &str) -> String {
    let semver = |v: &str| {
        let core = v.split(['-', '+']).next().unwrap_or("");
        let parts: Vec<&str> = core.split('.').collect();
        parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
    };
    let version = version.filter(|v| semver(v)).unwrap_or("0.0.0");
    format!(
        "# Generado por osirc install\n[package]\nname = \"{krate}\"\nversion = \"{version}\"\nedition = \"2021\"\n\
         description = \"Enlace a la biblioteca OSIR {lib} instalada en este equipo\"\npublish = false\n\n\
         [lib]\npath = \"src/lib.rs\"\n"
    )
}

fn hilos(n: u32) -> String {
    if n == 1 { "1 hilo".to_string() } else { format!("{n} hilos") }
}

impl Threads {
    fn resolve(self, default: Option<u32>) -> u32 {
        match self {
            Threads::Fixed(n) => n,
            Threads::Auto => std::thread::available_parallelism().map_or(1, |n| n.get() as u32).min(64),
            Threads::Default => default.unwrap_or(1),
        }
    }
}

/// Un módulo con varios ficheros (hasta que OSIR tenga `import`): la línea `module`
/// del último (en un programa, el que define `main`) y el cuerpo de todos sin las suyas.
pub(crate) fn join_modules(root: &Path, sources: &[PathBuf]) -> Result<String, String> {
    let mut header = None;
    let mut body = String::new();
    for s in sources {
        let text = fs::read_to_string(root.join(s)).map_err(|e| format!("No se pudo leer {}: {e}", s.display()))?;
        let (first, rest) = text.split_once('\n').unwrap_or((&text, ""));
        if !first.trim_start().starts_with("module ") {
            return Err(format!("{}: la primera línea tiene que ser «module …»", s.display()));
        }
        header = Some(first.to_string());
        // Para que los errores digan de qué fichero son y no la línea del módulo unido.
        body.push_str(&format!("{}{} 2\n", crate::lineas::MARCA, s.display()));
        body.push_str(rest);
        if !rest.ends_with('\n') {
            body.push('\n');
        }
    }
    Ok(format!("{}\n{body}", header.unwrap_or_default()))
}

/// `module` con las funciones de `files` en lugar de las suyas del mismo nombre, aplicadas en orden.
/// Cada capa que redefine `NOMBRE` renombra la definición vigente a `antes_NOMBRE` (desplazando cualquier
/// `antes_NOMBRE` previo a `antes_<capa>_NOMBRE` y actualizando sus llamadas en capas anteriores), de modo
/// que varias capas de `overrides` (p. ej. neural + clúster + trazas) se componen en un único binario
/// sin colisiones `E106` ni cambios en el código de cada capa.
pub(crate) fn override_functions(module: String, root: &Path, files: &[PathBuf]) -> Result<String, String> {
    fn fn_name(line: &str) -> Option<&str> {
        let rest = line.strip_prefix("fn ")?;
        rest.find(['<', '(']).map(|end| &rest[..end])
    }
    fn replace_ident_code(line: &str, from: &str, to: &str) -> String {
        let (code, comment) = match line.find(';') {
            Some(i) => (&line[..i], &line[i..]),
            None => (line, ""),
        };
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let bytes = code.as_bytes();
        let fb = from.as_bytes();
        let mut out = String::with_capacity(line.len() + 16);
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i..].starts_with(fb)
                && (i == 0 || !is_id(bytes[i - 1]))
                && (i + fb.len() == bytes.len() || !is_id(bytes[i + fb.len()]))
            {
                out.push_str(to);
                i += fb.len();
            } else {
                let ch = code[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out.push_str(comment);
        out
    }

    let (header, init_body) = module.split_once('\n').unwrap_or((&module, ""));
    let mut body = init_body.to_string();
    for (layer, file) in files.iter().enumerate() {
        let joined = join_modules(root, std::slice::from_ref(file))?;
        let changes = joined.split_once('\n').map_or("", |(_, rest)| rest);
        let new_fns: std::collections::HashSet<&str> = changes.lines().filter_map(fn_name).collect();
        if new_fns.is_empty() {
            body.push_str(changes);
            continue;
        }
        // Si una capa anterior ya había creado `antes_NOMBRE`, la desplazamos a `antes_<layer>_NOMBRE`
        // y reescribimos las llamadas `antes_NOMBRE` de esa capa antes de renombrar `NOMBRE -> antes_NOMBRE`.
        let existing_fns: std::collections::HashSet<&str> = body.lines().filter_map(fn_name).collect();
        let shifted: Vec<(String, String)> = new_fns
            .iter()
            .filter_map(|&n| {
                let old_prev = format!("antes_{n}");
                existing_fns
                    .contains(old_prev.as_str())
                    .then(|| (old_prev, format!("antes_{layer}_{n}")))
            })
            .collect();

        let mut next = String::with_capacity(body.len() + changes.len() + 64);
        for line in body.lines() {
            let mut cur = line.to_string();
            for (from, to) in &shifted {
                if cur.contains(from.as_str()) {
                    cur = replace_ident_code(&cur, from, to);
                }
            }
            if fn_name(&cur).is_some_and(|n| new_fns.contains(n)) {
                cur = format!("fn antes_{}", &cur[3..]);
            }
            next.push_str(&cur);
            next.push('\n');
        }
        next.push_str(changes);
        body = next;
    }
    Ok(format!("{header}\n{body}"))
}

/// Ruta del ejecutable `name` en la salida JSON de `cargo build`.
fn cargo_executable(stdout: &str, name: &str) -> Option<PathBuf> {
    let field = |obj: &[(json::Key, json::Node)], key: &str| obj.iter().find(|(k, _)| k.name == key).map(|(_, v)| v.value.clone());
    stdout.lines().filter_map(|line| json::parse(line).ok()).rev().find_map(|msg| {
        let Json::Obj(o) = msg.value else { return None };
        if field(&o, "reason") != Some(Json::Str("compiler-artifact".into())) {
            return None;
        }
        let Some(Json::Obj(target)) = field(&o, "target") else { return None };
        if field(&target, "name") != Some(Json::Str(name.into())) {
            return None;
        }
        match field(&o, "executable") {
            Some(Json::Str(p)) => Some(PathBuf::from(p)),
            _ => None,
        }
    })
}

/// Los ficheros preparados, como rutas relativas con `/`, ordenados.
fn staged_files(stage: &Path) -> Result<Vec<String>, String> {
    fn walk(dir: &Path, base: &Path, out: &mut Vec<String>) -> Result<(), String> {
        let entries = fs::read_dir(dir).map_err(|e| format!("No se pudo leer {}: {e}", dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                walk(&path, base, out)?;
            } else {
                let rel = path.strip_prefix(base).unwrap_or(&path);
                let parts: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                out.push(parts.join("/"));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(stage, stage, &mut out)?;
    out.sort();
    Ok(out)
}

struct Receipt<'a> {
    pkg: &'a Package,
    source: &'a str,
    git_ref: Option<&'a str>,
    /// `--path`, relativo a la raíz del repositorio.
    path: Option<&'a str>,
    commit: Option<&'a str>,
    files: &'a [String],
}

impl Receipt<'_> {
    fn to_json(&self) -> String {
        let opt = |v: Option<&str>| v.map_or("null".to_string(), json_string);
        let mut osirc = env!("CARGO_PKG_VERSION").to_string();
        if let Some(hash) = option_env!("OSIRC_COMMIT") {
            osirc.push_str(&format!(" ({hash})"));
        }
        let files: Vec<String> = self.files.iter().map(|f| format!("    {}", json_string(f))).collect();
        format!(
            "{{\n  \"osir_receipt\": {RECEIPT_VERSION},\n  \"name\": {},\n  \"version\": {},\n  \"source\": {},\n  \
             \"ref\": {},\n  \"path\": {},\n  \"commit\": {},\n  \"osirc\": {},\n  \"files\": [\n{}\n  ]\n}}\n",
            json_string(&self.pkg.name),
            opt(self.pkg.version.as_deref()),
            json_string(self.source),
            opt(self.git_ref),
            opt(self.path),
            opt(self.commit),
            json_string(&osirc),
            files.join(",\n"),
        )
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Los ficheros de un recibo. Cada uno es una ruta relativa sin `..`: un recibo
/// estropeado no puede hacer borrar nada fuera del prefijo.
fn read_receipt(path: &Path) -> Result<Vec<String>, String> {
    let bad = |why: &str| format!("El recibo {} está estropeado ({why})", path.display());
    let text = fs::read_to_string(path).map_err(|e| bad(&e.to_string()))?;
    let doc = json::parse(&text).map_err(|(pos, m)| bad(&format!("{pos}: {m}")))?;
    let Json::Obj(top) = doc.value else { return Err(bad("no es un objeto JSON")) };
    let Some((_, files)) = top.iter().find(|(k, _)| k.name == "files") else { return Err(bad("falta «files»")) };
    let Json::Arr(items) = &files.value else { return Err(bad("«files» no es una lista")) };
    items
        .iter()
        .map(|n| match &n.value {
            Json::Str(f)
                if !f.is_empty() && Path::new(f).components().all(|c| matches!(c, Component::Normal(_))) =>
            {
                Ok(f.clone())
            }
            _ => Err(bad("hay un fichero que no es una ruta relativa del prefijo")),
        })
        .collect()
}

/// Los paquetes instalados en el prefijo, con sus ficheros.
fn installed(prefix: &Path) -> Result<Vec<(String, Vec<String>)>, String> {
    let dir = prefix.join(RECEIPTS);
    let entries = match fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("No se pudo leer {}: {e}", dir.display())),
    };
    let mut out = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|x| x == "json")
            && let Some(name) = path.file_stem().and_then(|s| s.to_str())
        {
            out.push((name.to_string(), read_receipt(&path)?));
        }
    }
    out.sort();
    Ok(out)
}

fn remove(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(format!("No se pudo borrar {}: {e}", path.display())),
        _ => Ok(()),
    }
}

/// Mueve los ficheros preparados al prefijo y escribe el recibo. Antes comprueba que no
/// pisa nada ajeno: ni ficheros de otro paquete ni ficheros que no instaló osirc. Quita
/// los ficheros de la versión anterior del paquete que la nueva ya no tiene, y los
/// devuelve.
fn commit_files(prefix: &Path, stage: &Path, receipt: &Receipt) -> Result<Vec<String>, String> {
    let name = &receipt.pkg.name;
    let all = installed(prefix)?;
    let previous: BTreeSet<&String> = all.iter().filter(|(n, _)| n == name).flat_map(|(_, f)| f).collect();
    for f in receipt.files {
        if let Some((owner, _)) = all.iter().find(|(n, files)| n != name && files.contains(f)) {
            return Err(format!(
                "{f} ya es del paquete «{owner}»: desinstálalo antes (osirc uninstall {owner}) o usa otro --prefix."
            ));
        }
        let target = prefix.join(f);
        if !previous.contains(f) && fs::symlink_metadata(&target).is_ok() {
            return Err(format!(
                "{} ya existe y no lo instaló osirc install: muévelo o bórralo antes.",
                target.display()
            ));
        }
    }
    for f in receipt.files {
        let target = prefix.join(f);
        if let Some(dir) = target.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("No se pudo crear {}: {e}", dir.display()))?;
        }
        fs::rename(stage.join(f), &target).map_err(|e| format!("No se pudo instalar {}: {e}", target.display()))?;
    }
    let new: BTreeSet<&String> = receipt.files.iter().collect();
    let removed: Vec<String> = previous.difference(&new).map(|f| f.to_string()).collect();
    for f in &removed {
        remove(&prefix.join(f))?;
    }
    let dir = prefix.join(RECEIPTS);
    fs::create_dir_all(&dir).map_err(|e| format!("No se pudo crear {}: {e}", dir.display()))?;
    write_atomic(&dir.join(format!("{name}.json")), &receipt.to_json())?;
    Ok(removed)
}

fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)
        .and_then(|()| fs::rename(&tmp, path))
        .map_err(|e| format!("No se pudo escribir {}: {e}", path.display()))
}

/// Texto entre comillas dobles de sh.
fn sh_quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        if matches!(c, '"' | '\\' | '$' | '`') {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// `env`: `PATH`, `PKG_CONFIG_PATH` y `CLASSPATH` con el prefijo, sin repetirlo si ya
/// está (se puede cargar dos veces).
fn write_env(prefix: &Path) -> Result<(), String> {
    let text = format!(
        "# Generado por osirc install. Cárgalo en la shell (y añade esta línea a ~/.zshrc o ~/.bashrc):\n\
         #   . {path}\n\
         export OSIR_HOME={home}\n\
         case \":${{PATH}}:\" in\n  *\":$OSIR_HOME/bin:\"*) ;;\n  *) export PATH=\"$OSIR_HOME/bin${{PATH:+:$PATH}}\" ;;\nesac\n\
         case \":${{PKG_CONFIG_PATH}}:\" in\n  *\":$OSIR_HOME/lib/pkgconfig:\"*) ;;\n  \
         *) export PKG_CONFIG_PATH=\"$OSIR_HOME/lib/pkgconfig${{PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}}\" ;;\nesac\n\
         case \":${{CLASSPATH}}:\" in\n  *\":$OSIR_HOME/java/*:\"*) ;;\n  \
         *) export CLASSPATH=\"$OSIR_HOME/java/*${{CLASSPATH:+:$CLASSPATH}}\" ;;\nesac\n",
        path = sh_quoted(&prefix.join("env").display().to_string()),
        home = sh_quoted(&prefix.display().to_string()),
    );
    write_atomic(&prefix.join("env"), &text)
}

fn summary(
    ctx: &Ctx,
    pkg: &Package,
    built: &[Built],
    source: &str,
    git_ref: Option<&str>,
    commit: Option<&str>,
    removed: Vec<String>,
) -> String {
    use std::fmt::Write as _;
    let prefix = ctx.prefix.display();
    let mut out = String::new();
    let version = pkg.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default();
    let _ = writeln!(out, "Instalado {}{version} en {prefix}", pkg.name);
    let rev = git_ref.map(|r| format!(" {r}")).unwrap_or_default();
    let short = commit.map(|c| format!(" @ {}", &c[..c.len().min(10)])).unwrap_or_default();
    let _ = writeln!(out, "  origen: {source}{rev}{short}");
    for p in &pkg.programs {
        let _ = writeln!(out, "  programa {}: bin/{}", p.name, p.name);
    }
    for b in built {
        let _ = writeln!(out, "  biblioteca {} ({}):", b.name, b.detail);
        let _ = writeln!(out, "    C:    include/lib{}.h, lib/lib{}.{LIB_EXT}, pkg-config {}", b.name, b.name, b.name);
        if let Some((krate, ty)) = &b.rust {
            let _ = writeln!(out, "    Rust: rust/{krate} (tipo {ty})");
        }
        match &b.java {
            Some((class, true)) => {
                let _ = writeln!(out, "    Java: java/{}.jar, clase {class}", b.name);
            }
            Some((class, false)) => {
                let _ = writeln!(out, "    Java: java/{class}.java (sin compilar: falta javac)");
            }
            None => {}
        }
    }
    if !removed.is_empty() {
        let _ = writeln!(out, "  quitados de la versión anterior: {}", removed.join(", "));
    }
    let _ = writeln!(out, "\nPara usarlo, carga el entorno (y añade la línea a tu ~/.zshrc o ~/.bashrc):");
    let _ = writeln!(out, "  . {}", sh_quoted(&ctx.prefix.join("env").display().to_string()));
    if !pkg.programs.is_empty() {
        let names: Vec<&str> = pkg.programs.iter().map(|p| p.name.as_str()).collect();
        let _ = writeln!(out, "Así quedan en el PATH {}.", names.join(", "));
    }
    if let (Some(b), Some(lib)) = (built.first(), pkg.libraries.first()) {
        let _ = writeln!(out, "En C:    clang app.c $(pkg-config --cflags --libs {})", b.name);
        if let Some((class, _)) = &b.java {
            let import = lib.java_package.as_ref().map(|p| format!("import {p}.{class}; ")).unwrap_or_default();
            let _ = writeln!(out, "En Java: java --enable-native-access=ALL-UNNAMED App.java   ({import}new {class}(arena))");
        }
        if let Some((krate, ty)) = &b.rust {
            let path = ctx.prefix.join("rust").join(krate);
            let _ = writeln!(out, "En Rust: {krate} = {{ path = {:?} }}   ({krate}::{ty}::load())", path.display().to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formas_del_repositorio() {
        let gh = |s: &str| resolve(s).map(|(o, n, r, p)| {
            assert_eq!((r, p), (None, None), "{s}");
            (o, n)
        });
        let expected = (Origin::Git("https://github.com/osir-lang/primero.git".into()), "primero".to_string());
        for form in [
            "osir-lang/primero",
            "github.com/osir-lang/primero",
            "https://github.com/osir-lang/primero",
            "https://github.com/osir-lang/primero.git",
            "https://github.com/osir-lang/primero/",
        ] {
            assert_eq!(gh(form).unwrap(), expected, "{form}");
        }
        assert_eq!(
            gh("git@github.com:osir-lang/primero.git").unwrap(),
            (Origin::Git("git@github.com:osir-lang/primero.git".into()), "primero".into())
        );
        assert_eq!(
            gh("file:///tmp/repos/demo.git").unwrap(),
            (Origin::Git("file:///tmp/repos/demo.git".into()), "demo".into())
        );
        assert!(gh("https://github.com/osir-lang/primero/tree/dev").unwrap_err().contains("@RAMA"));
        for bad in ["primero", "a/b/../c", "a/b/.git", "-x/y", "../no-existe-de-verdad", "a/.git"] {
            assert!(gh(bad).is_err(), "{bad}");
        }
        let (origin, _) = gh(".").unwrap();
        assert!(matches!(origin, Origin::Local(p) if p.is_absolute()));
    }

    #[test]
    fn ffm_requires_a_stable_foreign_api() {
        for value in ["", "javac 1.8.0_251", "javac 21.0.13.1", "unknown 25"] {
            assert!(!supports_ffm(value));
        }
        for value in ["javac 22", "javac 25.0.5.1\n", "javac 27-ea"] {
            assert!(supports_ffm(value));
        }
    }

    #[test]
    fn version_y_subdirectorio_compactos() {
        let url = || Origin::Git("https://github.com/ploybot-ai/osir-lang.git".into());
        let some = |s: &str| Some(s.to_string());
        let cases = [
            ("ploybot-ai/osir-lang@1.2.0", some("1.2.0"), None),
            ("github.com/ploybot-ai/osir-lang.git@v1.2.0", some("v1.2.0"), None),
            ("ploybot-ai/osir-lang/engine/cluster", None, some("engine/cluster")),
            ("https://github.com/ploybot-ai/osir-lang/engine/cluster@1.2.0", some("1.2.0"), some("engine/cluster")),
        ];
        for (form, r, p) in cases {
            assert_eq!(resolve(form).unwrap(), (url(), "osir-lang".to_string(), r, p), "{form}");
        }
        assert_eq!(
            resolve("https://gitlab.com/equipo/lz4.git@2.0").unwrap(),
            (Origin::Git("https://gitlab.com/equipo/lz4.git".into()), "lz4".into(), some("2.0"), None)
        );
        // La `@` de `git@host:ruta` y la de un usuario en la URL no son versiones.
        assert_eq!(resolve("git@github.com:ploybot-ai/osir-lang.git").unwrap().2, None);
        // Por su nombre, los de este repositorio: cada uno, donde está su osir.json.
        let raiz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
        for (nombre, donde) in PROPIOS {
            assert_eq!(resolve(nombre), resolve(donde), "{nombre}");
            assert_eq!(resolve(&format!("{nombre}@1.2.0")), resolve(&format!("{donde}@1.2.0")), "{nombre}");
            let dir = donde.strip_prefix("ploybot-ai/osir-lang/").unwrap();
            let suyo = if *nombre == "osir-zstd" { "osir-lz4" } else { nombre };
            assert_eq!(paquete::load_in(&raiz.join(dir).canonicalize().unwrap(), &raiz, "").unwrap().name, suyo);
        }
        assert!(resolve("osir-llm-otro").is_err() && resolve("osir-llm/x").is_ok());
        assert_eq!(resolve("https://yo@gitlab.com/equipo/lz4.git").unwrap().2, None);
        // Una rama con `/` va en --ref: tras la @ no puede haber `/`.
        for bad in ["ploybot-ai/osir-lang@", "ploybot-ai/@1.0", "ploybot-ai/osir-lang/tree/main/lib", "ploybot-ai/osir-lang@release/1.x", "ploybot-ai/osir-lang/lib/@1.0"] {
            assert!(resolve(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ejecutable_en_la_salida_de_cargo() {
        let out = r#"{"reason":"compiler-artifact","target":{"name":"osir-core","kind":["lib"]},"executable":null}
{"reason":"compiler-artifact","target":{"name":"osirc","kind":["bin"]},"executable":"/t/release/osirc"}
{"reason":"build-finished","success":true}"#;
        assert_eq!(cargo_executable(out, "osirc"), Some(PathBuf::from("/t/release/osirc")));
        assert_eq!(cargo_executable(out, "otro"), None);
    }

    #[test]
    fn comillas_de_sh_y_json() {
        assert_eq!(sh_quoted("/a b/$x`\"\\"), "\"/a b/\\$x\\`\\\"\\\\\"");
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }
}
