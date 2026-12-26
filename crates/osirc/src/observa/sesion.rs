//! Un programa en marcha con el observador dentro. Todo lo suyo está en una carpeta, así que se
//! puede mirar desde otro proceso y después de que acabe.
use super::cuentas::Cuentas;
use super::json::{J, obj};
use super::registro::Registro;
use super::vista::{Binarios, CrashRegs, MemoriaDinamica, Opciones, SitioMemoria, Suma, Vista, senal};
use crate::cache;
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{Error, Result};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const OBSERVADOR: &str = include_str!("../../../../runtime/osir_observa.c");
const MEM_OBSERVADOR: &str = include_str!("../../../../runtime/osir_mem_obs.c");
const CARPETA: &str = "OSIR_OBSERVA";
const PERIODO: &str = "OSIR_OBSERVA_PERIODO";
/// `osirc` lanzado por sí mismo para esperar a un programa en segundo plano.
const ESPERA: &str = "OSIRC_OBSERVA_ESPERA";
const DIAS: u64 = 7;
/// Tope por defecto para la carpeta de sesiones (512 MiB); anulable con `OSIR_OBSERVA_MAX_MB`.
const CUOTA_DEFECTO_MB: u64 = 512;

/// Lo que hace falta para repetir una ejecución.
#[derive(Clone, Debug, Default)]
pub struct Orden {
    pub programa: PathBuf,
    pub args: Vec<String>,
    pub carpeta: PathBuf,
    pub entrada: Option<PathBuf>,
    /// Adónde va lo que escribe. Sin nada, a la consola o a la carpeta de la sesión.
    pub salida: Option<PathBuf>,
    /// Cuántas veces seguidas se ejecuta. 0 es una.
    pub veces: u32,
    pub entorno: Vec<(String, String)>,
    pub periodo_us: Option<u32>,
    /// El `.osir` del que salió, si se compiló aquí, y con qué opciones.
    pub fuente: Option<PathBuf>,
    pub opciones: Vec<String>,
    /// Precarga el interpositor de `malloc`/`calloc`/`realloc`/`free` por línea.
    pub memoria: bool,
}

impl Orden {
    fn json(&self) -> J {
        obj! {
            "programa": self.programa.display().to_string(), "argumentos": self.args.clone(), "carpeta": self.carpeta.display().to_string(),
            "entrada": self.entrada.as_ref().map(|e| e.display().to_string()),
            "salida": self.salida.as_ref().map(|e| e.display().to_string()), "veces": self.veces.max(1),
            "entorno": J::Obj(self.entorno.iter().map(|(k, v)| (k.clone(), v.as_str().into())).collect()),
            "periodo_us": self.periodo_us, "fuente": self.fuente.as_ref().map(|e| e.display().to_string()), "opciones": self.opciones.clone(),
            "memoria": self.memoria,
        }
    }

    fn de(j: &J) -> Option<Self> {
        Some(Self {
            programa: j.txt("programa")?.into(),
            args: j.lista("argumentos"),
            carpeta: j.txt("carpeta")?.into(),
            entrada: j.txt("entrada").map(Into::into),
            salida: j.txt("salida").map(Into::into),
            veces: j.num("veces").map_or(1, |n| n as u32),
            entorno: match j.get("entorno") {
                Some(J::Obj(v)) => v.iter().filter_map(|(k, v)| if let J::Txt(v) = v { Some((k.clone(), v.clone())) } else { None }).collect(),
                _ => vec![],
            },
            periodo_us: j.num("periodo_us").map(|n| n as u32),
            fuente: j.txt("fuente").map(Into::into),
            opciones: j.lista("opciones"),
            memoria: matches!(j.get("memoria"), Some(J::Si(true))),
        })
    }

    /// La orden sin el observador.
    pub fn limpia(&self) -> Result<Command> {
        let mut c = Command::new(&self.programa);
        c.args(&self.args).current_dir(&self.carpeta).envs(self.entorno.iter().map(|(k, v)| (k, v)));
        c.env_remove(CARPETA).env_remove(PERIODO);
        c.stdin(match &self.entrada {
            Some(e) => Stdio::from(File::open(e).map_err(|x| Error::other(format!("{}: {x}", e.display())))?),
            None => Stdio::null(),
        });
        Ok(c)
    }
}

pub fn raiz() -> Result<PathBuf> {
    let r = cache::user_cache().ok_or_else(|| Error::other("no hay carpeta de usuario donde guardar las sesiones (falta HOME)"))?.join("observe");
    fs::create_dir_all(&r)?;
    Ok(r)
}

/// El observador compilado para este equipo. Se guarda: solo se compila la primera vez.
fn observador() -> Result<PathBuf> {
    let dir = raiz()?;
    let arch = std::env::consts::ARCH;
    let huella = format!("{:x}", Sha256::new().chain_update(OBSERVADOR).chain_update(arch).finalize());
    let lib = dir.join(format!("observador-{}.{}", &huella[..16], std::env::consts::DLL_EXTENSION));
    if lib.exists() {
        return Ok(lib);
    }
    let tmp = tempfile::tempdir_in(&dir)?;
    let (fuente, hecha) = (tmp.path().join("osir_observa.c"), tmp.path().join("lib"));
    fs::write(&fuente, OBSERVADOR)?;
    let mut clang = Command::new("clang");
    clang.args(["-O2", "-shared", "-fPIC", "-pthread"]).arg(&fuente).arg("-o").arg(&hecha);
    if cfg!(target_os = "linux") {
        clang.arg("-ldl");
    }
    let o = clang.output().map_err(|e| Error::other(format!("no se puede ejecutar clang: {e}")))?;
    if !o.status.success() {
        return Err(Error::other(format!("clang no compila el observador:\n{}", String::from_utf8_lossy(&o.stderr))));
    }
    fs::rename(&hecha, &lib)?;
    Ok(lib)
}

/// Biblioteca interpositora de `malloc`/`calloc`/`realloc`/`free` (`--memory` / `memoria: true`).
fn observador_memoria() -> Result<PathBuf> {
    let dir = raiz()?;
    let arch = std::env::consts::ARCH;
    let huella = format!("{:x}", Sha256::new().chain_update(MEM_OBSERVADOR).chain_update(arch).finalize());
    let lib = dir.join(format!("memobs-{}.{}", &huella[..16], std::env::consts::DLL_EXTENSION));
    if lib.exists() {
        return Ok(lib);
    }
    let tmp = tempfile::tempdir_in(&dir)?;
    let (fuente, hecha) = (tmp.path().join("osir_mem_obs.c"), tmp.path().join("lib"));
    fs::write(&fuente, MEM_OBSERVADOR)?;
    let mut clang = Command::new("clang");
    clang.args(["-O2", "-shared", "-fPIC"]).arg(&fuente).arg("-o").arg(&hecha);
    if cfg!(target_os = "linux") {
        clang.arg("-ldl");
    }
    let o = clang.output().map_err(|e| Error::other(format!("no se puede ejecutar clang: {e}")))?;
    if !o.status.success() {
        return Err(Error::other(format!("clang no compila el perfilador de memoria:\n{}", String::from_utf8_lossy(&o.stderr))));
    }
    fs::rename(&hecha, &lib)?;
    Ok(lib)
}

/// La conexión de `osirc mcp` que es este proceso, con el nombre que dio su cliente. En la consola no hay ninguna.
static CONEXION: OnceLock<String> = OnceLock::new();

/// Desde aquí, las sesiones que se empiecen son de esta conexión, y `last` es la última suya.
pub fn conecta(cliente: &str) {
    let nombre: String = cliente.chars().map(|c| if c.is_control() { ' ' } else { c }).take(40).collect();
    let _ = CONEXION.set(format!("{} {}", std::process::id(), nombre.trim()));
}

pub fn cliente() -> Option<&'static str> {
    CONEXION.get()?.split_once(' ').map(|x| x.1)
}

#[derive(Clone)]
pub struct Sesion {
    pub id: String,
    pub dir: PathBuf,
}

#[derive(Clone, Debug)]
pub struct Fin {
    pub codigo: Option<i32>,
    pub senal: Option<i32>,
    pub segundos: f64,
}

impl Fin {
    fn de(s: ExitStatus, segundos: f64) -> Self {
        Self { codigo: s.code(), senal: s.signal(), segundos }
    }

    pub fn texto(&self) -> String {
        match (self.codigo, self.senal) {
            (Some(0), _) => "terminado bien".into(),
            (Some(c), _) => format!("terminado con el código {c}"),
            (_, Some(s)) => format!("terminado por {}", senal(s)),
            _ => "terminado".into(),
        }
    }
}

fn tamano_dir(ruta: &Path) -> u64 {
    let Ok(m) = fs::symlink_metadata(ruta) else { return 0 };
    if m.is_file() {
        return m.len();
    }
    if !m.is_dir() {
        return 0;
    }
    fs::read_dir(ruta).map_or(0, |d| d.flatten().map(|e| tamano_dir(&e.path())).sum())
}

/// Quita sesiones terminadas, de la más vieja a la más nueva, hasta bajar de `max_bytes`: primero las propias, menos las `quedan`
/// últimas, y luego las que no son de nadie que siga conectado. Las de otra conexión abierta no se tocan.
/// Devuelve cuáles ha borrado y lo que ocupan las demás.
pub fn limpiar_cuota(max_bytes: u64, quedan: usize) -> Result<(Vec<String>, u64)> {
    let con_tam: Vec<(Sesion, u64)> = Sesion::todas().into_iter().map(|s| {
        let t = s.tamano();
        (s, t)
    }).collect();
    let mut total: u64 = con_tam.iter().map(|(_, t)| *t).sum();
    let mut borradas = vec![];
    let (mias, otras): (Vec<_>, Vec<_>) = con_tam.into_iter().partition(|x| x.0.mia());
    // Vienen de más nueva a más vieja: recorremos del final hacia el principio.
    let sin_nadie = otras.into_iter().rev().filter(|x| !x.0.conectada());
    for (s, t) in mias.into_iter().skip(quedan).rev().chain(sin_nadie) {
        if total <= max_bytes {
            break;
        }
        if !s.viva() && !s.empezando() {
            s.borrar();
            total = total.saturating_sub(t);
            borradas.push(s.id);
        }
    }
    Ok((borradas, total))
}

/// Lo que se borró por falta de sitio.
fn borra_viejas(raiz: &Path) -> Vec<String> {
    let Ok(d) = fs::read_dir(raiz) else { return vec![] };
    for e in d.flatten() {
        let s = Sesion { id: e.file_name().to_string_lossy().into_owned(), dir: e.path() };
        let vieja = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t > Duration::from_secs(DIAS * 86400));
        if !vieja {
            continue;
        }
        // Una carpeta a medias es de quien no llegó a crear la sesión, o a borrarla.
        if s.dir.join("orden").exists() && !s.viva() || s.id.starts_with('.') && s.dir.is_dir() {
            s.borrar();
        } else if s.id.starts_with("observador-") {
            let _ = fs::remove_file(&s.dir);
        }
    }
    // Un programa compilado se guarda mientras se use: al arrancarlo se le cambia la fecha.
    for e in ["compilados", "unidos"].into_iter().filter_map(|c| fs::read_dir(raiz.join(c)).ok()).flatten().flatten() {
        let usado = fs::metadata(e.path().join("hecho")).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if usado.is_some_and(|t| t > Duration::from_secs(DIAS * 86400)) {
            let _ = fs::remove_dir_all(e.path());
        }
    }
    let tope_mb = std::env::var("OSIR_OBSERVA_MAX_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(CUOTA_DEFECTO_MB);
    if tope_mb == 0 {
        return vec![];
    }
    // Las dos últimas hacen falta para comparar con la que empieza.
    limpiar_cuota(tope_mb * 1024 * 1024, 2).map_or(vec![], |x| x.0)
}

/// Un módulo con varios, en la carpeta de las sesiones: el mismo texto va siempre al mismo sitio, y así no se vuelve a compilar.
pub fn unido(nombre: &OsStr, texto: &str) -> Result<PathBuf> {
    let dir = raiz()?.join("unidos").join(&format!("{:x}", Sha256::digest(texto))[..16]);
    let hecho = dir.join("hecho");
    fs::create_dir_all(&dir)?;
    let r = dir.join(nombre);
    if !hecho.exists() {
        let tmp = tempfile::NamedTempFile::new_in(&dir)?;
        fs::write(tmp.path(), texto)?;
        tmp.persist(&r).map_err(|e| e.error)?;
    }
    fs::write(hecho, "")?;
    Ok(r)
}

impl Sesion {
    fn nueva(o: &Orden) -> Result<Self> {
        let raiz = raiz()?;
        let borradas = borra_viejas(&raiz);
        let nombre: String = o.programa.file_stem().unwrap_or(OsStr::new("programa")).to_string_lossy().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(24).collect();
        let hora = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
        for k in 0..100 {
            let id = format!("{nombre}-{:x}", (hora + k) & 0xff_ffff);
            let dir = raiz.join(&id);
            match fs::create_dir(&dir) {
                Ok(()) => {
                    if let Some(c) = CONEXION.get() {
                        fs::write(dir.join("conexion"), c)?;
                    }
                    fs::write(dir.join("orden"), o.json().to_string())?;
                    if !borradas.is_empty() {
                        let mb = std::env::var("OSIR_OBSERVA_MAX_MB").unwrap_or(CUOTA_DEFECTO_MB.to_string());
                        fs::write(dir.join("borradas"), format!("Para no pasar de {mb} MB (OSIR_OBSERVA_MAX_MB) se han borrado {} sesiones antiguas: {}.", borradas.len(), borradas.join(", ")))?;
                    }
                    return Ok(Self { id, dir });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        Err(Error::other("no se puede crear la carpeta de la sesión"))
    }

    /// Todas, de la más nueva a la más vieja.
    pub fn todas() -> Vec<Self> {
        let Ok(d) = raiz().and_then(fs::read_dir) else { return vec![] };
        let mut v: Vec<_> = d
            .flatten()
            .filter_map(|e| {
                let hora = fs::metadata(e.path().join("orden")).and_then(|m| m.modified()).ok()?;
                Some((hora, Self { id: e.file_name().to_string_lossy().into_owned(), dir: e.path() }))
            })
            .collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.0));
        v.into_iter().map(|x| x.1).collect()
    }

    /// El proceso de la conexión que la empezó, y el nombre de su cliente.
    fn conexion(&self) -> Option<(u32, String)> {
        let t = fs::read_to_string(self.dir.join("conexion")).ok()?;
        let (pid, cliente) = t.split_once(' ')?;
        Some((pid.parse().ok()?, cliente.to_string()))
    }

    /// Si la empezó esta conexión. En la consola, si se empezó en la consola.
    pub fn mia(&self) -> bool {
        self.conexion().map(|c| c.0) == CONEXION.get().map(|_| std::process::id())
    }

    /// Si quien la empezó sigue ahí y puede volver a pedirla.
    fn conectada(&self) -> bool {
        self.conexion().is_some_and(|c| vive(c.0))
    }

    /// Por su nombre, o `last` para la última: en una conexión, la última suya; en la consola, la última de todas.
    pub fn abrir(id: &str) -> Result<Self> {
        let todas = Self::todas();
        let ultima = |s: &&Self| CONEXION.get().is_none() || s.mia();
        let hay = if id == "last" { todas.iter().find(ultima) } else { todas.iter().find(|s| s.id == id) };
        if id == "last" && hay.is_none() && !todas.is_empty() {
            let otras: Vec<String> = todas.iter().take(5).map(|s| format!("{} ({})", s.id, s.de_quien())).collect();
            return Err(Error::other(format!("esta conexión no ha empezado ninguna sesión. Las de otros se abren por su nombre: {}", otras.join(", "))));
        }
        hay.cloned().ok_or_else(|| Error::other(if todas.is_empty() { "no hay ninguna sesión: empieza una con osirc observe".into() } else { format!("no hay ninguna sesión «{id}»; hay {}", todas.iter().take(8).map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ")) }))
    }

    pub fn orden(&self) -> Result<Orden> {
        let texto = fs::read_to_string(self.dir.join("orden"))?;
        J::leer(&texto).ok().and_then(|j| Orden::de(&j)).ok_or_else(|| Error::other("la sesión está incompleta"))
    }

    pub fn pid(&self) -> Option<u32> {
        fs::read_to_string(self.dir.join("pid")).ok()?.trim().parse().ok()
    }

    pub fn fin(&self) -> Option<Fin> {
        let j = J::leer(&fs::read_to_string(self.dir.join("fin")).ok()?).ok()?;
        let n = |k| j.num(k).map(|n| n as i32);
        Some(Fin { codigo: n("codigo"), senal: n("senal"), segundos: j.num("segundos").unwrap_or(0.0) })
    }

    /// Entre dos ejecuciones no hay programa, pero sí quien va a lanzar la siguiente.
    pub fn viva(&self) -> bool {
        let guarda = || fs::read_to_string(self.dir.join("guarda")).ok()?.trim().parse().ok();
        self.fin().is_none() && (self.pid().is_some_and(vive) || guarda().is_some_and(vive))
    }

    fn preparar(&self, o: &Orden) -> Result<Command> {
        let lib = observador()?;
        let mut c = o.limpia()?;
        let variable = if cfg!(target_os = "macos") { "DYLD_INSERT_LIBRARIES" } else { "LD_PRELOAD" };
        let ya = std::env::var_os(variable).filter(|v| !v.is_empty());
        let mut libs = lib.into_os_string();
        if o.memoria {
            libs.push(":");
            libs.push(observador_memoria()?);
        }
        if let Some(ya) = ya {
            libs.push(":");
            libs.push(ya);
        }
        c.env(variable, libs).env(CARPETA, &self.dir);
        if let Some(us) = o.periodo_us {
            c.env(PERIODO, us.to_string());
        }
        Ok(c)
    }

    fn acaba(&self, s: ExitStatus, segundos: f64) -> Fin {
        let f = Fin::de(s, segundos);
        let j = obj! {"codigo": f.codigo, "senal": f.senal, "segundos": segundos};
        // Entero o nada: puede haber alguien mirando.
        let tmp = self.dir.join("fin.tmp");
        if fs::write(&tmp, j.to_string()).is_ok() {
            let _ = fs::rename(&tmp, self.dir.join("fin"));
        }
        f
    }

    /// En primer plano, con la entrada y las salidas de quien llama. `mientras` se llama cada poco.
    pub fn delante(o: &Orden, mut mientras: impl FnMut(&Self)) -> Result<(Self, Fin)> {
        let s = Self::nueva(o)?;
        let mut c = s.preparar(o)?;
        if o.entrada.is_none() {
            c.stdin(Stdio::inherit());
        }
        if let Some(r) = &o.salida {
            c.stdout(crea(r)?);
        }
        // SAFETY: sin manejadores: Ctrl-C acaba con el programa, y el informe sale igual.
        let antes = unsafe { libc::signal(libc::SIGINT, libc::SIG_IGN) };
        // SAFETY: `signal` se puede llamar entre `fork` y `exec`.
        unsafe {
            c.pre_exec(move || {
                libc::signal(libc::SIGINT, antes);
                Ok(())
            });
        }
        let inicio = Instant::now();
        let hijo = lanza(&mut c, o);
        let mut hijo = hijo.inspect_err(|_| s.borrar())?;
        fs::write(s.dir.join("pid"), hijo.id().to_string())?;
        let mut paso = Duration::from_millis(1);
        let estado = loop {
            if let Some(e) = hijo.try_wait()? {
                break e;
            }
            std::thread::sleep(paso);
            paso = (paso * 2).min(Duration::from_millis(20));
            mientras(&s);
        };
        let f = s.acaba(estado, inicio.elapsed().as_secs_f64());
        // SAFETY: vuelve a lo que había.
        unsafe { libc::signal(libc::SIGINT, antes) };
        Ok((s, f))
    }

    /// En segundo plano: lo que escribe va a `salida` y `errores`, y sigue aunque quien lo lanzó
    /// acabe.
    pub fn detras(o: &Orden) -> Result<Self> {
        let s = Self::nueva(o)?;
        // Aquí, y no en el que espera: así el error de compilarlo se ve.
        observador()?;
        if o.memoria {
            observador_memoria()?;
        }
        let mut c = Command::new(std::env::current_exe()?);
        c.env(ESPERA, &s.dir).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // SAFETY: `setsid` se puede llamar entre `fork` y `exec`.
        unsafe {
            c.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        let mut espera = c.spawn()?;
        let tope = Instant::now() + Duration::from_secs(20);
        while s.pid().is_none() && s.fin().is_none() {
            if espera.try_wait()?.is_some() || Instant::now() > tope {
                let dice = fs::read_to_string(s.dir.join("errores")).unwrap_or_default();
                s.borrar();
                return Err(Error::other(format!("el programa no arranca: {}", dice.trim())));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // Se recoge a quien espera, para no dejarlo zombi en un proceso que dura (el MCP).
        std::thread::spawn(move || espera.wait());
        Ok(s)
    }

    /// Primero se aparta: quien esté mirando no se encuentra media sesión.
    pub fn borrar(&self) {
        let aparte = self.dir.with_file_name(format!(".borrada-{}-{}", std::process::id(), self.id.trim_start_matches('.')));
        let _ = fs::remove_dir_all(if fs::rename(&self.dir, &aparte).is_ok() { &aparte } else { &self.dir });
    }

    /// Se ha creado hace poco y su programa aún no ha arrancado: puede estar compilándose el observador.
    fn empezando(&self) -> bool {
        let edad = || fs::metadata(self.dir.join("orden")).ok()?.modified().ok()?.elapsed().ok();
        self.pid().is_none() && self.fin().is_none() && edad().is_some_and(|t| t < Duration::from_secs(600))
    }

    /// Los registros que hay, uno por proceso, con el que más CPU gastó delante.
    pub fn registros(&self) -> Vec<Registro> {
        let mut v: Vec<Registro> = self.ficheros().iter().filter_map(|p| Registro::leer(p).ok()).collect();
        v.sort_by_key(|r| (std::cmp::Reverse(gasto(r)), r.pid));
        v
    }

    fn ficheros(&self) -> Vec<PathBuf> {
        let Ok(d) = fs::read_dir(&self.dir) else { return vec![] };
        d.flatten().map(|e| e.path()).filter(|p| p.extension() == Some(OsStr::new("obs"))).collect()
    }

    /// Los procesos de la sesión, sin leer lo que se vio de cada uno.
    pub fn procesos(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.ficheros().iter().filter_map(|p| p.file_stem()?.to_str()?.parse().ok()).collect();
        v.sort_unstable();
        v
    }

    /// Todas las ejecuciones de una sesión con varias, sumadas.
    fn suma(&self, b: &mut Binarios, o: &Opciones, veces: u32) -> Option<(Vista, Vec<PathBuf>)> {
        // Si el programa lanza otros, cuentan los del ejecutable que más trabaja.
        let programa = |r: &Registro| r.imagenes.first().map(|i| i.ruta.clone()).unwrap_or_default();
        let mut hay: Vec<(u64, u64, String, PathBuf)> = self.ficheros().into_iter().filter_map(|p| Registro::leer(&p).ok().filter(|r| !r.tramos.is_empty()).map(|r| (r.inicio, gasto(&r), programa(&r), p))).collect();
        hay.sort();
        // Uno muy corto puede acabar antes de la primera mirada.
        let vistos: Vec<u32> = hay.iter().filter_map(|h| h.3.file_stem()?.to_str()?.parse().ok()).collect();
        let lanzados: Vec<u32> = fs::read_to_string(self.dir.join("pids")).unwrap_or_default().lines().filter_map(|l| l.parse().ok()).collect();
        let ahora = self.fin().is_none().then(|| self.pid()).flatten();
        let sin_mirar = lanzados.iter().filter(|p| Some(**p) != ahora && !vistos.contains(p)).count();
        if vistos.is_empty() && self.viva() {
            return None;
        }
        let mut total: std::collections::BTreeMap<&str, u64> = Default::default();
        for h in &hay {
            *total.entry(&h.2).or_default() += h.1;
        }
        let quien = total.into_iter().max_by_key(|t| t.1).map_or("", |t| t.0);
        let mut s = Suma::default();
        let mut imgs = vec![];
        for (.., ruta) in hay.iter().filter(|h| h.2 == quien) {
            // De uno en uno: cada registro ocupa unos 10 MB.
            if let Ok(r) = Registro::leer(ruta) {
                if imgs.is_empty() {
                    imgs = r.imagenes.iter().filter(|i| i.programa).map(|i| PathBuf::from(&i.ruta)).collect();
                }
                s.suma(&r, b, o);
            }
        }
        let mut v = s.vista(o);
        (v.ejecuciones, v.sin_mirar) = (lanzados.len().max(1), sin_mirar);
        v.salida = Some(match self.fin() {
            Some(f) => f.texto(),
            None if self.viva() => format!("en marcha, de {veces}"),
            None => "terminado".into(),
        });
        Some((v, imgs))
    }

    /// Espera a que el observador esté en marcha y mira.
    pub fn mirar(&self, b: &mut Binarios, o: &Opciones, pid: Option<u32>) -> Result<Vista> {
        let (mut v, imagenes, reg_imgs, target_pid) = self.vista(b, o, pid)?;
        let mut rutas = vec![];
        if let Ok(ord) = self.orden() {
            rutas.push(ord.programa);
        }
        rutas.extend(imagenes);
        v.cuentas = Cuentas::leer_imagenes(&self.dir, &rutas, pid);
        if v.rotura.is_some() {
            v.crash_regs = leer_crash_regs(&self.dir, target_pid, v.rotura.as_ref().map(|(_, p, _)| p.as_slice()));
        }
        v.borradas = fs::read_to_string(self.dir.join("borradas")).ok();
        v.memoria_dinamica = leer_memoria_dinamica(&self.dir, target_pid, &reg_imgs, b);
        Ok(v)
    }

    fn vista(&self, b: &mut Binarios, o: &Opciones, pid: Option<u32>) -> Result<(Vista, Vec<PathBuf>, Vec<super::registro::Imagen>, u32)> {
        let veces = self.orden().map_or(1, |o| o.veces);
        let tope = Instant::now() + Duration::from_secs(5);
        let mut r = loop {
            if pid.is_none() && veces > 1 {
                if let Some((v, imgs)) = self.suma(b, o, veces) {
                    // Las reservas, de la última: cada ejecución carga las bibliotecas en otro sitio.
                    let p0 = self.pid().unwrap_or(0);
                    let suyas = self.registros().into_iter().find(|r| r.pid == p0).map_or(vec![], |r| r.imagenes);
                    return Ok((v, imgs, suyas, p0));
                }
            } else {
                let v = self.registros();
                let r = match pid {
                    Some(p) => v.into_iter().find(|r| r.pid == p),
                    None => v.into_iter().next(),
                };
                if let Some(r) = r {
                    break r;
                }
            }
            if let Some(p) = pid {
                return Err(Error::other(format!("en esta sesión no hay ningún proceso {p}")));
            }
            if !self.viva() || Instant::now() > tope {
                return Err(self.sin_observador());
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let muerto = r.estado == 1 && !vive(r.pid);
        if muerto {
            // Murió sin pasar por el final (`_exit`, SIGKILL): lo escrito hasta ahí vale.
            r.estado = 2;
        }
        let target_pid = r.pid;
        let imgs: Vec<PathBuf> = r.imagenes.iter().filter(|i| i.programa).map(|i| PathBuf::from(&i.ruta)).collect();
        let reg_imgs = r.imagenes.clone();
        let mut s = Suma::default();
        s.suma(&r, b, o);
        let mut v = s.vista(o);
        v.salida = match self.fin() {
            Some(f) if Some(r.pid) == self.pid() => {
                let segundos = |s: f64| format!("{s:.3} s").replace('.', ",");
                // La primera vez que se ejecuta un binario, macOS lo revisa antes de dejarlo empezar.
                let antes = f.segundos - v.total as f64 / 1e9;
                let arranque = if antes > 0.05 && r.estado == 2 && !muerto { format!(", {} de ellos antes de empezar", segundos(antes)) } else { String::new() };
                Some(format!("{} en {}{arranque}", f.texto(), segundos(f.segundos)))
            }
            _ if muerto => Some("terminado".into()),
            _ => None,
        };
        Ok((v, imgs, reg_imgs, target_pid))
    }

    fn sin_observador(&self) -> Error {
        let o = self.orden().unwrap_or_default();
        let como = self.fin().map_or(String::new(), |f| format!(" El programa ha {}.", f.texto()));
        let por = if cfg!(target_os = "macos") {
            "macOS no deja entrar en programas protegidos: los de /usr/bin y /System, y los firmados con «hardened runtime». Los que compila osirc sí se dejan. Si es un guion, observa el intérprete instalado aparte (por ejemplo, el de Homebrew)."
        } else {
            "No se puede entrar en programas enlazados de forma estática ni en los que cambian de usuario al ejecutarse."
        };
        Error::other(format!("{} no ha cargado el observador.{como} {por}", o.programa.display()))
    }

    /// Le pide que acabe y, si no hace caso en dos segundos, lo mata.
    pub fn parar(&self) -> Result<Fin> {
        let mira = || self.fin().or_else(|| (!self.viva()).then_some(Fin { codigo: None, senal: None, segundos: 0.0 }));
        if let Some(f) = mira() {
            return Ok(f);
        }
        // Que no empiece otra ejecución.
        fs::write(self.dir.join("para"), "")?;
        let pid = self.pid().ok_or_else(|| Error::other("la sesión no tiene proceso"))? as i32;
        for (s, tope) in [(libc::SIGTERM, 2000), (libc::SIGKILL, 2000)] {
            // SAFETY: el número sigue siendo del programa: quien lo lanzó no lo ha recogido, o ya
            // habría escrito `fin`.
            unsafe { libc::kill(pid, s) };
            let fin = Instant::now() + Duration::from_millis(tope);
            while Instant::now() < fin {
                if let Some(f) = self.fin() {
                    return Ok(f);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        mira().ok_or_else(|| Error::other(format!("el proceso {pid} no acaba")))
    }

    /// Lo último que ha escrito, si es texto, y cuánto ha escrito en total.
    pub fn escrito(&self, que: &str, bytes: usize) -> (String, u64) {
        use std::io::{Read, Seek, SeekFrom};
        let otra = self.orden().ok().and_then(|o| o.salida).filter(|_| que == "salida");
        let Ok(mut f) = File::open(otra.unwrap_or_else(|| self.dir.join(que))) else { return (String::new(), 0) };
        let Some(n) = f.metadata().ok().filter(|m| m.is_file()).map(|m| m.len()) else { return (String::new(), 0) };
        let mut b = vec![];
        let _ = f.seek(SeekFrom::Start(n.saturating_sub(bytes as u64)));
        let _ = f.take(bytes as u64).read_to_end(&mut b);
        (legible(&b).unwrap_or_default(), n)
    }

    pub fn tamano(&self) -> u64 {
        tamano_dir(&self.dir)
    }

    pub fn de_quien(&self) -> String {
        self.conexion().map_or("consola".into(), |c| if c.1.is_empty() { format!("conexión {}", c.0) } else { c.1 })
    }

    pub fn resumen(&self) -> J {
        let o = self.orden().unwrap_or_default();
        let mut linea = vec![o.programa.display().to_string()];
        linea.extend(o.args);
        let bytes = self.tamano();
        obj! {
            "sesion": self.id.clone(), "de": self.de_quien(), "propia": self.mia(), "orden": linea.join(" "), "pid": self.pid(),
            "estado": self.fin().map_or_else(|| if self.viva() { "en marcha".to_string() } else { "terminado".to_string() }, |f| f.texto()),
            "tamano_bytes": bytes, "tamano": super::vista::bytes(bytes as f64),
            "carpeta": self.dir.display().to_string(),
        }
    }
}

fn leer_crash_regs(dir: &Path, pid: u32, pila: Option<&[super::vista::Marco]>) -> Option<CrashRegs> {
    let txt = fs::read_to_string(dir.join(format!("{pid}.crash"))).ok()?;
    let mut arch = String::from("desconocida");
    let (mut sig, mut si_code) = (0u32, 0i32);
    let (mut si_addr, mut pc, mut sp, mut lr, mut fp, mut flags) = (0u64, 0, 0, 0, 0, 0);
    let mut regs = vec![];
    for l in txt.lines() {
        let Some((k, v)) = l.split_once('=') else { continue };
        match k {
            "arch" => arch = v.to_string(),
            "sig" => sig = v.parse().unwrap_or(0),
            "si_code" => si_code = v.parse().unwrap_or(0),
            "si_addr" => si_addr = u64::from_str_radix(v, 16).unwrap_or(0),
            "pc" => pc = u64::from_str_radix(v, 16).unwrap_or(0),
            "sp" => sp = u64::from_str_radix(v, 16).unwrap_or(0),
            "lr" => lr = u64::from_str_radix(v, 16).unwrap_or(0),
            "fp" => fp = u64::from_str_radix(v, 16).unwrap_or(0),
            "flags" => flags = u64::from_str_radix(v, 16).unwrap_or(0),
            "reg" => {
                if let Some((rn, rv)) = v.split_once(':')
                    && let Ok(val) = u64::from_str_radix(rv, 16)
                {
                    regs.push((rn.to_string(), val));
                }
            }
            _ => {}
        }
    }
    let texto_hoja = pila.and_then(|p| p.first()).and_then(|m| m.texto.as_deref()).unwrap_or("");
    let hay_cero = regs.iter().take(8).any(|(_, v)| *v == 0);
    let hay_extremo = regs.iter().take(8).any(|(_, v)| *v == u64::MAX || *v == i64::MAX as u64 || *v == (1u64 << 63));
    let pista = if matches!(sig as i32, libc::SIGSEGV | libc::SIGBUS) && si_addr < 4096 {
        Some(format!("acceso cerca de dirección nula ({si_addr:#x})"))
    } else if sig as i32 == libc::SIGFPE {
        Some("excepción aritmética de hardware (división entera por cero o INT_MIN / -1)".into())
    } else if matches!(sig as i32, libc::SIGTRAP | libc::SIGILL) {
        if hay_cero && (texto_hoja.contains(".div") || texto_hoja.contains(".rem")) {
            Some("registro de argumento a 0 junto a división/resto (posible divisor 0)".into())
        } else if hay_extremo {
            Some("valor extremo en registros (posible desbordamiento aritmético <trap> o subdesbordamiento)".into())
        } else if texto_hoja.contains("comprobaciones") {
            Some("trampa compartida: revisa los registros x0..x7/rax..rdi frente a los límites de índice y aritmética <trap>".into())
        } else {
            None
        }
    } else {
        None
    };
    Some(CrashRegs { arch, sig, si_code, si_addr, pc, sp, lr, fp, flags, regs, pista })
}

fn leer_memoria_dinamica(
    dir: &Path,
    pid: u32,
    imagenes: &[super::registro::Imagen],
    b: &mut Binarios,
) -> Option<MemoriaDinamica> {
    // `cuenta_t`, en runtime/osir_mem_obs.c.
    let b_mem = fs::read(dir.join(format!("{pid}.mem"))).ok().filter(|b| b.starts_with(b"OSIRMEM2"))?;
    let n: Vec<u64> = b_mem[8..].as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
    let [mut llamadas, mut liberaciones, mut bytes_totales, mut bytes_sin_liberar, bytes_pico, ajenas, sin_apuntar] = *n.first_chunk::<7>()?;
    let mut sitios = vec![];
    for &[pc, de_aqui, sueltas, todos, bytes_vivos, pico] in n[7..].as_chunks::<6>().0.iter().filter(|s| s[1] > 0) {
        // Lo que reserva el observador no es del programa.
        if imagenes.iter().any(|i| (i.inicio..i.fin).contains(&pc) && Path::new(&i.ruta).file_name().is_some_and(|f| f.to_string_lossy().starts_with("observador-"))) {
            (llamadas, liberaciones, bytes_totales, bytes_sin_liberar) = (llamadas - de_aqui, liberaciones - sueltas, bytes_totales - todos, bytes_sin_liberar - bytes_vivos);
            continue;
        }
        let (funcion, sitio, texto, propio) = if pc == 0 { ("(otros sitios)".into(), None, None, false) } else { b.resuelve_pc(imagenes, pc) };
        sitios.push(SitioMemoria { pc, funcion, sitio, texto, propio, llamadas: de_aqui, liberaciones: sueltas, bytes_totales: todos, bytes_vivos, bytes_pico: pico });
    }
    sitios.sort_by(|a, c| c.bytes_totales.cmp(&a.bytes_totales).then(c.bytes_vivos.cmp(&a.bytes_vivos)));
    Some(MemoriaDinamica {
        llamadas,
        liberaciones,
        bytes_totales,
        bytes_pico,
        bytes_sin_liberar,
        ajenas,
        sin_apuntar,
        sitios,
    })
}

/// El texto, o nada si son datos. El trozo puede empezar y acabar a mitad de una letra.
fn legible(b: &[u8]) -> Option<String> {
    let t = String::from_utf8_lossy(b);
    let raras = t.chars().filter(|c| *c == '\u{fffd}' || (c.is_control() && !"\n\r\t\x1b\x08".contains(*c))).count();
    (raras <= 6 && raras * 20 <= t.chars().count().max(120)).then(|| t.trim_matches('\u{fffd}').to_string())
}

fn gasto(r: &Registro) -> u64 {
    r.pulsos.last().map_or(0, |p| p.usuario + p.sistema)
}

fn crea(r: &Path) -> Result<File> {
    File::create(r).map_err(|e| Error::other(format!("{}: {e}", r.display())))
}

fn lanza(c: &mut Command, o: &Orden) -> Result<Child> {
    c.spawn().map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", o.programa.display())))
}

pub fn vive(pid: u32) -> bool {
    // SAFETY: la señal 0 no se entrega: solo pregunta.
    unsafe { libc::kill(pid as i32, 0) == 0 || Error::last_os_error().raw_os_error() == Some(libc::EPERM) }
}

/// Si este `osirc` es el que espera a un programa en segundo plano, hace su trabajo.
pub fn espera() -> Option<i32> {
    let dir = PathBuf::from(std::env::var_os(ESPERA)?);
    let s = Sesion { id: String::new(), dir };
    let hecho = (|| {
        let o = s.orden()?;
        fs::write(s.dir.join("guarda"), std::process::id().to_string())?;
        fs::write(s.dir.join("errores"), "")?;
        let inicio = Instant::now();
        let mut fin = None;
        for _ in 0..o.veces.max(1) {
            if s.dir.join("para").exists() {
                break;
            }
            let mut c = s.preparar(&o)?;
            c.env_remove(ESPERA).process_group(0);
            let propia = s.dir.join("salida");
            c.stdout(crea(o.salida.as_ref().unwrap_or(&propia))?).stderr(File::options().append(true).open(s.dir.join("errores"))?);
            let mut hijo = lanza(&mut c, &o)?;
            fs::write(s.dir.join("pid.tmp"), hijo.id().to_string())?;
            fs::rename(s.dir.join("pid.tmp"), s.dir.join("pid"))?;
            use std::io::Write;
            writeln!(File::options().create(true).append(true).open(s.dir.join("pids"))?, "{}", hijo.id())?;
            let e = hijo.wait()?;
            fin = Some(e);
            // Si falla, repetirlo solo taparía el fallo.
            if !e.success() {
                break;
            }
        }
        if let Some(e) = fin {
            s.acaba(e, inicio.elapsed().as_secs_f64());
        }
        Ok::<_, Error>(())
    })();
    if let Err(e) = hecho {
        let _ = fs::write(s.dir.join("errores"), e.to_string());
        return Some(1);
    }
    Some(0)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn lo_que_reserva_el_observador_no_cuenta() {
        let tmp = tempfile::tempdir().unwrap();
        let imagen = |inicio: u64, ruta: &str| super::super::registro::Imagen { base: inicio, inicio, fin: inicio + 100, ruta: ruta.into(), programa: false, uuid: [0; 16] };
        let imagenes = [imagen(1000, "/x/observador-0123.dylib"), imagen(2000, "/x/observador-datos/programa")];
        // Llamadas, liberaciones, bytes, sin liberar, pico, ajenas y sin apuntar. Después, lo mismo por sitio: pc, llamadas, liberaciones, bytes, vivos y pico.
        let n: [u64; 19] = [7, 3, 700, 400, 500, 0, 0, 1010, 2, 1, 200, 100, 200, 2010, 5, 2, 500, 300, 400];
        let mut b = b"OSIRMEM2".to_vec();
        b.extend(n.iter().flat_map(|x| x.to_le_bytes()));
        fs::write(tmp.path().join("9.mem"), b).unwrap();
        let m = leer_memoria_dinamica(tmp.path(), 9, &imagenes, &mut Binarios::default()).unwrap();
        assert_eq!((m.llamadas, m.liberaciones, m.bytes_totales, m.bytes_sin_liberar), (5, 2, 500, 300));
        assert_eq!(m.sitios.iter().map(|s| s.pc).collect::<Vec<_>>(), [2010]);
    }

    #[test]
    fn se_distingue_el_texto_de_los_datos() {
        assert_eq!(legible("línea uno\nlínea dos\n".as_bytes()).unwrap(), "línea uno\nlínea dos\n");
        // Cortado a mitad de una letra.
        assert_eq!(legible(&"ñandú y más".as_bytes()[1..]).unwrap(), "andú y más");
        assert_eq!(legible(b"").unwrap(), "");
        assert_eq!(legible(&(0..=255).cycle().take(2000).collect::<Vec<u8>>()), None);
        assert_eq!(legible(b"\x04\x22\x4d\x18\x64\x40\xa7\0\0\0\0\x05\x5d\xcc\x02"), None);
    }
}
