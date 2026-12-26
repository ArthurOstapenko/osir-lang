//! `osirc launch` (docs/produccion-docker.md): arranca un paquete OSIR en producción.
//!
//! La primera vez en cada máquina detecta lo que tiene el proceso: la CPU y los hilos
//! que le deja el contenedor, la memoria y la GPU. Compila el paquete con
//! `osirc install` para esa CPU y esos hilos, lo guarda y ejecuta su programa. Si la
//! clave (osirc, clang y su CPU, hilos y ficheros del paquete) ya está compilada, la
//! reutiliza sin compilar.
//!
//! Desde el primer momento sirve tres rutas HTTP en un puerto propio:
//! - `/livez` responde 200 mientras el proceso vive, también compilando, para que el
//!   orquestador no lo reinicie a mitad;
//! - `/readyz` responde 503 hasta que el programa está en marcha (y, con
//!   `--ready-tcp` o `--ready-http`, hasta que el programa responde), para que no le
//!   lleguen peticiones mientras compila ni mientras se apaga;
//! - `/status`: la fase, la clave y la máquina detectada, en JSON.
//!
//! Con `validate` en `osir-launch.json`, entre arrancar el programa y declararlo listo
//! hay una fase de validación que también lo precalienta (`validacion.rs`).
//!
//! Reenvía SIGTERM y SIGINT al programa (o a la compilación) y sale con su código.

use crate::cache;
use crate::instalar;
use crate::paquete;
use crate::tiempos::Tiempos;
use crate::tune::arch_flags;
use sha2::{Digest, Sha256};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod perfiles;
mod validacion;
use perfiles::{Accion, Ajustes, Ejecutar, Hilos, Paso, Perfiles};

/// Dirección de las sondas si no se dice otra: solo local. En un contenedor hay que
/// abrirla a la red (`OSIR_HEALTH_ADDR=0.0.0.0:8081` en el Dockerfile).
pub const HEALTH_ADDR: &str = "127.0.0.1:8081";
/// Se escribe en el prefijo cuando la compilación ha terminado bien: sin ella, la
/// clave no está compilada.
const MARCA: &str = ".osir-compilado.json";
/// El resultado de la última validación de ese binario, en el prefijo.
const VALIDACION: &str = ".osir-validacion.json";
/// Lo que espera el programa tras SIGTERM, si la validación falla, antes de SIGKILL.
const GRACIA: Duration = Duration::from_secs(10);

pub struct Opciones<'a> {
    pub paquete: &'a str,
    /// `--path=DIR`: el paquete es ese subdirectorio, y usa ficheros del resto del repositorio.
    pub sub: Option<&'a str>,
    pub dir: Option<&'a str>,
    pub hilos: Option<u32>,
    pub programa: Option<&'a str>,
    pub health: Option<&'a str>,
    pub listo: Option<Sonda>,
    pub comando: Vec<String>,
    /// `--profiles=FICHERO`; sin ella, `OSIR_PROFILES_FILE` u `osir-launch.json` del paquete.
    pub perfiles: Option<&'a str>,
    /// `--profile=A,B`; sin ella, `OSIR_PROFILE`.
    pub perfil: Option<&'a str>,
}

/// Cómo saber que el programa ya atiende.
#[derive(Clone, Debug)]
pub enum Sonda {
    Tcp(String),
    Http { addr: String, ruta: String },
}

impl Sonda {
    pub fn http(valor: &str) -> Sonda {
        let (addr, ruta) = valor.split_once('/').unwrap_or((valor, ""));
        Sonda::Http { addr: addr.into(), ruta: format!("/{ruta}") }
    }

    fn expandir(self, buscar: &dyn Fn(&str) -> Option<String>) -> Result<Sonda, String> {
        Ok(match self {
            Sonda::Tcp(addr) => Sonda::Tcp(expandir(&addr, buscar)?),
            Sonda::Http { addr, ruta } => Sonda::Http { addr: expandir(&addr, buscar)?, ruta: expandir(&ruta, buscar)? },
        })
    }

    fn responde(&self) -> bool {
        match self {
            Sonda::Tcp(addr) => conectar(addr, Duration::from_millis(500)).is_some(),
            Sonda::Http { addr, ruta } => {
                http_get(addr, ruta, Duration::from_secs(1)).is_some_and(|c| (200..300).contains(&c))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Fase {
    Detectando,
    Compilando,
    Arrancando,
    Validando,
    Listo,
    Terminando,
}

impl Fase {
    fn nombre(self) -> &'static str {
        match self {
            Fase::Detectando => "detectando",
            Fase::Compilando => "compilando",
            Fase::Arrancando => "arrancando",
            Fase::Validando => "validando",
            Fase::Listo => "listo",
            Fase::Terminando => "terminando",
        }
    }
}

struct Estado {
    fase: Fase,
    con_sonda: bool,
    app_lista: bool,
    clave: String,
    maquina: String,
    reutilizado: Option<bool>,
    perfiles: Vec<String>,
    /// JSON de la última validación; vacío si no ha habido.
    validacion: String,
    /// Por qué falló la validación; la pone el hilo que valida.
    fallo: Option<String>,
    llego_listo: bool,
}

impl Estado {
    fn listo(&self) -> bool {
        self.fase == Fase::Listo && (!self.con_sonda || self.app_lista)
    }

    fn json(&self) -> String {
        format!(
            "{{\"fase\":\"{}\",\"listo\":{},\"clave\":{},\"reutilizado\":{},\"perfiles\":[{}],\"validacion\":{},\"maquina\":{}}}\n",
            self.fase.nombre(),
            self.listo(),
            cadena(&self.clave),
            self.reutilizado.map_or("null".into(), |r| r.to_string()),
            self.perfiles.iter().map(|p| cadena(p)).collect::<Vec<_>>().join(","),
            if self.validacion.is_empty() { "null" } else { &self.validacion },
            if self.maquina.is_empty() { "null" } else { &self.maquina },
        )
    }
}

type Compartido = Arc<Mutex<Estado>>;

fn fijar(estado: &Compartido, fase: Fase) {
    estado.lock().unwrap().fase = fase;
}

pub fn launch(o: Opciones, tiempos: &Tiempos) -> i32 {
    match ejecutar(o, tiempos) {
        Ok(codigo) => codigo,
        Err(e) => {
            eprintln!("osirc launch: {e}");
            1
        }
    }
}

fn ejecutar(o: Opciones, tiempos: &Tiempos) -> Result<i32, String> {
    senales::instalar();
    let repo = fs::canonicalize(o.paquete).map_err(|e| format!("No se encuentra el paquete {}: {e}", o.paquete))?;
    let paquete = match o.sub {
        Some(sub) => instalar::subdir(&repo, sub)?.0,
        None => repo.clone(),
    };
    let dir = o
        .dir
        .map(PathBuf::from)
        .or_else(|| env::var_os("OSIR_LAUNCH_DIR").filter(|d| !d.is_empty()).map(PathBuf::from))
        .or_else(|| cache::user_cache().map(|c| c.join("launch")))
        .ok_or("No hay dónde guardar lo compilado: usa --dir=DIR u OSIR_LAUNCH_DIR")?;
    // Las opciones y el entorno ganan al fichero de perfiles.
    let (ajustes, fichero, elegidos) = leer_perfiles(&paquete, o.perfiles, o.perfil)?;
    if let Some(f) = &fichero {
        let cuales = if elegidos.is_empty() { "solo los ajustes comunes".into() } else { format!("perfiles {}", elegidos.join(", ")) };
        eprintln!("osirc launch: {cuales} de {}", f.display());
    }
    let (pedido, comando) = if o.programa.is_some() || !o.comando.is_empty() {
        (o.programa.map(String::from), o.comando.clone())
    } else {
        match &ajustes.ejecutar {
            Some(Ejecutar::Programa(p)) => (Some(p.clone()), Vec::new()),
            Some(Ejecutar::Comando(c)) => (None, c.clone()),
            None => (None, Vec::new()),
        }
    };
    // Antes de compilar: un paquete sin el programa pedido no debe gastar la compilación.
    let elegido = elegir(&paquete, &repo, pedido.as_deref(), &comando)?;
    let health = o
        .health
        .map(String::from)
        .or_else(|| env::var("OSIR_HEALTH_ADDR").ok().filter(|a| !a.is_empty()))
        .or_else(|| ajustes.health.clone())
        .unwrap_or_else(|| HEALTH_ADDR.into());
    let listo = o.listo.or_else(|| ajustes.listo.clone().flatten());
    // ${VAR} en las sondas y los pasos HTTP, con el entorno que tendrá el programa.
    let buscar = |nombre: &str| {
        env::var(nombre).ok().or_else(|| ajustes.env.iter().find(|(k, _)| k == nombre).map(|(_, v)| v.clone()))
    };
    let listo = listo.map(|s| s.expandir(&buscar)).transpose()?;
    let pasos = ajustes
        .validar
        .clone()
        .unwrap_or_default()
        .into_iter()
        .map(|p| expandir_paso(p, &buscar))
        .collect::<Result<Vec<_>, _>>()?;
    // Antes de nada, para que la sonda de vida conteste también mientras se compila.
    let estado: Compartido = Arc::new(Mutex::new(Estado {
        fase: Fase::Detectando,
        con_sonda: listo.is_some(),
        app_lista: false,
        clave: String::new(),
        maquina: String::new(),
        reutilizado: None,
        perfiles: elegidos,
        validacion: String::new(),
        fallo: None,
        llego_listo: false,
    }));
    let local = sondas(&health, estado.clone()).map_err(|e| format!("No se pueden abrir las sondas en {health}: {e}"))?;
    eprintln!("osirc launch: sondas en http://{local}/livez, /readyz y /status");

    let huella = tiempos.medir("detectar", huella_clang)?;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32);
    let hilos = o
        .hilos
        .or(match ajustes.hilos {
            Some(Hilos::N(n)) => Some(n),
            Some(Hilos::Auto) | None => None,
        })
        .unwrap_or(cpus);
    let maquina = Maquina::detectar(&huella, cpus, hilos);
    eprint!("{}", maquina.resumen());
    let clave = tiempos
        .medir("clave", || {
            // Los perfiles no cambian el binario: ni el del paquete ni el elegido.
            let fuera: Vec<PathBuf> = std::iter::once(paquete.join(perfiles::FICHERO)).chain(fichero.clone()).collect();
            clave(&paquete, &repo, &huella, hilos, &fuera)
        })?;
    {
        let mut e = estado.lock().unwrap();
        e.clave = clave.clone();
        e.maquina = maquina.json();
    }

    fs::create_dir_all(&dir).map_err(|e| format!("No se pudo crear {}: {e}", dir.display()))?;
    let prefijo = dir.join(&clave);
    let entorno = entorno(&prefijo, &ajustes)?;
    if !pasos.is_empty() {
        eprintln!("osirc launch: {} pasos de validación antes de estar listo", pasos.len());
    }
    let mut descartado = false;
    loop {
        let Some(reutilizado) = preparar((&paquete, &repo), &dir, &clave, hilos, &maquina, &estado, tiempos)? else {
            return Ok(128 + senales::recibida());
        };
        let ya_validado = reutilizado && validado(&prefijo) == Some(true);
        {
            let mut e = estado.lock().unwrap();
            e.reutilizado = Some(reutilizado);
            e.fase = Fase::Arrancando;
            e.validacion.clear();
            e.fallo = None;
            e.llego_listo = false;
        }
        let mut hijo = programa(&prefijo, elegido.as_deref(), &comando, &entorno)
            .spawn()
            .map_err(|e| format!("No se pudo ejecutar el programa: {e}"))?;
        eprintln!("osirc launch: programa en marcha (pid {})", hijo.id());
        let vigia = {
            let (sonda, pasos, entorno, prefijo, estado) =
                (listo.clone(), pasos.clone(), entorno.clone(), prefijo.clone(), estado.clone());
            let pid = hijo.id();
            thread::spawn(move || vigilar(sonda.as_ref(), &pasos, &entorno, pid, &prefijo, &estado))
        };
        let fin = esperar(&mut hijo, &estado).map_err(|e| format!("No se pudo esperar al programa: {e}"))?;
        fijar(&estado, Fase::Terminando);
        let _ = vigia.join();
        let (fallo, llego) = {
            let mut e = estado.lock().unwrap();
            (e.fallo.take(), e.llego_listo)
        };
        // Una señal recibida es un apagado pedido, no un fallo del binario. Un programa que
        // sale por su cuenta antes de validarse devuelve su código (un comando de una
        // vez); uno que muere por una señal (SIGSEGV, SIGILL) no ha pasado la validación.
        let fallo = if senales::recibida() != 0 {
            None
        } else {
            fallo.or_else(|| {
                (!pasos.is_empty() && !llego && fin.signal().is_some())
                    .then(|| format!("el programa murió antes de pasar la validación ({fin})"))
            })
        };
        let Some(fallo) = fallo else {
            eprintln!("osirc launch: el programa terminó ({fin})");
            return Ok(codigo(fin));
        };
        eprintln!("osirc launch: la validación falló: {fallo}");
        let json = format!("{{\"validado\":false,\"error\":{}}}", cadena(&fallo));
        if let Err(e) = anotar(&prefijo, &json) {
            eprintln!("osirc launch: no se pudo guardar el resultado de la validación: {e}");
        }
        // Un binario que ya pasó y ahora falla puede estar estropeado en el volumen: se
        // compila otra vez, una sola. Uno recién compilado que falla no se recompila en
        // cada reinicio: el fallo se queda anotado.
        if ya_validado && !descartado {
            eprintln!("osirc launch: este binario ya había pasado la validación; se descarta y se compila de nuevo");
            if !descartar(&dir, &clave)? {
                return Ok(128 + senales::recibida());
            }
            descartado = true;
            continue;
        }
        return Err(format!("no se declara listo: la validación falló ({fallo})"));
    }
}

/// Compila la clave si no lo está. `Some(true)` si ya estaba compilada; `None` si
/// llega una señal.
fn preparar(
    (paquete, repo): (&Path, &Path),
    dir: &Path,
    clave: &str,
    hilos: u32,
    maquina: &Maquina,
    estado: &Compartido,
    tiempos: &Tiempos,
) -> Result<Option<bool>, String> {
    let prefijo = dir.join(clave);
    // Dos réplicas con el mismo volumen no compilan lo mismo a la vez.
    let Some(_cerrojo) = cerrar(dir, clave)? else {
        return Ok(None);
    };
    if prefijo.join(MARCA).is_file() {
        eprintln!("osirc launch: ya estaba compilado para esta máquina ({})", prefijo.display());
        return Ok(Some(true));
    }
    fijar(estado, Fase::Compilando);
    eprintln!(
        "osirc launch: compilando {} con {hilos} hilos en {} (/readyz responde 503 hasta que termine)",
        paquete.display(),
        prefijo.display()
    );
    let inicio = Instant::now();
    let fin = tiempos.medir("compilar", || compilar(paquete, repo, &prefijo, hilos, dir, estado))?;
    if senales::recibida() != 0 {
        eprintln!("osirc launch: compilación interrumpida por una señal");
        return Ok(None);
    }
    if !fin.success() {
        return Err(format!("la compilación falló ({fin})"));
    }
    let segundos = inicio.elapsed().as_secs_f64();
    marcar(&prefijo, clave, maquina, segundos).map_err(|e| format!("No se pudo guardar la marca de compilación: {e}"))?;
    eprintln!("osirc launch: compilado en {segundos:.1} s");
    Ok(Some(false))
}

/// Aparta el prefijo de la clave y lo borra, con el cerrojo. `false` si llega una señal.
fn descartar(dir: &Path, clave: &str) -> Result<bool, String> {
    let Some(_cerrojo) = cerrar(dir, clave)? else {
        return Ok(false);
    };
    let prefijo = dir.join(clave);
    let aparte = dir.join(format!(".descartado-{clave}-{}", std::process::id()));
    // Primero se renombra: otra réplica nunca ve un prefijo a medio borrar.
    match fs::rename(&prefijo, &aparte) {
        Ok(()) => fs::remove_dir_all(&aparte).map_err(|e| format!("No se pudo borrar {}: {e}", aparte.display()))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("No se pudo apartar {}: {e}", prefijo.display())),
    }
    Ok(true)
}

/// Lo que dice la última validación guardada de un prefijo.
fn validado(prefijo: &Path) -> Option<bool> {
    let texto = fs::read_to_string(prefijo.join(VALIDACION)).ok()?;
    let doc = osir_plan::json::parse(&texto).ok()?;
    let osir_plan::json::Json::Obj(campos) = doc.value else { return None };
    match paquete::get(&campos, "validado")?.value {
        osir_plan::json::Json::Bool(b) => Some(b),
        _ => None,
    }
}

fn anotar(prefijo: &Path, json: &str) -> io::Result<()> {
    let ahora = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // El JSON de la validación con la hora delante.
    let texto = format!("{{\"unix\":{ahora},{}\n", &json[1..]);
    let mut tmp = tempfile::NamedTempFile::new_in(prefijo)?;
    tmp.write_all(texto.as_bytes())?;
    tmp.persist(prefijo.join(VALIDACION))?;
    Ok(())
}

/// `${NOMBRE}` por su valor. Sin `${`, el texto tal cual.
fn expandir(texto: &str, buscar: &dyn Fn(&str) -> Option<String>) -> Result<String, String> {
    let mut out = String::with_capacity(texto.len());
    let mut resto = texto;
    while let Some(i) = resto.find("${") {
        out.push_str(&resto[..i]);
        let tras = &resto[i + 2..];
        let fin = tras.find('}').ok_or_else(|| format!("«{texto}»: falta «}}» después de «${{»"))?;
        let nombre = &tras[..fin];
        let valor = buscar(nombre).ok_or_else(|| {
            format!("«{texto}» usa ${{{nombre}}}, que no está ni en el entorno ni en «env» de los perfiles")
        })?;
        out.push_str(&valor);
        resto = &tras[fin + 1..];
    }
    out.push_str(resto);
    Ok(out)
}

fn expandir_paso(mut paso: Paso, buscar: &dyn Fn(&str) -> Option<String>) -> Result<Paso, String> {
    if let Accion::Http { addr, ruta, cabeceras, cuerpo, .. } = &mut paso.accion {
        *addr = expandir(addr, buscar)?;
        *ruta = expandir(ruta, buscar)?;
        for (_, v) in cabeceras.iter_mut() {
            *v = expandir(v, buscar)?;
        }
        if let Some(c) = cuerpo {
            *c = expandir(c, buscar)?;
        }
    }
    Ok(paso)
}

/// `osirc launch --check=live|ready`: pregunta a un `osirc launch` en marcha. Para el
/// HEALTHCHECK de Docker, que no tiene curl en la imagen.
pub fn comprobar(que: &str, health: Option<&str>) -> i32 {
    let addr = health
        .map(String::from)
        .or_else(|| env::var("OSIR_HEALTH_ADDR").ok().filter(|a| !a.is_empty()))
        .unwrap_or_else(|| HEALTH_ADDR.into())
        .replace("0.0.0.0", "127.0.0.1")
        .replace("[::]", "[::1]");
    let ruta = if que == "live" { "/livez" } else { "/readyz" };
    i32::from(http_get(&addr, ruta, Duration::from_secs(3)) != Some(200))
}

fn codigo(fin: ExitStatus) -> i32 {
    fin.code().unwrap_or_else(|| 128 + fin.signal().unwrap_or(0))
}

// ---------------------------------------------------------------- máquina y clave

struct Maquina {
    cpu: Option<String>,
    cpu_clang: Option<String>,
    /// Las `-target-feature +…` que activa clang con `-mcpu=native`.
    extensiones_clang: usize,
    cpus_maquina: Option<u32>,
    cpus_proceso: u32,
    cuota_cpu: Option<String>,
    memoria_total: Option<u64>,
    memoria_limite: Option<u64>,
    gpus: Vec<String>,
    hilos: u32,
}

fn leer(ruta: &str) -> Option<String> {
    fs::read_to_string(ruta).ok().map(|s| s.trim().to_string())
}

fn sysctl(nombre: &str) -> Option<String> {
    let salida = Command::new("sysctl").args(["-n", nombre]).output().ok()?;
    let texto = String::from_utf8_lossy(&salida.stdout).trim().to_string();
    (salida.status.success() && !texto.is_empty()).then_some(texto)
}

/// Un límite de cgroup v1 sin fijar es un número enorme.
fn limite(valor: &str) -> Option<u64> {
    valor.parse().ok().filter(|&v: &u64| v < 1 << 60)
}

impl Maquina {
    fn detectar(huella: &str, cpus_proceso: u32, hilos: u32) -> Maquina {
        let cpuinfo = leer("/proc/cpuinfo").unwrap_or_default();
        let cpu = cpuinfo
            .lines()
            .find(|l| l.starts_with("model name"))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
            .or_else(|| cfg!(target_os = "macos").then(|| sysctl("machdep.cpu.brand_string")).flatten())
            .or_else(|| fabricante_arm(&cpuinfo));
        let cpus_maquina = if cfg!(target_os = "macos") {
            sysctl("hw.ncpu").and_then(|n| n.parse().ok())
        } else {
            Some(cpuinfo.lines().filter(|l| l.starts_with("processor")).count() as u32).filter(|&n| n > 0)
        };
        let cuota_cpu = leer("/sys/fs/cgroup/cpu.max").filter(|v| !v.starts_with("max")).or_else(|| {
            let cuota: i64 = leer("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")?.parse().ok()?;
            let periodo = leer("/sys/fs/cgroup/cpu/cpu.cfs_period_us")?;
            (cuota > 0).then(|| format!("{cuota} {periodo}"))
        });
        let memoria_limite = leer("/sys/fs/cgroup/memory.max")
            .or_else(|| leer("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
            .and_then(|v| limite(&v));
        let memoria_total = if cfg!(target_os = "macos") {
            sysctl("hw.memsize").and_then(|v| v.parse().ok())
        } else {
            leer("/proc/meminfo").and_then(|m| {
                let kib: u64 = m.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse().ok()?;
                Some(kib * 1024)
            })
        };
        Maquina {
            cpu,
            cpu_clang: objetivo(huella),
            extensiones_clang: huella.matches("\"-target-feature\" \"+").count(),
            cpus_maquina,
            cpus_proceso,
            cuota_cpu,
            memoria_total,
            memoria_limite,
            gpus: gpus(),
            hilos,
        }
    }

    fn memoria(&self) -> Option<u64> {
        match (self.memoria_limite, self.memoria_total) {
            (Some(l), Some(t)) => Some(l.min(t)),
            (l, t) => l.or(t),
        }
    }

    fn resumen(&self) -> String {
        let mib = |b: u64| format!("{} MiB", b >> 20);
        let mut s = format!(
            "osirc launch: CPU {} ({}{}), {} de {} CPU para el proceso{}\n",
            self.cpu.as_deref().unwrap_or("desconocida"),
            self.cpu_clang.as_deref().unwrap_or("sin -target-cpu"),
            match self.extensiones_clang {
                0 => String::new(),
                n => format!(" con {n} extensiones"),
            },
            self.cpus_proceso,
            self.cpus_maquina.map_or("?".into(), |n| n.to_string()),
            self.cuota_cpu.as_ref().map_or(String::new(), |c| format!(" (cuota {c})")),
        );
        s += &format!(
            "osirc launch: memoria {}{}; el runtime la lee al ejecutar (env.mem_available)\n",
            self.memoria().map_or("desconocida".into(), mib),
            self.memoria_limite.map_or(String::new(), |l| format!(", límite del contenedor {}", mib(l))),
        );
        if self.gpus.is_empty() {
            s += "osirc launch: sin GPU\n";
        } else {
            s += &format!("osirc launch: GPU {}. {}\n", self.gpus.join(", "), nota_gpu());
        }
        s += &format!("osirc launch: bibliotecas con {} hilos y {}\n", self.hilos, arch_flags().join(" "));
        s
    }

    fn json(&self) -> String {
        let opcion = |v: &Option<String>| v.as_deref().map_or("null".into(), cadena);
        let numero = |v: Option<u64>| v.map_or("null".into(), |n| n.to_string());
        format!(
            concat!(
                "{{\"so\":{},\"arquitectura\":{},\"cpu\":{},\"cpu_clang\":{},\"extensiones_clang\":{},\"cpus_maquina\":{},",
                "\"cpus_proceso\":{},\"cuota_cpu\":{},\"memoria_total\":{},\"memoria_limite\":{},",
                "\"gpus\":[{}],\"nota_gpu\":{},\"hilos\":{},\"destino\":\"cpu\"}}"
            ),
            cadena(env::consts::OS),
            cadena(env::consts::ARCH),
            opcion(&self.cpu),
            opcion(&self.cpu_clang),
            self.extensiones_clang,
            numero(self.cpus_maquina.map(u64::from)),
            self.cpus_proceso,
            opcion(&self.cuota_cpu),
            numero(self.memoria_total),
            numero(self.memoria_limite),
            self.gpus.iter().map(|g| cadena(g)).collect::<Vec<_>>().join(","),
            if self.gpus.is_empty() { "null".into() } else { cadena(nota_gpu()) },
            self.hilos,
        )
    }
}

fn nota_gpu() -> &'static str {
    if cfg!(target_os = "macos") {
        "Solo la usan las bibliotecas del paquete con \"target\": \"auto\"; las demás se compilan para la CPU"
    } else {
        "Solo se usan las NVIDIA, y solo en las bibliotecas del paquete con \"target\": \"auto\"; las demás se compilan para la CPU"
    }
}

fn gpus() -> Vec<String> {
    if cfg!(target_os = "macos") {
        return vec!["Apple (Metal)".into()];
    }
    let mut encontradas = Vec::new();
    let mut nvidia: Vec<String> = fs::read_dir("/proc/driver/nvidia/gpus")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let info = fs::read_to_string(e.path().join("information")).ok()?;
            let modelo = info.lines().find(|l| l.starts_with("Model:"))?.split_once(':')?.1.trim().to_string();
            Some(format!("NVIDIA {modelo}"))
        })
        .collect();
    nvidia.sort();
    encontradas.extend(nvidia);
    let mut dispositivos: Vec<String> = fs::read_dir("/dev")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.strip_prefix("nvidia").is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit())))
        .map(|n| format!("/dev/{n}"))
        .collect();
    dispositivos.sort();
    if encontradas.is_empty() {
        encontradas.extend(dispositivos);
    }
    let mut render: Vec<String> = fs::read_dir("/dev/dri")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("renderD"))
        .map(|n| format!("/dev/dri/{n}"))
        .collect();
    render.sort();
    encontradas.extend(render);
    if Path::new("/dev/kfd").exists() {
        encontradas.push("AMD ROCm (/dev/kfd)".into());
    }
    if encontradas.is_empty()
        && let Ok(v) = env::var("NVIDIA_VISIBLE_DEVICES")
        && !matches!(v.as_str(), "" | "void" | "none")
    {
        encontradas.push(format!("NVIDIA_VISIBLE_DEVICES={v}"));
    }
    encontradas
}

/// `clang -###` con las opciones de build-lib: versión, triple, CPU de
/// `-mcpu=native`/`-march=native` y sus extensiones. Desde `/`, porque las opciones
/// de cc1 llevan el directorio actual.
fn huella_clang() -> Result<String, String> {
    let salida = Command::new("clang")
        .current_dir("/")
        .arg("-O3")
        .args(arch_flags())
        .args(["-###", "-x", "c", "-", "-c", "-o", "-"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("No se puede ejecutar clang: {e}"))?;
    let texto = String::from_utf8_lossy(&salida.stderr).into_owned();
    if !salida.status.success() || !texto.contains("-triple") {
        return Err(format!("clang no dice su triple ni su CPU:\n{texto}"));
    }
    Ok(texto)
}

/// En Linux sobre ARM, /proc/cpuinfo no trae «model name»: el fabricante sale del
/// «CPU implementer». Con la virtualización de Apple, el modelo («CPU part») es 0.
fn fabricante_arm(cpuinfo: &str) -> Option<String> {
    let valor = |clave: &str| {
        cpuinfo.lines().find(|l| l.starts_with(clave))?.split_once(':').map(|(_, v)| v.trim().to_string())
    };
    let codigo = valor("CPU implementer")?;
    let nombre = match codigo.as_str() {
        "0x41" => "Arm",
        "0x46" => "Fujitsu",
        "0x48" => "HiSilicon",
        "0x4e" => "NVIDIA",
        "0x51" => "Qualcomm",
        "0x61" => "Apple",
        "0x6d" => "Microsoft",
        "0xc0" => "Ampere",
        _ => "ARM",
    };
    let modelo = valor("CPU part").unwrap_or_else(|| "?".into());
    Some(format!("{nombre}, fabricante {codigo}, modelo {modelo}"))
}

fn objetivo(huella: &str) -> Option<String> {
    let resto = huella.split("\"-target-cpu\" \"").nth(1)?;
    Some(resto.split('"').next()?.to_string())
}

fn campo(hash: &mut Sha256, datos: impl AsRef<[u8]>) {
    let datos = datos.as_ref();
    hash.update((datos.len() as u64).to_le_bytes());
    hash.update(datos);
}

/// La memoria y la GPU no entran: no cambian el binario (el runtime lee la memoria
/// al ejecutarse y en Linux no hay código de GPU). Tampoco los ficheros de perfiles,
/// `excluir`: lo que cambia el binario, los hilos, ya entra aparte.
fn clave(paquete: &Path, repo: &Path, huella: &str, hilos: u32, excluir: &[PathBuf]) -> Result<String, String> {
    let mut hash = Sha256::new();
    campo(&mut hash, "osirc-launch-v1");
    // El ejecutable entero: un osirc nuevo, aunque diga la misma versión, recompila.
    let mal = |e: io::Error| format!("No se pudo leer el paquete: {e}");
    campo(&mut hash, env::current_exe().and_then(fs::read).map_err(mal)?);
    campo(&mut hash, huella);
    campo(&mut hash, hilos.to_le_bytes());
    ficheros(&mut hash, paquete, paquete, excluir).map_err(mal)?;
    if paquete != repo {
        // Del resto del repositorio, solo lo que el paquete dice que usa.
        for ruta in paquete::load_in(paquete, repo, "paquete")?.ficheros()? {
            let real = paquete.join(ruta).canonicalize().map_err(mal)?;
            if !real.starts_with(paquete) {
                campo(&mut hash, ruta.as_os_str().as_bytes());
                campo(&mut hash, fs::read(&real).map_err(mal)?);
            }
        }
    }
    Ok(format!("{:x}", hash.finalize())[..24].to_string())
}

fn ficheros(hash: &mut Sha256, raiz: &Path, dir: &Path, excluir: &[PathBuf]) -> io::Result<()> {
    let mut entradas = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
    entradas.sort_by_key(|e| e.file_name());
    for e in entradas {
        let ruta = e.path();
        if e.file_name() == ".git" || e.file_name() == "__pycache__" || excluir.contains(&ruta) {
            continue;
        }
        let relativa = ruta.strip_prefix(raiz).unwrap_or(&ruta).as_os_str().as_bytes().to_vec();
        let tipo = e.file_type()?;
        if tipo.is_symlink() {
            campo(hash, "l");
            campo(hash, relativa);
            campo(hash, fs::read_link(&ruta)?.as_os_str().as_bytes());
        } else if tipo.is_dir() {
            campo(hash, "d");
            campo(hash, relativa);
            ficheros(hash, raiz, &ruta, excluir)?;
        } else {
            campo(hash, "f");
            campo(hash, relativa);
            campo(hash, fs::read(&ruta)?);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- compilar y ejecutar

/// Toma el cerrojo de la clave; `None` si llega una señal mientras otro compila.
fn cerrar(dir: &Path, clave: &str) -> Result<Option<fs::File>, String> {
    let ruta = dir.join(format!("{clave}.lock"));
    let cerrojo = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&ruta)
        .map_err(|e| format!("No se pudo abrir {}: {e}", ruta.display()))?;
    let mut avisado = false;
    loop {
        match cerrojo.try_lock() {
            Ok(()) => return Ok(Some(cerrojo)),
            Err(fs::TryLockError::WouldBlock) => {
                if !avisado {
                    eprintln!("osirc launch: otro proceso compila la misma clave; espero a que termine");
                    avisado = true;
                }
                if senales::recibida() != 0 {
                    return Ok(None);
                }
                thread::sleep(Duration::from_millis(200));
            }
            Err(fs::TryLockError::Error(e)) => return Err(format!("No se pudo tomar {}: {e}", ruta.display())),
        }
    }
}

fn compilar(paquete: &Path, repo: &Path, prefijo: &Path, hilos: u32, dir: &Path, estado: &Compartido) -> Result<ExitStatus, String> {
    // Restos de una compilación interrumpida: con el cerrojo, nadie más instala aquí.
    for e in fs::read_dir(prefijo).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with(".instalando-") {
            let _ = fs::remove_dir_all(e.path());
        }
    }
    let mut install = Command::new(env::current_exe().map_err(|e| format!("No se encuentra el propio osirc: {e}"))?);
    let mut prefix = OsString::from("--prefix=");
    prefix.push(prefijo);
    install
        .arg("install")
        .arg(repo)
        .arg(prefix)
        .arg(format!("--threads={hilos}"))
        .stdin(Stdio::null())
        .stdout(Stdio::from(io::stderr()))
        .process_group(0);
    if let Some(sub) = paquete.strip_prefix(repo).ok().filter(|s| !s.as_os_str().is_empty()) {
        let mut path = OsString::from("--path=");
        path.push(sub);
        install.arg(path);
    }
    // El objeto del runtime queda con lo compilado, en el mismo volumen.
    if env::var_os("OSIRC_RUNTIME_CACHE").is_none() {
        install.env("OSIRC_RUNTIME_CACHE", dir.join("runtime"));
    }
    let mut hijo = install.spawn().map_err(|e| format!("No se pudo ejecutar osirc install: {e}"))?;
    esperar(&mut hijo, estado).map_err(|e| format!("No se pudo esperar a osirc install: {e}"))
}

fn marcar(prefijo: &Path, clave: &str, maquina: &Maquina, segundos: f64) -> io::Result<()> {
    let ahora = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let texto = format!(
        "{{\"clave\":{},\"compilado_unix\":{ahora},\"segundos\":{segundos:.3},\"maquina\":{}}}\n",
        cadena(clave),
        maquina.json()
    );
    let mut tmp = tempfile::NamedTempFile::new_in(prefijo)?;
    tmp.write_all(texto.as_bytes())?;
    tmp.persist(prefijo.join(MARCA))?;
    Ok(())
}

/// El programa del paquete que se ejecuta, o `None` si va un comando tras `--`.
fn elegir(paquete: &Path, repo: &Path, nombre: Option<&str>, comando: &[String]) -> Result<Option<String>, String> {
    if !comando.is_empty() {
        if nombre.is_some() {
            return Err("--program y un comando después de -- no se combinan".into());
        }
        return Ok(None);
    }
    let pkg = paquete::load_in(paquete, repo, "paquete")?;
    let nombres: Vec<&str> = pkg.programs.iter().map(|p| p.name.as_str()).collect();
    match (nombre, nombres.as_slice()) {
        (Some(n), _) if nombres.contains(&n) => Ok(Some(n.to_string())),
        (Some(n), _) => Err(format!("El paquete no tiene el programa «{n}». Tiene: {}", nombres.join(", "))),
        (None, [uno]) => Ok(Some(uno.to_string())),
        (None, []) => Err("El paquete no tiene programas: pon el comando después de --".into()),
        (None, _) => Err(format!(
            "El paquete tiene varios programas ({}): elige uno con --program=NOMBRE",
            nombres.join(", ")
        )),
    }
}

fn programa(prefijo: &Path, elegido: Option<&str>, comando: &[String], entorno: &[(OsString, OsString)]) -> Command {
    let mut cmd = match (elegido, comando.split_first()) {
        (Some(nombre), _) => Command::new(prefijo.join("bin").join(nombre)),
        (None, Some((primero, resto))) => {
            let mut c = Command::new(primero);
            c.args(resto);
            c
        }
        (None, None) => unreachable!("elegir() pide un programa o un comando"),
    };
    cmd.envs(entorno.iter().map(|(k, v)| (k, v))).process_group(0);
    cmd
}

/// Lo que se añade al entorno del programa y de los pasos de validación.
fn entorno(prefijo: &Path, ajustes: &Ajustes) -> Result<Vec<(OsString, OsString)>, String> {
    let con = |var: &str, delante: PathBuf| -> Result<(OsString, OsString), String> {
        let resto = env::var_os(var).map(|v| env::split_paths(&v).collect::<Vec<_>>()).unwrap_or_default();
        let valor = env::join_paths(std::iter::once(delante).chain(resto)).map_err(|e| format!("{var}: {e}"))?;
        Ok((var.into(), valor))
    };
    let mut v = vec![
        con("PATH", prefijo.join("bin"))?,
        ("OSIR_HOME".into(), prefijo.into()),
        con("PKG_CONFIG_PATH", prefijo.join("lib/pkgconfig"))?,
        con("CLASSPATH", prefijo.join("java/*"))?,
        con("LD_LIBRARY_PATH", prefijo.join("lib"))?,
    ];
    // `env` de los perfiles da valores por defecto: una variable que ya trae el entorno
    // (la del Deployment, la de docker run -e) gana.
    for (k, valor) in &ajustes.env {
        if env::var_os(k).is_none() {
            v.push((k.into(), valor.into()));
        }
    }
    Ok(v)
}

/// Los ajustes de los perfiles elegidos, el fichero del que salen y sus nombres.
fn leer_perfiles(paquete: &Path, fichero: Option<&str>, elegidos: Option<&str>) -> Result<(Ajustes, Option<PathBuf>, Vec<String>), String> {
    let elegidos: Vec<String> = elegidos
        .map(String::from)
        .or_else(|| env::var("OSIR_PROFILE").ok())
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(String::from)
        .collect();
    let pedido = fichero.map(PathBuf::from).or_else(|| env::var_os("OSIR_PROFILES_FILE").filter(|f| !f.is_empty()).map(PathBuf::from));
    let ruta = pedido.or_else(|| Some(paquete.join(perfiles::FICHERO)).filter(|r| r.is_file()));
    match ruta {
        Some(r) => {
            let ajustes = Perfiles::leer(&r)?.aplicar(&elegidos)?;
            Ok((ajustes, Some(fs::canonicalize(&r).unwrap_or(r)), elegidos))
        }
        None if elegidos.is_empty() => Ok((Ajustes::default(), None, elegidos)),
        None => Err(format!(
            "Se piden los perfiles {} pero el paquete no tiene {}: ponlo en el paquete o usa --profiles=FICHERO",
            elegidos.join(", "),
            perfiles::FICHERO
        )),
    }
}

/// Espera al hijo y le reenvía, a él y a su grupo, cada señal de terminación.
fn esperar(hijo: &mut Child, estado: &Compartido) -> io::Result<ExitStatus> {
    let mut reenviada = 0;
    let mut fallo_desde: Option<Instant> = None;
    loop {
        if let Some(fin) = hijo.try_wait()? {
            return Ok(fin);
        }
        if estado.lock().unwrap().fallo.is_some() {
            let desde = *fallo_desde.get_or_insert_with(Instant::now);
            if desde.elapsed() > GRACIA {
                eprintln!("osirc launch: el programa no cerró con SIGTERM en {} s; SIGKILL", GRACIA.as_secs());
                senales::al_grupo(hijo.id(), libc::SIGKILL);
                fallo_desde = Some(Instant::now());
            }
        }
        let senal = senales::recibida();
        if senal != 0 && senal != reenviada {
            // Desde ya, /readyz responde 503: el orquestador deja de mandar peticiones.
            fijar(estado, Fase::Terminando);
            eprintln!("osirc launch: señal {senal}, se la paso al proceso {}", hijo.id());
            senales::al_grupo(hijo.id(), senal);
            reenviada = senal;
        }
        thread::sleep(Duration::from_millis(50));
    }
}

/// Espera a la sonda de listo, valida y declara listo; después sigue mirando la sonda.
/// Si la validación falla, lo anota en el estado y para el programa.
fn vigilar(
    sonda: Option<&Sonda>,
    pasos: &[Paso],
    entorno: &[(OsString, OsString)],
    pid: u32,
    prefijo: &Path,
    estado: &Compartido,
) {
    let fase = || estado.lock().unwrap().fase;
    if let Some(s) = sonda {
        while !s.responde() {
            if fase() == Fase::Terminando {
                return;
            }
            thread::sleep(Duration::from_millis(250));
        }
        estado.lock().unwrap().app_lista = true;
    }
    if !pasos.is_empty() {
        {
            let mut e = estado.lock().unwrap();
            if e.fase != Fase::Arrancando {
                return;
            }
            e.fase = Fase::Validando;
        }
        eprintln!("osirc launch: validando el binario (/readyz responde 503 hasta que pase)");
        let inicio = Instant::now();
        match validacion::validar(pasos, entorno, estado) {
            Ok(medidas) => {
                let segundos = inicio.elapsed().as_secs_f64();
                let json = format!(
                    "{{\"validado\":true,\"segundos\":{segundos:.3},\"pasos\":[{}]}}",
                    medidas.iter().map(|m| m.json()).collect::<Vec<_>>().join(",")
                );
                if let Err(e) = anotar(prefijo, &json) {
                    eprintln!("osirc launch: no se pudo guardar el resultado de la validación: {e}");
                }
                estado.lock().unwrap().validacion = json;
                eprintln!("osirc launch: validación superada en {segundos:.2} s");
            }
            Err(motivo) => {
                let mut e = estado.lock().unwrap();
                if e.fase == Fase::Terminando {
                    return;
                }
                e.validacion = format!("{{\"validado\":false,\"error\":{}}}", cadena(&motivo));
                e.fallo = Some(motivo);
                e.fase = Fase::Terminando;
                drop(e);
                senales::al_grupo(pid, libc::SIGTERM);
                return;
            }
        }
    }
    {
        let mut e = estado.lock().unwrap();
        if !matches!(e.fase, Fase::Arrancando | Fase::Validando) {
            return;
        }
        e.fase = Fase::Listo;
        e.llego_listo = true;
    }
    let Some(s) = sonda else {
        eprintln!("osirc launch: listo");
        return;
    };
    eprintln!("osirc launch: listo, el programa responde");
    loop {
        thread::sleep(Duration::from_millis(250));
        let responde = s.responde();
        let mut e = estado.lock().unwrap();
        if e.fase == Fase::Terminando {
            return;
        }
        e.app_lista = responde;
    }
}

// ---------------------------------------------------------------- HTTP

fn sondas(addr: &str, estado: Compartido) -> io::Result<SocketAddr> {
    let escucha = TcpListener::bind(addr)?;
    let local = escucha.local_addr()?;
    thread::spawn(move || {
        for conexion in escucha.incoming().flatten() {
            let estado = estado.clone();
            thread::spawn(move || {
                let _ = atender(conexion, &estado);
            });
        }
    });
    Ok(local)
}

fn atender(mut conexion: TcpStream, estado: &Compartido) -> io::Result<()> {
    conexion.set_read_timeout(Some(Duration::from_secs(2)))?;
    conexion.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut peticion = [0u8; 2048];
    let mut n = 0;
    // Se lee la cabecera entera: cerrar con datos sin leer haría un RST.
    while n < peticion.len() && !peticion[..n].windows(4).any(|w| w == b"\r\n\r\n") {
        let leidos = conexion.read(&mut peticion[n..])?;
        if leidos == 0 {
            break;
        }
        n += leidos;
    }
    let texto = String::from_utf8_lossy(&peticion[..n]);
    let mut partes = texto.split_whitespace();
    let metodo = partes.next().unwrap_or("");
    let ruta = partes.next().unwrap_or("").split('?').next().unwrap_or("");
    let (codigo, cuerpo, tipo) = if !matches!(metodo, "GET" | "HEAD") {
        (405, "solo GET\n".to_string(), "text/plain")
    } else {
        let e = estado.lock().unwrap();
        match ruta {
            "/livez" => (200, format!("vivo: {}\n", e.fase.nombre()), "text/plain"),
            "/readyz" if e.listo() => (200, "listo\n".into(), "text/plain"),
            "/readyz" if e.fase == Fase::Listo => (503, "no listo: el programa no responde\n".into(), "text/plain"),
            "/readyz" => (503, format!("no listo: {}\n", e.fase.nombre()), "text/plain"),
            "/status" => (200, e.json(), "application/json"),
            _ => (404, "rutas: /livez, /readyz y /status\n".into(), "text/plain"),
        }
    };
    let razon = match codigo {
        200 => "OK",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Service Unavailable",
    };
    let mut respuesta = format!(
        "HTTP/1.1 {codigo} {razon}\r\nContent-Type: {tipo}; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        cuerpo.len()
    );
    if metodo != "HEAD" {
        respuesta += &cuerpo;
    }
    conexion.write_all(respuesta.as_bytes())?;
    Ok(())
}

fn conectar(addr: &str, espera: Duration) -> Option<TcpStream> {
    addr.to_socket_addrs().ok()?.find_map(|a| TcpStream::connect_timeout(&a, espera).ok())
}

/// Código de estado de `GET ruta`, o `None` si no responde.
fn http_get(addr: &str, ruta: &str, espera: Duration) -> Option<u16> {
    validacion::peticion(addr, "GET", ruta, &[], None, espera, None).ok().map(|(c, _)| c)
}

/// Cadena JSON con comillas y escapes.
fn cadena(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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

// ---------------------------------------------------------------- señales

mod senales {
    use std::sync::atomic::{AtomicI32, Ordering};

    static RECIBIDA: AtomicI32 = AtomicI32::new(0);

    extern "C" fn anotar(senal: libc::c_int) {
        RECIBIDA.store(senal, Ordering::SeqCst);
    }

    /// SIGTERM y SIGINT solo se anotan: el bucle de espera se los pasa al hijo.
    pub fn instalar() {
        let manejador = anotar as extern "C" fn(libc::c_int);
        for senal in [libc::SIGTERM, libc::SIGINT] {
            // SAFETY: el manejador solo hace una escritura atómica.
            unsafe {
                libc::signal(senal, manejador as libc::sighandler_t);
            }
        }
    }

    pub fn recibida() -> i32 {
        RECIBIDA.load(Ordering::SeqCst)
    }

    /// A todo el grupo del hijo: el hijo se lanza con `process_group(0)`, así que
    /// también llega a los procesos que haya creado (clang en una compilación).
    pub fn al_grupo(pid: u32, senal: i32) {
        // SAFETY: kill no toca memoria del proceso.
        unsafe {
            libc::kill(-(pid as libc::pid_t), senal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{expandir, fabricante_arm};

    #[test]
    fn fabricante_en_arm() {
        // Así lo ve un contenedor Linux en un Mac con Apple silicon.
        let apple = "processor\t: 0\nFeatures\t: fp asimd\nCPU implementer\t: 0x61\nCPU part\t: 0x000\n";
        assert_eq!(fabricante_arm(apple).unwrap(), "Apple, fabricante 0x61, modelo 0x000");
        assert_eq!(fabricante_arm("CPU implementer\t: 0xc0\nCPU part\t: 0xac3\n").unwrap(), "Ampere, fabricante 0xc0, modelo 0xac3");
        assert_eq!(fabricante_arm("model name\t: Intel\n"), None);
    }

    #[test]
    fn expande_variables() {
        let buscar = |n: &str| (n == "PUERTO").then(|| "8080".to_string());
        assert_eq!(expandir("127.0.0.1:${PUERTO}/a?p=${PUERTO}", &buscar).unwrap(), "127.0.0.1:8080/a?p=8080");
        assert_eq!(expandir("sin nada $PUERTO", &buscar).unwrap(), "sin nada $PUERTO");
        assert!(expandir("${OTRA}", &buscar).unwrap_err().contains("usa ${OTRA}"));
        assert!(expandir("a ${PUERTO", &buscar).unwrap_err().contains("falta «}»"));
    }
}
