//! Un servidor de modelos que se arranca para medirlo, o uno que ya está en marcha.
use super::json::J;
use super::red::{self, Url};
use super::sesion::Orden;
use super::trazas::{self, Trazas};
use crate::optimizar::medir::{Grupo, exited, go_on, reap};
use std::fs::{self, File};
use std::io::{Error, Read, Result, Seek, SeekFrom};
use std::net::TcpListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

/// Abrir un modelo grande y compilar sus núcleos la primera vez lleva minutos.
const ARRANQUE: Duration = Duration::from_secs(900);
/// Donde va el puerto en la orden.
pub const PUERTO: &str = "{puerto}";

/// Lo que se mide: una orden que arranca un servidor, o la dirección de uno.
#[derive(Clone, Debug)]
pub enum Lado {
    Orden(Box<Orden>),
    Marcha(Url),
}

impl Lado {
    pub fn texto(&self) -> String {
        match self {
            Lado::Marcha(u) => u.to_string(),
            Lado::Orden(o) => {
                let nombre = o.programa.file_name().map_or_else(|| o.programa.display().to_string(), |n| n.to_string_lossy().into_owned());
                let entorno = o.entorno.iter().map(|(k, v)| format!("{k}={v} "));
                entorno.collect::<String>() + &std::iter::once(nombre).chain(o.args.iter().cloned()).collect::<Vec<_>>().join(" ")
            }
        }
    }
}

struct Vivo {
    hijo: Child,
    grupo: Option<Grupo>,
    errores: PathBuf,
}

pub struct Servidor {
    pub url: Url,
    pub modelo: String,
    /// El programa, si está en este equipo.
    pid: Option<u32>,
    vivo: Option<Vivo>,
}

fn puerto_libre() -> Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// Si ya contesta. Hay servidores que abren el puerto antes de tener el modelo. De los que no son de
/// chat, basta con que contesten algo que no sea un fallo suyo.
fn listo(url: &Url, chat: bool) -> bool {
    let bien = |ruta| red::pide(url, ruta, None, Duration::from_secs(5)).map(|r| r.0);
    match bien("/health") {
        Ok(200) => true,
        Ok(e) if !chat => e < 500,
        Ok(404) => bien("/v1/models").is_ok_and(|e| e == 200),
        _ => false,
    }
}

impl Servidor {
    /// Lo arranca, o se conecta, y espera a que conteste. Lo que escriba va a `carpeta`.
    pub fn abrir(lado: &Lado, carpeta: &Path, nombre: &str, entorno: &[(&str, &str)], chat: bool) -> Result<Self> {
        let sirve = |url: &Url| if chat { red::modelo(url) } else { Ok(String::new()) };
        let o = match lado {
            Lado::Marcha(url) => {
                let modelo = sirve(url)?;
                return Ok(Self { url: url.clone(), modelo, pid: url.quien(), vivo: None });
            }
            Lado::Orden(o) => o,
        };
        let puerto = puerto_libre()?;
        let pon = |s: &String| s.replace(PUERTO, &puerto.to_string());
        if !o.args.iter().chain(o.entorno.iter().map(|e| &e.1)).any(|a| a.contains(PUERTO)) {
            return Err(Error::other(format!("falta {PUERTO} en los argumentos: ahí se pone el puerto de cada servidor, por ejemplo --port {PUERTO}")));
        }
        let mut o = (**o).clone();
        o.args = o.args.iter().map(pon).collect();
        o.entorno = entorno.iter().map(|(k, v)| (k.to_string(), v.to_string())).chain(o.entorno.iter().map(|(k, v)| (k.clone(), pon(v)))).collect();
        let errores = carpeta.join(format!("{nombre}.errores"));
        let salida = File::create(carpeta.join(format!("{nombre}.salida")))?;
        let mut c = o.limpia()?;
        c.stdout(salida).stderr(File::create(&errores)?).process_group(0);
        let hijo = c.spawn().map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", o.programa.display())))?;
        let grupo = Some(Grupo::new(hijo.id()));
        let mut s = Self { url: Url::local(puerto), modelo: String::new(), pid: Some(hijo.id()), vivo: Some(Vivo { hijo, grupo, errores }) };
        let fin = Instant::now() + ARRANQUE;
        while !listo(&s.url, chat) {
            go_on()?;
            if s.acabado() {
                return Err(Error::other(format!("acaba sin llegar a contestar{}", s.ultimo())));
            }
            if Instant::now() > fin {
                return Err(Error::other(format!("no contesta en {} minutos{}", ARRANQUE.as_secs() / 60, s.ultimo())));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // El puerto se eligió libre, pero otro programa ha podido cogerlo antes: contestaría él.
        if s.acabado() {
            return Err(Error::other(format!("acaba al arrancar{}", s.ultimo())));
        }
        s.modelo = sirve(&s.url)?;
        Ok(s)
    }

    pub fn acabado(&self) -> bool {
        self.vivo.as_ref().is_some_and(|v| exited(v.hijo.id()))
    }

    pub fn pid(&self) -> Option<u32> {
        self.pid
    }

    /// Lo último que ha dicho, para explicar un fallo.
    pub fn ultimo(&self) -> String {
        let Some(v) = &self.vivo else { return String::new() };
        let t = fs::read(&v.errores).unwrap_or_default();
        let t = String::from_utf8_lossy(&t);
        let v: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty() && !l.starts_with("osir lote:")).collect();
        if v.is_empty() { String::new() } else { format!(":\n{}", v[v.len().saturating_sub(6)..].join("\n")) }
    }

    /// Por dónde va lo que escribe.
    pub fn marca(&self) -> u64 {
        self.vivo.as_ref().and_then(|v| fs::metadata(&v.errores).ok()).map_or(0, |m| m.len())
    }

    /// Lo que ha dicho de la GPU entre dos marcas. Nada si no se arrancó aquí.
    pub fn trazas(&self, desde: u64, hasta: u64) -> Option<Trazas> {
        let v = self.vivo.as_ref()?;
        let mut f = File::open(&v.errores).ok()?;
        f.seek(SeekFrom::Start(desde)).ok()?;
        let mut b = vec![];
        f.take(hasta.saturating_sub(desde)).read_to_end(&mut b).ok()?;
        Some(Trazas::leer(&String::from_utf8_lossy(&b)))
    }

    /// La memoria que ocupa ahora el proceso, en bytes. 0 si no se sabe.
    pub fn memoria(&self) -> u64 {
        self.pid().map_or(0, memoria)
    }

    /// Le pide que acabe y, si no lo hace, lo termina.
    pub fn parar(&mut self) {
        let Some(mut v) = self.vivo.take() else { return };
        let pid = v.hijo.id();
        // SAFETY: es el grupo de un hijo sin recoger.
        unsafe { libc::kill(-(pid as i32), libc::SIGTERM) };
        let fin = Instant::now() + Duration::from_secs(10);
        while !exited(pid) && Instant::now() < fin {
            std::thread::sleep(Duration::from_millis(5));
        }
        v.grupo = None;
        reap(pid as i32);
    }
}

impl Drop for Servidor {
    fn drop(&mut self) {
        self.parar();
    }
}

#[cfg(target_os = "macos")]
fn memoria(pid: u32) -> u64 {
    // SAFETY: `u` es del tipo que corresponde a la versión que se pide.
    unsafe {
        let mut u: libc::rusage_info_v4 = std::mem::zeroed();
        if libc::proc_pid_rusage(pid as i32, libc::RUSAGE_INFO_V4, (&raw mut u).cast()) != 0 { 0 } else { u.ri_phys_footprint.max(u.ri_resident_size) }
    }
}

#[cfg(not(target_os = "macos"))]
fn memoria(pid: u32) -> u64 {
    let t = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    t.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|v| v.trim().split(' ').next()?.parse::<u64>().ok()).unwrap_or(0) << 10
}

/// Qué se le pide a un servidor de OSIR para saber qué hace la GPU. A los demás no les dice nada.
pub fn entorno(nucleos: bool) -> Vec<(&'static str, &'static str)> {
    let mut v = vec![trazas::LOTES];
    if nucleos {
        v.extend(trazas::NUCLEOS);
    }
    v
}

/// Las claves que se añaden a cada petición.
pub fn extra(j: Option<&J>) -> Vec<(String, J)> {
    match j {
        Some(J::Obj(v)) => v.clone(),
        _ => vec![],
    }
}
