//! Las mismas herramientas en otro equipo. Se abre allí `osirc mcp` con la orden que dé el agente
//! (`ssh`, `docker exec`, `kubectl exec`…) y se le pasan las peticiones por su entrada estándar.
use super::absoluta;
use super::json::{J, obj};
use super::sesion;
use std::fs;
use std::io::{BufRead, BufReader, Error, Read, Result, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Para el saludo. Después se espera lo que haga falta: una comparación puede tardar minutos.
const ABRIR: Duration = Duration::from_secs(60);
const TROZO: usize = 1 << 20;

pub struct Remoto {
    orden: String,
    proceso: Child,
    entra: Option<ChildStdin>,
    lineas: Receiver<String>,
    dice: Arc<Mutex<String>>,
    n: u64,
}

impl Remoto {
    pub fn abrir(orden: &str) -> Result<Self> {
        let mut c = Command::new("sh");
        // En su grupo: así se puede terminar con todo lo que haya abierto la orden.
        c.args(["-c", orden]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0);
        let mut proceso = c.spawn()?;
        let (manda, lineas) = channel();
        let sale = BufReader::new(proceso.stdout.take().expect("con tubo"));
        std::thread::spawn(move || sale.lines().map_while(Result::ok).all(|l| manda.send(l).is_ok()));
        let dice = Arc::new(Mutex::new(String::new()));
        let (mut errores, guarda) = (proceso.stderr.take().expect("con tubo"), dice.clone());
        std::thread::spawn(move || {
            let mut b = [0; 4096];
            while let Ok(n @ 1..) = errores.read(&mut b) {
                let mut g = guarda.lock().unwrap();
                g.push_str(&String::from_utf8_lossy(&b[..n]));
                // Lo último basta para saber qué ha pasado.
                let sobra = g.len().saturating_sub(4000);
                let corte = (sobra..=g.len()).find(|i| g.is_char_boundary(*i)).unwrap_or(0);
                g.drain(..corte);
            }
        });
        let mut r = Self { orden: orden.to_string(), entra: proceso.stdin.take(), proceso, lineas, dice, n: 0 };
        let saludo = obj! {"protocolVersion": "2025-06-18", "capabilities": J::Obj(vec![]), "clientInfo": obj! {"name": super::sesion::cliente().unwrap_or("osirc"), "version": env!("CARGO_PKG_VERSION")}};
        let s = r.pide("initialize", saludo, Some(ABRIR))?;
        if s.get("serverInfo").and_then(|i| i.txt("name")) != Some("osirc") {
            return Err(Error::other(format!("«{orden}» abre un servidor MCP que no es osirc mcp")));
        }
        r.escribe(&obj! {"jsonrpc": "2.0", "method": "notifications/initialized"})?;
        Ok(r)
    }

    fn escribe(&mut self, m: &J) -> Result<()> {
        let e = self.entra.as_mut().expect("solo se cierra al acabar");
        writeln!(e, "{m}").and_then(|()| e.flush()).map_err(|_| self.cortada())
    }

    /// Se ha cerrado. Lo que haya dicho por la salida de errores es lo que lo explica.
    fn cortada(&mut self) -> Error {
        std::thread::sleep(Duration::from_millis(50));
        let dice = self.dice.lock().unwrap().trim().to_string();
        let que = if self.n <= 1 { "no se ha podido abrir osirc mcp en el otro equipo" } else { "se ha cortado la conexión con el otro equipo; lo que hubiera en marcha allí sigue: mira osir_sesiones" };
        Error::other(format!("{que} ({}){}{dice}", self.orden, if dice.is_empty() { "" } else { ":\n" }))
    }

    pub fn pide(&mut self, metodo: &str, params: J, plazo: Option<Duration>) -> Result<J> {
        self.n += 1;
        let id = self.n as f64;
        self.escribe(&obj! {"jsonrpc": "2.0", "id": id, "method": metodo, "params": params})?;
        let fin = plazo.map(|p| Instant::now() + p);
        loop {
            let l = match fin {
                None => self.lineas.recv().map_err(|_| self.cortada())?,
                Some(f) => match self.lineas.recv_timeout(f.saturating_duration_since(Instant::now())) {
                    Ok(l) => l,
                    Err(RecvTimeoutError::Disconnected) => return Err(self.cortada()),
                    Err(RecvTimeoutError::Timeout) => {
                        let e = self.cortada();
                        return Err(Error::other(format!("{e}\nNo contesta en {} s.", ABRIR.as_secs())));
                    }
                },
            };
            // Antes puede escribir algo el que abre la conexión: un aviso de ssh, la orden repetida…
            let Ok(m) = J::leer(&l) else { continue };
            if m.num("id") != Some(id) || m.get("method").is_some() {
                continue;
            }
            if let Some(e) = m.get("error") {
                return Err(Error::other(e.txt("message").unwrap_or("error sin texto").to_string()));
            }
            return Ok(m.get("result").cloned().unwrap_or(J::Nada));
        }
    }

    fn vivo(&mut self) -> bool {
        matches!(self.proceso.try_wait(), Ok(None))
    }

    /// Deja `fichero` en la carpeta `en` de allí, y dice dónde ha quedado.
    fn envia(&mut self, fichero: &Path, en: Option<&str>) -> Result<J> {
        let nombre = fichero.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let datos = fs::read(fichero).map_err(|e| Error::other(format!("{}: {e}", fichero.display())))?;
        let ejecutable = fs::metadata(fichero)?.permissions().mode() & 0o111 != 0;
        let mut hecho = J::Nada;
        for (i, t) in datos.chunks(TROZO).chain(datos.is_empty().then_some(&[][..])).enumerate() {
            let desde = i * TROZO;
            let acaba = desde + t.len() == datos.len();
            hecho = self.pide(RECIBE, obj! {"nombre": nombre.as_str(), "en": en, "desde": desde, "hex": hex(t), "acaba": acaba, "ejecutable": ejecutable}, None)?;
        }
        Ok(hecho)
    }
}

impl Drop for Remoto {
    fn drop(&mut self) {
        // Al cerrarle la entrada, `osirc mcp` acaba solo.
        self.entra = None;
        for _ in 0..50 {
            if !self.vivo() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // SAFETY: es el grupo que se creó para esta orden, y su primer proceso no se ha recogido aún.
        unsafe { libc::kill(-(self.proceso.id() as i32), libc::SIGKILL) };
        let _ = self.proceso.wait();
    }
}

/// Las conexiones abiertas. Se guardan para no abrir una en cada pregunta.
#[derive(Default)]
pub struct Remotos(Vec<Remoto>);

impl Remotos {
    fn con<T>(&mut self, orden: &str, hace: impl FnOnce(&mut Remoto) -> Result<T>) -> Result<T> {
        self.0.retain_mut(Remoto::vivo);
        let i = match self.0.iter().position(|r| r.orden == orden) {
            Some(i) => i,
            None => {
                self.0.push(Remoto::abrir(orden)?);
                self.0.len() - 1
            }
        };
        hace(&mut self.0[i])
    }

    /// El resultado de la herramienta, tal como lo da el otro equipo.
    pub fn usa(&mut self, orden: &str, nombre: &str, a: &J) -> Result<J> {
        let sin = match a {
            J::Obj(v) => J::Obj(v.iter().filter(|(k, _)| k != "equipo").cloned().collect()),
            j => j.clone(),
        };
        self.con(orden, |r| r.pide("tools/call", obj! {"name": nombre, "arguments": sin}, None))
    }

    pub fn envia(&mut self, orden: &str, ficheros: &[String], en: Option<&str>) -> Result<(String, J)> {
        let v: Vec<PathBuf> = ficheros.iter().map(absoluta).collect::<Result<_>>()?;
        if let Some(d) = v.iter().find(|f| !f.is_file()) {
            return Err(Error::other(format!("{} no es un fichero", d.display())));
        }
        self.con(orden, |r| {
            let hechos: Vec<J> = v.iter().map(|f| r.envia(f, en)).collect::<Result<_>>()?;
            let t = hechos.iter().map(|h| format!("{} ({} bytes)\n", h.txt("ruta").unwrap_or(""), h.num("bytes").unwrap_or(0.0))).collect();
            Ok((t, obj! {"ficheros": hechos}))
        })
    }
}

/// Lo que contesta el otro lado a `envia`. No es una herramienta: solo lo usa otro `osirc mcp`.
pub const RECIBE: &str = "osir/recibe";

pub fn recibe(p: &J) -> Result<J> {
    let nombre = p.txt("nombre").filter(|n| !n.is_empty() && !n.contains('/') && !matches!(*n, "." | "..")).ok_or_else(|| Error::other("falta el nombre del fichero"))?;
    let dir = match p.txt("en") {
        Some(d) => PathBuf::from(d),
        None => sesion::raiz()?.join("recibidos"),
    };
    fs::create_dir_all(&dir).map_err(|e| Error::other(format!("{}: {e}", dir.display())))?;
    let dir = absoluta(dir)?;
    // Hasta que no está entero no aparece con su nombre.
    let (ruta, tmp) = (dir.join(nombre), dir.join(format!(".{nombre}.recibiendo")));
    let desde = p.num("desde").unwrap_or(0.0) as u64;
    let datos = de_hex(p.txt("hex").unwrap_or("")).ok_or_else(|| Error::other("el trozo no se entiende"))?;
    let mal = |e: Error| Error::other(format!("{}: {e}", tmp.display()));
    let mut f = fs::OpenOptions::new().create(true).append(desde > 0).write(true).truncate(desde == 0).open(&tmp).map_err(mal)?;
    if f.metadata()?.len() != desde {
        return Err(Error::other(format!("{}: falta un trozo", ruta.display())));
    }
    f.write_all(&datos).map_err(mal)?;
    let bytes = desde + datos.len() as u64;
    if p.get("acaba") == Some(&J::Si(true)) {
        if p.get("ejecutable") == Some(&J::Si(true)) {
            f.set_permissions(fs::Permissions::from_mode(0o755))?;
        }
        drop(f);
        fs::rename(&tmp, &ruta).map_err(mal)?;
    }
    Ok(obj! {"ruta": ruta.display().to_string(), "bytes": bytes})
}

fn hex(b: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    b.iter().flat_map(|x| [D[(x >> 4) as usize] as char, D[(x & 15) as usize] as char]).collect()
}

fn de_hex(s: &str) -> Option<Vec<u8>> {
    let d = |c: u8| (c as char).to_digit(16).map(|n| n as u8);
    s.as_bytes().chunks(2).map(|p| Some(d(p[0])? << 4 | d(*p.get(1)?)?)).collect()
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn los_trozos_se_juntan_en_orden() {
        let d = tempfile::tempdir().unwrap();
        let en = d.path().to_str().unwrap();
        let trozo = |desde: usize, t: &[u8], acaba: bool| recibe(&obj! {"nombre": "x", "en": en, "desde": desde, "hex": hex(t), "acaba": acaba, "ejecutable": true});
        trozo(0, &[0, 255, 16], false).unwrap();
        assert!(!d.path().join("x").exists(), "a medias no se ve");
        assert!(trozo(2, &[1], true).is_err(), "falta un trozo");
        let r = trozo(3, &[7], true).unwrap();
        assert_eq!(r.num("bytes"), Some(4.0));
        assert_eq!(fs::read(d.path().join("x")).unwrap(), [0, 255, 16, 7]);
        assert_eq!(fs::metadata(d.path().join("x")).unwrap().permissions().mode() & 0o111, 0o111);
        assert_eq!((de_hex("0g"), de_hex("012")), (None, None));
        for mal in ["", "..", "a/b"] {
            assert!(recibe(&obj! {"nombre": mal, "en": en, "hex": ""}).is_err(), "{mal}");
        }
    }

    #[test]
    fn si_no_se_abre_dice_por_que() {
        let mal = |o: &str| Remoto::abrir(o).err().unwrap().to_string();
        assert!(mal("echo no hay sitio >&2; exit 3").contains("no hay sitio"));
        // Lo que no es un mensaje se salta; otro servidor MCP no vale.
        let otro = r#"echo Bienvenido; read x; echo '{"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"otro"}}}'; cat > /dev/null"#;
        assert!(mal(otro).contains("no es osirc mcp"), "{}", mal(otro));
    }
}
