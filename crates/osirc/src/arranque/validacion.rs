//! Fase de validación de `osirc launch` (docs/produccion-docker.md): con el programa ya
//! en marcha y antes de declararlo listo, ejecuta los pasos de `validate`. Cada paso
//! es una petición HTTP al programa o un comando con el entorno del paquete, y se
//! repite `repeat` veces.
//!
//! Valida el binario compilado para esta máquina y, a la vez, lo precalienta: las
//! peticiones pasan por el programa que va a atender, así que crean el pool de hilos
//! del runtime, calibran sus particiones, cargan las páginas de las bibliotecas y
//! resuelven sus símbolos antes de la primera petición real. Un comando es otro proceso: valida y carga la caché de páginas del sistema,
//! pero no calienta el programa.

use super::perfiles::{Accion, Paso};
use super::{Compartido, Fase, cadena, conectar, senales};
use std::ffi::OsString;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Lo que tardó un paso: la primera vez frente a la mediana es el precalentamiento.
pub struct Medida {
    nombre: String,
    veces: u32,
    primera: Duration,
    mediana: Duration,
    maxima: Duration,
}

impl Medida {
    fn de(paso: &Paso, tiempos: &mut [Duration]) -> Medida {
        let primera = tiempos[0];
        tiempos.sort();
        Medida {
            nombre: paso.nombre.clone(),
            veces: paso.veces,
            primera,
            mediana: tiempos[tiempos.len() / 2],
            maxima: tiempos[tiempos.len() - 1],
        }
    }

    pub fn json(&self) -> String {
        let ms = |d: Duration| format!("{:.3}", d.as_secs_f64() * 1e3);
        format!(
            "{{\"paso\":{},\"veces\":{},\"primera_ms\":{},\"mediana_ms\":{},\"maxima_ms\":{}}}",
            cadena(&self.nombre),
            self.veces,
            ms(self.primera),
            ms(self.mediana),
            ms(self.maxima)
        )
    }
}

fn terminando(estado: &Compartido) -> bool {
    estado.lock().unwrap().fase == Fase::Terminando
}

/// Los pasos en orden; el primer fallo para la validación. `Err` con el motivo.
pub fn validar(pasos: &[Paso], entorno: &[(OsString, OsString)], estado: &Compartido) -> Result<Vec<Medida>, String> {
    let mut medidas = Vec::with_capacity(pasos.len());
    for paso in pasos {
        let mut tiempos = Vec::with_capacity(paso.veces as usize);
        for vez in 1..=paso.veces {
            if terminando(estado) {
                return Err("interrumpida".into());
            }
            let inicio = Instant::now();
            let r = intentar(paso, entorno, estado);
            tiempos.push(inicio.elapsed());
            r.map_err(|m| format!("«{}», vez {vez} de {}: {m}", paso.nombre, paso.veces))?;
        }
        let m = Medida::de(paso, &mut tiempos);
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        eprintln!(
            "osirc launch: validado «{}»: {} {}; primera {:.2} ms, mediana {:.2} ms",
            m.nombre,
            m.veces,
            if m.veces == 1 { "vez" } else { "veces" },
            ms(m.primera),
            ms(m.mediana)
        );
        medidas.push(m);
    }
    Ok(medidas)
}

fn intentar(paso: &Paso, entorno: &[(OsString, OsString)], estado: &Compartido) -> Result<(), String> {
    let salida = match &paso.accion {
        Accion::Http { addr, metodo, ruta, cabeceras, cuerpo } => {
            let parar = || terminando(estado);
            let (codigo, cuerpo) = peticion(addr, metodo, ruta, cabeceras, cuerpo.as_deref(), paso.espera, Some(&parar))?;
            let bien = paso.codigo.map_or((200..300).contains(&codigo), |c| c == u32::from(codigo));
            if !bien {
                let esperado = paso.codigo.map_or("2xx".into(), |c| c.to_string());
                return Err(format!("esperaba {esperado} y respondió {codigo}: {}", extracto(&cuerpo)));
            }
            cuerpo
        }
        Accion::Comando(c) => {
            let (codigo, salida) = comando(c, entorno, paso.espera, estado)?;
            let esperado = paso.codigo.map_or(0, |c| c as i32);
            if codigo != esperado {
                return Err(format!("esperaba la salida {esperado} y salió con {codigo}: {}", extracto(&salida)));
            }
            salida
        }
    };
    if let Some(texto) = &paso.contiene
        && !salida.windows(texto.len().max(1)).any(|w| w == texto.as_bytes())
    {
        return Err(format!("la respuesta no contiene «{texto}»: {}", extracto(&salida)));
    }
    Ok(())
}

fn extracto(datos: &[u8]) -> String {
    let texto = String::from_utf8_lossy(datos);
    let texto = texto.trim();
    match texto.char_indices().nth(200) {
        Some((i, _)) => format!("«{}…»", &texto[..i]),
        None if texto.is_empty() => "(vacía)".into(),
        None => format!("«{texto}»"),
    }
}

/// Un comando con el entorno del paquete y su propio grupo de procesos, para poder
/// matarlo entero si se pasa de tiempo. Devuelve su código y su salida estándar.
fn comando(
    c: &[String],
    entorno: &[(OsString, OsString)],
    espera: Duration,
    estado: &Compartido,
) -> Result<(i32, Vec<u8>), String> {
    let mut hijo = Command::new(&c[0])
        .args(&c[1..])
        .envs(entorno.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .process_group(0)
        .spawn()
        .map_err(|e| format!("no se pudo ejecutar {}: {e}", c[0]))?;
    let pid = hijo.id();
    let mut tubo = hijo.stdout.take().unwrap();
    let (leido, salida) = mpsc::channel();
    thread::spawn(move || {
        let mut v = Vec::new();
        let _ = tubo.read_to_end(&mut v);
        let _ = leido.send(v);
    });
    let (fin, terminado) = mpsc::channel();
    thread::spawn(move || {
        let _ = fin.send(hijo.wait());
    });
    let limite = Instant::now() + espera;
    // La salida se cierra cuando acaban el comando y lo que haya dejado en marcha.
    let matar = |motivo: String| -> Result<(i32, Vec<u8>), String> {
        senales::al_grupo(pid, libc::SIGKILL);
        let _ = terminado.recv();
        Err(motivo)
    };
    let estado_fin = loop {
        let queda = limite.saturating_duration_since(Instant::now());
        if queda.is_zero() {
            return matar(format!("no terminó en {} s", espera.as_secs()));
        }
        if terminando(estado) {
            return matar("interrumpido".into());
        }
        match terminado.recv_timeout(queda.min(Duration::from_millis(100))) {
            Ok(r) => break r.map_err(|e| format!("no se pudo esperar a {}: {e}", c[0]))?,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(format!("se perdió el proceso de {}", c[0])),
        }
    };
    let queda = limite.saturating_duration_since(Instant::now()).max(Duration::from_millis(100));
    let datos = match salida.recv_timeout(queda) {
        Ok(v) => v,
        Err(_) => {
            senales::al_grupo(pid, libc::SIGKILL);
            return Err("terminó, pero algo que dejó en marcha sigue con su salida abierta".into());
        }
    };
    Ok((super::codigo(estado_fin), datos))
}

/// Una petición HTTP/1.1 con `Connection: close`. Lee la respuesta por su
/// `Content-Length`, en trozos (`chunked`) o hasta que se cierra. Con `esperar`,
/// reintenta la conexión mientras nadie escuche y `esperar()` sea falso, hasta que
/// pase `espera`.
pub(super) fn peticion(
    addr: &str,
    metodo: &str,
    ruta: &str,
    cabeceras: &[(String, String)],
    cuerpo: Option<&str>,
    espera: Duration,
    parar: Option<&dyn Fn() -> bool>,
) -> Result<(u16, Vec<u8>), String> {
    let limite = Instant::now() + espera;
    let mut s = loop {
        let queda = limite.saturating_duration_since(Instant::now());
        if let Some(s) = conectar(addr, queda.max(Duration::from_millis(1))) {
            break s;
        }
        match parar {
            Some(parar) if !parar() && Instant::now() + Duration::from_millis(50) < limite => {
                thread::sleep(Duration::from_millis(50));
            }
            _ => return Err(format!("nadie atiende en {addr}")),
        }
    };
    let error = |e: std::io::Error| format!("{addr}: {e}");
    s.set_write_timeout(Some(espera)).map_err(error)?;
    let mut texto = format!("{metodo} {ruta} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in cabeceras {
        texto.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(c) = cuerpo {
        texto.push_str(&format!("Content-Length: {}\r\n", c.len()));
    }
    texto.push_str("\r\n");
    texto.push_str(cuerpo.unwrap_or(""));
    // En una sola escritura: algunos servidores leen una vez y responden.
    s.write_all(texto.as_bytes()).map_err(error)?;
    let sin_cuerpo = metodo == "HEAD";
    let mut datos = Vec::new();
    let mut trozo = [0u8; 16 * 1024];
    loop {
        if let Some(r) = respuesta(&datos, false, sin_cuerpo)? {
            return Ok(r);
        }
        let queda = limite.saturating_duration_since(Instant::now());
        if queda.is_zero() {
            return Err(format!("sin respuesta completa en {} s", espera.as_secs_f64()));
        }
        s.set_read_timeout(Some(queda)).map_err(error)?;
        match s.read(&mut trozo) {
            Ok(0) => {
                return respuesta(&datos, true, sin_cuerpo)?.ok_or_else(|| "la respuesta HTTP se cortó".into());
            }
            Ok(n) => datos.extend_from_slice(&trozo[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(format!("sin respuesta completa en {} s", espera.as_secs_f64()));
            }
            Err(e) => return Err(error(e)),
        }
    }
}

/// La respuesta, si ya está entera; `fin`: la conexión se ha cerrado.
fn respuesta(datos: &[u8], fin: bool, sin_cuerpo: bool) -> Result<Option<(u16, Vec<u8>)>, String> {
    let Some(i) = datos.windows(4).position(|w| w == b"\r\n\r\n") else {
        return if fin { Err("la respuesta HTTP se cortó en la cabecera".into()) } else { Ok(None) };
    };
    let cabecera = String::from_utf8_lossy(&datos[..i]);
    let mut lineas = cabecera.split("\r\n");
    let primera = lineas.next().unwrap_or("");
    let codigo: u16 = match primera.split_whitespace().collect::<Vec<_>>().as_slice() {
        [v, c, ..] if v.starts_with("HTTP/") => c.parse().map_err(|_| format!("línea de estado rara: «{primera}»"))?,
        _ => return Err(format!("no parece HTTP: «{}»", primera.chars().take(80).collect::<String>())),
    };
    let mut longitud = None;
    let mut trozos = false;
    for l in lineas {
        let Some((k, v)) = l.split_once(':') else { continue };
        let v = v.trim();
        if k.eq_ignore_ascii_case("content-length") {
            longitud = Some(v.parse::<usize>().map_err(|_| format!("Content-Length raro: «{v}»"))?);
        } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
            trozos = true;
        }
    }
    let cuerpo = &datos[i + 4..];
    if sin_cuerpo || codigo == 204 || codigo == 304 || (100..200).contains(&codigo) {
        return Ok(Some((codigo, Vec::new())));
    }
    let entero = if trozos {
        juntar(cuerpo)
    } else if let Some(n) = longitud {
        (cuerpo.len() >= n).then(|| cuerpo[..n].to_vec())
    } else {
        fin.then(|| cuerpo.to_vec())
    };
    match entero {
        Some(c) => Ok(Some((codigo, c))),
        None if fin => Err("la respuesta HTTP se cortó en el cuerpo".into()),
        None => Ok(None),
    }
}

/// `Transfer-Encoding: chunked`; `None` si aún no está entero.
fn juntar(mut d: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let fin = d.windows(2).position(|w| w == b"\r\n")?;
        let linea = std::str::from_utf8(&d[..fin]).ok()?;
        let n = usize::from_str_radix(linea.split(';').next()?.trim(), 16).ok()?;
        d = &d[fin + 2..];
        if n == 0 {
            return Some(out);
        }
        if d.len() < n + 2 {
            return None;
        }
        out.extend_from_slice(&d[..n]);
        d = &d[n + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lee_respuestas_por_longitud_por_trozos_y_hasta_el_cierre() {
        let r = |d: &str, fin| respuesta(d.as_bytes(), fin, false);
        let largo = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhola";
        assert_eq!(r(largo, false), Ok(None));
        assert!(r(largo, true).unwrap_err().contains("cuerpo"));
        assert_eq!(r("HTTP/1.1 201 Created\r\ncontent-length: 4\r\n\r\nhola y más", false), Ok(Some((201, b"hola".to_vec()))));
        let trozos = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nhola\r\n6; x=1\r\n mundo\r\n0\r\n\r\n";
        assert_eq!(r(trozos, false), Ok(Some((200, b"hola mundo".to_vec()))));
        assert_eq!(r(&trozos[..trozos.len() - 7], false), Ok(None));
        assert_eq!(r("HTTP/1.0 500 Mal\r\n\r\nse cierra", false), Ok(None));
        assert_eq!(r("HTTP/1.0 500 Mal\r\n\r\nse cierra", true), Ok(Some((500, b"se cierra".to_vec()))));
        assert_eq!(r("HTTP/1.1 204 No Content\r\n\r\n", false), Ok(Some((204, Vec::new()))));
        assert!(r("SSH-2.0-OpenSSH\r\n\r\n", true).unwrap_err().contains("no parece HTTP"));
        assert!(r("HTTP/1.1 200", true).unwrap_err().contains("cabecera"));
    }

    #[test]
    fn el_extracto_se_corta() {
        assert_eq!(extracto(b"  \n"), "(vac\u{ed}a)");
        assert_eq!(extracto("é".repeat(300).as_bytes()), format!("«{}…»", "é".repeat(200)));
    }
}
