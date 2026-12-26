//! Hablar con un servidor de modelos que siga la API de OpenAI, sin más que la biblioteca de Rust:
//! una petición por conexión, y los tokens con el instante en que llega cada uno.
use super::json::{J, obj};
use crate::optimizar::medir::go_on;
use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Result, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Dónde está: `http://equipo:puerto/base`.
#[derive(Clone, Debug, PartialEq)]
pub struct Url {
    pub sitio: String,
    pub base: String,
}

impl Url {
    pub fn leer(s: &str) -> Result<Self> {
        let Some(r) = s.trim().strip_prefix("http://") else {
            return Err(Error::other(format!("{s}: hace falta una dirección http://equipo:puerto. A un servidor con https, o que solo se ve desde otro equipo, se llega con un túnel de ssh o con «equipo»")));
        };
        let (sitio, base) = r.split_once('/').map_or((r, ""), |(a, b)| (a, b));
        if sitio.is_empty() {
            return Err(Error::other(format!("{s}: falta el equipo")));
        }
        // La base de los clientes de OpenAI suele acabar en /v1, que aquí ya va en cada ruta.
        let base = base.trim_end_matches('/').trim_end_matches("v1").trim_end_matches('/');
        Ok(Self { sitio: if sitio.rsplit(':').next().is_some_and(|p| p.parse::<u16>().is_ok()) { sitio.into() } else { format!("{sitio}:80") }, base: if base.is_empty() { String::new() } else { format!("/{base}") } })
    }

    pub fn local(puerto: u16) -> Self {
        Self { sitio: format!("127.0.0.1:{puerto}"), base: String::new() }
    }

    /// El programa que contesta ahí, si es de este equipo.
    pub fn quien(&self) -> Option<u32> {
        let (equipo, puerto) = self.sitio.rsplit_once(':')?;
        if !["127.0.0.1", "localhost", "[::1]", "0.0.0.0"].contains(&equipo) {
            return None;
        }
        let o = std::process::Command::new("lsof").args(["-nP", &format!("-iTCP:{puerto}"), "-sTCP:LISTEN", "-t"]).stderr(std::process::Stdio::null()).output().ok()?;
        String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse().ok()
    }
}

impl std::fmt::Display for Url {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "http://{}{}", self.sitio, self.base)
    }
}

/// Un socket que no se queda esperando para siempre ni cuando se pide acabar.
struct Tubo {
    s: TcpStream,
    fin: Instant,
}

impl Read for Tubo {
    fn read(&mut self, b: &mut [u8]) -> Result<usize> {
        loop {
            match self.s.read(b) {
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                    go_on()?;
                    if Instant::now() >= self.fin {
                        return Err(Error::new(ErrorKind::TimedOut, "no contesta a tiempo"));
                    }
                }
                r => return r,
            }
        }
    }
}

/// El cuerpo de la respuesta, ya sin los trozos de `Transfer-Encoding: chunked`.
struct Cuerpo {
    r: BufReader<Tubo>,
    /// Lo que queda del trozo, o de todo si se sabe cuánto mide.
    queda: Option<u64>,
    trozos: bool,
}

impl Read for Cuerpo {
    fn read(&mut self, b: &mut [u8]) -> Result<usize> {
        if self.trozos && self.queda == Some(0) {
            let mut l = String::new();
            self.r.read_line(&mut l)?;
            if l.trim().is_empty() && !l.is_empty() {
                l.clear();
                self.r.read_line(&mut l)?;
            }
            let n = u64::from_str_radix(l.split(';').next().unwrap_or("").trim(), 16).map_err(|_| Error::new(ErrorKind::UnexpectedEof, "la respuesta se corta"))?;
            if n == 0 {
                self.trozos = false;
                return Ok(0);
            }
            self.queda = Some(n);
        }
        let cabe = self.queda.map_or(b.len(), |q| b.len().min(q as usize));
        let n = if cabe == 0 { 0 } else { self.r.read(&mut b[..cabe])? };
        if n == 0 && cabe > 0 && self.queda.is_some() {
            return Err(Error::new(ErrorKind::UnexpectedEof, "la respuesta se corta"));
        }
        if let Some(q) = &mut self.queda {
            *q -= n as u64;
        }
        Ok(n)
    }
}

/// Manda una petición y devuelve el estado y el cuerpo, aún por leer.
fn abre(url: &Url, ruta: &str, cuerpo: Option<&str>, plazo: Duration) -> Result<(u16, Cuerpo)> {
    let fin = Instant::now() + plazo;
    let dir = url.sitio.to_socket_addrs()?.next().ok_or_else(|| Error::other(format!("no se encuentra {}", url.sitio)))?;
    let s = TcpStream::connect_timeout(&dir, plazo.min(Duration::from_secs(10))).map_err(|e| Error::new(e.kind(), format!("no se puede conectar con {url}: {e}")))?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_millis(200)))?;
    let mut t = Tubo { s, fin };
    let que = if cuerpo.is_some() { "POST" } else { "GET" };
    let mut m = format!("{que} {}{ruta} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", url.base, url.sitio);
    if let Some(c) = cuerpo {
        m.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", c.len()));
    }
    m.push_str("\r\n");
    m.push_str(cuerpo.unwrap_or(""));
    t.s.write_all(m.as_bytes())?;
    let mut r = BufReader::new(t);
    let mut l = String::new();
    r.read_line(&mut l)?;
    let estado = l.split(' ').nth(1).and_then(|e| e.parse().ok()).ok_or_else(|| Error::other(format!("{url} no contesta como un servidor HTTP")))?;
    let (mut queda, mut trozos) = (None, false);
    loop {
        l.clear();
        r.read_line(&mut l)?;
        let Some((k, v)) = l.trim().split_once(':') else { break };
        match k.to_ascii_lowercase().as_str() {
            "content-length" => queda = v.trim().parse().ok(),
            "transfer-encoding" => trozos = v.to_ascii_lowercase().contains("chunked"),
            _ => {}
        }
    }
    Ok((estado, Cuerpo { r, queda: if trozos { Some(0) } else { queda }, trozos }))
}

/// Una petición corta: el estado y lo que contesta.
pub fn pide(url: &Url, ruta: &str, cuerpo: Option<&J>, plazo: Duration) -> Result<(u16, String)> {
    let texto = cuerpo.map(J::to_string);
    let (estado, mut c) = abre(url, ruta, texto.as_deref(), plazo)?;
    let mut b = vec![];
    c.read_to_end(&mut b)?;
    Ok((estado, String::from_utf8_lossy(&b).into_owned()))
}

/// Lo que explica un error del servidor.
pub fn motivo(estado: u16, texto: &str) -> String {
    let j = J::leer(texto).ok();
    let dice = j.as_ref().and_then(|j| j.get("error")).map(|e| e.txt("message").map_or_else(|| e.to_string(), str::to_string));
    format!("contesta {estado}: {}", dice.unwrap_or_else(|| texto.trim().chars().take(300).collect()))
}

/// Una respuesta entera y cuándo llegó cada parte.
#[derive(Clone, Debug, Default)]
pub struct Respuesta {
    pub piensa: String,
    pub dice: String,
    /// Segundos desde que se mandó la petición, y cuántos tokens iban.
    pub llegadas: Vec<(f64, f64)>,
    pub entrada: u64,
    /// De los de entrada, los que el servidor ya tenía leídos. Sin nada, no lo dice.
    pub guardados: Option<u64>,
    pub por: String,
}

impl Respuesta {
    pub fn tokens(&self) -> f64 {
        self.llegadas.last().map_or(0.0, |l| l.1)
    }
    /// En milisegundos.
    pub fn primero(&self) -> Option<f64> {
        self.llegadas.first().map(|l| l.0 * 1e3)
    }
    /// Milisegundos por token después del primero.
    pub fn cada(&self) -> Option<f64> {
        let (a, b) = (self.llegadas.first()?, self.llegadas.last()?);
        (b.1 > a.1).then(|| 1e3 * (b.0 - a.0) / (b.1 - a.1))
    }
}

/// Pide una respuesta en streaming y apunta cuándo llega cada token. Con plantilla, por
/// `/v1/chat/completions`; sin ella, los mensajes seguidos, por `/v1/completions`.
pub fn habla(url: &Url, modelo: &str, mensajes: &[J], plantilla: bool, tokens: usize, extra: &[(String, J)], plazo: Duration) -> Result<Respuesta> {
    let (ruta, dado) = if plantilla {
        ("/v1/chat/completions", ("messages".into(), J::Lista(mensajes.to_vec())))
    } else {
        ("/v1/completions", ("prompt".into(), mensajes.iter().filter_map(|m| m.txt("content")).collect::<Vec<_>>().join("\n\n").into()))
    };
    let mut cuerpo = vec![
        ("model".to_string(), J::from(modelo)),
        dado,
        ("max_tokens".into(), tokens.into()),
        ("temperature".into(), 0u32.into()),
        ("stream".into(), true.into()),
        ("stream_options".into(), obj! {"include_usage": true, "continuous_usage_stats": true}),
    ];
    for (k, v) in extra {
        cuerpo.retain(|x| x.0 != *k);
        cuerpo.push((k.clone(), v.clone()));
    }
    let envio = Instant::now();
    let (estado, mut c) = abre(url, ruta, Some(&J::Obj(cuerpo).to_string()), plazo)?;
    if estado != 200 {
        let mut b = vec![];
        let _ = c.read_to_end(&mut b);
        return Err(Error::other(motivo(estado, &String::from_utf8_lossy(&b))));
    }
    let mut r = Respuesta::default();
    // Hay servidores que solo dicen los tokens al acabar: hasta entonces, uno por trozo con texto.
    let mut a_ojo = false;
    for l in BufReader::new(c).lines() {
        let l = l?;
        let ahora = envio.elapsed().as_secs_f64();
        let Some(d) = l.strip_prefix("data:").map(str::trim).filter(|d| !d.is_empty() && *d != "[DONE]") else { continue };
        let ev = J::leer(d).map_err(|e| Error::other(format!("un trozo de la respuesta no es JSON ({e}): {d}")))?;
        if ev.get("error").is_some_and(|e| *e != J::Nada) {
            return Err(Error::other(motivo(estado, d)));
        }
        let mut hay = false;
        if let Some(J::Lista(v)) = ev.get("choices") {
            for c in v {
                let delta = c.get("delta");
                let parte = |k: &str| delta.and_then(|d| d.txt(k)).unwrap_or("");
                let piensa = if parte("reasoning_content").is_empty() { parte("reasoning") } else { parte("reasoning_content") };
                r.piensa.push_str(piensa);
                let dice = if plantilla { parte("content") } else { c.txt("text").unwrap_or("") };
                r.dice.push_str(dice);
                hay |= !piensa.is_empty() || !dice.is_empty();
                if let Some(p) = c.txt("finish_reason") {
                    r.por = p.to_string();
                }
            }
        }
        let uso = ev.get("usage");
        let numero = |k: &str| uso.and_then(|u| u.num(k));
        if let Some(n) = numero("prompt_tokens") {
            r.entrada = n as u64;
            r.guardados = uso.and_then(|u| u.get("prompt_tokens_details")).and_then(|d| d.num("cached_tokens")).map(|n| n as u64).or(r.guardados);
        }
        let (antes, mut n) = (r.tokens(), numero("completion_tokens").unwrap_or(0.0));
        if hay && n == 0.0 {
            (a_ojo, n) = (true, antes + 1.0);
        }
        if a_ojo && !hay && n > 0.0 {
            // El total: se reparte entre los trozos.
            r.llegadas.iter_mut().for_each(|x| x.1 *= n / antes.max(1.0));
        } else if n > antes {
            r.llegadas.push((ahora, n));
        }
    }
    Ok(r)
}

/// El nombre del modelo que sirve. Hay servidores que no contestan si no es el suyo.
pub fn modelo(url: &Url) -> Result<String> {
    let (estado, t) = pide(url, "/v1/models", None, Duration::from_secs(10))?;
    if estado != 200 {
        return Err(Error::other(format!("{url}/v1/models {}", motivo(estado, &t))));
    }
    let j = J::leer(&t).map_err(|e| Error::other(format!("{url}/v1/models no contesta JSON: {e}")))?;
    let nombre = if let Some(J::Lista(v)) = j.get("data") { v.first().and_then(|m| m.txt("id")).map(str::to_string) } else { None };
    nombre.ok_or_else(|| Error::other(format!("{url} no dice qué modelo sirve")))
}

#[cfg(test)]
pub mod pruebas {
    use super::*;
    use std::net::TcpListener;

    /// Contesta una vez a cada conexión con lo que toque, y devuelve lo que le han pedido.
    fn sirve(respuestas: Vec<String>) -> (Url, std::thread::JoinHandle<Vec<String>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = Url::local(l.local_addr().unwrap().port());
        let h = std::thread::spawn(move || {
            respuestas
                .into_iter()
                .map(|r| {
                    let (mut s, _) = l.accept().unwrap();
                    let mut lee = BufReader::new(s.try_clone().unwrap());
                    let (mut todo, mut largo) = (String::new(), 0);
                    loop {
                        let mut l = String::new();
                        lee.read_line(&mut l).unwrap();
                        if let Some(n) = l.strip_prefix("Content-Length: ") {
                            largo = n.trim().parse().unwrap();
                        }
                        if l.trim().is_empty() {
                            break;
                        }
                        todo.push_str(&l);
                    }
                    let mut c = vec![0; largo];
                    lee.read_exact(&mut c).unwrap();
                    s.write_all(r.as_bytes()).unwrap();
                    todo + &String::from_utf8(c).unwrap()
                })
                .collect()
        });
        (url, h)
    }

    #[test]
    fn se_sabe_que_programa_contesta_en_un_puerto() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let puerto = l.local_addr().unwrap().port();
        let quien = |s: &str| Url::leer(s).unwrap().quien();
        assert_eq!(quien(&format!("http://localhost:{puerto}/v1")), Some(std::process::id()));
        // El de otro equipo no usa esta GPU, aunque aquí haya alguien en ese puerto.
        assert_eq!(quien(&format!("http://otro.test:{puerto}")), None);
        drop(l);
        assert_eq!(quien(&format!("http://127.0.0.1:{puerto}")), None);
    }

    #[test]
    fn se_entiende_la_direccion() {
        assert_eq!(Url::leer("http://a:8000/v1/").unwrap(), Url { sitio: "a:8000".into(), base: String::new() });
        assert_eq!(Url::leer("http://a/b/v1").unwrap(), Url { sitio: "a:80".into(), base: "/b".into() });
        assert!(Url::leer("https://a").is_err() && Url::leer("a:80").is_err() && Url::leer("http://").is_err());
    }

    #[test]
    fn los_tokens_se_cuentan_aunque_el_servidor_solo_de_el_total() {
        let ev = |d: &str| format!("data: {d}\n\n");
        // Con el uso en cada trozo, en trozos de HTTP cortados por cualquier sitio; y sin él.
        let uno = ev(r#"{"choices":[{"delta":{"reasoning_content":"ay"}}],"usage":{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}"#)
            + &ev(r#"{"choices":[{"delta":{"content":"sí"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":5}}"#)
            + &ev("[DONE]");
        let (a, b) = uno.as_bytes().split_at(31);
        let trozo = |t: &[u8]| format!("{:x}\r\n{}\r\n", t.len(), String::from_utf8(t.to_vec()).unwrap());
        let con = format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{}{}0\r\n\r\n", trozo(a), trozo(b));
        let dos = ev(r#"{"choices":[{"delta":{"content":"a"}}]}"#) + &ev(r#"{"choices":[{"delta":{"content":"b"}}]}"#) + &ev(r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":6}}"#);
        let mal = r#"{"error":{"message":"no cabe"}}"#;
        let (url, h) = sirve(vec![con, format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{dos}", dos.len()), format!("HTTP/1.1 400 Mal\r\nContent-Length: {}\r\n\r\n{mal}", mal.len())]);
        let pide = || habla(&url, "m", &[obj! {"role": "user", "content": "¿\"y\"?"}], true, 9, &[("temperature".into(), 1u32.into())], Duration::from_secs(5));
        let r = pide().unwrap();
        assert_eq!((r.piensa.as_str(), r.dice.as_str(), r.por.as_str(), r.entrada, r.guardados), ("ay", "sí", "stop", 7, Some(4)));
        assert_eq!(r.llegadas.iter().map(|l| l.1).collect::<Vec<_>>(), [2.0, 5.0]);
        assert_eq!(pide().unwrap().llegadas.iter().map(|l| l.1).collect::<Vec<_>>(), [3.0, 6.0]);
        assert!(pide().unwrap_err().to_string().contains("contesta 400: no cabe"));
        let pedido = h.join().unwrap().remove(0);
        assert!(pedido.starts_with("POST /v1/chat/completions ") && pedido.contains(r#""content":"¿\"y\"?""#) && pedido.ends_with(r#""temperature":1}"#), "{pedido}");
    }
}
