//! Perfiles de `osirc launch` en JSON (`osir-launch.json`, docs/produccion-docker.md).
//!
//! ```json
//! {
//!   "osir_launch": 1,
//!   "ready": {"tcp": "127.0.0.1:8080"},
//!   "env": {"PUERTO": "8080"},
//!   "profiles": {
//!     "desarrollo": {"threads": 1, "env": {"PUERTO": "8090"}, "ready": {"tcp": "127.0.0.1:8090"}},
//!     "produccion": {"threads": "auto", "ready": {"http": "127.0.0.1:8080/salud"}}
//!   }
//! }
//! ```
//!
//! Los ajustes de arriba valen siempre; cada perfil elegido los cambia, en el orden en
//! que se eligen. Las opciones de la línea de órdenes y las variables de entorno ganan
//! a todo lo del fichero. `validate` son los pasos de la fase de validación
//! (`validacion.rs`).

use super::Sonda;
use crate::paquete::{R, array, check_keys, get, object, string, uint};
use osir_plan::json::{self, Json, Key, Node};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const FICHERO: &str = "osir-launch.json";
const VERSION: u64 = 1;
const MAX_HILOS: u64 = 64;
const AJUSTES: &[&str] = &["program", "command", "threads", "health", "ready", "env", "validate"];
const PASO: &[&str] = &["name", "http", "method", "headers", "body", "command", "status", "contains", "repeat", "timeout"];
const MAX_VECES: u64 = 100_000;
const MAX_ESPERA: u64 = 3600;

/// Qué se ejecuta: un programa del paquete o un comando.
#[derive(Clone, Debug, PartialEq)]
pub enum Ejecutar {
    Programa(String),
    Comando(Vec<String>),
}

/// Un paso de la validación: una petición al programa ya en marcha o un comando con el
/// entorno del paquete, repetido `veces` (la repetición es el precalentamiento).
#[derive(Clone, Debug, PartialEq)]
pub struct Paso {
    pub nombre: String,
    pub accion: Accion,
    /// El código esperado; sin él, cualquier 2xx o la salida 0 del comando.
    pub codigo: Option<u32>,
    pub contiene: Option<String>,
    pub veces: u32,
    /// Por intento.
    pub espera: Duration,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Accion {
    Http { addr: String, metodo: String, ruta: String, cabeceras: Vec<(String, String)>, cuerpo: Option<String> },
    Comando(Vec<String>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hilos {
    N(u32),
    Auto,
}

/// Una capa de ajustes: la de arriba del fichero o la de un perfil. `None` es «no lo
/// dice»; `listo: Some(None)` quita una sonda que venía de antes.
#[derive(Default, Debug)]
pub struct Ajustes {
    pub ejecutar: Option<Ejecutar>,
    pub hilos: Option<Hilos>,
    pub health: Option<String>,
    pub listo: Option<Option<Sonda>>,
    pub env: Vec<(String, String)>,
    /// La lista entera: la de un perfil sustituye a la de antes; `null` la quita.
    pub validar: Option<Vec<Paso>>,
}

impl Ajustes {
    /// `otra` encima de `self`.
    fn encima(&mut self, otra: &Ajustes) {
        if otra.ejecutar.is_some() {
            self.ejecutar.clone_from(&otra.ejecutar);
        }
        self.hilos = otra.hilos.or(self.hilos);
        if otra.health.is_some() {
            self.health.clone_from(&otra.health);
        }
        if let Some(listo) = &otra.listo {
            self.listo = Some(listo.clone());
        }
        if otra.validar.is_some() {
            self.validar.clone_from(&otra.validar);
        }
        for (k, v) in &otra.env {
            match self.env.iter_mut().find(|(c, _)| c == k) {
                Some(par) => par.1.clone_from(v),
                None => self.env.push((k.clone(), v.clone())),
            }
        }
    }
}

pub struct Perfiles {
    pub ruta: PathBuf,
    comunes: Ajustes,
    perfiles: Vec<(String, Ajustes)>,
}

impl Perfiles {
    pub fn leer(ruta: &Path) -> Result<Perfiles, String> {
        let texto =
            std::fs::read_to_string(ruta).map_err(|e| format!("No se pudo leer {}: {e}", ruta.display()))?;
        let (comunes, perfiles) = analizar(&texto).map_err(|(pos, m)| format!("{}:{pos}: {m}", ruta.display()))?;
        Ok(Perfiles { ruta: ruta.to_path_buf(), comunes, perfiles })
    }

    /// Los ajustes de arriba con los perfiles `elegidos` encima, en orden.
    pub fn aplicar(&self, elegidos: &[String]) -> Result<Ajustes, String> {
        let mut total = Ajustes::default();
        total.encima(&self.comunes);
        for nombre in elegidos {
            let Some((_, perfil)) = self.perfiles.iter().find(|(n, _)| n == nombre) else {
                let nombres: Vec<&str> = self.perfiles.iter().map(|(n, _)| n.as_str()).collect();
                return Err(format!(
                    "{} no tiene el perfil «{nombre}»; tiene: {}",
                    self.ruta.display(),
                    if nombres.is_empty() { "ninguno".into() } else { nombres.join(", ") }
                ));
            };
            total.encima(perfil);
        }
        Ok(total)
    }
}

fn analizar(texto: &str) -> R<(Ajustes, Vec<(String, Ajustes)>)> {
    let doc = json::parse(texto)?;
    let arriba = object(&doc, "el fichero de perfiles")?;
    let v = get(arriba, "osir_launch")
        .ok_or_else(|| (doc.pos, format!("falta «osir_launch», la versión del esquema (hoy, {VERSION})")))?;
    let n = uint(v, "osir_launch")?;
    if n != VERSION {
        return Err((v.pos, format!("este osirc solo entiende osir_launch {VERSION}, no {n}")));
    }
    let mut conocidas = vec!["osir_launch", "profiles"];
    conocidas.extend_from_slice(AJUSTES);
    check_keys(arriba, &conocidas, "el fichero de perfiles")?;
    let comunes = ajustes(arriba)?;
    let mut perfiles = Vec::new();
    if let Some(n) = get(arriba, "profiles") {
        for (Key { name, pos }, cuerpo) in object(n, "«profiles»")? {
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c)) {
                return Err((*pos, format!("nombre de perfil «{name}» no válido: usa letras, cifras, «_», «.» o «-»")));
            }
            let campos = object(cuerpo, &format!("el perfil «{name}»"))?;
            check_keys(campos, AJUSTES, &format!("el perfil «{name}»"))?;
            perfiles.push((name.clone(), ajustes(campos)?));
        }
    }
    Ok((comunes, perfiles))
}

fn ajustes(campos: &[(Key, Node)]) -> R<Ajustes> {
    let programa = get(campos, "program").map(|n| string(n, "program")).transpose()?;
    let comando = match get(campos, "command") {
        Some(n) => {
            let partes = array(n, "command")?
                .iter()
                .map(|p| string(p, "command").map(String::from))
                .collect::<R<Vec<_>>>()?;
            if partes.is_empty() || partes[0].is_empty() {
                return Err((n.pos, "«command» necesita al menos el programa".into()));
            }
            Some(partes)
        }
        None => None,
    };
    let ejecutar = match (programa, comando) {
        (Some(_), Some(_)) => {
            let pos = get(campos, "command").map(|n| n.pos).unwrap();
            return Err((pos, "«program» y «command» no se combinan: elige uno".into()));
        }
        (Some(p), None) => Some(Ejecutar::Programa(p.to_string())),
        (None, Some(c)) => Some(Ejecutar::Comando(c)),
        (None, None) => None,
    };
    let hilos = match get(campos, "threads") {
        Some(Node { value: Json::Str(s), .. }) if s == "auto" => Some(Hilos::Auto),
        Some(n @ Node { value: Json::Num(_), .. }) => {
            let h = uint(n, "threads")?;
            if !(1..=MAX_HILOS).contains(&h) {
                return Err((n.pos, format!("«threads» va de 1 a {MAX_HILOS}, o \"auto\"")));
            }
            Some(Hilos::N(h as u32))
        }
        Some(n) => return Err((n.pos, format!("«threads» debe ser un número o \"auto\" y es {}", n.value.kind()))),
        None => None,
    };
    let health = get(campos, "health").map(|n| string(n, "health").map(String::from)).transpose()?;
    let listo = match get(campos, "ready") {
        None => None,
        Some(Node { value: Json::Null, .. }) => Some(None),
        Some(n) => {
            let sonda = object(n, "«ready»")?;
            check_keys(sonda, &["tcp", "http"], "«ready»")?;
            match (get(sonda, "tcp"), get(sonda, "http")) {
                (Some(t), None) => Some(Some(Sonda::Tcp(string(t, "tcp")?.to_string()))),
                (None, Some(h)) => Some(Some(Sonda::http(string(h, "http")?))),
                _ => return Err((n.pos, "«ready» lleva «tcp» o «http», uno de los dos, o es null".into())),
            }
        }
    };
    let mut env = Vec::new();
    if let Some(n) = get(campos, "env") {
        for (Key { name, pos }, valor) in object(n, "«env»")? {
            if name.is_empty() || name.contains(['=', '\0']) {
                return Err((*pos, format!("nombre de variable «{name}» no válido")));
            }
            let v = string(valor, name)?;
            if v.contains('\0') {
                return Err((valor.pos, format!("«{name}» no puede llevar el carácter nulo")));
            }
            env.push((name.clone(), v.to_string()));
        }
    }
    let validar = match get(campos, "validate") {
        None => None,
        Some(Node { value: Json::Null, .. }) => Some(Vec::new()),
        Some(n) => Some(array(n, "«validate»")?.iter().map(paso).collect::<R<Vec<_>>>()?),
    };
    Ok(Ajustes { ejecutar, hilos, health, listo, env, validar })
}

fn paso(n: &Node) -> R<Paso> {
    let campos = object(n, "un paso de «validate»")?;
    check_keys(campos, PASO, "un paso de «validate»")?;
    let texto = |clave: &str| get(campos, clave).map(|v| string(v, clave).map(String::from)).transpose();
    let numero = |clave: &str, min: u64, max: u64| -> R<Option<u64>> {
        let Some(v) = get(campos, clave) else { return Ok(None) };
        let x = uint(v, clave)?;
        if !(min..=max).contains(&x) {
            return Err((v.pos, format!("«{clave}» va de {min} a {max}")));
        }
        Ok(Some(x))
    };
    let (accion, nombre) = match (get(campos, "http"), get(campos, "command")) {
        (Some(h), None) => {
            let valor = string(h, "http")?;
            let (addr, ruta) = valor.split_once('/').unwrap_or((valor, ""));
            if addr.is_empty() {
                return Err((h.pos, "«http» es HOST:PUERTO/RUTA".into()));
            }
            let cuerpo = texto("body")?;
            let metodo = texto("method")?.unwrap_or_else(|| if cuerpo.is_some() { "POST" } else { "GET" }.into());
            if metodo.is_empty() || !metodo.bytes().all(|b| b.is_ascii_uppercase()) {
                let pos = get(campos, "method").map_or(n.pos, |m| m.pos);
                return Err((pos, format!("«method» «{metodo}» no válido: en mayúsculas, como GET o POST")));
            }
            let mut cabeceras = Vec::new();
            if let Some(c) = get(campos, "headers") {
                for (Key { name, pos }, valor) in object(c, "«headers»")? {
                    let v = string(valor, name)?;
                    let token = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
                    if name.is_empty() || !name.bytes().all(token) || v.contains(['\r', '\n']) {
                        return Err((*pos, format!("cabecera «{name}» no válida")));
                    }
                    cabeceras.push((name.clone(), v.to_string()));
                }
            }
            let ruta = format!("/{ruta}");
            let nombre = format!("{metodo} {ruta}");
            (Accion::Http { addr: addr.into(), metodo, ruta, cabeceras, cuerpo }, nombre)
        }
        (None, Some(c)) => {
            for clave in ["method", "headers", "body"] {
                if let Some(v) = get(campos, clave) {
                    return Err((v.pos, format!("«{clave}» solo va con «http»")));
                }
            }
            let partes =
                array(c, "command")?.iter().map(|p| string(p, "command").map(String::from)).collect::<R<Vec<_>>>()?;
            if partes.is_empty() || partes[0].is_empty() {
                return Err((c.pos, "«command» necesita al menos el programa".into()));
            }
            let nombre = partes.join(" ");
            (Accion::Comando(partes), nombre)
        }
        _ => return Err((n.pos, "cada paso lleva «http» o «command», uno de los dos".into())),
    };
    Ok(Paso {
        nombre: texto("name")?.unwrap_or(nombre),
        accion,
        codigo: numero("status", 0, 999)?.map(|c| c as u32),
        contiene: texto("contains")?,
        veces: numero("repeat", 1, MAX_VECES)?.unwrap_or(1) as u32,
        espera: Duration::from_secs(numero("timeout", 1, MAX_ESPERA)?.unwrap_or(30)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EJEMPLO: &str = r#"{
  "osir_launch": 1,
  "program": "servidor",
  "ready": {"tcp": "127.0.0.1:8080"},
  "env": {"PUERTO": "8080", "NIVEL": "info"},
  "profiles": {
    "desarrollo": {"threads": 1, "env": {"PUERTO": "8090"}, "ready": {"tcp": "127.0.0.1:8090"}},
    "produccion": {"threads": "auto", "ready": {"http": "127.0.0.1:8080/salud"}},
    "sin-sonda": {"ready": null, "command": ["sh", "-c", "exit 0"]},
    "valida": {"validate": [
      {"http": "127.0.0.1:8080/suma?n=10", "contains": "55", "repeat": 20},
      {"name": "decidir", "http": "127.0.0.1:8080/decidir", "headers": {"Content-Type": "application/json"}, "body": "{}", "status": 201, "timeout": 5},
      {"command": ["autotest", "--rapido"]}
    ]},
    "sin-validar": {"validate": null}
  }
}"#;

    fn aplicar(elegidos: &[&str]) -> Result<Ajustes, String> {
        let (comunes, perfiles) = analizar(EJEMPLO).unwrap();
        let p = Perfiles { ruta: FICHERO.into(), comunes, perfiles };
        p.aplicar(&elegidos.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    fn tcp(a: &Ajustes) -> Option<&str> {
        match &a.listo {
            Some(Some(Sonda::Tcp(t))) => Some(t),
            _ => None,
        }
    }

    #[test]
    fn los_perfiles_se_aplican_en_orden() {
        let base = aplicar(&[]).unwrap();
        assert_eq!(base.ejecutar, Some(Ejecutar::Programa("servidor".into())));
        assert_eq!((base.hilos, tcp(&base)), (None, Some("127.0.0.1:8080")));
        let des = aplicar(&["desarrollo"]).unwrap();
        assert_eq!((des.hilos, tcp(&des)), (Some(Hilos::N(1)), Some("127.0.0.1:8090")));
        assert_eq!(des.env, [("PUERTO".into(), "8090".into()), ("NIVEL".into(), "info".into())]);
        // El último elegido gana; lo que no dice, se queda.
        let dos = aplicar(&["desarrollo", "produccion"]).unwrap();
        assert_eq!(dos.hilos, Some(Hilos::Auto));
        assert!(matches!(&dos.listo, Some(Some(Sonda::Http { addr, ruta })) if addr == "127.0.0.1:8080" && ruta == "/salud"));
        assert_eq!(dos.env[0].1, "8090");
        let sin = aplicar(&["sin-sonda"]).unwrap();
        assert!(matches!(sin.listo, Some(None)));
        assert_eq!(sin.ejecutar, Some(Ejecutar::Comando(vec!["sh".into(), "-c".into(), "exit 0".into()])));
        let error = aplicar(&["pruebas"]).unwrap_err();
        assert!(error.contains("no tiene el perfil «pruebas»; tiene: desarrollo, produccion, sin-sonda, valida, sin-validar"), "{error}");
    }

    #[test]
    fn pasos_de_validacion() {
        assert_eq!(aplicar(&[]).unwrap().validar, None);
        let pasos = aplicar(&["valida"]).unwrap().validar.unwrap();
        assert_eq!(pasos.len(), 3);
        let http = |a: &Accion| match a {
            Accion::Http { addr, metodo, ruta, cabeceras, cuerpo } => {
                (addr.clone(), metodo.clone(), ruta.clone(), cabeceras.len(), cuerpo.clone())
            }
            Accion::Comando(_) => panic!("{a:?}"),
        };
        assert_eq!(pasos[0].nombre, "GET /suma?n=10");
        assert_eq!(http(&pasos[0].accion), ("127.0.0.1:8080".into(), "GET".into(), "/suma?n=10".into(), 0, None));
        assert_eq!((pasos[0].codigo, pasos[0].contiene.as_deref(), pasos[0].veces), (None, Some("55"), 20));
        assert_eq!(pasos[0].espera, Duration::from_secs(30));
        // Con cuerpo, POST por defecto.
        assert_eq!(pasos[1].nombre, "decidir");
        assert_eq!(http(&pasos[1].accion).1, "POST");
        assert_eq!((pasos[1].codigo, pasos[1].espera), (Some(201), Duration::from_secs(5)));
        assert_eq!(pasos[2].accion, Accion::Comando(vec!["autotest".into(), "--rapido".into()]));
        assert_eq!(pasos[2].nombre, "autotest --rapido");
        // Un perfil después sustituye la lista entera; null la quita.
        assert_eq!(aplicar(&["valida", "sin-validar"]).unwrap().validar, Some(Vec::new()));
        assert_eq!(aplicar(&["valida", "desarrollo"]).unwrap().validar.unwrap().len(), 3);
    }

    #[test]
    fn errores_con_su_posicion() {
        let error = |texto: &str| analizar(texto).err().map(|(pos, m)| format!("{pos}: {m}")).unwrap();
        assert!(error(r#"{"profiles": {}}"#).contains("falta «osir_launch»"));
        assert!(error(r#"{"osir_launch": 2}"#).contains("solo entiende osir_launch 1"));
        assert!(error(r#"{"osir_launch": 1, "hilos": 2}"#).starts_with("1:20: clave desconocida «hilos»"));
        assert!(error(r#"{"osir_launch": 1, "threads": 0}"#).contains("«threads» va de 1 a 64"));
        assert!(error(r#"{"osir_launch": 1, "threads": "todos"}"#).contains("número o \"auto\""));
        assert!(error(r#"{"osir_launch": 1, "program": "a", "command": ["b"]}"#).contains("no se combinan"));
        assert!(error(r#"{"osir_launch": 1, "command": []}"#).contains("al menos el programa"));
        assert!(error(r#"{"osir_launch": 1, "ready": {"tcp": "a:1", "http": "a:1/"}}"#).contains("uno de los dos"));
        assert!(error(r#"{"osir_launch": 1, "env": {"A=B": "1"}}"#).contains("no válido"));
        assert!(error(r#"{"osir_launch": 1, "profiles": {"a b": {}}}"#).contains("nombre de perfil «a b»"));
        let paso = |p: &str| error(&format!(r#"{{"osir_launch": 1, "validate": [{p}]}}"#));
        assert!(paso(r#"{"repeat": 2}"#).contains("«http» o «command»"));
        assert!(paso(r#"{"http": "a:1/", "command": ["b"]}"#).contains("uno de los dos"));
        assert!(paso(r#"{"command": ["b"], "body": "x"}"#).contains("«body» solo va con «http»"));
        assert!(paso(r#"{"http": "a:1/", "repeat": 0}"#).contains("«repeat» va de 1 a 100000"));
        assert!(paso(r#"{"http": "a:1/", "method": "get"}"#).contains("en mayúsculas"));
        assert!(paso(r#"{"http": "a:1/", "headers": {"A B": "1"}}"#).contains("cabecera «A B»"));
        assert!(paso(r#"{"http": "/ruta"}"#).contains("HOST:PUERTO/RUTA"));
        assert!(paso(r#"{"http": "a:1/", "esperar": 1}"#).contains("clave desconocida «esperar» en un paso de «validate»"));
        let anidado = r#"{"osir_launch": 1,
  "profiles": {"p": {"memoria": 1}}}"#;
        assert!(error(anidado).starts_with("2:22: clave desconocida «memoria» en el perfil «p»"), "{}", error(anidado));
    }
}
