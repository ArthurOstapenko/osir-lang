//! La carga de un servidor que no es de chat: unas peticiones dadas a una ruta suya. En cada ronda
//! van todas, las mismas y en el mismo orden, y las respuestas se comparan campo a campo.
use super::charla::Ronda;
use super::json::J;
use super::red::{Respuesta, motivo, pide};
use super::servidor::Servidor;
use std::collections::BTreeMap;
use std::io::{Error, Result};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Peticiones {
    pub ruta: String,
    pub cuerpos: Vec<J>,
}

impl Peticiones {
    pub fn new(ruta: &str, cuerpos: Vec<J>) -> Result<Self> {
        if !ruta.starts_with('/') || ruta.contains(char::is_whitespace) {
            return Err(Error::other(format!("la ruta empieza por /, como /v1/embeddings: {ruta}")));
        }
        if cuerpos.is_empty() {
            return Err(Error::other(format!("faltan las peticiones a {ruta}")));
        }
        Ok(Self { ruta: ruta.into(), cuerpos })
    }

    /// Un JSON por línea, o una lista de ellos.
    pub fn de_fichero(f: &Path) -> Result<Vec<J>> {
        let mal = |e: String| Error::other(format!("{}: {e}", f.display()));
        let t = std::fs::read_to_string(f).map_err(|e| mal(e.to_string()))?;
        match J::leer(&t) {
            Ok(J::Lista(v)) => Ok(v),
            Ok(j) => Ok(vec![j]),
            Err(_) => t.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).map(|(i, l)| J::leer(l).map_err(|e| mal(format!("la línea {} no es JSON: {e}", i + 1)))).collect(),
        }
    }

    /// Todas, de tantas en tantas: al acabar una sale la siguiente.
    pub fn ronda(&self, s: &Servidor, a_la_vez: usize, plazo: Duration) -> Result<Ronda> {
        let (sigue, falla, inicio) = (AtomicUsize::new(0), AtomicBool::new(false), Instant::now());
        let hechas = Mutex::new(Vec::<std::result::Result<(usize, Respuesta), String>>::new());
        std::thread::scope(|h| {
            for _ in 0..a_la_vez.min(self.cuerpos.len()) {
                h.spawn(|| {
                    while let i = sigue.fetch_add(1, Ordering::Relaxed)
                        && let Some(c) = self.cuerpos.get(i)
                        && !falla.load(Ordering::Relaxed)
                    {
                        let envio = Instant::now();
                        let r = match pide(&s.url, &self.ruta, Some(c), plazo) {
                            Ok((200..=299, dice)) => Ok(Respuesta { dice, llegadas: vec![(envio.elapsed().as_secs_f64(), 1.0)], ..Default::default() }),
                            Ok((estado, t)) => Err(motivo(estado, &t)),
                            Err(e) => Err(e.to_string()),
                        };
                        falla.fetch_or(r.is_err(), Ordering::Relaxed);
                        hechas.lock().unwrap().push(r.map(|r| (i, r)).map_err(|e| format!("a la petición {} a {}, {e}{}", i + 1, self.ruta, if s.acabado() { format!("; se ha terminado{}", s.ultimo()) } else { String::new() })));
                    }
                });
            }
        });
        let ms = inicio.elapsed().as_secs_f64() * 1e3;
        let mut v = hechas.into_inner().unwrap().into_iter().collect::<std::result::Result<Vec<_>, _>>().map_err(Error::other)?;
        v.sort_by_key(|x| x.0);
        Ok(Ronda { respuestas: vec![v.into_iter().map(|x| x.1).collect()], ms })
    }
}

/// Los valores de una respuesta y dónde están: `salidas[3].nota`. Si no es JSON, toda ella.
fn valores(t: &str) -> BTreeMap<String, J> {
    fn baja(j: J, donde: String, v: &mut BTreeMap<String, J>) {
        match j {
            J::Obj(m) if !m.is_empty() => m.into_iter().for_each(|(k, x)| baja(x, if donde.is_empty() { k } else { format!("{donde}.{k}") }, v)),
            J::Lista(l) if !l.is_empty() => l.into_iter().enumerate().for_each(|(i, x)| baja(x, format!("{donde}[{i}]"), v)),
            j => {
                v.insert(donde, j);
            }
        }
    }
    let mut v = BTreeMap::new();
    baja(J::leer(t).unwrap_or_else(|_| t.into()), String::new(), &mut v);
    v
}

/// El mismo campo de cada elemento de una lista cuenta como uno: `salidas[].nota`.
fn campo(donde: &str) -> String {
    let mut s = String::new();
    for (i, p) in donde.split('[').enumerate() {
        match p.split_once(']') {
            Some((_, resto)) if i > 0 => s.extend(["[]", resto]),
            _ => s.push_str(p),
        }
    }
    if s.is_empty() { "la respuesta entera".into() } else { s }
}

/// Lo que cambia en un campo.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cambia {
    pub peticiones: Vec<usize>,
    /// Entre números, la mayor diferencia. Sin nada, no son números.
    pub hasta: Option<f64>,
    /// La primera: petición, sitio y los dos valores.
    pub primera: Option<(usize, String, [String; 2])>,
}

/// En qué campos no son iguales las respuestas de dos rondas, y en cuáles.
pub fn cambian<'a>(rondas: impl Iterator<Item = (&'a Ronda, &'a Ronda)>) -> BTreeMap<String, Cambia> {
    let mut m = BTreeMap::<String, Cambia>::new();
    for (a, b) in rondas {
        for (i, (x, y)) in a.todas().zip(b.todas()).enumerate().filter(|(_, (x, y))| x.dice != y.dice) {
            let (x, mut y) = (valores(&x.dice), valores(&y.dice));
            let dice = |j: Option<&J>| j.map_or("no está".into(), |j| j.to_string().chars().take(80).collect());
            let mut pon = |donde: &str, x: Option<&J>, y: Option<&J>| {
                let c = m.entry(campo(donde)).or_default();
                let lejos = if let (Some(J::Num(x)), Some(J::Num(y))) = (x, y) { Some((x - y).abs()) } else { None };
                c.hasta = if c.primera.is_none() { lejos } else { c.hasta.zip(lejos).map(|(a, b)| a.max(b)) };
                c.primera.get_or_insert_with(|| (i, donde.to_string(), [dice(x), dice(y)]));
                if !c.peticiones.contains(&i) {
                    c.peticiones.push(i);
                }
            };
            for (donde, x) in &x {
                let y = y.remove(donde);
                if y.as_ref() != Some(x) {
                    pon(donde, Some(x), y.as_ref());
                }
            }
            y.iter().for_each(|(donde, y)| pon(donde, None, Some(y)));
        }
    }
    m
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn ronda(v: &[&str]) -> Ronda {
        Ronda { respuestas: vec![v.iter().map(|t| Respuesta { dice: t.to_string(), ..Default::default() }).collect()], ms: 1.0 }
    }

    #[test]
    fn dice_que_campo_cambia_y_cuanto() {
        let a = ronda(&[r#"{"id":1,"s":[{"n":0.5,"t":"si"},{"n":0.25,"t":"no"}]}"#, "hola", r#"{"x":[]}"#]);
        let b = ronda(&[r#"{"id":2,"s":[{"n":0.5,"t":"si"},{"n":0.75,"t":"no"},{"n":1}]}"#, "adiós", r#"{"x":[]}"#]);
        assert_eq!(cambian([(&a, &a)].into_iter()), BTreeMap::new());
        let c = cambian([(&a, &b)].into_iter());
        assert_eq!(c.keys().collect::<Vec<_>>(), ["id", "la respuesta entera", "s[].n"]);
        assert_eq!((c["id"].hasta, &c["id"].peticiones), (Some(1.0), &vec![0]));
        // El que falta no es un número distinto: ya no se puede decir cuánto cambia.
        assert_eq!((c["s[].n"].hasta, c["s[].n"].primera.clone()), (None, Some((0, "s[1].n".into(), ["0.25".into(), "0.75".into()]))));
        assert_eq!(c["la respuesta entera"].peticiones, [1]);
        let b = ronda(&[r#"{"id":1,"s":[{"n":0.4,"t":"si"},{"n":0.5,"t":"no"}]}"#]);
        assert_eq!(cambian([(&a, &b)].into_iter())["s[].n"].hasta, Some(0.25));
    }

    #[test]
    fn la_ruta_y_las_peticiones_se_comprueban() {
        assert!(Peticiones::new("v1/x", vec![J::Nada]).is_err() && Peticiones::new("/v1/x", vec![]).is_err() && Peticiones::new("/v1/x", vec![J::Nada]).is_ok());
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("p");
        let lee = |t: &str| {
            std::fs::write(&f, t).unwrap();
            Peticiones::de_fichero(&f)
        };
        assert_eq!(lee("{\"a\":1}\n\n{\"a\":2}\n").unwrap().len(), 2);
        assert_eq!((lee("[{\"a\":1},{},{}]").unwrap().len(), lee("{\"a\":\n1}").unwrap().len()), (3, 1));
        assert!(lee("{\"a\":1}\nnada\n").unwrap_err().to_string().contains("la línea 2 no es JSON"));
    }
}
