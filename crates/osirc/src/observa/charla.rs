//! La carga de un servidor de modelos: varias personas hablando a la vez, como en un chat de verdad.
//! Todas comparten las instrucciones de sistema, cada una empieza con un documento suyo y sigue con
//! mensajes cortos, con la respuesta anterior devuelta en el historial. Es la de
//! `engine/bench/charla.py`, pero con un trabajo fijo: así dos servidores hacen lo mismo.
use super::json::{J, obj};
use super::peticiones::Peticiones;
use super::red::{Respuesta, habla};
use super::servidor::{Lado, Servidor};
use std::fs;
use std::io::{Error, Result};
use std::path::PathBuf;
use std::sync::Barrier;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Los textos que se usan si no se dan otros. Hace falta texto de verdad: con palabras al azar un
/// borrador no acierta nada, y repitiendo una frase lo acierta todo.
const TEXTOS: [&str; 2] = [include_str!("../../../../spec/type-and-effect-rules.md"), include_str!("../../../../spec/numeric-semantics.md")];

const PIDE: [&str; 5] = [
    "Resume lo anterior en unas pocas frases.",
    "Explica con tus palabras la parte más importante.",
    "Escribe una lista con lo que habría que comprobar.",
    "Escribe un programa corto en Python que lo ilustre.",
    "¿Qué dudas te quedan después de leerlo?",
];

/// Una respuesta no debería tardar más, ni con muchos usuarios en un equipo lento.
const PLAZO: Duration = Duration::from_secs(1800);

#[derive(Clone, Debug)]
pub struct Carga {
    pub usuarios: usize,
    /// Mensajes de cada uno.
    pub turnos: usize,
    /// En tokens, más o menos: instrucciones de sistema, documento y cada mensaje de después.
    pub sistema: usize,
    pub documento: usize,
    pub nuevos: usize,
    /// Tokens de cada respuesta, como mucho.
    pub salida: usize,
    pub textos: Vec<PathBuf>,
    pub extra: Vec<(String, J)>,
    /// En vez de hablar, estas peticiones, de `usuarios` en `usuarios`.
    pub peticiones: Option<Peticiones>,
}

impl Default for Carga {
    fn default() -> Self {
        Self { usuarios: 1, turnos: 3, sistema: 100, documento: 400, nuevos: 50, salida: 48, textos: vec![], extra: vec![], peticiones: None }
    }
}

/// En la consola, en JSON y en qué se queda: `users=4,turns=3,…`.
pub const CLAVES: [(&str, &str); 6] = [("users", "usuarios"), ("turns", "turnos"), ("system", "sistema"), ("document", "documento"), ("new", "nuevos"), ("answer", "salida")];

impl Carga {
    pub fn pon(&mut self, clave: &str, v: usize) -> bool {
        let sitio = match clave {
            "usuarios" => &mut self.usuarios,
            "turnos" => &mut self.turnos,
            "sistema" => &mut self.sistema,
            "documento" => &mut self.documento,
            "nuevos" => &mut self.nuevos,
            "salida" => &mut self.salida,
            _ => return false,
        };
        *sitio = v;
        true
    }

    /// `users=4,document=2000`.
    pub fn leer(s: &str) -> Option<Self> {
        let mut c = Self::default();
        for p in s.split(',').filter(|p| !p.is_empty()) {
            let (k, v) = p.split_once('=')?;
            let k = CLAVES.iter().find(|x| x.0 == k)?.1;
            c.pon(k, v.parse().ok()?);
        }
        c.vale().ok().map(|()| c)
    }

    pub fn vale(&self) -> Result<()> {
        if self.usuarios == 0 || self.turnos == 0 || self.salida < 2 || self.usuarios > 256 {
            return Err(Error::other("la carga necesita de 1 a 256 usuarios, al menos un turno y respuestas de 2 tokens o más"));
        }
        Ok(())
    }

    pub fn texto(&self) -> String {
        let plural = |n: usize, uno: &str, varios: &str| if n == 1 { format!("1 {uno}") } else { format!("{n} {varios}") };
        if let Some(p) = &self.peticiones {
            return format!("{} a {}, {}", plural(p.cuerpos.len(), "petición", "peticiones"), p.ruta, if self.usuarios == 1 { "una detrás de otra".into() } else { format!("de {} en {}", self.usuarios, self.usuarios) });
        }
        format!(
            "{} con {} de hasta {} tokens; un documento de unos {} tokens y mensajes de {}",
            plural(self.usuarios, "conversación", "conversaciones a la vez"),
            plural(self.turnos, "respuesta", "respuestas cada una"),
            self.salida,
            self.documento,
            self.nuevos
        )
    }

    pub fn json(&self) -> J {
        if let Some(p) = &self.peticiones {
            return obj! {"ruta": p.ruta.clone(), "peticiones": p.cuerpos.len(), "usuarios": self.usuarios};
        }
        J::Obj(CLAVES.iter().zip([self.usuarios, self.turnos, self.sistema, self.documento, self.nuevos, self.salida]).map(|(k, v)| (k.1.to_string(), v.into())).collect())
    }
}

/// La carga con sus textos ya cortados a la medida del modelo.
pub struct Guion {
    pub carga: Carga,
    corpus: String,
    letras: f64,
    /// Distingue unos documentos de otros: un servidor que lleva rato en marcha puede tenerlos leídos.
    marca: String,
    /// Hay modelos sin plantilla de chat: se les da el texto seguido.
    pub plantilla: bool,
}

/// Un servidor que ya estaba en marcha puede haber leído antes los mismos textos: esto los cambia.
pub fn marca(lados: &[Lado]) -> String {
    let hora = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
    if lados.iter().any(|l| matches!(l, Lado::Marcha(_))) { format!("{:x}.", hora & 0xff_ffff) } else { String::new() }
}

/// Lo que ha hecho un servidor con una ronda.
#[derive(Clone, Debug, Default)]
pub struct Ronda {
    /// Por usuario y turno.
    pub respuestas: Vec<Vec<Respuesta>>,
    pub ms: f64,
}

impl Ronda {
    pub fn todas(&self) -> impl Iterator<Item = &Respuesta> {
        self.respuestas.iter().flatten()
    }
    pub fn tokens(&self) -> f64 {
        self.todas().map(Respuesta::tokens).sum()
    }
}

fn dice(quien: &str, que: String) -> J {
    obj! {"role": quien, "content": que}
}

impl Guion {
    pub fn new(carga: &Carga, marca: String) -> Result<Self> {
        carga.vale()?;
        Self::solo(carga, marca)
    }

    /// Sin comprobar la carga: para solo leer se piden respuestas de un token.
    pub fn solo(carga: &Carga, marca: String) -> Result<Self> {
        let mut corpus = String::new();
        for t in &carga.textos {
            corpus.push_str(&fs::read_to_string(t).map_err(|e| Error::other(format!("{}: {e}", t.display())))?);
            corpus.push('\n');
        }
        if carga.textos.is_empty() {
            corpus = TEXTOS.concat();
        }
        if corpus.trim().is_empty() {
            return Err(Error::other("los textos de la carga están vacíos"));
        }
        Ok(Self { carga: carga.clone(), corpus, letras: 4.0, marca, plantilla: true })
    }

    /// Mide cuántas letras tiene un token de este modelo con dos peticiones de un token.
    pub fn calibra(&mut self, s: &Servidor) -> Result<()> {
        if self.carga.peticiones.is_some() {
            return Ok(());
        }
        let habla = |que: String, plantilla: bool| habla(&s.url, &s.modelo, &[dice("user", que)], plantilla, 1, &self.carga.extra, PLAZO).map(|r| r.entrada);
        if let Err(e) = habla("a".into(), true) {
            habla("a".into(), false).map_err(|_| e)?;
            self.plantilla = false;
        }
        let n = |que| habla(que, self.plantilla);
        let trozo = self.trozo(0, 2000);
        let (letras, con, sin) = (trozo.len(), n(trozo)?, n("a".into())?);
        // Quien no dice lo que ha leído se queda con cuatro letras por token.
        if con > sin {
            self.letras = letras as f64 / (con - sin) as f64;
        }
        Ok(())
    }

    /// Con la medida que ya se tomó en otro.
    pub fn mide_como(&mut self, otro: &Self) {
        (self.letras, self.plantilla) = (otro.letras, otro.plantilla);
    }

    /// `largo` bytes del texto desde `de`, dando la vuelta si se acaba y sin partir letras.
    fn trozo(&self, de: usize, largo: usize) -> String {
        let t = &self.corpus;
        let borde = |mut i: usize| {
            while !t.is_char_boundary(i) {
                i += 1;
            }
            i
        };
        let (mut a, mut s) = (borde(de % t.len()), String::with_capacity(largo + 8));
        while s.len() < largo {
            let b = borde((a + largo - s.len()).min(t.len()));
            s.push_str(&t[a..b]);
            a = 0;
        }
        s
    }

    fn mide(&self, tokens: usize) -> usize {
        (tokens as f64 * self.letras) as usize
    }

    /// Lo primero que dice un usuario en una ronda. Con los mismos números, siempre es igual.
    fn abre(&self, ronda: usize, usuario: usize) -> Vec<J> {
        let mut v = vec![];
        if self.carga.sistema > 0 {
            v.push(dice("system", format!("Eres un ayudante que contesta con precisión.\n{}", self.trozo(0, self.mide(self.carga.sistema)))));
        }
        // Un número primo reparte los documentos por todo el texto.
        let de = (ronda * 131 + usuario) * 7919;
        v.push(dice("user", format!("[{}{ronda}.{usuario}]\n{}\n\n{}", self.marca, self.trozo(de, self.mide(self.carga.documento)), PIDE[(ronda + usuario) % PIDE.len()])));
        v
    }

    fn sigue(&self, ronda: usize, usuario: usize, turno: usize) -> J {
        let de = (ronda * 131 + usuario) * 7919 + turno * 104_729;
        dice("user", format!("{}\n\n{}", self.trozo(de, self.mide(self.carga.nuevos)), PIDE[(ronda + usuario + turno) % PIDE.len()]))
    }

    /// Todos los usuarios a la vez, cada uno esperando a su respuesta para seguir.
    pub fn ronda(&self, s: &Servidor, ronda: usize) -> Result<Ronda> {
        let c = &self.carga;
        if let Some(p) = &c.peticiones {
            return p.ronda(s, c.usuarios, PLAZO);
        }
        let (salen, inicio) = (Barrier::new(c.usuarios), Instant::now());
        let respuestas = std::thread::scope(|h| {
            let hilos: Vec<_> = (0..c.usuarios)
                .map(|u| {
                    let salen = &salen;
                    h.spawn(move || -> Result<Vec<Respuesta>> {
                        let (mut mensajes, mut v) = (self.abre(ronda, u), vec![]);
                        salen.wait();
                        for t in 0..c.turnos {
                            // La primera, de otra longitud cada uno, para que no lean y escriban todos a la vez.
                            let tokens = if t == 0 { (c.salida * (u + 1) / c.usuarios).max(8.min(c.salida)) } else { c.salida };
                            let r = habla(&s.url, &s.modelo, &mensajes, self.plantilla, tokens, &c.extra, PLAZO)?;
                            if r.llegadas.is_empty() {
                                return Err(Error::other("una respuesta ha llegado vacía"));
                            }
                            let mut dicho = vec![("role".to_string(), J::from("assistant")), ("content".into(), r.dice.clone().into())];
                            if !r.piensa.is_empty() {
                                dicho.push(("reasoning_content".into(), r.piensa.clone().into()));
                            }
                            mensajes.extend([J::Obj(dicho), self.sigue(ronda, u, t + 1)]);
                            v.push(r);
                        }
                        Ok(v)
                    })
                })
                .collect();
            hilos.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error::other("falla un usuario de la carga")))).collect::<Result<Vec<_>>>()
        });
        let respuestas = respuestas.map_err(|e| Error::other(format!("{e}{}", if s.acabado() { format!("; el servidor se ha terminado{}", s.ultimo()) } else { String::new() })))?;
        Ok(Ronda { respuestas, ms: inicio.elapsed().as_secs_f64() * 1e3 })
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_guion_es_el_mismo_para_los_dos_y_distinto_en_cada_ronda() {
        let c = Carga::leer("users=2,document=50,new=10").unwrap();
        let (a, b) = (Guion::new(&c, String::new()).unwrap(), Guion::new(&c, String::new()).unwrap());
        assert_eq!(a.abre(1, 0), b.abre(1, 0));
        assert_eq!(a.sigue(1, 0, 1), b.sigue(1, 0, 1));
        let usuario = |r, u| a.abre(r, u)[1].to_string();
        assert!(usuario(1, 0) != usuario(1, 1) && usuario(1, 0) != usuario(2, 0));
        // Las instrucciones sí son las mismas para todos.
        assert_eq!(a.abre(1, 0)[0], a.abre(2, 1)[0]);
        assert_eq!((c.usuarios, c.documento, c.nuevos, c.salida), (2, 50, 10, 48));
        for mal in ["users=0", "nada=3", "users", "users=x", "answer=1"] {
            assert!(Carga::leer(mal).is_none(), "{mal}");
        }
    }

    #[test]
    fn el_texto_da_la_vuelta_sin_partir_letras() {
        let mut g = Guion::new(&Carga::default(), String::new()).unwrap();
        g.corpus = "añil".into();
        assert_eq!(g.trozo(0, 12), "añilañilañ");
        assert_eq!(g.trozo(2, 3), "il".to_string() + "a");
    }
}
