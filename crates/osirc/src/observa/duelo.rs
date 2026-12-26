//! `osirc compare --load`: dos servidores de modelos, o el mismo con otras opciones, con la misma
//! carga. Van por turnos, cada pareja de rondas con los mismos textos, y se mira si contestan lo
//! mismo y si alguno ha acabado calculando en la CPU: entonces la comparación no vale.
use super::charla::{Carga, Guion, Ronda, marca};
use super::comparar::{Informe, MINIMO, intervalo, ms, n};
use super::equipo::{Ajenos, Equipo, aviso_gpu, json_gpu};
use super::json::{J, obj};
use super::peticiones::{Cambia, cambian};
use super::servidor::{Lado, Servidor, entorno};
use super::trazas::{Fuera, Trazas};
use super::vista::bytes;
use crate::optimizar::medir::{go_on, median, p95, stop_on_signals};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::io::{Error, Result};
use std::time::{Duration, Instant};

pub struct Duelo {
    pub lados: [Lado; 2],
    pub carga: Carga,
    pub rondas: usize,
    pub tope: Duration,
    pub espera_gpu: Duration,
    /// Los dos a la vez en memoria o uno detrás de otro. Sin nada, según quepan.
    pub uno_cada_vez: Option<bool>,
}

const QUIEN: [&str; 2] = ["la actual", "la alternativa"];

struct Toma {
    ronda: Ronda,
    trazas: Option<Trazas>,
}

/// Lo que se ha visto de cada uno.
#[derive(Default)]
struct Visto {
    tomas: Vec<Toma>,
    avisos: Vec<Fuera>,
    memoria: u64,
}

/// Clave, nombre, si menos es mejor y su valor en una ronda.
type Medida = (&'static str, &'static str, bool, fn(&Ronda) -> Option<f64>);

fn mitad(v: impl Iterator<Item = f64>) -> Option<f64> {
    let v: Vec<f64> = v.collect();
    (!v.is_empty()).then(|| median(&v))
}

const MEDIDAS: [Medida; 5] = [
    ("ronda_ms", "toda la carga", true, |r| Some(r.ms)),
    ("primer_token_documento_ms", "primer token, documento", true, |r| mitad(r.respuestas.iter().filter_map(|u| u.first()?.primero()))),
    ("primer_token_siguientes_ms", "primer token, siguientes", true, |r| mitad(r.respuestas.iter().flat_map(|u| u.iter().skip(1)).filter_map(|r| r.primero()))),
    ("entre_tokens_ms", "cada token después", true, |r| mitad(r.todas().filter_map(|r| r.cada()))),
    ("salida_tokens_s", "salida, tokens/s", false, |r| Some(r.tokens() / (r.ms / 1e3))),
];

/// De peticiones sueltas: aquí no hay tokens.
const DE_PETICIONES: [Medida; 2] = [MEDIDAS[0], ("peticion_ms", "cada petición", true, |r| mitad(r.todas().filter_map(|r| r.primero())))];

/// De qué se saca el p95: todas las muestras de todas las rondas.
fn muestras(clave: &str, r: &Ronda) -> Vec<f64> {
    match clave {
        "primer_token_documento_ms" => r.respuestas.iter().filter_map(|u| u.first()?.primero()).collect(),
        "primer_token_siguientes_ms" => r.respuestas.iter().flat_map(|u| u.iter().skip(1)).filter_map(|r| r.primero()).collect(),
        // Las pausas entre llegadas, no la media de cada respuesta: es donde se ven los parones.
        "peticion_ms" => r.todas().filter_map(|r| r.primero()).collect(),
        "entre_tokens_ms" => r.todas().flat_map(|r| r.llegadas.windows(2).map(|w| 1e3 * (w[1].0 - w[0].0))).collect(),
        _ => vec![],
    }
}

/// Dónde empiezan a ser distintas dos rondas: usuario, turno y letra. De cada usuario, solo la
/// primera vez: después ya no se les pregunta lo mismo.
fn distintas(a: &Ronda, b: &Ronda) -> Vec<(usize, usize, usize, [String; 2])> {
    let mut v = vec![];
    for (u, (a, b)) in a.respuestas.iter().zip(&b.respuestas).enumerate() {
        for (t, (a, b)) in a.iter().zip(b).enumerate() {
            let junto = |r: &super::red::Respuesta| format!("{}{}", r.piensa, r.dice);
            let (x, y) = (junto(a), junto(b));
            if x == y && a.piensa.len() == b.piensa.len() && a.tokens() == b.tokens() {
                continue;
            }
            let iguales = x.chars().zip(y.chars()).take_while(|(a, b)| a == b).count();
            let cola = |s: &str| s.chars().skip(iguales.saturating_sub(20)).take(60).collect::<String>().replace('\n', "⏎");
            v.push((u, t, iguales, [cola(&x), cola(&y)]));
            break;
        }
    }
    v
}

struct Banco<'a> {
    d: &'a Duelo,
    carpeta: tempfile::TempDir,
    visto: [Visto; 2],
    ajenos: Ajenos,
    espera: Duration,
    descartadas: usize,
    /// Los servidores que se miden. Sin alguno, porque está en otro equipo, no se mira quién más usa esta GPU.
    pids: Option<Vec<u32>>,
}

impl Banco<'_> {
    fn abre(&mut self, k: usize) -> Result<Servidor> {
        let s = Servidor::abrir(&self.d.lados[k], self.carpeta.path(), ["actual", "alternativa"][k], &entorno(false), self.d.carga.peticiones.is_none()).map_err(|e| Error::other(format!("{}: {e}", QUIEN[k])))?;
        self.pids = self.pids.take().zip(s.pid()).map(|(mut v, p)| {
            v.push(p);
            v
        });
        Ok(s)
    }

    /// Una ronda que no cuenta: la primera compila núcleos y llena las cachés.
    fn calienta(&self, k: usize, s: &Servidor, g: &Guion) -> Result<Ronda> {
        g.ronda(s, 0).map_err(|e| Error::other(format!("{}: {e}", QUIEN[k])))
    }

    fn mide(&mut self, k: usize, s: &Servidor, g: &Guion, r: usize) -> Result<()> {
        let filtra = !self.d.espera_gpu.is_zero();
        let pids = self.pids.as_deref();
        if filtra && pids.is_none() {
            return Err(Error::other("para esperar a la GPU hacen falta servidores locales con PID"));
        }
        let propios = pids.unwrap_or_default();
        let mide_otros = || -> Result<Ajenos> {
            let a = Ajenos::empieza();
            if !a.disponible() {
                return Err(Error::other("no se conoce el uso de GPU por proceso en este equipo"));
            }
            Ok(a)
        };
        loop {
            go_on()?;
            if filtra {
                let t = Instant::now();
                let mut a = mide_otros()?;
                let queda = self.d.espera_gpu.saturating_sub(self.espera);
                if queda.is_zero() {
                    return Err(Error::other(format!("se agotó la espera de la GPU, {} rondas descartadas", self.descartadas)));
                }
                std::thread::sleep(queda.min(Duration::from_millis(200)));
                a.mira(propios);
                if !a.disponible() { return Err(Error::other("se perdió la medición de GPU por proceso")); }
                self.espera += t.elapsed();
                if aviso_gpu(&a.acaba()).is_some() {
                    continue;
                }
            }
            let mut durante = filtra.then(mide_otros).transpose()?;
            let inicio = Instant::now();
            let antes = s.marca();
            let ronda = g.ronda(s, r).map_err(|e| Error::other(format!("{}: {e}", QUIEN[k])))?;
            let trazas = s.trazas(antes, s.marca());
            if let Some(a) = &mut durante {
                a.mira(propios);
                if !a.disponible() { return Err(Error::other("se perdió la medición de GPU por proceso")); }
                if aviso_gpu(&a.acaba()).is_some() {
                    self.descartadas += 1;
                    self.espera += inicio.elapsed();
                    continue;
                }
            } else if let Some(p) = pids {
                self.ajenos.mira(p);
            }
            self.visto[k].tomas.push(Toma { ronda, trazas });
            return Ok(());
        }
    }

    fn cierra(&mut self, k: usize, mut s: Servidor) {
        let v = &mut self.visto[k];
        v.memoria = v.memoria.max(s.memoria());
        for a in s.trazas(0, s.marca()).map_or(vec![], |t| t.avisos) {
            if !v.avisos.contains(&a) {
                v.avisos.push(a);
            }
        }
        s.parar();
    }
}

/// Si cabe otro como este sin apretar la memoria del equipo ni la de la tarjeta.
fn cabe(s: &Servidor, libre_antes: u64) -> bool {
    let suya = s.memoria();
    let tarjeta = super::equipo::memoria_gpu().is_none_or(|(usada, total)| usada + usada / 4 < total.saturating_sub(usada));
    tarjeta && (suya == 0 || libre_antes == 0 || suya * 5 / 2 < libre_antes)
}

/// Los dos servidores en marcha a la vez si caben, y si no, uno detrás de otro: actual, alternativa
/// y otra vez la actual, para que lo que cambie el equipo por el camino se lo repartan.
fn medir(b: &mut Banco, g: &mut Guion) -> Result<(bool, Option<bool>)> {
    let d = b.d;
    let libre = Equipo::memoria_disponible();
    let a = b.abre(0)?;
    g.calibra(&a).map_err(|e| Error::other(format!("{}: {e}", QUIEN[0])))?;
    let una = b.calienta(0, &a, g)?;
    let marcha = matches!(d.lados[1], Lado::Marcha(_));
    let juntos = marcha || !d.uno_cada_vez.unwrap_or_else(|| !cabe(&a, libre));
    // Las respuestas distintas se le vuelven a pedir a la actual: puede que ni ella se repita.
    let repite = |b: &Banco, a: &Servidor, hasta: usize| -> Result<Option<bool>> {
        // Las peticiones son las mismas en todas las rondas: ya se ve.
        if d.carga.peticiones.is_some() {
            return Ok(None);
        }
        let par = b.visto[0].tomas.iter().zip(&b.visto[1].tomas).take(hasta).position(|(x, y)| !distintas(&x.ronda, &y.ronda).is_empty());
        let Some(i) = par else { return Ok(None) };
        let otra = g.ronda(a, i + 1).map_err(|e| Error::other(format!("{}: {e}", QUIEN[0])))?;
        Ok(Some(distintas(&b.visto[0].tomas[i].ronda, &otra).is_empty()))
    };
    if juntos {
        let s = [a, b.abre(1)?];
        b.calienta(1, &s[1], g)?;
        let inicio = Instant::now();
        let mut r = 0;
        // Con menos de seis no se concluye nada: por llegar a ellas se puede pasar del tiempo, sin doblarlo.
        while r < d.rondas && (r < 3 || inicio.elapsed().saturating_sub(b.espera) < if r < MINIMO { 2 * d.tope } else { d.tope }) {
            r += 1;
            for k in if r % 2 == 1 { [0, 1] } else { [1, 0] } {
                b.mide(k, &s[k], g, r)?;
            }
        }
        let se_repite = repite(b, &s[0], r)?;
        for (k, s) in s.into_iter().enumerate() {
            b.cierra(k, s);
        }
        return Ok((true, se_repite));
    }
    let caben = |tope: Duration| (tope.as_secs_f64() * 1e3 / (2.0 * una.ms)) as usize;
    let todas = d.rondas.min(caben(d.tope).max(caben(2 * d.tope).min(MINIMO)).max(3));
    let media = todas.div_ceil(2);
    for r in 1..=media {
        b.mide(0, &a, g, r)?;
    }
    b.cierra(0, a);
    let s = b.abre(1)?;
    b.calienta(1, &s, g)?;
    for r in 1..=todas {
        b.mide(1, &s, g, r)?;
    }
    b.cierra(1, s);
    let a = b.abre(0)?;
    b.calienta(0, &a, g)?;
    for r in media + 1..=todas {
        b.mide(0, &a, g, r)?;
    }
    let se_repite = repite(b, &a, todas)?;
    b.cierra(0, a);
    Ok((false, se_repite))
}

/// Qué ha ido a la CPU en uno de los dos, dicho en una frase.
fn en_cpu(v: &Visto) -> Option<String> {
    let t: Vec<&Trazas> = v.tomas.iter().filter_map(|t| t.trazas.as_ref()).collect();
    let (bucles, fallos, lotes) = (t.iter().map(|t| t.en_cpu()).sum::<u64>(), t.iter().map(|t| t.fallan()).sum::<usize>(), t.iter().map(|t| t.lotes.len()).sum::<usize>());
    if bucles == 0 && fallos == 0 && v.avisos.is_empty() {
        return None;
    }
    let mut s = if bucles + fallos as u64 > 0 { format!("{bucles} bucles de {lotes} lotes han ido a la CPU") } else { "algo que iba a la GPU ha ido a la CPU".into() };
    if fallos > 0 {
        let _ = write!(s, " y {fallos} lotes han fallado en la GPU");
    }
    let mut porque: Vec<String> = t.iter().flat_map(|t| t.fuera()).map(|(f, _)| f).chain(v.avisos.iter().cloned()).map(|f| if f.nombre.is_empty() { f.motivo } else { format!("{}: {}", f.nombre, f.motivo) }).collect();
    porque.sort();
    porque.dedup();
    if porque.is_empty() {
        s.push_str(". Con osir_gpu (osirc gpu) se ve de qué función y por qué");
    } else {
        let _ = write!(s, " ({})", porque.join("; "));
    }
    Some(s)
}

/// Si las respuestas a las peticiones son iguales, y si no, en qué.
fn campos_texto(campos: &[(String, Cambia)], solos: &BTreeMap<String, Cambia>, respuestas: usize) -> String {
    let solos: Vec<&str> = solos.keys().map(String::as_str).collect();
    let aparte = if solos.is_empty() { String::new() } else { format!(" Sin contar {}, que a la actual también le cambia de una vez a otra.", solos.join(", ")) };
    if campos.is_empty() {
        return format!("Respuestas: las {respuestas} son iguales, campo a campo.{aparte}");
    }
    let mut l = String::from("Respuestas: NO son iguales.");
    for (k, c) in campos.iter().take(8) {
        let (i, donde, [x, y]) = c.primera.as_ref().expect("algo ha cambiado");
        let _ = write!(l, "\n    {k}: cambia en {} de las peticiones{}. En la {}, {donde}: actual {x}, alternativa {y}", c.peticiones.len(), c.hasta.map_or(String::new(), |h| format!(", como mucho en {h:.2e}")), i + 1);
    }
    if campos.len() > 8 {
        let _ = write!(l, "\n    y otros {} campos", campos.len() - 8);
    }
    if aparte.is_empty() { l } else { format!("{l}\n   {aparte}") }
}

fn campo_json(k: &str, c: &Cambia) -> J {
    let (i, donde, [x, y]) = c.primera.clone().expect("algo ha cambiado");
    obj! {"campo": k, "peticiones": c.peticiones.iter().map(|i| i + 1).collect::<Vec<_>>(), "hasta": c.hasta, "primera": obj! {"peticion": i + 1, "donde": donde, "actual": x, "alternativa": y}}
}

pub fn enfrentar(d: &Duelo) -> Result<Informe> {
    stop_on_signals();
    let equipo = Equipo::mirar(None, super::OCUPACION);
    let marca = marca(&d.lados);
    let mut g = Guion::new(&d.carga, marca)?;
    let mut b = Banco { d, carpeta: tempfile::tempdir()?, visto: Default::default(), ajenos: Ajenos::empieza(), espera: Duration::ZERO, descartadas: 0, pids: Some(vec![]) };
    let (juntos, se_repite) = medir(&mut b, &mut g)?;
    let usan = b.pids.as_ref().map_or(vec![], |_| b.ajenos.acaba());
    let v = &b.visto;
    let rondas = v[0].tomas.len();
    let de = |k: usize| v[k].tomas.iter().map(|t| &t.ronda);
    let parejas = || de(0).zip(de(1));

    // Lo primero, si vale.
    let malos: Vec<(usize, String)> = (0..2).filter_map(|k| en_cpu(&v[k]).map(|m| (k, m))).collect();
    let respuestas: usize = de(0).map(|r| r.todas().count()).sum();
    let sueltas = d.carga.peticiones.is_some();
    // Lo que ni la actual repite, como una hora o un identificador, no es una diferencia.
    let primera = &v[0].tomas[0].ronda;
    let solos = if sueltas { cambian(de(0).skip(1).map(|r| (primera, r))) } else { Default::default() };
    let campos: Vec<(String, Cambia)> = if sueltas { cambian(de(1).map(|r| (primera, r))).into_iter().filter(|c| !solos.contains_key(&c.0)).collect() } else { vec![] };
    let otras: Vec<_> = parejas().filter(|_| !sueltas).enumerate().flat_map(|(i, (a, b))| distintas(a, b).into_iter().map(move |x| (i + 1, x))).collect();
    let mismos_tokens = parejas().all(|(a, b)| a.tokens() == b.tokens());

    let mut filas = vec![];
    for (clave, nombre, menos, f) in if sueltas { &DE_PETICIONES[..] } else { &MEDIDAS } {
        // Con otros textos no es el mismo trabajo: lo que tarda todo no dice nada.
        if *clave == "ronda_ms" && !mismos_tokens {
            continue;
        }
        let pares: Vec<(f64, f64)> = parejas().filter_map(|(a, b)| Some((f(a)?, f(b)?))).filter(|(a, b)| *a > 0.0 && *b > 0.0).collect();
        if pares.is_empty() {
            continue;
        }
        let veces: Vec<f64> = pares.iter().map(|(a, b)| b / a).collect();
        let (m, entre) = (median(&veces), intervalo(&veces).filter(|_| veces.len() >= MINIMO));
        let cambia = entre.map_or(0, |(d, a)| if a < 1.0 && m < 0.99 { -1 } else if d > 1.0 && m > 1.01 { 1 } else { 0 });
        let mejor = if *menos { -cambia } else { cambia };
        let cola = |k: usize| {
            let v: Vec<f64> = de(k).flat_map(|r| muestras(clave, r)).collect();
            (!v.is_empty()).then(|| p95(&v))
        };
        filas.push((*clave, *nombre, *menos, median(&pares.iter().map(|p| p.0).collect::<Vec<_>>()), median(&pares.iter().map(|p| p.1).collect::<Vec<_>>()), m, entre, mejor, [cola(0), cola(1)]));
    }
    let principal = filas.iter().find(|f| f.0 == if mismos_tokens { "ronda_ms" } else { "salida_tokens_s" }).ok_or_else(|| Error::other("no se ha podido medir nada"))?;
    let veredicto = if !malos.is_empty() { "no_vale" } else if rondas < MINIMO { "pocas_rondas" } else { ["mas_lenta", "no_se_distinguen", "mas_rapida"][(principal.7 + 1) as usize] };

    let mut s = String::new();
    for (k, m) in &malos {
        let _ = writeln!(s, "NO VALE: en {}, {m}. Lo que se mide así no es la GPU.", QUIEN[*k]);
    }
    let que = if mismos_tokens { format!("la misma carga pasa de {} a {}", ms(principal.3), ms(principal.4)) } else { format!("la salida pasa de {} a {} tokens/s", n(principal.3, 1), n(principal.4, 1)) };
    let _ = writeln!(s, "{}", match veredicto {
        "mas_rapida" => format!("La alternativa es más rápida: {que} ({}× de velocidad).", n(if principal.2 { 1.0 / principal.5 } else { principal.5 }, 2)),
        "mas_lenta" => format!("La alternativa es más lenta: {que}."),
        "no_vale" => format!("Así, {que}."),
        "pocas_rondas" => format!("Solo ha dado tiempo a {rondas} rondas, y hacen falta {MINIMO} para concluir. De momento, {que}. Sube el tiempo o baja la carga."),
        _ => format!("No se distinguen: {que}, dentro de lo que cambian solos."),
    });
    if !d.espera_gpu.is_zero() {
        let _ = writeln!(s, "  Espera de GPU y rondas descartadas: {:.2} s, {} descartadas.", b.espera.as_secs_f64(), b.descartadas);
    }
    let _ = writeln!(s, "  Actual:      {}\n  Alternativa: {}", d.lados[0].texto(), d.lados[1].texto());
    let _ = writeln!(s, "\n  {:<28}{:>12}{:>14}{:>11}   con un 95 %", "", "actual", "alternativa", "cambio");
    let mut medidas = vec![];
    for (clave, nombre, _, a, b, m, entre, mejor, cola) in &filas {
        let da = |x: f64| if clave.ends_with("_ms") { ms(x) } else { n(x, 1) };
        let porciento = |x: f64| format!("{:+.1} %", 100.0 * (x - 1.0)).replace('.', ",");
        let rango = entre.map_or(String::new(), |(d, a)| format!("{} a {}{}", porciento(d), porciento(a), ["  peor", "", "  mejor"][(mejor + 1) as usize]));
        let _ = writeln!(s, "  {nombre:<28}{:>12}{:>14}{:>11}   {rango}", da(*a), da(*b), porciento(*m));
        if let [Some(x), Some(y)] = cola {
            let _ = writeln!(s, "  {:<28}{:>12}{:>14}{:>11}", if *clave == "entre_tokens_ms" { "  p95 de las pausas" } else { "  p95" }, da(*x), da(*y), porciento(y / x));
        }
        medidas.push((clave.to_string(), obj! {
            "actual": *a, "alternativa": *b, "veces": *m, "entre": entre.map(|(d, a)| vec![d, a]), "p95_actual": cola[0], "p95_alternativa": cola[1],
            "resultado": if rondas < MINIMO { J::Nada } else { ["peor", "igual", "mejor"][(mejor + 1) as usize].into() },
        }));
    }
    let _ = writeln!(s);
    let textos = if sueltas {
        campos_texto(&campos, &solos, respuestas)
    } else if otras.is_empty() {
        format!("Textos: las {respuestas} respuestas son iguales, letra a letra.")
    } else {
        let (r, (u, t, letra, [x, y])) = &otras[0];
        let mut l = format!("Textos: NO son iguales. {} de {} conversaciones cambian; la primera, en la ronda {r}, usuario {}, respuesta {}, desde la letra {letra}:\n    actual      «{x}»\n    alternativa «{y}»", otras.len(), rondas * d.carga.usuarios, u + 1, t + 1);
        if se_repite == Some(false) {
            l.push_str("\n    Pero la actual tampoco contesta siempre lo mismo a lo mismo.");
        }
        l
    };
    let _ = writeln!(s, "  {textos}");
    let entrada = |k: usize| {
        let (leidos, guardados) = de(k).flat_map(|r| r.respuestas.iter().flatten()).fold((0, None), |(e, g), r| (e + r.entrada, r.guardados.map(|x| x + g.unwrap_or(0)).or(g)));
        (leidos / rondas as u64, guardados.map(|g: u64| g / rondas as u64))
    };
    let (leidos, guardados) = entrada(0);
    let detalle = if sueltas {
        ", las mismas peticiones en todas: si el servidor guarda lo que ya contestó, esto mide lo que tarda en devolverlo".to_string()
    } else {
        format!(", con textos distintos en cada una; en cada ronda, {leidos} tokens de entrada{} y {} de salida", guardados.map_or(String::new(), |g| format!(" ({g} ya leídos)")), n(median(&de(0).map(|r| r.tokens()).collect::<Vec<_>>()), 0))
    };
    let _ = writeln!(s, "  Carga: {}. {rondas} rondas por turnos y una de calentamiento{detalle}.", d.carga.texto());
    let _ = writeln!(s, "  {}", if juntos { "Los dos estaban en marcha a la vez, y calculaba uno cada vez." } else { "No cabían los dos a la vez: actual, alternativa y otra vez actual." });
    let mut gpu = vec![];
    for (k, v) in v.iter().enumerate() {
        let t: Vec<&Trazas> = v.tomas.iter().filter_map(|t| t.trazas.as_ref()).collect();
        let (lotes, nucleos) = (t.iter().map(|t| t.lotes.len()).sum::<usize>(), t.iter().map(|t| t.nucleos()).sum::<u64>());
        let dice = if matches!(d.lados[k], Lado::Marcha(_)) {
            "ya estaba en marcha: no se sabe si algo ha ido a la CPU".to_string()
        } else if lotes == 0 {
            "no ha dicho nada de la GPU: o ha calculado en la CPU, o no es un programa de OSIR".into()
        } else {
            format!("{lotes} lotes en la GPU, {} bucles en la CPU", t.iter().map(|t| t.en_cpu()).sum::<u64>())
        };
        let _ = writeln!(s, "  {}: {dice}{}.", ["Actual", "Alternativa"][k], if v.memoria > 0 { format!("; {} de memoria", bytes(v.memoria as f64)) } else { String::new() });
        gpu.push(obj! {"lotes": lotes, "nucleos": nucleos, "bucles_en_cpu": t.iter().map(|t| t.en_cpu()).sum::<u64>(), "lotes_fallidos": t.iter().map(|t| t.fallan()).sum::<usize>(), "memoria_bytes": v.memoria, "a_la_cpu": en_cpu(v)});
    }
    // Lo que usan la GPU se ha mirado durante toda la prueba, no solo al empezar.
    let avisos: Vec<String> = Equipo { usan_gpu: vec![], ..equipo }.avisos().into_iter().chain(aviso_gpu(&usan)).collect();
    for a in &avisos {
        let _ = writeln!(s, "  {a}");
    }
    let json = obj! {
        "veredicto": veredicto, "vale": malos.is_empty(), "textos_iguales": otras.is_empty() && campos.is_empty(), "conversaciones_distintas": otras.len(), "la_actual_se_repite": se_repite,
        "campos_distintos": J::Lista(campos.iter().map(|(k, c)| campo_json(k, c)).collect()), "campos_que_cambian_solos": solos.into_keys().collect::<Vec<_>>(),
        "rondas": rondas, "descartadas_gpu": b.descartadas, "espera_gpu_s": b.espera.as_secs_f64(), "a_la_vez": juntos, "carga": d.carga.json(), "medidas": J::Obj(medidas), "actual": gpu[0].clone(), "alternativa": gpu[1].clone(), "avisos": avisos, "otros_en_la_gpu": json_gpu(&usan),
        "distintas": J::Lista(otras.iter().take(10).map(|(r, (u, t, l, [x, y]))| obj! {"ronda": *r, "usuario": u + 1, "respuesta": t + 1, "letra": *l, "actual": x.clone(), "alternativa": y.clone()}).collect()),
    };
    Ok(Informe::new(s, json, malos.is_empty()))
}
