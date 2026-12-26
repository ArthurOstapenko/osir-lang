//! `osirc gpu`: qué hace la GPU mientras un programa trabaja. El tiempo de cada núcleo, separado por
//! lo que el programa está haciendo; qué ha acabado en la CPU, de qué función y por qué; y qué frena
//! a la GPU.
//!
//! De un servidor de modelos se miran dos ratos, uno solo leyendo y otro solo escribiendo, y luego
//! otra vez los dos con el tiempo de cada núcleo. Las fases salen de comparar qué funciones ejecuta
//! cada lote y con cuántas filas, sin mirar cómo se llaman.
use super::charla::{Carga, Guion, marca};
use super::comparar::{Informe, ms, n};
use super::equipo::{Equipo, aviso_gpu, parte_gpu};
use super::freno::{Limites, Vigia};
use super::json::{J, obj};
use super::servidor::{Lado, Servidor, entorno};
use super::sesion::Orden;
use super::trazas::{Fuera, Lote, Trazas};
use crate::optimizar::medir::{Grupo, exited, go_on, median, reap, stop_on_signals};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs::{self, File};
use std::io::{Error, Result};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct Pedido {
    pub que: Lado,
    /// Nada: es un programa que acaba solo.
    pub carga: Option<Carga>,
    /// De dónde sale, para saber de qué función es lo que va a la CPU.
    pub fuente: Option<PathBuf>,
    pub tope: Duration,
}

/// Un rato haciendo una sola cosa.
#[derive(Default)]
struct Rato {
    ms: f64,
    entrada: f64,
    salida: f64,
    trazas: Option<Trazas>,
    limites: Limites,
}

impl Rato {
    fn lotes(&self) -> &[Lote] {
        self.trazas.as_ref().map_or(&[], |t| &t.lotes)
    }
}

/// Lo que hace un lote dentro de un servidor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Fase {
    Lee,
    Comprueba,
    Escribe,
    Propone,
    Aprende,
    Otro(usize),
}

impl Fase {
    fn clave(self) -> String {
        match self {
            Fase::Lee => "leer".into(),
            Fase::Comprueba => "comprobar".into(),
            Fase::Escribe => "escribir".into(),
            Fase::Propone => "proponer".into(),
            Fase::Aprende => "poner_al_dia_el_borrador".into(),
            Fase::Otro(k) => format!("clase_{}", k + 1),
        }
    }
    fn nombre(self) -> String {
        match self {
            Fase::Lee => "Leer las preguntas".into(),
            Fase::Comprueba => "Comprobar lo que propone el borrador".into(),
            Fase::Escribe => "Escribir, de token en token".into(),
            Fase::Propone => "Proponer con el borrador".into(),
            Fase::Aprende => "Poner al día el borrador".into(),
            Fase::Otro(k) => format!("Lotes de clase {}", k + 1),
        }
    }
}

/// Cuánto se parecen las funciones de dos lotes, de 0 a 1.
fn parecido(a: &BTreeSet<&str>, b: &BTreeSet<&str>) -> f64 {
    a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
}

/// Los lotes que ejecutan casi las mismas funciones. Un modelo que cambia de camino con el contexto
/// añade o quita alguna, y sigue siendo el mismo.
fn familias(lotes: &[&Lote]) -> Vec<usize> {
    let mut v: Vec<BTreeSet<&str>> = vec![];
    lotes.iter().map(|l| {
        let suyas: BTreeSet<&str> = l.nucleos.iter().map(|n| n.nombre.as_str()).collect();
        let mejor = v.iter().enumerate().map(|(k, f)| (parecido(f, &suyas), k)).max_by(|a, b| a.0.total_cmp(&b.0));
        match mejor {
            Some((p, k)) if p >= 0.5 => k,
            _ => {
                v.push(suyas);
                v.len() - 1
            }
        }
    }).collect()
}

/// Cuántas veces más filas lleva cada lote que el menor de los suyos: la mitad de sus funciones, más.
fn tallas(lotes: &[&Lote]) -> Vec<f64> {
    let filas = |l: &Lote| -> BTreeMap<String, u64> {
        let mut m = BTreeMap::new();
        for n in &l.nucleos {
            let x = m.entry(n.nombre.clone()).or_insert(0);
            *x = n.filas.max(*x);
        }
        m
    };
    let todas: Vec<_> = lotes.iter().map(|l| filas(l)).collect();
    let mut menor: BTreeMap<&str, u64> = BTreeMap::new();
    for (k, v) in todas.iter().flatten() {
        let x = menor.entry(k).or_insert(*v);
        *x = (*x).min(*v);
    }
    todas.iter().map(|m| if m.is_empty() { 1.0 } else { median(&m.iter().map(|(k, v)| *v as f64 / menor[k.as_str()].max(1) as f64).collect::<Vec<_>>()) }).collect()
}

/// La fase de cada lote de un servidor. `lee` y `escribe` son sus lotes en cada rato.
fn fases(lee: &[Lote], escribe: &[Lote], borrador: bool) -> [Vec<Fase>; 2] {
    let todos: Vec<&Lote> = lee.iter().chain(escribe).collect();
    let (de, en) = (familias(&todos), |i: usize| usize::from(i >= lee.len()));
    // Lo que da trabajo en un rato. Con núcleos muy cortos el reloj es ruido: cuentan los lanzamientos.
    let mayor = |rato: usize, vale: &dyn Fn(usize) -> bool| {
        let mut trabajo = BTreeMap::new();
        for (i, l) in todos.iter().enumerate().filter(|(i, _)| en(*i) == rato && vale(de[*i])) {
            *trabajo.entry(de[i]).or_insert(0.0) += l.ms + 1e-3 * l.nucleos.iter().map(|n| n.veces).sum::<f64>();
        }
        trabajo.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0)
    };
    // Quien lee puede tener su propio camino. Al escribir, el del modelo está en cada vuelta: lo que
    // sale de vez en cuando es alguien leyendo su pregunta.
    let (al_leer, mut veces) = (de[..lee.len()].iter().copied().collect::<BTreeSet<_>>(), BTreeMap::new());
    de[lee.len()..].iter().for_each(|f| *veces.entry(*f).or_insert(0) += 1);
    let mas = veces.values().copied().max().unwrap_or(0);
    let (leyendo, escribiendo) = (mayor(0, &|_| true), mayor(1, &|f| 4 * veces[&f] >= mas));
    let suyos: Vec<usize> = (0..todos.len()).filter(|i| Some(de[*i]) == escribiendo).collect();
    let talla: BTreeMap<usize, f64> = suyos.iter().copied().zip(tallas(&suyos.iter().map(|i| todos[*i]).collect::<Vec<_>>())).collect();
    let cortos: Vec<f64> = suyos.iter().filter(|i| en(**i) == 1).map(|i| talla[i]).collect();
    let corto = if cortos.is_empty() { 1.0 } else { median(&cortos) };
    let mut v = [vec![], vec![]];
    for i in 0..todos.len() {
        let f = Some(de[i]);
        v[en(i)].push(if f == escribiendo && en(i) == 1 && talla[&i] <= 3.0 * corto {
            if borrador { Fase::Comprueba } else { Fase::Escribe }
        } else if f == escribiendo || f == leyendo {
            Fase::Lee
        } else if !borrador {
            Fase::Otro(de[i])
        } else if al_leer.contains(&de[i]) {
            // Al leer no se propone nada, pero el borrador también tiene que leerlo.
            Fase::Aprende
        } else {
            Fase::Propone
        });
    }
    v
}

/// Las de un programa cualquiera: por sus funciones y, si cambian mucho, por sus filas.
fn clases(lotes: &[Lote]) -> Vec<Fase> {
    let todos: Vec<&Lote> = lotes.iter().collect();
    let de = familias(&todos);
    let mut talla = vec![0.0; todos.len()];
    for f in de.iter().collect::<BTreeSet<_>>() {
        let suyos: Vec<usize> = (0..todos.len()).filter(|i| de[*i] == *f).collect();
        for (i, t) in suyos.iter().zip(tallas(&suyos.iter().map(|i| todos[*i]).collect::<Vec<_>>())) {
            // De cuatro en cuatro veces más.
            talla[*i] = (t.log2() / 2.0).floor();
        }
    }
    let mut vistas: Vec<(usize, u64)> = vec![];
    (0..todos.len()).map(|i| {
        let c = (de[i], talla[i] as u64);
        let k = vistas.iter().position(|x| *x == c).unwrap_or_else(|| {
            vistas.push(c);
            vistas.len() - 1
        });
        Fase::Otro(k)
    }).collect()
}

/// Lo de una función dentro de una fase, en un lote.
struct Fila {
    nombre: String,
    filas: (u64, u64),
    veces: f64,
    ms: f64,
}

/// La mitad de los lotes de la fase tarda menos y la mitad más: un parón del equipo no cuenta.
fn tabla(lotes: &[&Lote]) -> Vec<Fila> {
    let nombres: BTreeSet<&str> = lotes.iter().flat_map(|l| l.nucleos.iter().map(|n| n.nombre.as_str())).collect();
    let mut v: Vec<Fila> = nombres.into_iter().map(|q| {
        let de = |f: &dyn Fn(&super::trazas::Nucleo) -> f64| median(&lotes.iter().map(|l| l.nucleos.iter().filter(|n| n.nombre == q).map(f).sum::<f64>()).collect::<Vec<_>>());
        let filas: Vec<u64> = lotes.iter().flat_map(|l| l.nucleos.iter().filter(|n| n.nombre == q).map(|n| n.filas)).collect();
        Fila { nombre: q.into(), filas: (filas.iter().copied().min().unwrap_or(0), filas.iter().copied().max().unwrap_or(0)), veces: de(&|n| n.veces), ms: de(&|n| n.ms) }
    }).collect();
    v.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    v
}

fn rato(s: &Servidor, g: &Guion, desde: usize, tope: Duration) -> Result<(Rato, usize)> {
    let (antes, inicio, vigia) = (s.marca(), Instant::now(), Vigia::empieza());
    let (mut r, mut v) = (desde, Rato::default());
    while r == desde || inicio.elapsed() < tope {
        go_on()?;
        let x = g.ronda(s, r)?;
        v.ms += x.ms;
        v.entrada += x.todas().map(|r| r.entrada as f64 - r.guardados.unwrap_or(0) as f64).sum::<f64>();
        v.salida += x.tokens();
        r += 1;
    }
    v.limites = vigia.acaba(&s.pid().into_iter().collect::<Vec<_>>());
    v.trazas = s.trazas(antes, s.marca());
    Ok((v, r))
}

/// Los dos ratos de un servidor: solo leer, y solo escribir.
fn servidor(lado: &Lado, carga: &Carga, carpeta: &tempfile::TempDir, nucleos: bool, tope: Duration) -> Result<([Rato; 2], bool, Vec<Fuera>)> {
    let mut s = Servidor::abrir(lado, carpeta.path(), if nucleos { "nucleos" } else { "normal" }, &entorno(nucleos), true)?;
    // Lee sin escribir: un token es lo menos que se puede pedir.
    let marca = marca(std::slice::from_ref(lado));
    let mut lee = Guion::solo(&Carga { turnos: 1, salida: 1, ..carga.clone() }, marca.clone())?;
    lee.calibra(&s)?;
    let mut escribe = Guion::solo(&Carga { turnos: 1, sistema: 0, documento: carga.nuevos.max(8), ..carga.clone() }, marca + "e")?;
    escribe.mide_como(&lee);
    lee.ronda(&s, 0)?;
    let (a, _) = rato(&s, &lee, 1, tope / 2)?;
    escribe.ronda(&s, 0)?;
    let (b, _) = rato(&s, &escribe, 1, tope / 2)?;
    // Con un borrador salen más tokens que lotes: lo dice el servidor, o se nota.
    let dice = super::red::pide(&s.url, "/health", None, Duration::from_secs(5)).ok().and_then(|r| J::leer(&r.1).ok());
    let borrador = dice.is_some_and(|j| j.get("borrador").is_some_and(|b| *b != J::Nada && *b != J::Si(false)));
    let avisos = s.trazas(0, s.marca()).map_or(vec![], |t| t.avisos);
    s.parar();
    Ok(([a, b], borrador, avisos))
}

/// Un programa que acaba solo, o al que se le corta.
fn programa(o: &Orden, carpeta: &tempfile::TempDir, nucleos: bool, tope: Duration) -> Result<(Rato, bool)> {
    let errores = carpeta.path().join(if nucleos { "nucleos.errores" } else { "normal.errores" });
    let mut o = o.clone();
    o.entorno.extend(entorno(nucleos).into_iter().map(|(k, v)| (k.to_string(), v.to_string())));
    let mut c = o.limpia()?;
    c.stdout(File::create(carpeta.path().join("salida"))?).stderr(File::create(&errores)?).process_group(0);
    let (vigia, inicio) = (Vigia::empieza(), Instant::now());
    let hijo = c.spawn().map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", o.programa.display())))?;
    let grupo = Grupo::new(hijo.id());
    while !exited(hijo.id()) && inicio.elapsed() < tope {
        go_on()?;
        std::thread::sleep(Duration::from_millis(2));
    }
    let cortado = !exited(hijo.id());
    let ms = 1e3 * inicio.elapsed().as_secs_f64();
    let limites = vigia.acaba(&[hijo.id()]);
    drop(grupo);
    let fin = reap(hijo.id() as i32);
    let dice = String::from_utf8_lossy(&fs::read(&errores)?).into_owned();
    if !cortado && fin.estado != 0 {
        let v: Vec<&str> = dice.lines().filter(|l| !l.starts_with("osir ")).collect();
        return Err(Error::other(format!("el programa acaba mal ({}):\n{}", std::process::ExitStatus::from_raw(fin.estado), v[v.len().saturating_sub(6)..].join("\n"))));
    }
    Ok((Rato { ms, trazas: Some(Trazas::leer(&dice)), limites, ..Default::default() }, cortado))
}

/// Por qué el compilador no ha hecho versión de GPU de cada función, según `osirc verify`:
/// `INFO [I801] LÍNEA:COLUMNA (FUNCIÓN): This loop stays on the CPU: PORQUÉ`.
fn sin_version(dice: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for l in dice.lines() {
        if let Some((donde, porque)) = l.split_once(" stays on the CPU: ")
            && let Some((linea, f)) = donde.split_once("] ").and_then(|(_, d)| Some((d.split(':').next()?, d.split_once('(')?.1.split_once(')')?.0)))
        {
            m.entry(f.to_string()).or_insert_with(|| format!("línea {linea}: {porque}"));
        }
    }
    m
}

/// Lo que se ha visto en cada rato, con y sin los tiempos de los núcleos.
struct Visto {
    ratos: Vec<(&'static str, Rato, Rato)>,
    fases: Vec<Vec<Fase>>,
    avisos: Vec<Fuera>,
    /// Lo que dice el compilador de los bucles sin versión de GPU, si se ha compilado la copia.
    observada: Option<BTreeMap<String, String>>,
    cortado: bool,
}

/// La misma orden con la copia que dice de qué función es cada bucle que va a la CPU, y lo que dice de
/// ellos el compilador. Los dos tardan en un programa grande: van a la vez, y la siguiente ya están.
fn con_observada(p: &Pedido) -> Result<Option<(Orden, BTreeMap<String, String>)>> {
    let (Some(f), Lado::Orden(o)) = (&p.fuente, &p.que) else { return Ok(None) };
    let (copia, dice) = std::thread::scope(|h| {
        let dice = h.spawn(|| super::del_compilador(f, &["verify", "--target=auto"], "porque"));
        (super::compilado(f, &["--observe".into(), "--target=auto".into(), "--advice=off".into()]), dice.join().unwrap_or_default())
    });
    Ok(Some((Orden { programa: copia?, ..(**o).clone() }, sin_version(&dice))))
}

fn mirar(p: &Pedido) -> Result<Visto> {
    let carpeta = tempfile::tempdir()?;
    // Dos partes a la velocidad de siempre y una con los tiempos, que con una muestra de cada lote le basta.
    let (largo, corto) = (p.tope.mul_f64(0.5), p.tope.mul_f64(0.1));
    if let Some(c) = &p.carga {
        let (normal, borrador, mut avisos) = servidor(&p.que, c, &carpeta, false, largo)?;
        // Ahora, y no antes: si el servidor no se deja medir, se sabe sin esperar a que compile.
        let observada = con_observada(p)?;
        let segundo = match (&p.que, &observada) {
            (Lado::Marcha(_), _) => None,
            (l, None) => Some(servidor(l, c, &carpeta, true, corto)?),
            (_, Some((o, _))) => Some(servidor(&Lado::Orden(Box::new(o.clone())), c, &carpeta, true, corto)?),
        };
        let (medido, borrador) = segundo.map_or_else(|| (Default::default(), borrador), |(r, b, a)| {
            avisos.extend(a);
            (r, borrador || b)
        });
        let f = fases(medido[0].lotes(), medido[1].lotes(), borrador);
        avisos.sort();
        avisos.dedup();
        let ([a, b], [x, y]) = (normal, medido);
        return Ok(Visto { ratos: vec![("leer", a, x), ("escribir", b, y)], fases: f.into(), avisos, observada: observada.map(|x| x.1), cortado: false });
    }
    let Lado::Orden(o) = &p.que else { return Err(Error::other("de un programa en marcha solo se puede mirar si es un servidor de modelos")) };
    let (normal, cortado) = programa(o, &carpeta, false, largo)?;
    let observada = con_observada(p)?;
    let (medido, _) = programa(observada.as_ref().map_or(&**o, |x| &x.0), &carpeta, true, largo)?;
    let avisos = normal.trazas.iter().chain(&medido.trazas).flat_map(|t| t.avisos.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let f = clases(medido.lotes());
    Ok(Visto { ratos: vec![("programa", normal, medido)], fases: vec![f], avisos, observada: observada.map(|x| x.1), cortado })
}

/// La fase de los lotes a velocidad normal, que no dicen qué funciones llevan. Si los de la otra
/// pasada son los mismos y en el mismo orden, la suya; si no, la de los que tienen casi los mismos
/// núcleos y, a igualdad, la más común.
fn por_cuenta(medidos: &[Lote], fases: &[Fase], normales: &[Lote]) -> Vec<Option<Fase>> {
    if medidos.len() == normales.len() && medidos.iter().zip(normales).all(|(a, b)| a.gpu == b.gpu) {
        return fases.iter().copied().map(Some).collect();
    }
    // Por cada número de núcleos, su fase más común: hay miles de lotes y pocos números.
    let (mut veces, mut de) = (BTreeMap::new(), BTreeMap::new());
    for (m, f) in medidos.iter().zip(fases) {
        *veces.entry((m.gpu, *f)).or_insert(0) += 1;
    }
    for ((gpu, f), k) in veces {
        let mejor = de.entry(gpu).or_insert((k, f));
        if k > mejor.0 {
            *mejor = (k, f);
        }
    }
    normales.iter().map(|l| de.iter().min_by_key(|(gpu, _)| gpu.abs_diff(l.gpu)).map(|x| x.1.1)).collect()
}

pub fn mirada(p: &Pedido) -> Result<Informe> {
    stop_on_signals();
    let equipo = Equipo::mirar(None, super::OCUPACION);
    let v = mirar(p)?;
    let mut s = String::new();
    let sin_lotes = v.ratos.iter().all(|r| r.1.lotes().is_empty() && r.2.lotes().is_empty());
    let sin_nucleos = !sin_lotes && v.ratos.iter().all(|r| r.2.lotes().iter().all(|l| l.nucleos.is_empty()));

    // Qué ha ido a la CPU.
    let mut fuera: BTreeMap<Fuera, usize> = BTreeMap::new();
    for (f, k) in v.ratos.iter().flat_map(|r| r.2.trazas.iter().flat_map(|t| t.fuera())) {
        *fuera.entry(f).or_default() += k;
    }
    let bucles: u64 = v.ratos.iter().flat_map(|r| &r.1.trazas).map(|t| t.en_cpu()).sum();
    let fallos: usize = v.ratos.iter().flat_map(|r| [&r.1, &r.2]).flat_map(|r| &r.trazas).map(|t| t.fallan()).sum();
    let mide: usize = v.ratos.iter().map(|r| r.2.lotes().len()).sum();
    let mut a_la_cpu = vec![];
    let hay = bucles > 0 || fallos > 0 || !fuera.is_empty() || !v.avisos.is_empty();
    if hay {
        let _ = writeln!(s, "OJO: algo que iba con la GPU ha acabado en la CPU{}.", if bucles > 0 { format!(": {bucles} bucles") } else { String::new() });
        for (f, k) in &fuera {
            let suyo = v.observada.as_ref().and_then(|m| m.get(&f.nombre)).filter(|_| f.motivo.contains("no tiene código de GPU"));
            let _ = writeln!(s, "  {}: {}{} ({} en {} lotes)", if f.nombre.is_empty() { "sin nombre" } else { &f.nombre }, f.motivo, suyo.map_or(String::new(), |x| format!(" [{x}]")), k, mide);
            a_la_cpu.push(obj! {"funcion": f.nombre.clone(), "motivo": f.motivo.clone(), "compilador": suyo.cloned(), "veces": *k, "lotes": mide});
        }
        for f in &v.avisos {
            let _ = writeln!(s, "  {}: {}", if f.nombre.is_empty() { "todo el programa" } else { &f.nombre }, f.motivo);
            a_la_cpu.push(obj! {"funcion": f.nombre.clone(), "motivo": f.motivo.clone()});
        }
        if fallos > 0 {
            let _ = writeln!(s, "  {fallos} lotes han fallado en la GPU.");
        }
        if fuera.is_empty() && bucles > 0 {
            let _ = writeln!(s, "  Para saber de qué función y por qué hace falta el .osir: dáselo como programa, o déjalo junto al ejecutable con su nombre y .osir detrás.");
        }
        let _ = writeln!(s);
    } else if v.observada.is_none() && !sin_lotes && cfg!(target_os = "macos") {
        // En Metal el runtime solo cuenta los que tenían código de GPU.
        let _ = writeln!(s, "Sin el .osir no se sabe si algún bucle sin versión de GPU va a la CPU en mitad de un lote.\n");
    }

    // Qué frena a la GPU en cada rato.
    let mut ratos = vec![];
    for (clave, r, _) in &v.ratos {
        let ocupa: f64 = r.lotes().iter().map(|l| l.ms).sum::<f64>();
        let (titulo, ritmo) = match *clave {
            "leer" => ("Al leer".to_string(), format!("{} tokens/s", n(1e3 * r.entrada / r.ms, 0))),
            "escribir" => ("Al escribir".to_string(), format!("{} tokens/s", n(1e3 * r.salida / r.ms, 1))),
            _ => ("El programa".to_string(), format!("{}{}", ms(r.ms), if v.cortado { ", cortado" } else { "" })),
        };
        let _ = writeln!(s, "{titulo} ({ritmo}), qué frena a la GPU:\n  {}", r.limites.dice().1);
        let mut medidos = 0;
        let (mut cpu, mut entre, mut antes) = (0.0, 0.0, 0.0);
        for [c, e, a] in r.lotes().iter().filter_map(|l| l.esperas) {
            medidos += 1usize;
            cpu += c;
            entre += e;
            antes += a;
        }
        let esperas = if medidos > 0 {
            let _ = writeln!(s, "  En {medidos} lotes CUDA, la CPU espera {}. Sin trabajo registrado en esta cola, {} entre tramos y {} antes de las series. Los tiempos pueden solaparse.", ms(cpu), ms(entre), ms(antes));
            obj! {"lotes": medidos, "cpu_espera_ms": cpu, "gpu_entre_tramos_ms": entre, "gpu_antes_ms": antes}
        } else { J::Nada };
        ratos.push(obj! {
            "rato": *clave, "ms": r.ms, "tokens_s": if *clave == "leer" { Some(1e3 * r.entrada / r.ms) } else if *clave == "escribir" { Some(1e3 * r.salida / r.ms) } else { None },
            "lotes": r.lotes().len(), "ms_en_lotes": ocupa, "esperas_cuda": esperas, "limites": r.limites.json(),
        });
    }
    let no_se = v.ratos.iter().find_map(|r| r.1.limites.no_se_sabe());
    if let Some(x) = no_se {
        let _ = writeln!(s, "  {x}");
    }

    // Los núcleos de cada fase, en cada rato.
    let mut lista = vec![];
    for ((rato, normal, medido), fases) in v.ratos.iter().zip(&v.fases) {
        let normales: Vec<(Fase, f64)> = por_cuenta(medido.lotes(), fases, normal.lotes()).into_iter().zip(normal.lotes()).filter_map(|(f, l)| Some((f?, l.ms))).collect();
        let total: f64 = normales.iter().map(|x| x.1).sum();
        for f in fases.iter().copied().collect::<BTreeSet<_>>() {
            let medidos: Vec<&Lote> = medido.lotes().iter().zip(fases).filter(|x| *x.1 == f).map(|x| x.0).collect();
            let suyos: Vec<f64> = normales.iter().filter(|x| x.0 == f).map(|x| x.1).collect();
            let t = tabla(&medidos);
            let suma: f64 = t.iter().map(|x| x.ms).sum();
            let lanza = median(&medidos.iter().map(|l| l.gpu as f64).collect::<Vec<_>>());
            let uno = if suyos.is_empty() { None } else { Some(median(&suyos)) };
            let parte = uno.map(|_| suyos.iter().sum::<f64>() / total.max(1e-9));
            let lotes = if suyos.is_empty() { medidos.len() } else { suyos.len() };
            lista.push(obj! {
                "rato": *rato, "fase": f.clave(), "lotes": lotes, "nucleos": lanza, "ms_por_lote": uno, "parte": parte, "ms_por_lote_uno_a_uno": suma,
                "funciones": t.iter().map(|x| obj! {"funcion": x.nombre.clone(), "filas_min": x.filas.0, "filas_max": x.filas.1, "veces": x.veces, "ms": x.ms, "parte": x.ms / suma.max(1e-9)}).collect::<Vec<_>>(),
            });
            // Mientras se escribe siempre se lee algo: ya está arriba.
            if *rato == "escribir" && f == Fase::Lee {
                continue;
            }
            let _ = writeln!(s, "\n{}{}: {lotes} lotes de unos {} núcleos{}", if *rato == "leer" && f != Fase::Lee { "Al leer. " } else { "" }, f.nombre(), n(lanza, 0),
                uno.zip(parte).map_or(String::new(), |(x, p)| format!(", {} de GPU cada uno, el {} % de {}", ms(x), n(100.0 * p, 0), match *rato { "leer" => "lo que gasta al leer", "escribir" => "lo que gasta al escribir", _ => "todo" })));
            if suma <= 0.0 {
                continue;
            }
            let _ = writeln!(s, "  {:<28}{:>17}{:>8}{:>12}{:>9}", "función", "filas", "veces", "por lote", "parte");
            let salen = t.iter().take(8).take_while(|x| x.ms >= 0.01 * suma).count();
            for x in &t[..salen] {
                let de = if x.filas.0 == x.filas.1 { x.filas.0.to_string() } else { format!("{}–{}", x.filas.0, x.filas.1) };
                let _ = writeln!(s, "  {:<28}{de:>17}{:>8}{:>12}{:>7} %", x.nombre, n(x.veces, 0), ms(x.ms), n(100.0 * x.ms / suma, 1));
            }
            if salen < t.len() {
                let _ = writeln!(s, "  {:<65}{:>7} %", format!("otras {}", t.len() - salen), n(100.0 * t[salen..].iter().map(|x| x.ms).sum::<f64>() / suma, 1));
            }
        }
    }
    let _ = writeln!(s);
    if sin_lotes {
        let _ = writeln!(s, "  No ha dicho nada de la GPU: o no abre lotes (osir_rt_lote_inicio), o calcula en la CPU, o no es un programa de OSIR{}.", if matches!(p.que, Lado::Marcha(_)) { ". De uno que ya estaba en marcha no se puede saber: arráncalo desde aquí" } else { "" });
    } else if sin_nucleos {
        let _ = writeln!(s, "  Este programa no da el tiempo de cada núcleo por lote: en CUDA hace falta un osirc en el que OSIR_LOTE_TIEMPOS=2 lo haga.");
    } else {
        let _ = writeln!(s, "  Los tiempos de cada función son de otra pasada, midiendo los núcleos uno a uno: sirven para repartir, y suman más que el lote.");
    }
    if v.observada.is_some() {
        let _ = writeln!(s, "  Esa pasada usa una copia del programa que dice de qué función es cada bucle. El tuyo no se ha tocado.");
    }
    if let Some(c) = &p.carga {
        let _ = writeln!(s, "  Carga: {} a la vez. Para leer, unos {} tokens y una respuesta de 1; para escribir, preguntas de {} y respuestas de {}.", c.usuarios, c.sistema + c.documento, c.nuevos.max(8), c.salida);
    }
    // Quién más usa la GPU se ha mirado en cada rato, no solo al empezar.
    let peor = v.ratos.iter().map(|r| &r.1.limites.otros).max_by(|a, b| parte_gpu(a).total_cmp(&parte_gpu(b))).and_then(|o| aviso_gpu(o));
    let avisos: Vec<String> = Equipo { usan_gpu: vec![], ..equipo }.avisos().into_iter().chain(peor).collect();
    for a in &avisos {
        let _ = writeln!(s, "  {a}");
    }
    let json = obj! {
        "ratos": J::Lista(ratos), "fases": J::Lista(lista), "a_la_cpu": J::Lista(a_la_cpu), "bucles_en_cpu": bucles, "lotes_fallidos": fallos, "todo_en_la_gpu": !hay && !sin_lotes,
        "copia_observada": v.observada.is_some(), "no_se_sabe": no_se, "avisos": avisos,
    };
    Ok(Informe::new(s, json, true))
}

#[cfg(test)]
mod tests {
    use super::super::trazas::Nucleo;
    use super::*;

    fn lote(v: &[(&str, u64, f64)], ms: f64) -> Lote {
        let nucleos: Vec<Nucleo> = v.iter().map(|(n, f, k)| Nucleo { nombre: n.to_string(), filas: *f, veces: *k, ms: ms * k }).collect();
        Lote { gpu: v.iter().map(|x| x.2 as u64).sum(), ms: nucleos.iter().map(|n| n.ms).sum(), nucleos, ..Default::default() }
    }

    #[test]
    fn las_fases_salen_de_las_funciones_y_las_filas() {
        // Como en Glimmer con su borrador: los dos multiplican con la misma función.
        let modelo = |filas: u64| lote(&[("producto", 1024 * filas, 40.0), ("atencion", 24 * filas, 30.0), ("norma", 1024 * filas, 20.0)], 0.2);
        let propone = || lote(&[("producto", 4096, 8.0), ("mezcla", 128, 2.0), ("elige", 4, 2.0), ("embebe", 4, 1.0)], 0.1);
        let aprende = |filas: u64| lote(&[("producto", 1024 * filas, 3.0), ("claves", 512 * filas, 1.0), ("junta", 512 * filas, 1.0)], 0.1);
        let lee = [modelo(256), aprende(256), modelo(256), aprende(256), modelo(40), aprende(40)];
        let escribe = [modelo(50), aprende(50), propone(), modelo(4), aprende(4), propone(), modelo(4), aprende(4), propone(), modelo(3)];
        use Fase::*;
        let f = fases(&lee, &escribe, true);
        assert_eq!(f[0], [Lee, Aprende, Lee, Aprende, Lee, Aprende]);
        assert_eq!(f[1], [Lee, Aprende, Propone, Comprueba, Aprende, Propone, Comprueba, Aprende, Propone, Comprueba]);
        let solo = fases(&[modelo(256)], &[modelo(50), modelo(1), modelo(1), modelo(1)], false);
        assert_eq!(solo, [vec![Lee], vec![Lee, Escribe, Escribe, Escribe]]);
        // Sin fases, un programa: por funciones y por filas.
        assert_eq!(clases(&[modelo(256), modelo(4), propone(), modelo(5)]), [Otro(0), Otro(1), Otro(2), Otro(1)]);
        let t = tabla(&[&modelo(4), &modelo(4), &lote(&[("producto", 4096, 40.0)], 9.0)]);
        assert_eq!((t[0].nombre.as_str(), t[0].veces, t[0].filas), ("producto", 40.0, (4096, 4096)));
        assert!((t[0].ms - 8.0).abs() < 1e-9, "{}", t[0].ms); // El parón del último no cuenta.
    }
}
