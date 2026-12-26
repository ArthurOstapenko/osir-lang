//! `osirc run`: ejecuta una función sin esperar a compilarla (spec/run.md). No comparte nada
//! con la generación de código, que no conoce este modo.
use crate::cache::user_cache;
use crate::tiempos::Tiempos;
use osir_core::parser::{UnitMode, parse_with_units};
use osir_core::{Module, TypeExpr};
use osir_run::{Arg, Datos, Firma, K, Param, Programa, Trampa, firma, prepara, prepara_programa};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Instant;

#[cfg_attr(
    not(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64"))),
    path = "correr/sin_nativo.rs"
)]
mod nativo;
mod recetas;
pub use nativo::{Fuente, vigila};
use nativo::{Biblioteca, Fallo, Nativo, Vuelta};

/// Con qué llama `build-lib` a `clang -c`.
#[allow(dead_code)]
fn opciones_clang() -> Vec<&'static str> {
    crate::cache::compile_flags()
}

/// Elementos de cada slice que se enseñan.
const MUESTRA: usize = 8;

/// Lo que dice la línea de comandos.
pub struct Orden<'a> {
    pub flags: &'a BTreeMap<&'a str, &'a str>,
    /// El fichero del programa.
    pub ruta: &'a str,
    /// Lo que va detrás de `--`.
    pub args: Option<Vec<String>>,
}

impl Orden<'_> {
    /// El nombre del programa y sus argumentos.
    fn argv(&self) -> Vec<String> {
        std::iter::once(self.ruta.to_string()).chain(self.args.iter().flatten().cloned()).collect()
    }
}

pub fn run(fuente: Fuente, unidades: UnitMode, o: &Orden, tiempos: &Tiempos) -> i32 {
    // Un programa ya compilado pasó todas las comprobaciones con este mismo texto: no hace falta
    // ni analizarlo. Las demás opciones piden otra cosa.
    if o.flags.keys().all(|f| *f == "--recipes") {
        nativo::guardado(&fuente, guardadas(), &o.argv());
    }
    let veces = match o.flags.get("--repeat").map(|n| n.parse::<usize>()) {
        None => None,
        Some(Ok(n)) if n > 0 => Some(n),
        _ => {
            eprintln!("--repeat debe ser un entero positivo");
            return 2;
        }
    };
    // Con la biblioteca ya compilada basta el programa. Si algo no sale bien, se hace entero: de ahí
    // vienen todos los mensajes.
    let sin_mas = |(f, v): (&&str, &&str)| matches!((*f, *v), ("--recipes" | "--explain" | "--time-passes", _) | ("--native", "auto"));
    let mut bib = None;
    if o.flags.iter().all(sin_mas) && !fuente.recetas.is_empty() {
        let partes = recetas::Partes::de(&fuente.osir);
        if partes.define("main") {
            let b = Biblioteca::de(&fuente, guardadas());
            if let Some((p, hechas)) = con_firmas(&partes, &fuente, unidades, &b, tiempos) {
                return acaba(lanza(Ok(p), hechas, fuente, b, o));
            }
            bib = Some(b);
        }
    }
    let fuentes = crate::errores::Fuentes { programa: o.ruta, recetas: o.flags.get("--recipes").copied() };
    let leido = tiempos.medir("parsear", || parse_with_units(&fuente.osir, &fuente.recetas, &Default::default(), unidades));
    let (m, informes) = match leido {
        Ok(x) => x,
        Err(e) => {
            for d in fuentes.sintaxis(&fuente.osir, &fuente.recetas, unidades, e) {
                eprintln!("{}", crate::errores::linea(&d));
            }
            return 1;
        }
    };
    for i in informes {
        eprintln!("units {} {} {}", i.function, i.status, i.detail);
    }
    let res = tiempos.medir("verificar", || osir_verify::verify_module(m));
    if res.has_errors() {
        fuentes.contar(&res.module, &res.diagnostics);
        return 1;
    }
    acaba(corre(&res.module, fuente, bib, o, veces, tiempos))
}

fn acaba(r: R<(i32, String)>) -> i32 {
    match r {
        Ok((codigo, texto)) => {
            print!("{texto}");
            codigo
        }
        Err((codigo, e)) => {
            eprintln!("{e}");
            codigo
        }
    }
}

/// El programa, sin analizar ni comprobar otra vez las funciones de las recetas que ya están
/// compiladas, y cuáles son. `None` si alguna no se puede llamar así o si hay algo que decir.
fn con_firmas(
    p: &recetas::Partes,
    fuente: &Fuente,
    unidades: UnitMode,
    bib: &Biblioteca,
    tiempos: &Tiempos,
) -> Option<(Programa, HashSet<String>)> {
    let hay = bib.funciones()?;
    let f = tiempos.medir("firmas", || recetas::firmas(p, &fuente.recetas, &|n| hay.contains(n)))?;
    let (m, informes) = tiempos.medir("parsear", || parse_with_units(&fuente.osir, &f.recetas, &Default::default(), unidades)).ok()?;
    let res = tiempos.medir("verificar", || osir_verify::verify_module(m));
    // Un cuerpo vacío no cumple su firma. Los errores de las demás sí cuentan, y los avisos.
    let main = firma(&res.module, "main").ok()?;
    if !informes.is_empty() || !res.diagnostics.iter().all(|d| f.sin_cuerpo.contains(&d.function)) || !es_programa(&res.module, "main", &main) {
        return None;
    }
    let p = tiempos.medir("traducir", || prepara_programa(&res.module, "main", &|n, f| bib.busca(n, f), &f.sin_cuerpo)).ok()?;
    Some((p, f.sin_cuerpo))
}

/// Ejecuta un programa con `main`, o lo explica. `hechas` son las que no se han vuelto a comprobar.
fn lanza(p: Result<Programa, String>, hechas: HashSet<String>, fuente: Fuente, bib: Biblioteca, o: &Orden) -> R<(i32, String)> {
    if o.flags.contains_key("--explain") {
        return Ok((0, explica_programa("main", &p, hechas)));
    }
    let modo = o.flags.get("--native").copied().unwrap_or("auto");
    Err((1, format!("`main`: {}", nativo::programa(fuente, guardadas(), p, bib, &o.argv(), modo))))
}

type R<T> = Result<T, (i32, String)>;
const USO: i32 = 2;

enum Valor {
    Escalar(u64),
    Slice(Datos),
}

/// Lo que se ejecuta. Los argumentos no cambian: cada ejecución escribe en sus copias.
pub struct Llamada {
    nombre: String,
    firma: Firma,
    /// O por qué el intérprete no la admite. Entonces solo se ejecuta en nativo.
    p: Result<Programa, String>,
    valores: Vec<Valor>,
}

impl Llamada {
    /// Los bytes que usan entre el intérprete y el nativo: lo que solo se lee es de los dos y de lo demás
    /// hay una copia para cada uno. Aparte, si pide memoria, los que lleva pedidos.
    fn memoria(&self) -> (u64, Option<u64>) {
        let usa = |(p, v): (&Param, &Valor)| match (p, v) {
            (Param::Slice { mutable, .. }, Valor::Slice(d)) => d.bytes().len() as u64 * if *mutable { 2 } else { 1 },
            _ => 0,
        };
        let slices = self.firma.params.iter().zip(&self.valores).map(usa).sum();
        (slices, self.p.as_ref().ok().and_then(Programa::pedidos))
    }

    /// Una copia de cada slice que la función puede escribir.
    fn escritos(&self) -> Vec<Option<Datos>> {
        let copia = |(p, v): (&Param, &Valor)| match (p, v) {
            (Param::Slice { mutable: true, .. }, Valor::Slice(d)) => Some(d.clone()),
            _ => None,
        };
        self.firma.params.iter().zip(&self.valores).map(copia).collect()
    }

    fn interpreta(&self, p: &Programa, para: &AtomicBool) -> Result<Vuelta, Trampa> {
        let mut escritos = self.escritos();
        let mut args: Vec<Arg> = self
            .valores
            .iter()
            .zip(&mut escritos)
            .map(|(v, e)| match (v, e) {
                (_, Some(d)) => Arg::Slice(d),
                (Valor::Slice(d), None) => Arg::Lectura(d),
                (Valor::Escalar(v), None) => Arg::Escalar(*v),
            })
            .collect();
        let t = Instant::now();
        let r = p.ejecuta_hasta(&mut args, para);
        let us = t.elapsed().as_secs_f64() * 1e6;
        r.map(|rs| Vuelta { us, rs, escritos })
    }

    /// Ejecuta una vez y dice si ha acabado en nativo. Con `solo`, sin interpretar.
    fn ejecuta(&self, nativo: Option<&mut Nativo>, solo: bool) -> R<(Vuelta, bool)> {
        let nunca = AtomicBool::new(false);
        let interpreta = |para: &AtomicBool| match &self.p {
            Ok(p) => self.interpreta(p, para).map_err(|t| (t, t.to_string())),
            // Solo se llega aquí si ha atrapado el nativo, que no dice en qué.
            Err(_) => Err((Trampa::Indice, "ha fallado una comprobación: un índice, una cuenta o un `where`".into())),
        };
        let interpretada = |r: Result<Vuelta, (Trampa, String)>| {
            r.map(|v| (v, false)).map_err(|(_, t)| (1, format!("`{}` se ha parado: {t}", self.nombre)))
        };
        let Some(n) = nativo else { return interpretada(interpreta(&nunca)) };
        let t = Instant::now();
        let a_medias = !solo && !n.para.load(SeqCst);
        if a_medias {
            match interpreta(&n.para) {
                Err((Trampa::Detenida, _)) => {}
                r => return interpretada(r),
            }
        }
        match n.vuelta() {
            Ok(mut v) => {
                if a_medias {
                    v.us = t.elapsed().as_secs_f64() * 1e6;
                }
                Ok((v, true))
            }
            // El nativo solo sabe que ha atrapado: el motivo lo da el intérprete.
            Err(Fallo::Trampa) => interpretada(interpreta(&nunca)),
            Err(Fallo::NoHay(e)) => Err((1, match &self.p {
                Ok(_) => format!("`{}` no se puede ejecutar en nativo: {e}", self.nombre),
                Err(falta) => format!("{falta}, y tampoco se puede ejecutar en nativo: {e}"),
            })),
        }
    }
}

/// Un `main` como el que pide `build-exe` (spec/io.md §1).
fn es_programa(m: &Module, nombre: &str, f: &Firma) -> bool {
    use Param::Slice;
    let mundo = |(_, t): &(String, TypeExpr)| matches!(t, TypeExpr::StateToken(r) if r == "world");
    nombre == "main"
        && matches!(f.params[..], [Slice { k: K::U8, mutable: false, .. }, Slice { k: K::U64, mutable: false, .. }])
        && f.retornos == [K::U32]
        && m.find_function(nombre).is_some_and(|f| f.params.iter().any(mundo))
}

fn corre(m: &Module, fuente: Fuente, bib: Option<Biblioteca>, o: &Orden, veces: Option<usize>, tiempos: &Tiempos) -> R<(i32, String)> {
    let flags = o.flags;
    let nombre = match (flags.get("--function"), &m.functions[..]) {
        (Some(n), _) => n,
        (None, [f]) => f.name.as_str(),
        (None, _) if m.find_function("main").is_some() => "main",
        (None, fs) => {
            let nombres: Vec<_> = fs.iter().map(|f| f.name.as_str()).collect();
            return Err((USO, format!("Falta --function=NOMBRE: el módulo define {}", nombres.join(", "))));
        }
    };
    let modo = flags.get("--native").copied().unwrap_or("auto");
    let explain = flags.contains_key("--explain");
    let firma = firma(m, nombre).map_err(|e| (1, e))?;
    if es_programa(m, nombre, &firma) {
        if let Some(f) = ["--args", "--out", "--repeat"].iter().find(|f| flags.contains_key(**f)) {
            return Err((USO, format!("`main` es un programa y no admite {f}. Sus argumentos van al final, detrás de --")));
        }
        let bib = bib.unwrap_or_else(|| Biblioteca::de(&fuente, guardadas().filter(|_| modo != "off")));
        let p = tiempos.medir("traducir", || prepara_programa(m, nombre, &|n, f| bib.busca(n, f), &Default::default()));
        return lanza(p, HashSet::new(), fuente, bib, o);
    }
    if o.args.is_some() {
        return Err((USO, format!("Lo que va detrás de -- es para el `main` de un programa, y se ejecuta `{nombre}`. Usa --args")));
    }
    let p = tiempos.medir("traducir", || prepara(m, nombre));
    if explain {
        return Ok((0, p.map_or_else(|e| format!("{e}: se compila y se ejecuta en nativo\n"), |p| explica(nombre, &p))));
    }
    if let (Err(e), "off") = (&p, modo) {
        return Err((1, format!("{e}. Sin --native=off se compila y se ejecuta en nativo")));
    }
    let salidas = parejas(flags.get("--out").copied().unwrap_or(""))?;
    for (n, _) in &salidas {
        if !firma.params.iter().any(|q| matches!(q, Param::Slice { nombre, mutable: true, .. } if nombre == n)) {
            return Err((USO, format!("--out: `{n}` no es un slice que `{nombre}` pueda escribir")));
        }
    }
    let valores = tiempos.medir("leer argumentos", || argumentos(&firma.params, flags.get("--args").copied().unwrap_or("")))?;

    let solo = modo == "only" || p.is_err();
    let ll = Arc::new(Llamada { nombre: nombre.to_string(), firma, p, valores });
    let mut nativo = (modo != "off").then(|| Nativo::nuevo(ll.clone(), fuente, guardadas(), solo));
    let (mut us, mut en_nativo) = (vec![], 0);
    let mut ultima = None;
    for _ in 0..veces.unwrap_or(1) {
        let (v, n) = ll.ejecuta(nativo.as_mut(), solo)?;
        us.push(v.us);
        en_nativo += n as usize;
        ultima = Some(v);
    }
    let Vuelta { rs, escritos, .. } = ultima.expect("hay al menos una ejecución");

    let mut s = String::new();
    let f = m.find_function(nombre).unwrap();
    let con_valor = f.returns.iter().filter(|(_, t)| !t.is_erased());
    for ((n, _), (k, v)) in con_valor.zip(&rs) {
        s += &format!("{} = {}\n", n.as_deref().unwrap_or("resultado"), muestra(*k, *v));
    }
    for (q, d) in ll.firma.params.iter().zip(&escritos) {
        if let (Param::Slice { nombre, .. }, Some(d)) = (q, d) {
            let vs: Vec<_> = (0..d.len().min(MUESTRA)).map(|i| muestra(d.k(), d.lee(i))).collect();
            let mas = if d.len() > MUESTRA { ", ..." } else { "" };
            s += &format!("{nombre}[{}] = {}{mas}\n", d.len(), vs.join(", "));
            for (_, ruta) in salidas.iter().filter(|(n, _)| n == nombre) {
                fs::write(ruta, d.bytes()).map_err(|e| (1, format!("error writing {ruta}: {e}")))?;
            }
        }
    }
    if let Some(n) = veces {
        us.sort_by(f64::total_cmp);
        let p95 = us[((n as f64 * 0.95).ceil() as usize).clamp(1, n) - 1];
        s += &format!("mediana {:.2} µs, p95 {p95:.2} µs, {n} ejecuciones", us[n / 2]);
        s += &if en_nativo > 0 { format!(", {en_nativo} en nativo\n") } else { "\n".into() };
    }
    Ok((0, s))
}

/// `OSIRC_RUN_CACHE=0` no guarda lo compilado y `OSIRC_RUN_CACHE=DIR` elige dónde. Es como
/// `OSIRC_RUNTIME_CACHE` en `build-lib`.
const GUARDADAS: &str = "OSIRC_RUN_CACHE";

fn guardadas() -> Option<PathBuf> {
    match std::env::var_os(GUARDADAS).filter(|v| !v.is_empty()) {
        // Entera: se compila desde otra carpeta.
        Some(v) => (v != "0").then(|| std::path::absolute(&v).unwrap_or(v.into())),
        None => Some(user_cache()?.join("run")),
    }
}

fn explica(nombre: &str, p: &Programa) -> String {
    let mut s = format!("{nombre}: {} instrucciones de bytecode\n", p.instrucciones());
    for z in p.zonas() {
        let modo = match &z.motivo {
            None => "por bloques".to_string(),
            Some(m) => format!("vuelta a vuelta: {m}"),
        };
        s += &format!("  línea {}: {} {modo}\n", z.span.line, z.bucle);
    }
    s
}

fn explica_programa(nombre: &str, p: &Result<Programa, String>, hechas: HashSet<String>) -> String {
    let p = match p {
        Ok(p) => p,
        Err(e) => return format!("{e}: el programa se compila antes de ejecutarlo\n"),
    };
    let como = match p.bucle_sin_compilar() {
        Some(n) => format!("se compila antes de ejecutarlo, por el bucle de la línea {n}: está en una función con `io.*`"),
        None => "se interpreta mientras se compila".into(),
    };
    let faltan: Vec<_> = p.pendientes().iter().map(|(n, _)| n.as_str()).collect();
    let mut s = format!("{nombre}: {como}\n");
    if !faltan.is_empty() {
        s += &format!("  por compilar: {}\n", faltan.join(", "));
    }
    let mut hechas: Vec<_> = hechas.into_iter().collect();
    if !hechas.is_empty() {
        hechas.sort();
        s += &format!("  ya compiladas, sin volver a comprobarlas: {}\n", hechas.join(", "));
    }
    s + &explica(nombre, p)
}

/// `a=x,b=[1,2],c=3`: las comas entre corchetes no separan.
fn parejas(s: &str) -> R<Vec<(String, String)>> {
    let (mut v, mut hondo, mut desde) = (vec![], 0i32, 0);
    let mut trozo = |t: &str| -> R<()> {
        if t.is_empty() {
            return Ok(());
        }
        let (n, x) = t.split_once('=').ok_or((USO, format!("Se esperaba nombre=valor en «{t}»")))?;
        if v.iter().any(|(m, _)| m == n) {
            return Err((USO, format!("`{n}` está repetido")));
        }
        v.push((n.trim().to_string(), x.trim().to_string()));
        Ok(())
    };
    for (i, c) in s.char_indices() {
        match c {
            '[' => hondo += 1,
            ']' => hondo -= 1,
            ',' if hondo == 0 => {
                trozo(&s[desde..i])?;
                desde = i + 1;
            }
            _ => {}
        }
    }
    trozo(&s[desde..])?;
    Ok(v)
}

fn argumentos(params: &[Param], s: &str) -> R<Vec<Valor>> {
    let dados = parejas(s)?;
    if let Some((n, _)) = dados.iter().find(|(n, _)| !params.iter().any(|q| q.nombre() == n)) {
        let hay: Vec<_> = params.iter().map(Param::nombre).collect();
        return Err((USO, format!("--args: la función no tiene `{n}`, tiene {}", hay.join(", "))));
    }
    params
        .iter()
        .map(|q| {
            let n = q.nombre();
            let Some((_, x)) = dados.iter().find(|(m, _)| m == n) else {
                return Err((USO, format!("Falta el argumento `{n}` en --args")));
            };
            let mal = |e: String| (USO, format!("--args: `{n}`: {e}"));
            match q {
                Param::Escalar { k, .. } => lee(*k, x).map(Valor::Escalar).map_err(mal),
                Param::Slice { k, .. } => slice(*k, x).map(Valor::Slice).map_err(mal),
            }
        })
        .collect()
}

fn slice(k: K, x: &str) -> Result<Datos, String> {
    if let Some(ruta) = x.strip_prefix('@') {
        return de_fichero(k, ruta);
    }
    if let Some(n) = x.strip_prefix("zeros:") {
        let n: usize = n.parse().map_err(|_| format!("«{n}» no es una longitud"))?;
        if n > isize::MAX as usize / 16 {
            return Err(format!("{n} elementos no caben en memoria"));
        }
        return Ok(Datos::ceros(k, n));
    }
    let Some(xs) = x.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
        return Err("un slice se da como @FICHERO, zeros:N o [v1,v2,...]".into());
    };
    let vs = xs.split(',').map(str::trim).filter(|v| !v.is_empty()).map(|v| lee(k, v)).collect::<Result<Vec<_>, _>>()?;
    let mut d = Datos::ceros(k, vs.len());
    vs.into_iter().enumerate().for_each(|(i, v)| d.pon(i, v));
    Ok(d)
}

/// De un fichero se sabe el tamaño y va directo a su sitio. De una tubería, no.
fn de_fichero(k: K, ruta: &str) -> Result<Datos, String> {
    let mal = |e: std::io::Error| format!("error reading {ruta}: {e}");
    let mut f = fs::File::open(ruta).map_err(mal)?;
    let m = f.metadata().map_err(mal)?;
    if let (true, Ok(n @ 1..)) = (m.is_file(), usize::try_from(m.len())) {
        return Datos::de_lector(k, n, f);
    }
    let mut b = vec![];
    f.read_to_end(&mut b).map_err(mal)?;
    Datos::de_bytes(k, &b)
}

fn lee(k: K, x: &str) -> Result<u64, String> {
    let mal = || format!("«{x}» no es un valor de {}", tipo(k));
    Ok(match k {
        K::Bool => x.parse::<bool>().map_err(|_| mal())? as u64,
        K::F32 => x.parse::<f32>().map_err(|_| mal())?.to_bits() as u64,
        K::F64 => x.parse::<f64>().map_err(|_| mal())?.to_bits(),
        k => {
            let v: i128 = x.parse().map_err(|_| mal())?;
            let bits = 8 * k.bytes() as u32;
            let (min, max) = if k.signed() { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits) - 1) };
            if v < min || v > max {
                return Err(mal());
            }
            v as u64
        }
    })
}

fn muestra(k: K, v: u64) -> String {
    match k {
        K::Bool => (v != 0).to_string(),
        K::F32 => f32::from_bits(v as u32).to_string(),
        K::F64 => f64::from_bits(v).to_string(),
        k if k.signed() => (v as i64).to_string(),
        _ => v.to_string(),
    }
}

fn tipo(k: K) -> String {
    format!("{k:?}").to_lowercase()
}
