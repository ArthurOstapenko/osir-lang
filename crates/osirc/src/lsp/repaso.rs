//! Los consejos de `osirc advise`, en un hilo aparte y función a función: probar los cambios de un
//! programa grande lleva segundos. Lo ya calculado no se repite mientras la función y lo que llama
//! no cambien.
use super::recorte::{llama, recorta};
use crate::consejos::{Consejo, de_funcion};
use osir_core::{FnDecl, Module, WhereClause, print_module};
use osir_verify::verify_functions;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub struct Trabajo {
    pub uri: String,
    /// Qué análisis lo pide.
    pub n: u64,
    pub modulo: Module,
    pub funciones: Vec<String>,
    pub hilos: u32,
}

pub struct Resultado {
    pub uri: String,
    pub n: u64,
    pub consejos: Vec<Consejo>,
    /// Ya están los de todas las funciones.
    pub fin: bool,
}

/// Cuánto se espera sin cambios antes de calcular los que faltan.
const REPOSO: Duration = Duration::from_millis(700);
/// Cada cuánto se enseña lo que ya hay.
const ENTREGA: Duration = Duration::from_millis(500);
const GUARDADOS: usize = 5000;

/// Un documento solo tiene un encargo, el último.
fn apunta(encargos: &mut Vec<Trabajo>, t: Trabajo) {
    encargos.retain(|e| e.uri != t.uri);
    encargos.push(t);
}

/// Trabaja mientras haya quien pida. Un encargo nuevo pasa delante del que esté en marcha.
pub fn trabaja(pide: &Receiver<Trabajo>, entrega: impl Fn(Resultado)) {
    let maquina = std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32);
    let mut sabidos: HashMap<u64, Vec<Consejo>> = HashMap::new();
    let mut encargos: Vec<Trabajo> = Vec::new();
    loop {
        if encargos.is_empty() {
            let Ok(t) = pide.recv() else { return };
            encargos.push(t);
        }
        pide.try_iter().for_each(|t| apunta(&mut encargos, t));
        let Some(t) = encargos.pop() else { continue };
        if sabidos.len() > GUARDADOS {
            sabidos.clear();
        }
        let mut consejos = Vec::new();
        let mut faltan = Vec::new();
        for f in t.funciones.iter().filter_map(|n| t.modulo.find_function(n)) {
            let solo = recorta(&t.modulo, |n| n == f.name);
            let k = clave(&solo, f, t.hilos);
            match sabidos.get(&k) {
                Some(v) => consejos.extend(v.iter().map(|c| mueve(c, f, false)).filter(|c| vale_para_todos(&t.modulo, f, c))),
                None => faltan.push((f, k, solo)),
            }
        }
        let manda = |consejos: &Vec<Consejo>, fin| entrega(Resultado { uri: t.uri.clone(), n: t.n, consejos: consejos.clone(), fin });
        manda(&consejos, faltan.is_empty());
        if faltan.is_empty() {
            continue;
        }
        let mut nuevo = match pide.recv_timeout(REPOSO) {
            Ok(otro) => Some(otro),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        // Primero las que menos tardan.
        faltan.sort_by_key(|(_, _, m)| m.nodes.len());
        let quedan = faltan.len();
        let mut entregado = Instant::now();
        for (i, (f, k, solo)) in faltan.into_iter().enumerate() {
            nuevo = nuevo.or_else(|| pide.try_recv().ok());
            if nuevo.is_some() {
                break;
            }
            // Un fallo del compilador en una función no puede dejar sin consejos a las demás.
            let v = catch_unwind(AssertUnwindSafe(|| de_funcion(&solo, &f.name, t.hilos, maquina))).unwrap_or_default();
            sabidos.insert(k, v.iter().map(|c| mueve(c, f, true)).collect());
            consejos.extend(v.into_iter().filter(|c| vale_para_todos(&t.modulo, f, c)));
            if i + 1 == quedan || entregado.elapsed() > ENTREGA {
                manda(&consejos, i + 1 == quedan);
                entregado = Instant::now();
            }
        }
        if let Some(nuevo) = nuevo {
            // Lo ya calculado está guardado: al volver sigue por donde iba.
            encargos.insert(0, t);
            apunta(&mut encargos, nuevo);
        }
    }
}

/// Pedir que unas regiones no se solapen puede dejar sin verificar a quien llama, y eso no se ve
/// mirando solo la función.
fn vale_para_todos(m: &Module, f: &FnDecl, c: &Consejo) -> bool {
    if c.codigo != "A202" {
        return true;
    }
    let pide = c.operacion.iter().flat_map(|o| o.split("disjoint(").skip(1)).filter_map(|x| x.split_once(')')?.0.split_once(", "));
    let llaman = |n: &str| m.find_function(n).is_some_and(|g| g.name != f.name && llama(m, g).contains(&f.name));
    let mut con = recorta(m, |n| n == f.name || llaman(n));
    let Some(i) = con.functions.iter().position(|g| g.name == f.name) else { return true };
    con.functions[i].where_clauses.extend(pide.map(|(a, b)| WhereClause::Disjoint(a.into(), b.into())));
    !verify_functions(con, |g| llaman(&g.name)).has_errors()
}

/// Las líneas de un consejo, contadas desde su función o al revés.
fn mueve(c: &Consejo, f: &FnDecl, desde: bool) -> Consejo {
    let mut c = c.clone();
    c.span.line = if desde { c.span.line.wrapping_sub(f.span.line) } else { c.span.line.wrapping_add(f.span.line) };
    c
}

/// Cambia si cambia algo de lo que dependen los consejos, incluidas las distancias entre líneas.
fn clave(m: &Module, f: &FnDecl, hilos: u32) -> u64 {
    let mut h = DefaultHasher::new();
    (print_module(m), &f.name, hilos).hash(&mut h);
    format!("{:?}{:?}{:?}", m.schedules, m.graph_savings, m.approximations).hash(&mut h);
    for n in &m.nodes {
        (n.span.line.wrapping_sub(f.span.line), n.span.col).hash(&mut h);
    }
    h.finish()
}
