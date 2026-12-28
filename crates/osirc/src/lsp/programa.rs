//! Qué ficheros forman el programa de un documento. OSIR no tiene `import`: los junta `osir.json`
//! o quien compila. Si nadie lo dice, se buscan en la carpeta abierta los que definen lo que falta.
use super::texto::{Decl, declaraciones};
use crate::lineas::ficheros;
use crate::paquete::{self, Build, Threads};
use osir_core::Span;
use osir_core::parser::source::{Piece, PieceKind, pieces};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::{fs, io};

/// Un fichero dentro del texto unido.
#[derive(Debug, Clone)]
pub struct Parte {
    pub ruta: PathBuf,
    /// Cuántas líneas hay delante de la primera suya.
    desde: usize,
    lineas: usize,
    /// Sus funciones que otro fichero sustituye, que aquí se llaman `antes_…`.
    cambiadas: Vec<usize>,
}

/// Lo que recibe el compilador, y de dónde sale cada línea.
#[derive(Debug, Clone, Default)]
pub struct Programa {
    pub texto: String,
    pub recetas: String,
    /// Los hilos con los que se compila, si los fija su `osir.json`.
    pub hilos: Option<u32>,
    partes: Vec<Parte>,
    de_recetas: Vec<Parte>,
}

impl Programa {
    /// El fichero de una posición del compilador, y cuál es en él.
    pub fn donde(&self, receta: bool, s: Span) -> Option<(&Path, Span)> {
        let partes = if receta { &self.de_recetas } else { &self.partes };
        let p = partes.iter().find(|p| p.desde < s.line && s.line <= p.desde + p.lineas)?;
        let line = s.line - p.desde;
        let movido = if p.cambiadas.contains(&line) && s.col > 4 { ANTES.len() } else { 0 };
        Some((&p.ruta, Span { line, col: s.col - movido.min(s.col - 1) }))
    }

    /// La línea del texto unido donde está la `linea` de ese fichero.
    pub fn linea(&self, ruta: &Path, linea: usize) -> Option<usize> {
        self.partes.iter().find(|p| p.ruta == ruta).map(|p| p.desde + linea)
    }

    fn pon(texto: &mut String, partes: &mut Vec<Parte>, ruta: &Path, nuevo: &str, cambiadas: Vec<usize>) {
        let desde = texto.matches('\n').count();
        let lineas = nuevo.matches('\n').count() + 1;
        texto.push_str(nuevo);
        texto.push('\n');
        partes.push(Parte { ruta: ruta.to_path_buf(), desde, lineas, cambiadas });
    }
}

const ANTES: &str = "antes_";

/// Los ficheros de una biblioteca o de un programa de un `osir.json`.
#[derive(Debug)]
struct Unidad {
    fuentes: Vec<PathBuf>,
    /// Sus funciones sustituyen a las del mismo nombre de `fuentes`.
    sustituyen: Vec<PathBuf>,
    hilos: Threads,
}

/// Dónde se declara algo.
#[derive(Debug, Clone)]
struct Sitio {
    ruta: PathBuf,
    clase: &'static str,
    /// Es otra versión para algún programa: sola no define nada.
    sustituye: bool,
}

/// Lo que hay en la carpeta abierta.
pub struct Carpeta {
    raiz: PathBuf,
    unidades: Vec<Unidad>,
    fuentes: Vec<PathBuf>,
    /// En qué ficheros se declara cada nombre. Se mira la primera vez que hace falta.
    nombres: Option<HashMap<String, Vec<Sitio>>>,
}

/// Lo que dice el editor de un documento abierto, o lo que hay en el disco.
pub type Leer<'a> = &'a dyn Fn(&Path) -> Option<String>;

/// Una carpeta enorme no puede parar al editor.
const CARPETAS: usize = 20_000;

impl Carpeta {
    pub fn nueva(raiz: &Path) -> Self {
        let mut fuentes = Vec::new();
        let mut manifiestos = Vec::new();
        let mut quedan = VecDeque::from([raiz.to_path_buf()]);
        let mut vistas = 0;
        while let Some(dir) = quedan.pop_front() {
            vistas += 1;
            if vistas > CARPETAS {
                break;
            }
            let _ = anda(&dir, &mut quedan, &mut fuentes, &mut manifiestos);
        }
        fuentes.sort();
        let unidades = manifiestos.iter().flat_map(|m| unidades(m, raiz)).collect();
        Self { raiz: raiz.to_path_buf(), unidades, fuentes, nombres: None }
    }

    pub fn raiz(&self) -> &Path {
        &self.raiz
    }

    /// El programa del documento. `recetas` son las que ha pedido quien usa el editor.
    pub fn programa(&mut self, doc: &Path, recetas: &[PathBuf], leer: Leer) -> Programa {
        let texto = leer(doc).unwrap_or_default();
        let mut p = Programa::default();
        for r in recetas.iter().filter(|r| *r != doc) {
            Programa::pon(&mut p.recetas, &mut p.de_recetas, r, &leer(r).unwrap_or_default(), vec![]);
        }
        if doc.extension().is_some_and(|e| e == "osirlib") {
            for r in self.recetas_de(doc, &texto, leer) {
                Programa::pon(&mut p.recetas, &mut p.de_recetas, &r, &leer(&r).unwrap_or_default(), vec![]);
            }
            Programa::pon(&mut p.recetas, &mut p.de_recetas, doc, &texto, vec![]);
            p.texto = "module m v1\n".into();
            return p;
        }
        let Some(cabecera) = cabecera(&texto) else {
            // Sin su línea `module` no se puede juntar con nada, y el error es justo ese.
            Programa::pon(&mut p.texto, &mut p.partes, doc, &texto, vec![]);
            return p;
        };
        let tiene = |u: &&Unidad| u.fuentes.iter().chain(&u.sustituyen).any(|f| f == doc);
        // La más pequeña es la que menos tarda, y vale igual que las demás.
        let unidad = self.unidades.iter().filter(tiene).min_by_key(|u| u.fuentes.len() + u.sustituyen.len());
        p.hilos = unidad.and_then(|u| match u.hilos {
            Threads::Default => None,
            Threads::Fixed(n) => Some(n),
            Threads::Auto => Some(std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32)),
        });
        let partes: Vec<(PathBuf, String, Vec<usize>)> = match unidad {
            Some(u) if u.fuentes.len() + u.sustituyen.len() == 1 => vec![],
            Some(u) => de_unidad(u, doc, leer),
            None => self.que_faltan(doc, &texto, leer).into_iter().map(|(r, t)| (r, t, vec![])).chain([(doc.to_path_buf(), sin_cabecera(&texto), vec![])]).collect(),
        };
        if partes.len() < 2 {
            Programa::pon(&mut p.texto, &mut p.partes, doc, &texto, vec![]);
            return p;
        }
        p.texto = format!("{}\n", &texto[cabecera]);
        for (ruta, texto, cambiadas) in partes {
            Programa::pon(&mut p.texto, &mut p.partes, &ruta, &texto, cambiadas);
        }
        p
    }

    /// El mismo programa con las bibliotecas de recetas que declaran lo que usa, o `None` si no hay ninguna.
    pub fn con_recetas(&mut self, p: &Programa, leer: Leer) -> Option<Programa> {
        // Solo las usan los cálculos, no las funciones: mirar toda la carpeta por un corchete mal puesto se nota.
        let trozos = pieces(&p.texto).0;
        if declaraciones(&trozos).iter().all(|d| matches!(d.clase, "fn" | "type" | "foreign")) {
            return None;
        }
        let mut p = p.clone();
        let faltan: Vec<PathBuf> = self.recetas_de(Path::new(""), &p.texto, leer).into_iter()
            .filter(|r| !p.de_recetas.iter().any(|d| d.ruta == *r)).collect();
        for r in &faltan {
            Programa::pon(&mut p.recetas, &mut p.de_recetas, r, &leer(r)?, vec![]);
        }
        (!faltan.is_empty()).then_some(p)
    }

    /// Dónde se declara un nombre en cualquier fichero de la carpeta.
    pub fn declaran(&mut self, nombre: &str, leer: Leer) -> Vec<(PathBuf, Span)> {
        let sitios = self.nombres(leer).get(nombre).cloned().unwrap_or_default();
        sitios.into_iter().filter_map(|s| {
            let texto = leer(&s.ruta)?;
            let p = pieces(&texto).0;
            let n = declaraciones(&p).into_iter().find(|d| d.clase == s.clase && d.nombre.is_some_and(|n| p[n].text == nombre))?.nombre?;
            Some((s.ruta, p[n].at))
        }).collect()
    }

    fn nombres(&mut self, leer: Leer) -> &HashMap<String, Vec<Sitio>> {
        self.nombres.get_or_insert_with(|| {
            let mut out: HashMap<String, Vec<Sitio>> = HashMap::new();
            let otras: HashSet<&PathBuf> = self.unidades.iter().flat_map(|u| &u.sustituyen).collect();
            let normales: HashSet<&PathBuf> = self.unidades.iter().flat_map(|u| &u.fuentes).collect();
            for ruta in &self.fuentes {
                let Some(texto) = leer(ruta) else { continue };
                let sustituye = otras.contains(ruta) && !normales.contains(ruta);
                let p = pieces(&texto).0;
                for d in declaraciones(&p) {
                    if let Some(n) = d.nombre {
                        out.entry(p[n].text.to_string()).or_default().push(Sitio { ruta: ruta.clone(), clase: d.clase, sustituye });
                    }
                }
            }
            out
        })
    }

    /// Las bibliotecas `.osirlib` que declaran nombres que usa este texto, cada una detrás de las suyas.
    fn recetas_de(&mut self, doc: &Path, texto: &str, leer: Leer) -> Vec<PathBuf> {
        let nombres = self.nombres(leer);
        let mut out = Vec::new();
        // Las que se están mirando, para no dar vueltas.
        let mut vistas = HashSet::from([doc.to_path_buf()]);
        fn mira(texto: &str, nombres: &HashMap<String, Vec<Sitio>>, leer: Leer, vistas: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
            let p = pieces(texto).0;
            let propios: HashSet<&str> = declaraciones(&p).iter().filter_map(|d| d.nombre).map(|n| p[n].text).collect();
            let usa: HashSet<&str> = p.iter().filter(|x| x.kind == PieceKind::Word && !propios.contains(x.text)).map(|x| x.text).collect();
            let mut suyas: Vec<&PathBuf> = usa.iter().filter_map(|n| nombres.get(*n)).filter_map(|s| {
                let mut l = s.iter().filter(|s| s.ruta.extension().is_some_and(|e| e == "osirlib"));
                // Si la declaran varias no se sabe cuál es.
                l.next().filter(|_| l.next().is_none()).map(|s| &s.ruta)
            }).collect();
            suyas.sort();
            suyas.dedup();
            for r in suyas {
                if vistas.insert(r.clone()) {
                    mira(&leer(r).unwrap_or_default(), nombres, leer, vistas, out);
                    out.push(r.clone());
                }
            }
        }
        mira(texto, nombres, leer, &mut vistas, &mut out);
        out
    }

    /// De cada fichero que hace falta, solo las declaraciones que se usan, cada una en su línea.
    fn que_faltan(&mut self, doc: &Path, texto: &str, leer: Leer) -> Vec<(PathBuf, String)> {
        let p = pieces(texto).0;
        let propios: HashSet<&str> = declaraciones(&p).iter().filter_map(|d| d.nombre).map(|n| p[n].text).collect();
        let tipos = |n: &str, nombres: &HashMap<String, Vec<Sitio>>| nombres.get(n).is_some_and(|s| s.iter().any(|s| s.clase == "type"));
        let mut quedan: VecDeque<(String, PathBuf)> = llamadas(&p).filter(|n| !propios.contains(n)).map(|n| (n.to_string(), doc.to_path_buf())).collect();
        if quedan.is_empty() {
            return vec![];
        }
        let nombres = self.nombres(leer);
        quedan.extend(p.iter().filter(|x| x.kind == PieceKind::Word && !propios.contains(x.text) && tipos(x.text, nombres)).map(|x| (x.text.to_string(), doc.to_path_buf())));
        let mut hechos: HashSet<String> = propios.iter().map(|n| n.to_string()).collect();
        // De cada fichero, su texto, lo que se usa de él y a qué lleva cada declaración.
        type Usos = HashMap<String, Vec<String>>;
        let mut textos: HashMap<PathBuf, (String, HashSet<String>, Usos)> = HashMap::new();
        let mut orden = Vec::new();
        while let Some((nombre, desde)) = quedan.pop_front() {
            if hechos.contains(&nombre) {
                continue;
            }
            let Some(ruta) = nombres.get(&nombre).and_then(|s| elige(s, doc, &desde)) else { continue };
            if !textos.contains_key(&ruta) {
                let Some(t) = leer(&ruta) else { continue };
                let usos = usos(&t);
                orden.push(ruta.clone());
                textos.insert(ruta.clone(), (t, HashSet::new(), usos));
            }
            let (_, usados, usos) = textos.get_mut(&ruta).expect("acaba de entrar");
            quedan.extend(usos.remove(&nombre).unwrap_or_default().into_iter().map(|n| (n, ruta.clone())));
            usados.insert(nombre.clone());
            hechos.insert(nombre);
        }
        orden.into_iter().map(|r| {
            let (t, usados, _) = &textos[&r];
            let t = solo(t, usados);
            (r, t)
        }).collect()
    }
}

/// Lo que nombra cada declaración: a quién llama y qué usa de su propio fichero.
fn usos(texto: &str) -> HashMap<String, Vec<String>> {
    let p = pieces(texto).0;
    let todas = declaraciones(&p);
    let suyos: HashSet<&str> = todas.iter().filter_map(|d| d.nombre).map(|n| p[n].text).collect();
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for d in &todas {
        let Some(nombre) = d.nombre.map(|n| p[n].text) else { continue };
        let cuerpo = &p[d.desde..d.hasta];
        let mios = cuerpo.iter().filter(|x| x.kind == PieceKind::Word && suyos.contains(x.text)).map(|x| x.text);
        let usa: HashSet<&str> = mios.chain(llamadas(cuerpo)).filter(|n| *n != nombre).collect();
        let de = out.entry(nombre.to_string()).or_default();
        de.extend(usa.into_iter().map(str::to_string));
        de.sort();
    }
    out
}

/// Los nombres de las funciones a las que se llama: `call f`, `foreign.call "C" f` y `task.start<P>(f, …)`.
fn llamadas<'a>(p: &[Piece<'a>]) -> impl Iterator<Item = &'a str> {
    let palabra = |i: usize| p.get(i).filter(|x| x.kind == PieceKind::Word).map(|x| x.text);
    (0..p.len()).filter_map(move |i| match palabra(i)? {
        "call" => palabra(i + 1).or_else(|| palabra(i + 2).filter(|_| p[i + 1].kind == PieceKind::Text)),
        "start" if i > 1 && p[i - 2].is("task") => {
            let abre = (i..p.len().min(i + 12)).find(|&k| p[k].is("("))?;
            palabra(abre + 1)
        }
        _ => None,
    }).collect::<Vec<_>>().into_iter()
}

/// El fichero del que se toma un nombre que declaran varios: el mismo que lo usa, uno de la
/// carpeta, o el más cercano. Si no está claro, ninguno.
fn elige(sitios: &[Sitio], doc: &Path, desde: &Path) -> Option<PathBuf> {
    let mut rutas: Vec<&PathBuf> = sitios.iter().map(|s| &s.ruta).filter(|r| *r != doc && r.extension().is_some_and(|e| e == "osir")).collect();
    rutas.dedup();
    if let Some(r) = rutas.iter().find(|r| **r == desde) {
        return Some((*r).clone());
    }
    let normal = |r: &PathBuf| sitios.iter().any(|s| s.ruta == *r && !s.sustituye);
    if rutas.iter().any(|r| normal(r)) {
        rutas.retain(|r| normal(r));
    }
    // Cuántas carpetas hay que subir y bajar para llegar.
    let pasos = |r: &Path| {
        let (r, d): (Vec<_>, Vec<_>) = (r.parent().into_iter().flat_map(Path::components).collect(), doc.parent().into_iter().flat_map(Path::components).collect());
        r.len() + d.len() - 2 * r.iter().zip(&d).take_while(|(x, y)| x == y).count()
    };
    let cerca = rutas.iter().map(|r| pasos(r)).min()?;
    rutas.retain(|r| pasos(r) == cerca);
    // Una función de C es la misma se declare donde se declare.
    let de_c = sitios.iter().all(|s| s.clase == "foreign");
    match rutas[..] {
        [r] => Some(r.clone()),
        [r, ..] if de_c => Some(r.clone()),
        _ => None,
    }
}

fn anda(dir: &Path, quedan: &mut VecDeque<PathBuf>, fuentes: &mut Vec<PathBuf>, manifiestos: &mut Vec<PathBuf>) -> io::Result<()> {
    // Lo que genera una compilación repite las funciones de verdad. De `.gitignore` basta con los nombres sueltos.
    let ignora = fs::read_to_string(dir.join(".gitignore")).unwrap_or_default();
    let ignora: Vec<&str> = ignora.lines().map(|l| l.trim().trim_matches('/')).filter(|l| !l.is_empty()).collect();
    for e in fs::read_dir(dir)?.flatten() {
        let (nombre, tipo) = (e.file_name(), e.file_type()?);
        let nombre = nombre.to_string_lossy();
        if tipo.is_symlink() || nombre.starts_with('.') || matches!(&*nombre, "target" | "node_modules") || ignora.contains(&&*nombre) {
            continue;
        }
        if tipo.is_dir() {
            quedan.push_back(e.path());
        } else if nombre == paquete::FILE {
            manifiestos.push(e.path());
        } else if nombre.ends_with(".osir") || nombre.ends_with(".osirlib") {
            fuentes.push(e.path());
        }
    }
    Ok(())
}

fn unidades(manifiesto: &Path, raiz: &Path) -> Vec<Unidad> {
    let Some(dir) = manifiesto.parent() else { return vec![] };
    // Un manifiesto con un error no puede dejar sin nada a los demás ficheros.
    let Ok(p) = paquete::load_in(dir, raiz, "") else { return vec![] };
    let rutas = |v: &[PathBuf]| v.iter().map(|r| fs::canonicalize(dir.join(r)).unwrap_or_else(|_| dir.join(r))).collect();
    p.libraries.iter().map(|l| Unidad { fuentes: rutas(&l.sources), sustituyen: vec![], hilos: l.threads })
        .chain(p.programs.iter().filter_map(|p| match &p.build {
            Build::Osir { sources, overrides, threads, .. } => Some(Unidad { fuentes: rutas(sources), sustituyen: rutas(overrides), hilos: *threads }),
            _ => None,
        }))
        .collect()
}

/// Las partes de un programa, como las junta `osirc install` (con encadenado en orden de `overrides`).
fn de_unidad(u: &Unidad, doc: &Path, leer: Leer) -> Vec<(PathBuf, String, Vec<usize>)> {
    let texto = |r: &PathBuf| sin_cabecera(&leer(r).unwrap_or_default());
    let mut out: Vec<(PathBuf, String, Vec<usize>)> = u
        .fuentes
        .iter()
        .map(|r| (r.clone(), texto(r), vec![]))
        .collect();
    for (capa, r) in u.sustituyen.iter().enumerate() {
        let t_nuevo = texto(r);
        let p_nuevo = pieces(&t_nuevo).0;
        let cambia: HashSet<String> = declaraciones(&p_nuevo)
            .iter()
            .filter(|d| d.clase == "fn")
            .filter_map(|d| d.nombre)
            .map(|n| p_nuevo[n].text.to_string())
            .collect();
        if !cambia.is_empty() {
            let existentes: HashSet<String> = out
                .iter()
                .flat_map(|(_, t, _)| {
                    let p = pieces(t).0;
                    declaraciones(&p)
                        .iter()
                        .filter(|d| d.clase == "fn")
                        .filter_map(|d| d.nombre)
                        .map(|n| p[n].text.to_string())
                        .collect::<Vec<_>>()
                })
                .collect();
            let desplazar: Vec<(String, String)> = cambia
                .iter()
                .filter_map(|n| {
                    let viejo = format!("{ANTES}{n}");
                    existentes
                        .contains(&viejo)
                        .then(|| (viejo, format!("{ANTES}{capa}_{n}")))
                })
                .collect();
            for (_, t, lineas) in &mut out {
                for (de, a) in &desplazar {
                    if t.contains(de.as_str()) {
                        let p = pieces(t).0;
                        let pos: Vec<Range<usize>> = p
                            .iter()
                            .filter(|x| x.kind == PieceKind::Word && x.text == de)
                            .map(|x| x.start..x.end())
                            .collect();
                        for rng in pos.into_iter().rev() {
                            t.replace_range(rng, a);
                        }
                    }
                }
                let p = pieces(t).0;
                let sitios: Vec<(usize, usize)> = declaraciones(&p)
                    .iter()
                    .filter(|d| d.clase == "fn")
                    .filter_map(|d| d.nombre)
                    .filter(|&n| cambia.contains(p[n].text))
                    .map(|n| (p[n].start, p[n].at.line))
                    .collect();
                for (byte, _) in sitios.iter().rev() {
                    t.insert_str(*byte, ANTES);
                }
                lineas.extend(sitios.into_iter().map(|s| s.1));
            }
        }
        out.push((r.clone(), t_nuevo, vec![]));
    }
    debug_assert!(out.iter().any(|(r, ..)| r == doc));
    out
}

/// Los bytes de `module nombre v1`.
fn cabecera(texto: &str) -> Option<Range<usize>> {
    let p = pieces(texto).0;
    let m = p.iter().position(|x| x.kind != PieceKind::Comment)?;
    let v = p[m..].iter().take_while(|x| x.at.line == p[m].at.line).position(|x| {
        x.kind == PieceKind::Word && x.text.strip_prefix('v').is_some_and(|n| n.parse::<u32>().is_ok())
    })? + m;
    (p[m].is("module") && v > m + 1).then(|| p[m].start..p[v].end())
}

fn sin_cabecera(texto: &str) -> String {
    let mut t = texto.to_string();
    if let Some(r) = cabecera(texto) {
        borra(&mut t, r);
    }
    t
}

/// Cambia por espacios un trozo, sin mover ninguna línea ni columna.
fn borra(texto: &mut String, r: Range<usize>) {
    let blanco: String = texto[r.clone()].bytes().map(|b| if b == b'\n' { '\n' } else { ' ' }).collect();
    texto.replace_range(r, &blanco);
}

/// Un fichero con solo las declaraciones de esos nombres.
fn solo(texto: &str, usados: &HashSet<String>) -> String {
    let p = pieces(texto).0;
    let mut out = texto.to_string();
    let mut desde = 0;
    let usa = |d: &&Decl| d.nombre.is_some_and(|n| usados.contains(p[n].text));
    for d in declaraciones(&p).iter().filter(usa) {
        borra(&mut out, desde..p[d.desde].start);
        desde = p[d.hasta - 1].end();
    }
    borra(&mut out, desde..texto.len());
    out
}

/// Las recetas que se piden en la configuración, con las rutas de la carpeta abierta.
pub fn pedidas(raiz: &Path, recetas: &[String]) -> Vec<PathBuf> {
    recetas.iter().flat_map(|r| ficheros(Some(r)).into_iter().map(|f| raiz.join(f)).collect::<Vec<_>>()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn carpeta(ficheros: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let raiz = fs::canonicalize(dir.path()).unwrap();
        for (r, t) in ficheros {
            let r = raiz.join(r);
            fs::create_dir_all(r.parent().unwrap()).unwrap();
            fs::write(r, t).unwrap();
        }
        (dir, raiz)
    }

    fn leer(r: &Path) -> Option<String> {
        fs::read_to_string(r).ok()
    }

    #[test]
    fn junta_solo_lo_que_se_usa_y_cada_linea_sabe_de_donde_es() {
        let (_dir, raiz) = carpeta(&[
            ("a.osir", "; de a\nmodule a v1\nfn f() -> () {\n  call g()\n  return ()\n}\n"),
            ("b.osir", "module b v1\nfn otra() -> () { call x() }\nfn g() -> () {\n  call h()\n  return ()\n}\nfn h() -> () { return () }\nfn f() -> () { nada }\n"),
            ("lejos/c.osir", "module c v1\nfn g() -> () { }\n"),
        ]);
        let mut c = Carpeta::nueva(&raiz);
        let p = c.programa(&raiz.join("a.osir"), &[], &leer);
        let lineas: Vec<&str> = p.texto.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        assert_eq!(lineas, ["module a v1", "fn g() -> () {", "call h()", "return ()", "}", "fn h() -> () { return () }", "; de a", "fn f() -> () {", "call g()", "return ()", "}"]);
        for (i, l) in p.texto.lines().enumerate().skip(1).filter(|(_, l)| !l.trim().is_empty()) {
            let (ruta, s) = p.donde(false, Span { line: i + 1, col: 1 }).unwrap();
            assert_eq!(leer(ruta).unwrap().lines().nth(s.line - 1), Some(l));
        }
        assert_eq!(p.linea(&raiz.join("a.osir"), 3).and_then(|n| p.texto.lines().nth(n - 1)), Some("fn f() -> () {"));
    }

    #[test]
    fn los_programas_de_osir_json_van_enteros() {
        let (_dir, raiz) = carpeta(&[
            ("osir.json", r#"{"osir_package": 1, "name": "p", "programs": [{"name": "x", "osir": ["b.osir", "a.osir"], "overrides": ["c.osir"]}]}"#),
            ("a.osir", "module a v1\nfn f() -> () { call g() }\n"),
            ("b.osir", "module b v1\nfn g() -> () { }\nfn libre() -> () { }\n"),
            ("c.osir", "module c v1\nfn g() -> () { call antes_g() }\n"),
        ]);
        let mut c = Carpeta::nueva(&raiz);
        assert_eq!(c.unidades.len(), 1, "{:?}", paquete::load_in(&raiz, &raiz, ""));
        let p = c.programa(&raiz.join("b.osir"), &[], &leer);
        assert!(p.texto.starts_with("module b v1\n") && p.texto.contains("fn antes_g() -> () { }\nfn libre()") && p.texto.contains("fn g() -> () { call antes_g() }"));
        let linea = p.texto.lines().position(|l| l.contains("fn antes_g()")).unwrap() + 1;
        assert_eq!(p.donde(false, Span { line: linea, col: 10 }).unwrap(), (raiz.join("b.osir").as_path(), Span { line: 2, col: 4 }));
    }

    /// Los programas del repositorio que juntan sus guiones, sin ningún `osir.json` que lo diga.
    #[test]
    fn encuentra_lo_que_falta_en_el_repositorio() {
        let raiz = fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap();
        let mut c = Carpeta::nueva(&raiz);
        for doc in ["benchmarks/texto/reescribe.osir", "engine/qwen4_logits.osir", "examples/red/modelo_filas.osir", "examples/red/modelo_capas.osir"] {
            let p = c.programa(&raiz.join(doc), &[], &leer);
            let usa = pieces(&p.texto).0;
            let hay: HashSet<&str> = declaraciones(&usa).iter().filter_map(|d| d.nombre).map(|n| usa[n].text).collect();
            let faltan: Vec<&str> = llamadas(&usa).filter(|n| !hay.contains(n)).collect();
            assert!(faltan.is_empty(), "{doc}: {faltan:?} en {:?}", p.partes);
        }
    }

    #[test]
    fn recetas_y_sus_recetas() {
        let (_dir, raiz) = carpeta(&[
            ("a.osir", "module a v1\nspecialize f = plantilla(8)\n"),
            ("r.osirlib", "template plantilla(N) { tensor result using plan = x }\n"),
            ("s.osirlib", "schedule plan { parallel(2) }\n"),
        ]);
        let mut c = Carpeta::nueva(&raiz);
        let p = c.programa(&raiz.join("a.osir"), &[], &leer);
        assert!(p.recetas.is_empty());
        let q = c.con_recetas(&p, &leer).unwrap();
        assert!(q.recetas.starts_with("schedule plan") && q.recetas.contains("template plantilla"));
        assert_eq!(q.donde(true, Span { line: 1, col: 1 }).unwrap().0, raiz.join("s.osirlib"));
        assert!(c.con_recetas(&q, &leer).is_none());
    }
}
