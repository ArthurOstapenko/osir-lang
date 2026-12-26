//! `osirc fmt`: la sangría y los espacios de un programa (spec/editores.md).
//!
//! No parte ni junta líneas y no quita nada: los símbolos y los comentarios que salen son los que
//! entran, y se comprueba antes de escribir. Compilar un programa ya puesto en limpio da lo mismo.
use osir_core::parser::ParseError;
use osir_core::parser::source::{Piece, PieceKind, pieces};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::{fs, io};

/// Lo que va en una línea: sus símbolos, y el comentario del final si lo tiene.
struct Linea<'a> {
    piezas: Vec<Piece<'a>>,
    /// Antes había alguna línea en blanco.
    aparte: bool,
}

impl<'a> Linea<'a> {
    /// El primer símbolo que no es un comentario.
    fn manda(&self) -> Option<Piece<'a>> {
        self.piezas.iter().find(|p| p.kind != PieceKind::Comment).copied()
    }
}

/// El programa puesto en limpio.
pub fn formatea(src: &str) -> Result<String, ParseError> {
    let mut antes = una_vez(src)?;
    // Quitar un espacio puede deshacer una columna que se había respetado. Cada vuelta solo quita
    // espacios, así que acaba.
    loop {
        let ahora = una_vez(&antes)?;
        if ahora == antes {
            break;
        }
        antes = ahora;
    }
    let iguales = |a: &str, b: &str| {
        let (a, b) = (pieces(a).0, pieces(b).0);
        a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x.kind, x.text) == (y.kind, y.text))
    };
    if !iguales(src, &antes) {
        return Err(ParseError { message: "internal error: formatting would change the program".into(), span: Default::default() });
    }
    Ok(antes)
}

fn una_vez(src: &str) -> Result<String, ParseError> {
    let (piezas, error) = pieces(src);
    if let Some(e) = error {
        return Err(e);
    }
    empareja(&piezas)?;
    let lineas = en_lineas(src, &piezas);
    let mut out = String::with_capacity(src.len());
    let mut nivel = Nivel::default();
    for (i, l) in lineas.iter().enumerate() {
        if l.aparte && i > 0 {
            out.push('\n');
        }
        let sangria = nivel.sangria(l, &lineas[i + 1..]);
        out.extend(std::iter::repeat_n(' ', sangria));
        for (k, p) in l.piezas.iter().enumerate() {
            if k > 0 {
                let hay = p.start - l.piezas[k - 1].end();
                let n = if hay >= 2 && en_columna(&lineas, i, p.at.col, p.kind) { hay } else { hueco(&l.piezas, k, hay) };
                out.extend(std::iter::repeat_n(' ', n));
            }
            out.push_str(p.text);
        }
        out.push('\n');
        nivel.avanza(l, sangria);
    }
    Ok(out)
}

/// Sin los corchetes emparejados no se sabe a qué nivel está cada línea.
fn empareja(piezas: &[Piece]) -> Result<(), ParseError> {
    let mut abiertos: Vec<&Piece> = Vec::new();
    for p in piezas.iter().filter(|p| p.kind == PieceKind::Symbol) {
        match p.text {
            "(" | "[" | "{" => abiertos.push(p),
            ")" | "]" | "}" => {
                let bien = abiertos.pop().is_some_and(|a| matches!((a.text, p.text), ("(", ")") | ("[", "]") | ("{", "}")));
                if !bien {
                    return Err(ParseError { message: format!("unmatched `{}`", p.text), span: p.at });
                }
            }
            _ => {}
        }
    }
    match abiertos.pop() {
        Some(a) => Err(ParseError { message: format!("`{}` is never closed", a.text), span: a.at }),
        None => Ok(()),
    }
}

fn en_lineas<'a>(src: &str, piezas: &[Piece<'a>]) -> Vec<Linea<'a>> {
    let mut lineas: Vec<Linea> = Vec::new();
    let mut fin = 0;
    for p in piezas {
        let saltos = src[fin..p.start].matches('\n').count();
        fin = p.end();
        match lineas.last_mut() {
            Some(l) if saltos == 0 => l.piezas.push(*p),
            _ => lineas.push(Linea { piezas: vec![*p], aparte: saltos > 1 }),
        }
    }
    lineas
}

/// ¿Empieza algo en esa misma columna en la línea de al lado? Entonces el autor lo ha puesto en
/// columna, y se respeta.
fn en_columna(lineas: &[Linea], i: usize, col: usize, kind: PieceKind) -> bool {
    let comentario = kind == PieceKind::Comment;
    let lado = |l: &Linea| {
        l.piezas.windows(2).any(|w| {
            w[1].at.col == col && w[0].end() < w[1].start && (w[1].kind == PieceKind::Comment) == comentario
        })
    };
    i > 0 && !lineas[i].aparte && lado(&lineas[i - 1]) || lineas.get(i + 1).is_some_and(|l| !l.aparte && lado(l))
}

#[derive(Default)]
struct Nivel {
    /// La sangría de lo que va dentro de cada corchete abierto, y la de la línea en que se abrió.
    abiertos: Vec<(usize, usize)>,
    /// Dónde van las líneas que siguen a `where`, hasta la llave.
    donde: Option<usize>,
    /// La línea anterior deja algo a medias.
    sigue: bool,
}

impl Nivel {
    fn sangria(&self, l: &Linea, resto: &[Linea]) -> usize {
        // Un comentario solo va como la línea a la que acompaña.
        let primera = l.manda();
        if primera.is_some_and(|p| matches!(p.text, ")" | "]" | "}") && p.kind == PieceKind::Symbol) {
            return self.abiertos.last().map_or(0, |a| a.1);
        }
        // `;@file` lo leen otras herramientas y tiene que empezar la línea.
        if l.piezas[0].text.starts_with(crate::lineas::MARCA.trim_end()) {
            return 0;
        }
        let dentro = self.abiertos.last().map_or(0, |a| a.0);
        let texto = primera.or_else(|| resto.iter().find_map(Linea::manda));
        if let Some(d) = self.donde {
            return if texto.is_some_and(|p| p.is("{")) { 0 } else { d };
        }
        let continua = primera.is_some_and(|p| {
            self.sigue && !p.is("{") || matches!(p.text, "->" | "|" | "&" | "=" | "==" | "!=" | "<=" | ">=" | "," | ":") && p.kind == PieceKind::Symbol
        });
        if continua { dentro + 2 } else { dentro }
    }

    fn avanza(&mut self, l: &Linea, sangria: usize) {
        for (i, p) in l.piezas.iter().enumerate() {
            match p.kind {
                PieceKind::Symbol => match p.text {
                    "(" | "[" | "{" => {
                        if p.text == "{" {
                            self.donde = None;
                        }
                        // Lo de una plantilla se escribe a la altura de cualquier otra declaración.
                        let plantilla = p.text == "{" && self.abiertos.is_empty() && l.piezas[0].is("template");
                        self.abiertos.push((if plantilla { 0 } else { sangria + 2 }, sangria));
                    }
                    ")" | "]" | "}" => {
                        self.abiertos.pop();
                    }
                    _ => {}
                },
                PieceKind::Word if p.text == "where" && self.abiertos.is_empty() => {
                    let solo = l.piezas.get(i + 1).is_none_or(|s| s.kind == PieceKind::Comment);
                    self.donde = Some(if solo { 2 } else { sangria + 6 });
                }
                _ => {}
            }
        }
        let ultima = l.piezas.iter().rev().find(|p| p.kind != PieceKind::Comment);
        if let Some(u) = ultima {
            self.sigue = u.kind == PieceKind::Symbol && matches!(u.text, "=" | "&" | "->" | "==" | "!=" | "<=" | ">=");
        }
    }
}

/// Cuántos espacios van delante del símbolo `k` de una línea, si había `hay`. Donde el mismo
/// símbolo se escribe de las dos formas (`<` de un tipo o de una comparación, `|` de los nombres de
/// un bucle o de una condición) se queda como estaba, con un espacio como mucho.
fn hueco(linea: &[Piece], k: usize, hay: usize) -> usize {
    use PieceKind::*;
    let (a, b) = (&linea[k - 1], &linea[k]);
    if b.kind == Comment {
        return hay.max(1);
    }
    let (x, y) = (if a.kind == Symbol { a.text } else { "" }, if b.kind == Symbol { b.text } else { "" });
    let como_estaba = hay.min(1);
    // `%a = …` y `(%a, %b) = …`. Lo demás con `=`, como `tile = 8` y `ulp=4`, tiene las dos formas.
    let da_nombre = |i: usize| linea[i].is("=") && i > 0 && (linea[i - 1].kind == Value || linea[i - 1].is(")"));
    if da_nombre(k) || da_nombre(k - 1) {
        return 1;
    }
    match (x, y) {
        ("{", "}") | ("=", "{") => como_estaba,
        (_, "," | ")" | "]") | ("(" | "[" | "!", _) => 0,
        ("," | "->" | "==" | "!=" | "<=" | ">=" | "&" | "}" | "{", _) => 1,
        (_, "->" | "==" | "!=" | "<=" | ">=" | "&" | "{" | "}") => 1,
        ("." | "..", _) | (_, "." | "..") => como_estaba,
        _ if matches!(a.kind, Word | Value | Number | Text) && matches!(b.kind, Word | Value | Number | Text) => 1,
        _ => como_estaba,
    }
}

/// Los `.osir` y `.osirlib` de lo que se pide: un fichero va tal cual, y de una carpeta, todos.
fn ficheros(pedidos: &[&str]) -> io::Result<Vec<PathBuf>> {
    fn anda(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
        let mut dentro: Vec<_> = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?.into_iter().map(|e| e.path()).collect();
        dentro.sort();
        for p in dentro {
            let nombre = p.file_name().unwrap_or_default().to_string_lossy();
            if p.is_symlink() || nombre.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                if !matches!(&*nombre, "target" | "node_modules") {
                    anda(&p, out)?;
                }
            } else if p.extension().is_some_and(|e| e == "osir" || e == "osirlib") {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for p in pedidos {
        let p = Path::new(p);
        if p.is_dir() { anda(p, &mut out)? } else { out.push(p.to_path_buf()) }
    }
    Ok(out)
}

/// `osirc fmt`: el código de salida.
pub fn ejecutar(pedidos: &[&str], comprobar: bool, entrada: bool) -> i32 {
    let mal = |ruta: &str, e: ParseError| eprintln!("{ruta}:{}:{}: {}", e.span.line, e.span.col, e.message);
    if entrada {
        let mut src = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut src) {
            eprintln!("fmt: {e}");
            return 1;
        }
        return match formatea(&src) {
            Ok(t) if comprobar => i32::from(t != src),
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => {
                mal("<stdin>", e);
                1
            }
        };
    }
    let rutas = match ficheros(pedidos) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("fmt: {e}");
            return 1;
        }
    };
    let mut codigo = 0;
    for ruta in rutas {
        let nombre = ruta.display().to_string();
        let src = match fs::read_to_string(&ruta) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{nombre}: {e}");
                codigo = 1;
                continue;
            }
        };
        match formatea(&src) {
            Ok(t) if t == src => {}
            Ok(_) if comprobar => {
                println!("{nombre}");
                codigo = 1;
            }
            Ok(t) => {
                if let Err(e) = fs::write(&ruta, t) {
                    eprintln!("{nombre}: {e}");
                    codigo = 1;
                }
            }
            Err(e) => {
                mal(&nombre, e);
                codigo = 1;
            }
        }
    }
    codigo
}

#[cfg(test)]
mod tests {
    use super::*;

    fn igual(antes: &str, despues: &str) {
        assert_eq!(formatea(antes).unwrap(), despues);
        assert_eq!(formatea(despues).unwrap(), despues);
    }

    #[test]
    fn sangria_y_espacios() {
        igual(
            "\n\nmodule m v1\n\n\n\nfn f<R,S>(x:slice<R, shr, u64<wrap>>,\n sy :st<S>)\n-> (sy' : st<S>)\nwhere disjoint(R,S),\nlen(x)==4\n{\n; uno\n    %a=u64.add<wrap>( 1:u64<wrap> , %b )   ;dos \t\n\t(%s1,%s2)=gamma(%c,then={\nyield (%a, %b)\n    },else={yield (%b,%a)})\r\n  ; tres\n}",
            "module m v1\n\nfn f<R, S>(x:slice<R, shr, u64<wrap>>,\n  sy :st<S>)\n  -> (sy' : st<S>)\nwhere disjoint(R, S),\n      len(x) == 4\n{\n  ; uno\n  %a = u64.add<wrap>(1:u64<wrap>, %b)   ;dos\n  (%s1, %s2) = gamma(%c, then={\n    yield (%a, %b)\n  }, else={ yield (%b, %a) })\n  ; tres\n}\n",
        );
    }

    #[test]
    fn respeta_las_columnas_y_las_marcas() {
        igual(
            "module m v1\nfn f(\n    query:  slice<R_q,   shr, f32<ieee754>>,\n    db:     slice<R_db,  shr, f32<ieee754>>,\n    dim:   u64<wrap>\n) -> ()\nwhere\ndisjoint(A, B)\n{\n;@file otro.osir 2\nreturn ()\n}\nschedule nada {}\ntemplate t(N) {\nfn g() -> ()\n{\nreturn ()\n}\n}\n",
            "module m v1\nfn f(\n  query:  slice<R_q,   shr, f32<ieee754>>,\n  db:     slice<R_db,  shr, f32<ieee754>>,\n  dim: u64<wrap>\n) -> ()\nwhere\n  disjoint(A, B)\n{\n;@file otro.osir 2\n  return ()\n}\nschedule nada {}\ntemplate t(N) {\nfn g() -> ()\n{\n  return ()\n}\n}\n",
        );
    }

    #[test]
    fn no_toca_lo_que_no_entiende() {
        let sitio = |s: &str| formatea(s).map_err(|e| (e.span.line, e.span.col)).unwrap_err();
        assert_eq!(sitio("module m v1\nfn f() -> () {\n"), (2, 14));
        assert_eq!(sitio("module m v1\n)"), (2, 1));
        assert_eq!(sitio("module m v1\n(]"), (2, 2));
        assert_eq!(sitio("module m v1 ñ"), (1, 13));
        igual("", "");
    }

    /// Todos los programas del repositorio, tal como están y con los espacios revueltos.
    #[test]
    fn los_programas_del_repositorio_siguen_siendo_los_mismos() {
        let raiz = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
        let dirs: Vec<String> = ["examples", "lib", "benchmarks", "docs", "engine"].iter().map(|d| format!("{raiz}/{d}")).collect();
        let rutas = ficheros(&dirs.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
        // Cada carpeta de la distribución pública aporta programas al corpus.
        for dir in &dirs {
            assert!(rutas.iter().any(|p| p.starts_with(dir) && p.is_file()), "{dir}");
        }
        assert!(rutas.len() >= 154, "{}", rutas.len());
        std::thread::scope(|s| {
            for parte in rutas.chunks(rutas.len().div_ceil(8)) {
                s.spawn(move || parte.iter().for_each(|r| comprueba(r)));
            }
        });
    }

    fn comprueba(ruta: &Path) {
        let src = fs::read_to_string(ruta).unwrap();
        let limpio = formatea(&src).unwrap_or_else(|e| panic!("{}: {e}", ruta.display()));
        assert_eq!(formatea(&limpio).unwrap(), limpio, "{}", ruta.display());
        let ir = |s: &str| osir_core::parse_module(s).map(|m| osir_core::print_module(&m)).map_err(|e| e.message);
        assert_eq!(ir(&src), ir(&limpio), "{}", ruta.display());
        // Con otros espacios, y las mismas líneas, los símbolos siguen siendo los que eran.
        let (mut revuelto, mut n) = (String::new(), src.len());
        for l in src.lines() {
            for p in pieces(l).0 {
                n = n.wrapping_mul(6364136223846793005).wrapping_add(1);
                revuelto.extend(std::iter::repeat_n([' ', '\t'][n >> 60 & 1], 1 + (n >> 33) % 4));
                revuelto.push_str(p.text);
            }
            revuelto.push('\n');
        }
        let textos = |s: &str| pieces(s).0.iter().map(|p| p.text.to_string()).collect::<Vec<_>>();
        // Un texto de varias líneas no se puede leer línea a línea.
        if textos(&revuelto) == textos(&src) {
            let otra = formatea(&revuelto).unwrap();
            assert_eq!(formatea(&otra).unwrap(), otra, "{}", ruta.display());
        }
    }
}
