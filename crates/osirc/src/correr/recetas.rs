//! Las recetas de `osirc run` como texto, función a función: qué usa un programa de ellas, y sus
//! firmas sin el cuerpo cuando ya están compiladas (spec/run.md §5). Solo decide qué se puede
//! ahorrar. Lo que no entiende se deja entero, y quien analiza y comprueba es el compilador.
use std::collections::{HashMap, HashSet};
use std::ops::Range;

enum Pieza<'a> {
    Palabra(&'a str),
    Abre,
    Cierra,
}

/// Las palabras y las llaves de un texto OSIR, y dónde acaba cada una. No cuentan ni los
/// comentarios ni las cadenas.
fn piezas(t: &str) -> impl Iterator<Item = (usize, Pieza<'_>)> {
    let b = t.as_bytes();
    let mut i = 0;
    // Lo que no es ASCII solo puede estar en un comentario o en una cadena.
    let parte = |c: &u8| c.is_ascii_alphanumeric() || *c == b'_';
    std::iter::from_fn(move || {
        while let Some(c) = b.get(i) {
            let desde = i;
            i += 1;
            match c {
                b';' => i += b[i..].iter().position(|c| *c == b'\n').unwrap_or(b.len() - i),
                b'"' => {
                    while let Some(c) = b.get(i) {
                        i += 1 + (*c == b'\\') as usize;
                        if *c == b'"' {
                            break;
                        }
                    }
                }
                b'{' => return Some((i, Pieza::Abre)),
                b'}' => return Some((i, Pieza::Cierra)),
                c if parte(c) => {
                    i += b[i..].iter().position(|c| !parte(c)).unwrap_or(b.len() - i);
                    return Some((i, Pieza::Palabra(&t[desde..i])));
                }
                _ => {}
            }
        }
        None
    })
}

fn palabras(t: &str) -> impl Iterator<Item = &str> {
    piezas(t).filter_map(|(_, p)| if let Pieza::Palabra(p) = p { Some(p) } else { None })
}

struct Funcion<'a> {
    nombre: &'a str,
    /// Desde `fn` hasta la llave que la cierra.
    texto: Range<usize>,
    /// Dónde empieza el cuerpo.
    cuerpo: usize,
}

/// Un texto OSIR partido en sus funciones y lo demás. Las que hay dentro de una plantilla van
/// con ella.
pub struct Partes<'a> {
    todo: &'a str,
    funciones: Vec<Funcion<'a>>,
    /// Si alguna nombra `io`.
    io: bool,
}

impl<'a> Partes<'a> {
    pub fn de(todo: &'a str) -> Partes<'a> {
        let mut funciones: Vec<Funcion> = vec![];
        let (mut hondo, mut abierta, mut io) = (0, None, false);
        for (fin, p) in piezas(todo) {
            match p {
                Pieza::Palabra("fn") if hondo == 0 && abierta.is_none() => abierta = Some((fin - 2, "", 0)),
                Pieza::Palabra(p) => {
                    io |= p == "io";
                    if let Some((_, nombre @ "", _)) = &mut abierta {
                        *nombre = p;
                    }
                }
                Pieza::Abre => {
                    if let (0, Some((_, _, cuerpo))) = (hondo, &mut abierta) {
                        *cuerpo = fin - 1;
                    }
                    hondo += 1;
                }
                Pieza::Cierra => {
                    hondo -= 1;
                    if hondo == 0 && let Some((desde, nombre, cuerpo)) = abierta.take() {
                        funciones.push(Funcion { nombre, texto: desde..fin, cuerpo });
                    }
                }
            }
        }
        Partes { todo, funciones, io }
    }

    /// Los trozos que no son funciones.
    fn resto(&self) -> impl Iterator<Item = &'a str> {
        let desde = std::iter::once(0).chain(self.funciones.iter().map(|f| f.texto.end));
        let hasta = self.funciones.iter().map(|f| f.texto.start).chain([self.todo.len()]);
        desde.zip(hasta).map(|(a, b)| &self.todo[a..b])
    }

    pub fn define(&self, nombre: &str) -> bool {
        self.funciones.iter().any(|f| f.nombre == nombre)
    }

    /// Si `programa` nombra alguna de sus funciones.
    pub fn usa(&self, programa: &str) -> bool {
        let nombres: HashSet<_> = palabras(programa).collect();
        self.funciones.iter().any(|f| nombres.contains(f.nombre))
    }

    /// Si solo tiene la cabecera del módulo y funciones.
    fn solo_funciones(&self) -> bool {
        let mut resto = self.resto();
        let codigo = |l: &'a str| l.split(';').next().unwrap_or("").split_whitespace();
        let cabecera: Vec<_> = resto.next().into_iter().flat_map(str::lines).flat_map(codigo).collect();
        matches!(cabecera[..], ["module", _, _]) && resto.flat_map(str::lines).flat_map(codigo).next().is_none()
    }

    /// El mismo texto con lo que `f` diga de cada función: entera, solo lo que va antes del cuerpo
    /// y un cuerpo vacío, o nada. Lo demás se queda si `con_resto`. No cambia ninguna línea de sitio.
    fn cambia(&self, con_resto: bool, f: impl Fn(&str) -> Queda) -> String {
        let mut s = String::with_capacity(self.todo.len());
        let quita = |s: &mut String, t: &str| s.extend(t.bytes().filter(|c| *c == b'\n').map(char::from));
        let mut resto = self.resto();
        let mut pon_resto = |s: &mut String| {
            let t = resto.next().unwrap_or("");
            if con_resto { s.push_str(t) } else { quita(s, t) }
        };
        pon_resto(&mut s);
        for x in &self.funciones {
            let t = &self.todo[x.texto.clone()];
            match f(x.nombre) {
                Queda::Entera => s.push_str(t),
                Queda::Firma => {
                    s.push_str(&self.todo[x.texto.start..x.cuerpo]);
                    s.push_str("{ return () }");
                    quita(&mut s, &self.todo[x.cuerpo..x.texto.end]);
                }
                Queda::Nada => quita(&mut s, t),
            }
            pon_resto(&mut s);
        }
        s
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Queda {
    Entera,
    Firma,
    Nada,
}

/// El programa y las recetas sin las funciones a las que no se llega desde `raiz` ni desde lo que no
/// es una función. `None` si no se quita ninguna.
pub fn sin_sobras(raiz: &str, programa: &str, recetas: &str) -> Option<[String; 2]> {
    let partes = [programa, recetas].map(Partes::de);
    let mut nombradas: HashSet<&str> = partes.iter().flat_map(Partes::resto).flat_map(palabras).chain([raiz]).collect();
    let mut faltan: Vec<_> = partes.iter().flat_map(|p| p.funciones.iter().map(|f| (f.nombre, &p.todo[f.texto.clone()]))).collect();
    loop {
        let (usadas, resto): (Vec<_>, _) = faltan.into_iter().partition(|f| nombradas.contains(f.0));
        faltan = resto;
        if usadas.is_empty() {
            break;
        }
        nombradas.extend(usadas.iter().flat_map(|f| palabras(f.1)));
    }
    let sobran: HashSet<_> = faltan.iter().map(|f| f.0).collect();
    let quita = |p: &Partes| p.cambia(true, |n| if sobran.contains(n) { Queda::Nada } else { Queda::Entera });
    (!sobran.is_empty()).then(|| [quita(&partes[0]), quita(&partes[1])])
}

/// Lo que hace falta de unas recetas ya compiladas, que por tanto pasaron todas las comprobaciones
/// con este mismo texto.
pub struct Firmas {
    pub recetas: String,
    /// Las que han perdido el cuerpo: solo se pueden llamar compiladas.
    pub sin_cuerpo: HashSet<String>,
}

/// De las funciones que el programa alcanza, solo la firma de las que `compilada` diga que se pueden
/// llamar, y enteras las demás. Para comprobar una llamada no hace falta más (spec/type-and-effect-rules.md §5).
/// `None` si el programa tiene algo más que funciones o si algún nombre es de los dos.
pub fn firmas(p: &Partes, recetas: &str, compilada: &dyn Fn(&str) -> bool) -> Option<Firmas> {
    if !p.solo_funciones() {
        return None;
    }
    let r = Partes::de(recetas);
    // Cada una sin su `fn` ni su nombre, para ver a quién más nombra.
    let sin_nombre = |f: &Funcion| recetas[f.texto.clone()].split_once(f.nombre).map_or("", |x| x.1);
    let por_nombre: HashMap<_, _> = r.funciones.iter().map(|f| (f.nombre, sin_nombre(f))).collect();
    let resto: HashSet<_> = r.resto().flat_map(palabras).collect();
    let de_los_dos = p.funciones.iter().any(|f| por_nombre.contains_key(f.nombre) || resto.contains(f.nombre));
    // Una función compilada con `io.*` tiene su propia entrada y salida pendiente.
    let mut con_io = HashMap::from([("io", true)]);
    let mut usa_io = |n| r.io && usa_io(n, &por_nombre, &mut con_io);
    if por_nombre.len() < r.funciones.len()
        || de_los_dos
        || ["type", "foreign"].iter().any(|p| resto.contains(p))
        || resto.iter().any(|p| usa_io(p))
    {
        return None;
    }
    let mut quedan = HashMap::new();
    let mut por_ver: Vec<&str> = palabras(p.todo).collect();
    while let Some(n) = por_ver.pop() {
        let Some((n, t)) = por_nombre.get_key_value(n).filter(|x| !quedan.contains_key(x.0)) else { continue };
        if compilada(n) && !usa_io(n) {
            quedan.insert(*n, Queda::Firma);
        } else {
            quedan.insert(*n, Queda::Entera);
            por_ver.extend(palabras(t));
        }
    }
    let sin_cuerpo = quedan.iter().filter(|x| *x.1 == Queda::Firma).map(|x| x.0.to_string()).collect();
    let recetas = r.cambia(false, |n| quedan.get(n).copied().unwrap_or(Queda::Nada));
    Some(Firmas { recetas, sin_cuerpo })
}

/// Si la función `n` nombra `io`, o a otra que lo nombra. De una recursiva se dice que sí.
fn usa_io<'a>(n: &'a str, por_nombre: &HashMap<&'a str, &'a str>, con_io: &mut HashMap<&'a str, bool>) -> bool {
    if let Some(x) = con_io.get(n) {
        return *x;
    }
    let Some(t) = por_nombre.get(n) else { return false };
    con_io.insert(n, true);
    let x = palabras(t).any(|p| usa_io(p, por_nombre, con_io));
    con_io.insert(n, x);
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECETAS: &str = r#"
; fn comentada() { }
fn suma(a: u64<wrap>) -> (r: u64<wrap>)
where nada
{
  %t = texto("} fn falsa( { \" ; ") ; }
  { %x = resta(a) }
}
fn resta(a: u64<wrap>) -> (r: u64<wrap>) { return (a) } fn pegada() -> () { return () }
template molde(N) {
fn result() -> () { resta(N) }
}
specialize de_molde = molde(3)
fn escribe(w: st<world>) -> (w': st<world>) { io.write(w) }
fn por_escribe(w: st<world>) -> (w': st<world>) { escribe(w) }
"#;

    fn de(principal: &str) -> Option<(String, Vec<String>)> {
        let p = format!("module a.b v1 ; type\n{principal}");
        let f = firmas(&Partes::de(&p), RECETAS, &|n| n != "resta")?;
        assert_eq!(f.recetas.lines().count(), RECETAS.lines().count(), "las líneas no se mueven");
        let mut n: Vec<_> = f.sin_cuerpo.into_iter().collect();
        n.sort();
        Some((f.recetas.split_whitespace().collect::<Vec<_>>().join(" "), n))
    }

    #[test]
    fn parte_un_texto_en_funciones() {
        let p = Partes::de(RECETAS);
        let n: Vec<_> = p.funciones.iter().map(|f| f.nombre).collect();
        assert_eq!(n, ["suma", "resta", "pegada", "escribe", "por_escribe"]);
        assert!(p.define("pegada") && !p.define("result") && !p.define("falsa"));
        assert!(p.usa("call suma(1)") && !p.usa("call sum(1) ; suma"));
        assert_eq!(p.cambia(true, |_| Queda::Entera), RECETAS);
        // A medias o vacío no falla.
        for i in (0..=RECETAS.len()).filter(|i| RECETAS.is_char_boundary(*i)) {
            assert_eq!(Partes::de(&RECETAS[..i]).cambia(true, |_| Queda::Entera), RECETAS[..i]);
        }
    }

    #[test]
    fn quita_solo_las_que_nadie_nombra() {
        let p = "module a v1\nfn main() { por_escribe() }\nfn otra() { suma() }";
        let [q, r] = sin_sobras("main", p, RECETAS).unwrap();
        assert_eq!(q, "module a v1\nfn main() { por_escribe() }\n");
        // La plantilla nombra a `resta`.
        let quedan = |t: &str| Partes::de(t).funciones.iter().map(|f| f.nombre.to_string()).collect::<Vec<_>>();
        assert_eq!(quedan(&r), ["resta", "escribe", "por_escribe"]);
        assert!(r.contains("specialize de_molde"));
        let [q, r] = sin_sobras("otra", p, RECETAS).unwrap();
        assert_eq!((quedan(&q), quedan(&r)), (vec!["otra".to_string()], vec!["suma".to_string(), "resta".to_string()]));
        // Una política nombra a su función.
        let p = "module a v1\nfn f() { }\nfn g() { }\nschedule s { } optimize g using s";
        assert_eq!(sin_sobras("f", p, ""), None);
        assert_eq!(sin_sobras("f", "fn f() { suma pegada por_escribe }", RECETAS), None);
    }

    #[test]
    fn deja_la_firma_de_las_compiladas() {
        let (r, n) = de("fn main() { suma(1) }").unwrap();
        assert_eq!((r.as_str(), n), ("fn suma(a: u64<wrap>) -> (r: u64<wrap>) where nada { return () }", vec!["suma".to_string()]));
        // `resta` no se puede llamar compilada.
        let (r, n) = de("fn main() { resta(1) }").unwrap();
        assert_eq!((r.as_str(), n.len()), ("fn resta(a: u64<wrap>) -> (r: u64<wrap>) { return (a) }", 0));
        // La entrada y salida va siempre con su cuerpo.
        let (r, n) = de("fn main() { por_escribe(w) }").unwrap();
        assert!(r.contains("io.write(w)") && r.contains("{ escribe(w) }") && n.is_empty(), "{r}");
        assert_eq!(de("fn main() { }").unwrap(), (String::new(), vec![]));
    }

    #[test]
    fn ante_la_duda_se_hace_entero() {
        // Algo más que funciones, y nombres que ya están en las recetas.
        for p in ["type T = record { }", "schedule s { }", "fn main() { } optimize main using s", "fn suma() { }", "fn de_molde() { }"] {
            assert!(de(p).is_none(), "{p}");
        }
        let f = |r: &str| firmas(&Partes::de("module a v1\nfn main() { }"), r, &|_| true).is_some();
        assert!(f("fn a() { }\nfn b() { }"));
        assert!(!f("fn a() { }\nfn a() { }"));
        assert!(!f("type T = record { }\nfn a() { }"));
        assert!(!f("template t(N) {\nfn result() { a() }\n}\nfn a() { io.close(0) }"));
    }
}
