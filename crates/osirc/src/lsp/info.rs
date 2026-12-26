//! Qué es lo que hay debajo del cursor, y dónde se declara.
use super::analisis::{Analisis, Region};
use super::arreglos::fin_operacion;
use super::texto::{Decl, Origen, Texto, comentario, declaraciones, origenes, pieza_en};
use osir_core::parser::source::{Piece, PieceKind, pieces};
use osir_core::record::{c_layout, c_offset};
use osir_core::*;
use std::fmt::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// El documento, leído hasta el símbolo que interesa.
pub struct Cursor<'a> {
    doc: &'a Path,
    fuente: &'a str,
    p: Vec<Piece<'a>>,
    origenes: Vec<Option<Origen>>,
    decls: Vec<Decl>,
    i: usize,
}

/// Un sitio de otro fichero, o de este.
pub struct Declarada {
    pub ruta: PathBuf,
    pub nombre: Span,
    /// Lo que se enseña de ella: hasta su llave, o entera si es corta.
    firma: String,
    comentario: String,
    clase: &'static str,
}

impl<'a> Cursor<'a> {
    pub fn en(doc: &'a Path, t: &'a Texto, byte: usize) -> Option<Self> {
        let p = pieces(&t.texto).0;
        let i = pieza_en(&p, byte)?;
        Some(Self { doc, fuente: &t.texto, origenes: origenes(&p), decls: declaraciones(&p), p, i })
    }

    pub fn rango(&self) -> Range<usize> {
        self.p[self.i].start..self.p[self.i].end()
    }

    fn texto(&self, i: usize) -> &'a str {
        self.p.get(i).map_or("", |x| x.text)
    }

    fn decl(&self) -> Option<&Decl> {
        self.decls.iter().find(|d| d.desde <= self.i && self.i < d.hasta)
    }

    /// `fn` de la función donde está el cursor, que en una plantilla va dentro.
    fn fn_(&self) -> Option<usize> {
        let d = self.decl()?;
        match d.clase {
            "template" => (d.desde..d.hasta).find(|&k| self.p[k].is("{")).map(|k| k + 1).filter(|&k| self.texto(k) == "fn"),
            _ => Some(d.desde),
        }
    }

    fn funcion(&self, a: &Analisis) -> Option<String> {
        a.funcion(self.doc, self.p[self.fn_()?].at).map(|f| f.name.clone())
    }

    /// Dónde se da nombre a este valor.
    fn origen(&self) -> Option<Origen> {
        self.origenes[self.i]
    }

    /// Todas las veces que se escribe el mismo valor, parámetro o región.
    pub fn iguales(&self) -> Vec<Range<usize>> {
        let quienes: Vec<usize> = if let Some(o) = self.origen() {
            (0..self.p.len()).filter(|&k| self.origenes[k].is_some_and(|x| x.nombre == o.nombre)).collect()
        } else if let Some(d) = self.decl()
            && self.nombre().is_some_and(|n| self.en_la_cabecera(n).is_some())
        {
            (d.desde..d.hasta).filter(|&k| self.p[k].kind == PieceKind::Word && self.p[k].text == self.texto(self.i)).collect()
        } else {
            vec![]
        };
        quienes.into_iter().map(|k| self.p[k].start..self.p[k].end()).collect()
    }

    /// El símbolo de la cabecera que declara este parámetro o esta región.
    fn en_la_cabecera(&self, nombre: &str) -> Option<usize> {
        let (desde, d) = (self.fn_()?, self.decl()?);
        let llave = (desde..d.hasta).find(|&k| self.p[k].is("{")).unwrap_or(d.hasta);
        // `<A, B>` pegado al nombre, y luego `(a: …, b: …)`.
        let regiones = (desde + 2..llave).find(|&k| self.p[k].is("(")).unwrap_or(llave);
        let declara = |k: usize| matches!(self.texto(k - 1), "<" | "(" | ",") && (k < regiones || self.texto(k + 1) == ":");
        (desde + 2..llave).find(|&k| self.p[k].kind == PieceKind::Word && self.p[k].text == nombre && declara(k))
    }

    /// `io.read_some`, si el cursor está en cualquiera de sus partes.
    fn con_puntos(&self) -> String {
        let (mut a, mut b) = (self.i, self.i);
        let palabra = |k: usize| self.p.get(k).is_some_and(|x| x.kind == PieceKind::Word);
        while a >= 2 && self.texto(a - 1) == "." && palabra(a - 2) {
            a -= 2;
        }
        while self.texto(b + 1) == "." && palabra(b + 2) {
            b += 2;
        }
        self.p[a..=b].iter().map(|x| x.text).collect()
    }

    pub fn explica(&self, a: Option<&mut Analisis>) -> Option<String> {
        let x = self.p[self.i];
        match x.kind {
            PieceKind::Value => self.valor(a?),
            PieceKind::Word => self.palabra(a),
            _ => None,
        }
    }

    fn valor(&self, a: &mut Analisis) -> Option<String> {
        let nombre = self.texto(self.i);
        let d = self.decl()?;
        if d.clase == "quantities" {
            let funcion = self.texto(d.nombre?);
            // El informe solo trae las operaciones. Una entrada lleva su unidad donde se declara.
            return a.unidades(funcion).and_then(|r| unidades(&r, nombre)).or_else(|| {
                let i = self.origen()?.operacion;
                Some(codigo(&self.fuente[self.p[i].start..self.p[fin_operacion(&self.p, i) - 1].end()]))
            });
        }
        let o = self.origen()?;
        let funcion = self.funcion(a)?;
        let ty = a.tipo(self.doc, &funcion, nombre, self.p[o.operacion].at, o.interior)?;
        Some(con_tipo(a, &funcion, nombre, &ty))
    }

    fn palabra(&self, mut a: Option<&mut Analisis>) -> Option<String> {
        let nombre = self.texto(self.i);
        let con_puntos = self.con_puntos();
        let suelta = con_puntos == nombre;
        let antes = self.texto(self.i.wrapping_sub(1));
        if let Some(a) = a.as_deref_mut()
            && let Some(funcion) = self.funcion(a)
            && antes != "call"
            && antes != "."
        {
            let f = a.modulo.as_ref().and_then(|m| m.find_function(&funcion))?;
            if let Some((_, ty)) = f.params.iter().find(|(n, _)| n == nombre) {
                let ty = ty.clone();
                return Some(con_tipo(a, &funcion, nombre, &ty));
            }
            if suelta && let Some(r) = a.region(&funcion, nombre) {
                return Some(de_region(nombre, &r));
            }
        }
        let sabida = VOCABULARIO.iter().find(|(p, _)| *p == con_puntos).or_else(|| VOCABULARIO.iter().find(|(p, _)| *p == nombre));
        // `fold` puede ser también el nombre de una función: manda dónde está escrito.
        if (suelta || antes == "call")
            && let Some(a) = a
            && let Some(d) = declarada(a, nombre)
            && (sabida.is_none() || antes == "call" || self.decls.iter().any(|d| d.nombre == Some(self.i)))
        {
            return Some(d.enseña(a, nombre));
        }
        sabida.map(|(p, que)| format!("**`{p}`** · {que}"))
    }

    /// Dónde se declara lo que hay debajo del cursor.
    pub fn declaracion(&self, a: Option<&Analisis>) -> Option<(PathBuf, Span)> {
        let x = self.p[self.i];
        let aqui = |k: usize| Some((self.doc.to_path_buf(), self.p[k].at));
        if x.kind == PieceKind::Value {
            return aqui(self.origen()?.nombre);
        }
        if x.kind != PieceKind::Word {
            return None;
        }
        if self.texto(self.i.wrapping_sub(1)) != "call" {
            if let Some(k) = self.en_la_cabecera(x.text) {
                return aqui(k);
            }
            // Una región que crea la propia función: su primera vez es donde nace.
            if let Some(d) = self.decl()
                && let Some(k) = (d.desde..d.hasta).find(|&k| self.p[k].text == x.text && self.nace(k))
            {
                return aqui(k);
            }
        }
        if let Some(d) = self.decls.iter().find(|d| d.nombre.is_some_and(|n| self.texto(n) == x.text)) {
            return aqui(d.nombre?);
        }
        declarada(a?, x.text).map(|d| (d.ruta, d.nombre))
    }

    /// `region.alloc<R>`, o detrás de la flecha en `region.split<R -> R1, R2>`.
    fn nace(&self, k: usize) -> bool {
        let abre = (k.saturating_sub(6)..k).rev().find(|&j| self.p[j].is("<"));
        abre.is_some_and(|j| {
            j >= 2 && self.texto(j - 2) == "." && matches!(self.texto(j - 1), "alloc" | "bytes" | "map" | "map_out")
                || (j..k).any(|m| self.p[m].is("->"))
        })
    }

    /// El nombre de la palabra del cursor, para buscarla en otros ficheros.
    pub fn nombre(&self) -> Option<&'a str> {
        (self.p[self.i].kind == PieceKind::Word).then(|| self.texto(self.i))
    }
}

/// Busca una declaración en todo el programa, incluidas las recetas.
fn declarada(a: &Analisis, nombre: &str) -> Option<Declarada> {
    [(false, &a.programa.texto), (true, &a.programa.recetas)].into_iter().find_map(|(receta, texto)| {
        // Leer un programa entero solo para esto se nota: primero se mira si sale.
        if !texto.contains(nombre) {
            return None;
        }
        let p = pieces(texto).0;
        let d = declaraciones(&p).into_iter().find(|d| d.nombre.is_some_and(|n| p[n].text == nombre))?;
        let n = &p[d.nombre?];
        let (ruta, sitio) = a.programa.donde(receta, n.at)?;
        let llave = (d.desde..d.hasta).find(|&k| p[k].is("{"));
        let fin = match (d.clase, llave) {
            ("fn", Some(k)) => k,
            _ => d.hasta,
        };
        let mut firma: Vec<&str> = texto[p[d.desde].start..p[fin - 1].end()].lines().collect();
        if firma.len() > 24 {
            firma.truncate(23);
            firma.push("  …");
        }
        Some(Declarada { ruta: ruta.to_path_buf(), nombre: sitio, firma: firma.join("\n"), comentario: comentario(&p, &d), clase: d.clase })
    })
}

impl Declarada {
    fn enseña(&self, a: &Analisis, nombre: &str) -> String {
        let mut out = codigo(&self.firma);
        let m = a.modulo.as_ref();
        // Lo que declara `tensor`, `quantities` o `specialize` es una función que no está escrita.
        if self.clase != "fn"
            && let Some(f) = m.and_then(|m| m.find_function(nombre))
        {
            let _ = write!(out, "\n\nLa función que genera:\n{}", codigo(&firma(f)));
        }
        if self.clase == "type"
            && let Some(que) = m.and_then(|m| registro(m, nombre))
        {
            let _ = write!(out, "\n\n{que}");
        }
        if !self.comentario.is_empty() {
            let _ = write!(out, "\n\n---\n{}", self.comentario);
        }
        out
    }
}

fn codigo(que: &str) -> String {
    format!("```osir\n{que}\n```")
}

fn firma(f: &FnDecl) -> String {
    let con = |v: Vec<String>| v.join(", ");
    let regiones = if f.region_params.is_empty() { String::new() } else { format!("<{}>", con(f.region_params.clone())) };
    let params = con(f.params.iter().map(|(n, t)| format!("{n}: {}", printer::fmt_type(t))).collect());
    let salen = con(f.returns.iter().map(|(n, t)| n.iter().map(|n| format!("{n}: ")).chain([printer::fmt_type(t)]).collect()).collect());
    let donde = if f.where_clauses.is_empty() { String::new() } else { format!("\nwhere {}", con(f.where_clauses.iter().map(printer::fmt_where).collect())) };
    format!("fn {}{regiones}({params}) -> ({salen}){donde}", f.name)
}

/// Un nombre con su tipo y lo que ese tipo implica.
fn con_tipo(a: &mut Analisis, funcion: &str, nombre: &str, ty: &TypeExpr) -> String {
    let mut out = codigo(&format!("{nombre}: {}", printer::fmt_type(ty)));
    match ty {
        TypeExpr::Slice { region, cap, elem } => {
            let _ = write!(out, "\n\n{}", vocablo(match cap {
                CapMode::Own => "own",
                CapMode::Mut => "mut",
                CapMode::Shr => "shr",
                CapMode::Atomic(_) => "atomic",
            }));
            if let TypeExpr::Named(n) = &**elem
                && let Some(que) = a.modulo.as_ref().and_then(|m| registro(m, n))
            {
                let _ = write!(out, "\n\n{que}");
            }
            if let Some(r) = a.region(funcion, region) {
                let _ = write!(out, "\n\n{}", de_region(region, &r));
            }
        }
        TypeExpr::StateToken(region) => {
            let _ = write!(out, "\n\n{}", vocablo("st"));
            if let Some(r) = a.region(funcion, region) {
                let _ = write!(out, "\n\n{}", de_region(region, &r));
            }
        }
        TypeExpr::Int { sem, .. } => {
            let _ = write!(out, "\n\n{}", vocablo(match sem {
                IntSem::Wrap => "wrap",
                IntSem::Trap => "trap",
                IntSem::Sat => "sat",
            }));
        }
        TypeExpr::Float { sem, .. } => {
            let _ = write!(out, "\n\n{}", vocablo(match sem {
                FloatSem::Ieee754 => "ieee754",
                FloatSem::Reassoc { .. } => "reassoc",
                FloatSem::Approx { .. } => "approx",
            }));
        }
        TypeExpr::Named(n) => {
            if let Some(que) = a.modulo.as_ref().and_then(|m| registro(m, n)) {
                let _ = write!(out, "\n\n{que}");
            }
        }
        _ => {}
    }
    out
}

fn vocablo(p: &str) -> &'static str {
    VOCABULARIO.iter().find(|(v, _)| *v == p).map_or("", |v| v.1)
}

fn de_region(nombre: &str, r: &Region) -> String {
    let lista = |v: &[String]| v.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", ");
    let mut out = format!("**Región `{nombre}`** · {}", r.origen);
    if !r.disjuntas.is_empty() {
        let _ = write!(out, "\n\nNo se solapa con {}.", lista(&r.disjuntas));
    }
    let puede: Vec<String> = r.resto.iter().filter(|x| !r.disjuntas.contains(x)).cloned().collect();
    if !puede.is_empty() {
        let _ = write!(out, "\n\nPodría solaparse con {}: nada dice lo contrario.", lista(&puede));
    }
    if !r.viven.is_empty() {
        let _ = write!(out, "\n\nEn ella están {}.", lista(&r.viven));
    }
    out
}

/// Cuánto ocupa un registro y dónde está cada campo, si su disposición es la de C.
fn registro(m: &Module, nombre: &str) -> Option<String> {
    let t = m.types.iter().find(|t| t.name == nombre)?;
    if t.layout == LayoutMode::LayoutFree {
        return Some(vocablo("layout_free").to_string());
    }
    let (bytes, alineado) = c_layout(m, nombre)?;
    let campos: Vec<String> = t.fields.iter().map(|(n, _)| {
        sitio(m, nombre, n).map_or_else(|| format!("`{n}`"), |b| format!("`{n}` en {b}"))
    }).collect();
    Some(format!("Ocupa {bytes} bytes, alineado a {alineado}: {}.", campos.join(", ")))
}

/// Dónde empieza un campo. El de un registro, donde el primero de los suyos.
fn sitio(m: &Module, tipo: &str, campo: &str) -> Option<u64> {
    let mut camino = vec![campo.to_string()];
    let mut ty = &m.find_type(tipo)?.fields.iter().find(|f| f.0 == campo)?.1;
    while let TypeExpr::Named(dentro) = ty {
        let primero = m.find_type(dentro)?.fields.first()?;
        camino.push(primero.0.clone());
        ty = &primero.1;
    }
    c_offset(m, tipo, &camino)
}

/// Las unidades de un valor, sacadas del informe de `--units=observe`.
fn unidades(r: &osir_core::parser::UnitReport, nombre: &str) -> Option<String> {
    let paso = r.detail.split(' ').find_map(|p| p.strip_prefix(nombre)?.strip_prefix('=')?.strip_suffix(']')?.split_once('['));
    let sale = r.detail.split(' ').find_map(|p| p.strip_prefix("output(")?.strip_prefix(nombre)?.strip_prefix(")[")?.strip_suffix(']'));
    let mut out = match (paso, sale) {
        (Some((que, unidad)), _) => format!("```osir\n{nombre} = {que}\n```\n\nEstá en **{}**.", unidad.replace('*', " × ").replace('/', " / ")),
        (None, Some(unidad)) => format!("Está en **{}**.", unidad.replace('*', " × ").replace('/', " / ")),
        _ => return None,
    };
    if sale.is_some() {
        out += " Es el resultado.";
    }
    if r.status != "compatible" {
        let _ = write!(out, "\n\nLas unidades de `{}`: {}.", r.function, match r.status {
            "conflict" => "se contradicen",
            "mixed" => "dependen de la alternativa",
            _ => "no se saben del todo",
        });
    }
    Some(out)
}

/// Lo que se escribe igual en todos los programas.
const VOCABULARIO: &[(&str, &str)] = &[
    ("wrap", "Al desbordarse da la vuelta (módulo 2ⁿ)."),
    ("trap", "Al desbordarse para el programa."),
    ("sat", "Al desbordarse se queda en el máximo o en el mínimo."),
    ("ieee754", "Cada operación redondea como dice IEEE 754, en el orden escrito: el resultado no cambia ni un bit."),
    ("reassoc", "Se puede sumar en otro orden, con un error de como mucho `ulp` unidades del último bit. Permite usar varios acumuladores SIMD."),
    ("approx", "Admite un error relativo de hasta `eps`."),
    ("shr", "Solo para leer: la pueden leer varios a la vez."),
    ("mut", "Para leer y escribir: nadie más la toca mientras tanto."),
    ("own", "Es suya: la puede leer, escribir y soltar."),
    ("atomic", "Se lee y se escribe con operaciones atómicas, desde varios hilos."),
    ("st", "El permiso para usar una región. Se gasta una vez: cada lectura con `load` y cada escritura devuelven el siguiente."),
    ("slice", "Un trozo de memoria de una región, con su longitud."),
    ("world", "Lo que hay fuera del programa: ficheros, red, reloj y funciones externas."),
    ("layout_free", "El compilador decide cómo guardar los campos: juntos o en un array por campo."),
    ("repr_c", "Los campos van como en una `struct` de C."),
    ("disjoint", "Esas regiones no comparten memoria. Quien llama tiene que cumplirlo, y permite repartir y vectorizar."),
    ("subregion", "La primera región está dentro de la segunda."),
    ("len", "Una condición sobre la longitud de un parámetro, que tiene que cumplir quien llama."),
    ("gamma", "Elige entre dos ramas y da lo que devuelva la que se ejecute."),
    ("theta_seq", "Recorre la entrada en orden, escribe un elemento por vuelta y lleva acumuladores de una a otra."),
    ("theta_while", "Un bucle con acumuladores que puede salir antes. Da como mucho `max` vueltas."),
    ("par_map", "Escribe cada elemento de la salida a partir del mismo de la entrada. Las vueltas son independientes y se pueden repartir."),
    ("par_map_reduce", "Como `par_map`, y además reduce un valor de cada vuelta."),
    ("par_compact", "Se queda con los elementos que cumplen `keep`, en su orden, y dice cuántos son."),
    ("par_for", "Escribe cada elemento de la salida. Las vueltas son independientes y se pueden repartir."),
    ("par_blocks", "Reparte la salida en bloques iguales. Cada vuelta lee y escribe solo el suyo."),
    ("fold", "Reduce un rango con una operación: `+`, `*`, `min`, `max`, `bitand`, `bitor` o `bitxor`."),
    ("contract", "Ejecuta la rama rápida si se cumple la condición, y si no, la otra. Las dos tienen que dar lo mismo."),
    ("alt", "Varias formas de calcular lo mismo. La regla `select` elige por los tamaños."),
    ("variant", "Elige una rama según la máquina: memoria, núcleos, caché o GPU."),
    ("cast", "Convierte un número a otro tipo."),
    ("load", "Lee un elemento gastando el permiso de la región, y devuelve el siguiente."),
    ("store", "Escribe un elemento gastando el permiso de la región, y devuelve el siguiente."),
    ("call", "Llama a otra función. Con `lend(...)`, los permisos que solo usa para leer vuelven al acabar."),
    ("foreign.call", "Llama a una función de C declarada con `foreign`."),
    ("lend", "Presta permisos de regiones que solo se leen: los devuelve al acabar."),
    ("select", "Elige entre dos valores ya calculados, sin saltos."),
    ("slice.len", "Cuántos elementos tiene."),
    ("slice.sub", "El tramo que empieza en una posición, con esa longitud. Es la misma memoria."),
    ("slice.slack", "Cuánto cabe y cuánto queda libre."),
    ("region.alloc", "Reserva memoria nueva, que no se solapa con ninguna otra y se libera al acabar."),
    ("region.split", "Parte una región en dos que no se solapan."),
    ("region.join", "Vuelve a juntar las dos partes de `region.split`."),
    ("region.freeze", "Deja una región solo para leer, y así se puede compartir."),
    ("region.view", "Mira la misma memoria con otro tipo de elemento."),
    ("region.unview", "Acaba la vista y devuelve el permiso de la región."),
    ("region.bytes", "Un texto constante."),
    ("region.escape", "Entrega una región a lo que hay fuera de la función."),
    ("task.start", "Empieza una función en otro hilo. `task.wait` espera a que acabe."),
    ("task.wait", "Espera a una función que empezó con `task.start`."),
    ("quantity", "Una entrada o una constante con su unidad."),
    ("step", "Una operación entre dos cantidades. Se comprueba que sus unidades casen."),
    ("tensor", "Un cálculo con matrices que el compilador convierte en una función."),
    ("pipeline", "Varias etapas seguidas que el compilador convierte en una función."),
    ("schedule", "Cómo se ejecuta un cálculo: hilos, bloques, fusiones. No cambia el resultado."),
    ("template", "Una función con números por decidir. `specialize` pone sus valores."),
    ("specialize", "Crea una función de una plantilla con esos valores."),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unidades_de_un_paso() {
        let src = "module m v1\nquantities f : f64 {\n  %x = quantity(x, box)\n  %y = quantity(y, pen / box)\n  %z = quantity(z, likely(pen, 0.5, unknown, 0.5))\n  %a = step(mul, %x, %y)\n  %b = step(sub, %a, %z)\n  output(%b, pen)\n}\n";
        let r = osir_core::parser::parse_with_units(src, "", &Default::default(), osir_core::parser::UnitMode::Observe).unwrap().1.remove(0);
        assert!(unidades(&r, "%a").unwrap().ends_with("Está en **pen**.\n\nLas unidades de `f`: dependen de la alternativa."));
        assert!(unidades(&r, "%b").unwrap().contains("Es el resultado."));
        assert_eq!(unidades(&r, "%x"), None);
    }
}
