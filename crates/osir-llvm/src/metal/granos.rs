//! Cuentas `f32` que no pueden dar un subnormal, y que por eso no hace falta comprobar.
//!
//! La GPU de Apple trata los subnormales como cero, y cada operación comprueba si eso pudo
//! cambiar su resultado ([`super::f32_prelude`]). En un producto de matrices esas comprobaciones
//! cuestan más que las cuentas. Casi todas sobran:
//!
//! - Un `f32` que vale 0 o al menos 2^m es múltiplo de 2^(m−23): su **grano**. Un entero pasado a
//!   `f32` es múltiplo de 1, y un `f16`, de 2^-24.
//! - Una suma es múltiplo del menor de los dos granos, y un producto, del producto de los dos.
//!   Redondear a 24 bits no cambia eso: o es exacto o deja un múltiplo de una potencia mayor.
//! - Si el grano del resultado exacto es 2^-126 o más, ese resultado es 0 de verdad o es normal.
//!   La GPU da entonces lo mismo que IEEE, y no hay nada que comprobar.
//!
//! Basta con mirar los `f32` que se leen: que sean 0 o al menos 2^-40, que da un grano de 2^-63 y
//! deja multiplicar dos. Si el otro factor es un `f16` basta con 2^-79, y si es un entero, con
//! 2^-103: cada cuerpo lleva el límite más bajo que le vale ([`MENORES`]). Se apunta el menor de los
//! leídos y se mira una vez, al acabar la fila. Si no llega, la fila se repite con la comprobación de
//! cada operación ([`super::KernelBuilder::dos_vueltas`]), así que el resultado no cambia nunca.
//!
//! Trabaja sobre el texto ya escrito, que es una lista de temporales `tN`. Lo que no reconoce no
//! tiene grano conocido, y sus operaciones se quedan como estaban.

use super::is_ident;
use std::collections::{HashMap, HashSet};

/// Lo que tiene que valer como poco un `f32` leído que no sea 0, en potencias de 2, para multiplicarlo
/// por otro, por un `f16` y por un entero. Su grano es 23 menos.
const MENORES: [i32; 3] = [-40, -79, -103];
/// El de un 0: cualquiera.
const CERO: i32 = 1 << 20;
/// El menor que puede tener un resultado para no ser nunca subnormal.
const NORMAL: i32 = -126;

/// Lo que se sabe de un valor. `None`: nada.
type Grano = Option<i32>;

/// `f(a, b, …)` → `f` y sus argumentos, si `e` es solo una llamada.
fn llamada(e: &str) -> Option<(&str, Vec<&str>)> {
    let abre = e.find('(')?;
    let (f, resto) = (&e[..abre], &e[abre..]);
    if f.is_empty() || cierre(resto)? != resto.len() - 1 {
        return None;
    }
    Some((f, partes(&resto[1..resto.len() - 1], ',')))
}

/// Dónde se cierra el paréntesis con el que empieza `e`.
fn cierre(e: &str) -> Option<usize> {
    let mut hondo = 0;
    for (i, c) in e.char_indices() {
        match c {
            '(' | '[' => hondo += 1,
            ')' | ']' => {
                hondo -= 1;
                if hondo == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// `e` cortado por los `sep` que no están entre paréntesis.
fn partes(e: &str, sep: char) -> Vec<&str> {
    let (mut hondo, mut desde, mut v) = (0, 0, Vec::new());
    for (i, c) in e.char_indices() {
        match c {
            '(' | '[' => hondo += 1,
            ')' | ']' => hondo -= 1,
            c if c == sep && hondo == 0 => {
                v.push(e[desde..i].trim());
                desde = i + c.len_utf8();
            }
            _ => {}
        }
    }
    v.push(e[desde..].trim());
    v
}

/// `e` sin los paréntesis que lo envuelven entero.
fn pelado(mut e: &str) -> &str {
    e = e.trim();
    while e.starts_with('(') && cierre(e) == Some(e.len() - 1) {
        e = e[1..e.len() - 1].trim();
    }
    e
}

/// Las dos ramas de `c ? a : b`.
fn ramas(e: &str) -> Option<(&str, &str)> {
    let [_, resto] = partes(e, '?')[..] else { return None };
    let [a, b] = partes(resto, ':')[..] else { return None };
    Some((a, b))
}

/// El grano de una constante: su último bit.
fn de_constante(v: f32) -> Grano {
    if v == 0.0 {
        return Some(CERO);
    }
    let exp = ((v.to_bits() >> 23) & 0xff) as i32;
    let mantisa = (v.to_bits() & 0x7f_ffff) | 0x80_0000;
    (1..255).contains(&exp).then(|| exp - 127 - 23 + mantisa.trailing_zeros() as i32)
}

/// Una lectura de un slice de `float`, comprobada o no.
fn lectura(e: &str) -> bool {
    let e = pelado(e);
    let lee = |e: &str| {
        let Some(r) = e.strip_prefix("sl") else { return false };
        let n = r.len() - r.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        n > 0 && r[n..].starts_with('[') && cierre(&r[n..]) == Some(r.len() - n - 1)
    };
    lee(e) || ramas(e).is_some_and(|(a, b)| lee(pelado(a)) && pelado(b) == "float()")
}

/// Un temporal: su tipo y las líneas que le dan valor.
#[derive(Default)]
struct Temporal {
    ty: String,
    /// `(línea, expresión)`.
    valores: Vec<(usize, String)>,
}

struct Granos<'a> {
    temporales: HashMap<String, Temporal>,
    /// Los `f32` de fuera del kernel que recibe como argumento.
    capturas: &'a HashSet<String>,
    /// El grano de lo que se lee.
    leido: i32,
    grano: HashMap<String, Grano>,
}

/// El nombre de un temporal `tN` al principio de `e`.
fn temporal(e: &str) -> Option<&str> {
    let fin = e.find(|c: char| !is_ident(c)).unwrap_or(e.len());
    let n = &e[..fin];
    n.strip_prefix('t').is_some_and(|k| !k.is_empty() && k.bytes().all(|c| c.is_ascii_digit())).then_some(n)
}

impl<'a> Granos<'a> {
    /// `None` si a algún `f32` se le da valor de una forma que no se reconoce.
    fn lee(lineas: &[&str], capturas: &'a HashSet<String>, leido: i32) -> Option<Self> {
        let mut temporales: HashMap<String, Temporal> = HashMap::new();
        let mut escritos: HashMap<String, usize> = HashMap::new();
        for (i, l) in lineas.iter().enumerate() {
            let l = l.trim();
            // Cada sitio donde se da valor a un temporal, para saber si se han visto todos.
            let mut desde = 0;
            for w in l.split(|c: char| !is_ident(c)) {
                let fin = desde + w.len();
                if temporal(w).is_some_and(|n| n == w) {
                    let r = l[fin..].trim_start();
                    let asigna = r.starts_with('=') && !r.starts_with("==")
                        || (r.len() > 1 && r.as_bytes()[1] == b'=' && "+-*/|&^%".contains(&r[..1]))
                        || r.starts_with("<<=")
                        || r.starts_with(">>=")
                        || r.starts_with('[');
                    if asigna {
                        *escritos.entry(w.to_string()).or_default() += 1;
                    }
                }
                desde = fin + l[fin..].chars().next().map_or(0, char::len_utf8);
            }
            let Some(s) = l.strip_suffix(';') else { continue };
            let s = s.strip_prefix("const ").unwrap_or(s);
            let (ty, s) = match s.split_once(' ') {
                Some((t, r)) if temporal(r).is_some() && temporal(t).is_none() => (Some(t), r),
                _ => (None, s),
            };
            let Some(n) = temporal(s) else { continue };
            let resto = s[n.len()..].trim_start();
            let t = temporales.entry(n.to_string()).or_default();
            if let Some(ty) = ty {
                if !t.ty.is_empty() && t.ty != ty {
                    return None;
                }
                t.ty = ty.to_string();
            }
            if let Some(e) = resto.strip_prefix('=').filter(|e| !e.starts_with('=')) {
                t.valores.push((i, e.trim().to_string()));
            }
        }
        let vistos = temporales.iter().all(|(n, t)| t.ty != "float" || t.valores.len() == escritos.get(n).copied().unwrap_or(0));
        vistos.then_some(Granos { temporales, capturas, leido, grano: HashMap::new() })
    }

    fn es_float(&self, n: &str) -> bool {
        self.temporales.get(n).is_some_and(|t| t.ty == "float")
    }

    /// Un temporal que solo guarda una lectura.
    fn es_lectura(&self, n: &str) -> bool {
        self.temporales.get(n).is_some_and(|t| t.ty == "float" && matches!(&t.valores[..], [(_, e)] if lectura(e)))
    }

    /// Grano del resultado de la operación `f` del preludio y si no hace falta comprobarla.
    fn operacion(&self, f: &str, args: &[&str]) -> Grano {
        let g = |i: usize| self.de(args.get(i)?).filter(|g| *g >= NORMAL);
        let r = match f {
            "osir_fma" | "osir_fma_e" => (g(0)? + g(1)?).min(g(2)?),
            "osir_add" | "osir_sub" | "osir_min" | "osir_max" => g(0)?.min(g(1)?),
            "osir_mul" => g(0)? + g(1)?,
            "osir_eq" | "osir_ne" | "osir_lt" | "osir_le" | "osir_gt" | "osir_ge" => {
                g(0)?;
                g(1)?;
                0
            }
            "osir_floor" | "osir_ceil" => {
                g(0)?;
                0
            }
            _ => return None,
        };
        (r >= NORMAL).then_some(r.min(CERO))
    }

    /// El grano de una expresión `f32`.
    fn de(&self, e: &str) -> Grano {
        let e = pelado(e);
        if let Some(n) = temporal(e).filter(|n| n.len() == e.len()) {
            return if self.es_float(n) { self.grano.get(n).copied().flatten() } else { None };
        }
        if self.capturas.contains(e) {
            return Some(self.leido);
        }
        if let Some((a, b)) = ramas(e) {
            return Some(self.de(a)?.min(self.de(b)?));
        }
        if let Some(v) = e.strip_suffix('f').and_then(|v| v.parse::<f32>().ok()) {
            return de_constante(v);
        }
        if let Some(r) = e.strip_prefix('-') {
            return self.de(r);
        }
        let (f, args) = llamada(e)?;
        match (f, args.as_slice()) {
            ("float", [""] | ["0"]) => Some(CERO),
            ("static_cast<float>" | "float", [x]) => {
                let x = pelado(x);
                match self.temporales.get(x).map(|t| t.ty.as_str()) {
                    Some("half") => Some(-24),
                    Some("int" | "uint" | "short" | "ushort" | "char" | "uchar" | "long" | "ulong") => Some(0),
                    Some("float") => self.de(x),
                    _ => None,
                }
            }
            // Un valor opaco ([`super::KernelBuilder::opaque`]).
            ("as_type<float>", [x]) => {
                let x = pelado(x).strip_suffix("| osir_z")?;
                match llamada(x.trim())? {
                    ("as_type<uint>", a) if a.len() == 1 => self.de(a[0]),
                    _ => None,
                }
            }
            ("osir_shfl_xor", [x, _]) | ("fabs", [x]) => self.de(x),
            _ => self.operacion(f, &args),
        }
    }

    /// Los granos de todos los temporales: se parte del mayor y se baja hasta que no cambia
    /// ninguno. El que no para de bajar, como el acumulador de un producto, se queda sin él.
    fn calcula(&mut self) {
        let nombres: Vec<String> = self.temporales.iter().filter(|(_, t)| t.ty == "float").map(|(n, _)| n.clone()).collect();
        for n in &nombres {
            let g = if self.es_lectura(n) { self.leido } else { CERO };
            self.grano.insert(n.clone(), Some(g));
        }
        for vuelta in 0.. {
            let mut cambia = false;
            for n in &nombres {
                let antes = self.grano[n];
                if antes.is_none() || self.es_lectura(n) {
                    continue;
                }
                let valores = &self.temporales[n].valores;
                let g = valores.iter().try_fold(CERO, |g, (_, e)| Some(g.min(self.de(e)?)));
                if g != antes {
                    cambia = true;
                    self.grano.insert(n.clone(), if vuelta < 64 { g } else { None });
                }
            }
            if !cambia {
                return;
            }
        }
    }
}

/// Lo que cuesta comprobar cada operación, en comparaciones, y cómo se escribe sin comprobarla.
fn sin_comprobar(f: &str, a: &[&str]) -> Option<(u32, String)> {
    let dos = |s: &str| format!("({} {s} {})", a[0], a[1]);
    Some(match f {
        "osir_fma" => (3, format!("fma({}, {}, {})", a[0], a[1], a[2])),
        "osir_fma_e" => (1, format!("fma({}, {}, {})", a[0], a[1], a[2])),
        "osir_add" => (3, dos("+")),
        "osir_sub" => (3, dos("-")),
        "osir_mul" => (5, dos("*")),
        "osir_eq" => (2, dos("==")),
        "osir_ne" => (2, dos("!=")),
        "osir_lt" => (2, dos("<")),
        "osir_le" => (2, dos("<=")),
        "osir_gt" => (2, dos(">")),
        "osir_ge" => (2, dos(">=")),
        _ => return None,
    })
}

/// El cuerpo sin las comprobaciones que sobran, apuntando en `osir_leido` el menor de los `f32`
/// de los que depende, y cuándo hay duda: si alguno no llega a lo que le hace falta. `None` si no
/// quita más de lo que pone. `capturas` son los argumentos `f32`.
pub(super) fn sin_sobras(cuerpo: &str, capturas: &HashSet<String>) -> Option<(String, String)> {
    let [mas, menos @ ..] = MENORES;
    let sale = quita(cuerpo, capturas, mas)?;
    let menor = menos.into_iter().rev().find(|&m| quita(cuerpo, capturas, m).as_ref() == Some(&sale)).unwrap_or(mas);
    // `osir_leido` lleva los bits menos uno, para que un 0 dé la vuelta y sea el mayor.
    let duda = format!("sub != 0u || osir_leido < {}u", (((127 + menor) as u32) << 23) - 1);
    Some((sale, duda))
}

/// [`sin_sobras`] si lo que se lee es 0 o al menos 2^`menor`.
fn quita(cuerpo: &str, capturas: &HashSet<String>, menor: i32) -> Option<String> {
    let lineas: Vec<&str> = cuerpo.lines().collect();
    let mut g = Granos::lee(&lineas, capturas, menor - 23)?;
    g.calcula();
    let mut salen: Vec<String> = Vec::with_capacity(lineas.len());
    // De qué temporales y capturas dependen las operaciones que se dejan de comprobar.
    let mut hacen_falta: Vec<String> = Vec::new();
    // Bucles abiertos: la profundidad de llaves en la que empezó cada uno.
    let (mut hondo, mut bucles) = (0usize, Vec::new());
    let (mut quita, mut pone) = (0, 0);
    let mut en_bucle = vec![false; lineas.len()];
    for (i, l) in lineas.iter().enumerate() {
        en_bucle[i] = !bucles.is_empty();
        let mut s = String::new();
        let mut resto = *l;
        while let Some(p) = resto.find("osir_") {
            let e = &resto[p..];
            let abre = e.find(|c: char| !is_ident(c)).unwrap_or(e.len());
            let hecha = e[abre..].starts_with('(').then(|| cierre(&e[abre..])).flatten().and_then(|c| {
                let toda = &e[..=abre + c];
                let (f, args) = llamada(toda)?;
                g.operacion(f, &args)?;
                let (coste, texto) = sin_comprobar(f, &args)?;
                hacen_falta.extend(args.iter().map(|a| a.to_string()));
                quita += if bucles.is_empty() { 0 } else { coste };
                Some((texto, toda.len()))
            });
            let (texto, largo) = hecha.unwrap_or_else(|| (e[..abre].to_string(), abre));
            s.push_str(&resto[..p]);
            s.push_str(&texto);
            resto = &e[largo..];
        }
        s.push_str(resto);
        salen.push(s);
        for c in l.chars() {
            match c {
                '{' => {
                    if l.trim_start().starts_with("for (") {
                        bucles.push(hondo);
                    }
                    hondo += 1;
                }
                '}' => {
                    hondo = hondo.checked_sub(1)?;
                    if bucles.last() == Some(&hondo) {
                        bucles.pop();
                    }
                }
                _ => {}
            }
        }
    }
    let mut vistos: HashSet<String> = HashSet::new();
    while let Some(e) = hacen_falta.pop() {
        for w in e.split(|c: char| !is_ident(c)).filter(|w| g.es_float(w) || capturas.contains(*w)) {
            if vistos.insert(w.to_string()) && !g.es_lectura(w) {
                hacen_falta.extend(g.temporales.get(w).into_iter().flat_map(|t| t.valores.iter().map(|(_, e)| e.clone())));
            }
        }
    }
    let mira = |n: &str| format!("osir_leido = min(osir_leido, osir_mag({n}) - 1u);");
    let mut leidas: Vec<(usize, &String)> =
        vistos.iter().filter(|n| g.es_lectura(n)).map(|n| (g.temporales[n].valores[0].0, n)).collect();
    leidas.sort_unstable();
    for (i, n) in leidas.into_iter().rev() {
        pone += u32::from(en_bucle[i]);
        let ind: String = lineas[i].chars().take_while(|c| *c == '\t').collect();
        salen.insert(i + 1, format!("{ind}{}", mira(n)));
    }
    let mut fuera: Vec<&String> = vistos.iter().filter(|n| capturas.contains(*n)).collect();
    fuera.sort_unstable();
    for n in fuera {
        salen.insert(0, format!("\t\t{}", mira(n)));
    }
    (quita > pone).then(|| salen.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sin(cuerpo: &[&str]) -> Option<String> {
        sin_sobras(&cuerpo.join("\n"), &HashSet::from(["cap0".to_string()])).map(|(s, _)| s)
    }

    /// Lo que se pide a lo leído, según lo que multiplica.
    #[test]
    fn cada_cuerpo_lleva_su_limite() {
        for (otro, ty, menor) in [("sl1[t2]", "float", -40), ("sl1[t2]", "half", -79), ("sl1[t2]", "uchar", -103)] {
            let (lee, usa) = if ty == "float" { ("t4", "t4".to_string()) } else { ("t5", "static_cast<float>(t5)".to_string()) };
            let cuerpo = format!(
                "\t\tfloat t1 = 0.0f;\n\t\tfor (ulong t2 = 0ul; t2 < cap3; ++t2) {{\n\t\t\tconst float t3 = sl0[t2];\n\
                 \t\t\tconst {ty} {lee} = {otro};\n\t\t\tconst float t6 = {usa};\n\
                 \t\t\tt1 = osir_fma(t3, t6, t1, sub);\n\t\t}}"
            );
            let (s, duda) = sin_sobras(&cuerpo, &HashSet::new()).unwrap();
            assert!(s.contains("t1 = fma(t3, t6, t1);"), "{s}");
            assert_eq!(duda, format!("sub != 0u || osir_leido < {}u", f32::powi(2.0, menor).to_bits() - 1), "{ty}");
        }
    }

    #[test]
    fn un_producto_solo_mira_lo_que_lee() {
        let s = sin(&[
            "\t\tfloat t1 = float(0);",
            "\t\tfor (ulong t2 = osir_lane; t2 < cap3; t2 += 32ul) {",
            "\t\t\tconst float t3 = sl0[t2];",
            "\t\t\tconst float t4 = (t2 < sl1_len) ? sl1[t2] : float();",
            "\t\t\tt1 = osir_fma(t3, t4, t1, sub);",
            "\t\t}",
            "\t\tconst float t5 = osir_shfl_xor(t1, 16u);",
            "\t\tt1 = osir_add(t1, t5, sub);",
        ])
        .unwrap();
        assert!(s.contains("t1 = fma(t3, t4, t1);") && s.contains("t1 = (t1 + t5);") && !s.contains("sub)"), "{s}");
        assert!(s.contains("osir_mag(t3)") && s.contains("osir_mag(t4)"), "{s}");
    }

    #[test]
    fn tres_factores_leidos_son_demasiados() {
        let s = sin(&[
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (ulong t2 = 0ul; t2 < cap3; ++t2) {",
            "\t\t\tconst float t3 = sl0[t2];",
            "\t\t\tconst float t4 = sl1[t2];",
            "\t\t\tconst float t5 = osir_mul(t3, t4, sub);",
            "\t\t\tt1 = osir_fma(t5, cap0, t1, sub);",
            "\t\t}",
        ])
        .unwrap();
        // El primer producto sí; el segundo sigue como estaba, y `cap0` no hace falta mirarlo.
        assert!(s.contains("t5 = (t3 * t4);") && s.contains("t1 = osir_fma(t5, cap0, t1, sub);"), "{s}");
        assert!(!s.contains("osir_mag(cap0)"), "{s}");
    }

    #[test]
    fn lo_que_no_se_reconoce_se_sigue_comprobando() {
        // Un acumulador que se multiplica baja sin fin; `osir_div`, `osir_exp` o un valor por
        // partes no tienen grano.
        for dentro in ["t1 = osir_mul(t1, t3, sub);", "t1 = osir_add(t1, osir_exp(t3, sub), sub);", "t1_p[0] = t3;"] {
            let suma = if dentro.starts_with("t1_p") { "t1 = osir_add(t1, t1_p[0], sub);" } else { dentro };
            let s = sin(&["\t\tfloat t1 = 0.0f;", "\t\tfor (;;) {", "\t\t\tconst float t3 = sl0[t2];", dentro, suma, "\t\t}"]);
            assert_eq!(s, None, "{dentro}");
        }
        // A `t1` se le da valor en un sitio que no es una línea suya: no se sabe nada.
        let s = sin(&["\t\tfloat t1 = 0.0f;", "\t\tfor (;;) t1 = osir_exp(t1);", "\t\tfor (;;) {", "\t\t\tt1 = osir_add(t1, 1.0f, sub);", "\t\t}"]);
        assert_eq!(s, None);
    }

    #[test]
    fn grano_de_las_constantes() {
        for (v, g) in [(1.0, 0), (0.75, -2), (6.0, 1), (0.1, -27), (f32::MIN_POSITIVE, -126), (0.0, CERO), (-0.0, CERO)] {
            assert_eq!(de_constante(v), Some(g), "{v}");
        }
        assert_eq!(de_constante(1e-40), None);
        assert_eq!(de_constante(f32::INFINITY), None);
    }
}
