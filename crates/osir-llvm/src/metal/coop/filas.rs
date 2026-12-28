//! Un warp por fila de la salida, o por cada 16 filas que leen lo mismo.
//!
//! Un `par_for` que divide su índice por un número `W` escribe una tabla con filas de `W` columnas. Lo que no depende de la columna es
//! igual en toda la fila, y elemento a elemento se repite `W` veces. Aquí lo hace un warp una sola vez:
//!
//! - **Una fila por warp**, si el cuerpo no suma productos que se puedan dar a los núcleos tensor. Cada hilo lleva `W`/32 columnas
//!   seguidas. Un `fold` que no depende de la columna se reparte entre los 32 hilos, o va dentro del bucle de otro que sí.
//! - **Un lote de 16 filas por warp**, si dentro de un `theta_while` hay productos de matrices: `Σ_d A[fila, d]·B[o, d]` y
//!   `Σ_o P[fila, o]·V[o, columna]`, con `o` de 0 a 15. Los hace la instrucción `mma`, y los resultados del primero ya están en los
//!   registros donde los pide el segundo. El hilo `4g + r` lleva las filas g y g + 8.
//!
//! Como en [`super::simbolico`], los índices son polinomios. Los ejes repartidos (la fila del lote, la columna, `o` y `d`) van en bits, y
//! una copia de un valor es dar a cada bit un número o un bit del hilo. Lo demás se traduce con [`KernelBuilder`] tal cual, una vez por
//! copia, y dos copias con el mismo texto son la misma.
//!
//! **Lecturas entre varios** (`+juntas` en `OSIR_GPU_COOP`, para medir). Los warps de un bloque suelen llevar lotes que leen las mismas filas de una
//! tabla, o corridas alguna posición: varias consultas de la misma cabeza. Con esa opción hay otra función, para cuando se lanzan muchos warps,
//! en la que cada vuelta del bucle trae esas filas una sola vez, entre todos, a la memoria del bloque ([`Comun`]). Si los de un bloque no
//! leen lo mismo, van como siempre. Son los mismos números, así que son los mismos bits.
//!
//! **Qué es exacto.** Solo se reordena lo que tiene licencia: los `fold` de enteros que envuelven, los máximos y las sumas `reassoc` o
//! `approx`. Los productos son de f16 por f16, exactos en f32, y su suma no puede desbordar: un infinito o un NaN sale igual en
//! cualquier orden.
//!
//! **Qué se comprueba.** Antes de empezar, que ningún índice se sale. El final de un `fold` suele ser `min(16, quedan − 16·b)`, y de ahí sale
//! la cota de lo que se lee ([`Filas::cota`]). Si algo falla, corre el cuerpo elemento a elemento.

use super::*;
use std::collections::BTreeMap;

type R<T> = Result<T, String>;

/// La fila, o el lote, contando desde el principio de la salida.
const W: &str = "\u{1}w";

/// Los ejes de los que puede depender un valor: la fila dentro del lote, la columna, el índice de un `fold` repartido y el de un producto.
const FILA: u8 = 1;
const COL: u8 = 2;
const ORDEN: u8 = 4;
const DIM: u8 = 8;
const EJES: [(u8, char); 4] = [(FILA, 'f'), (COL, 'c'), (ORDEN, 'o'), (DIM, 'd')];
/// Los bits del hilo: g, r y, con una fila por warp, el hilo entero.
const HILO: [(char, &str, u32); 3] = [('G', "osir_g", 3), ('R', "osir_r", 2), ('H', "osir_lane", 5)];

fn bit(eje: char, i: u32) -> String {
    format!("\u{1}{eje}{i}")
}

/// Un eje de 2^n valores.
fn eje(c: char, n: u32) -> Poli {
    (0..n).fold(Poli::default(), |p, i| p.mas(&Poli::var(&bit(c, i)).escala(1 << i)))
}

fn es_bit(v: &str) -> bool {
    let mut c = v.chars();
    c.next() == Some('\u{1}') && c.next().is_some_and(|c| EJES.iter().any(|e| e.1 == c) || HILO.iter().any(|h| h.0 == c))
}

fn ejes_de(p: &Poli) -> u8 {
    EJES.iter().filter(|(_, c)| p.alguno(|v| v.starts_with(&format!("\u{1}{c}")))).map(|(e, _)| e).sum()
}

/// El mayor valor, si solo lleva bits y números.
fn tope_fijo(p: &Poli) -> Option<u64> {
    p.0.iter().try_fold(0u64, |s, (m, c)| m.iter().all(|v| es_bit(v)).then(|| s.checked_add(*c))?)
}

/// ¿Todos los coeficientes son de sumar?
fn suma(p: &Poli) -> bool {
    p.0.values().all(|c| *c < 1 << 63)
}

/// Cada átomo, por lo que vale.
fn cambia(p: &Poli, por: &[(String, Poli)]) -> R<Poli> {
    por.iter().try_fold(p.clone(), |p, (a, v)| {
        let (c, r) = p.separa(a).ok_or("un índice multiplica dos veces por lo mismo")?;
        Ok(if c.0.is_empty() { r } else { c.por(v).mas(&r) })
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
struct Copia {
    f: u32,
    c: u32,
    o: u32,
    d: u32,
}

impl Copia {
    fn de(self, ejes: u8) -> Self {
        let si = |e: u8, v: u32| if ejes & e != 0 { v } else { 0 };
        Copia { f: si(FILA, self.f), c: si(COL, self.c), o: si(ORDEN, self.o), d: si(DIM, self.d) }
    }
}

#[derive(Debug)]
struct Escalar {
    ejes: u8,
    tipo: TypeExpr,
    copias: HashMap<Copia, String>,
}

#[derive(Clone, Debug)]
enum Val {
    Indice(Poli),
    Sabido(bool),
    Escalar(Rc<Escalar>),
}

impl Val {
    fn ejes(&self) -> u8 {
        match self {
            Val::Indice(p) => ejes_de(p),
            Val::Sabido(_) => 0,
            Val::Escalar(e) => e.ejes,
        }
    }
}

type Env = HashMap<String, Val>;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Div,
    Rem,
    Min,
    /// La resta que no baja de cero.
    Resta,
    /// Una vuelta de un bucle: de 0 a x − 1.
    Vuelta,
}

/// Un número que es igual en todo el warp y no es un polinomio de otros.
#[derive(Clone, Debug)]
struct Atomo {
    op: Op,
    x: Poli,
    y: Poli,
}

fn atomo(i: usize) -> String {
    format!("\u{1}x{i}")
}

/// Un factor de un producto: 16 bits de memoria, o un f16 ya calculado.
enum Factor {
    Mem(String, String),
    Calc(String),
}

/// Lo que vale en un tramo del kernel: al salir de un bucle se olvida lo de dentro.
#[derive(Clone, Default)]
struct Ambito {
    leidas: HashMap<(String, Poli, String), String>,
    bases: HashMap<(String, Poli), String>,
    productos: HashMap<String, String>,
    visibles: Vec<usize>,
}

/// Unas filas de una tabla que leen todos los warps de un bloque en una vuelta de un bucle: `desde + vuelta·avanza + o·salto`, con `o` de 0 a
/// 15, y 2^`bits` números seguidos de cada una.
struct Comun {
    tabla: String,
    buf: String,
    desde: Poli,
    avanza: Poli,
    salto: Poli,
    bits: u32,
}

/// Cuántas filas de más se guardan de una tabla que leen `n` warps: cada uno puede ir corrido hasta n − 1 de la del primero.
fn sitios(n: u64) -> u64 {
    16 + n
}

/// El nombre de esas filas en la memoria del bloque, con su número detrás.
const COMUN: &str = "osir_sh";

/// Cuántas filas va corrido un warp respecto al primero de su bloque.
const CORRIDO: &str = "\u{1}j";

struct Filas<'a, 'k> {
    m: &'a Module,
    tipos: &'a HashMap<String, TypeExpr>,
    k: &'k mut KernelBuilder<'a>,
    /// 16 filas por warp, o una.
    lote: bool,
    /// Bits de la columna, sin las que sobran.
    bits_c: u32,
    bits_o: u32,
    bits_d: u32,
    /// Hasta dónde llega el `fold` repartido, si no es entero.
    fin: Option<Poli>,
    atomos: Vec<Atomo>,
    a: Ambito,
    /// Lo que se calcula y se comprueba una vez, antes de empezar.
    antes: Vec<String>,
    guardas: Vec<String>,
    /// Hasta dónde se ha comprobado ya cada entrada.
    hasta: Vec<(String, Poli)>,
    /// Dentro de un `fold` repartido entre los hilos: cada uno va por una vuelta y no se pueden juntar para otra cosa.
    repartido: bool,
    /// Lo que se escribe se va a borrar: solo interesa lo que comprueba.
    seco: bool,
    mma: usize,
    /// Los warps de un bloque que comparten lecturas, o 1.
    juntos: u64,
    /// La vuelta del bucle en el que se comparten, y qué.
    vuelta: Option<usize>,
    comunes: Vec<Comun>,
    comparte: bool,
}

impl<'a> Filas<'a, '_> {
    /// Qué vale cada bit de los ejes en una copia.
    fn reparto(&self, q: Copia) -> Vec<(String, Poli)> {
        let mut v = Vec::new();
        let mut pon = |e: char, bits: std::ops::Range<u32>, n: u32| v.extend(bits.clone().map(|i| (bit(e, i), Poli::lit(u64::from(n >> (i - bits.start) & 1)))));
        let mut hilo: Vec<(char, u32, char, u32)> = Vec::new();
        if self.lote {
            pon('f', 3..4, q.f);
            hilo.push(('f', 0, 'G', 3));
            // Cada instrucción da 8 columnas: las 2r y 2r + 1 son de este hilo.
            let nm = self.bits_c - 3;
            pon('c', 0..nm, q.c >> 1);
            pon('c', nm..nm + 1, q.c & 1);
            hilo.push(('c', nm + 1, 'R', 2));
            pon('o', 0..1, q.o & 1);
            pon('o', 3..4, q.o >> 1);
            hilo.push(('o', 1, 'R', 2));
            let r = self.r_de_d();
            pon('d', 0..r, q.d);
            if self.bits_d > r + 2 {
                pon('d', r + 2..self.bits_d, q.d >> r);
            }
            hilo.push(('d', r, 'R', 2));
        } else {
            pon('c', 0..self.bits_c - 5, q.c);
            hilo.push(('c', self.bits_c - 5, 'H', 5));
            if self.bits_o >= 5 {
                pon('o', 0..self.bits_o - 5, q.o);
                hilo.push(('o', self.bits_o - 5, 'H', 5));
            }
        }
        v.extend(hilo.into_iter().flat_map(|(e, desde, h, n)| (0..n).map(move |i| (bit(e, desde + i), Poli::var(&bit(h, i))))));
        v
    }

    /// Cada hilo pone 32 columnas seguidas de cada 128, o 16 de cada 64.
    fn r_de_d(&self) -> u32 {
        if self.bits_d >= 7 { 5 } else { 4 }
    }

    fn copias(&self, ejes: u8) -> Vec<Copia> {
        let n = |e: u8, v: u32| if ejes & e != 0 { v } else { 1 };
        let (f, c, o, d) = if self.lote { (2, (1 << self.bits_c) / 4, 4, (1 << self.bits_d) / 4) } else { (1, (1 << self.bits_c) / 32, 1 << self.bits_o.saturating_sub(5), 1) };
        let mut v = Vec::new();
        for f in 0..n(FILA, f) {
            for c in 0..n(COL, c) {
                for o in 0..n(ORDEN, o) {
                    v.extend((0..n(DIM, d)).map(|d| Copia { f, c, o, d }));
                }
            }
        }
        v
    }

    /// Un índice como expresión C. Los bits seguidos del hilo van juntos.
    fn texto(&mut self, p: &Poli) -> R<String> {
        let mut p = p.clone();
        let mut at: Vec<(String, String)> = vec![(L.to_string(), "osir_l".into()), (W.to_string(), "osir_warp".into()), (CORRIDO.to_string(), "osir_jd".into())];
        at.extend((0..self.atomos.len()).map(|i| (atomo(i), format!("osir_x{i}"))));
        for (h, nombre, n) in HILO {
            let mut i = 0;
            while i < n {
                let (c, mut r) = p.separa(&bit(h, i)).ok_or("un índice multiplica dos veces por el hilo")?;
                let mut j = i + 1;
                if !c.0.is_empty() {
                    while j < n {
                        let (c2, r2) = r.separa(&bit(h, j)).ok_or("un índice multiplica dos veces por el hilo")?;
                        if c2 != c.escala(1 << (j - i)) {
                            break;
                        }
                        (r, j) = (r2, j + 1);
                    }
                    let a = format!("\u{1}{h}{i}_{j}");
                    let t = match (i, j == n) {
                        (0, true) => format!("(ulong){nombre}"),
                        (_, true) => format!("(ulong)({nombre} >> {i})"),
                        _ => format!("(ulong)({nombre} >> {i} & {}u)", (1u32 << (j - i)) - 1),
                    };
                    p = r.mas(&c.por(&Poli::var(&a)));
                    at.push((a, t));
                }
                i = j;
            }
        }
        let at: Vec<(&str, String)> = at.iter().map(|(a, t)| (a.as_str(), t.clone())).collect();
        self.k.poli(&p, &at).map_err(|e| e.message)
    }

    /// Lo más que puede valer, como expresión de antes de empezar que marca `osir_ov` si da la vuelta.
    fn maximo(&mut self, p: &Poli) -> R<String> {
        if !suma(p) {
            return Err("un índice resta y podría dar la vuelta".into());
        }
        let bits: BTreeSet<String> = p.0.keys().flatten().filter(|v| es_bit(v)).cloned().collect();
        let p = cambia(p, &bits.into_iter().map(|b| (b, Poli::lit(1))).collect::<Vec<_>>())?;
        let at: Vec<(String, String)> = std::iter::once((L.to_string(), "osir_lm".to_string())).chain((0..self.atomos.len()).map(|i| (atomo(i), format!("osir_xm{i}")))).collect();
        let at: Vec<(&str, String)> = at.iter().map(|(a, t)| (a.as_str(), t.clone())).collect();
        self.k.poli_justo(&p, &at).map_err(|e| e.message)
    }

    fn guarda(&mut self, g: String) {
        if !self.guardas.contains(&g) {
            self.guardas.push(g);
        }
    }

    /// El átomo de `op(x, y)`, que se calcula donde estamos.
    fn atomo(&mut self, op: Op, x: &Poli, y: &Poli) -> R<Poli> {
        // Si solo interesa hasta dónde llega vale el de otro sitio, y en un bucle el de otro que no sea de los de fuera.
        let mismo = |i: &usize| (self.atomos[*i].op, &self.atomos[*i].x, &self.atomos[*i].y) == (op, x, y);
        let hecho = match (op == Op::Vuelta, self.seco) {
            (false, false) => self.a.visibles.iter().copied().find(mismo),
            (false, true) => (0..self.atomos.len()).find(mismo),
            (true, false) => None,
            (true, true) => (0..self.atomos.len()).find(|i| mismo(i) && !self.a.visibles.contains(i)),
        };
        if let Some(i) = hecho {
            if op == Op::Vuelta {
                self.a.visibles.push(i);
            }
            return Ok(Poli::var(&atomo(i)));
        }
        if x.alguno(es_bit) || y.alguno(es_bit) {
            return Err("un índice hace una cuenta que cambia de un hilo a otro y no se sabe seguir".into());
        }
        if matches!(op, Op::Div | Op::Rem) && y.cambia() {
            return Err("un índice divide por algo que cambia de una fila a otra".into());
        }
        let i = self.atomos.len();
        let (mx, my) = (self.maximo(x)?, self.maximo(y)?);
        let fija = !y.cambia();
        let m = match op {
            Op::Div => format!("osir_y{i} ? {mx} / osir_y{i} : 0ul"),
            Op::Rem => format!("min({mx}, osir_y{i} - 1ul)"),
            Op::Min => format!("min({mx}, osir_y{i})"),
            Op::Resta if fija => format!("osir_menos({mx}, osir_y{i})"),
            Op::Resta => mx,
            Op::Vuelta => format!("osir_menos({mx}, 1ul)"),
        };
        if op != Op::Vuelta && !(op == Op::Resta && !fija) {
            self.antes.push(format!("const ulong osir_y{i} = {my};"));
        }
        self.antes.push(format!("const ulong osir_xm{i} = {m};"));
        if matches!(op, Op::Div | Op::Rem) {
            self.guarda(format!("osir_y{i} != 0ul"));
        }
        if op != Op::Vuelta {
            let (x, y) = (self.texto(x)?, self.texto(y)?);
            self.k.push(format!("const ulong osir_x{i} = {};", match op {
                Op::Div => format!("{x} / {y}"),
                Op::Rem => format!("{x} % {y}"),
                Op::Min => format!("min({x}, {y})"),
                _ => format!("osir_menos({x}, {y})"),
            }));
        }
        self.atomos.push(Atomo { op, x: x.clone(), y: y.clone() });
        self.a.visibles.push(i);
        Ok(Poli::var(&atomo(i)))
    }

    /// `x / c` y `x % c`, si lo que no es múltiplo de `c` no llega a `c`.
    fn parte(&mut self, x: &Poli, c: u64) -> Option<(Poli, Poli)> {
        if c == 0 || !suma(x) {
            return None;
        }
        let (mut q, mut r) = (Poli::default(), Poli::default());
        for (m, k) in &x.0 {
            let de = |k: u64| if k == 0 { Poli::default() } else { Poli(BTreeMap::from([(m.clone(), k)])) };
            if m.is_empty() {
                (q, r) = (q.mas(&de(k / c)), r.mas(&de(k % c)));
            } else if k % c == 0 {
                q = q.mas(&de(k / c));
            } else {
                r = r.mas(&de(*k));
            }
        }
        if tope_fijo(&r)? >= c {
            return None;
        }
        self.no_da_la_vuelta(x).ok()?;
        Some((q, r))
    }

    /// Un número con partes que no se saben vale lo que dice su polinomio mientras no dé la vuelta: `maximo` lo marca.
    fn no_da_la_vuelta(&mut self, x: &Poli) -> R<()> {
        if tope_fijo(x).is_none() {
            let m = self.maximo(x)?;
            self.guarda(format!("{m} != 0xfffffffffffffffful"));
        }
        Ok(())
    }

    /// Un índice: del entorno, un argumento de fuera o un número.
    fn indice(&self, e: &Expr, env: &Env) -> Option<Poli> {
        match e {
            Expr::Lit(Literal::UInt(c), None) => Some(Poli::lit(*c)),
            Expr::Lit(Literal::UInt(c), Some(t)) if *t == TypeExpr::u64_wrap() => Some(Poli::lit(*c)),
            Expr::Var(v) => match env.get(v) {
                Some(Val::Indice(p)) => Some(p.clone()),
                None if self.tipos.get(v) == Some(&TypeExpr::u64_wrap()) => Some(Poli::var(v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Lo que da un nodo de cuentas con índices, sin escribir nada más que los números que son iguales en todo el warp.
    fn simbolo(&mut self, kind: &NodeKind, env: &Env) -> R<Option<Val>> {
        let u64t = TypeExpr::u64_wrap();
        Ok(match kind {
            NodeKind::Const { lit: Literal::UInt(c), ty } if *ty == u64t => Some(Val::Indice(Poli::lit(*c))),
            NodeKind::Const { lit: Literal::Bool(b), .. } => Some(Val::Sabido(*b)),
            NodeKind::Cast { target_ty, value } if *target_ty == u64t => self.indice(value, env).map(Val::Indice),
            NodeKind::PrimOp { name, args, .. } if name == "select" => match (&args[0], &args[1..]) {
                (Expr::Var(c), [a, b]) => match env.get(c) {
                    Some(Val::Sabido(c)) => match if *c { a } else { b } {
                        Expr::Var(v) => env.get(v).cloned(),
                        e => self.indice(e, env).map(Val::Indice),
                    },
                    _ => None,
                },
                _ => None,
            },
            NodeKind::PrimOp { name, sem, args } if name.starts_with("u64.") => {
                let [x, y] = args.as_slice() else { return Ok(None) };
                let (Some(x), Some(y)) = (self.indice(x, env), self.indice(y, env)) else { return Ok(None) };
                let envuelve = matches!(sem, Some(OpSem::Int(IntSem::Wrap)));
                let c = y.como_lit();
                let igual = !x.alguno(es_bit) && !y.alguno(es_bit);
                let divide = |s: &mut Self, c: Option<u64>| -> R<Option<(Poli, Poli)>> {
                    if let Some(p) = c.and_then(|c| s.parte(&x, c)) {
                        return Ok(Some(p));
                    }
                    Ok(None)
                };
                match &name[4..] {
                    "add" if envuelve => Some(Val::Indice(x.mas(&y))),
                    "sub" if envuelve => Some(Val::Indice(x.mas(&y.escala(u64::MAX)))),
                    "sub" if matches!(sem, Some(OpSem::Int(IntSem::Sat))) && igual => Some(Val::Indice(self.atomo(Op::Resta, &x, &y)?)),
                    "mul" if envuelve => Some(Val::Indice(x.por(&y))),
                    "shl" if envuelve && c.is_some_and(|c| c < 64) => Some(Val::Indice(x.escala(1 << c.unwrap_or(0)))),
                    op @ ("div" | "rem" | "shr" | "and") => {
                        let c = match op {
                            "shr" => c.filter(|c| *c < 64).map(|c| 1 << c),
                            "and" => c.and_then(|c| c.checked_add(1)).filter(|c| c.is_power_of_two()),
                            _ => c,
                        };
                        let cociente = matches!(op, "div" | "shr");
                        match divide(self, c)? {
                            Some((q, r)) => Some(Val::Indice(if cociente { q } else { r })),
                            None if igual && (c.is_some() || matches!(op, "div" | "rem")) => {
                                let y = c.map_or(y.clone(), Poli::lit);
                                Some(Val::Indice(self.atomo(if cociente { Op::Div } else { Op::Rem }, &x, &y)?))
                            }
                            None => None,
                        }
                    }
                    op @ ("min" | "max") => {
                        let menor = |a: &Poli, b: &Poli| suma(b) && tope_fijo(a).is_some_and(|a| a <= b.fijo());
                        let (x_menor, y_menor) = (menor(&x, &y), menor(&y, &x));
                        if x_menor || y_menor {
                            self.no_da_la_vuelta(if x_menor { &y } else { &x })?;
                        }
                        match (op, x_menor, y_menor) {
                            ("min", true, _) | ("max", _, true) => Some(Val::Indice(x)),
                            ("min", _, true) | ("max", true, _) => Some(Val::Indice(y)),
                            ("min", ..) if igual => Some(Val::Indice(self.atomo(Op::Min, &x, &y)?)),
                            _ => None,
                        }
                    }
                    op @ ("lt" | "le" | "gt" | "ge" | "eq" | "ne") => {
                        if !suma(&x) || !suma(&y) {
                            return Ok(None);
                        }
                        let (mx, my) = (tope_fijo(&x), tope_fijo(&y));
                        let antes = |hasta: Option<u64>, desde: u64, o_igual: bool| hasta.is_some_and(|h| h < desde || (o_igual && h == desde));
                        // (¿seguro que sí?, ¿seguro que no?)
                        let (si, no) = match op {
                            "lt" => (antes(mx, y.fijo(), false), antes(my, x.fijo(), true)),
                            "le" => (antes(mx, y.fijo(), true), antes(my, x.fijo(), false)),
                            "gt" => (antes(my, x.fijo(), false), antes(mx, y.fijo(), true)),
                            "ge" => (antes(my, x.fijo(), true), antes(mx, y.fijo(), false)),
                            _ => {
                                let (igual, no) = (x == y, antes(mx, y.fijo(), false) || antes(my, x.fijo(), false));
                                if op == "eq" { (igual, no) } else { (no, igual) }
                            }
                        };
                        if x != y && (si || no) {
                            self.no_da_la_vuelta(&x)?;
                            self.no_da_la_vuelta(&y)?;
                        }
                        if si || no { Some(Val::Sabido(si)) } else { None }
                    }
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// Una cota de un índice que se lee, en lo que se sabe antes de empezar. Si es la vuelta `o` de un `fold` que acaba en `h`, o ≤ h − 1; y si
    /// h = min(K, x − y), h + y ≤ x: así desaparecen los números del trozo y queda el final de verdad. Puede restar una constante. La resta no
    /// baja de cero, así que solo vale si no es cero: si sale de ella lo que acota el `fold`, que tiene alguna vuelta cuando se lee.
    fn cota(&self, p: &Poli) -> Poli {
        let mut p = p.clone();
        let dentro = |r: &Poli, q: &Poli| !q.0.is_empty() && q.0.iter().all(|(m, c)| r.0.get(m) == Some(c));
        let menos = |r: &Poli, q: &Poli| r.mas(&q.escala(u64::MAX));
        let mut restas = Vec::new();
        if let Some(h) = &self.fin {
            let mut r = p.clone();
            let mut c0: Option<Poli> = None;
            for i in 0..self.bits_o {
                let Some((c, q)) = r.separa(&bit('o', i)) else { return p };
                if *c0.get_or_insert(c.clone()) != c && c0.as_ref().is_some_and(|c0| c0.escala(1 << i) != c) {
                    return p;
                }
                r = q;
            }
            if let Some(c) = c0.filter(|c| !c.0.is_empty() && !c.cambia()) {
                p = menos(&r.mas(&c.por(h)), &c);
                let mut pila = vec![h.clone()];
                while let Some(h) = pila.pop() {
                    match self.atomos.iter().enumerate().find(|(i, _)| h == Poli::var(&atomo(*i))) {
                        Some((_, a)) if a.op == Op::Min => pila.extend([a.x.clone(), a.y.clone()]),
                        // Si x − y no es cero, x tampoco.
                        Some((i, a)) if a.op == Op::Resta => {
                            restas.push(i);
                            pila.push(a.x.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
        for i in (0..self.atomos.len()).rev() {
            let Some((c, r)) = p.separa(&atomo(i)) else { continue };
            let a = &self.atomos[i];
            if c.0.is_empty() || c.cambia() || !matches!(a.op, Op::Min | Op::Resta) {
                continue;
            }
            let otros = || self.atomos[..].iter().enumerate();
            if a.op == Op::Min {
                // min(K, x − y) + y ≤ x.
                let de_resta = [&a.x, &a.y].into_iter().find_map(|z| {
                    let (_, s) = otros().find(|(j, _)| restas.contains(j) && *z == Poli::var(&atomo(*j)))?;
                    dentro(&r, &c.por(&s.y)).then(|| menos(&r, &c.por(&s.y)).mas(&c.por(&s.x)))
                });
                if let Some(q) = de_resta {
                    p = q;
                    continue;
                }
            }
            // min(x, y) + (x − y, o cero) = x.
            let pareja = otros().find_map(|(j, s)| {
                let (min, resta) = if a.op == Op::Min { (a, s) } else { (s, a) };
                let suyos = min.op == Op::Min && resta.op == Op::Resta && ((&min.x, &min.y) == (&resta.x, &resta.y) || (&min.y, &min.x) == (&resta.x, &resta.y));
                let suya = c.por(&Poli::var(&atomo(j)));
                (suyos && dentro(&r, &suya)).then(|| menos(&r, &suya).mas(&c.por(&resta.x)))
            });
            if let Some(q) = pareja {
                p = q;
            } else if restas.contains(&i) && dentro(&r, &c.por(&a.y)) {
                p = menos(&r, &c.por(&a.y)).mas(&c.por(&a.x));
            }
        }
        p
    }

    /// Comprueba antes de empezar que un índice cae dentro.
    fn cabe(&mut self, buf: &str, p: &Poli) -> R<()> {
        if !suma(p) {
            return Err("un índice resta y podría dar la vuelta".into());
        }
        let c = self.cota(p);
        let bits: BTreeSet<String> = c.0.keys().flatten().filter(|v| es_bit(v)).cloned().collect();
        let c = cambia(&c, &bits.into_iter().map(|b| (b, Poli::lit(1))).collect::<Vec<_>>())?;
        if self.seco && self.hasta.iter().any(|(b, q)| b == buf && q.sin_fijo() == c.sin_fijo() && q.fijo() as i64 >= c.fijo() as i64) {
            return Ok(());
        }
        self.hasta.push((buf.to_string(), c.clone()));
        let (mas, menos): (Vec<_>, Vec<_>) = c.0.into_iter().partition(|(_, k)| *k < 1 << 63);
        let mas = self.maximo(&Poli(mas.into_iter().collect()))?;
        let menos = Poli(menos.into_iter().map(|(m, k)| (m, k.wrapping_neg())).collect());
        let len = if menos.0.is_empty() { format!("{buf}_len") } else { format!("osir_addo({buf}_len, {}, osir_ov)", self.maximo(&menos)?) };
        self.guarda(format!("{mas} < {len}"));
        Ok(())
    }

    /// ¿Va la vuelta `o` de esta copia? Vacío si van todas.
    fn si_orden(&mut self, p: &Poli) -> R<String> {
        let Some(h) = self.fin.clone() else { return Ok(String::new()) };
        let (p, h) = (self.texto(p)?, self.texto(&h)?);
        Ok(format!("{p} < {h}"))
    }

    /// La dirección de una lectura sin su parte fija, y esa parte en bytes.
    fn direccion(&mut self, s: &str, buf: &str, p: &Poli, bytes: u64) -> R<(String, u64)> {
        let clave = (s.to_string(), p.sin_fijo());
        let base = match self.a.bases.get(&clave) {
            Some(b) => b.clone(),
            None => {
                let t = self.texto(&clave.1.escala(bytes))?;
                let b = self.k.fresh();
                self.k.push(format!("const uchar* const {b} = (const uchar*){buf} + {t};"));
                self.a.bases.insert(clave, b.clone());
                b
            }
        };
        Ok((base, p.fijo() * bytes))
    }

    /// ¿Se puede leer de 16 en 16 bytes? Lo que no se sabe ya se comprueba antes de empezar.
    fn alineada(&mut self, buf: &str, p: &Poli, bytes: u64) -> R<bool> {
        let mut faltan = vec![format!("(ulong){buf}")];
        for (m, c) in &p.sin_fijo().0 {
            let c = c.wrapping_mul(bytes);
            if c % 16 == 0 {
                continue;
            }
            let de_fuera: Vec<String> = m.iter().filter(|v| !v.starts_with('\u{1}')).cloned().collect();
            if de_fuera.is_empty() {
                return Ok(false);
            }
            faltan.push(self.texto(&Poli(BTreeMap::from([(de_fuera, c)])))?);
        }
        self.guarda(format!("(({}) & 15ul) == 0ul", faltan.join(" | ")));
        Ok(true)
    }

    /// Los 16 bits de una lectura: la palabra donde están y si son los altos. Lee el bloque de 16 bytes.
    fn mitad(&mut self, s: &str, p: &Poli, si: &str) -> R<(String, bool)> {
        let buf = if s.starts_with(COMUN) {
            s.to_string()
        } else {
            let (buf, elem) = self.k.read_slice(s).map_err(|e| e.message)?;
            if !matches!(elem, TypeExpr::Float { width: FloatWidth::F16, .. }) {
                return Err(format!("`{s}` no es de f16"));
            }
            if !self.alineada(&buf, p, 2)? {
                return Err(format!("las filas de `{s}` no van de 16 en 16 bytes"));
            }
            buf
        };
        let (base, mas) = self.direccion(s, &buf, p, 2)?;
        let clave = (format!("{base} {}", mas / 16), Poli::default(), si.to_string());
        let v = match self.a.leidas.get(&clave) {
            Some(v) => v.clone(),
            None => {
                let v = self.k.fresh();
                let en = format!("(const uint*)({base} + {})", mas / 16 * 16);
                self.k.push(format!("const osir_v4<uint> {v} = {};", if si.is_empty() { format!("osir_lee4({en})") } else { format!("osir_lee4_si({si}, {en})") }));
                self.a.leidas.insert(clave, v.clone());
                v
            }
        };
        Ok((palabra(&v, (mas % 16 / 4) as u32), mas % 4 == 2))
    }

    /// Si las filas `idx` de `s` las leen todos los warps del bloque, dónde están en su memoria y con qué índice. Si no, las de siempre.
    fn comun(&mut self, s: &str, idx: &Poli) -> R<(String, Poli)> {
        let siempre = (s.to_string(), idx.clone());
        let Some(vuelta) = self.vuelta else { return Ok(siempre) };
        // Lo que multiplica a los bits de un eje, si va como el eje, y lo que queda.
        let quita = |p: &Poli, e: char, n: u32| -> Option<(Poli, Poli)> {
            let (c, mut r) = p.separa(&bit(e, 0))?;
            for i in 1..n {
                let (ci, q) = r.separa(&bit(e, i))?;
                if ci != c.escala(1 << i) {
                    return None;
                }
                r = q;
            }
            Some((c, r))
        };
        let (e, bits) = if ejes_de(idx) & DIM != 0 { ('d', self.bits_d) } else { ('c', self.bits_c) };
        let Some((uno, r)) = quita(idx, e, bits) else { return Ok(siempre) };
        let Some((salto, resto)) = quita(&r, 'o', 4) else { return Ok(siempre) };
        let Some((avanza, desde)) = resto.separa(&atomo(vuelta)) else { return Ok(siempre) };
        if uno.como_lit() != Some(1) || bits < 3 || resto.alguno(es_bit) || salto.cambia() || avanza.cambia() {
            return Ok(siempre);
        }
        let (buf, _) = self.k.read_slice(s).map_err(|e| e.message)?;
        if !self.alineada(&buf, &r, 2)? {
            return Ok(siempre);
        }
        let mismo = |c: &Comun| (&*c.tabla, &c.desde, &c.avanza, &c.salto, c.bits) == (s, &desde, &avanza, &salto, bits);
        let i = self.comunes.iter().position(mismo).unwrap_or_else(|| {
            self.comunes.push(Comun { tabla: s.to_string(), buf, desde, avanza, salto, bits });
            self.comunes.len() - 1
        });
        Ok((format!("{COMUN}{i}"), eje(e, bits).mas(&eje('o', 4).mas(&Poli::var(CORRIDO)).escala(1 << bits))))
    }

    /// Dos mitades en un registro, la primera en los bits bajos.
    fn juntas(a: &(String, bool), b: &(String, bool)) -> String {
        match (a, b) {
            ((x, false), (y, true)) if x == y => x.clone(),
            ((x, false), (y, false)) => format!("({x} & 0xffffu) | {y} << 16"),
            ((x, true), (y, true)) => format!("{x} >> 16 | ({y} & 0xffff0000u)"),
            ((x, false), (y, true)) => format!("({x} & 0xffffu) | ({y} & 0xffff0000u)"),
            ((x, true), (y, false)) => format!("{x} >> 16 | {y} << 16"),
        }
    }

    /// Una lectura para cada copia. Las que son seguidas van de 16 en 16 bytes.
    fn lee(&mut self, s: &str, p: &Poli, copias: &[Copia]) -> R<Vec<String>> {
        let Some(TypeExpr::Slice { cap: CapMode::Shr, .. }) = self.tipos.get(s) else { return Err(format!("`{s}` no es una entrada de solo lectura")) };
        let (buf, elem) = self.k.read_slice(s).map_err(|e| e.message)?;
        if self.k.atomic_slices.contains_key(&buf) {
            return Err(format!("`{s}` es atómico"));
        }
        let et = self.k.ty(&elem).map_err(|e| e.message)?;
        let bytes: u64 = match &elem {
            TypeExpr::Int { width, .. } => u64::from(int_bits(*width) / 8),
            TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
            TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
            _ => return Err(format!("no se leen elementos como los de `{s}`")),
        };
        self.cabe(&buf, p)?;
        if self.fin.is_some() && ejes_de(p) & ORDEN == 0 {
            return Err("un `fold` que puede quedar vacío lee algo que no depende de su índice".into());
        }
        let o = eje('o', self.bits_o);
        let suyas = copias
            .iter()
            .map(|q| {
                let por = self.reparto(*q);
                Ok((cambia(p, &por)?, self.si_orden(&cambia(&o, &por)?)?))
            })
            .collect::<R<Vec<(Poli, String)>>>()?;
        // Las palabras que se piden de cada bloque.
        let mut bloques: HashMap<(Poli, u64), HashSet<u64>> = HashMap::new();
        for (p, _) in &suyas {
            bloques.entry((p.sin_fijo(), p.fijo() * bytes / 16)).or_default().insert(p.fijo() % 4);
        }
        let mut salen = Vec::new();
        for (p, si) in suyas {
            let clave = (s.to_string(), p.clone(), si.clone());
            if let Some(v) = self.a.leidas.get(&clave) {
                salen.push(v.clone());
                continue;
            }
            let entero = bytes == 4 && bloques[&(p.sin_fijo(), p.fijo() / 4)].len() == 4 && self.alineada(&buf, &p, bytes)?;
            let (base, mas) = self.direccion(s, &buf, &p, bytes)?;
            let v = self.k.fresh();
            if entero {
                let en = format!("({base} + {})", mas / 16 * 16);
                let real = et == "float" && si.is_empty();
                self.k.push(match (real, si.as_str()) {
                    (true, _) => format!("const osir_v4<float> {v} = osir_lee4((const float*){en});"),
                    (_, "") => format!("const osir_v4<uint> {v} = osir_lee4((const uint*){en});"),
                    _ => format!("const osir_v4<uint> {v} = osir_lee4_si({si}, (const uint*){en});"),
                });
                for i in 0..4 {
                    let w = palabra(&v, i);
                    let w = if real || et == "uint" { w } else { format!("as_type<{et}>({w})") };
                    let suya = p.sin_fijo().mas(&Poli::lit(p.fijo() / 4 * 4 + u64::from(i)));
                    self.a.leidas.insert((s.to_string(), suya, si.clone()), w);
                }
            } else {
                let lee = format!("*(const {et}*)({base} + {mas})");
                self.k.push(if si.is_empty() { format!("const {et} {v} = {lee};") } else { format!("const {et} {v} = {si} ? {lee} : {et}(0);") });
                self.a.leidas.insert(clave.clone(), v);
            }
            salen.push(self.a.leidas[&clave].clone());
        }
        Ok(salen)
    }

    fn ejes_expr(&self, e: &Expr, env: &Env) -> u8 {
        match e {
            Expr::Var(v) => env.get(v).map_or(0, Val::ejes),
            Expr::Index(_, i) => self.ejes_expr(i, env),
            Expr::Field(b, _) => self.ejes_expr(b, env),
            Expr::Lit(..) => 0,
        }
    }

    /// Escribe un nodo una vez por cada copia de lo que lee.
    fn nodo(&mut self, r: RegionId, nid: NodeId, env: &mut Env) -> R<()> {
        let node = self.m.node(nid);
        if let Some(v) = self.simbolo(&node.kind, env)? {
            env.insert(node.bindings[0].clone(), v);
            return Ok(());
        }
        if !matches!(node.kind, NodeKind::Const { .. } | NodeKind::Cast { .. } | NodeKind::PrimOp { .. } | NodeKind::Call { .. } | NodeKind::FieldGet { .. }) {
            return Err(format!("el cuerpo lleva un `{}` que no se sabe repartir", node_kind_name(&node.kind)));
        }
        let (mut ejes, mut vars, mut lee) = (0, BTreeSet::new(), Vec::new());
        let mut raro = false;
        for_each_expr_in_kind(&node.kind, &mut |e| {
            ejes |= self.ejes_expr(e, env);
            match e {
                Expr::Var(v) => {
                    vars.insert(v.clone());
                }
                Expr::Index(s, i) => match (&**s, &**i) {
                    (Expr::Var(s), Expr::Var(i)) => lee.push((s.clone(), i.clone())),
                    _ => raro = true,
                },
                Expr::Field(..) => raro = true,
                Expr::Lit(..) => {}
            }
        });
        if raro {
            return Err("una expresión del cuerpo que no se sabe repartir".into());
        }
        let copias = self.copias(ejes);
        let mut leidos: Vec<Leidos> = vec![HashMap::new(); copias.len()];
        for (s, i) in &lee {
            let p = self.indice(&Expr::Var(i.clone()), env).ok_or_else(|| format!("el índice de una lectura de `{s}` no se sabe seguir"))?;
            let Some(TypeExpr::Slice { elem, .. }) = self.tipos.get(s) else { return Err(format!("`{s}` no es de fuera")) };
            for (l, v) in leidos.iter_mut().zip(self.lee(s, &p, &copias)?) {
                l.insert((s.clone(), i.clone()), (v, (**elem).clone()));
            }
        }
        if let Some(v) = self.producto_que_suele_ser_1(node, ejes, &copias, env)? {
            env.insert(node.bindings[0].clone(), v);
            return Ok(());
        }
        let mut salen: Vec<HashMap<Copia, String>> = vec![HashMap::new(); node.bindings.len()];
        let mut tipos = Vec::new();
        for (q, leidos) in copias.iter().zip(leidos) {
            self.pon_vars(vars.iter(), env, *q)?;
            self.k.leidos = Some(leidos);
            self.k.nodos(r, &[nid]).map_err(|e| e.message)?;
            tipos.clear();
            for (b, s) in node.bindings.iter().zip(&mut salen) {
                let (v, t) = self.k.locals[b].clone();
                s.insert(*q, v);
                tipos.push(t);
            }
        }
        for ((b, copias), tipo) in node.bindings.iter().zip(salen).zip(tipos) {
            env.insert(b.clone(), Val::Escalar(Rc::new(Escalar { ejes, tipo, copias })));
        }
        Ok(())
    }

    /// Lo que valen esos nombres en una copia.
    fn pon_vars<'v>(&mut self, vars: impl Iterator<Item = &'v String>, env: &Env, q: Copia) -> R<()> {
        self.k.locals.clear();
        let por = self.reparto(q);
        for v in vars {
            let suyo = match env.get(v) {
                None => continue, // Un argumento de la función.
                Some(Val::Indice(p)) => (self.texto(&cambia(p, &por)?)?, TypeExpr::u64_wrap()),
                Some(Val::Sabido(b)) => (b.to_string(), TypeExpr::Bool),
                Some(Val::Escalar(e)) => (e.copias[&q.de(e.ejes)].clone(), e.tipo.clone()),
            };
            self.k.locals.insert(v.clone(), suyo);
        }
        Ok(())
    }

    /// Un f32 por fila que multiplica a todas las columnas: si es 1 no hay nada que hacer, y con muchas columnas compensa mirarlo.
    fn producto_que_suele_ser_1(&mut self, node: &osir_core::Node, ejes: u8, copias: &[Copia], env: &Env) -> R<Option<Val>> {
        let NodeKind::PrimOp { name, args, .. } = &node.kind else { return Ok(None) };
        let [Expr::Var(a), Expr::Var(b)] = args.as_slice() else { return Ok(None) };
        if name != "f32.mul" || copias.len() < 16 || ejes & COL == 0 {
            return Ok(None);
        }
        let (Some(Val::Escalar(a)), Some(Val::Escalar(b))) = (env.get(a), env.get(b)) else { return Ok(None) };
        let (x, y) = if b.ejes & COL == 0 { (a, b) } else { (b, a) };
        if y.ejes & COL != 0 || y.ejes & !FILA != 0 {
            return Ok(None);
        }
        let mut salen = HashMap::new();
        for f in 0..if ejes & FILA != 0 { 2 } else { 1 } {
            let suyas: Vec<Copia> = copias.iter().filter(|q| q.f == f).copied().collect();
            let por = y.copias[&suyas[0].de(y.ejes)].clone();
            for q in &suyas {
                let v = self.k.fresh();
                self.k.push(format!("float {v} = {};", x.copias[&q.de(x.ejes)]));
                salen.insert(*q, v);
            }
            self.k.push(format!("if ({por} != 1.0f) {{"));
            for q in &suyas {
                self.k.push(format!("\t{0} = {0} * {por};", salen[q]));
            }
            self.k.push("}");
        }
        Ok(Some(Val::Escalar(Rc::new(Escalar { ejes, tipo: x.tipo.clone(), copias: salen }))))
    }

    /// El valor de una expresión que no es una lectura.
    fn valor(&mut self, e: &Expr, env: &Env, tipo: Option<&TypeExpr>) -> R<Val> {
        if let Expr::Var(v) = e
            && let Some(v) = env.get(v)
        {
            return Ok(v.clone());
        }
        if let Some(p) = self.indice(e, env) {
            return Ok(Val::Indice(p));
        }
        if matches!(e, Expr::Index(..) | Expr::Field(..)) {
            return Err("un bucle da una lectura sin más".into());
        }
        self.k.locals.clear();
        let (v, tipo) = self.k.expr(e, tipo).map_err(|e| e.message)?;
        Ok(Val::Escalar(Rc::new(Escalar { ejes: 0, tipo, copias: HashMap::from([(Copia::default(), v)]) })))
    }

    fn copia(&mut self, v: &Val, q: Copia) -> R<String> {
        Ok(match v {
            Val::Escalar(e) => e.copias[&q.de(e.ejes)].clone(),
            Val::Sabido(b) => b.to_string(),
            Val::Indice(p) => {
                let p = cambia(p, &self.reparto(q))?;
                self.texto(&p)?
            }
        })
    }

    /// Los nodos de una región, menos los de `sin`.
    fn region(&mut self, r: RegionId, env: &mut Env, sin: &[NodeId]) -> R<()> {
        let nodos: Vec<NodeId> = self.m.region(r).nodes.iter().filter(|n| !sin.contains(n)).copied().collect();
        let mut i = 0;
        while i < nodos.len() {
            match &self.m.node(nodos[i]).kind {
                NodeKind::Fold { start, end, .. } => {
                    // Los `fold` seguidos con las mismas vueltas que no se usan unos a otros comparten el bucle.
                    let mut j = i + 1;
                    let mut dados: HashSet<&String> = self.m.node(nodos[i]).bindings.iter().collect();
                    while let Some(n) = nodos.get(j).map(|n| self.m.node(*n)) {
                        let NodeKind::Fold { start: s, end: e, .. } = &n.kind else { break };
                        if (s, e) != (start, end) || self.usa(n, &dados) {
                            break;
                        }
                        dados.extend(&n.bindings);
                        j += 1;
                    }
                    self.pliegues(&nodos[i..j], env)?;
                    i = j;
                }
                NodeKind::ThetaWhile { .. } => {
                    self.bucle(nodos[i], env)?;
                    i += 1;
                }
                _ => {
                    self.nodo(r, nodos[i], env)?;
                    i += 1;
                }
            }
        }
        Ok(())
    }

    /// ¿Lee un nodo, o lo que lleva dentro, alguno de esos nombres?
    fn usa(&self, n: &osir_core::Node, nombres: &HashSet<&String>) -> bool {
        let mut si = false;
        let mut mira = |e: &Expr| {
            let mut usos = HashMap::new();
            cuenta_usos(e, &mut usos);
            si |= usos.keys().any(|v| nombres.contains(v));
        };
        for_each_expr_in_kind(&n.kind, &mut |e| mira(e));
        for r in child_regions(&n.kind) {
            terminator_exprs(&self.m.region(r).term).into_iter().for_each(&mut mira);
        }
        si || child_regions(&n.kind).into_iter().any(|r| self.m.region(r).nodes.iter().any(|n| self.usa(self.m.node(*n), nombres)))
    }

    /// De qué ejes depende lo que da una región, sin escribir nada.
    fn ejes_region(&self, r: RegionId, de: &mut HashMap<String, u8>) -> Vec<u8> {
        fn expr(e: &Expr, de: &HashMap<String, u8>) -> u8 {
            match e {
                Expr::Var(v) => de.get(v).copied().unwrap_or(0),
                Expr::Index(_, e) | Expr::Field(e, _) => expr(e, de),
                Expr::Lit(..) => 0,
            }
        }
        for id in &self.m.region(r).nodes {
            let n = self.m.node(*id);
            let mut todo = 0;
            for_each_expr_in_kind(&n.kind, &mut |e| todo |= expr(e, de));
            if let NodeKind::ThetaWhile { inits, acc_vars, body, .. } = &n.kind {
                let mut suyos: Vec<u8> = inits.iter().map(|e| expr(e, de)).collect();
                loop {
                    let mut dentro = de.clone();
                    dentro.extend(acc_vars.iter().cloned().zip(suyos.iter().copied()));
                    let nuevos: Vec<u8> = self.ejes_region(*body, &mut dentro)[1..].iter().zip(&suyos).map(|(a, b)| a | b).collect();
                    if nuevos == suyos {
                        break;
                    }
                    suyos = nuevos;
                }
                de.extend(n.bindings.iter().cloned().zip(suyos));
                continue;
            }
            for r in child_regions(&n.kind) {
                todo |= self.ejes_region(r, &mut de.clone()).into_iter().fold(0, |a, b| a | b);
            }
            de.extend(n.bindings.iter().map(|b| (b.clone(), todo)));
        }
        terminator_exprs(&self.m.region(r).term).into_iter().map(|e| expr(e, de)).collect()
    }

    /// `f32(a)·f32(b)` con los dos en f16: los factores y los nodos que hace la instrucción.
    fn factores(&self, body: RegionId, acc: &TypeExpr) -> Option<([Factor; 2], Vec<NodeId>)> {
        let TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { .. } } = acc else { return None };
        let nodo = |v: &str| self.m.region(body).nodes.iter().copied().find(|n| self.m.node(*n).bindings.iter().any(|b| b == v));
        let [Expr::Var(y)] = terminator_exprs(&self.m.region(body).term)[..] else { return None };
        let mul = nodo(y)?;
        let NodeKind::PrimOp { name, args, sem: Some(OpSem::Float(FloatSem::Approx { .. })) } = &self.m.node(mul).kind else { return None };
        let [Expr::Var(a), Expr::Var(b)] = args.as_slice() else { return None };
        if name != "f32.mul" {
            return None;
        }
        let mut nodos = vec![mul];
        let mut factor = |v: &str| {
            let id = nodo(v)?;
            let NodeKind::Cast { value, target_ty: TypeExpr::Float { width: FloatWidth::F32, .. } } = &self.m.node(id).kind else { return None };
            let f16 = |t: &TypeExpr| matches!(t, TypeExpr::Float { width: FloatWidth::F16, .. });
            let f = match value {
                Expr::Index(s, i) => match (&**s, &**i) {
                    (Expr::Var(s), Expr::Var(i)) if matches!(self.tipos.get(s), Some(TypeExpr::Slice { elem, .. }) if f16(elem)) => Factor::Mem(s.clone(), i.clone()),
                    _ => return None,
                },
                Expr::Var(h) => match &self.m.node(nodo(h)?).kind {
                    NodeKind::Cast { target_ty, .. } if f16(target_ty) => Factor::Calc(h.clone()),
                    _ => return None,
                },
                _ => return None,
            };
            nodos.push(id);
            Some(f)
        };
        let dos = [factor(a)?, factor(b)?];
        Some((dos, nodos))
    }

    fn ejes_factor(&self, f: &Factor, env: &Env) -> u8 {
        let (Factor::Mem(_, v) | Factor::Calc(v)) = f;
        env.get(v).map_or(0, Val::ejes)
    }

    fn pliegues(&mut self, nodos: &[NodeId], env: &mut Env) -> R<()> {
        let NodeKind::Fold { start, end, .. } = &self.m.node(nodos[0]).kind else { unreachable!() };
        if self.indice(start, env).and_then(|p| p.como_lit()) != Some(0) {
            return Err("un `fold` no empieza en 0".into());
        }
        let fin = self.indice(end, env).ok_or("no se sabe seguir el final de un `fold`")?;
        if fin.alguno(es_bit) {
            return Err("el final de un `fold` cambia de una fila a otra del lote".into());
        }
        let fijo = fin.como_lit();
        if self.lote {
            if let Some(d) = fijo.filter(|d| *d >= 64) {
                return nodos.iter().try_for_each(|n| self.pliegue_dim(*n, d, env));
            }
            // ¿No pasa de 16?
            let corto = |p: &Poli| p.como_lit().is_some_and(|c| (1..=16).contains(&c));
            let acotado = (0..self.atomos.len()).any(|i| fin == Poli::var(&atomo(i)) && self.atomos[i].op == Op::Min && (corto(&self.atomos[i].x) || corto(&self.atomos[i].y)));
            if corto(&fin) || acotado {
                return nodos.iter().try_for_each(|n| self.pliegue_orden(*n, &fin, env));
            }
        } else if let Some(n) = fijo.filter(|n| !self.repartido && n.is_power_of_two() && (32..=1024).contains(n)) {
            return nodos.iter().try_for_each(|id| self.pliegue_repartido(*id, n, env));
        }
        self.pliegue_largo(nodos, &fin, env)
    }

    /// Junta los valores de las copias `o` de un hilo y luego los de los hilos a cada una de esas distancias.
    fn reduce(&mut self, (op, ty): (ReduceOp, &TypeExpr), init: &str, ys: Vec<String>, saltos: &[u32]) -> R<String> {
        reduce_tree_ok(op, ty)?;
        let t = self.k.ty(ty).map_err(|e| e.message)?;
        // Repetir el valor inicial en un máximo no lo cambia. Una suma con licencia para reordenar no distingue el signo de un cero.
        let repite = matches!(op, ReduceOp::Max | ReduceOp::Min | ReduceOp::BitAnd | ReduceOp::BitOr);
        let nulo = matches!((op, init), (ReduceOp::Add, "0.0f" | "static_cast<int>(0ul)" | "static_cast<uint>(0ul)"));
        let mut acc = if repite || nulo { init.to_string() } else { reduce_identity(op, ty, &t)? };
        for y in ys {
            let e = self.k.reduce_step(op, ty, &acc, &y).map_err(|e| e.message)?;
            acc = self.nuevo(&t, &e);
        }
        for s in saltos {
            let otro = self.nuevo(&t, &format!("osir_shfl_xor({acc}, {s}u)"));
            let e = self.k.reduce_step(op, ty, &acc, &otro).map_err(|e| e.message)?;
            acc = self.nuevo(&t, &e);
        }
        if !repite && !nulo {
            let e = self.k.reduce_step(op, ty, init, &acc).map_err(|e| e.message)?;
            acc = self.nuevo(&t, &e);
        }
        Ok(acc)
    }

    /// Un temporal que no se comparte, aunque haya otro con el mismo texto.
    fn nuevo(&mut self, t: &str, e: &str) -> String {
        let v = self.k.fresh();
        self.k.push(format!("const {t} {v} = {e};"));
        v
    }

    /// Un `fold` de `n` vueltas entre los 32 hilos, `n`/32 seguidas cada uno.
    fn pliegue_repartido(&mut self, id: NodeId, n: u64, env: &mut Env) -> R<()> {
        let node = self.m.node(id);
        let NodeKind::Fold { op, acc_ty, init, idx_var, body, .. } = &node.kind else { unreachable!() };
        let antes = std::mem::replace(&mut self.bits_o, n.trailing_zeros());
        let mut suyo = env.clone();
        suyo.insert(idx_var.clone(), Val::Indice(eje('o', self.bits_o)));
        self.repartido = true;
        self.region(*body, &mut suyo, &[])?;
        self.repartido = false;
        let y = self.valor(terminator_exprs(&self.m.region(*body).term)[0], &suyo, Some(acc_ty))?;
        if (y.ejes() | self.ejes_expr(init, env)) & !ORDEN != 0 {
            return Err("un `fold` de tamaño fijo cambia de una columna a otra".into());
        }
        let init = self.valor(init, env, Some(acc_ty))?;
        let init = self.copia(&init, Copia::default())?;
        let ys = self.copias(ORDEN).into_iter().map(|q| self.copia(&y, q)).collect::<R<Vec<_>>>()?;
        let v = self.reduce((*op, acc_ty), &init, ys, &[16, 8, 4, 2, 1])?;
        self.bits_o = antes;
        env.insert(node.bindings[0].clone(), Val::Escalar(Rc::new(Escalar { ejes: 0, tipo: acc_ty.clone(), copias: HashMap::from([(Copia::default(), v)]) })));
        Ok(())
    }

    /// `fold` con las mismas vueltas, que solo se saben al correr. Si alguno depende de la columna, cada hilo las hace todas, en orden. Si no,
    /// se reparten entre los 32, si no lo está ya el de fuera.
    fn pliegue_largo(&mut self, nodos: &[NodeId], fin: &Poli, env: &mut Env) -> R<()> {
        let mut de: HashMap<String, u8> = env.iter().map(|(v, x)| (v.clone(), x.ejes())).collect();
        let mut ejes = Vec::new();
        for id in nodos {
            let NodeKind::Fold { op, acc_ty, init, body, .. } = &self.m.node(*id).kind else { unreachable!() };
            let y = self.ejes_region(*body, &mut de.clone())[0] | self.ejes_expr(init, env);
            ejes.push((y, reduce_tree_ok(*op, acc_ty).is_ok()));
            de.extend(self.m.node(*id).bindings.iter().map(|b| (b.clone(), y)));
        }
        let reparte = !self.lote && !self.repartido && ejes.iter().all(|(e, libre)| *e == 0 && *libre);
        let mut accs: Vec<HashMap<Copia, String>> = Vec::new();
        for (id, (e, _)) in nodos.iter().zip(&ejes) {
            let NodeKind::Fold { op, acc_ty, init, .. } = &self.m.node(*id).kind else { unreachable!() };
            let t = self.k.ty(acc_ty).map_err(|e| e.message)?;
            let v = self.valor(init, env, Some(acc_ty))?;
            let mut suyos = HashMap::new();
            for q in self.copias(*e) {
                let desde = if reparte { reduce_identity(*op, acc_ty, &t)? } else { self.copia(&v, q)? };
                let a = self.k.fresh();
                self.k.push(format!("{t} {a} = {desde};"));
                suyos.insert(q, a);
            }
            accs.push(suyos);
        }
        let max = self.maximo(fin)?;
        self.guarda(format!("{max} <= 0xfffffffful"));
        let hasta = self.texto(fin)?;
        let (guardado, vistos) = (self.a.clone(), self.k.vistos.clone());
        let v = self.atomo(Op::Vuelta, fin, &Poli::default())?;
        let c = format!("osir_x{}", self.atomos.len() - 1);
        self.k.push(if reparte { format!("for (ulong {c} = (ulong)osir_lane; {c} < {hasta}; {c} += 32ul) {{") } else { format!("for (ulong {c} = 0ul; {c} < {hasta}; ++{c}) {{") });
        self.k.depth += 1;
        let de_fuera = self.repartido;
        self.repartido |= reparte;
        for ((id, (e, _)), accs) in nodos.iter().zip(&ejes).zip(&accs) {
            let NodeKind::Fold { op, acc_ty, idx_var, body, .. } = &self.m.node(*id).kind else { unreachable!() };
            let mut suyo = env.clone();
            suyo.insert(idx_var.clone(), Val::Indice(v.clone()));
            self.region(*body, &mut suyo, &[])?;
            let y = self.valor(terminator_exprs(&self.m.region(*body).term)[0], &suyo, Some(acc_ty))?;
            for q in self.copias(*e) {
                let (a, y) = (&accs[&q], self.copia(&y, q)?);
                let mas = self.k.reduce_step(*op, acc_ty, a, &y).map_err(|e| e.message)?;
                self.k.push(format!("{a} = {mas};"));
            }
        }
        self.repartido = de_fuera;
        self.k.depth -= 1;
        self.k.push("}");
        (self.a, self.k.vistos) = (guardado, vistos);
        for ((id, (e, _)), mut accs) in nodos.iter().zip(&ejes).zip(accs) {
            let NodeKind::Fold { op, acc_ty, init, .. } = &self.m.node(*id).kind else { unreachable!() };
            if reparte {
                let init = self.valor(init, env, Some(acc_ty))?;
                let init = self.copia(&init, Copia::default())?;
                let suyo = accs[&Copia::default()].clone();
                let v = self.reduce((*op, acc_ty), &init, vec![suyo], &[16, 8, 4, 2, 1])?;
                accs.insert(Copia::default(), v);
            }
            env.insert(self.m.node(*id).bindings[0].clone(), Val::Escalar(Rc::new(Escalar { ejes: *e, tipo: acc_ty.clone(), copias: accs })));
        }
        Ok(())
    }

    /// Un `fold` de hasta 16 vueltas dentro de un lote: una suma o un máximo de cada fila, o el producto que da las columnas.
    fn pliegue_orden(&mut self, id: NodeId, fin: &Poli, env: &mut Env) -> R<()> {
        let node = self.m.node(id);
        let NodeKind::Fold { op, acc_ty, init, idx_var, body, .. } = &node.kind else { unreachable!() };
        if self.fin.is_some() || self.bits_o != 0 {
            return Err("un `fold` repartido dentro de otro".into());
        }
        self.bits_o = 4;
        self.fin = (fin.como_lit() != Some(16)).then(|| fin.clone());
        let mut suyo = env.clone();
        suyo.insert(idx_var.clone(), Val::Indice(eje('o', 4)));
        let ini = self.valor(init, env, Some(acc_ty))?;
        let producto = if *op == ReduceOp::Add { self.factores(*body, acc_ty) } else { None };
        let mut hecho = None;
        if let Some((factores, sin)) = producto {
            self.region(*body, &mut suyo, &sin)?;
            let [a, b] = factores;
            let (a, b) = if self.ejes_factor(&a, &suyo) & COL == 0 { (a, b) } else { (b, a) };
            if let (Factor::Calc(p), Factor::Mem(v, vi)) = (&a, &b)
                && (self.ejes_factor(&a, &suyo) | FILA, self.ejes_factor(&b, &suyo)) == (FILA | ORDEN, ORDEN | COL)
            {
                hecho = Some(self.valores(p, (v, vi), &ini, &suyo)?);
            } else {
                self.region_de(*body, &sin, &mut suyo)?;
            }
        } else {
            self.region(*body, &mut suyo, &[])?;
        }
        let v = match hecho {
            Some(copias) => Escalar { ejes: FILA | COL, tipo: acc_ty.clone(), copias },
            None => {
                let y = self.valor(terminator_exprs(&self.m.region(*body).term)[0], &suyo, Some(acc_ty))?;
                let ejes = (y.ejes() & !ORDEN) | ini.ejes();
                if ejes & !FILA != 0 {
                    return Err("una suma por columnas que no es un producto de f16".into());
                }
                let t = self.k.ty(acc_ty).map_err(|e| e.message)?;
                let nada = reduce_identity(*op, acc_ty, &t)?;
                let mut copias = HashMap::new();
                for q in self.copias(ejes) {
                    let init = self.copia(&ini, q)?;
                    // En un máximo, lo que no hay vale como lo inicial.
                    let nada = if matches!(op, ReduceOp::Max | ReduceOp::Min) { &init } else { &nada };
                    let mut ys = Vec::new();
                    for o in 0..4 {
                        let q = Copia { o, ..q };
                        let y = self.copia(&y, q)?;
                        let si = self.hay(q)?;
                        ys.push(if si.is_empty() { y } else { self.k.tmp(&t, format!("({si} ? {y} : {nada})")) });
                    }
                    let v = self.reduce((*op, acc_ty), &init, ys, &[1, 2])?;
                    copias.insert(q, v);
                }
                Escalar { ejes, tipo: acc_ty.clone(), copias }
            }
        };
        (self.fin, self.bits_o) = (None, 0);
        env.insert(node.bindings[0].clone(), Val::Escalar(Rc::new(v)));
        Ok(())
    }

    /// Solo esos nodos de una región.
    fn region_de(&mut self, r: RegionId, nodos: &[NodeId], env: &mut Env) -> R<()> {
        let sin: Vec<NodeId> = self.m.region(r).nodes.iter().filter(|n| !nodos.contains(n)).copied().collect();
        self.region(r, env, &sin)
    }

    /// Si la vuelta de esa copia existe, en un temporal; vacío si existen todas.
    fn hay(&mut self, q: Copia) -> R<String> {
        let o = cambia(&eje('o', 4), &self.reparto(q))?;
        let si = self.si_orden(&o)?;
        Ok(if si.is_empty() { si } else { self.k.tmp("bool", si) })
    }

    /// `init + Σ_o p[fila, o]·v[o, columna]`: cada instrucción da 8 columnas, separadas por tantas como instrucciones hay, y así cada hilo lee y
    /// escribe columnas seguidas.
    fn valores(&mut self, p: &str, (v, vi): (&str, &str), init: &Val, env: &Env) -> R<HashMap<Copia, String>> {
        let Some(Val::Escalar(p)) = env.get(p).cloned() else { return Err("un factor no se ha calculado".into()) };
        let idx = self.indice(&Expr::Var(vi.to_string()), env).ok_or("el índice de los valores no se sabe seguir")?;
        let (buf, _) = self.k.read_slice(v).map_err(|e| e.message)?;
        self.cabe(&buf, &idx)?;
        let (v, idx) = self.comun(v, &idx)?;
        let mut regs = Vec::new();
        for (f, c) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let mut dos = Vec::new();
            for d in 0..2 {
                let q = Copia { f, o: 2 * c + d, ..Copia::default() };
                let (x, si) = (p.copias[&q.de(p.ejes)].clone(), self.hay(q)?);
                dos.push(if si.is_empty() { x } else { format!("({si} ? {x} : osir_hbits(0))") });
            }
            regs.push(self.k.tmp("uint", format!("osir_par16({}, {})", dos[0], dos[1])));
        }
        let nm = 1u32 << (self.bits_c - 3);
        let n = self.mma;
        let mut salen = HashMap::new();
        for m in 0..nm {
            let mut desde = Vec::new();
            for f in 0..2 {
                for d in 0..2 {
                    let q = Copia { f, c: 2 * m + d, ..Copia::default() };
                    desde.push(self.copia(init, q)?);
                    salen.insert(q, format!("osir_m{n}_{m}[{}]", 2 * f + d));
                }
            }
            self.k.push(format!("float osir_m{n}_{m}[4] = {{{}}};", desde.join(", ")));
        }
        let mut mitades = HashMap::new();
        for o in 0..4 {
            let q = Copia { o, ..Copia::default() };
            let si = self.hay(q)?;
            // La columna la pone B, y ahí el hilo lleva la g.
            let mut por: Vec<(String, Poli)> = self.reparto(q).into_iter().filter(|(b, _)| !b.starts_with("\u{1}c")).collect();
            let bajos = por.len();
            por.extend((0..self.bits_c - 3).map(|i| (bit('c', i), Poli::default())));
            por.extend((0..3).map(|i| (bit('c', self.bits_c - 3 + i), Poli::var(&bit('G', i)))));
            for m in 0..nm {
                for i in 0..self.bits_c - 3 {
                    por[bajos + i as usize].1 = Poli::lit(u64::from(m >> i & 1));
                }
                let p = cambia(&idx, &por)?;
                mitades.insert((o, m), self.mitad(&v, &p, &si)?);
            }
        }
        for m in 0..nm {
            let x: Vec<String> = [0, 2].map(|o| Self::juntas(&mitades[&(o, m)], &mitades[&(o + 1, m)])).to_vec();
            self.k.push(format!("osir_mma_f16(osir_m{n}_{m}, {}, {}, {});", regs.join(", "), x[0], x[1]));
        }
        self.mma += nm as usize;
        Ok(salen)
    }

    /// `Σ_d a[fila, d]·b[o, d]`, con `n` columnas.
    fn pliegue_dim(&mut self, id: NodeId, n: u64, env: &mut Env) -> R<()> {
        let node = self.m.node(id);
        let NodeKind::Fold { op, acc_ty, init, idx_var, body, .. } = &node.kind else { unreachable!() };
        let producto = if *op == ReduceOp::Add && n.is_power_of_two() && n <= 1024 { self.factores(*body, acc_ty) } else { None };
        let Some((factores, sin)) = producto else { return Err("un `fold` largo dentro del lote no es un producto de f16".into()) };
        if self.bits_o != 4 {
            return Err("un producto fuera de un `fold` de 16".into());
        }
        self.bits_d = n.trailing_zeros();
        let mut suyo = env.clone();
        suyo.insert(idx_var.clone(), Val::Indice(eje('d', self.bits_d)));
        // Lo de la consulta no depende de `o`: aunque el `fold` de fuera pueda quedar vacío, se puede leer.
        let fin = self.fin.take();
        let hecho = self.region(*body, &mut suyo, &sin);
        self.fin = fin;
        hecho?;
        let [a, b] = factores;
        let (a, b) = if self.ejes_factor(&a, &suyo) & ORDEN == 0 { (a, b) } else { (b, a) };
        let Factor::Mem(s, i) = &b else { return Err("el segundo factor del producto no sale de memoria".into()) };
        if self.ejes_factor(&a, &suyo) != FILA | DIM || self.ejes_factor(&b, &suyo) != ORDEN | DIM {
            return Err("los factores de un producto no dependen cada uno de lo suyo".into());
        }
        let Val::Escalar(ini) = self.valor(init, env, Some(acc_ty))? else { return Err("un producto empieza en algo raro".into()) };
        if ini.ejes != 0 {
            return Err("un producto empieza en algo que cambia".into());
        }
        let ini = ini.copias[&Copia::default()].clone();
        let regs = self.lado_a(&a, &suyo)?;
        let idx = self.indice(&Expr::Var(i.clone()), &suyo).ok_or("el índice de un factor no se sabe seguir")?;
        let clave = format!("{regs:?} {s} {idx:?} {:?} {ini}", self.fin);
        let nombre = match self.a.productos.get(&clave) {
            Some(n) => n.clone(),
            None => {
                let (buf, _) = self.k.read_slice(s).map_err(|e| e.message)?;
                self.cabe(&buf, &idx)?;
                let nombre = format!("osir_m{}", self.mma);
                let (s, idx) = self.comun(s, &idx)?;
                let mitades = self.lado_b(&s, &idx)?;
                for (c, mitades) in mitades.iter().enumerate() {
                    self.k.push(format!("float {nombre}_{c}[4] = {{{ini}, {ini}, {ini}, {ini}}};"));
                    for (u, r) in regs.iter().enumerate() {
                        let x: Vec<String> = [0, 2].map(|d| Self::juntas(&mitades[4 * u + d], &mitades[4 * u + d + 1])).to_vec();
                        self.k.push(format!("osir_mma_f16({nombre}_{c}, {}, {}, {});", r.join(", "), x[0], x[1]));
                    }
                    self.mma += regs.len();
                }
                self.a.productos.insert(clave, nombre.clone());
                nombre
            }
        };
        let copias = self.copias(FILA | ORDEN).into_iter().map(|q| (q, format!("{nombre}_{}[{}]", q.o >> 1, 2 * q.f + (q.o & 1)))).collect();
        self.bits_d = 0;
        env.insert(node.bindings[0].clone(), Val::Escalar(Rc::new(Escalar { ejes: FILA | ORDEN, tipo: acc_ty.clone(), copias })));
        Ok(())
    }

    /// Los registros de A de cada instrucción: las columnas 4u y 4u + 1 de las filas g y g + 8, y luego las dos siguientes.
    fn lado_a(&mut self, a: &Factor, env: &Env) -> R<Vec<Vec<String>>> {
        let n = (1u32 << self.bits_d) / 4;
        let mut mitades: HashMap<(u32, u32), (String, bool)> = HashMap::new();
        let mut calc: Option<Rc<Escalar>> = None;
        match a {
            Factor::Calc(v) => match env.get(v) {
                Some(Val::Escalar(e)) => calc = Some(e.clone()),
                _ => return Err("un factor no se ha calculado".into()),
            },
            Factor::Mem(s, i) => {
                let idx = self.indice(&Expr::Var(i.clone()), env).ok_or("el índice de un factor no se sabe seguir")?;
                let (buf, _) = self.k.read_slice(s).map_err(|e| e.message)?;
                let fin = self.fin.take();
                let hecho = self.cabe(&buf, &idx);
                self.fin = fin;
                hecho?;
                for f in 0..2 {
                    for d in 0..n {
                        let p = cambia(&idx, &self.reparto(Copia { f, d, ..Copia::default() }))?;
                        mitades.insert((f, d), self.mitad(s, &p, "")?);
                    }
                }
            }
        }
        let mut salen = Vec::new();
        for u in 0..n / 4 {
            let mut r = Vec::new();
            for (f, d) in [(0, 0), (1, 0), (0, 2), (1, 2)] {
                let d = 4 * u + d;
                let t = match &calc {
                    Some(e) => {
                        let de = |d| &e.copias[&Copia { f, d, ..Copia::default() }.de(e.ejes)];
                        format!("osir_par16({}, {})", de(d), de(d + 1))
                    }
                    None => Self::juntas(&mitades[&(f, d)], &mitades[&(f, d + 1)]),
                };
                r.push(self.k.tmp("uint", t));
            }
            salen.push(r);
        }
        Ok(salen)
    }

    /// Los 16 bits que pone cada hilo en B, para las vueltas 0 a 7 y para las 8 a 15: el hilo lleva la g.
    fn lado_b(&mut self, s: &str, idx: &Poli) -> R<[Vec<(String, bool)>; 2]> {
        let mut salen = [Vec::new(), Vec::new()];
        for c in 0..2u32 {
            let de_o: Vec<(String, Poli)> = (0..3).map(|i| (bit('o', i), Poli::var(&bit('G', i)))).chain([(bit('o', 3), Poli::lit(u64::from(c)))]).collect();
            let o = cambia(&eje('o', 4), &de_o)?;
            let si = self.si_orden(&o)?;
            let si = if si.is_empty() { si } else { self.k.tmp("bool", si) };
            for d in 0..(1u32 << self.bits_d) / 4 {
                let mut por: Vec<(String, Poli)> = self.reparto(Copia { d, ..Copia::default() }).into_iter().filter(|(b, _)| b.starts_with("\u{1}d")).collect();
                por.extend(de_o.iter().cloned());
                let p = cambia(idx, &por)?;
                salen[c as usize].push(self.mitad(s, &p, &si)?);
            }
        }
        Ok(salen)
    }

    /// Lo que un producto de dentro de un bucle saca de fuera de él se calcula antes: los registros de la consulta.
    fn adelanta(&mut self, r: RegionId, env: &Env) -> R<()> {
        for id in &self.m.region(r).nodes {
            let kind = &self.m.node(*id).kind;
            if let NodeKind::Fold { op: ReduceOp::Add, acc_ty, end: Expr::Lit(Literal::UInt(n), _), idx_var, body, .. } = kind
                && self.lote
                && *n >= 64
                && n.is_power_of_two()
                && let Some((factores, sin)) = self.factores(*body, acc_ty)
            {
                for f in factores {
                    let (Factor::Mem(_, v) | Factor::Calc(v)) = &f;
                    // Los nodos de los que sale, si todo lo demás es de fuera del bucle.
                    let (mut faltan, mut suyos) = (HashSet::from([v.clone()]), Vec::new());
                    for n in self.m.region(*body).nodes.iter().rev().filter(|n| !sin.contains(n)) {
                        let n_ = self.m.node(*n);
                        if n_.bindings.iter().any(|b| faltan.remove(b)) {
                            suyos.push(*n);
                            for_each_expr_in_kind(&n_.kind, &mut |e| {
                                let mut usos = HashMap::new();
                                cuenta_usos(e, &mut usos);
                                faltan.extend(usos.into_keys());
                            });
                        }
                    }
                    if !faltan.iter().all(|v| v == idx_var || env.contains_key(v) || self.tipos.contains_key(v)) {
                        continue;
                    }
                    self.bits_d = n.trailing_zeros();
                    let mut dentro = env.clone();
                    dentro.insert(idx_var.clone(), Val::Indice(eje('d', self.bits_d)));
                    self.region_de(*body, &suyos, &mut dentro)?;
                    if self.ejes_factor(&f, &dentro) == FILA | DIM {
                        self.lado_a(&f, &dentro)?;
                    }
                    self.bits_d = 0;
                }
            }
            for r in child_regions(kind) {
                self.adelanta(r, env)?;
            }
        }
        Ok(())
    }

    /// Un bucle con estado, igual en todo el warp: tantas vueltas como diga su tope.
    fn bucle(&mut self, id: NodeId, env: &mut Env) -> R<()> {
        let node = self.m.node(id);
        let NodeKind::ThetaWhile { max, inits, acc_vars, body, .. } = &node.kind else { unreachable!() };
        let fin = self.indice(max, env).ok_or("no se sabe seguir el tope de un bucle")?;
        if fin.alguno(es_bit) {
            return Err("el tope de un bucle cambia de una fila a otra del lote".into());
        }
        let mut ejes: Vec<u8> = inits.iter().map(|e| self.ejes_expr(e, env)).collect();
        loop {
            let mut de: HashMap<String, u8> = env.iter().map(|(v, x)| (v.clone(), x.ejes())).collect();
            de.extend(acc_vars.iter().cloned().zip(ejes.iter().copied()));
            let nuevos: Vec<u8> = self.ejes_region(*body, &mut de)[1..].iter().zip(&ejes).map(|(a, b)| a | b).collect();
            if nuevos == ejes {
                break;
            }
            ejes = nuevos;
        }
        self.adelanta(*body, env)?;
        let mut accs = Vec::new();
        for (e, suyos) in inits.iter().zip(&ejes) {
            let v = self.valor(e, env, None)?;
            let Val::Escalar(ini) = &v else { return Err("un bucle lleva un índice de una vuelta a otra".into()) };
            let t = self.k.ty(&ini.tipo).map_err(|e| e.message)?;
            let mut copias = HashMap::new();
            for q in self.copias(*suyos) {
                let (a, desde) = (self.k.fresh(), self.copia(&v, q)?);
                self.k.push(format!("{t} {a} = {desde};"));
                copias.insert(q, a);
            }
            accs.push(Rc::new(Escalar { ejes: *suyos, tipo: ini.tipo.clone(), copias }));
        }
        let hasta = self.texto(&fin)?;
        let desde = self.k.lines.len();
        if self.juntos > 1 && !self.seco && self.vuelta.is_none() {
            self.k.depth += 1;
            let mma = self.mma;
            self.vuelta = Some(self.atomos.len());
            let hecho = self.vueltas(node, &fin, None, &accs, env);
            self.vuelta = None;
            let c = hecho?;
            self.k.depth -= 1;
            let (cuerpo, comunes) = (self.k.lines.split_off(desde), std::mem::take(&mut self.comunes));
            if !comunes.is_empty() {
                self.comparte = true;
                self.a_medias(&c, &hasta, cuerpo, &comunes)?;
                self.k.push("} else {");
                self.k.depth += 1;
                self.mma = mma;
                self.vueltas(node, &fin, Some(&hasta), &accs, env)?;
                self.k.depth -= 1;
                self.k.push("}");
                env.extend(node.bindings.iter().cloned().zip(accs.into_iter().map(Val::Escalar)));
                return Ok(());
            }
            self.mma = mma;
        }
        self.vueltas(node, &fin, Some(&hasta), &accs, env)?;
        env.extend(node.bindings.iter().cloned().zip(accs.into_iter().map(Val::Escalar)));
        Ok(())
    }

    /// Las vueltas de un bucle hasta `hasta`, o solo lo de dentro si no se dice. Devuelve el nombre de la vuelta.
    fn vueltas(&mut self, node: &'a osir_core::Node, fin: &Poli, hasta: Option<&str>, accs: &[Rc<Escalar>], env: &Env) -> R<String> {
        let NodeKind::ThetaWhile { idx_var, acc_vars, body, .. } = &node.kind else { unreachable!() };
        let (guardado, vistos) = (self.a.clone(), self.k.vistos.clone());
        let v = self.atomo(Op::Vuelta, fin, &Poli::default())?;
        let c = format!("osir_x{}", self.atomos.len() - 1);
        if let Some(hasta) = hasta {
            self.k.push(format!("for (ulong {c} = 0ul; {c} < {hasta}; ++{c}) {{"));
        }
        self.k.depth += 1;
        let mut suyo = env.clone();
        suyo.insert(idx_var.clone(), Val::Indice(v));
        suyo.extend(acc_vars.iter().cloned().zip(accs.iter().map(|a| Val::Escalar(a.clone()))));
        self.region(*body, &mut suyo, &[])?;
        let ys = terminator_exprs(&self.m.region(*body).term);
        let sigue = match ys[0] {
            Expr::Lit(Literal::Bool(b), _) => *b,
            Expr::Var(v) => matches!(suyo.get(v), Some(Val::Sabido(true))),
            _ => false,
        };
        if !sigue {
            return Err("un bucle puede acabar antes de su tope".into());
        }
        let mut pon = Vec::new();
        for (y, a) in ys[1..].iter().zip(accs) {
            let y = self.valor(y, &suyo, Some(&a.tipo))?;
            let t = self.k.ty(&a.tipo).map_err(|e| e.message)?;
            for q in self.copias(a.ejes) {
                let y = self.copia(&y, q)?;
                if y != a.copias[&q] {
                    let v = self.nuevo(&t, &y);
                    pon.push(format!("{} = {v};", a.copias[&q]));
                }
            }
        }
        pon.into_iter().for_each(|l| self.k.push(l));
        self.k.depth -= 1;
        if hasta.is_some() {
            self.k.push("}");
        }
        (self.a, self.k.vistos) = (guardado, vistos);
        Ok(c)
    }

    /// El bucle de vuelta `c` en el que los warps del bloque traen entre todos lo que leen. Queda abierto el `if` de los bloques que pueden.
    fn a_medias(&mut self, c: &str, hasta: &str, cuerpo: Vec<String>, comunes: &[Comun]) -> R<()> {
        let (n, hilos) = (self.juntos, 32 * self.juntos);
        let mut desde = Vec::new();
        for z in comunes {
            desde.push((self.texto(&z.desde)?, self.texto(&z.avanza)?, self.texto(&z.salto)?));
        }
        let ancho = comunes.len() + 1;
        self.k.push(format!("// Los {n} warps del bloque leen las mismas filas, o corridas alguna: si es así, las traen entre todos a su memoria."));
        self.k.push(format!("OSIR_SHARED ulong osir_jq[{}];", n * ancho as u64));
        self.k.push("const uint osir_jw = osir_lid() / 32u;");
        self.k.push(format!("bool osir_j = osir_warp - (ulong)osir_jw + {n}ul <= osir_lw;"));
        self.k.push("ulong osir_jv = 0ul, osir_jd = 0ul, osir_jp = 0ul;");
        self.k.push(format!("ulong {};", (0..comunes.len()).map(|i| format!("osir_jb{i} = 0ul")).collect::<Vec<_>>().join(", ")));
        self.k.push("if (osir_j) {");
        self.k.depth += 1;
        self.k.push("if (osir_lane == 0u) {");
        self.k.depth += 1;
        self.k.push(format!("osir_jq[osir_jw * {ancho}u] = {hasta};"));
        for (i, d) in desde.iter().enumerate() {
            self.k.push(format!("osir_jq[osir_jw * {ancho}u + {}u] = {};", i + 1, d.0));
        }
        self.k.depth -= 1;
        self.k.push("}");
        self.k.push("osir_bloque();");
        for i in 0..comunes.len() {
            self.k.push(format!("osir_jb{i} = osir_jq[{}];", i + 1));
        }
        self.k.push(format!("for (uint osir_i = 0u; osir_i < {n}u; ++osir_i) {{"));
        self.k.depth += 1;
        self.k.push("ulong osir_e = 0ul;");
        self.k.push(format!("while (osir_e < {n}ul && osir_jb0 + osir_e * ({}) != osir_jq[osir_i * {ancho}u + 1u]) ++osir_e;", desde[0].2));
        self.k.push(format!("osir_j = osir_j && osir_e < {n}ul;"));
        for (i, d) in desde.iter().enumerate().skip(1) {
            self.k.push(format!("osir_j = osir_j && osir_jb{i} + osir_e * ({}) == osir_jq[osir_i * {ancho}u + {}u];", d.2, i + 1));
        }
        self.k.push("if (osir_i == osir_jw) osir_jd = osir_e;");
        self.k.push("osir_jp = max(osir_jp, osir_e);");
        self.k.push(format!("osir_jv = max(osir_jv, osir_jq[osir_i * {ancho}u]);"));
        self.k.depth -= 1;
        self.k.push("}");
        self.k.depth -= 1;
        self.k.push("}");
        self.k.push("if (osir_j) {");
        self.k.depth += 1;
        let mut total = 0;
        for (i, z) in comunes.iter().enumerate() {
            let trozos = sitios(n) << (z.bits - 3);
            total += 16 * trozos;
            self.k.push(format!("OSIR_SHARED osir_v4<uint> {COMUN}{i}[{trozos}];"));
        }
        if total > super::formas::COMPARTIDA as u64 {
            return Err(format!("lo que leen a la vez {n} warps son {total} bytes, y no caben en la memoria del bloque"));
        }
        self.k.push(format!("for (ulong {c} = 0ul; {c} < osir_jv; ++{c}) {{"));
        self.k.depth += 1;
        // Primero todas las lecturas y después lo que se escribe: así se esperan una vez y no una por cada una.
        let mut pon = Vec::new();
        for (i, (z, (_, avanza, salto))) in comunes.iter().zip(&desde).enumerate() {
            let (por, trozos) = (1u64 << (z.bits - 3), sitios(n) << (z.bits - 3));
            for j in 0..trozos.div_ceil(hilos) {
                let (t, v) = (self.k.fresh(), self.k.fresh());
                self.k.push(format!("const uint {t} = osir_lid() + {}u;", j * hilos));
                let en = self.k.fresh();
                self.k.push(format!("const ulong {en} = osir_jb{i} + {c} * ({avanza}) + (ulong)({t} / {por}u) * ({salto}) + 8ul * (ulong)({t} % {por}u);"));
                // Las de más allá del final no las pide nadie.
                let si = self.k.fresh();
                self.k.push(format!("const bool {si} = (ulong)({t} / {por}u) < 16ul + osir_jp && {en} < {0}_len && {0}_len - {en} >= 8ul;", z.buf));
                self.k.push(format!("const osir_v4<uint> {v} = osir_lee4_si({si}, (const uint*)({} + {en}));", z.buf));
                pon.push(if (j + 1) * hilos <= trozos { format!("{COMUN}{i}[{t}] = {v};") } else { format!("if ({t} < {trozos}u) {COMUN}{i}[{t}] = {v};") });
            }
        }
        pon.into_iter().for_each(|l| self.k.push(l));
        self.k.push("osir_bloque();");
        // Un warp puede tener una vuelta menos que otro, y sigue trayendo lo que le toca.
        self.k.push(format!("if ({c} < {hasta}) {{"));
        self.k.lines.extend(cuerpo);
        self.k.push("}");
        self.k.push(format!("if ({c} + 1ul < osir_jv) osir_bloque();"));
        self.k.depth -= 1;
        self.k.push("}");
        self.k.depth -= 1;
        Ok(())
    }

    /// Los nombres que en una columna de las que sobran no valen lo que en las demás, y los nodos que hacen otra cosa. Deja en `cola` los índices
    /// de esa columna.
    fn cambian(&mut self, r: RegionId, main: &Env, cola: &mut Env) -> R<(HashSet<String>, Vec<NodeId>)> {
        let mut salen: HashSet<String> = cola.keys().cloned().collect();
        let mut nodos = Vec::new();
        for id in &self.m.region(r).nodes {
            let n = self.m.node(*id);
            let sabidos = match &n.kind {
                NodeKind::PrimOp { name, args, .. } => name.starts_with("u64.") && args.iter().all(|a| self.indice(a, cola).is_some()),
                NodeKind::Cast { value, .. } => self.indice(value, cola).is_some(),
                NodeKind::Const { .. } => true,
                _ => false,
            };
            let v = if sabidos { self.simbolo(&n.kind, cola)? } else { None };
            let igual = match (&v, n.bindings.first().and_then(|b| main.get(b))) {
                (Some(Val::Indice(a)), Some(Val::Indice(b))) => a == b,
                (Some(Val::Sabido(a)), Some(Val::Sabido(b))) => a == b,
                (Some(_), _) => false,
                (None, _) => !self.usa(n, &salen.iter().collect()),
            };
            if !igual {
                nodos.push(*id);
            }
            if let (NodeKind::ThetaWhile { .. }, false) = (&n.kind, igual) {
                self.cambian_en_bucle(n, &mut salen);
            } else if !igual {
                salen.extend(n.bindings.iter().cloned());
            }
            if let Some(v) = v {
                cola.insert(n.bindings[0].clone(), v);
            }
        }
        Ok((salen, nodos))
    }

    /// ¿Lee algo de memoria un nodo, o lo que lleva dentro?
    fn lee_algo(&self, id: NodeId) -> bool {
        let mut si = false;
        let kind = &self.m.node(id).kind;
        for_each_expr_in_kind(kind, &mut |e| si |= matches!(e, Expr::Index(..)));
        si || child_regions(kind).into_iter().any(|r| self.m.region(r).nodes.iter().any(|n| self.lee_algo(*n)))
    }

    /// Comprueba lo que lee una de esas columnas aunque no lo use: si cae fuera, el programa atrapa. Escribe los nodos que cambian y lo borra.
    fn comprueba_de_mas(&mut self, r: RegionId, nodos: &[NodeId], main: &Env, cola: Env) -> R<()> {
        if !nodos.iter().any(|n| self.lee_algo(*n)) {
            return Ok(());
        }
        let mut env = main.clone();
        env.extend(cola);
        let (lineas, mma, a, vistos) = (self.k.lines.len(), self.mma, self.a.clone(), self.k.vistos.clone());
        self.seco = true;
        self.region_de(r, nodos, &mut env)?;
        self.seco = false;
        self.k.lines.truncate(lineas);
        (self.mma, self.a, self.k.vistos) = (mma, a, vistos);
        Ok(())
    }

    /// Cuáles de los estados de un bucle cambian: los que salen, vuelta a vuelta, de algo que cambia.
    fn cambian_en_bucle(&self, n: &osir_core::Node, salen: &mut HashSet<String>) {
        let NodeKind::ThetaWhile { max, inits, acc_vars, body, .. } = &n.kind else { return };
        let lee = |e: &Expr, de: &HashSet<String>| {
            let mut usos = HashMap::new();
            cuenta_usos(e, &mut usos);
            usos.keys().any(|v| de.contains(v))
        };
        let mut dentro = salen.clone();
        dentro.extend(acc_vars.iter().zip(inits).filter(|(_, e)| lee(e, salen)).map(|(a, _)| a.clone()));
        loop {
            let antes = dentro.len();
            for id in &self.m.region(*body).nodes {
                let n = self.m.node(*id);
                if self.usa(n, &dentro.iter().collect()) {
                    dentro.extend(n.bindings.iter().cloned());
                }
            }
            let ys = terminator_exprs(&self.m.region(*body).term);
            if lee(max, salen) || lee(ys[0], &dentro) {
                dentro.extend(acc_vars.iter().cloned());
            }
            dentro.extend(acc_vars.iter().zip(&ys[1..]).filter(|(_, e)| lee(e, &dentro)).map(|(a, _)| a.clone()).collect::<Vec<_>>());
            if dentro.len() == antes {
                break;
            }
        }
        salen.extend(n.bindings.iter().zip(acc_vars).filter(|(_, a)| dentro.contains(*a)).map(|(b, _)| b.clone()));
    }

    /// Lo que vale una expresión del final en una de esas columnas.
    fn de_mas(&mut self, r: RegionId, e: &Expr, main: &Env, (cola, cambian): (&mut Env, &HashSet<String>), tipo: &TypeExpr) -> R<Val> {
        let Expr::Var(v) = e else { return self.valor(e, cola, Some(tipo)) };
        if let Some(x) = cola.get(v) {
            return Ok(x.clone());
        }
        if !cambian.contains(v) {
            return self.valor(e, main, Some(tipo));
        }
        let id = self.m.region(r).nodes.iter().copied().find(|n| self.m.node(*n).bindings.contains(v)).ok_or("falta un nodo")?;
        let kind = &self.m.node(id).kind;
        if let NodeKind::PrimOp { name, args, .. } = kind
            && name == "select"
            && let Val::Sabido(c) = self.de_mas(r, &args[0], main, (cola, cambian), &TypeExpr::Bool)?
        {
            let x = self.de_mas(r, &args[if c { 1 } else { 2 }], main, (cola, cambian), tipo)?;
            cola.insert(v.clone(), x.clone());
            return Ok(x);
        }
        let mut usos = HashMap::new();
        for_each_expr_in_kind(kind, &mut |e| cuenta_usos(e, &mut usos));
        let mut vars: Vec<String> = usos.into_keys().filter(|w| main.contains_key(w)).collect();
        vars.sort();
        for w in vars {
            let x = self.de_mas(r, &Expr::Var(w.clone()), main, (cola, cambian), tipo)?;
            cola.insert(w, x);
        }
        self.nodo(r, id, cola)?;
        Ok(cola[v].clone())
    }

    /// Las escrituras de unas columnas: de cuatro en cuatro si van seguidas.
    fn escribe(&mut self, (tout, bytes): (&str, u64), ys: &[(Poli, String)]) -> R<()> {
        let mut orden: Vec<&(Poli, String)> = ys.iter().collect();
        orden.sort_by_key(|a| (a.0.sin_fijo(), a.0.fijo()));
        let mut i = 0;
        while i < orden.len() {
            let (p, _) = orden[i];
            let base = self.texto(&p.sin_fijo())?;
            let seguidas = bytes == 4 && p.fijo() % 4 == 0 && orden.len() >= i + 4 && (1..4).all(|j| orden[i + j].0 == p.mas(&Poli::lit(j as u64)));
            if seguidas && self.alineada("out_buf", p, bytes)? {
                let suyas: Vec<&str> = orden[i..i + 4].iter().map(|x| x.1.as_str()).collect();
                self.k.push(format!("osir_pon4a(out_buf + {base} + {}ul, ({tout})({}), ({tout})({}), ({tout})({}), ({tout})({}));", p.fijo(), suyas[0], suyas[1], suyas[2], suyas[3]));
                i += 4;
            } else {
                self.k.push(format!("out_buf[{base} + {}ul] = {};", p.fijo(), orden[i].1));
                i += 1;
            }
        }
        Ok(())
    }
}

impl FnLowerer<'_> {
    /// Los kernels de una salida en filas, o por qué no se puede. `None` si el cuerpo no va por filas de tamaño fijo.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::metal) fn por_filas(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<Vec<(String, MetalKernel)>> {
        cuda().then(|| formas::politica(self.m.schedules.get(&self.func.name)))??;
        let ancho = self.m.region(body).nodes.iter().find_map(|n| match &self.m.node(*n).kind {
            NodeKind::PrimOp { name, args, .. } if matches!(name.as_str(), "u64.div" | "u64.rem") && args[0] == Expr::Var(idx_var.into()) => match &args[1] {
                Expr::Lit(Literal::UInt(w), _) => Some(*w),
                _ => None,
            },
            _ => None,
        })?;
        let enteras = if ancho == 0 { 0 } else { 1u64 << ancho.ilog2() };
        if !(32..=4096).contains(&enteras) || ancho - enteras > 4 {
            return None;
        }
        // ¿Hay productos dentro de un bucle?
        let mut pila = vec![(body, false)];
        let mut lote = false;
        while let Some((r, dentro)) = pila.pop() {
            for n in &self.m.region(r).nodes {
                let kind = &self.m.node(*n).kind;
                lote |= dentro && matches!(kind, NodeKind::Fold { acc_ty: TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { .. } }, op: ReduceOp::Add, .. });
                pila.extend(child_regions(kind).into_iter().map(|r| (r, dentro || matches!(kind, NodeKind::ThetaWhile { .. }))));
            }
        }
        if lote && enteras < 64 {
            return None;
        }
        let mut salen = match self.escribe_filas(nid, (out_name, out_ty), idx_var, body, types, name, threads, (ancho, enteras, lote, 1)) {
            Ok(k) => vec![k],
            Err(e) => {
                self.out.formas.borrow_mut().push(format!("las filas de {ancho} columnas van elemento a elemento: {e}"));
                return None;
            }
        };
        // Quien lanza los kernels del texto suelto espera uno por bucle.
        if let Some(n) = formas::juntas().filter(|_| lote && self.out.ranged) {
            match self.escribe_filas(nid, (out_name, out_ty), idx_var, body, types, &format!("{name}_juntas"), threads, (ancho, enteras, lote, n)) {
                Ok(k) if k.1.buffers == salen[0].1.buffers => salen.push(k),
                Ok(_) => {}
                Err(e) => self.out.formas.borrow_mut().push(format!("los warps de un bloque no comparten lecturas: {e}")),
            }
        }
        Some(salen)
    }

    #[allow(clippy::too_many_arguments)]
    fn escribe_filas(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
        (ancho, enteras, lote, juntos): (u64, u64, bool, u64),
    ) -> R<(String, MetalKernel)> {
        let di = |e: LowerError| e.message;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.depth = 1;
        k.vistos = Some(HashMap::new());
        k.nan_en_uno = true;
        let tout = k.ty(out_ty).map_err(di)?;
        let bytes: u64 = match out_ty {
            TypeExpr::Int { width, .. } => u64::from(int_bits(*width) / 8),
            TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
            TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
            _ => return Err("la salida no es de números".into()),
        };
        let filas = if lote { 16 } else { 1 };
        let por_warp = ancho * filas;
        let mut f = Filas {
            m: self.m,
            tipos: types,
            k: &mut k,
            lote,
            bits_c: enteras.trailing_zeros(),
            bits_o: 0,
            bits_d: 0,
            fin: None,
            atomos: Vec::new(),
            a: Ambito::default(),
            antes: Vec::new(),
            guardas: Vec::new(),
            hasta: Vec::new(),
            repartido: false,
            seco: false,
            mma: 0,
            juntos,
            vuelta: None,
            comunes: Vec::new(),
            comparte: false,
        };
        let fila = Poli::var(L).escala(filas).mas(&if lote { eje('f', 4) } else { Poli::default() });
        let e = fila.escala(ancho).mas(&eje('c', f.bits_c));
        let mut env: Env = HashMap::from([(idx_var.to_string(), Val::Indice(e.clone()))]);
        f.region(body, &mut env, &[])?;
        let y = terminator_exprs(&self.m.region(body).term)[0];
        let v = f.valor(y, &env, Some(out_ty))?;
        // Las filas se cuentan desde la primera del tramo.
        let en_salida = |p: &Poli| cambia(p, &[(L.to_string(), Poli::var(W))]);
        let mut ys = Vec::new();
        for q in f.copias(FILA | COL) {
            let p = en_salida(&cambia(&e, &f.reparto(q))?)?;
            ys.push((p, f.copia(&v, q)?));
        }
        f.escribe((&tout, bytes), &ys)?;
        if ancho > enteras {
            f.k.push(format!("if ({} == 0u) {{", if lote { "osir_r" } else { "osir_lane" }));
            f.k.depth += 1;
            let (mut ys, mut otras) = (Vec::new(), Vec::new());
            for i in enteras..ancho {
                let e = fila.escala(ancho).mas(&Poli::lit(i));
                let mut cola: Env = HashMap::from([(idx_var.to_string(), Val::Indice(e.clone()))]);
                let (cambian, nodos) = f.cambian(body, &env, &mut cola)?;
                otras.push((nodos, cola.clone()));
                let v = f.de_mas(body, y, &env, (&mut cola, &cambian), out_ty)?;
                for q in f.copias(FILA) {
                    let p = en_salida(&cambia(&e, &f.reparto(q))?)?;
                    ys.push((p, f.copia(&v, q)?));
                }
            }
            f.escribe((&tout, bytes), &ys)?;
            f.k.depth -= 1;
            f.k.push("}");
            for (nodos, cola) in otras {
                f.comprueba_de_mas(body, &nodos, &env, cola)?;
            }
        }
        if juntos > 1 && !f.comparte {
            return Err("no hay un bucle en el que lean lo mismo".into());
        }
        let shared_bytes: usize = f
            .comunes
            .iter()
            .map(|c| (sitios(juntos) as usize) * (1usize << c.bits) * 2)
            .sum();
        crate::layout::civic::verify_filas_tile(lote, f.bits_c, juntos, shared_bytes, formas::COMPARTIDA)
            .ok_or_else(|| "el reparto por filas no supera la comprobación CIVIC".to_string())?;
        let (antes, guardas, mma) = (std::mem::take(&mut f.antes), std::mem::take(&mut f.guardas), f.mma);
        if k.traps {
            return Err("alguna cuenta puede atrapar".into());
        }
        k.finish();
        let rapido = std::mem::take(&mut k.lines).join("\n");

        // Si algo no cuadra, elemento a elemento.
        let u64t = TypeExpr::u64_wrap();
        (k.vistos, k.leidos, k.nan_en_uno) = (None, None, false);
        k.locals = HashMap::from([(idx_var.to_string(), ("idx".into(), u64t))]);
        let ys = k.body(body, &[Some(out_ty.clone())]).map_err(di)?;
        k.push(format!("out_buf[gid] = {};", ys[0].0));
        k.finish();
        let siempre = std::mem::take(&mut k.lines).join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let mut params: Vec<CudaParam> = vec![(tout, "out_buf".into(), false), ("uint".into(), "n".into(), true)];
        let (xp, xb) = k.extra_params_cuda().map_err(di)?;
        params.extend(xp);
        bufs.extend(xb);
        let (lista, pro) = cuda_params(&params);
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        // Los warps de un bloque: los que leen lo mismo van seguidos.
        let hilos = if juntos > 1 { 32 * juntos } else if lote { 128 } else { 256 };
        let desde = if juntos > 1 { formas::JUNTAS_DESDE } else { 1 };
        let que = if lote { format!("un warp por lote de 16 filas de {ancho} columnas, con {mma} instrucciones mma por vuelta") } else { format!("un warp por fila de {ancho} columnas") };
        let entre = if juntos > 1 { format!(" que leen entre todos lo que comparten, desde {desde} warps") } else { String::new() };
        self.out.formas.borrow_mut().push(format!("{que}, y bloques de {} warps{entre}", hilos / 32));
        let fname = self.func.name.clone();
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic CUDA kernel lowered from RVSDG `par_for` in `{fname}`, {que}\n\
             // Buffers: {desc}\n\
             extern \"C\" __global__ void {name}(\n{lista}) {{\n{pro}\
             \t// osir-lanes 32: un warp por cada {por_warp} elementos\n\
             \t// osir-tile {por_warp}: los elementos de cada warp\n\
             \t// osir-forma {desde} {hilos} {por_warp} 1 {name}: desde cuántos warps, y con qué bloque\n\
             \tconst uint osir_lane = osir_gid() % 32u, osir_g = osir_lane / 4u, osir_r = osir_lane % 4u;\n\
             \t(void)osir_g;\n\
             \t(void)osir_r;\n\
             \tconst ulong osir_warp = (ulong)(osir_gid() / 32u);\n\
             \tconst ulong osir_nw = osir_hilos() >= 32u ? (ulong)(osir_hilos() / 32u) : ((ulong)n + {menos}ul) / {por_warp}ul;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             #if OSIR_COOP\n\
             \tbool osir_ov = false;\n\
             \tconst ulong osir_lw = (ulong)n / {por_warp}ul, osir_l0 = osir_lo / {por_warp}ul, osir_lm = osir_l0 + osir_lw - 1ul;\n\
             {antes}\
             \tconst bool osir_ok = osir_lw != 0ul && osir_lw * {por_warp}ul == (ulong)n && osir_l0 * {por_warp}ul == osir_lo && osir_lw <= osir_nw{guardas};\n\
             \tif (osir_ok && !osir_ov) {{\n\
             \t\tif (osir_warp >= osir_lw) return;\n\
             \t\tconst ulong osir_l = osir_l0 + osir_warp;\n\
             \t\t(void)osir_l;\n\
             {rapido}\n\
             {sub_flag}\
             \t\treturn;\n\
             \t}}\n\
             #endif\n\
             \tfor (ulong osir_i = osir_warp * 32ul + osir_lane; osir_i < (ulong)n; osir_i += osir_nw * 32ul) {{\n\
             \t\tconst uint gid = (uint)osir_i;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             {siempre}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            menos = por_warp - 1,
            base = if k.ranged { "osir_base" } else { "0ul" },
            antes = antes.iter().map(|l| format!("\t{l}\n")).collect::<String>(),
            guardas = guardas.iter().map(|g| format!(" && {g}")).collect::<String>(),
        );
        let kernel = MetalKernel { function: fname, name: name.to_string(), node: nid, kind: MetalKernelKind::For, threads: threads.clone(), buffers: bufs, lanes: 32, tile: por_warp as u32 };
        Ok((text, kernel))
    }
}
