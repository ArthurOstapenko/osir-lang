//! Cómo se reparten las columnas de un producto entre los hilos de un warp.
//!
//! La instrucción multiplica 16 filas de A por 8 columnas de B y suma sobre K columnas. El hilo `4g + r` pone de A las filas
//! g y g + 8, de B la columna g, y se queda del resultado con las filas g y g + 8 en las columnas 2r y 2r + 1. Los que tienen
//! el mismo r ponen las mismas columnas de la suma. Como la suma se puede reordenar, da igual cuáles, siempre que A y B
//! pongan las mismas en el mismo sitio: se eligen para leer 16 bytes seguidos y no tener que mover bits.

use super::super::*;
use super::simbolico::*;

/// Lo que cabe en un factor de la instrucción.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Formato {
    Entero { bits: u32, signo: bool },
    F16,
    Bf16,
    F32,
}

/// Los dos factores de una columna: el de los pesos (depende de `o`) y el de la entrada (de `t`), en 32 bits.
type Factores = (Vec<Bit>, Vec<Bit>);
/// Cuál de los dos.
type Factor = fn(&Factores) -> &Vec<Bit>;

/// Un producto de cada columna.
pub(super) struct Producto {
    pub cols: Vec<Factores>,
    pub fa: Formato,
    pub fb: Formato,
}

/// Lecturas de un slice con el mismo índice salvo una constante. Todo en bytes: `fila` por fila, `grupo` por vuelta del bucle y `col` por
/// cada columna, si no son seguidas. Con los pesos en paneles, `fila` es lo que hay de una a otra dentro de uno, y `panel`, cuántas lleva y
/// lo que hay de un panel a otro.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Zona {
    pub slice: String,
    pub bytes: u64,
    pub de_pesos: bool,
    pub panel: Option<(u64, Poli)>,
    pub fila: Poli,
    pub grupo: Poli,
    pub resto: Poli,
    pub col: Poli,
}

/// Un bloque de 16 bytes: la zona, las columnas de `Zona::col` hasta él y los bytes desde ahí.
pub(super) type Bloque = (usize, u64, u64);

/// `(palabra >> desp) & masc`, con `desp` negativo hacia la izquierda, de la palabra de 32 bits que está `palabra` más allá de
/// `bloque`, que va en bytes. Con `nivel`, de lo que queda de esa palabra, como f32, al quitarle tantas veces sus 16 bits altos.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Trozo {
    pub zona: usize,
    pub col: u64,
    pub bloque: u64,
    pub palabra: u32,
    pub nivel: u32,
    pub desp: i32,
    pub masc: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Registro {
    pub fijo: u32,
    pub trozos: Vec<Trozo>,
}

impl Registro {
    fn cuentas(&self) -> usize {
        self.trozos.iter().map(Trozo::cuentas).sum::<usize>() + self.trozos.len().saturating_sub(1) + usize::from(self.fijo != 0)
    }
}

impl Trozo {
    pub fn en(&self) -> Bloque {
        (self.zona, self.col, self.bloque)
    }
    /// ¿Hace falta la máscara después de mover la palabra?
    pub fn recorta(&self) -> bool {
        let quedan = if self.desp >= 0 { u32::MAX >> self.desp } else { u32::MAX << -self.desp };
        self.masc != quedan
    }
    fn cuentas(&self) -> usize {
        usize::from(self.desp != 0) + usize::from(self.recorta())
    }
}

/// Una parte de un factor: `ancho` bits por columna desde el bit `desde`, que valen 2^`desde` cada uno si es entero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Plano {
    pub nivel: u32,
    pub desde: u32,
    pub signo: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Reparto {
    /// Bits por columna en los registros de la instrucción.
    pub ancho: u32,
    pub planos_a: Vec<Plano>,
    pub planos_b: Vec<Plano>,
    /// `a[plano][unidad]`: el registro del hilo con r = 0. Cada instrucción usa dos unidades.
    pub a: Lado,
    /// Si las filas de pesos van seguidas en memoria, cada 16 bytes llevan un número de varias: los registros de A de las otras, que salen
    /// de los mismos bloques. Una tesela lleva entonces 16 filas por cada una de ellas.
    pub otras: Vec<Lado>,
    pub b: Lado,
    pub zonas: Vec<Zona>,
    /// Columnas y bytes que se adelanta cada zona por cada r.
    pub por_r: Vec<(u64, u64)>,
}

/// Los registros de un factor: `[plano][unidad]`.
pub(super) type Lado = Vec<Vec<Registro>>;

impl Reparto {
    /// Los bloques de 16 bytes que lee cada hilo por cada fila de un lado.
    pub fn bloques(lado: &[Vec<Registro>]) -> BTreeSet<Bloque> {
        lado.iter().flatten().flat_map(|r| &r.trozos).map(Trozo::en).collect()
    }
    /// Cuántas filas de pesos seguidas salen de cada bloque.
    pub fn juntas(&self) -> u32 {
        1 + self.otras.len() as u32
    }
    /// Los registros de A de las filas `i` de cada tanda de las que van juntas.
    pub fn a_de(&self, i: u32) -> &Lado {
        i.checked_sub(1).map_or(&self.a, |i| &self.otras[i as usize])
    }
    pub fn bloques_a(&self) -> BTreeSet<Bloque> {
        (0..self.juntas()).flat_map(|i| Self::bloques(self.a_de(i))).collect()
    }
    /// Los bytes que lee cada hilo por fila, por 1: los de A se reparten entre las que van juntas.
    pub fn lee(&self) -> u64 {
        self.bloques_a().len() as u64 * 16 / u64::from(self.juntas()) + Self::bloques(&self.b).len() as u64 * 16
    }
    /// Instrucciones por cada 16 filas de pesos, 8 de entrada y vuelta del bucle.
    pub fn instrucciones(&self) -> usize {
        self.a.len() * self.b.len() * self.a.first().map_or(0, Vec::len) / 2
    }
    /// Por cuántas potencias de dos distintas hay que multiplicar las sumas de enteros, de la más alta a la más baja.
    pub fn exponentes(&self) -> Vec<u32> {
        if self.ancho == 16 {
            return vec![0];
        }
        let e: BTreeSet<u32> = self.planos_a.iter().flat_map(|a| self.planos_b.iter().map(|b| a.desde + b.desde)).filter(|e| *e < 32).collect();
        e.into_iter().rev().collect()
    }
    fn coste(&self) -> (usize, usize) {
        let cuentas = |l: &[Vec<Registro>]| l.iter().flatten().map(Registro::cuentas).sum::<usize>();
        let de_a: usize = (0..self.juntas()).map(|i| cuentas(self.a_de(i))).sum();
        (self.bloques_a().len() + Self::bloques(&self.b).len(), de_a + cuentas(&self.b))
    }
}

/// Un entero de 32 bits que cabe en menos: cuántos y si el último es el signo.
fn cabe(b: &[Bit]) -> (u32, bool) {
    let alto = b[b.len() - 1];
    let mut n = b.len();
    while n > 0 && b[n - 1] == alto {
        n -= 1;
    }
    if alto == Bit::Cero { (n as u32, false) } else { (n as u32 + 1, true) }
}

/// Los 32 bits y el formato de un factor.
fn factor(v: &Valor) -> Option<(Vec<Bit>, Formato)> {
    match v {
        Valor::Bits { b, .. } if b.len() == 32 => {
            let (bits, signo) = cabe(b);
            Some((b.clone(), Formato::Entero { bits, signo }))
        }
        Valor::Real { b, de: super::simbolico::Real::F16 } => Some(([b.as_slice(), &[Bit::Cero; 16]].concat(), Formato::F16)),
        Valor::Real { b, de: super::simbolico::Real::F32 } => {
            let f = if b[..16].iter().all(|x| *x == Bit::Cero) { Formato::Bf16 } else { Formato::F32 };
            Some((b.clone(), f))
        }
        _ => None,
    }
}

/// El formato en que caben los dos.
fn comun(a: Formato, b: Formato) -> Option<Formato> {
    match (a, b) {
        (Formato::Entero { bits: x, signo: s }, Formato::Entero { bits: y, signo: z }) => {
            let signo = s || z;
            Some(Formato::Entero { bits: (x + u32::from(signo && !s)).max(y + u32::from(signo && !z)), signo })
        }
        (Formato::Bf16, Formato::F32) | (Formato::F32, Formato::Bf16) => Some(Formato::F32),
        _ => (a == b).then_some(a),
    }
}

impl Producto {
    /// Las lecturas de las que sale algún bit.
    pub fn leidas(&self) -> HashSet<u32> {
        self.cols.iter().flat_map(|c| c.0.iter().chain(&c.1)).filter_map(|b| if let Bit::De { de, .. } = b { Some(*de) } else { None }).collect()
    }
    /// Cuántos bf16 hacen falta por cada f32 para que cada producto tenga un error relativo de `eps`: cada uno lleva 8 bits de la mantisa.
    /// Con un f32 a cada lado, los dos errores se suman.
    pub fn partes(&self, eps: f64) -> u32 {
        let eps = if self.fa == Formato::F32 && self.fb == Formato::F32 { eps / 2.0 } else { eps };
        if eps >= 2f64.powi(-7) { 1 } else if eps >= 2f64.powi(-15) { 2 } else { 3 }
    }
}

/// Las columnas de un producto a partir de lo que suma cada vuelta.
pub(super) fn producto(lecturas: &[Lee], vueltas: Vec<Valor>) -> Option<Producto> {
    let lado = |b: &[Bit]| -> Option<&str> {
        let mut es = None;
        for x in b {
            let Bit::De { de, .. } = x else { continue };
            let p = &lecturas[*de as usize].indice;
            let suyo = match (p.alguno(de_pesos), p.tiene(T)) {
                (true, false) => O,
                (false, true) => T,
                _ => return None,
            };
            if es.is_some_and(|e| e != suyo) {
                return None;
            }
            es = Some(suyo);
        }
        es
    };
    let (mut cols, mut fa, mut fb) = (Vec::new(), None, None);
    for v in vueltas {
        let Valor::Suma(ps) = v else { return None };
        for (x, y) in &ps {
            let ((x, fx), (y, fy)) = (factor(x)?, factor(y)?);
            let (a, b) = match (lado(&x)?, lado(&y)?) {
                (O, T) => ((x, fx), (y, fy)),
                (T, O) => ((y, fy), (x, fx)),
                _ => return None,
            };
            fa = Some(fa.map_or(Some(a.1), |f| comun(f, a.1))?);
            fb = Some(fb.map_or(Some(b.1), |f| comun(f, b.1))?);
            cols.push((a.0, b.0));
        }
    }
    Some(Producto { cols, fa: fa?, fb: fb? })
}

/// La zona de una lectura y su desplazamiento fijo, en bytes.
pub(super) fn zona_de(l: &Lee) -> Option<(Zona, u64)> {
    let p = l.indice.escala(l.bytes);
    let pesos = !p.tiene(T);
    let en_paneles = PANELES.iter().find(|(_, c, f)| pesos && (p.tiene(c) || p.tiene(f)));
    let (panel, fila, r) = match en_paneles {
        Some((tam, cual, dentro)) => {
            let (panel, r) = p.separa(cual)?;
            let (fila, r) = r.separa(dentro)?;
            (Some((*tam, panel)), fila, r)
        }
        None => {
            let (fila, r) = p.separa(if pesos { O } else { T })?;
            (None, fila, r)
        }
    };
    let (grupo, r) = r.separa(G)?;
    // Un coeficiente «negativo» no se puede acotar sin más.
    let chico = |p: &Poli| p.0.values().all(|c| *c < 1 << 40);
    let pasos = || [&fila, &grupo].into_iter().chain(panel.iter().map(|p| &p.1));
    if pasos().any(Poli::cambia) || r.alguno(|v| v == T || v == G || de_pesos(v)) || !pasos().chain([&r]).all(chico) {
        return None;
    }
    Some((Zona { slice: l.slice.clone(), bytes: l.bytes, de_pesos: pesos, panel, fila, grupo, resto: r.sin_fijo(), col: Poli::default() }, r.fijo()))
}

/// La misma lectura para la fila `i` de cada `juntas`: O pasa a contar de `juntas` en `juntas`. En paneles, las filas seguidas no se juntan.
fn de_la_fila(l: &Lee, juntas: u64, i: u64) -> Option<Lee> {
    if l.indice.alguno(|v| de_pesos(v) && v != O) {
        return None;
    }
    let (c, r) = l.indice.separa(O)?;
    let o = Poli::var(O).escala(juntas).mas(&Poli::lit(i));
    Some(Lee { indice: c.por(&o).mas(&r), ..l.clone() })
}

fn planos(f: Formato, ancho: u32, reales: u32) -> Vec<Plano> {
    match f {
        Formato::Entero { bits, signo } => {
            let n = bits.div_ceil(ancho).max(1);
            (0..n).map(|p| Plano { nivel: 0, desde: p * ancho, signo: signo && p + 1 == n }).collect()
        }
        Formato::F16 => vec![Plano { nivel: 0, desde: 0, signo: false }],
        Formato::Bf16 => vec![Plano { nivel: 0, desde: 16, signo: false }],
        Formato::F32 => (0..reales).map(|nivel| Plano { nivel, desde: 16, signo: false }).collect(),
    }
}

/// Dónde está cada lectura: zona, columnas y bytes desde el principio de la fila y el grupo.
struct Sitios {
    de: Vec<Option<Bloque>>,
    zonas: Vec<Zona>,
}

impl Sitios {
    /// De las lecturas `usadas`, cada una como la deja `cambia`.
    fn new(lecturas: &[Lee], usadas: &HashSet<u32>, cambia: impl Fn(&Lee) -> Option<Lee>) -> Self {
        let mut s = Sitios { de: Vec::new(), zonas: Vec::new() };
        for (i, l) in lecturas.iter().enumerate() {
            let sitio = usadas.contains(&(i as u32)).then(|| zona_de(&cambia(l)?)).flatten().map(|(z, fijo)| {
                let i = s.zonas.iter().position(|x| *x == z).unwrap_or_else(|| {
                    s.zonas.push(z);
                    s.zonas.len() - 1
                });
                (i, 0, fijo)
            });
            s.de.push(sitio);
        }
        s.columnas();
        s
    }

    /// Junta las zonas que solo se diferencian en un múltiplo de lo mismo: las columnas de una matriz que no van seguidas.
    fn columnas(&mut self) {
        let iguales = |a: &Zona, b: &Zona| (&a.slice, a.bytes, a.de_pesos, &a.panel, &a.fila, &a.grupo) == (&b.slice, b.bytes, b.de_pesos, &b.panel, &b.fila, &b.grupo);
        let mut juntada = vec![false; self.zonas.len()];
        let mut nuevo: HashMap<usize, (usize, u64)> = HashMap::new();
        for i in 0..self.zonas.len() {
            let base = self.zonas[i].clone();
            if juntada[i] {
                continue;
            }
            let mut paso: Option<(u64, Poli)> = None;
            let mut suyas: Vec<(usize, u64)> = Vec::new();
            for (j, z) in self.zonas.iter().enumerate().skip(i + 1) {
                if juntada[j] || !iguales(z, &base) {
                    continue;
                }
                let (c, q) = z.resto.mas(&base.resto.escala(u64::MAX)).parte();
                if c < 1 << 40 && q.0.values().all(|x| *x < 1 << 40) && paso.as_ref().is_none_or(|p| p.1 == q) {
                    paso = Some((paso.map_or(0, |p| p.0), q)).map(|(m, q)| (mcd(m, c), q));
                    suyas.push((j, c));
                }
            }
            let Some((c, q)) = paso else { continue };
            self.zonas[i].col = q.escala(c);
            for (j, veces) in suyas {
                juntada[j] = true;
                nuevo.insert(j, (i, veces / c));
            }
        }
        for de in self.de.iter_mut().flatten() {
            if let Some((zona, veces)) = nuevo.get(&de.0) {
                (de.0, de.1) = (*zona, *veces);
            }
        }
    }

    /// ¿Son los 32 bits de una palabra de memoria, en su sitio? Solo así se le pueden quitar sus 16 bits altos.
    fn es_palabra(&self, v: &[Bit]) -> bool {
        let Some(Bit::De { de, bit }) = v.first().copied() else { return false };
        v.iter().enumerate().all(|(i, b)| *b == Bit::De { de, bit: bit + i as u8 })
            && self.de[de as usize].is_some_and(|d| (d.2 * 8 + u64::from(bit)) % 32 == 0)
    }

    /// El registro con esos 32 bits, juntando los que se mueven igual desde la misma palabra.
    fn registro(&self, bits: &[Bit; 32], nivel: u32) -> Option<Registro> {
        let mut r = Registro::default();
        for (i, b) in bits.iter().enumerate() {
            let (de, bit) = match b {
                Bit::Cero => continue,
                Bit::Uno => {
                    r.fijo |= 1 << i;
                    continue;
                }
                Bit::De { de, bit } => (*de, *bit),
            };
            let (zona, col, fijo) = self.de[de as usize]?;
            let en = fijo * 8 + u64::from(bit);
            let (bloque, palabra, suyo) = (en / 128 * 16, (en % 128 / 32) as u32, (en % 32) as i32);
            let desp = suyo - i as i32;
            match r.trozos.iter_mut().find(|t| (t.en(), t.palabra, t.desp) == ((zona, col, bloque), palabra, desp)) {
                Some(t) => t.masc |= 1 << i,
                None => r.trozos.push(Trozo { zona, col, bloque, palabra, nivel, desp, masc: 1 << i }),
            }
        }
        r.trozos.sort();
        Some(r)
    }
}

/// Un reparto concreto: `cont` columnas seguidas por hilo, y en cada registro, columnas de `salto` en `salto`. `sitios` lleva uno por cada fila
/// de pesos de las que van juntas.
fn prueba(p: &Producto, sitios: &[Sitios], (ancho, reales): (u32, u32), cont: usize, salto: usize) -> Option<Reparto> {
    let (k, c) = (p.cols.len(), (32 / ancho) as usize);
    if k % (4 * cont) != 0 || !cont.is_multiple_of(c * salto) || (k / (4 * c)) % 2 != 0 {
        return None;
    }
    let (pa, pb) = (planos(p.fa, ancho, reales), planos(p.fb, ancho, reales));
    let mut por_r: Vec<Option<(u64, u64)>> = vec![None; sitios[0].zonas.len()];
    let mut lados = Vec::new();
    // B, y luego A con cada fila.
    for (lado, ps, s) in std::iter::once((1, &pb, &sitios[0])).chain(sitios.iter().map(|s| (0, &pa, s))) {
        let mut suyo = Vec::new();
        for pl in ps {
            let mut unidades = Vec::new();
            for bloque in (0..k).step_by(4 * cont) {
                for sub in (0..cont).step_by(c * salto) {
                    for i in 0..salto {
                        let de_r = |r: usize| {
                            let mut bits = [Bit::Cero; 32];
                            for j in 0..c {
                                let col = &p.cols[bloque + r * cont + sub + i + j * salto];
                                let v = if lado == 0 { &col.0 } else { &col.1 };
                                for b in 0..ancho as usize {
                                    bits[j * ancho as usize + b] = v[pl.desde as usize + b];
                                }
                            }
                            s.registro(&bits, pl.nivel)
                        };
                        let cero = de_r(0)?;
                        for r in 1..4 {
                            let otro = de_r(r)?;
                            if otro.fijo != cero.fijo || otro.trozos.len() != cero.trozos.len() {
                                return None;
                            }
                            for (x, y) in cero.trozos.iter().zip(&otro.trozos) {
                                let r = r as u64;
                                let paso = (
                                    y.col.checked_sub(x.col).filter(|d| d % r == 0)? / r,
                                    y.bloque.checked_sub(x.bloque).filter(|d| d % (16 * r) == 0)? / r,
                                );
                                let igual = Trozo { col: x.col, bloque: x.bloque, ..*y } == *x && *por_r[x.zona].get_or_insert(paso) == paso;
                                if !igual {
                                    return None;
                                }
                            }
                        }
                        unidades.push(cero);
                    }
                }
            }
            suyo.push(unidades);
        }
        lados.push(suyo);
    }
    // Solo las zonas de los registros: las demás son de lecturas de fuera del producto.
    let usadas: Vec<usize> = (0..por_r.len()).filter(|z| por_r[*z].is_some()).collect();
    for t in lados.iter_mut().flatten().flatten().flat_map(|r| &mut r.trozos) {
        t.zona = usadas.iter().position(|z| *z == t.zona)?;
    }
    let zonas = usadas.iter().map(|z| sitios[0].zonas[*z].clone()).collect();
    let por_r = usadas.iter().filter_map(|z| por_r[*z]).collect();
    let mut lados = lados.into_iter();
    let (b, a) = (lados.next()?, lados.next()?);
    Some(Reparto { ancho, planos_a: pa, planos_b: pb, a, otras: lados.collect(), b, zonas, por_r })
}

/// El reparto que menos lee y, a igualdad, el que menos bits mueve, con elementos de `ancho` bits. Un f32 entra como la suma de
/// `reales` números de 16 bits.
pub(super) fn reparte(p: &Producto, lecturas: &[Lee], ancho: u32, reales: u32) -> Option<Reparto> {
    let vale = match (p.fa, p.fb) {
        (Formato::Entero { bits: a, .. }, Formato::Entero { bits: b, .. }) => ancho <= 8 && a > 0 && b > 0,
        (Formato::F16, Formato::F16) => ancho == 16,
        (Formato::Bf16 | Formato::F32, Formato::Bf16 | Formato::F32) => ancho == 16,
        _ => false,
    };
    if !vale {
        return None;
    }
    // Las filas de pesos que están a menos de 16 bytes van juntas.
    let leidas = |lado: Factor| -> HashSet<u32> {
        p.cols.iter().flat_map(lado).filter_map(|x| if let Bit::De { de, .. } = x { Some(*de) } else { None }).collect()
    };
    let (de_a, de_b) = (leidas(|c| &c.0), leidas(|c| &c.1));
    let usadas: HashSet<u32> = de_a.union(&de_b).copied().collect();
    let mut juntas = 1;
    for de in &de_a {
        if let Some(paso) = zona_de(&lecturas[*de as usize])?.0.fila.como_lit()
        {
            juntas = juntas.max(16 / mcd(paso, 16));
        }
    }
    let sitios: Vec<Sitios> = if juntas == 1 {
        vec![Sitios::new(lecturas, &usadas, |l| Some(l.clone()))]
    } else {
        (0..juntas).map(|i| Sitios::new(lecturas, &usadas, |l| de_la_fila(l, juntas, i))).collect()
    };
    if sitios.iter().any(|s| s.zonas != sitios[0].zonas) {
        return None;
    }
    // Un f32 entra por partes si está entero en memoria. Si no, elemento a elemento.
    let enteras = |f: Formato, de: Factor, ss: &[Sitios]| {
        f != Formato::F32 || reales == 1 || p.cols.iter().all(|c| ss.iter().all(|s| s.es_palabra(de(c))))
    };
    if !enteras(p.fa, |c| &c.0, &sitios) || !enteras(p.fb, |c| &c.1, &sitios[..1]) {
        return None;
    }
    let c = (32 / ancho) as usize;
    let conts = std::iter::successors(Some(c), |x| Some(2 * x)).take_while(|x| 4 * x <= p.cols.len());
    conts
        .flat_map(|cont| [1, 2, 4, 8].map(|salto| (cont, salto)))
        .filter_map(|(cont, salto)| prueba(p, &sitios, (ancho, reales), cont, salto))
        .min_by_key(Reparto::coste)
}
