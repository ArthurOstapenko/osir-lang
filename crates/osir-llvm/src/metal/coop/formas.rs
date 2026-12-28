//! Cuántas filas lleva cada warp y qué warps van juntos en un bloque.

use super::reparto::Reparto;
use osir_core::{MmaCopy, MmaPolicy, MmaShape, Schedule};

/// `f` veces 16 filas de pesos por `v` veces 8 de entrada en cada warp, y bloques con los warps de `p` grupos de filas de pesos
/// por `x` de filas de entrada.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Forma {
    pub f: u32,
    pub v: u32,
    pub p: u32,
    pub x: u32,
    /// Bits por columna en la instrucción, o 0 para el que pida menos instrucciones.
    pub ancho: u32,
    /// Cada plano de los factores en su suma, y no todos en la misma.
    pub aparte: bool,
    /// Los pesos de tantas vueltas más adelante se piden ya a la caché de la tarjeta.
    pub adelanta: u32,
    /// Los de la vuelta siguiente se copian a la memoria del bloque mientras se calcula esta.
    pub copia: MmaCopy,
    /// Solo si sus bloques caben a la vez en la tarjeta, uno por procesador, y casi la llenan.
    pub unica: bool,
}

/// Lo que cabe en la memoria de un bloque.
pub(super) const COMPARTIDA: usize = 48 << 10;

/// Desde cuántos warps se usa la forma que comparte lecturas, si se pide con `+juntas`: con menos, cada procesador de una L4 no llega a tener un
/// bloque, y esperarse no compensa. En la atención son 256 = 8 filas por 2 cabezas de claves por 16 trozos.
pub(super) const JUNTAS_DESDE: u32 = 256;

/// Registros de 32 bits de un hilo a los que se llega sin pasar valores a memoria: CUDA da 255, y el recuento de
/// [`Forma::registros`] se queda hasta 10 corto.
pub(super) const TOPE: u32 = 240;

/// Desde qué filas de entrada, la forma, si cada plano va en su suma y si es `once`.
type Medida = (u32, [u32; 4], bool, bool);

/// Lo más rápido en una L4 para pesos de 4 bits y entrada de 16, por filas de entrada (docs/07 §5.140, §5.148, §5.170 y §5.243), y si cada
/// plano va en su suma. Con esos productos la tarjeta llega a sus 72 W y baja el reloj, así que gana la forma que gasta menos: se mide con
/// cada una corriendo seguida un par de segundos, no en ráfagas. Con otros tipos no está medido: se parte de lo mismo y se estrecha lo que
/// no quepa en los registros.
const MEDIDAS: [Medida; 6] = [
    (1, [1, 1, 1, 4], false, false),
    (9, [2, 1, 1, 4], true, false),
    (17, [2, 2, 2, 2], false, false),
    (25, [3, 2, 2, 2], false, false),
    (33, [4, 2, 1, 4], false, false),
    (96, [4, 4, 2, 4], false, false),
];

/// Lo mismo con los pesos en paneles, que se leen casi a todo lo que da la tarjeta: hasta 20 filas gana una tesela de 48 por 8, que gasta
/// menos reloj, y hasta 32 también si todos sus bloques corren a la vez (docs/07 §5.255).
const EN_PANELES: [Medida; 6] = [
    (1, [1, 1, 1, 4], false, false),
    (9, [3, 1, 1, 4], false, false),
    (21, [2, 2, 2, 2], true, false),
    (21, [3, 1, 1, 4], false, true),
    (33, [4, 2, 1, 4], false, false),
    (96, [4, 4, 2, 4], false, false),
];

/// Los hilos que caben en un bloque si cada uno usa `regs` registros: un bloque va en un solo procesador, que tiene 65.536 y los da de
/// 8 en 8, y CUDA no pasa de 1.024.
fn hilos_max(regs: u32) -> u32 {
    (65536 / regs.next_multiple_of(8).max(8)).min(1024)
}

impl Forma {
    /// Nada, o por qué no se va a poder lanzar.
    pub(super) fn no_cabe(&self, regs: u32) -> String {
        let (hilos, max) = (32 * self.p * self.x, hilos_max(regs));
        if hilos <= max { String::new() } else { format!("; con esos registros caben bloques de {max} hilos, y este pide {hilos}") }
    }

    /// Los bloques que lleva a la vez un procesador: los que caben en sus registros, y 16 como mucho.
    pub(super) fn por_procesador(&self, regs: u32) -> u32 {
        (65536 / (32 * self.p * self.x * regs.next_multiple_of(8).max(8))).clamp(1, 16)
    }

    /// Las lecturas de 16 bytes de los pesos que hace cada hilo en una vuelta.
    pub(super) fn copias(&self, r: &Reparto) -> usize {
        2 * self.f as usize / r.juntas() as usize * r.bloques_a().len()
    }

    /// Los bytes de la memoria del bloque que piden las copias.
    fn compartida(&self, r: &Reparto) -> usize {
        2 * 16 * self.copias(r) * (32 * self.p * self.x) as usize
    }

    pub(super) fn caben_las_copias(&self, r: &Reparto) -> bool {
        self.copia == MmaCopy::No || self.compartida(r) <= COMPARTIDA
    }

    /// Sin copiar los pesos si no caben: el módulo entero no se podría cargar.
    fn que_quepa(self, r: &Reparto) -> Forma {
        if self.caben_las_copias(r) {
            return self;
        }
        eprintln!("{}: los pesos no se copian, que pedirían {} bytes de la memoria del bloque y hay {COMPARTIDA}", self.nombre(), self.compartida(r));
        Forma { copia: MmaCopy::No, ..self }
    }

    pub(super) fn de(s: &MmaShape) -> Forma {
        Forma { f: s.weights / 16, v: s.inputs / 8, p: s.block[0], x: s.block[1], ancho: s.bits, aparte: s.split, adelanta: s.ahead, copia: s.copy, unica: s.once }
    }

    pub(super) fn shape(&self, from: u32) -> MmaShape {
        MmaShape { from, weights: 16 * self.f, inputs: 8 * self.v, block: [self.p, self.x], bits: self.ancho, split: self.aparte, ahead: self.adelanta, copy: self.copia, once: self.unica }
    }

    pub(crate) fn nombre(&self) -> String {
        let mut t = format!("{}x{}-{}x{}", 16 * self.f, 8 * self.v, self.p, self.x);
        if self.ancho != 0 {
            t += &format!("+{}b", self.ancho);
        }
        if self.aparte {
            t += "+aparte";
        }
        t + &pide(self.adelanta, self.copia) + if self.unica { "+unica" } else { "" }
    }

    /// Los registros vivos a la vez, por lo que tiene que haber a mano en una vuelta: los acumuladores, las sumas del grupo, los dos
    /// lados de las instrucciones, lo que lee el resto del cuerpo y las direcciones. Los 28 son las cuentas y los punteros, ajustados con
    /// el recuento de `engine/bench/ptx_gpu.py`: de 97 a 230 en trece formas, con un error de 11.
    pub(super) fn registros(&self, r: &Reparto, grupos: bool) -> u32 {
        self.sin_direcciones(r, grupos) + if self.direcciones_dentro(r, grupos) { 0 } else { self.de_direcciones() }
    }

    fn sin_direcciones(&self, r: &Reparto, grupos: bool) -> u32 {
        let unidades = |lado: &[Vec<super::Registro>]| lado.iter().map(Vec::len).sum::<usize>() as u32;
        let sumas = match (grupos || r.ancho != 16, self.aparte) {
            (false, _) => 0,
            // Cuando más hay es al acabar de leer, y entonces todavía no ha empezado ninguna: con una de menos sale el recuento.
            (_, true) => (r.exponentes().len() as u32 - 1).max(1),
            _ => 1,
        };
        4 * self.f * (self.v + sumas) + 2 * self.f * unidades(&r.a) + unidades(&r.b) + if grupos { 4 * (self.f + 1) } else { 0 } + 28
    }

    /// Lo que cuesta tener calculada la dirección de cada fila antes del bucle, según ese mismo recuento.
    fn de_direcciones(&self) -> u32 {
        (4 * self.f + 1).max(6 * self.v - 2)
    }

    /// Si hay que calcular la dirección de cada fila en cada vuelta: son entre un 6 y un 20 % más de instrucciones. Hace falta cuando con
    /// ellas guardadas no caben los registros, o no cabe el bloque que se pide.
    pub(super) fn direcciones_dentro(&self, r: &Reparto, grupos: bool) -> bool {
        let regs = self.sin_direcciones(r, grupos) + self.de_direcciones();
        self.apretada(r, grupos) || regs > TOPE || 32 * self.p * self.x > hilos_max(regs)
    }

    /// La tesela más pequeña de un producto de enteros: 16 filas de pesos por 8 de entrada. Lo medido en la L4 con ella es lo contrario que con
    /// las grandes: guardar las direcciones quita instrucciones y tarda más (791 µs frente a 692 en una matriz de 39.936 × 6.656). Con esta
    /// se calculan en cada vuelta, y lo que hace falta después del bucle queda en dos números.
    pub(super) fn apretada(&self, r: &Reparto, grupos: bool) -> bool {
        self.f == 1 && self.v == 1 && grupos && r.ancho != 16 && r.juntas() == 1 && !self.aparte
    }
}

/// Cómo se escribe de dónde salen los pesos: `+l2`, `+l2x4`, `+copia` y `+copial1`.
pub fn pide(adelanta: u32, copia: MmaCopy) -> String {
    let l2 = match adelanta {
        0 => String::new(),
        1 => "+l2".to_string(),
        n => format!("+l2x{n}"),
    };
    let copia = match copia {
        MmaCopy::No => "",
        MmaCopy::L2 => "+copia",
        MmaCopy::L1 => "+copial1",
    };
    l2 + copia
}

/// `64x16-4x2`: filas de pesos por filas de entrada, y bloques de 4×2 warps. Detrás, `+aparte`, `+8b`, lo de [`pide`] y `+unica` si se quiere.
pub(crate) fn lee(desde: u32, t: &str) -> Option<MmaShape> {
    let mut trozos = t.trim().split('+');
    let (tesela, bloque) = trozos.next()?.split_once('-')?;
    let par = |t: &str| -> Option<[u32; 2]> {
        let (a, b) = t.split_once('x')?;
        Some([a.parse().ok()?, b.parse().ok()?])
    };
    let ([weights, inputs], block) = (par(tesela)?, par(bloque)?);
    let mut s = MmaShape { from: desde, weights, inputs, block, bits: 0, split: false, ahead: 0, copy: MmaCopy::No, once: false };
    for o in trozos {
        match o {
            "aparte" => s.split = true,
            "unica" => s.once = true,
            "copia" => s.copy = MmaCopy::L2,
            "copial1" => s.copy = MmaCopy::L1,
            "l2" => s.ahead = 1,
            _ if o.starts_with("l2x") => s.ahead = o[3..].parse().ok()?,
            _ => s.bits = o.strip_suffix('b')?.parse().ok()?,
        }
    }
    s.legal().then_some(s)
}

/// `1:16x8-1x4+aparte,17:64x8-2x4`: las de una lista, que tiene que empezar en una fila e ir a más.
pub(crate) fn lista(t: &str) -> Option<Vec<MmaShape>> {
    let mut salen: Vec<MmaShape> = Vec::new();
    for t in t.split(',') {
        let (desde, f) = t.split_once(':').unwrap_or(("1", t));
        salen.push(lee(desde.trim().parse().ok()?, f)?);
    }
    let vale = salen[0].follows(None) && salen.windows(2).all(|p| p[1].follows(Some(&p[0]))) && salen.len() <= 8;
    vale.then_some(salen)
}

/// Lo que dice `mma(…)` en el `schedule` de la función; nada si no lo hay. Para medir, `OSIR_GPU_COOP=0` los apaga, `auto` los enciende en
/// todas las funciones y una lista pone sus formas.
pub(super) fn politica(s: Option<&Schedule>) -> Option<MmaPolicy> {
    let pide = std::env::var("OSIR_GPU_COOP").unwrap_or_default();
    match separa_juntas(&pide).0 {
        "" => s?.mma.clone(),
        "0" => None,
        "auto" => Some(MmaPolicy::Auto),
        t => {
            let l = lista(t);
            if l.is_none() {
                eprintln!("OSIR_GPU_COOP: no entiendo «{t}» (por ejemplo, 1:16x8-1x4+aparte,17:64x8-2x4)");
            }
            Some(MmaPolicy::Shapes(l?))
        }
    }
}

/// `auto+juntas`, `+juntas` o `+juntas8`: lo de delante, y cuántos warps de un bloque comparten lo que leen de una tabla (cuatro si no se dice).
fn separa_juntas(t: &str) -> (&str, Option<u64>) {
    let Some((antes, n)) = t.split_once("+juntas") else { return (t, None) };
    match n {
        "" | "4" => (antes, Some(4)),
        "8" => (antes, Some(8)),
        _ => (t, None),
    }
}

pub(super) fn juntas() -> Option<u64> {
    separa_juntas(&std::env::var("OSIR_GPU_COOP").unwrap_or_default()).1
}

/// Las formas, cada una con las filas de entrada desde las que se usa. Si cada lectura trae varias filas de pesos, la tesela las lleva todas:
/// 16 por cada una, como poco.
pub(super) fn elige(r: &Reparto, grupos: bool, politica: &MmaPolicy) -> Vec<(u32, Forma)> {
    let juntas = r.juntas();
    if let MmaPolicy::Shapes(l) = politica {
        return l.iter().map(|s| (s.from, Forma::de(s))).map(|(d, f)| (d, Forma { f: f.f.next_multiple_of(juntas), ..f }.que_quepa(r))).collect();
    }
    let mut salen: Vec<(u32, Forma)> = Vec::new();
    let medidas = if r.zonas.iter().any(|z| z.panel.is_some()) { &EN_PANELES[..] } else { &MEDIDAS };
    for &(desde, [f, v, p, x], aparte, unica) in medidas {
        // Todos los planos en la misma suma piden un 14-19 % menos de instrucciones y menos registros, pero cada `mma` espera a la
        // anterior: qué gana depende de la forma.
        let mut forma = Forma { f: f.max(juntas), v, p, x, ancho: 0, aparte: aparte && r.exponentes().len() > 1, adelanta: 0, copia: MmaCopy::No, unica };
        while forma.registros(r, grupos) > TOPE && (forma.aparte || forma.f > juntas || forma.v > 1) {
            if forma.aparte {
                forma.aparte = false;
            } else if forma.f > juntas {
                (forma.f, forma.p) = (forma.f / 2, forma.p * 2);
            } else {
                (forma.v, forma.x) = (forma.v / 2, forma.x * 2);
            }
        }
        while forma.p * forma.x > 1 && 32 * forma.p * forma.x > hilos_max(forma.registros(r, grupos)) {
            let lado = if forma.x >= forma.p { &mut forma.x } else { &mut forma.p };
            *lado /= 2;
        }
        // Una `once` que se ha estrechado ya no es la que se midió.
        if salen.last().is_none_or(|s| s.1 != forma) && !(unica && [forma.f, forma.v, forma.p, forma.x] != [f, v, p, x]) {
            salen.push((desde, forma));
        }
    }
    salen
}
