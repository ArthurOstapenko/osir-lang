//! Con qué datos se llama a un producto para medirlo y qué formas se pueden probar: lo que necesita `osirc tune-gpu`.

use super::*;
use osir_core::{MmaCopy, MmaShape};
use std::collections::BTreeMap;

/// Un producto con `mma(auto)`.
#[derive(Clone, Debug)]
pub struct MmaCase {
    pesos: Poli,
    lecturas: Vec<(String, Poli)>,
    grupos: Poli,
    trozo: u64,
    /// Los productos que suma cada vuelta.
    columnas: u64,
    /// Las filas de entrada de cada lote y lo que sale de él.
    lote: Option<Poli>,
    de_lote: Vec<DeLote>,
    /// El error admitido en cada producto, o `None` si el resultado es exacto.
    pub eps: Option<f64>,
    /// Lo que se suma no son los productos, sino lo que hace el cuerpo con los de cada grupo.
    pub grouped: bool,
    /// Las que elige `mma(auto)` sin perfil, cada una con las filas desde las que se usa.
    pub auto: Vec<MmaShape>,
    /// Las formas que caben en los registros, de más a menos prometedora, con los que se estiman.
    pub shapes: Vec<(MmaShape, u32)>,
    reparto: Reparto,
}

/// Los warps de un bloque que se prueban con cada tesela, primero los de siempre.
const BLOQUES: [[u32; 2]; 6] = [[2, 4], [4, 2], [1, 4], [2, 2], [4, 1], [1, 8]];

/// Un número o un argumento.
fn poli_de(e: &Expr) -> Poli {
    match e {
        Expr::Lit(Literal::UInt(c), _) => Poli::lit(*c),
        Expr::Var(v) => Poli::var(v),
        _ => Poli::default(),
    }
}

impl MmaCase {
    /// El argumento con las filas de entrada de cada lote, si los pesos cambian de uno a otro.
    pub fn batch(&self) -> Option<&str> {
        self.lote.as_ref()?.0.keys().flatten().next().map(String::as_str)
    }

    pub(super) fn new(e: &Esquema, r: &Reparto, eps: Option<f64>, auto: &[(u32, Forma)]) -> Self {
        let mut shapes = Vec::new();
        for f in [1u32, 2, 4, 8] {
            for v in [1u32, 2, 4, 8] {
                for aparte in [false, true] {
                    if aparte && (v > 1 || r.exponentes().len() < 2) {
                        continue;
                    }
                    let f = f * r.juntas();
                    if 16 * f > 256 {
                        continue;
                    }
                    let regs = Forma { f, v, p: 1, x: 1, ancho: 0, aparte, adelanta: 0, copia: MmaCopy::No, unica: false }.registros(r, e.dentro.is_some());
                    if regs <= formas::TOPE {
                        let block = if f * v == 1 { BLOQUES[2] } else { BLOQUES[0] };
                        shapes.push((MmaShape { from: 1, weights: 16 * f, inputs: 8 * v, block, bits: 0, split: aparte, ahead: 0, copy: MmaCopy::No, once: false }, regs));
                    }
                }
            }
        }
        // Bytes que lee un hilo por cada producto suyo: más filas a la vez los reparten mejor.
        let (a, b) = (r.bloques_a().len() as f64 / f64::from(r.juntas()), Reparto::bloques(&r.b).len() as f64);
        let lee = |s: &MmaShape| 2.0 * a / f64::from(s.inputs / 8) + b / f64::from(s.weights / 16);
        shapes.sort_by(|x, y| lee(&x.0).total_cmp(&lee(&y.0)).then(x.1.cmp(&y.1)));
        MmaCase {
            pesos: poli_de(&e.n),
            lecturas: e
                .lecturas
                .iter()
                .enumerate()
                .filter(|(i, l)| !l.indice.tiene(G) || !e.de_prueba.iter().any(|r| r.contains(i)))
                .map(|(_, l)| (l.slice.clone(), l.indice.clone()))
                .collect(),
            grupos: e.grupos.clone(),
            trozo: e.trozo.unwrap_or(1),
            columnas: e.producto.cols.len() as u64,
            lote: e.lote.as_ref().map(poli_de),
            de_lote: e.de_lote.clone(),
            eps,
            grouped: e.dentro.is_some(),
            auto: auto.iter().map(|(desde, f)| f.shape(*desde)).collect(),
            shapes,
            reparto: r.clone(),
        }
    }

    /// Las filas de pesos y, de cada entrada, los elementos que hacen falta con `rows` filas de entrada. `valor` da los números que el
    /// bucle toma de fuera. `None` si falta alguno o algo no cabe en 64 bits.
    pub fn sizes(&self, rows: u64, valor: &dyn Fn(&str) -> Option<u64>) -> Option<(u64, BTreeMap<String, u64>)> {
        let vale = |p: &Poli, atomos: &[(String, u64)]| {
            p.0.iter().try_fold(0u64, |suma, (m, c)| {
                let x = m.iter().try_fold(*c, |x, v| x.checked_mul(atomos.iter().find(|a| a.0 == *v).map(|a| a.1).or_else(|| valor(v))?))?;
                suma.checked_add(x)
            })
        };
        let (n, g) = (vale(&self.pesos, &[])?, vale(&self.grupos, &[])?.div_ceil(self.trozo));
        // Lo mayor que vale cada cosa, como en las comprobaciones del núcleo.
        let ultima = rows.checked_sub(1)?;
        let fila = n.checked_sub(1)?;
        let mut atomos = vec![(O.to_string(), fila), (G.to_string(), g.checked_sub(1)?)];
        for (tam, panel, dentro) in PANELES {
            atomos.extend([(panel.to_string(), fila / tam), (dentro.to_string(), fila.min(tam - 1))]);
        }
        match &self.lote {
            None => atomos.push((T.to_string(), ultima)),
            Some(b) => {
                let b = vale(b, &[]).filter(|b| *b > 0)?;
                atomos.extend([(T.to_string(), ultima.min(b - 1)), (L.to_string(), ultima / b)]);
                for (i, d) in self.de_lote.iter().enumerate() {
                    let (x, y) = (vale(&d.x, &atomos)?, vale(&d.y, &[]).filter(|y| *y > 0)?);
                    atomos.push((DeLote::atomo(i), if d.resto { x.min(y - 1) } else { x / y }));
                }
            }
        }
        let mut salen = BTreeMap::new();
        for (s, p) in &self.lecturas {
            let hasta = vale(p, &atomos)?.checked_add(1)?;
            let e = salen.entry(s.clone()).or_insert(0);
            *e = hasta.max(*e);
        }
        Some((n, salen))
    }

    /// Los productos que suma cada elemento de la salida.
    pub fn products(&self, valor: &dyn Fn(&str) -> Option<u64>) -> Option<u64> {
        let v = self.grupos.0.iter().try_fold(0u64, |suma, (m, c)| suma.checked_add(m.iter().try_fold(*c, |x, v| x.checked_mul(valor(v)?))?))?;
        v.div_ceil(self.trozo).checked_mul(self.columnas)
    }

    /// Estimación por registros antes de compilar. Un bloque que no
    /// cabe no puede contar como residente. No incluye el límite térmico.
    pub fn occupancy(&self, shape: &MmaShape) -> (u32, u32) {
        let forma = Forma::de(shape);
        let regs = forma.registros(&self.reparto, self.grouped);
        let bloques = if forma.no_cabe(regs).is_empty() && forma.caben_las_copias(&self.reparto) {
            forma.por_procesador(regs)
        } else { 0 };
        (regs, bloques)
    }

    /// La misma forma trayendo los pesos antes de que hagan falta, con cada instrucción que lo hace y si caben donde los deja.
    pub fn ahead(&self, shape: &MmaShape) -> impl Iterator<Item = MmaShape> + '_ {
        let plain = MmaShape { ahead: 0, copy: MmaCopy::No, ..*shape };
        [MmaShape { ahead: 1, ..plain }, MmaShape { copy: MmaCopy::L2, ..plain }].into_iter().filter(|s| Forma::de(s).caben_las_copias(&self.reparto))
    }

    /// La misma tesela con otros bloques.
    pub fn blocks(shape: &MmaShape) -> impl Iterator<Item = MmaShape> + '_ {
        BLOQUES.into_iter().map(|block| MmaShape { block, ..*shape }).filter(move |s| s.block != shape.block)
    }
}
