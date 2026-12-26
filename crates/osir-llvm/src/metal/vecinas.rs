//! Cómo leen las vueltas seguidas de un `fold` cuando el índice no es una suma con pasos fijos:
//! `(p >> 5) * 36 + (p & 31)` recorre las 32 palabras de un bloque una a una y salta la cabecera
//! del siguiente. En vez de reconocer formas, se calculan sus primeros valores.

use std::collections::{HashMap, HashSet};

use osir_core::ir::*;

/// Vueltas que se calculan: dos veces los 32 hilos que se las reparten.
const VUELTAS: usize = 64;

/// Las vueltas de un `fold` anidado, como mucho. En cada una, los 32 hilos leen a esa distancia unos
/// de otros, y con muchas ya no leen junto; además, quedan pocas de las de fuera para repartir.
const DENTRO: u64 = 8;

/// Los valores de un índice en todas las vueltas. Lo que viene de fuera solo lo desplaza, y vale 0.
type Valores = Vec<u64>;

/// Lo que leen entre todas las vueltas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Lectura {
    /// Rachas de posiciones seguidas que llenan al menos un tercio del tramo: 32 hilos que se
    /// reparten las vueltas lo leen junto.
    Junta,
    /// Pocas posiciones, cada una para varias vueltas: la escala de un grupo de pesos.
    Repetida,
    /// Cada una la suya, separadas. Los pesos por paneles, que leen seguidos los hilos de filas
    /// vecinas y no los de una fila.
    Dispersa,
}

/// Los índices de un cuerpo que se saben calcular.
#[derive(Clone)]
pub(super) struct Vecinas<'a> {
    vueltas: usize,
    valores: HashMap<&'a str, Option<Valores>>,
}

impl<'a> Vecinas<'a> {
    pub(super) fn new(idx_var: &'a str) -> Self {
        Vecinas { vueltas: VUELTAS, valores: HashMap::from([(idx_var, Some((0..VUELTAS as u64).collect()))]) }
    }

    /// Las mismas, dentro de un `fold` de `ini..fin` vueltas que da entero cada una de estas; `None`
    /// si no se sabe cuántas son o son muchas.
    pub(super) fn dentro(&self, idx_var: &'a str, ini: &Expr, fin: &Expr) -> Option<Self> {
        let (Expr::Lit(Literal::UInt(ini), _), Expr::Lit(Literal::UInt(fin), _)) = (ini, fin) else { return None };
        let n = fin.checked_sub(*ini).filter(|n| (1..=DENTRO).contains(n))? as usize;
        let repite = |v: &Valores| v.iter().flat_map(|v| std::iter::repeat_n(*v, n)).collect();
        let mut valores: HashMap<_, _> = self.valores.iter().map(|(k, v)| (*k, v.as_ref().map(repite))).collect();
        valores.insert(idx_var, Some((0..self.vueltas).flat_map(|_| *ini..*fin).collect()));
        Some(Vecinas { vueltas: self.vueltas * n, valores })
    }

    /// Los valores de `e`, y si son exactos y no salvo un desplazamiento.
    fn valor(&self, e: &Expr) -> Option<(Valores, bool)> {
        match e {
            Expr::Lit(Literal::UInt(c), _) => Some((vec![*c; self.vueltas], true)),
            Expr::Var(v) => match self.valores.get(v.as_str()) {
                Some(v) => v.clone().map(|v| (v, true)),
                None => Some((vec![0; self.vueltas], false)),
            },
            _ => None,
        }
    }

    /// Apunta el resultado de un nodo que depende del índice (`dep`).
    pub(super) fn nodo(&mut self, node: &'a Node, dep: &HashSet<String>) {
        let [b] = node.bindings.as_slice() else { return };
        if !dep.contains(b) {
            return;
        }
        let v = match &node.kind {
            NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width: IntWidth::W32 | IntWidth::W64, .. }, value } => {
                self.valor(value).map(|(v, _)| v)
            }
            NodeKind::PrimOp { name, args, .. } if name.starts_with("u32.") || name.starts_with("u64.") => self.primitiva(&name[4..], args),
            _ => None,
        };
        self.valores.insert(b, v);
    }

    fn primitiva(&self, op: &str, args: &[Expr]) -> Option<Valores> {
        let [a, b] = args else { return None };
        let ((a, ea), (b, eb)) = (self.valor(a)?, self.valor(b)?);
        let f: fn(u64, u64) -> Option<u64> = match op {
            "add" => |a, b| Some(a.wrapping_add(b)),
            "sub" => |a, b| Some(a.wrapping_sub(b)),
            // Un factor que no se conoce no es un desplazamiento.
            "mul" if ea && eb => |a, b| Some(a.wrapping_mul(b)),
            "and" if ea && eb => |a, b| Some(a & b),
            "shl" if eb => |a, b| (b < 32).then(|| a << b),
            "shr" if eb => |a, b| (b < 32).then(|| a >> b),
            "div" if eb => u64::checked_div,
            "rem" if eb => u64::checked_rem,
            _ => return None,
        };
        a.into_iter().zip(b).map(|(a, b)| f(a, b)).collect()
    }

    /// Lo que lee el índice `v`, o `None` si no se sabe.
    pub(super) fn lectura(&self, v: &str) -> Option<Lectura> {
        let v = self.valores.get(v)?.as_ref()?;
        let distintas = v.iter().collect::<HashSet<_>>().len() as u64;
        let tramo = v.iter().map(|x| x.wrapping_sub(v[0])).max()?.saturating_add(1);
        let seguidas = v.windows(2).filter(|p| p[1].wrapping_sub(p[0]) <= 1).count();
        Some(if distintas * 4 <= v.len() as u64 {
            Lectura::Repetida
        } else if distintas.saturating_mul(3) >= tramo && seguidas * 4 >= 3 * (v.len() - 1) {
            Lectura::Junta
        } else {
            Lectura::Dispersa
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Lectura::*;
    use super::*;

    type Cuenta = (&'static str, &'static str, &'static str, &'static str);

    fn e(s: &str) -> Expr {
        s.parse().map_or_else(|_| Expr::Var(s.into()), |c| Expr::Lit(Literal::UInt(c), None))
    }

    /// Lo que lee el último de unos índices, cada uno una operación de `u64` entre dos nombres o
    /// números. `k` es la vuelta; `i`, la de un `fold` de `dentro` vueltas; `n`, algo de fuera; `x`,
    /// algo que depende de `k` y no se sabe.
    fn lee(dentro: Option<&str>, cuentas: &[Cuenta]) -> Option<Lectura> {
        let nodos: Vec<Node> = cuentas
            .iter()
            .map(|(r, a, op, b)| Node {
                bindings: vec![r.to_string()],
                kind: NodeKind::PrimOp { name: format!("u64.{op}"), sem: None, args: vec![e(a), e(b)] },
                span: Span::default(),
            })
            .collect();
        let dep = cuentas.iter().map(|c| c.0.to_string()).collect();
        let mut v = Vecinas::new("k");
        v.valores.insert("x", None);
        if let Some(n) = dentro {
            v = v.dentro("i", &e("0"), &e(n))?;
        }
        nodos.iter().for_each(|n| v.nodo(n, &dep));
        v.lectura(cuentas.last()?.0)
    }

    #[test]
    fn las_palabras_de_un_bloque_con_cabecera_van_juntas() {
        let bloque = [("b", "k", "shr", "5"), ("p", "b", "mul", "36"), ("w", "k", "and", "31"), ("j", "p", "add", "w")];
        assert_eq!(lee(None, &bloque), Some(Junta));
        assert_eq!(lee(None, &[&bloque[..], &[("l", "n", "add", "j")]].concat()), Some(Junta));
        assert_eq!(lee(None, &[("b", "k", "div", "32"), ("p", "b", "mul", "36"), ("w", "k", "rem", "32"), ("j", "p", "add", "w")]), Some(Junta));
    }

    #[test]
    fn unas_rachas_con_huecos_tambien() {
        // Bloques de 105 palabras: de cada 32 vueltas, 16 palabras, 16 de hueco y otras 16.
        let racha = [("b", "k", "shr", "5"), ("p", "b", "mul", "105"), ("v", "k", "and", "31"), ("m", "v", "shr", "4"), ("h", "m", "shl", "4")];
        assert_eq!(lee(None, &[&racha[..], &[("j", "p", "add", "h"), ("l", "j", "add", "v")]].concat()), Some(Junta));
        // Un paso fijo aprovecha la mitad, pero ninguna vuelta lee junto a la anterior.
        assert_eq!(lee(None, &[("j", "k", "mul", "2")]), Some(Dispersa));
    }

    #[test]
    fn un_fold_anidado_llena_los_huecos() {
        // Bloques de 17 palabras: la escala y 16 que se leen de 4 en 4.
        let escala = [("b", "k", "shr", "2"), ("p", "b", "mul", "17")];
        assert_eq!(lee(None, &escala), Some(Repetida));
        let pesos = [&escala[..], &[("c", "k", "and", "3"), ("d", "c", "shl", "2"), ("w", "d", "add", "i"), ("j", "p", "add", "w")]].concat();
        assert_eq!(lee(Some("4"), &pesos), Some(Junta));
        assert_eq!(lee(Some("n"), &pesos), None);
        assert_eq!(lee(Some("32"), &pesos), None);
    }

    #[test]
    fn los_paneles_son_dispersos() {
        // 16 filas por parejas (`bf16`) y de 4 en 4 (`i8`): los leen seguidos 16 filas, no una.
        assert_eq!(lee(None, &[("b", "k", "shr", "1"), ("p", "b", "shl", "5"), ("w", "k", "and", "1"), ("j", "p", "add", "w")]), Some(Dispersa));
        assert_eq!(lee(None, &[("b", "k", "shr", "2"), ("p", "b", "shl", "6"), ("w", "k", "and", "3"), ("j", "p", "add", "w")]), Some(Dispersa));
        assert_eq!(lee(None, &[("j", "k", "mul", "8")]), Some(Dispersa));
        // Hacia atrás, el `u64` se pasa de largo.
        assert_eq!(lee(None, &[("j", "7", "sub", "k")]), Some(Dispersa));
    }

    #[test]
    fn lo_que_no_se_sabe_no_se_dice() {
        assert_eq!(lee(None, &[("j", "k", "mul", "n")]), None);
        assert_eq!(lee(None, &[("j", "x", "add", "k")]), None);
        assert_eq!(lee(None, &[("j", "n", "and", "k")]), None);
    }
}
