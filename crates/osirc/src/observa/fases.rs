//! El tiempo de una función repartido por fases: sus bucles y bloques, tal como están escritos, y las piezas que el compilador copia
//! dentro. Sale de las muestras de siempre, sin poner nada en el programa.
use super::json::{J, obj};
use super::vista::{n, pct, recorta};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Hasta qué profundidad y cuántas se enseñan, y desde qué parte de la función.
const HONDO: usize = 8;
const FILAS: usize = 40;
const MINIMO: f64 = 1.0;

/// Un paso del camino hasta el sitio que se mira.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Paso {
    /// Primera y última línea de un bloque, y la primera escrita.
    Bloque(u32, u32, String),
    /// Una función a la que llama, copiada dentro o no, o una pieza del compilador.
    Llama(String),
}

impl Paso {
    fn texto(&self) -> String {
        match self {
            Paso::Bloque(de, a, t) => format!("{de}-{a}  {}", recorta(t.trim_end_matches(['{', ' ']))),
            Paso::Llama(f) => f.clone(),
        }
    }
}

#[derive(Default, Debug)]
struct Nodo {
    ns: u64,
    hijos: BTreeMap<Paso, Nodo>,
}

#[derive(Default, Debug)]
pub struct Fases {
    pub funcion: String,
    raiz: Nodo,
}

impl Fases {
    pub fn de(funcion: &str) -> Self {
        Self { funcion: funcion.into(), raiz: Nodo::default() }
    }

    pub fn suma(&mut self, camino: Vec<Paso>, ns: u64) {
        let mut nodo = &mut self.raiz;
        nodo.ns += ns;
        for p in camino.into_iter().take(HONDO) {
            nodo = nodo.hijos.entry(p).or_default();
            nodo.ns += ns;
        }
    }

    /// (nivel, qué es, ns), en el orden en que se enseñan. Lo que una fase gasta fuera de las que lleva dentro va aparte.
    fn filas(&self) -> Vec<(usize, Option<&Paso>, u64)> {
        fn baja<'a>(nodo: &'a Nodo, nivel: usize, total: u64, salen: &mut Vec<(usize, Option<&'a Paso>, u64)>) {
            let mut hijos: Vec<_> = nodo.hijos.iter().filter(|h| pct(h.1.ns, total) >= MINIMO).collect();
            hijos.sort_by_key(|h| std::cmp::Reverse(h.1.ns));
            let resto = nodo.ns - hijos.iter().map(|h| h.1.ns).sum::<u64>();
            for (p, h) in &hijos {
                salen.push((nivel, Some(p), h.ns));
                baja(h, nivel + 1, total, salen);
            }
            if !hijos.is_empty() && pct(resto, total) >= MINIMO {
                salen.push((nivel, None, resto));
            }
        }
        let mut v = vec![];
        baja(&self.raiz, 0, self.raiz.ns, &mut v);
        v.truncate(FILAS);
        v
    }

    pub fn texto(&self, cpu: u64) -> String {
        let mut s = format!("\nFASES DE {}\n", self.funcion);
        if self.raiz.ns == 0 {
            s.push_str("  No se la ha visto trabajar: puede que ese no sea su nombre, que dure muy poco o que no lleve líneas.\n");
            return s;
        }
        let _ = writeln!(s, "  Entre todos los hilos, {} ms de CPU: el {} % del programa. Los porcentajes de abajo son de la función.", n(self.raiz.ns as f64 / 1e6, 1), n(pct(self.raiz.ns, cpu), 1));
        let filas = self.filas();
        if filas.is_empty() {
            s.push_str("  No tiene partes que separar: es un solo tramo. Con --asm se ve por dentro.\n");
        }
        for (nivel, paso, ns) in filas {
            let que = paso.map_or("lo demás".into(), Paso::texto);
            let _ = writeln!(s, "  {:>6} %  {:>9} ms  {}{que}", n(pct(ns, self.raiz.ns), 1), n(ns as f64 / 1e6, 1), "  ".repeat(nivel));
        }
        s
    }

    pub fn json(&self, cpu: u64) -> J {
        obj! {
            "funcion": self.funcion.clone(), "cpu_ms": self.raiz.ns as f64 / 1e6, "porcentaje_del_programa": pct(self.raiz.ns, cpu),
            "fases": J::Lista(self.filas().into_iter().map(|(nivel, paso, ns)| {
                let (que, de, a) = match paso {
                    None => ("lo demás".to_string(), None, None),
                    Some(Paso::Llama(f)) => (f.clone(), None, None),
                    Some(Paso::Bloque(de, a, t)) => (t.clone(), Some(*de), Some(*a)),
                };
                obj! {"nivel": nivel, "que": que, "linea": de, "hasta": a, "cpu_ms": ns as f64 / 1e6, "porcentaje": pct(ns, self.raiz.ns)}
            }).collect()),
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn cada_fase_suma_lo_suyo_y_lo_que_queda_se_dice() {
        let mut f = Fases::de("f");
        let b = |de, a| Paso::Bloque(de, a, format!("bucle {de} {{"));
        f.suma(vec![b(3, 9)], 100);
        f.suma(vec![b(3, 9), Paso::Llama("g".into())], 300);
        f.suma(vec![b(12, 20)], 500);
        f.suma(vec![], 95);
        f.suma(vec![b(30, 31)], 5);
        let v: Vec<_> = f.filas().into_iter().map(|(n, p, ns)| (n, p.map_or("lo demás".into(), Paso::texto), ns)).collect();
        assert_eq!(v, [(0, "12-20  bucle 12".into(), 500), (0, "3-9  bucle 3".into(), 400), (1, "g".into(), 300), (1, "lo demás".into(), 100), (0, "lo demás".to_string(), 100)]);
        let t = f.texto(2000);
        assert!(t.contains("el 50,0 % del programa") && t.contains("50,0 %"), "{t}");
        assert!(Fases::de("g").texto(1).contains("No se la ha visto"));
    }
}
