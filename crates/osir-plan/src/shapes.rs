//! Volumetría de las formas que calibra `osirc tune-cpu` (PLAN.md, hoja de ruta,
//! punto 9).
//!
//! Una función de filas ([`row_shape`]) tiene formas `dim × filas`: `dim` es la K de su
//! `fold 0..%k` y las filas, la longitud de la salida. Si el autor declara la
//! volumetría de alguno de los dos con `hint.volume`/`hint.typical_range`, las formas
//! de fuera no se calibran. Es la misma volumetría que lee el backend
//! ([`declared_volumes`]), que con ella ya quita las versiones por tamaño de esas K.
//! Sin volumetría en ningún eje se calibran todas las formas pedidas.

use crate::{Volume, VolumeUse, declared_volumes, size_hints};
use osir_core::*;
use std::fmt::Write;

/// Volumetría declarada para un eje de la forma.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisVolume {
    /// Valor que la lleva (`dim`, `%d`, `%m`).
    pub value: String,
    pub volume: Volume,
    /// La pista tal como se escribe en el fuente.
    pub hint: String,
}

impl AxisVolume {
    fn contains(&self, n: u32) -> bool {
        (self.volume.lo..=self.volume.hi).contains(&u64::from(n))
    }

    fn range(&self) -> String {
        format!("{}..{}", self.volume.lo, self.volume.hi)
    }
}

/// Volumetría de las formas `dim × filas` de una función de filas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeVolumes {
    pub shape: RowShape,
    /// Volumetría de `dim`, si la hay.
    pub dim: Option<AxisVolume>,
    /// Volumetría de las filas: una por cada valor ligado a `slice.len` de la salida
    /// que la declara. Una forma tiene que caber en todas.
    pub rows: Vec<AxisVolume>,
}

impl ShapeVolumes {
    /// Volumetría de los dos ejes, o `None` si `f` no es una función de filas.
    pub fn of(m: &Module, f: &FnDecl) -> Option<Self> {
        let shape = row_shape(m, f)?;
        let volumes = declared_volumes(m, f);
        let hints = size_hints(m, f);
        let axis = |v: &String| {
            let volume = *volumes.get(v)?;
            let (h, ..) = hints.iter().find(|(_, x, _, s)| x == v && *s == VolumeUse::Taken)?;
            Some(AxisVolume { value: v.clone(), volume, hint: fmt_hint(h) })
        };
        Some(Self { dim: axis(&shape.dim), rows: shape.rows.iter().filter_map(axis).collect(), shape })
    }

    /// Sin volumetría en ningún eje: se calibran todas las formas.
    pub fn is_empty(&self) -> bool {
        self.dim.is_none() && self.rows.is_empty()
    }

    /// Volumetría del valor `v` si es uno de los ejes, con el nombre del eje.
    pub fn axis(&self, v: &str) -> Option<(&'static str, &AxisVolume)> {
        let dim = self.dim.iter().map(|a| ("dim", a));
        dim.chain(self.rows.iter().map(|a| ("filas", a))).find(|(_, a)| a.value == v)
    }

    /// Por qué la forma `dim × rows` no se calibra, o `None` si cae en la volumetría.
    pub fn outside(&self, dim: u32, rows: u32) -> Option<String> {
        let mut why = Vec::new();
        if let Some(a) = self.dim.as_ref().filter(|a| !a.contains(dim)) {
            why.push(format!("dim = {dim} cae fuera de {}", a.range()));
        }
        for a in self.rows.iter().filter(|a| !a.contains(rows)) {
            let what = if rows == 1 { "1 fila cae".to_string() } else { format!("{rows} filas caen") };
            why.push(format!("{what} fuera de {} (`{}`)", a.range(), a.value));
        }
        (!why.is_empty()).then(|| why.join("; "))
    }

    /// Tabla para el autor, en líneas de comentario como la de `osirc plan`: la
    /// volumetría de cada eje y las formas de `shapes` que no se calibran, y por qué.
    pub fn explain_text(&self, f: &str, shapes: &[(u32, u32)]) -> String {
        let mut out = String::from("# Volumetría de las formas que calibra tune-cpu\n#\n");
        let _ = writeln!(out, "# {f}");
        let s = &self.shape;
        let declared = |a: Option<&AxisVolume>| {
            a.map_or("sin volumetría declarada".to_string(), |a| format!("{}, de {}", a.range(), a.hint))
        };
        let _ = writeln!(out, "#   dim (`{}`, la K de `fold 0..{}`): {}", s.dim, s.dim, declared(self.dim.as_ref()));
        if self.rows.is_empty() {
            let _ = writeln!(out, "#   filas (longitud de `{}`): {}", s.out, declared(None));
        }
        for a in &self.rows {
            let _ = writeln!(out, "#   filas (`{} = slice.len({})`): {}", a.value, s.out, declared(Some(a)));
        }
        let cut: Vec<_> = shapes
            .iter()
            .filter_map(|&(d, n)| Some((format!("{d}×{n}"), self.outside(d, n)?)))
            .collect();
        if cut.is_empty() {
            let all = match shapes.len() {
                1 => "la forma pedida cae".to_string(),
                n => format!("las {n} formas pedidas caen"),
            };
            let _ = writeln!(out, "#   formas que no se calibran: ninguna ({all} en la volumetría)");
            return out;
        }
        let _ = writeln!(out, "#   formas que no se calibran ({} de {}):", cut.len(), shapes.len());
        let w = cut.iter().map(|(f, _)| f.chars().count()).max().unwrap_or(0).max(5);
        let _ = writeln!(out, "#     {:<w$}  por qué", "forma");
        for (shape, why) in &cut {
            let pad = w - shape.chars().count();
            let _ = writeln!(out, "#     {shape}{:pad$}  {why}", "");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: &str = r#"module t.rows v1
fn rows<R_x, R_w, R_y>(
  x: slice<R_x, shr, f32<ieee754>>,
  w: slice<R_w, shr, f32<ieee754>>,
  y: slice<R_y, mut, f32<ieee754>>,
  s_y: st<R_y>
) -> (s_y': st<R_y>)
where disjoint(R_x, R_y), disjoint(R_w, R_y)
{
  %d = slice.len(x)
  %n = slice.len(y)
  HINTS
  %s = par_for<R_y>(out = (y, s_y)) |%i| {
    %base = u64.mul<wrap>(%i, %d)
    %dot = fold<+, f32<reassoc(ulp=4)>>(0..%d, init = 0.0:f32<reassoc(ulp=4)>) |%k| {
      %idx = u64.add<wrap>(%base, %k)
      %p = f32.mul<reassoc(ulp=4)>(x[%k], w[%idx])
      yield %p
    }
    %v = cast<f32<ieee754>>(%dot)
    yield %v
  }
  return (%s)
}
"#;

    fn volumes(hints: &str) -> ShapeVolumes {
        let m = parse_module(&ROWS.replace("HINTS", hints)).unwrap();
        ShapeVolumes::of(&m, &m.functions[0]).unwrap()
    }

    #[test]
    fn axes_are_the_fold_length_and_the_output_length() {
        let v = volumes("");
        assert_eq!((v.shape.dim.as_str(), v.shape.out.as_str()), ("%d", "y"));
        assert_eq!(v.shape.rows, vec!["%n".to_string()]);
        assert!(v.is_empty() && v.outside(1, 1).is_none());
        // Una pista sobre otro valor no es volumetría de la forma.
        assert!(volumes("hint.volume(%d, 8..64)").rows.is_empty());
        assert!(volumes("hint.volume(%n, 8..64)").dim.is_none());
    }

    #[test]
    fn shapes_outside_either_axis_are_not_calibrated() {
        let v = volumes("hint.volume(%d, 8..64, typical = 16)\n  hint.typical_range(%n, 100..200)");
        assert_eq!(v.dim.as_ref().unwrap().hint, "hint.volume(%d, 8..64, typical = 16)");
        assert_eq!(v.axis("%n").unwrap().0, "filas");
        assert!(v.outside(8, 100).is_none() && v.outside(64, 200).is_none());
        assert_eq!(v.outside(7, 150).unwrap(), "dim = 7 cae fuera de 8..64");
        assert_eq!(v.outside(16, 1).unwrap(), "1 fila cae fuera de 100..200 (`%n`)");
        assert_eq!(
            v.outside(65, 201).unwrap(),
            "dim = 65 cae fuera de 8..64; 201 filas caen fuera de 100..200 (`%n`)"
        );
        let text = v.explain_text("rows", &[(4, 150), (16, 150), (1024, 7)]);
        assert!(text.contains("#   dim (`%d`, la K de `fold 0..%d`): 8..64, de hint.volume(%d, 8..64, typical = 16)\n"), "{text}");
        assert!(text.contains("#   filas (`%n = slice.len(y)`): 100..200, de hint.typical_range(%n, 100..200)\n"), "{text}");
        assert!(text.contains("#   formas que no se calibran (2 de 3):\n#     forma   por qué\n"), "{text}");
        assert!(text.contains("#     4×150   dim = 4 cae fuera de 8..64\n"), "{text}");
        assert!(!text.contains("16×150"), "{text}");
        let none = v.explain_text("rows", &[(16, 150)]);
        assert!(none.ends_with("#   formas que no se calibran: ninguna (la forma pedida cae en la volumetría)\n"), "{none}");
    }

    #[test]
    fn only_the_volume_the_backend_takes_counts() {
        // La segunda pista sobre el mismo valor no cuenta, como en el backend.
        let v = volumes("hint.volume(%d, 8..64)\n  hint.volume(%d, 1..4)");
        assert_eq!(v.dim.as_ref().unwrap().volume.hi, 64);
        let text = v.explain_text("rows", &[(8, 1), (9, 2)]);
        assert!(text.contains("#   filas (longitud de `y`): sin volumetría declarada\n"), "{text}");
        assert!(text.ends_with("ninguna (las 2 formas pedidas caen en la volumetría)\n"), "{text}");
    }

    #[test]
    fn explicit_dim_parameter_and_row_count_of_vector_search() {
        let m = parse_module(include_str!("../../../examples/vector_search.osir")).unwrap();
        let v = ShapeVolumes::of(&m, &m.functions[0]).unwrap();
        assert!(v.shape.explicit && v.shape.dim == "dim" && v.dim.is_none());
        assert_eq!(v.rows[0].hint, "hint.typical_range(%m, 65536..1048576)");
        assert_eq!(v.outside(768, 100_000), None);
        assert_eq!(v.outside(768, 4096).unwrap(), "4096 filas caen fuera de 65536..1048576 (`%m`)");
        // La longitud de los pesos no es un eje de la forma: su pista no recorta nada.
        let src = ROWS.replace("HINTS", "hint.volume(%n, 1..2)").replace("%n = slice.len(y)", "%n = slice.len(w)");
        let m = parse_module(&src).unwrap();
        assert!(ShapeVolumes::of(&m, &m.functions[0]).unwrap().is_empty());
    }
}
