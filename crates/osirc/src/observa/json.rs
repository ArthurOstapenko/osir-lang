//! JSON de salida. El de entrada lo lee `osir_plan::json`.
use osir_plan::json::Json;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Nada,
    Si(bool),
    Num(f64),
    Txt(String),
    Lista(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl From<&str> for J {
    fn from(s: &str) -> Self {
        J::Txt(s.to_string())
    }
}
impl From<String> for J {
    fn from(s: String) -> Self {
        J::Txt(s)
    }
}
impl From<bool> for J {
    fn from(b: bool) -> Self {
        J::Si(b)
    }
}
macro_rules! numeros { ($($t:ty)*) => { $(impl From<$t> for J { fn from(n: $t) -> Self { J::Num(n as f64) } })* } }
numeros!(f64 u64 u32 usize i32 i64);
impl<T: Into<J>> From<Vec<T>> for J {
    fn from(v: Vec<T>) -> Self {
        J::Lista(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<J>> From<Option<T>> for J {
    fn from(v: Option<T>) -> Self {
        v.map_or(J::Nada, Into::into)
    }
}
impl From<&Json> for J {
    fn from(j: &Json) -> Self {
        match j {
            Json::Null => J::Nada,
            Json::Bool(b) => J::Si(*b),
            Json::Num(n) => n.parse().map_or(J::Nada, J::Num),
            Json::Str(s) => J::Txt(s.clone()),
            Json::Arr(v) => J::Lista(v.iter().map(|n| (&n.value).into()).collect()),
            Json::Obj(v) => J::Obj(v.iter().map(|(k, n)| (k.name.clone(), (&n.value).into())).collect()),
        }
    }
}

/// `obj!{"a": 1, "b": "x"}`. Lo que no se sabe (`None`) no sale.
macro_rules! obj {
    ($($k:literal : $v:expr),* $(,)?) => {
        $crate::observa::json::J::Obj(vec![$(($k.to_string(), $v.into())),*]).sin_nada()
    };
}
pub(crate) use obj;

impl J {
    pub fn sin_nada(self) -> Self {
        match self {
            J::Obj(v) => J::Obj(v.into_iter().filter(|(_, v)| *v != J::Nada).collect()),
            j => j,
        }
    }

    pub fn leer(texto: &str) -> Result<J, String> {
        osir_plan::json::parse(texto).map(|n| (&n.value).into()).map_err(|(p, m)| format!("{p}: {m}"))
    }

    pub fn get(&self, clave: &str) -> Option<&J> {
        match self {
            J::Obj(v) => v.iter().find(|(k, _)| k == clave).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn txt(&self, clave: &str) -> Option<&str> {
        match self.get(clave) {
            Some(J::Txt(s)) => Some(s),
            _ => None,
        }
    }

    pub fn num(&self, clave: &str) -> Option<f64> {
        match self.get(clave) {
            Some(J::Num(n)) => Some(*n),
            _ => None,
        }
    }

    pub fn lista(&self, clave: &str) -> Vec<String> {
        match self.get(clave) {
            Some(J::Lista(v)) => v.iter().map(|x| if let J::Txt(s) = x { s.clone() } else { x.to_string() }).collect(),
            _ => vec![],
        }
    }
}

fn cadena(f: &mut fmt::Formatter<'_>, s: &str) -> fmt::Result {
    f.write_str("\"")?;
    for c in s.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            c if (c as u32) < 0x20 => write!(f, "\\u{:04x}", c as u32)?,
            c => write!(f, "{c}")?,
        }
    }
    f.write_str("\"")
}

impl fmt::Display for J {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            J::Nada => f.write_str("null"),
            J::Si(b) => write!(f, "{b}"),
            J::Num(n) if !n.is_finite() => f.write_str("null"),
            J::Num(n) if n.fract() == 0.0 && n.abs() < 9e15 => write!(f, "{}", *n as i64),
            // Con cuatro cifras sobra para leer una medida.
            J::Num(n) if n.abs() >= 1000.0 => write!(f, "{n:.1}"),
            J::Num(n) => {
                let cifras = (3 - n.abs().log10().floor() as i32).clamp(0, 12) as usize;
                let s = format!("{n:.cifras$}");
                f.write_str(if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { &s })
            }
            J::Txt(s) => cadena(f, s),
            J::Lista(v) => {
                f.write_str("[")?;
                for (i, x) in v.iter().enumerate() {
                    write!(f, "{}{x}", if i > 0 { "," } else { "" })?;
                }
                f.write_str("]")
            }
            J::Obj(v) => {
                f.write_str("{")?;
                for (i, (k, x)) in v.iter().enumerate() {
                    f.write_str(if i > 0 { "," } else { "" })?;
                    cadena(f, k)?;
                    write!(f, ":{x}")?;
                }
                f.write_str("}")
            }
        }
    }
}

#[test]
fn ida_y_vuelta() {
    let j = obj! {"a": 1u32, "b": "x\"\n", "c": vec![0.125, 1234.56], "no": None::<f64>, "d": true};
    assert_eq!(j.to_string(), r#"{"a":1,"b":"x\"\n","c":[0.125,1234.6],"d":true}"#);
    assert_eq!(J::leer(&j.to_string()).unwrap().txt("b"), Some("x\"\n"));
}
