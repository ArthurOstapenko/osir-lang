//! Slices comprimidos (`where compress(R, codec)`, hoja de ruta, punto 29): los slices
//! `shr` de la región `R` no viven en memoria como un array, sino como el contenedor del
//! códec. El intérprete no lo ve (lee los valores originales); el código nativo recibe las
//! partes del contenedor en el ABI y descomprime cada lectura `w[k]` en el bucle que lee.

use crate::ir::{FnDecl, IntWidth, TypeExpr, WhereClause};

/// Una parte del contenedor en el ABI: nombre (sufijo del parámetro) y anchura del entero
/// sin signo de sus elementos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecPart {
    pub name: &'static str,
    pub width: IntWidth,
}

/// Partes de `float_exp3` en el orden del ABI (lib/compress/float_exp3.osir documenta el
/// formato): tabla de exponentes, signo y mantisa, tres planos de bits del código,
/// escapes antes de cada grupo dentro de su superbloque, antes de cada superbloque, y los
/// exponentes escapados.
pub const FLOAT_EXP3_PARTS: [CodecPart; 8] = [
    CodecPart { name: "tab", width: IntWidth::W8 },
    CodecPart { name: "sm", width: IntWidth::W8 },
    CodecPart { name: "p0", width: IntWidth::W64 },
    CodecPart { name: "p1", width: IntWidth::W64 },
    CodecPart { name: "p2", width: IntWidth::W64 },
    CodecPart { name: "gb", width: IntWidth::W16 },
    CodecPart { name: "sb", width: IntWidth::W32 },
    CodecPart { name: "esc", width: IntWidth::W8 },
];

/// Partes del contenedor de un códec conocido.
pub fn codec_parts(codec: &str) -> Option<&'static [CodecPart]> {
    match codec {
        "float_exp3" => Some(&FLOAT_EXP3_PARTS),
        _ => None,
    }
}

/// Códec con el que llega el parámetro `pname` (un slice de una región `compress`).
pub fn param_codec<'a>(func: &'a FnDecl, pname: &str) -> Option<&'a str> {
    let region = func.params.iter().find_map(|(p, t)| match t {
        TypeExpr::Slice { region, .. } if p == pname => Some(region),
        _ => None,
    })?;
    func.where_clauses.iter().find_map(|w| match w {
        WhereClause::Compress { region: r, codec } if r == region => Some(codec.as_str()),
        _ => None,
    })
}
