//! Lector de JSON estricto (RFC 8259) para los ficheros `--config`: guarda la línea y
//! la columna de cada valor y de cada clave para que la validación diga dónde está el
//! fallo, y rechaza las claves repetidas, que otros lectores aceptan quedándose con la
//! última sin avisar.

use std::fmt;

/// Posición en el texto: línea y columna (en caracteres), desde 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pos {
    pub line: u32,
    pub col: u32,
}

impl fmt::Display for Pos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// El número tal como se escribe: la validación decide qué admite.
    Num(String),
    Str(String),
    Arr(Vec<Node>),
    /// Claves en el orden del fichero, sin repetir.
    Obj(Vec<(Key, Node)>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub pos: Pos,
    pub value: Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Key {
    pub name: String,
    pub pos: Pos,
}

impl Json {
    /// Nombre del tipo para los mensajes de error.
    pub fn kind(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "un booleano",
            Json::Num(_) => "un número",
            Json::Str(_) => "una cadena",
            Json::Arr(_) => "una lista",
            Json::Obj(_) => "un objeto",
        }
    }
}

/// Anidamiento máximo: un fichero de configuración no necesita más, y así un fichero
/// malicioso no agota la pila.
const MAX_DEPTH: u32 = 64;

/// Lee un documento JSON completo.
pub fn parse(text: &str) -> Result<Node, (Pos, String)> {
    let mut p = Parser { chars: text.chars().collect(), i: 0, line: 1, col: 1 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i < p.chars.len() {
        return Err((p.pos(), "sobra texto después del documento JSON".into()));
    }
    Ok(v)
}

struct Parser {
    chars: Vec<char>,
    i: usize,
    line: u32,
    col: u32,
}

impl Parser {
    fn pos(&self) -> Pos {
        Pos { line: self.line, col: self.col }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.i).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.i += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(c)
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.bump();
        }
    }

    fn err<T>(&self, msg: impl Into<String>) -> Result<T, (Pos, String)> {
        Err((self.pos(), msg.into()))
    }

    fn found(&self) -> String {
        match self.peek() {
            None => "el final del fichero".into(),
            Some(c) => format!("«{c}»"),
        }
    }

    fn expect(&mut self, c: char) -> Result<(), (Pos, String)> {
        if self.peek() == Some(c) {
            self.bump();
            Ok(())
        } else {
            self.err(format!("se esperaba «{c}» y hay {}", self.found()))
        }
    }

    fn value(&mut self, depth: u32) -> Result<Node, (Pos, String)> {
        let pos = self.pos();
        if depth > MAX_DEPTH {
            return self.err(format!("anidamiento de más de {MAX_DEPTH} niveles"));
        }
        let value = match self.peek() {
            Some('{') => self.object(depth)?,
            Some('[') => self.array(depth)?,
            Some('"') => Json::Str(self.string()?),
            Some('-' | '0'..='9') => Json::Num(self.number()?),
            Some(c) if c.is_alphabetic() => {
                let mut word = String::new();
                while let Some(c) = self.peek().filter(|c| c.is_alphanumeric()) {
                    word.push(c);
                    self.bump();
                }
                match word.as_str() {
                    "true" => Json::Bool(true),
                    "false" => Json::Bool(false),
                    "null" => Json::Null,
                    _ => return Err((pos, format!("«{word}» no es un valor JSON (¿falta poner comillas?)"))),
                }
            }
            _ => return self.err(format!("se esperaba un valor y hay {}", self.found())),
        };
        Ok(Node { pos, value })
    }

    fn object(&mut self, depth: u32) -> Result<Json, (Pos, String)> {
        self.expect('{')?;
        let mut members: Vec<(Key, Node)> = Vec::new();
        self.ws();
        if self.peek() == Some('}') {
            self.bump();
            return Ok(Json::Obj(members));
        }
        loop {
            self.ws();
            let pos = self.pos();
            if self.peek() != Some('"') {
                return self.err(format!("se esperaba una clave entre comillas y hay {}", self.found()));
            }
            let name = self.string()?;
            if let Some((first, _)) = members.iter().find(|(k, _)| k.name == name) {
                return Err((pos, format!("clave repetida «{name}» (ya aparece en {})", first.pos)));
            }
            self.ws();
            self.expect(':')?;
            self.ws();
            let v = self.value(depth + 1)?;
            members.push((Key { name, pos }, v));
            self.ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    return Ok(Json::Obj(members));
                }
                _ => return self.err(format!("se esperaba «,» o «}}» y hay {}", self.found())),
            }
        }
    }

    fn array(&mut self, depth: u32) -> Result<Json, (Pos, String)> {
        self.expect('[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(']') {
            self.bump();
            return Ok(Json::Arr(items));
        }
        loop {
            self.ws();
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    return Ok(Json::Arr(items));
                }
                _ => return self.err(format!("se esperaba «,» o «]» y hay {}", self.found())),
            }
        }
    }

    fn string(&mut self) -> Result<String, (Pos, String)> {
        self.expect('"')?;
        let mut s = String::new();
        loop {
            let pos = self.pos();
            match self.bump() {
                None => return Err((pos, "cadena sin cerrar".into())),
                Some('"') => return Ok(s),
                Some('\\') => match self.bump() {
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('/') => s.push('/'),
                    Some('b') => s.push('\u{8}'),
                    Some('f') => s.push('\u{c}'),
                    Some('n') => s.push('\n'),
                    Some('r') => s.push('\r'),
                    Some('t') => s.push('\t'),
                    Some('u') => {
                        let hi = self.hex4()?;
                        let c = if (0xD800..0xDC00).contains(&hi) {
                            if self.bump() != Some('\\') || self.bump() != Some('u') {
                                return Err((pos, "\\u de sustituto alto sin su pareja baja".into()));
                            }
                            let lo = self.hex4()?;
                            if !(0xDC00..0xE000).contains(&lo) {
                                return Err((pos, "\\u de sustituto alto sin su pareja baja".into()));
                            }
                            char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
                        } else {
                            char::from_u32(hi)
                        };
                        match c {
                            Some(c) => s.push(c),
                            None => return Err((pos, "\\u no es un carácter válido".into())),
                        }
                    }
                    _ => return Err((pos, "escape desconocido en la cadena".into())),
                },
                Some(c) if (c as u32) < 0x20 => {
                    return Err((pos, "carácter de control sin escapar en la cadena".into()));
                }
                Some(c) => s.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, (Pos, String)> {
        let mut v = 0;
        for _ in 0..4 {
            let pos = self.pos();
            match self.bump().and_then(|c| c.to_digit(16)) {
                Some(d) => v = v * 16 + d,
                None => return Err((pos, "\\u necesita cuatro cifras hexadecimales".into())),
            }
        }
        Ok(v)
    }

    fn digits(&mut self, out: &mut String) -> Result<(), (Pos, String)> {
        if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
            return self.err(format!("se esperaba una cifra y hay {}", self.found()));
        }
        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            out.push(c);
            self.bump();
        }
        Ok(())
    }

    fn number(&mut self) -> Result<String, (Pos, String)> {
        let mut s = String::new();
        if self.peek() == Some('-') {
            s.push('-');
            self.bump();
        }
        if self.peek() == Some('0') {
            s.push('0');
            self.bump();
            if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                return self.err("un número no puede empezar por 0 seguido de más cifras");
            }
        } else {
            self.digits(&mut s)?;
        }
        if self.peek() == Some('.') {
            s.push('.');
            self.bump();
            self.digits(&mut s)?;
        }
        if let Some(e @ ('e' | 'E')) = self.peek() {
            s.push(e);
            self.bump();
            if let Some(sign @ ('+' | '-')) = self.peek() {
                s.push(sign);
                self.bump();
            }
            self.digits(&mut s)?;
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(text: &str) -> String {
        let (pos, msg) = parse(text).unwrap_err();
        format!("{pos}: {msg}")
    }

    #[test]
    fn reads_values_with_positions_in_file_order() {
        let v = parse("{\n  \"b\": [1, -2.5e3, true, null],\n  \"a\": \"x\\u00e9\\ud83d\\ude00\"\n}").unwrap();
        let Json::Obj(m) = v.value else { panic!() };
        assert_eq!(m[0].0.name, "b");
        assert_eq!(m[0].0.pos, Pos { line: 2, col: 3 });
        assert_eq!(m[1].1.pos, Pos { line: 3, col: 8 });
        assert_eq!(m[1].1.value, Json::Str("xé😀".into()));
        let Json::Arr(items) = &m[0].1.value else { panic!() };
        assert_eq!(items[1].value, Json::Num("-2.5e3".into()));
        assert_eq!(items[2].value, Json::Bool(true));
        assert_eq!(items[3].value, Json::Null);
    }

    #[test]
    fn rejects_what_strict_json_rejects() {
        assert_eq!(err("{\"a\": 1, \"a\": 2}"), "1:10: clave repetida «a» (ya aparece en 1:2)");
        assert_eq!(err("{\"a\": 1,}"), "1:9: se esperaba una clave entre comillas y hay «}»");
        assert_eq!(err("{a: 1}"), "1:2: se esperaba una clave entre comillas y hay «a»");
        assert_eq!(err("[1, 2"), "1:6: se esperaba «,» o «]» y hay el final del fichero");
        assert_eq!(err("{} x"), "1:4: sobra texto después del documento JSON");
        assert_eq!(err("[01]"), "1:3: un número no puede empezar por 0 seguido de más cifras");
        assert_eq!(err("[1.]"), "1:4: se esperaba una cifra y hay «]»");
        assert_eq!(err("[cpu]"), "1:2: «cpu» no es un valor JSON (¿falta poner comillas?)");
        assert_eq!(err("\"a\tb\""), "1:3: carácter de control sin escapar en la cadena");
        assert_eq!(err("\"\\x\""), "1:2: escape desconocido en la cadena");
        assert_eq!(err(&"[".repeat(100)), "1:66: anidamiento de más de 64 niveles");
    }
}
