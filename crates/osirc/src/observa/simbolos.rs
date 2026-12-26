//! De una dirección a su función y a su línea de OSIR, leyendo el binario (Mach-O o ELF) y las
//! líneas que guardó `--lines` en DWARF 4. No hace falta ningún programa externo.
use crate::lineas;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[derive(Default)]
pub struct Binario {
    /// Dirección en el fichero y nombre, en orden.
    simbolos: Vec<(u64, String)>,
    /// Dirección, fichero y línea, en orden. Línea 0: aquí acaba lo que se sabe.
    lineas: Vec<(u64, u32, u32)>,
    /// Las funciones y lo que llevan copiado en línea, por dónde empiezan.
    copias: Vec<Copia>,
    /// Como en `Partes`.
    trozos: Vec<[u64; 3]>,
    ficheros: Vec<String>,
    /// El texto con el que se compiló.
    fuentes: BTreeMap<String, Vec<String>>,
}

/// Un trozo de código que es de una función: la que tiene el símbolo o una copiada dentro, según DWARF.
#[derive(Clone, Debug)]
pub struct Copia {
    de: u64,
    a: u64,
    /// Cuántas la contienen.
    nivel: u32,
    pub nombre: Option<Rc<str>>,
    /// Fichero y línea desde donde se la llama. Sin nada si no es una copia, o si la llama otra pieza del compilador.
    llamada: Option<(u32, u32)>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Sitio {
    pub fichero: String,
    pub linea: u32,
}

struct Lector<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Lector<'a> {
    fn n(&mut self, bytes: usize) -> Option<u64> {
        let t = self.b.get(self.p..self.p.checked_add(bytes)?)?;
        self.p += bytes;
        Some(t.iter().rev().fold(0, |v, &c| v << 8 | u64::from(c)))
    }

    fn uleb(&mut self) -> Option<u64> {
        let (mut v, mut k) = (0u64, 0);
        loop {
            let c = self.n(1)?;
            v |= (c & 0x7f).checked_shl(k)?;
            if c & 0x80 == 0 {
                return Some(v);
            }
            k += 7;
        }
    }

    fn sleb(&mut self) -> Option<i64> {
        let (mut v, mut k) = (0i64, 0);
        loop {
            let c = self.n(1)?;
            v |= ((c & 0x7f) as i64).checked_shl(k)?;
            k += 7;
            if c & 0x80 == 0 {
                return Some(if c & 0x40 != 0 && k < 64 { v | -1i64 << k } else { v });
            }
        }
    }

    fn cadena(&mut self) -> Option<&'a str> {
        let resto = self.b.get(self.p..)?;
        let n = resto.iter().position(|&c| c == 0)?;
        self.p += n + 1;
        std::str::from_utf8(&resto[..n]).ok()
    }
}

fn u32_en(b: &[u8], a: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(a..a.checked_add(4)?)?.try_into().ok()?))
}

fn u64_en(b: &[u8], a: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(a..a.checked_add(8)?)?.try_into().ok()?))
}

/// Un binario universal lleva uno por arquitectura.
fn el_de_aqui(b: &[u8]) -> &[u8] {
    if b.get(..4) != Some(&[0xca, 0xfe, 0xba, 0xbe]) {
        return b;
    }
    let grande = |a: usize| u32_en(b, a).map(u32::swap_bytes);
    let quiere = if cfg!(target_arch = "aarch64") { 0x0100_000c } else { 0x0100_0007 };
    (0..grande(4).unwrap_or(0).min(16) as usize)
        .map(|i| 8 + i * 20)
        .find(|&a| grande(a) == Some(quiere))
        .and_then(|a| {
            let (de, n) = (grande(a + 8)? as usize, grande(a + 12)? as usize);
            b.get(de..de.checked_add(n)?)
        })
        .unwrap_or(b)
}

struct Partes<'a> {
    simbolos: Vec<(u64, String)>,
    lineas: &'a [u8],
    info: &'a [u8],
    abbrev: &'a [u8],
    rangos: &'a [u8],
    cadenas: &'a [u8],
    /// De un ELF: dónde está cada trozo en el fichero, cuánto mide y en qué dirección se carga.
    trozos: Vec<[u64; 3]>,
    uuid: [u8; 16],
}

fn macho(b: &[u8]) -> Option<Partes<'_>> {
    let mut partes = Partes { simbolos: vec![], lineas: &[], info: &[], abbrev: &[], rangos: &[], cadenas: &[], trozos: vec![], uuid: [0; 16] };
    let mut o = 32;
    for _ in 0..u32_en(b, 16)? {
        let (orden, largo) = (u32_en(b, o)?, u32_en(b, o + 4)? as usize);
        match orden {
            0x19 if b.get(o + 8..o + 15)? == b"__DWARF" => {
                for k in 0..u32_en(b, o + 64)? as usize {
                    let s = o + 72 + k * 80;
                    let sect = b.get(s..s + 16)?;
                    let (n, de) = (u64_en(b, s + 40)? as usize, u32_en(b, s + 48)? as usize);
                    if sect.starts_with(b"__debug_line\0") {
                        partes.lineas = b.get(de..de.checked_add(n)?)?;
                    } else if sect.starts_with(b"__debug_info\0") {
                        partes.info = b.get(de..de.checked_add(n)?)?;
                    } else if sect.starts_with(b"__debug_abbrev\0") {
                        partes.abbrev = b.get(de..de.checked_add(n)?)?;
                    } else if sect.starts_with(b"__debug_str\0") {
                        partes.cadenas = b.get(de..de.checked_add(n)?)?;
                    } else if sect.starts_with(b"__debug_ranges\0") {
                        partes.rangos = b.get(de..de.checked_add(n)?)?;
                    }
                }
            }
            0x1b => partes.uuid = b.get(o + 8..o + 24)?.try_into().ok()?,
            2 => {
                let (tabla, n, textos) = (u32_en(b, o + 8)? as usize, u32_en(b, o + 12)? as usize, u32_en(b, o + 16)? as usize);
                for k in 0..n {
                    let s = tabla + k * 16;
                    let (nombre, tipo) = (u32_en(b, s)? as usize, *b.get(s + 4)?);
                    // Definidos en una sección, sin contar los de depuración.
                    if tipo & 0xe0 != 0 || tipo & 0x0e != 0x0e {
                        continue;
                    }
                    let nombre = Lector { b, p: textos.checked_add(nombre)? }.cadena()?;
                    partes.simbolos.push((u64_en(b, s + 8)?, nombre.strip_prefix('_').unwrap_or(nombre).to_string()));
                }
            }
            _ => {}
        }
        o += largo.max(8);
    }
    Some(partes)
}

fn elf(b: &[u8]) -> Option<Partes<'_>> {
    let mut partes = Partes { simbolos: vec![], lineas: &[], info: &[], abbrev: &[], rangos: &[], cadenas: &[], trozos: vec![], uuid: [0; 16] };
    let u16_en = |a: usize| Some(u16::from_le_bytes(b.get(a..a + 2)?.try_into().ok()?) as usize);
    let (secciones, n, nombres) = (u64_en(b, 40)? as usize, u16_en(60)?, u16_en(62)?);
    if secciones > b.len() {
        return None;
    }
    let cabeceras = u64_en(b, 32)? as usize;
    for i in 0..u16_en(56)? {
        let c = cabeceras.checked_add(i * 56)?;
        if u32_en(b, c)? == 1 {
            partes.trozos.push([u64_en(b, c + 8)?, u64_en(b, c + 32)?, u64_en(b, c + 16)?]);
        }
    }
    let campo = |i: usize, a: usize| u64_en(b, secciones + i * 64 + a).map(|v| v as usize);
    let texto = |i: usize| {
        let (de, n) = (campo(i, 24)?, campo(i, 32)?);
        b.get(de..de.checked_add(n)?)
    };
    let nombres = texto(nombres)?;
    // La tabla completa, o la dinámica si se quitó la otra.
    for quiere in [2, 11] {
        for i in 0..n {
            let nombre = Lector { b: nombres, p: u32_en(b, secciones + i * 64)? as usize }.cadena()?;
            let tipo = u32_en(b, secciones + i * 64 + 4)?;
            if tipo != 8 {
                if nombre == ".debug_line" {
                    partes.lineas = texto(i)?;
                } else if nombre == ".debug_info" {
                    partes.info = texto(i)?;
                } else if nombre == ".debug_abbrev" {
                    partes.abbrev = texto(i)?;
                } else if nombre == ".debug_str" {
                    partes.cadenas = texto(i)?;
                } else if nombre == ".debug_ranges" {
                    partes.rangos = texto(i)?;
                }
            }
            if tipo != quiere || !partes.simbolos.is_empty() {
                continue;
            }
            let textos = texto(u32_en(b, secciones + i * 64 + 40)? as usize)?;
            for s in texto(i)?.as_chunks::<24>().0 {
                // Funciones con dirección.
                if s[4] & 15 == 2 && u64_en(s, 8)? != 0 {
                    let nombre = Lector { b: textos, p: u32_en(s, 0)? as usize }.cadena()?;
                    let (de, largo) = (u64_en(s, 8)?, u64_en(s, 16)?);
                    partes.simbolos.push((de, nombre.to_string()));
                    // Sin la tabla completa hay huecos: lo que cae ahí no es de la función anterior.
                    if quiere == 11 && largo > 0 {
                        partes.simbolos.push((de + largo, String::new()));
                    }
                }
            }
        }
        if !partes.simbolos.is_empty() {
            break;
        }
    }
    Some(partes)
}

impl Binario {
    /// `uuid` es el de la imagen cargada, para no usar las líneas de otra compilación.
    pub fn abrir(ruta: &Path, uuid: &[u8; 16]) -> Self {
        let mut s = Self { fuentes: lineas::leer(ruta), ..Self::default() };
        let Ok(b) = fs::read(ruta) else { return s };
        let b = el_de_aqui(&b);
        let es_macho = b.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]);
        let Some(partes) = (if es_macho { macho(b) } else if b.starts_with(b"\x7fELF") { elf(b) } else { None }) else { return s };
        (s.simbolos, s.trozos) = (partes.simbolos.clone(), partes.trozos.clone());
        // Donde acaba una y empieza otra, vale la que empieza.
        s.simbolos.sort_by(|a, b| (a.0, a.1.is_empty(), &a.1).cmp(&(b.0, b.1.is_empty(), &b.1)));
        s.simbolos.dedup_by_key(|x| x.0);
        if es_macho {
            if partes.uuid != *uuid {
                // El fichero ya no es el que se está ejecutando.
                s.simbolos.clear();
                return s;
            }
            let mut dsym: PathBuf = ruta.as_os_str().to_owned().into();
            dsym.as_mut_os_string().push(".dSYM/Contents/Resources/DWARF");
            dsym.push(ruta.file_name().unwrap_or_default());
            if let Ok(d) = fs::read(dsym)
                && let Some(partes) = macho(el_de_aqui(&d))
                && partes.uuid == *uuid
            {
                let tablas = s.leer_lineas(partes.lineas);
                s.leer_inlines(&partes, &tablas);
            }
        } else {
            let tablas = s.leer_lineas(partes.lineas);
            s.leer_inlines(&partes, &tablas);
        }
        s
    }

    /// La dirección que le toca a un sitio del fichero.
    pub fn de_fichero(&self, sitio: u64) -> u64 {
        self.trozos.iter().find(|[de, n, _]| (*de..de + n).contains(&sitio)).map_or(sitio, |[de, _, dir]| sitio - de + dir)
    }

    pub fn con_lineas(&self) -> bool {
        !self.lineas.is_empty()
    }

    fn leer_lineas(&mut self, b: &[u8]) -> BTreeMap<u64, Vec<u32>> {
        let mut tablas = BTreeMap::new();
        let mut p = 0;
        while let Some(largo) = u32_en(b, p) {
            let fin = p + 4 + largo as usize;
            if largo >= 0xffff_fff0 || fin > b.len() {
                break;
            }
            // Una unidad que no se entiende (otra versión de DWARF, de C) se salta.
            if let Some(ficheros) = self.unidad(&b[p + 4..fin]) {
                tablas.insert(p as u64, ficheros);
            }
            p = fin;
        }
        self.lineas.sort_by_key(|l| (l.0, l.2 != 0));
        tablas
    }

    fn unidad(&mut self, b: &[u8]) -> Option<Vec<u32>> {
        let mut l = Lector { b, p: 0 };
        if !(2..=4).contains(&l.n(2)?) {
            return None;
        }
        let programa = l.n(4)? as usize + l.p;
        let version = b[0];
        let minimo = l.n(1)?;
        if version == 4 {
            l.n(1)?;
        }
        l.n(1)?;
        let base = l.n(1)? as u8 as i8 as i64;
        let rango = l.n(1)?.max(1);
        let primero = l.n(1)?;
        let largos: Vec<u64> = (1..primero).map(|_| l.n(1)).collect::<Option<_>>()?;
        let mut carpetas = vec![String::new()];
        while let Some(c) = l.cadena().filter(|c| !c.is_empty()) {
            carpetas.push(c.to_string());
        }
        let mut ficheros = vec![0u32];
        while let Some(nombre) = l.cadena().filter(|c| !c.is_empty()) {
            let carpeta = l.uleb()? as usize;
            l.uleb()?;
            l.uleb()?;
            let ruta = match carpetas.get(carpeta) {
                Some(c) if !c.is_empty() && !nombre.starts_with('/') => format!("{c}/{nombre}"),
                _ => nombre.to_string(),
            };
            ficheros.push(self.ficheros.len() as u32);
            self.ficheros.push(ruta);
        }
        l.p = programa;
        let inicio = (0u64, 1usize, 1i64);
        let (mut dir, mut fichero, mut linea) = inicio;
        let mut filas = vec![];
        while l.p < b.len() {
            let op = l.n(1)?;
            let mut apunta = |dir: u64, fichero: usize, linea: i64| filas.push((dir, ficheros.get(fichero).copied().unwrap_or(0), linea as u32));
            if op >= primero {
                let a = op - primero;
                dir = dir.wrapping_add(a / rango * minimo);
                linea = linea.wrapping_add(base + (a % rango) as i64);
                apunta(dir, fichero, linea);
                continue;
            }
            match op {
                0 => {
                    let n = l.uleb()? as usize;
                    let sigue = l.p.checked_add(n)?;
                    match l.n(1)? {
                        1 => {
                            filas.push((dir, 0, 0));
                            (dir, fichero, linea) = inicio;
                        }
                        2 => dir = l.n(8)?,
                        _ => {}
                    }
                    l.p = sigue;
                }
                1 => apunta(dir, fichero, linea),
                2 => dir = dir.wrapping_add(l.uleb()?.wrapping_mul(minimo)),
                3 => linea = linea.wrapping_add(l.sleb()?),
                4 => fichero = l.uleb()? as usize,
                8 => dir = dir.wrapping_add((255 - primero) / rango * minimo),
                9 => dir = dir.wrapping_add(l.n(2)?),
                _ => {
                    for _ in 0..*largos.get(op as usize - 1)? {
                        l.uleb()?;
                    }
                }
            }
        }
        self.lineas.append(&mut filas);
        Some(ficheros)
    }

    /// Lee `DW_TAG_inlined_subroutine` de `.debug_info`/`.debug_abbrev` (DWARF 2-4) para conocer
    /// el fichero y la línea desde donde se llamó a una función copiada en línea.
    fn leer_inlines(&mut self, partes: &Partes<'_>, tablas: &BTreeMap<u64, Vec<u32>>) {
        let (info, abbrev) = (partes.info, partes.abbrev);
        if info.is_empty() || abbrev.is_empty() {
            return;
        }
        let mut p = 0;
        while let Some(largo) = u32_en(info, p) {
            let fin = p + 4 + largo as usize;
            if largo >= 0xffff_fff0 || fin > info.len() {
                break;
            }
            let _ = self.unidad_inlines(&info[p + 4..fin], partes, tablas);
            p = fin;
        }
        self.copias.sort_by_key(|x| (x.de, x.nivel));
    }

    fn unidad_inlines(&mut self, b: &[u8], &Partes { abbrev, rangos, cadenas, .. }: &Partes<'_>, tablas: &BTreeMap<u64, Vec<u32>>) -> Option<()> {
        let mut l = Lector { b, p: 0 };
        let version = l.n(2)?;
        if !(2..=4).contains(&version) {
            return None;
        }
        let abbrev_off = l.n(4)? as usize;
        let addr_sz = l.n(1)? as usize;
        if addr_sz != 4 && addr_sz != 8 || abbrev_off >= abbrev.len() {
            return None;
        }
        // Código -> etiqueta, si lleva hijos, y cada atributo con su forma.
        type Abreviatura = (u64, bool, Vec<(u64, u64)>);
        let mut al = Lector { b: abbrev, p: abbrev_off };
        let mut mapa: BTreeMap<u64, Abreviatura> = BTreeMap::new();
        while let Some(code) = al.uleb() {
            if code == 0 {
                break;
            }
            let tag = al.uleb()?;
            let hijos = al.n(1)? != 0;
            let mut attrs = vec![];
            loop {
                let a = al.uleb()?;
                let f = al.uleb()?;
                if a == 0 && f == 0 {
                    break;
                }
                attrs.push((a, f));
            }
            mapa.insert(code, (tag, hijos, attrs));
        }
        let mut cu_ficheros: Option<&Vec<u32>> = tablas.get(&0);
        let mut cu_base: u64 = 0;
        // Los nombres están en la declaración de cada función, que puede venir después.
        let mut nombres: BTreeMap<u64, Rc<str>> = BTreeMap::new();
        let mut origenes: Vec<(usize, u64)> = vec![];
        let mut nivel = 0u32;
        while l.p < b.len() {
            let aqui = l.p as u64 + 4;
            let code = l.uleb()?;
            if code == 0 {
                nivel = nivel.saturating_sub(1);
                continue;
            }
            let (tag, hijos, attrs) = mapa.get(&code)?;
            let suyo = nivel;
            nivel += u32::from(*hijos);
            let mut origen = aqui;
            let mut low_pc: Option<u64> = None;
            let mut high_pc: Option<(u64, bool)> = None;
            let mut call_file: Option<u64> = None;
            let mut call_line: Option<u64> = None;
            let mut stmt_list: Option<u64> = None;
            let mut varios: Option<u64> = None;
            for &(attr, form) in attrs {
                let antes = l.p;
                let val = leer_form(&mut l, form, addr_sz)?;
                match attr {
                    3 if *tag == 0x2e => {
                        // DW_AT_name, aquí mismo o en la tabla de textos
                        let mut n = if form == 8 { Lector { b, p: antes } } else { Lector { b: cadenas, p: val.map_or(usize::MAX, |v| v as usize) } };
                        nombres.extend(n.cadena().map(|n| (aqui, n.into())));
                    }
                    0x31 => origen = val.unwrap_or(aqui), // DW_AT_abstract_origin
                    0x10 => stmt_list = val, // DW_AT_stmt_list
                    0x11 => low_pc = val,    // DW_AT_low_pc
                    0x12 => {
                        // DW_AT_high_pc: dirección absoluta con DW_FORM_addr (1), desplazamiento si es constante.
                        high_pc = val.map(|v| (v, form != 1));
                    }
                    0x55 => varios = val, // DW_AT_ranges
                    0x58 => call_file = val, // DW_AT_call_file
                    0x59 => call_line = val, // DW_AT_call_line
                    _ => {}
                }
            }
            if *tag == 0x11 {
                // DW_TAG_compile_unit
                if let Some(off) = stmt_list {
                    cu_ficheros = tablas.get(&off).or(cu_ficheros);
                }
                if let Some(base) = low_pc {
                    cu_base = base;
                }
            } else if *tag == 0x1d || *tag == 0x2e {
                // DW_TAG_inlined_subroutine y DW_TAG_subprogram
                let llamada = call_file.and_then(|f| cu_ficheros?.get(f as usize).copied()).zip(call_line.filter(|l| *l > 0)).map(|(f, l)| (f, l as u32));
                let mut pon = |de: u64, a: u64| {
                    origenes.push((self.copias.len(), origen));
                    self.copias.push(Copia { de, a, nivel: suyo, nombre: None, llamada });
                };
                if let (Some(lo), Some((hi, rel))) = (low_pc, high_pc) {
                    pon(lo, if rel { lo.saturating_add(hi) } else { hi });
                }
                // La copia puede estar repartida: parejas desde la base de la unidad, hasta una vacía.
                let mut r = Lector { b: rangos, p: varios.map_or(rangos.len(), |v| v as usize) };
                let mut base = cu_base;
                while let Some((a, z)) = r.n(8).zip(r.n(8)).filter(|x| *x != (0, 0)) {
                    if a == u64::MAX {
                        base = z;
                    } else if z > a {
                        pon(base.wrapping_add(a), base.wrapping_add(z));
                    }
                }
            }
        }
        for (i, origen) in origenes {
            self.copias[i].nombre = nombres.get(&origen).cloned();
        }
        Some(())
    }

    /// De quién es esa dirección: la función que tiene el símbolo, la copiada dentro de ella y así hasta la última.
    pub fn copias(&self, dir: u64) -> Vec<&Copia> {
        let mut v: Vec<_> = self.copias.iter().take_while(|c| c.de <= dir).filter(|c| dir < c.a).collect();
        v.sort_by_key(|c| c.nivel);
        v
    }

    /// Desde dónde se la llama, si se sabe.
    pub fn llamada(&self, c: &Copia) -> Option<Sitio> {
        let (fichero, linea) = c.llamada?;
        Some(Sitio { fichero: self.ficheros.get(fichero as usize)?.clone(), linea })
    }

    /// Si esa línea está escrita en la función de ese nombre, y no es solo desde donde se la llama. Sin nombre no se sabe, y se da por buena.
    pub fn con_nombre(&self, s: &Sitio, nombre: Option<&str>) -> bool {
        nombre.is_none_or(|n| self.funcion(s).is_some_and(|f| f == n || f == funcion_de(n)))
    }

    /// Si `dir` está dentro de una función copiada en línea, el sitio de llamada en DWARF.
    pub fn inline_sitio(&self, dir: u64) -> Option<Sitio> {
        self.copias(dir).iter().rev().find_map(|c| self.llamada(c))
    }

    /// Líneas de `funcion` que contienen comprobaciones potenciales (para explicar trampas compartidas).
    pub fn comprobaciones(&self, funcion: &str) -> Vec<(String, u32, String)> {
        let mut out = vec![];
        for (fichero, lineas) in &self.fuentes {
            let mut dentro = false;
            for (i, l) in lineas.iter().enumerate() {
                let t = l.trim();
                if !l.starts_with([' ', '\t', ';']) {
                    let mut p = l.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|s| !s.is_empty());
                    if let Some(clave) = p.next()
                        && matches!(clave, "fn" | "pipeline" | "tensor" | "specialize")
                    {
                        dentro = p.next() == Some(funcion);
                        continue;
                    }
                }
                if dentro && !t.starts_with(';') && (t.contains('[') || t.contains(".div") || t.contains(".rem") || t.contains("assert") || t.contains("trap") || t.contains("slice")) {
                    out.push((fichero.clone(), (i + 1) as u32, t.to_string()));
                    if out.len() >= 8 {
                        return out;
                    }
                }
            }
        }
        out
    }

    /// El símbolo que contiene la dirección, y dónde empieza.
    pub fn simbolo(&self, dir: u64) -> Option<(&str, u64)> {
        let i = self.simbolos.partition_point(|s| s.0 <= dir);
        self.simbolos.get(i.checked_sub(1)?).filter(|s| !s.1.is_empty()).map(|s| (s.1.as_str(), s.0))
    }

    pub fn sitio(&self, dir: u64) -> Option<Sitio> {
        let i = self.lineas.partition_point(|l| l.0 <= dir);
        // Hay instrucciones sin línea, que pone el compilador entre medias: valen por la anterior de
        // su misma función.
        let inicio = self.simbolo(dir).map_or(dir, |s| s.1);
        // Lo de una pieza del compilador, que no tiene líneas, es de donde se la llama.
        if i > 0 && self.lineas[i - 1].0 >= inicio && self.lineas[i - 1].2 == 0 && let Some(s) = self.inline_sitio(dir) {
            return Some(s);
        }
        let &(_, fichero, linea) = self.lineas[..i].iter().rev().take_while(|l| l.0 >= inicio).find(|l| l.2 != 0)?;
        Some(Sitio { fichero: self.ficheros.get(fichero as usize)?.clone(), linea })
    }

    /// La instrucción que para el programa cuando la comparten comprobaciones de varias líneas: no se sabe cuál fue.
    pub fn sin_linea(&self, dir: u64) -> bool {
        let i = self.lineas.partition_point(|l| l.0 <= dir);
        i > 0 && self.lineas[i - 1].2 == 0
    }

    /// El texto de una línea, del momento en que se compiló.
    pub fn texto(&self, s: &Sitio) -> Option<&str> {
        self.fuentes.get(&s.fichero)?.get(s.linea as usize - 1).map(|l| l.as_str())
    }

    /// Los bloques entre llaves de la función que contienen esa línea, de fuera a dentro: primera y última línea, y la primera escrita.
    pub fn bloques(&self, s: &Sitio) -> Vec<(u32, u32, &str)> {
        let Some(lineas) = self.fuentes.get(&s.fichero).filter(|l| (1..=l.len()).contains(&(s.linea as usize))) else { return vec![] };
        let aqui = s.linea as usize - 1;
        let Some(cabeza) = (0..=aqui).rev().find(|&i| lineas[i].starts_with(char::is_alphabetic)) else { return vec![] };
        let (mut abiertos, mut salen): (Vec<usize>, Vec<(u32, u32, &str)>) = (vec![], vec![]);
        for (i, l) in lineas.iter().enumerate().skip(cabeza) {
            if i > cabeza && l.starts_with(char::is_alphabetic) {
                break;
            }
            for c in l.split(';').next().unwrap_or("").chars() {
                match c {
                    '{' => abiertos.push(i),
                    '}' => {
                        let Some(de) = abiertos.pop() else { continue };
                        // La primera llave es la de la función, y una que se cierra en su línea no es un bloque.
                        if !abiertos.is_empty() && de < i && (de..=i).contains(&aqui) {
                            salen.push((de as u32 + 1, i as u32 + 1, lineas[de].trim()));
                        }
                    }
                    _ => {}
                }
            }
        }
        salen.reverse();
        salen
    }

    /// En qué función está escrita una línea. Puede no ser la del símbolo: una función pequeña se
    /// copia dentro de quien la llama.
    pub fn funcion(&self, s: &Sitio) -> Option<&str> {
        let lineas = self.fuentes.get(&s.fichero)?;
        lineas[..(s.linea as usize).min(lineas.len())].iter().rev().find_map(|l| {
            let mut palabras = l.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|p| !p.is_empty());
            let clave = palabras.next().filter(|_| !l.starts_with([' ', '\t', ';']))?;
            match clave {
                "fn" | "pipeline" | "tensor" | "specialize" | "layout" | "reduce_state" | "quantities" => palabras.next(),
                _ => None,
            }
        })
    }
}

/// `f.k13`, `f.w71` y `osir.stream.worker.f.138` son trozos de la función `f`.
/// Los símbolos de Rust (`_R...`, `_ZN...E`) y C++ (`_Z...`) se traducen a un nombre legible.
pub fn funcion_de(simbolo: &str) -> &str {
    if let Some(r) = simbolo.strip_prefix("osir.stream.") {
        return r.split('.').nth(1).unwrap_or(simbolo);
    }
    if simbolo == "osir_main" {
        return "main";
    }
    if simbolo.starts_with("osir.") || simbolo.starts_with('.') {
        return simbolo;
    }
    simbolo.split('.').next().unwrap_or(simbolo)
}

/// Versión legible de un símbolo: traduce Rust v0 (`_R…`), Rust clásico (`_ZN…E`) e Itanium C++.
pub fn legible_simbolo(simbolo: &str) -> String {
    if let Some(d) = demangle(simbolo) {
        return d;
    }
    funcion_de(simbolo).to_string()
}

/// Descodifica nombres de Rust v0 (`_R`), Rust clásico (`_ZN...E`) y C++ básico (`_Z`).
pub fn demangle(simbolo: &str) -> Option<String> {
    // Con un guion bajo delante o dos: una función de C puede empezar por R.
    let s = simbolo.strip_prefix("__").or_else(|| simbolo.strip_prefix('_'))?;
    if let Some(rest) = s.strip_prefix('R') {
        return demangle_rust_v0(rest);
    }
    if let Some(rest) = s.strip_prefix("ZN") {
        return demangle_legacy_or_cpp(rest);
    }
    None
}

fn demangle_legacy_or_cpp(mut s: &str) -> Option<String> {
    let mut partes = vec![];
    while !s.is_empty() {
        if let Some(fin) = s.strip_prefix('E') {
            let _ = fin;
            break;
        }
        let n_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
        if n_len == 0 {
            return None;
        }
        let n: usize = s[..n_len].parse().ok()?;
        s = &s[n_len..];
        let seg = s.get(..n)?;
        s = &s[n..];
        partes.push(desescapa_rust(seg));
    }
    if partes.is_empty() {
        return None;
    }
    // Quita la huella de Rust clásico (`h0123456789abcdef`, 17 caracteres).
    if partes.len() > 1
        && let Some(ult) = partes.last()
        && ult.len() == 17
        && ult.starts_with('h')
        && ult[1..].bytes().all(|b| b.is_ascii_hexdigit())
    {
        partes.pop();
    }
    Some(partes.join("::"))
}

fn desescapa_rust(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    let mut r = seg.strip_prefix("_$").map_or(seg, |_| seg);
    if let Some(s) = r.strip_prefix('_') && s.starts_with('$') {
        r = s;
    }
    while !r.is_empty() {
        if let Some(rest) = r.strip_prefix("..") {
            out.push_str("::");
            r = rest;
        } else if let Some(rest) = r.strip_prefix('$')
            && let Some((cod, mas)) = rest.split_once('$')
        {
            match cod {
                "SP" => out.push('@'),
                "BP" => out.push('*'),
                "RF" => out.push('&'),
                "LT" => out.push('<'),
                "GT" => out.push('>'),
                "LP" => out.push('('),
                "RP" => out.push(')'),
                "C" => out.push(','),
                c if c.starts_with('u') => {
                    let hex = &c[1..];
                    if let Ok(cp) = u32::from_str_radix(hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                    }
                }
                _ => {
                    out.push('$');
                    out.push_str(cod);
                    out.push('$');
                }
            }
            r = mas;
        } else {
            let c = r.chars().next().unwrap();
            out.push(c);
            r = &r[c.len_utf8()..];
        }
    }
    out
}

/// Rust v0 (`_R…`), entero: si algo no encaja, el nombre no era de Rust. Los tipos de una función genérica no se enseñan.
fn demangle_rust_v0(s: &str) -> Option<String> {
    // Quita sufijos como `.llvm.12345`.
    let limpio = s.split('.').next().unwrap_or(s);
    let mut p = V0 { b: limpio.as_bytes(), i: 0, pasos: 0, hondo: 0 };
    let r = p.ruta()?;
    // Detrás puede ir la biblioteca que la ha creado.
    if p.i < p.b.len() {
        p.ruta()?;
    }
    (p.i == p.b.len()).then_some(r)
}

struct V0<'a> {
    b: &'a [u8],
    i: usize,
    /// Un nombre puede remitir a trozos suyos: con uno roto, sin fin.
    pasos: usize,
    hondo: usize,
}

impl V0<'_> {
    fn hay(&mut self, c: u8) -> bool {
        let si = self.b.get(self.i) == Some(&c);
        self.i += usize::from(si);
        si
    }

    fn letra(&mut self) -> Option<u8> {
        self.pasos += 1;
        self.i += 1;
        self.b.get(self.i - 1).copied().filter(|_| self.pasos < 20_000)
    }

    fn base62(&mut self) -> Option<usize> {
        if self.hay(b'_') {
            return Some(0);
        }
        let mut v = 0usize;
        loop {
            let d = match self.letra()? {
                b'_' => return v.checked_add(1),
                c @ b'0'..=b'9' => c - b'0',
                c @ b'a'..=b'z' => c - b'a' + 10,
                c @ b'A'..=b'Z' => c - b'A' + 36,
                _ => return None,
            };
            v = v.checked_mul(62)?.checked_add(d as usize)?;
        }
    }

    /// Lo que va tras una letra, si está.
    fn tras(&mut self, c: u8) -> Option<()> {
        if self.hay(c) {
            self.base62()?;
        }
        Some(())
    }

    /// Lee en otro sitio, al que remite una `B` ya leída.
    fn atras<T>(&mut self, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let aqui = self.i - 1;
        let a = self.base62().filter(|a| *a < aqui)?;
        let vuelve = std::mem::replace(&mut self.i, a);
        let r = f(self);
        self.i = vuelve;
        r
    }

    fn nombre(&mut self) -> Option<String> {
        self.tras(b's')?;
        let raro = self.hay(b'u');
        let de = self.i;
        while self.b.get(self.i).is_some_and(u8::is_ascii_digit) && (self.i == de || self.b[de] != b'0') {
            self.i += 1;
        }
        let largo: usize = std::str::from_utf8(&self.b[de..self.i]).ok()?.parse().ok()?;
        self.hay(b'_');
        let t = std::str::from_utf8(self.b.get(self.i..self.i.checked_add(largo)?)?).ok()?;
        self.i += largo;
        Some(if raro { format!("u:{t}") } else { t.to_string() })
    }

    fn dentro(&mut self, f: fn(&mut Self) -> Option<String>) -> Option<String> {
        self.hondo += 1;
        let r = if self.hondo < 60 { f(self) } else { None };
        self.hondo -= 1;
        r
    }

    fn ruta(&mut self) -> Option<String> {
        self.dentro(Self::una_ruta)
    }

    fn tipo(&mut self) -> Option<String> {
        self.dentro(Self::un_tipo)
    }

    fn una_ruta(&mut self) -> Option<String> {
        match self.letra()? {
            b'C' => self.nombre(),
            // `impl Tipo`: basta con el tipo.
            b'M' => {
                self.tras(b's')?;
                self.ruta()?;
                self.tipo()
            }
            c @ (b'X' | b'Y') => {
                if c == b'X' {
                    self.tras(b's')?;
                    self.ruta()?;
                }
                let t = self.tipo()?;
                Some(format!("<{t} as {}>", self.ruta()?))
            }
            b'N' => {
                let clase = self.letra()?;
                let (padre, n) = (self.ruta()?, self.nombre()?);
                Some(match clase {
                    b'C' => format!("{padre}::{{closure}}"),
                    b'S' => format!("{padre}::{{shim}}"),
                    _ if n.is_empty() => padre,
                    _ => format!("{padre}::{n}"),
                })
            }
            b'I' => {
                let r = self.ruta()?;
                while !self.hay(b'E') {
                    match self.b.get(self.i)? {
                        b'L' => self.tras(b'L')?,
                        b'K' => {
                            self.i += 1;
                            self.constante()?;
                        }
                        _ => {
                            self.tipo()?;
                        }
                    }
                }
                Some(r)
            }
            b'B' => self.atras(Self::ruta),
            _ => None,
        }
    }

    fn constante(&mut self) -> Option<()> {
        match self.letra()? {
            b'B' => self.atras(Self::constante),
            b'p' => Some(()),
            b'a'..=b'z' => {
                self.hay(b'n');
                while !self.hay(b'_') {
                    self.letra().filter(u8::is_ascii_hexdigit)?;
                }
                Some(())
            }
            _ => None,
        }
    }

    /// Los de una lista acabada en `E`.
    fn tipos(&mut self) -> Option<String> {
        let mut v = vec![];
        while !self.hay(b'E') {
            v.push(self.tipo()?);
        }
        Some(v.join(", "))
    }

    fn un_tipo(&mut self) -> Option<String> {
        let sencillo = |t: &str| Some(t.to_string());
        match self.letra()? {
            b'C' | b'M' | b'X' | b'Y' | b'N' | b'I' => {
                self.i -= 1;
                self.ruta()
            }
            b'B' => self.atras(Self::tipo),
            c @ (b'R' | b'Q') => {
                self.tras(b'L')?;
                Some(format!("&{}{}", if c == b'Q' { "mut " } else { "" }, self.tipo()?))
            }
            b'P' => Some(format!("*const {}", self.tipo()?)),
            b'O' => Some(format!("*mut {}", self.tipo()?)),
            b'S' => Some(format!("[{}]", self.tipo()?)),
            b'A' => {
                let t = self.tipo()?;
                self.constante()?;
                Some(format!("[{t}; _]"))
            }
            b'T' => Some(format!("({})", self.tipos()?)),
            b'F' => {
                self.tras(b'G')?;
                self.hay(b'U');
                if self.hay(b'K') && !self.hay(b'C') {
                    self.nombre()?;
                }
                let args = self.tipos()?;
                let r = self.tipo()?;
                Some(if r == "()" { format!("fn({args})") } else { format!("fn({args}) -> {r}") })
            }
            b'D' => {
                self.tras(b'G')?;
                let mut v = vec![];
                while !self.hay(b'E') {
                    v.push(self.ruta()?);
                    while self.hay(b'p') {
                        self.nombre()?;
                        self.tipo()?;
                    }
                }
                self.tras(b'L')?;
                Some(format!("dyn {}", v.join(" + ")))
            }
            b'a' => sencillo("i8"),
            b'b' => sencillo("bool"),
            b'c' => sencillo("char"),
            b'd' => sencillo("f64"),
            b'e' => sencillo("str"),
            b'f' => sencillo("f32"),
            b'h' => sencillo("u8"),
            b'i' => sencillo("isize"),
            b'j' => sencillo("usize"),
            b'l' => sencillo("i32"),
            b'm' => sencillo("u32"),
            b'n' => sencillo("i128"),
            b'o' => sencillo("u128"),
            b's' => sencillo("i16"),
            b't' => sencillo("u16"),
            b'u' => sencillo("()"),
            b'v' => sencillo("..."),
            b'x' => sencillo("i64"),
            b'y' => sencillo("u64"),
            b'z' => sencillo("!"),
            b'p' => sencillo("_"),
            _ => None,
        }
    }
}

fn leer_form(l: &mut Lector<'_>, form: u64, addr_sz: usize) -> Option<Option<u64>> {
    match form {
        0x01 => Ok_some(l.n(addr_sz)?),       // DW_FORM_addr
        0x03 => { let n = l.n(2)? as usize; l.p = l.p.checked_add(n)?; Some(None) } // block2
        0x04 => { let n = l.n(4)? as usize; l.p = l.p.checked_add(n)?; Some(None) } // block4
        0x05 | 0x12 => Ok_some(l.n(2)?),      // data2, ref2
        0x06 | 0x13 | 0x17 | 0x0e => Ok_some(l.n(4)?), // data4, ref4, sec_offset, strp
        0x07 | 0x14 | 0x20 => Ok_some(l.n(8)?), // data8, ref8, ref_sig8
        0x08 => { l.cadena()?; Some(None) }   // string
        0x09 | 0x18 => { let n = l.uleb()? as usize; l.p = l.p.checked_add(n)?; Some(None) } // block, exprloc
        0x0a => { let n = l.n(1)? as usize; l.p = l.p.checked_add(n)?; Some(None) } // block1
        0x0b | 0x0c | 0x11 => Ok_some(l.n(1)?), // data1, flag, ref1
        0x0d => Some(Some(l.sleb()? as u64)), // sdata
        0x0f | 0x15 => Ok_some(l.uleb()?),    // udata, ref_udata
        0x10 => Ok_some(l.n(addr_sz)?),       // ref_addr (approx)
        0x16 => { let f = l.uleb()?; leer_form(l, f, addr_sz) } // indirect
        0x19 => Some(Some(1)),                // flag_present (0 bytes)
        _ => None,
    }
}

#[allow(non_snake_case)]
fn Ok_some(v: u64) -> Option<Option<u64>> {
    Some(Some(v))
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn los_trozos_son_de_su_funcion() {
        assert_eq!(funcion_de("dense_relu.w13"), "dense_relu");
        assert_eq!(funcion_de("osir.stream.worker.cli_compress.138"), "cli_compress");
        assert_eq!(funcion_de("osir.prefix.v64"), "osir.prefix.v64");
        assert_eq!(funcion_de("osir_worker_main"), "osir_worker_main");
        assert_eq!(demangle("_ZN9osir_plan11plan_module17h0123456789abcdefE").as_deref(), Some("osir_plan::plan_module"));
        assert_eq!(demangle("_RNvCs4abc_9osir_plan11plan_module").as_deref(), Some("osir_plan::plan_module"));
        assert_eq!(legible_simbolo("_ZN4core3fmt5write17h1234567890abcdefE"), "core::fmt::write");
        // Con tipos, constantes, referencias a sí mismo y la biblioteca que la crea.
        assert_eq!(demangle("_RNvMs_NtCs4abc_5alloc3vecINtB4_3VechE4push").as_deref(), Some("alloc::vec::Vec::push"));
        assert_eq!(demangle("_RINvNtCs4abc_4core3ptr13drop_in_placeTAhj10_FEuEECs1_4main").as_deref(), Some("core::ptr::drop_in_place"));
        assert_eq!(demangle("_RNCNvCs4abc_4main4main0B3_").as_deref(), Some("main::main::{closure}"));
        assert_eq!(demangle("_RNvXs_Cs4abc_4mainNtB4_1ANtNtCs2_4core3fmt7Display3fmt").as_deref(), Some("<main::A as core::fmt::Display>::fmt"));
        // De C, y uno de Rust a medias.
        for c in ["RC4_set_key", "_RC4_set_key", "Rewind", "RNvCs4abc_9osir_plan11plan_module", "_RNvCs4abc_9osir_plan11plan_modu", "_RNvB_1a"] {
            assert_eq!(demangle(c), None, "{c}");
        }
    }

    /// Una unidad con una copia repartida en dos trozos y otra seguida.
    #[test]
    fn una_copia_en_linea_puede_estar_repartida() {
        // Abreviaturas: la unidad (stmt_list, low_pc) y dos copias, con `ranges` y con `low_pc` y `high_pc`; las dos, con fichero y línea.
        let abbrev = [1, 0x11, 1, 0x10, 0x17, 0x11, 1, 0, 0, 2, 0x1d, 0, 0x55, 0x17, 0x58, 0x0b, 0x59, 0x0b, 0, 0, 3, 0x1d, 0, 0x11, 1, 0x12, 6, 0x58, 0x0b, 0x59, 0x0b, 0, 0, 0];
        let mut u = [4u16.to_le_bytes().as_slice(), &0u32.to_le_bytes(), &[8]].concat();
        u.extend([&[1][..], &0u32.to_le_bytes(), &0x1000u64.to_le_bytes()].concat());
        u.extend([&[2][..], &16u32.to_le_bytes(), &[1, 42]].concat());
        u.extend([&[3][..], &0x9000u64.to_le_bytes(), &0x10u32.to_le_bytes(), &[1, 7], &[0]].concat());
        let info = [&(u.len() as u32).to_le_bytes()[..], &u].concat();
        let rangos: Vec<u8> = [[1u64, 2], [0x10, 0x20], [u64::MAX, 0x5000], [0, 8], [0, 0], [0x40, 0x50]].concat().iter().flat_map(|x| x.to_le_bytes()).collect();
        let partes = Partes { simbolos: vec![], lineas: &[], info: &info, abbrev: &abbrev, rangos: &rangos, cadenas: &[], trozos: vec![], uuid: [0; 16] };
        let mut b = Binario { ficheros: vec!["a.osir".into()], ..Binario::default() };
        b.leer_inlines(&partes, &BTreeMap::from([(0, vec![0, 0])]));
        let linea = |d: u64| b.inline_sitio(d).map(|s| s.linea);
        assert_eq!([0x1010, 0x101f, 0x5000, 0x5007, 0x9000, 0x900f].map(linea), [Some(42), Some(42), Some(42), Some(42), Some(7), Some(7)]);
        assert_eq!([0x100f, 0x1020, 0x5008, 0x1040, 0x8fff, 0x9010].map(linea), [None; 6]);
    }

    #[test]
    fn un_fichero_roto_no_rompe_el_lector() {
        let mut b = vec![0xcf, 0xfa, 0xed, 0xfe];
        b.resize(200, 0xff);
        assert!(macho(&b).is_none());
        let mut e = b"\x7fELF".to_vec();
        e.resize(200, 0xff);
        assert!(elf(&e).is_none());
        let mut s = Binario::default();
        s.leer_lineas(&b);
        s.leer_lineas(&[9, 0, 0, 0, 4, 0, 1, 0, 0, 0, 1, 1, 1]);
        assert!(!s.con_lineas());
        // Al azar, y con una cabecera buena para que llegue al programa de líneas.
        let mut x = 88172645463325252u64;
        let mut azar = |n: usize| {
            let mut v = vec![0u8; n];
            for b in &mut v {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = x as u8;
            }
            v
        };
        for i in 0..20_000 {
            let resto = azar(4 + i % 120);
            let mut b = vec![0; 4];
            b.extend([4, 0, 19, 0, 0, 0, 1, 1, 1, 0xfb, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0]);
            b.extend(&resto);
            let n = b.len() as u32 - 4;
            b[..4].copy_from_slice(&n.to_le_bytes());
            let mut s = Binario::default();
            s.leer_lineas(&b);
            for d in resto.windows(8) {
                s.sitio(u64_en(d, 0).unwrap());
            }
            for (magia, lee) in [(&b"\xcf\xfa\xed\xfe"[..], macho as fn(&[u8]) -> Option<Partes<'_>>), (&b"\x7fELF"[..], elf)] {
                let mut b = magia.to_vec();
                b.extend(resto.iter().map(|c| c >> (i % 8)));
                b.extend([0; 64]);
                let _ = lee(&b);
            }
        }
    }
}
