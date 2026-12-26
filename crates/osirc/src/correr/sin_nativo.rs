//! En las plataformas donde `osirc run` no pasa a código nativo.
#![allow(dead_code)]
use super::Llamada;
use osir_run::{Datos, Direccion, Firma, K, Programa};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub struct Fuente {
    pub osir: String,
    pub recetas: String,
    pub unidades: Option<String>,
}

pub struct Vuelta {
    pub us: f64,
    pub rs: Vec<(K, u64)>,
    pub escritos: Vec<Option<Datos>>,
}

pub enum Fallo {
    Trampa,
    NoHay(String),
}

pub fn vigila() -> Option<i32> {
    None
}

const NO_HAY: &str = "no está hecho para esta plataforma";

pub fn guardado(_: &Fuente, _: Option<PathBuf>, _: &[String]) {}

pub struct Biblioteca;

impl Biblioteca {
    pub fn de(_: &Fuente, _: Option<PathBuf>) -> Biblioteca {
        Biblioteca
    }
    pub fn busca(&self, _: &str, _: &Firma) -> Option<Direccion> {
        None
    }
    pub fn funciones(&self) -> Option<HashSet<&str>> {
        None
    }
}

pub fn programa(
    _: Fuente,
    _: Option<PathBuf>,
    _: Result<Programa, String>,
    _: Biblioteca,
    _: &[String],
    _: &str,
) -> String {
    NO_HAY.into()
}

pub struct Nativo {
    pub para: Arc<AtomicBool>,
}

impl Nativo {
    pub fn nuevo(_: Arc<Llamada>, _: Fuente, _: Option<PathBuf>, _: bool) -> Nativo {
        Nativo { para: Default::default() }
    }

    pub fn vuelta(&mut self) -> Result<Vuelta, Fallo> {
        Err(Fallo::NoHay(NO_HAY.into()))
    }
}
