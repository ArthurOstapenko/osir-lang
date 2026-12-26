//! Donde lo compilado siempre se enlaza y se abre con `dlopen`.
use std::ffi::c_void;
use std::path::Path;

pub enum Objeto {}

impl Objeto {
    pub fn carga(_: &[u8]) -> Option<Objeto> {
        None
    }

    pub fn simbolo(&self, _: &str) -> Option<*const c_void> {
        match *self {}
    }
}

pub fn es(_: &[u8]) -> bool {
    false
}

pub fn lee(_: &Path) -> Option<Vec<u8>> {
    None
}
