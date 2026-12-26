//! Donde no se sabe pedir memoria ejecutable: se interpreta.
pub struct Memoria {}

impl Memoria {
    pub fn en(&self, _: usize) -> *const u8 {
        std::ptr::null()
    }
}
