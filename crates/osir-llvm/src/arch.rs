//! Destino de arquitectura CPU en curso (`CpuArch::Host` por defecto, o `CpuArch::Wasm32`).
//! En modo `Host`, cada predicado coincide exactamente con el `cfg!(target_arch)` del equipo,
//! de modo que la salida de CPU no cambia ni un byte. En modo `Wasm32`, ninguna ruta específica
//! de x86-64 o AArch64 se activa y el emisor baja a LLVM portable para WebAssembly SIMD128.
use osir_plan::CpuArch;
use std::cell::Cell;

thread_local! {
    static ARCH: Cell<CpuArch> = const { Cell::new(CpuArch::Host) };
}

/// Fija el destino de arquitectura CPU en el hilo actual mientras vive.
pub(crate) struct ArchGuard(CpuArch);

impl ArchGuard {
    pub(crate) fn set(arch: CpuArch) -> Self {
        Self(ARCH.with(|a| a.replace(arch)))
    }
}

impl Drop for ArchGuard {
    fn drop(&mut self) {
        ARCH.with(|a| a.set(self.0));
    }
}

#[inline]
pub(crate) fn current() -> CpuArch {
    ARCH.with(Cell::get)
}

#[inline]
pub(crate) fn is_wasm32() -> bool {
    current() == CpuArch::Wasm32
}

#[inline]
pub(crate) fn is_x86_64() -> bool {
    !is_wasm32() && cfg!(target_arch = "x86_64")
}

#[inline]
pub(crate) fn is_aarch64() -> bool {
    !is_wasm32() && cfg!(target_arch = "aarch64")
}

#[inline]
pub(crate) fn is_apple_arm() -> bool {
    !is_wasm32() && cfg!(all(target_arch = "aarch64", target_vendor = "apple"))
}

#[inline]
pub(crate) fn is_neon() -> bool {
    !is_wasm32() && cfg!(all(target_arch = "aarch64", target_feature = "neon"))
}

#[inline]
pub(crate) fn is_x86_linux() -> bool {
    !is_wasm32() && cfg!(all(target_arch = "x86_64", target_os = "linux"))
}

#[inline]
pub(crate) fn is_aarch64_le() -> bool {
    !is_wasm32() && cfg!(all(target_arch = "aarch64", target_endian = "little"))
}
