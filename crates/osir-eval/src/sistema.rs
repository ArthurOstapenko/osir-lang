//! Lo que `io.poll` y las esperas del intérprete piden al sistema y la biblioteca estándar no
//! ofrece. Las constantes son las mismas en macOS y Linux (las comprueba `runtime/osir_io.c`).

pub const POLLIN: i16 = 1;
pub const POLLOUT: i16 = 4;

/// `struct pollfd`: en `io.poll`, cada entrada de la tabla es una de estas en un `u64`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[cfg(target_os = "macos")]
type Count = u32;
#[cfg(not(target_os = "macos"))]
type Count = std::ffi::c_ulong;

unsafe extern "C" {
    fn poll(fds: *mut PollFd, n: Count, timeout_ms: i32) -> i32;
}

/// `poll(2)`, con el plazo en nanosegundos y hacia arriba; `u64::MAX` espera sin límite.
pub fn poll_fds(fds: &mut [PollFd], wait_ns: u64) -> std::io::Result<usize> {
    let start = std::time::Instant::now();
    loop {
        let gone = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let ms = match wait_ns {
            u64::MAX => -1,
            0 => 0,
            w => w.saturating_sub(gone).div_ceil(1_000_000).min(1_000_000_000) as i32,
        };
        // SAFETY: el puntero y la cuenta son los de un slice vivo, con la forma de `struct pollfd`.
        let k = unsafe { poll(fds.as_mut_ptr(), fds.len() as Count, ms) };
        if k > 0 {
            return Ok(k as usize);
        }
        if k < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
        if wait_ns == 0 || (wait_ns != u64::MAX && start.elapsed().as_nanos() >= u128::from(wait_ns)) {
            return Ok(0);
        }
    }
}

/// Espera a que se pueda leer o escribir en un descriptor sin bloqueo.
pub fn wait_fd(fd: i32, events: i16) {
    let _ = poll_fds(&mut [PollFd { fd, events, revents: 0 }], u64::MAX);
}
