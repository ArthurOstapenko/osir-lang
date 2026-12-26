//! Medidas de una invocación de osirc. Sin --time-passes no se consulta el reloj.
use std::cell::RefCell;
use std::time::{Duration, Instant};

pub(crate) struct Tiempos {
    inicio: Option<Instant>,
    fases: RefCell<Vec<(&'static str, Duration)>>,
}

impl Tiempos {
    pub fn nuevos(activos: bool) -> Self {
        Self {
            inicio: activos.then(Instant::now),
            fases: RefCell::default(),
        }
    }

    pub fn medir<T>(&self, fase: &'static str, trabajo: impl FnOnce() -> T) -> T {
        if self.inicio.is_none() {
            return trabajo();
        }
        let inicio = Instant::now();
        let resultado = trabajo();
        let duracion = inicio.elapsed();
        // La verificación puede repetirse después de optimizar. Se conserva
        // el orden de primera aparición y se suman las llamadas a cada fase.
        let mut fases = self.fases.borrow_mut();
        if let Some((_, tiempo)) = fases.iter_mut().find(|(nombre, _)| *nombre == fase) {
            *tiempo += duracion;
        } else {
            fases.push((fase, duracion));
        }
        resultado
    }

    fn informar(&self) {
        let Some(inicio) = self.inicio else { return };
        let total = inicio.elapsed();
        let memoria = memoria_maxima_kib();
        eprintln!("{:<32} {:>12}", "Fase", "Tiempo (ms)");
        for (fase, duracion) in self.fases.borrow().iter() {
            eprintln!("{fase:<32} {:>12.6}", duracion.as_secs_f64() * 1000.0);
        }
        eprintln!("{:<32} {:>12.6}", "Total", total.as_secs_f64() * 1000.0);
        match memoria {
            Some(kib) => eprintln!("Memoria máxima: {kib} KiB"),
            None => eprintln!("Memoria máxima: no disponible"),
        }
    }

    // process::exit no ejecuta Drop. También interesa medir compilaciones fallidas.
    pub fn salir(&self, codigo: i32) -> ! {
        self.informar();
        std::process::exit(codigo)
    }
}

impl Drop for Tiempos {
    fn drop(&mut self) {
        self.informar();
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn memoria_maxima_kib() -> Option<u64> {
    let mut uso = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: el puntero apunta a espacio válido para un rusage. Solo se lee
    // el resultado si getrusage inicializó la estructura correctamente.
    let rss = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, uso.as_mut_ptr()) != 0 {
            return None;
        }
        u64::try_from(uso.assume_init().ru_maxrss).ok()?
    };
    #[cfg(target_os = "macos")]
    let rss = rss.div_ceil(1024);
    Some(rss)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn memoria_maxima_kib() -> Option<u64> {
    None
}
