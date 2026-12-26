//! GPU NVIDIA con `--target=auto` en Linux: qué GPU hay y cómo se compila a PTX.
//!
//! Los kernels de los bucles se escriben en CUDA C (`osir_llvm::cuda`) y se compilan
//! aquí, en la máquina de destino, con el `clang` que ya usa `osirc` y para la
//! *compute capability* de la GPU que haya. Después el driver (`libcuda`), también aquí,
//! lo pasa a código máquina de esa GPU, y el programa lleva los dos: así ningún kernel se
//! compila al usarlo. En otra GPU, o si aquí no hay, el driver compila el PTX la primera
//! vez. No hace falta el toolkit de CUDA ni NVRTC.
//!
//! La GPU se lee de `nvidia-smi`, que viene con el driver. `OSIR_CUDA_ARCH=sm_XX` la
//! fija a mano (`none` la desactiva).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

/// Arquitecturas `sm_XX` que se prueban de la de la GPU hacia abajo, por si el `clang`
/// de la máquina no conoce la más nueva: el driver compila un PTX más antiguo para la
/// GPU que haya (sin las instrucciones nuevas).
const ARCHS: &[u32] = &[120, 100, 90, 89, 87, 86, 80, 75, 72, 70, 62, 61, 60, 53, 52, 50];

/// `sm_XX` de la GPU, o `None` si no hay GPU NVIDIA.
fn detect() -> Option<u32> {
    if let Ok(v) = std::env::var("OSIR_CUDA_ARCH") {
        return v.trim().strip_prefix("sm_").and_then(|n| n.trim_end_matches(['a', 'f']).parse().ok());
    }
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    // Varias GPUs: la primera (el runtime usa el dispositivo 0).
    let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
    let (major, minor) = line.split_once('.')?;
    Some(major.parse::<u32>().ok()? * 10 + minor.parse::<u32>().ok()?)
}

/// Qué GPU es y con qué controlador, para saber si un perfil de `tune-gpu` es de esta máquina.
pub fn identity() -> Option<String> {
    if let Ok(v) = std::env::var("OSIR_CUDA_ARCH") {
        return detect().map(|_| format!("OSIR_CUDA_ARCH={}", v.trim()));
    }
    let out = Command::new("nvidia-smi").args(["--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"]).stderr(Stdio::null()).output().ok()?;
    let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
    (out.status.success() && !line.is_empty()).then_some(line)
}

/// La arquitectura con la que compila este `clang`: la de la GPU o la mayor anterior.
fn arch() -> Option<u32> {
    static ARCH: OnceLock<Option<u32>> = OnceLock::new();
    *ARCH.get_or_init(|| {
        let gpu = detect()?;
        let probe = "extern \"C\" __attribute__((global)) void k() {}";
        ARCHS.iter().copied().filter(|&a| a <= gpu).find(|&a| clang_ptx(probe, a).is_some())
    })
}

/// Versión de PTX que se pide a clang: la primera con `shfl.sync` (6.3, CUDA 10), o la
/// mínima de la arquitectura si es posterior. Sin toolkit de CUDA, clang no supone
/// ninguna y rechaza los `__nvvm_shfl_sync_*`. Cuanto más baja, más drivers la aceptan.
fn ptx_version(arch: u32) -> u32 {
    match arch {
        ..=75 => 63,
        80 => 70,
        86 => 71,
        87 => 74,
        89 | 90 => 78,
        100 => 86,
        _ => 87,
    }
}

/// El PTX de un CUDA C, para leerlo: para la GPU de aquí o, si no hay, para una RTX 40 o una L4.
pub fn a_ptx(src: &str) -> Result<String, String> {
    let a = arch().unwrap_or(89);
    clang(src, a)?.map_err(|e| {
        if e.contains("nvptx64") || e.contains("unable to create target") || e.contains("unsupported CUDA") {
            format!("el clang de esta máquina no genera PTX; hace falta uno con NVPTX, como el de LLVM. Con «tipo» cuda se ve el CUDA C del que sale.\n{e}")
        } else {
            format!("clang no compila el núcleo para sm_{a}:\n{e}")
        }
    })
}

fn clang_ptx(src: &str, arch: u32) -> Option<String> {
    match clang(src, arch).ok()? {
        Ok(ptx) => Some(ptx),
        Err(e) => {
            if std::env::var_os("OSIR_TRACE_DEVICES").is_some() {
                eprintln!("osir: clang no compila el kernel CUDA para sm_{arch}:\n{e}");
            }
            None
        }
    }
}

/// El PTX, o lo que dice `clang` si no puede.
fn clang(src: &str, arch: u32) -> Result<Result<String, String>, String> {
    let mal = |e: std::io::Error| format!("no se puede ejecutar clang: {e}");
    let mut child = Command::new("clang")
        .args(["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-std=c++17", "-O3"])
        // Sin contraer `a*b+c` en `fma` (como `--fmad=false`): lo exige `ieee754`.
        .arg("-ffp-contract=off")
        .arg(format!("--cuda-gpu-arch=sm_{arch}"))
        .args(["-Xclang", "-target-feature", "-Xclang"])
        .arg(format!("+ptx{}", ptx_version(arch)))
        .args(["-S", "-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(mal)?;
    // Si no le gusta lo que se le pide, cierra antes de leerlo todo: lo cuenta en su salida.
    let _ = child.stdin.take().expect("va por una tubería").write_all(src.as_bytes());
    let out = child.wait_with_output().map_err(mal)?;
    let texto = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
    Ok(if out.status.success() { Ok(texto(out.stdout)) } else { Err(texto(out.stderr)) })
}

/// El [`osir_llvm::cuda::PtxCompiler`] que instala `osirc`. Con
/// `OSIR_CUDA_EMBED_SOURCE=1` añade al PTX el CUDA C en comentarios `//@ ` (para el
/// driver simulado de las pruebas, que lo ejecuta en la CPU).
fn compile(src: &str) -> Option<String> {
    let mut ptx = clang_ptx(src, arch()?)?;
    // La primera línea de comentario del CUDA C ("... in `función`") va también al PTX: el
    // runtime saca de ahí el nombre para las trazas (OSIR_TRACE_LOTE, OSIR_LOTE_TIEMPOS). Solo ASCII: el compilador del driver da
    // «Unexpected non-ASCII character» con una tilde en un comentario, y no siempre, sino según dónde caiga en el texto.
    if let Some(first) = src.lines().find(|l| l.trim_start().starts_with("//") && l.contains("in `")) {
        ptx.extend(first.trim_start().chars().filter(char::is_ascii));
        ptx.push('\n');
    }
    if std::env::var("OSIR_CUDA_EMBED_SOURCE").is_ok_and(|v| v == "1") {
        for line in src.lines() {
            ptx.push_str("//@ ");
            ptx.push_str(line);
            ptx.push('\n');
        }
    }
    Some(ptx)
}

type Opciones = (c_uint, *mut c_int, *mut *mut c_void);

/// Lo que hace falta del driver para pasar un PTX a código máquina.
struct Driver {
    ctx: *mut c_void,
    set_ctx: unsafe extern "C" fn(*mut c_void) -> c_int,
    create: unsafe extern "C" fn(c_uint, *mut c_int, *mut *mut c_void, *mut *mut c_void) -> c_int,
    #[allow(clippy::type_complexity)]
    add: unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize, *const c_char, c_uint, *mut c_int, *mut *mut c_void) -> c_int,
    complete: unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
}

// SAFETY: el contexto vale desde cualquier hilo que lo ponga antes con `set_ctx`, y se usa de uno en uno, tras un `Mutex`.
unsafe impl Send for Driver {}

const NINGUNA: Opciones = (0, std::ptr::null_mut(), std::ptr::null_mut());

/// La función `nombre` de la biblioteca, con la firma de quien la pide, que es la de cuda.h.
unsafe fn busca<F: Copy>(lib: *mut c_void, nombre: &CStr) -> Option<F> {
    // SAFETY: `F` es siempre un puntero a función, del tamaño del que da `dlsym`.
    unsafe {
        let p = libc::dlsym(lib, nombre.as_ptr());
        (!p.is_null() && size_of::<F>() == size_of_val(&p)).then(|| std::mem::transmute_copy(&p))
    }
}

/// El driver, con un contexto en la primera GPU. `None` si no está, no tiene estas funciones o la GPU no es la de destino.
fn driver() -> Option<Driver> {
    let otro = std::env::var("OSIR_CUDA_DRIVER").ok().filter(|v| !v.is_empty());
    // Con la arquitectura puesta a mano, la GPU de aquí puede ser otra.
    if otro.is_none() && std::env::var_os("OSIR_CUDA_ARCH").is_some() {
        return None;
    }
    let ruta = CString::new(otro.as_deref().unwrap_or("libcuda.so.1")).ok()?;
    // SAFETY: las firmas son las de cuda.h, y los punteros, de variables nuestras. La biblioteca no se cierra.
    unsafe {
        let lib = libc::dlopen(ruta.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if lib.is_null() {
            return None;
        }
        let init: unsafe extern "C" fn(c_uint) -> c_int = busca(lib, c"cuInit")?;
        let device: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = busca(lib, c"cuDeviceGet")?;
        let retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int = busca(lib, c"cuDevicePrimaryCtxRetain")?;
        let mut d = Driver {
            ctx: std::ptr::null_mut(),
            set_ctx: busca(lib, c"cuCtxSetCurrent")?,
            create: busca(lib, c"cuLinkCreate_v2")?,
            add: busca(lib, c"cuLinkAddData_v2")?,
            complete: busca(lib, c"cuLinkComplete")?,
            destroy: busca(lib, c"cuLinkDestroy")?,
        };
        let mut dev = 0;
        (init(0) == 0 && device(&mut dev, 0) == 0 && retain(&mut d.ctx, dev) == 0).then_some(d)
    }
}

/// El [`osir_llvm::cuda::MachineCompiler`] que instala `osirc`: el mismo compilador que usaría el driver al cargar el PTX.
fn machine(ptx: &str) -> Option<Vec<u8>> {
    static DRIVER: OnceLock<Mutex<Option<Driver>>> = OnceLock::new();
    let guarda = DRIVER.get_or_init(|| Mutex::new(driver())).lock().unwrap_or_else(|e| e.into_inner());
    let d = guarda.as_ref()?;
    let texto = CString::new(ptx).ok()?;
    const PTX: c_int = 1; // CU_JIT_INPUT_PTX
    // SAFETY: el PTX acaba en cero y dura toda la llamada; el código es del driver hasta `destroy`, y se copia antes.
    unsafe {
        let mut estado = std::ptr::null_mut();
        let (n, o, v) = NINGUNA;
        if (d.set_ctx)(d.ctx) != 0 || (d.create)(n, o, v, &mut estado) != 0 {
            return None;
        }
        let (mut codigo, mut bytes) = (std::ptr::null_mut(), 0usize);
        let bien = (d.add)(estado, PTX, texto.as_ptr().cast(), texto.as_bytes_with_nul().len(), c"osir".as_ptr(), n, o, v) == 0
            && (d.complete)(estado, &mut codigo, &mut bytes) == 0
            && !codigo.is_null()
            && bytes > 0;
        let sale = bien.then(|| std::slice::from_raw_parts(codigo.cast::<u8>(), bytes).to_vec());
        (d.destroy)(estado);
        if sale.is_none() {
            let nombre = ptx.rsplit_once("in `").and_then(|(_, t)| t.split('`').next()).unwrap_or("?");
            eprintln!("osir: el driver no da el código máquina del kernel de `{nombre}`; lo compilará al usarlo, si puede");
        }
        sale
    }
}

/// Instala el compilador a PTX si es Linux y hay una GPU que este `clang` sabe atender. Con `programa`, también el de código máquina.
pub fn install(programa: bool) {
    if cfg!(target_os = "linux") && arch().is_some() {
        osir_llvm::cuda::set_cuda_ptx_compiler(Some(compile));
        osir_llvm::cuda::set_cuda_machine_compiler(programa.then_some(machine));
    }
}
