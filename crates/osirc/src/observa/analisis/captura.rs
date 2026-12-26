//! Reutiliza el lector de argumentos de run y los descriptores reales de
//! osir_rt_loop. Nunca pasan los datos ni los enteros de 64 bits por JSON.
use super::*;

pub(super) struct Captura {
    pub dir: tempfile::TempDir,
    pub filas: usize,
    pub bytes: Vec<usize>,
}

pub(super) fn prepara(
    fuente: &Path,
    carpeta: &Path,
    funcion: &str,
    recetas: Option<&str>,
    argumentos: &str,
    codigo: &str,
    tipo: &str,
) -> Result<Captura> {
    let k = parse_gpu_kernel_sig(codigo, tipo)
        .ok_or_else(|| Error::other("firma de núcleo desconocida"))?;
    let marca = if tipo == "cuda" {
        "__global__ void "
    } else {
        "kernel void "
    };
    if codigo.matches(marca).count() != 1
        || k.reduce
        || k.bloques
        || !k.nombre.ends_with("_par_for_0")
    {
        return Err(Error::other(
            "la captura necesita una función con un único núcleo par_for",
        ));
    }
    let dir = tempfile::Builder::new()
        .prefix("osir-ablacion-")
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir()?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.current_dir(carpeta)
        .args(["run", "--native=only"])
        .arg(format!("--function={funcion}"))
        .arg(format!("--args={argumentos}"))
        .env("OSIRC_RUN_CACHE", "0")
        .env("OSIRC_ABLACION", funcion)
        .env("OSIR_GRABA", dir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    if let Some(r) = recetas {
        cmd.arg(format!("--recipes={r}"));
    }
    let out = cmd.arg(fuente).output()?;
    if !out.status.success() {
        return Err(Error::other(format!(
            "falló la llamada de captura: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let texto = fs::read_to_string(dir.path().join("0000.txt")).map_err(|_| {
        Error::other("sin captura: comprueba que el par_for se ejecuta, tiene versión para GPU y cabe en 64 MiB")
    })?;
    let mut lineas = texto.lines();
    let mal = || Error::other("los argumentos grabados no coinciden con la firma del núcleo");
    let filas = lineas
        .next()
        .and_then(|l| l.split_once(' '))
        .filter(|(f, _)| *f == funcion)
        .and_then(|(_, n)| n.parse::<u32>().ok())
        .filter(|n| *n > 0)
        .ok_or_else(mal)? as usize;
    let mut bytes: Vec<usize> = vec![];
    for (i, a) in k.args.iter().enumerate() {
        let dato = dir.path().join(format!("0000.arg{i}"));
        let len = fs::metadata(&dato)?.len() as usize;
        let (kind, size) = match a.kind {
            "slice" if i == 0 && len == filas * a.elem_bytes => (2, a.elem_bytes),
            "slice" if i != 0 && len.is_multiple_of(a.elem_bytes) => (0, a.elem_bytes),
            "count" if fs::read(&dato)? == (filas as u32).to_ne_bytes() => (3, 4),
            "trap" if len == 4 => (5, 4),
            "scalar" if len == a.elem_bytes => (4, len),
            "len"
                if i > 0
                    && k.args[i - 1].kind == "slice"
                    && fs::read(&dato)?
                        == (bytes[i - 1] / k.args[i - 1].elem_bytes).to_ne_bytes() =>
            {
                (4, 8)
            }
            _ => return Err(mal()),
        };
        if lineas.next() != Some(format!("{i} {kind} {size}").as_str()) {
            return Err(mal());
        }
        bytes.push(len);
    }
    if lineas.next().is_some() || dir.path().join("0001.txt").exists() {
        return Err(mal());
    }
    Ok(Captura { dir, filas, bytes })
}

/// Para cada entrada con lecturas directas, mide el efecto de concentrarlas
/// en un elemento. Conserva las guardas. Ni punteros ni índices anidados.
pub(super) fn lecturas(codigo: &str, args: &[KernelArgSpec]) -> Vec<(String, String, String)> {
    let mut variantes = vec![];
    for (n, arg) in args
        .iter()
        .skip(1)
        .filter(|a| a.kind == "slice")
        .enumerate()
    {
        let clave = format!("sl{n}[");
        let mut nuevo = String::new();
        let mut resto = codigo;
        let mut cambios = 0;
        while let Some((antes, despues)) = resto.split_once(&clave) {
            nuevo.push_str(antes);
            nuevo.push_str(&clave);
            resto = despues;
            if antes.ends_with(|c: char| c.is_alphanumeric() || c == '_') {
                continue;
            }
            if let Some((indice, fin)) = despues.split_once(']')
                && !indice.is_empty()
                && indice
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !fin.trim_start().starts_with('=')
            {
                nuevo.push_str("0]");
                resto = fin;
                cambios += 1;
            }
        }
        if cambios > 0 {
            nuevo.push_str(resto);
            variantes.push((
                format!("lectura_{n}"),
                format!(
                    "concentra {cambios} lecturas de {} en el índice 0",
                    arg.nombre
                ),
                nuevo,
            ));
        }
    }
    variantes
}

#[test]
fn aisla_cada_entrada() {
    let arg = |n: &str| KernelArgSpec {
        kind: "slice",
        elem_bytes: 4,
        elem_kind: "f32",
        nombre: n.into(),
    };
    let v = lecturas(
        "out[i] = sl0[t1] + sl1[j] + sl0[i] + msl0[x];",
        &[arg("y"), arg("a"), arg("b")],
    );
    assert_eq!(v[0].2, "out[i] = sl0[0] + sl1[j] + sl0[0] + msl0[x];");
    assert_eq!(v[1].2, "out[i] = sl0[t1] + sl1[0] + sl0[i] + msl0[x];");
}
