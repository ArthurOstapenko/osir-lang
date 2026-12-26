//! Lo que el runtime dice de la GPU por la salida de errores cuando se le pide con variables de
//! entorno (runtime/osir_dot.c, osir_cuda.c): los lotes, el tiempo de cada núcleo y lo que ha
//! acabado en la CPU. El programa es el de siempre: no hace falta compilarlo de otra forma.

/// Dice cada lote.
pub const LOTES: (&str, &str) = ("OSIR_TRACE_LOTE", "1");
/// Y el tiempo de cada núcleo: el programa va bastante más despacio. En CUDA basta con la primera, que
/// da una tabla por lote; en Metal se piden marcas por encoder y se conserva la vía anterior como respaldo.
pub const NUCLEOS: &[(&str, &str)] = if cfg!(target_os = "macos") { &[("OSIR_LOTE_TIEMPOS", "2"), ("OSIR_LOTE_DEPURA", "1"), ("OSIR_LOTE_ENCODERS", "1")] } else { &[("OSIR_LOTE_TIEMPOS", "2")] };

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Nucleo {
    pub nombre: String,
    pub filas: u64,
    pub veces: f64,
    pub ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lote {
    pub gpu: u64,
    pub cpu: u64,
    pub fallo: bool,
    /// Lo que ha trabajado la GPU, en milisegundos.
    pub ms: f64,
    /// Sincronización en el host, huecos entre tramos y antes de cada serie
    /// de tramos en el reloj de CUDA. Los dos relojes se solapan.
    pub esperas: Option<[f64; 3]>,
    pub nucleos: Vec<Nucleo>,
    /// Lo que ha ido a la CPU en este lote: de qué función y por qué, si se sabe.
    pub fuera: Vec<Fuera>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fuera {
    pub nombre: String,
    pub motivo: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trazas {
    pub lotes: Vec<Lote>,
    /// Lo que se dice una sola vez y vale desde entonces.
    pub avisos: Vec<Fuera>,
}

/// El número que va justo delante de `que`.
fn antes(l: &str, que: &str) -> Option<f64> {
    l.split(que).next().filter(|a| a.len() < l.len())?.trim_end().rsplit([' ', '(']).next()?.parse().ok()
}

/// El número que va justo detrás.
fn detras(l: &str, que: &str) -> Option<f64> {
    l.split_once(que)?.1.trim_start().split([' ', ',', ')', ';']).next()?.parse().ok()
}

/// Un aviso de los que el runtime da siempre: qué función, si la dice, y por qué.
fn aviso(l: &str) -> Option<Fuera> {
    let l = l.strip_prefix("osir: ")?;
    let f = |nombre: &str, motivo: String| Some(Fuera { nombre: nombre.trim().into(), motivo });
    if let Some(r) = l.strip_prefix("el driver de NVIDIA no admite el kernel ") {
        let (n, m) = r.split_once(" (").unwrap_or((r, ""));
        return f(n, format!("el controlador lo rechaza ({}", m.trim_end_matches("; va a la CPU")));
    }
    if let Some(r) = l.strip_prefix("en la tarjeta no queda memoria para el kernel ") {
        return f(r.split(';').next().unwrap_or(r), "en la tarjeta no queda memoria para su código".into());
    }
    if l.starts_with("en la tarjeta no caben ") && l.contains("va a la CPU") {
        return f("", l.split(':').next().unwrap_or(l).into());
    }
    if let Some(r) = l.strip_prefix("la GPU no ha podido con un lote y se repite en la CPU: ") {
        return f("", format!("un lote entero se repite en la CPU: {}", r.split(". OSIR_TRACE_LOTE").next().unwrap_or(r)));
    }
    None
}

impl Trazas {
    pub fn leer(texto: &str) -> Self {
        let mut t = Self::default();
        // Lo del lote que se está leyendo: su línea va al final.
        let mut va = Lote::default();
        for l in texto.lines() {
            if let Some(r) = l.strip_prefix("osir kernel ") {
                // Metal: nombre, filas y milisegundos. Una línea por lanzamiento.
                let v: Vec<&str> = r.split_whitespace().collect();
                if let [nombre, filas, ms] = v[..]
                    && let (Ok(filas), Ok(ms)) = (filas.parse(), ms.parse::<f64>())
                {
                    va.suma(nombre, filas, 1.0, ms);
                }
            } else if let Some(r) = l.strip_prefix("osir tiempos: ") {
                // CUDA: la tabla de un lote. La cabecera no tiene números.
                let v: Vec<&str> = r.split_whitespace().collect();
                if let [nombre, filas, veces, ms, _, _] = v[..]
                    && let (Ok(filas), Ok(veces), Ok(ms)) = (filas.parse(), veces.parse(), ms.parse())
                {
                    va.suma(nombre, filas, veces, ms);
                }
            } else if let Some(r) = l.strip_prefix("osir lote: a la CPU ") {
                let (nombre, motivo) = r.split_once(": ").unwrap_or((r, ""));
                va.fuera.push(Fuera { nombre: nombre.into(), motivo: motivo.into() });
            } else if l.starts_with("osir lote: ") && l.contains(" kernels en la GPU") {
                va.gpu = antes(l, " kernels en la GPU").unwrap_or(0.0) as u64;
                va.cpu = antes(l, " en la CPU").unwrap_or(0.0) as u64;
                va.fallo = l.contains(", FALLO");
                // CUDA lo mide por tramos y Metal, el lote entero. Con un núcleo cada vez, Metal solo da el último.
                let suma: f64 = va.nucleos.iter().map(|n| n.ms).sum();
                va.ms = if suma > 0.0 { suma } else { detras(l, "; GPU ").or_else(|| antes(l, " ms de GPU")).unwrap_or(0.0) };
                va.esperas = (|| {
                    let cpu = detras(l, "esperar ")?;
                    let activa = detras(l, "; GPU ")?;
                    let intervalo = antes(l, " de punta a punta")?;
                    let previa = antes(l, " parada antes")?;
                    (!va.fallo && activa > 0.0 && intervalo > 0.0 && cpu >= 0.0 && previa >= 0.0)
                        .then_some([cpu, (intervalo - activa).max(0.0), previa])
                })();
                t.lotes.push(std::mem::take(&mut va));
            } else if let Some(a) = aviso(l)
                && !t.avisos.contains(&a)
            {
                t.avisos.push(a);
            }
        }
        t
    }

    pub fn en_cpu(&self) -> u64 {
        self.lotes.iter().map(|l| l.cpu).sum()
    }

    pub fn fallan(&self) -> usize {
        self.lotes.iter().filter(|l| l.fallo).count()
    }

    pub fn nucleos(&self) -> u64 {
        self.lotes.iter().map(|l| l.gpu).sum()
    }

    /// Todo lo que ha acabado en la CPU, con cuántas veces.
    pub fn fuera(&self) -> Vec<(Fuera, usize)> {
        let mut v: Vec<(Fuera, usize)> = vec![];
        for f in self.lotes.iter().flat_map(|l| &l.fuera) {
            match v.iter_mut().find(|x| x.0 == *f) {
                Some(x) => x.1 += 1,
                None => v.push((f.clone(), 1)),
            }
        }
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        v
    }
}

impl Lote {
    fn suma(&mut self, nombre: &str, filas: u64, veces: f64, ms: f64) {
        match self.nucleos.iter_mut().find(|n| n.nombre == nombre && n.filas == filas) {
            Some(n) => {
                n.veces += veces;
                n.ms += ms;
            }
            None => self.nucleos.push(Nucleo { nombre: nombre.into(), filas, veces, ms }),
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn se_leen_los_lotes_de_metal_y_de_cuda() {
        let t = Trazas::leer(
            "osir kernel aa 64 0.5000\nosir kernel bb 8 0.2500\nosir kernel aa 64 0.2500\nosir lote: a la CPU cc: el bucle no tiene código de GPU\n\
             osir lote: 3 kernels en la GPU (0.250 ms de GPU, 8.858 ms de codificacion), 1 en la CPU, FALLO\n\
             [osir-llm] otra cosa\nosir lote: 592 kernels en la GPU (17.098 ms de GPU, 2.806 ms de codificacion), 0 en la CPU\n",
        );
        assert_eq!(t.lotes.len(), 2);
        let l = &t.lotes[0];
        assert_eq!((l.gpu, l.cpu, l.fallo, l.ms), (3, 1, true, 1.0));
        assert_eq!(l.esperas, None);
        assert_eq!(l.nucleos[0], Nucleo { nombre: "aa".into(), filas: 64, veces: 2.0, ms: 0.75 });
        assert_eq!(t.fuera(), [(Fuera { nombre: "cc".into(), motivo: "el bucle no tiene código de GPU".into() }, 1)]);
        assert_eq!((t.lotes[1].ms, t.en_cpu(), t.fallan(), t.nucleos()), (17.098, 1, 1, 595));

        let t = Trazas::leer(
            "osir tiempos de GPU por kernel: 1 lotes, 3.000 ms de GPU por lote\n\
             osir tiempos: kernel                                  filas  por lote    ms/lote us/kernel      %\n\
             osir tiempos: aa                                       4096       2.0     2.0000   1000.00  66.67\n\
             osir tiempos: un_nombre_que_se_sale_de_los_34_huecos   1       1.0     1.0000   1000.00  33.33\n\
             osir lote: 0.500 MiB vuelven al host antes de un bucle en la CPU de dd, 0.100 ms\n\
             osir lote: 3 kernels en la GPU (2 tramos, 1 esperas), 2 en la CPU, 9.000 ms (encolar 0.1, lanzar 0.1, esperar 0.1; GPU 2.500 en tramos, 3.5 de punta a punta, 0.7 parada antes; grafos: 0 grabados, 0 nodos cambiados, 0 tramos sueltos)\n\
             osir lote: 3 kernels en la GPU (2 tramos, 1 esperas), 0 en la CPU, 9.000 ms (encolar 0.1, lanzar 0.1, esperar 0.1; GPU 2.500 en tramos, 2.6 de punta a punta, 0.0 parada antes; grafos: 0 grabados, 0 nodos cambiados, 0 tramos sueltos)\n",
        );
        assert_eq!(t.lotes[0].esperas, Some([0.1, 1.0, 0.7]));
        assert_eq!((t.lotes[0].ms, t.lotes[0].cpu, t.lotes[0].nucleos.len(), t.lotes[1].ms), (3.0, 2, 2, 2.5));
    }

    #[test]
    fn los_avisos_dicen_que_y_por_que() {
        let t = Trazas::leer(
            "osir: el driver de NVIDIA no admite el kernel aa (error 218: .version 8.6); va a la CPU\n\
             osir: en la tarjeta no queda memoria para el kernel bb; va a la CPU mientras no la haya\n\
             osir: en la tarjeta no caben 512 MiB de los datos del programa: lo que se calcula con ellos va a la CPU mientras no haya sitio\n\
             osir: la GPU no ha podido con un lote y se repite en la CPU: cc da con una trampa. OSIR_TRACE_LOTE=1 dice cuáles\n\
             osir: la GPU no ha podido con un lote y se repite en la CPU: cc da con una trampa. OSIR_TRACE_LOTE=1 dice cuáles\n\
             osir: en la tarjeta no caben más de 64 grafos de CUDA: lo demás se lanza suelto, algo más despacio y con el mismo resultado\n",
        );
        let v: Vec<_> = t.avisos.iter().map(|a| (a.nombre.as_str(), a.motivo.as_str())).collect();
        assert_eq!(v, [
            ("aa", "el controlador lo rechaza (error 218: .version 8.6)"),
            ("bb", "en la tarjeta no queda memoria para su código"),
            ("", "en la tarjeta no caben 512 MiB de los datos del programa"),
            ("", "un lote entero se repite en la CPU: cc da con una trampa"),
        ]);
    }
}
