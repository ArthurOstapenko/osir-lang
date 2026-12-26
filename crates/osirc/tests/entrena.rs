//! Entrenar un modelo en OSIR (lib/entrena): el gradiente es el de verdad, la pérdida baja, y
//! repartido entre varios procesos con `io.allgather` da los mismos pesos, bit a bit, que en uno
//! solo, se reparta el lote como se reparta y mande la segunda capa antes (`--solapa`) o no. Los
//! productos por bloques del compilador dan los bits del bucle; con `--rapido` (FMA) son otros, y en
//! esta máquina tampoco dependen del reparto. Con `--retraso` (cada paso viaja mientras se calcula el
//! siguiente) y `--bf16` (la mitad de bytes) también son otros, pero no dependen del reparto. Con pasos
//! locales (`--cada=H`, DiLoCo) dependen de H y de los trabajadores, no de quién hace cada uno.
#![cfg(unix)]

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const OSIRC: &str = env!("CARGO_BIN_EXE_osirc");

fn raiz() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn carpeta() -> PathBuf {
    static UNA: OnceLock<PathBuf> = OnceLock::new();
    UNA.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("entrena").join(format!("p{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    })
    .clone()
}

/// El programa de examples/entrena con sus bibliotecas, como hace benchmarks/entrena/compila.sh. Con
/// `f64`, todos sus números de coma flotante pasan a f64; `opciones` van a `build-exe`. Sin `clang`,
/// nada que probar.
fn programa(nombre: &str, f64: bool, opciones: &[&str]) -> Option<PathBuf> {
    if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("[skip] clang not found");
        return None;
    }
    let mut libs = vec!["lib/entrena/mlp.osir", "lib/entrena/arbol.osir", "lib/entrena/consola.osir", "lib/texto/texto.osir", "lib/texto/consola.osir"];
    if nombre == "reparte" {
        libs.extend(["lib/red/nodos.osir", "lib/entrena/bf16.osir", "lib/entrena/local.osir"]);
    }
    let mut src = fs::read_to_string(raiz().join(format!("examples/entrena/{nombre}.osir"))).unwrap();
    for l in libs {
        let t = fs::read_to_string(raiz().join(l)).unwrap();
        src.push_str(t.split_once('\n').unwrap().1);
    }
    if f64 {
        src = src.replace("f32", "f64");
    }
    let tipo = if f64 { "64" } else { "32" };
    let marca: String = opciones.iter().map(|o| o.trim_start_matches('-').replace('=', "")).collect();
    let (osir, exe) = (carpeta().join(format!("{nombre}{tipo}{marca}.osir")), carpeta().join(format!("{nombre}{tipo}{marca}")));
    fs::write(&osir, src).unwrap();
    let o = Command::new(OSIRC).arg("build-exe").args(opciones).arg(&osir).arg("-o").arg(&exe).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    Some(exe)
}

fn solo() -> Option<&'static PathBuf> {
    static EXE: OnceLock<Option<PathBuf>> = OnceLock::new();
    EXE.get_or_init(|| programa("solo", false, &[])).as_ref()
}

fn reparte() -> Option<&'static PathBuf> {
    static EXE: OnceLock<Option<PathBuf>> = OnceLock::new();
    EXE.get_or_init(|| programa("reparte", false, &[])).as_ref()
}

/// Un texto fijo, para que nada dependa de los documentos del repositorio.
fn texto() -> &'static PathBuf {
    static UNO: OnceLock<PathBuf> = OnceLock::new();
    UNO.get_or_init(|| {
        let frases = [
            "Cada equipo calcula el gradiente de sus trozos del lote. ",
            "Los trozos se suman siempre en el mismo orden, por pares. ",
            "El modelo aprende a adivinar el byte siguiente de un texto. ",
            "Con uno, dos o tres equipos salen los mismos pesos. ",
        ];
        let mut t = String::new();
        for i in 0..200usize {
            t.push_str(frases[(i * 7 + i / 3) % frases.len()]);
        }
        let p = carpeta().join("texto.txt");
        fs::write(&p, t).unwrap();
        p
    })
}

fn sale(o: &Output) -> String {
    assert!(o.status.success(), "{:?}\n{}", o.status, String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout.clone()).unwrap()
}

/// El número que va detrás de `palabra` en la línea.
fn tras(linea: &str, palabra: &str) -> u64 {
    let mut p = linea.split_whitespace();
    p.position(|x| x == palabra).unwrap_or_else(|| panic!("{palabra} en {linea}"));
    p.next().unwrap().parse().unwrap()
}

fn huella(salida: &str) -> u64 {
    tras(salida.lines().last().unwrap(), "huella")
}

/// Unos puertos libres de este equipo.
fn direcciones(n: usize) -> Vec<String> {
    let ls: Vec<_> = (0..n).map(|_| TcpListener::bind("127.0.0.1:0").unwrap()).collect();
    ls.iter().map(|l| format!("127.0.0.1:{}", l.local_addr().unwrap().port())).collect()
}

/// Lanza un proceso por equipo con el mismo `reparto` y da lo que escribe cada uno. `opcion[k]` va
/// delante en el equipo k.
fn repartido(pasos: u32, reparto: &[&str], opcion: &[&[&str]]) -> Vec<Output> {
    let exe = reparte().unwrap();
    let dirs = direcciones(reparto.len());
    let lista = reparto.join(",");
    let hijos: Vec<_> = (0..reparto.len())
        .map(|k| {
            Command::new(exe)
                .args(opcion[k])
                .args([k.to_string(), pasos.to_string(), "64".into(), "8".into(), lista.clone()])
                .arg(texto())
                .args(&dirs)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    hijos.into_iter().map(|h| h.wait_with_output().unwrap()).collect()
}

/// El gradiente, contra diferencias finitas centrales en 64 pesos de las cinco partes del modelo. En
/// f64, el error es el de las diferencias; en f32 lo tapa el redondeo de la pérdida.
#[test]
fn the_gradient_matches_finite_differences() {
    let Some(exe64) = programa("solo", true, &[]) else { return };
    for (exe, opcion, tope) in [(&exe64, &[][..], 1e-6), (solo().unwrap(), &[], 0.1), (solo().unwrap(), &["--rapido"], 0.1)] {
        let s = sale(&Command::new(exe).args(opcion).args(["0", "64", "8", "4"]).arg(texto()).output().unwrap());
        let (d, g) = (tras(&s, "diferencia") as f64, tras(&s, "gradiente") as f64);
        assert!(g > 1e12, "{s}");
        assert!(d <= tope * g, "{s}");
    }
}

#[test]
fn the_loss_goes_down() {
    let Some(exe) = solo() else { return };
    let s = sale(&Command::new(exe).args(["40", "64", "16", "8"]).arg(texto()).output().unwrap());
    let perdidas: Vec<u64> = s.lines().filter(|l| l.starts_with("paso ")).map(|l| tras(l, "perdida")).collect();
    assert_eq!(perdidas.len(), 40);
    // Al empezar, casi lo mismo para los 256 bytes: ln 256 = 5,545.
    assert!((54_000..56_000).contains(&perdidas[0]), "{perdidas:?}");
    let fin = perdidas[35..].iter().sum::<u64>() / 5;
    assert!(fin * 10 < perdidas[0] * 7, "{perdidas:?}");
}

/// La raíz del árbol completo debe coincidir con la suma nivel por nivel de reparte.
#[test]
fn complete_gradient_tree_matches_each_level() {
    let (Some(uno), Some(_)) = (solo(), reparte()) else { return };
    for k in ["1", "2", "4", "8", "16", "32", "64"] {
        let referencia = repartido(3, &[k], &[&[]]);
        let salida = Command::new(uno).args(["3", "64", "8", k]).arg(texto()).output().unwrap();
        assert_eq!(huella(&sale(&salida)), huella(&sale(&referencia[0])), "{k} trozos");
    }
}

/// Uno, dos, tres o cuatro procesos, con trozos iguales, desiguales o ninguno, y con `--solapa` o
/// sin ella: los mismos bits. Con `--rapido`, los de `solo --rapido`.
#[test]
fn the_same_bits_with_any_number_of_nodes() {
    let (Some(uno), Some(_)) = (solo(), reparte()) else { return };
    for rapido in [&[][..], &["--rapido"]] {
        let referencia = huella(&sale(&Command::new(uno).args(rapido).args(["6", "64", "8", "8"]).arg(texto()).output().unwrap()));
        for solapa in [&[][..], &["--solapa"]] {
            let opcion: Vec<&str> = solapa.iter().chain(rapido).copied().collect();
            for reparto in [&["8"][..], &["4", "4"], &["3", "5"], &["8", "0"], &["3", "3", "2"], &["1", "6", "1"], &["2", "2", "2", "2"]] {
                for o in repartido(6, reparto, &[&opcion[..]; 4]) {
                    assert_eq!(huella(&sale(&o)), referencia, "{opcion:?} {reparto:?}");
                }
            }
        }
    }
}

/// `--retraso` y `--bf16` cambian los bits, pero siguen siendo los mismos con cualquier reparto, también
/// con `--rapido`.
#[test]
fn the_delay_and_bf16_give_the_same_bits_with_any_number_of_nodes() {
    let (Some(uno), Some(_)) = (solo(), reparte()) else { return };
    let mut vistas = vec![huella(&sale(&Command::new(uno).args(["6", "64", "8", "8"]).arg(texto()).output().unwrap()))];
    for opcion in [&["--retraso"][..], &["--bf16"], &["--retraso", "--bf16"], &["--bf16", "--rapido", "--retraso"]] {
        let referencia = huella(&sale(&repartido(6, &["8"], &[opcion])[0]));
        if !opcion.contains(&"--rapido") {
            assert!(!vistas.contains(&referencia), "{opcion:?} da los bits de otra opción");
            vistas.push(referencia);
        }
        for reparto in [&["4", "4"][..], &["3", "5"], &["8", "0"], &["3", "3", "2"], &["1", "6", "1"], &["2", "2", "2", "2"]] {
            for o in repartido(6, reparto, &[opcion; 4]) {
                assert_eq!(huella(&sale(&o)), referencia, "{opcion:?} {reparto:?}");
            }
        }
    }
}

/// Con `--retraso` y `--bf16` también aprende. Con retraso, la línea de cada paso lleva la pérdida del
/// gradiente que aplica, el del paso anterior (en el primero, ninguno: 0), y al final, la del último.
#[test]
fn the_delay_and_bf16_still_learn() {
    let Some(_) = reparte() else { return };
    let o = &repartido(40, &["8"], &[&["--retraso", "--bf16"][..]])[0];
    let s = sale(o);
    let mut perdidas: Vec<u64> = s.lines().filter(|l| l.starts_with("paso ")).map(|l| tras(l, "perdida")).collect();
    assert_eq!(perdidas.len(), 40);
    assert_eq!(perdidas.remove(0), 0);
    perdidas.push(tras(s.lines().find(|l| l.starts_with("final ")).unwrap(), "perdida"));
    assert!((54_000..56_000).contains(&perdidas[0]), "{perdidas:?}");
    let fin = perdidas[35..].iter().sum::<u64>() / 5;
    assert!(fin * 10 < perdidas[0] * 7, "{perdidas:?}");
}

/// Con pasos locales (`--cada=H`), los bits dependen de H y de cuántos trabajadores haya, pero no de
/// quién haga cada trabajador: un equipo con todos, o repartidos de cualquier forma que no parta uno.
#[test]
fn local_steps_give_the_same_bits_with_any_partition_that_keeps_workers_whole() {
    let Some(_) = reparte() else { return };
    let normal = huella(&sale(&repartido(6, &["8"], &[&[]])[0]));
    let mut vistas = vec![normal];
    for (grupos, repartos) in [("2", &[&["8"][..], &["4", "4"], &["8", "0"], &["0", "8"]][..]), ("4", &[&["8"][..], &["4", "4"], &["2", "2", "2", "2"], &["4", "2", "2"], &["2", "6"]][..])] {
        for extra in [&[][..], &["--bf16"], &["--rapido"]] {
            let opcion: Vec<&str> = [&["--cada=2"][..], &[if grupos == "2" { "--grupos=2" } else { "--grupos=4" }], extra].concat();
            let referencia = huella(&sale(&repartido(7, repartos[0], &[&opcion[..]])[0]));
            if !extra.contains(&"--rapido") {
                assert!(!vistas.contains(&referencia), "{opcion:?} da los bits de otra opción");
                vistas.push(referencia);
            }
            for reparto in &repartos[1..] {
                for o in repartido(7, reparto, &[&opcion[..]; 4]) {
                    assert_eq!(huella(&sale(&o)), referencia, "{opcion:?} {reparto:?}");
                }
            }
        }
    }
}

/// Con pasos locales aprende, y cada vez que se juntan sale la pérdida media del lote en esa ronda.
#[test]
fn local_steps_still_learn() {
    let Some(_) = reparte() else { return };
    let s = sale(&repartido(48, &["4", "4"], &[&["--cada=4"][..], &["--cada=4"]])[0]);
    let rondas: Vec<u64> = s.lines().filter(|l| l.starts_with("ronda ")).map(|l| tras(l, "perdida")).collect();
    assert_eq!(rondas.len(), 12, "{s}");
    assert!((50_000..56_000).contains(&rondas[0]), "{rondas:?}");
    assert!(rondas[11] * 10 < rondas[0] * 7, "{rondas:?}");
}

/// Los productos van por bloques (auto_gemm) con las sumas en orden: los mismos bits que el bucle de
/// siempre (`--no-opt`), con uno o con cuatro hilos, a un tamaño en que se activan.
#[test]
fn the_blocked_products_give_the_bits_of_the_loop() {
    let Some(bucle) = programa("solo", false, &["--no-opt", "--threads=4"]) else { return };
    let cuatro = programa("solo", false, &["--threads=4"]).unwrap();
    // En dW2, cuatro trozos de 32 filas dan 2^22 productos. También
    // cubrimos los dos lados de ese corte y el de las reducciones cortas.
    for (filas, trozos) in [("32", "16"), ("7", "4"), ("8", "4"), ("31", "4"), ("32", "4"), ("33", "4")] {
        let huellas: Vec<u64> = [&bucle, solo().unwrap(), &cuatro]
            .iter()
            .map(|exe| huella(&sale(&Command::new(exe).args(["3", "128", filas, trozos]).arg(texto()).output().unwrap())))
            .collect();
        assert_eq!(huellas[0], huellas[1], "{filas} x {trozos}");
        assert_eq!(huellas[0], huellas[2], "{filas} x {trozos}");
    }
}

/// Los códigos de salida de un proceso por equipo, cada uno con sus argumentos delante del texto.
fn codigos(argumentos: &[Vec<&str>]) -> Vec<Option<i32>> {
    let exe = reparte().unwrap();
    let dirs = direcciones(argumentos.len());
    let hijos: Vec<_> = argumentos
        .iter()
        .map(|a| Command::new(exe).args(a).arg(texto()).args(&dirs).stdout(std::process::Stdio::null()).spawn().unwrap())
        .collect();
    hijos.into_iter().map(|mut h| h.wait().unwrap().code()).collect()
}

/// Una opción o unas filas en uno solo: los mensajes miden lo mismo, pero antes de empezar los equipos
/// comprueban que piden lo mismo, y los dos acaban con 1 en vez de separarse sin decir nada.
#[test]
fn every_node_must_ask_for_the_same() {
    let Some(_) = reparte() else { return };
    let inicio = Instant::now();
    let comun = |k: &'static str, filas: &'static str| vec![k, "3", "64", filas, "4,4"];
    for (a, b) in [
        ([&["--solapa"][..], &comun("0", "8")].concat(), comun("1", "8")),
        ([&["--rapido"][..], &comun("0", "8")].concat(), comun("1", "8")),
        ([&["--retraso"][..], &comun("0", "8")].concat(), comun("1", "8")),
        ([&["--bf16"][..], &comun("0", "8")].concat(), [&["--retraso"][..], &comun("1", "8")].concat()),
        ([&["--cada=2"][..], &comun("0", "8")].concat(), comun("1", "8")),
        ([&["--cada=2"][..], &comun("0", "8")].concat(), [&["--cada=4"][..], &comun("1", "8")].concat()),
        ([&["--cada=2", "--grupos=4"][..], &comun("0", "8")].concat(), [&["--cada=2"][..], &comun("1", "8")].concat()),
        (comun("0", "8"), comun("1", "16")),
    ] {
        assert_eq!(codigos(&[a.clone(), b.clone()]), [Some(1), Some(1)], "{a:?} {b:?}");
    }
    // Con lo mismo, en cualquier orden, entrenan.
    let a = [&["--rapido", "--solapa"][..], &comun("0", "8")].concat();
    let b = [&["--solapa", "--rapido"][..], &comun("1", "8")].concat();
    assert_eq!(codigos(&[a, b]), [Some(0), Some(0)]);
    let a = [&["--bf16", "--retraso"][..], &comun("0", "8")].concat();
    let b = [&["--retraso", "--bf16"][..], &comun("1", "8")].concat();
    assert_eq!(codigos(&[a, b]), [Some(0), Some(0)]);
    // Con dos equipos, un trabajador por equipo es lo que sale sin --grupos.
    let a = [&["--cada=2", "--grupos=2"][..], &comun("0", "8")].concat();
    let b = [&["--cada=2"][..], &comun("1", "8")].concat();
    assert_eq!(codigos(&[a, b]), [Some(0), Some(0)]);
    assert!(inicio.elapsed() < Duration::from_secs(120));
}

/// Si los equipos no piden lo mismo, ninguno se queda esperando: todos acaban con 1.
#[test]
fn nodes_that_disagree_fail_instead_of_waiting() {
    let Some(exe) = reparte() else { return };
    let inicio = Instant::now();
    let dirs = direcciones(2);
    let hijos: Vec<_> = ["4,4", "2,6"]
        .iter()
        .enumerate()
        .map(|(k, r)| {
            Command::new(exe)
                .args([k.to_string(), "3".into(), "64".into(), "8".into(), r.to_string()])
                .arg(texto())
                .args(&dirs)
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    let codigos: Vec<_> = hijos.into_iter().map(|mut h| h.wait().unwrap().code()).collect();
    assert_eq!(codigos, [Some(1), Some(1)]);
    assert!(inicio.elapsed() < Duration::from_secs(120));
}

#[test]
fn orders_that_do_not_make_sense_are_refused() {
    let Some(exe) = reparte() else { return };
    let dirs = direcciones(2);
    for (reparto, oculta) in [("3,4", "64"), ("4,4,4", "64"), ("4,4", "100"), ("4,,4", "64"), ("4,x", "64")] {
        let o = Command::new(exe).args(["0", "3", oculta, "8", reparto]).arg(texto()).args(&dirs).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{reparto} {oculta}");
    }
    // Una opción que no es la suya, --solapa con las del otro bucle, --cada con --solapa o --retraso,
    // --grupos sin --cada, números que no valen y trabajadores que no caben enteros.
    for opcion in [&["--solapo"][..], &["--solapa", "--retraso"], &["--bf16", "--solapa"], &["--cada=2", "--solapa"], &["--retraso", "--cada=2"], &["--grupos=2"], &["--cada=0"], &["--cada=x"], &["--cada="], &["--cada=2", "--grupos=3"], &["--cada=2", "--grupos=16"]] {
        let o = Command::new(exe).args(opcion).args(["0", "3", "64", "8", "4,4"]).arg(texto()).args(&dirs).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{opcion:?}");
    }
    // Con 3,5 y dos trabajadores de 4 trozos, el primero partiría uno.
    let o = Command::new(exe).args(["--cada=2", "0", "3", "64", "8", "3,5"]).arg(texto()).args(&dirs).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
}

/// Con cero pasos no queda nada que aplicar. Con uno, el retraso solo cambia
/// cuándo se aplica el gradiente, también si la raíz es una única hoja.
#[test]
fn the_pipeline_drains_only_pending_gradients() {
    let Some(_) = reparte() else { return };
    for extra in [&[][..], &["--bf16"]] {
        let delay = [&["--retraso"][..], extra].concat();
        for reparto in [&["1"][..], &["0", "1"], &["2", "0", "6"]] {
            for pasos in [0, 1] {
                let referencia = sale(&repartido(pasos, reparto, &[extra; 3])[0]);
                for salida in repartido(pasos, reparto, &[&delay[..]; 3]) {
                    let s = sale(&salida);
                    assert_eq!(huella(&s), huella(&referencia), "{s}");
                    if pasos == 0 {
                        assert_eq!(s, referencia);
                        assert_eq!(s.lines().count(), 1);
                    } else {
                        assert_eq!(tras(&s, "perdida"), 0);
                        let fin = s.lines().find(|l| l.starts_with("final ")).unwrap();
                        assert_eq!(tras(fin, "perdida"), tras(&referencia, "perdida"));
                    }
                }
            }
        }
    }
}

/// Árbol de una hoja por trabajador, equipo vacío y una última ronda corta.
/// La posición de cada ejemplo sigue siendo la del lote completo.
#[test]
fn local_workers_reuse_one_leaf_without_changing_samples() {
    let Some(_) = reparte() else { return };
    let opciones = &["--cada=3", "--grupos=8", "--bf16"][..];
    let referencia = sale(&repartido(5, &["8"], &[opciones])[0]);
    let rondas = |s: &str| {
        s.lines()
            .filter(|l| l.starts_with("ronda "))
            .map(|l| tras(l, "perdida"))
            .collect::<Vec<_>>()
    };
    assert_eq!(rondas(&referencia).len(), 2);
    for o in repartido(5, &["3", "0", "5"], &[opciones; 3]) {
        let s = sale(&o);
        assert_eq!(rondas(&s), rondas(&referencia));
        assert_eq!(huella(&s), huella(&referencia));
    }
}
