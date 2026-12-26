//! `osirc observe`, `look`, `compare`, `machine` y `mcp` (spec/observe.md).
#![cfg(any(target_os = "macos", target_os = "linux"))]
use osir_plan::json::{Json, Node, parse};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const PRIMOS: &str = "examples/observa/primos.osir";
const OTRA: &str = "examples/observa/es_primo.osir";
const ATENCION: &str = "examples/observa/atencion.osir";

struct Banco(tempfile::TempDir);

impl Banco {
    fn nuevo() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    /// Las sesiones van a una carpeta de la prueba, no a la del usuario.
    fn osirc(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_osirc"));
        c.current_dir(raiz()).env("HOME", self.0.path()).env("XDG_CACHE_HOME", self.0.path()).env_remove("OSIRC_CACHE");
        c
    }

    fn corre(&self, args: &[&str]) -> Output {
        self.osirc().args(args).stdin(Stdio::null()).output().unwrap()
    }

    fn json(&self, args: &[&str]) -> Node {
        let o = self.corre(args);
        let t = String::from_utf8_lossy(&o.stdout).into_owned();
        parse(&t).unwrap_or_else(|e| panic!("{e:?}: {t}{}", String::from_utf8_lossy(&o.stderr)))
    }

    /// El informe de `observe`, sin lo que escriba el programa.
    fn observa(&self, args: &[&str]) -> Node {
        let informe = self.0.path().join("informe.json");
        let o = self.osirc().args(["observe", "--format=json", "-o"]).arg(&informe).args(args).stdin(Stdio::null()).output().unwrap();
        assert!(o.status.success(), "{}", mio(&o));
        parse(&fs::read_to_string(&informe).unwrap()).unwrap()
    }

    fn fichero(&self, nombre: &str, texto: &str) -> String {
        let p = self.0.path().join(nombre);
        fs::write(&p, texto).unwrap();
        p.display().to_string()
    }

    fn compila(&self, fuente: &str, nombre: &str, mas: &[&str]) -> PathBuf {
        let p = self.0.path().join(nombre);
        let o = self.osirc().args(["build-exe", fuente, "-o"]).arg(&p).args(mas).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        p
    }
}

fn raiz() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn en<'a>(n: &'a Node, camino: &str) -> &'a Json {
    let mut v = &n.value;
    for parte in camino.split('.') {
        v = match v {
            Json::Obj(m) => &m.iter().find(|(k, _)| k.name == parte).unwrap_or_else(|| panic!("falta {parte} de {camino} en {v:?}")).1.value,
            Json::Arr(a) => &a.get(parte.parse::<usize>().unwrap()).unwrap_or_else(|| panic!("falta {parte} de {camino}")).value,
            v => panic!("{camino}: {v:?}"),
        };
    }
    v
}

fn texto<'a>(n: &'a Node, camino: &str) -> &'a str {
    if let Json::Str(s) = en(n, camino) { s } else { panic!("{camino} no es un texto") }
}

fn numero(n: &Node, camino: &str) -> f64 {
    if let Json::Num(s) = en(n, camino) { s.parse().unwrap() } else { panic!("{camino} no es un número") }
}

/// Mira hasta que el programa llega a su código: con el equipo ocupado tarda en arrancar.
fn hasta_es_primo(mut mira: impl FnMut() -> Node, vista: &str) -> Node {
    let tope = Instant::now() + Duration::from_secs(30);
    loop {
        let v = mira();
        let va = matches!(en(&v, &format!("{vista}ahora.0.pila")), Json::Arr(p) if !p.is_empty()) && texto(&v, &format!("{vista}ahora.0.pila.0.funcion")) == "es_primo";
        if va {
            return v;
        }
        assert!(Instant::now() < tope, "no llega a es_primo: {v:?}");
    }
}

fn mio(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn sin_pedirlo_el_programa_es_el_mismo() {
    let b = Banco::nuevo();
    // La misma ruta de salida: en macOS va dentro de la firma.
    let uno = fs::read(b.compila(PRIMOS, "p", &[])).unwrap();
    let con = fs::read(b.compila(PRIMOS, "p", &["--lines"])).unwrap();
    let dos = fs::read(b.compila(PRIMOS, "p", &[])).unwrap();
    assert_eq!(uno, dos);
    assert!(b.0.path().join("p.lines").exists());
    assert!(!String::from_utf8_lossy(&uno).contains("OSIR_OBSERVA"));
    // Con las líneas, lo que se ejecuta también es lo mismo.
    let codigo = |p: &str, mas: &[&str]| {
        let o = b.osirc().args(["emit-llvm", p]).args(mas).output().unwrap();
        let t = String::from_utf8(o.stdout).unwrap();
        assert!(o.status.success(), "{p}");
        // Sin las marcas, que son `!dbg !7` o `, !dbg !7`.
        let limpia = |l: &str| match l.split_once(" !dbg !") {
            Some((a, r)) => a.trim_end_matches(',').to_string() + r.trim_start_matches(|c: char| c.is_ascii_digit()),
            None => l.to_string(),
        };
        t.lines().filter(|l| !l.starts_with('!')).map(limpia).collect::<Vec<_>>().join("\n").trim_end().to_string()
    };
    // También en las piezas que pone el compilador, que llevan su nombre.
    for p in [PRIMOS, ATENCION] {
        assert!(codigo(p, &["--threads=4"]) == codigo(p, &["--threads=4", "--lines"]), "{p}");
    }
    if cfg!(target_os = "macos") {
        assert_eq!(seccion_text(&uno), seccion_text(&con));
        let [uno, con] = [&[][..], &["--lines"]].map(|mas| fs::read(b.compila(ATENCION, "a", &[&["--threads=4"], mas].concat())).unwrap());
        assert_eq!(seccion_text(&uno), seccion_text(&con));
    }
}

/// Las instrucciones de un Mach-O.
fn seccion_text(b: &[u8]) -> Vec<u8> {
    let n = |a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap()) as usize;
    let mut o = 32;
    for _ in 0..n(16) {
        if n(o) == 0x19 {
            for s in (0..n(o + 64)).map(|k| o + 72 + k * 80) {
                if b[s..].starts_with(b"__text\0") {
                    return b[n(s + 48)..n(s + 48) + n(s + 40)].to_vec();
                }
            }
        }
        o += n(o + 4);
    }
    panic!("sin __text");
}

/// `reparte` hace el triple de trabajo en el segundo bucle que en el primero, y llama a otra en los dos.
const FASES: &str = r#"
module prueba.fases v1

fn resto<>(x: u64<wrap>) -> (y: u64<wrap>)
{
  %a = u64.rem<wrap>(x, 1000003:u64<wrap>)
  %b = u64.mul<wrap>(%a, %a)
  %y = u64.rem<wrap>(%b, 1000033:u64<wrap>)
  return (%y)
}

fn mezcla<>(x: u64<wrap>) -> (y: u64<wrap>)
{
  %y = fold<+, u64<wrap>>(0:u64<wrap>..40:u64<wrap>, init = x) |%i| {
    %a = u64.mul<wrap>(%i, x)
    %b = call resto<>(%a)
    yield %b
  }
  return (%y)
}

fn reparte<>(n: u64<wrap>) -> (r: u64<wrap>)
{
  %uno = fold<+, u64<wrap>>(0:u64<wrap>..n, init = 0:u64<wrap>) |%i| {
    %p = call mezcla<>(%i)
    yield %p
  }
  %n3 = u64.mul<wrap>(n, 3:u64<wrap>)
  %dos = fold<+, u64<wrap>>(0:u64<wrap>..%n3, init = %uno) |%i| {
    %p = call mezcla<>(%i)
    yield %p
  }
  return (%dos)
}

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  %k0 = slice.len(argi)
  %n = u64.mul<wrap>(%k0, 700000:u64<wrap>)
  %r = call reparte<>(%n)
  %k = u64.eq(%r, 1:u64<wrap>)
  %code = select(%k, 1:u32<wrap>, 0:u32<wrap>)
  return (%code, sa, w)
}
"#;

/// Cada fila de las fases: nivel, qué es, línea en la que empieza y porcentaje.
fn fases(v: &Node) -> Vec<(u32, String, Option<u32>, f64)> {
    let Json::Arr(f) = en(v, "fases.fases") else { panic!("{v:?}") };
    let linea = |n: &Node| matches!(&n.value, Json::Obj(m) if m.iter().any(|(k, _)| k.name == "linea")).then(|| numero(n, "linea") as u32);
    f.iter().map(|n| (numero(n, "nivel") as u32, texto(n, "que").to_string(), linea(n), numero(n, "porcentaje"))).collect()
}

#[test]
fn una_funcion_se_reparte_en_sus_bucles() {
    let b = Banco::nuevo();
    let p = b.fichero("fases.osir", FASES);
    let v = b.observa(&["--phases=reparte", &p]);
    let f = fases(&v);
    assert!(numero(&v, "fases.porcentaje_del_programa") > 80.0, "{f:?}");
    let en_linea = |k: usize, busca: &str| FASES.lines().skip(k).position(|l| l.contains(busca)).unwrap() as u32 + k as u32 + 1;
    // De mayor a menor: el segundo bucle, y dentro lo que llama y el bucle de esta.
    let (uno, dos) = (en_linea(0, "%uno = "), en_linea(0, "%dos = "));
    let primeros: Vec<_> = f.iter().filter(|x| x.0 == 0 && x.2.is_some()).map(|x| x.2.unwrap()).collect();
    assert_eq!(primeros, [dos, uno], "{f:?}");
    let parte = |l: u32| f.iter().find(|x| x.0 == 0 && x.2 == Some(l)).unwrap().3;
    assert!((60.0..90.0).contains(&parte(dos)) && (10.0..40.0).contains(&parte(uno)), "{f:?}");
    assert_eq!((f[1].0, f[1].1.as_str()), (1, "mezcla"), "{f:?}");
    assert_eq!((f[2].0, f[2].2), (2, Some(en_linea(0, "%y = fold"))), "{f:?}");
    // Lo que el compilador copia dentro de un bucle cuelga del bucle desde el que se llama.
    assert_eq!((f[3].0, f[3].1.as_str()), (3, "resto"), "{f:?}");
    // Con un nombre que no está se dice, y sin pedirlo no sale.
    let o = b.corre(&["observe", "--phases=nadie", &p]);
    assert!(mio(&o).contains("FASES DE nadie\n  No se la ha visto trabajar"), "{}", mio(&o));
    assert!(!mio(&b.corre(&["observe", &p])).contains("FASES"));
}

/// En una que se llama a sí misma, las fases son las de la primera llamada: el bucle que la vuelve a llamar carga con lo de dentro.
#[test]
fn las_fases_de_una_recursiva_son_las_de_fuera() {
    let b = Banco::nuevo();
    let p = b.fichero(
        "baja.osir",
        r#"
module prueba.baja v1

fn baja<>(n: u64<wrap>, s: u64<wrap>) -> (r: u64<wrap>)
{
  %uno = fold<+, u64<wrap>>(0:u64<wrap>..30000000:u64<wrap>, init = s) |%i| {
    %a = u64.mul<wrap>(%i, s)
    %b = u64.rem<wrap>(%a, 1000003:u64<wrap>)
    yield %b
  }
  %queda = u64.gt(n, 0:u64<wrap>)
  %mas = select(%queda, 1:u64<wrap>, 0:u64<wrap>)
  %dos = fold<+, u64<wrap>>(0:u64<wrap>..%mas, init = %uno) |%i| {
    %m = u64.sub<wrap>(n, 1:u64<wrap>)
    %p = call baja<>(%m, %uno)
    ; Con lo que devuelve hay que hacer algo más: si no, el compilador lo convierte en un bucle.
    %q = u64.mul<wrap>(%p, %p)
    yield %q
  }
  return (%dos)
}

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  %n = slice.len(argi)
  %r = call baja<>(5:u64<wrap>, %n)
  %k = u64.eq(%r, 1:u64<wrap>)
  %code = select(%k, 1:u32<wrap>, 0:u32<wrap>)
  return (%code, sa, w)
}
"#,
    );
    let f = fases(&b.observa(&["--phases=baja", &p]));
    let de = |l: u32| f.iter().filter(|x| x.0 == 0 && x.2 == Some(l)).map(|x| x.3).sum::<f64>();
    // Seis llamadas, y todas trabajan lo mismo: cinco cuelgan del segundo bucle.
    assert!(de(13) > 60.0 && (5.0..35.0).contains(&de(6)), "{f:?}");
}

/// Lo que el compilador pone dentro de una función, que no tiene líneas propias, sale con su nombre.
#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn las_piezas_del_compilador_salen_por_separado() {
    let o = Command::new("sysctl").args(["-n", "hw.optional.arm.FEAT_SME"]).output().unwrap();
    if !o.stdout.starts_with(b"1") {
        return;
    }
    let b = Banco::nuevo();
    // Las que comparten varias funciones no son de ninguna línea: con una puesta, se le cargaría a quien no es.
    let o = b.osirc().args(["emit-llvm", ATENCION, "--threads=4", "--lines"]).output().unwrap();
    let t = String::from_utf8(o.stdout).unwrap();
    let suyas: Vec<_> = t.lines().filter(|l| l.contains("DISubprogram(name: \"osir.tile.")).collect();
    assert!(!suyas.is_empty() && suyas.iter().all(|l| l.contains(" line: 0,")), "{suyas:?}");
    let v = b.observa(&["--threads=4", "--phases=atiende", ATENCION]);
    assert_eq!(texto(&v, "funciones.0.funcion"), "atiende");
    let f = fases(&v);
    let de = |q: &str| f.iter().filter(|x| x.1.starts_with(q)).map(|x| x.3).fold(0.0, f64::max);
    for pieza in ["heads", "positions", "bias", "osir.tile.normalize", "osir.tile.product"] {
        assert!(de(pieza) > 3.0, "{pieza}: {f:?}");
    }
    assert!(de("heads") > de("bias") + de("osir.tile.normalize"), "{f:?}");
    // Quien acaba antes espera girando, y se dice.
    assert!(de("esperar girando") > 0.0, "{f:?}");
    // El reparto entre hilos no es una parte de la función.
    assert!(f.iter().all(|x| !x.1.starts_with("osir_")), "{f:?}");
}

#[test]
fn dice_en_que_linea_se_va_el_tiempo() {
    let b = Banco::nuevo();
    let informe = b.0.path().join("informe.json").display().to_string();
    let o = b.corre(&["observe", PRIMOS, "--format=json", "-o", &informe, "--", "1000000"]);
    assert_eq!(String::from_utf8_lossy(&o.stdout), "0000000000000078498\n", "{}", mio(&o));
    assert!(o.status.success());
    let v = parse(&fs::read_to_string(informe).unwrap()).unwrap();
    assert_eq!(texto(&v, "funciones.0.funcion"), "es_primo");
    assert!(numero(&v, "funciones.0.porcentaje") > 80.0);
    assert!(texto(&v, "lineas.0.fichero").ends_with(PRIMOS));
    // La línea y su texto son los del fichero.
    let linea = numero(&v, "lineas.0.linea") as usize;
    let fuente = fs::read_to_string(raiz().join(PRIMOS)).unwrap();
    assert_eq!(fuente.lines().nth(linea - 1).unwrap().trim(), texto(&v, "lineas.0.texto"));
    assert!((12..=23).contains(&linea), "{linea}");
    // Quien la llama la lleva en línea.
    assert_eq!(texto(&v, "lineas.0.llamada_desde.0.funcion"), "main");
    assert!(texto(&v, "estado").starts_with("terminado bien"));
    assert!(numero(&v, "observar.muestras") > 10.0);
    assert!(numero(&v, "equipo.nucleos") > 0.0);
}

#[test]
fn se_mira_mientras_corre_y_se_para() {
    let b = Banco::nuevo();
    let o = b.corre(&["observe", "--background", PRIMOS, "--", "400000000"]);
    let id = String::from_utf8(o.stdout.clone()).unwrap().trim().to_string();
    assert!(o.status.success() && id.starts_with("primos-"), "{}", mio(&o));
    let v = hasta_es_primo(|| b.json(&["look", &id, "--wait=0.7", "--asm=es_primo", "--format=json"]), "");
    assert_eq!(texto(&v, "estado"), "en marcha");
    let antes = numero(&v, "segundos");
    if ["objdump", "llvm-objdump"].iter().any(|o| Command::new(o).arg("--version").output().is_ok()) {
        let Json::Arr(i) = en(&v, "codigo_maquina.instrucciones") else { panic!() };
        assert!(i.iter().any(|i| texto(i, "instruccion").contains("div")), "{i:?}");
        assert!(i.iter().map(|i| numero(i, "porcentaje")).sum::<f64>() > 50.0);
    }
    // Sigue: la segunda vez ha pasado más tiempo, y con --last solo se ve el final.
    let v = b.json(&["look", "last", "--wait=0.3", "--last=0.2", "--format=json"]);
    assert!(numero(&v, "segundos") > antes);
    assert!(numero(&v, "ventana.dura_s") < 0.21);
    let todas = b.json(&["look", "all", "--format=json"]);
    assert_eq!(texto(&todas, "0.sesion"), id);
    let v = b.json(&["look", &id, "--stop", "--format=json"]);
    assert!(texto(&v, "estado").contains("SIGTERM"), "{}", texto(&v, "estado"));
    let pid = numero(&todas, "0.pid") as i32;
    let fin = Instant::now() + Duration::from_secs(5);
    // SAFETY: la señal 0 solo pregunta.
    while unsafe { libc::kill(pid, 0) } == 0 {
        assert!(Instant::now() < fin, "sigue vivo");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Con otros cuatro procesos en el mismo núcleo, el programa tarda en recibir turno. No por eso se
/// deja de saber por dónde va, ni cuenta como CPU lo que solo es esperar.
#[cfg(target_os = "linux")]
#[test]
fn sin_nucleo_libre_se_sigue_viendo() {
    let estado = fs::read_to_string("/proc/self/status").unwrap();
    let lista = estado.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
    let nucleo: String = lista.chars().take_while(char::is_ascii_digit).collect();
    let b = Banco::nuevo();
    let exe = b.compila(PRIMOS, "primos", &["--lines"]);
    let informe = b.0.path().join("informe.json").display().to_string();
    let mut otros: Vec<_> = (0..4).map(|_| Command::new("taskset").args(["-c", &nucleo, "sh", "-c", "while :; do :; done"]).spawn().unwrap()).collect();
    let o = Command::new("taskset")
        .args(["-c", &nucleo, env!("CARGO_BIN_EXE_osirc"), "observe"])
        .arg(&exe)
        .args(["--format=json", "-o", &informe, "--", "1000000"])
        .current_dir(raiz())
        .env("HOME", b.0.path())
        .env("XDG_CACHE_HOME", b.0.path())
        .output();
    for p in &mut otros {
        let _ = p.kill();
        let _ = p.wait();
    }
    let o = o.unwrap();
    assert!(o.status.success(), "{}", mio(&o));
    let v = parse(&fs::read_to_string(informe).unwrap()).unwrap();
    assert_eq!(texto(&v, "funciones.0.funcion"), "es_primo");
    assert!(numero(&v, "funciones.0.porcentaje") > 80.0);
    assert!(numero(&v, "nucleos_de_media") < 0.6, "{}", numero(&v, "nucleos_de_media"));
    assert!(texto(&v, "esperas.0.motivo").starts_with("listo"), "{}", texto(&v, "esperas.0.motivo"));
}

/// En gVisor, sobre el que corren algunas nubes, no hay `/proc/…/syscall`: se le pregunta al hilo dónde espera, y sigue esperando.
#[cfg(target_os = "linux")]
#[test]
fn donde_espera_aunque_no_lo_diga_el_sistema() {
    let b = Banco::nuevo();
    let c = |nombre: &str, texto: &str, opciones: &[&str]| {
        let sale = b.0.path().join(nombre).display().to_string();
        assert!(Command::new("clang").args(["-O1", "-pthread"]).args(opciones).args([&b.fichero(&format!("{nombre}.c"), texto), "-o", &sale]).status().unwrap().success());
        sale
    };
    let sin = c(
        "sin.so",
        "#define _GNU_SOURCE\n#include <errno.h>\n#include <fcntl.h>\n#include <string.h>\nint open(const char *p, int f, ...) {\n  size_t n = strlen(p);\n  if ((n > 8 && !strcmp(p + n - 8, \"/syscall\")) || (n > 10 && !strcmp(p + n - 10, \"/schedstat\"))) return errno = ENOENT, -1;\n  return openat(AT_FDCWD, p, f, 0600);\n}\n",
        &["-shared", "-fPIC"],
    );
    let programa = c(
        "p",
        "#include <pthread.h>\n#include <stdio.h>\n#include <time.h>\n#include <unistd.h>\nint t[2];\n__attribute__((noinline)) int espera_aqui(void) { char c = 0; int n = (int)read(t[0], &c, 1); return n * c; }\n__attribute__((noinline)) void trabaja(void) { for (clock_t f = clock() + CLOCKS_PER_SEC / 5; clock() < f;) ; }\nvoid *otro(void *x) { usleep(300000); struct timespec s = {1, 0}; while (nanosleep(&s, &s)) ; return write(t[1], \"7\", 1) == 1 ? x : 0; }\nint main(void) { pthread_t h; if (pipe(t)) return 1; pthread_create(&h, 0, otro, 0); trabaja(); int r = espera_aqui(); pthread_join(h, 0); printf(\"%c\\n\", r); return 0; }\n",
        &["-rdynamic"],
    );
    let informe = b.0.path().join("informe.json").display().to_string();
    let o = b.osirc().env("LD_PRELOAD", &sin).args(["observe", &programa, "--format=json", "-o", &informe]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout), "7\n", "{}", mio(&o));
    let texto_ = fs::read_to_string(informe).unwrap();
    let v = parse(&texto_).unwrap();
    let Json::Arr(esperas) = en(&v, "esperas") else { panic!("{texto_}") };
    // Un segundo largo del hilo principal, que antes se apuntaba donde trabajaba.
    let aqui = esperas.iter().map(|e| e.value.to_owned()).filter(|e| format!("{e:?}").contains("espera_aqui")).count();
    assert!(aqui > 0, "{texto_}");
    assert!(!esperas.iter().any(|e| format!("{:?}", e.value).contains("trabaja")), "{texto_}");
}

/// Un ejecutable puede tener dos tramos de código con un hueco en medio, donde no hay nada: así deja BOLT el Python que usan muchos. En la
/// pila hay números que caen en ese hueco, y mirar allí si son la vuelta de una llamada mataba al programa. Lo de cada tramo se ve.
#[cfg(target_os = "linux")]
#[test]
fn un_ejecutable_con_un_hueco_entre_su_codigo() {
    let b = Banco::nuevo();
    let sale = b.0.path().join("hueco").display().to_string();
    let fuente = b.fichero(
        "hueco.c",
        "#include <stdio.h>\n#include <time.h>\n__attribute__((noinline, section(\".lejos\"))) int lejos(volatile long *v) { int n = 0; for (clock_t f = clock() + CLOCKS_PER_SEC / 4; clock() < f;) n += v[7] != 0; return n; }\n__attribute__((noinline)) int cerca(volatile long *v) { int n = lejos(v); return n + (v[3] != 0); }\nint main(void) { volatile long v[256]; for (int i = 0; i < 256; ++i) v[i] = 0x900000 + i * 4096; printf(\"%d\\n\", cerca(v) > 0); return 0; }\n",
    );
    let c = Command::new("clang").args(["-g", "-O1", "-no-pie", "-fno-omit-frame-pointer", "-Wl,--section-start=.lejos=0xb00000", &fuente, "-o", &sale]).output().unwrap();
    assert!(c.status.success(), "{}", mio(&c));
    let informe = b.0.path().join("informe.json").display().to_string();
    let o = b.corre(&["observe", &sale, "--format=json", "-o", &informe]);
    assert_eq!(String::from_utf8_lossy(&o.stdout), "1\n", "{}", mio(&o));
    let v = parse(&fs::read_to_string(informe).unwrap()).unwrap();
    assert_eq!(texto(&v, "funciones.0.funcion"), "lejos");
    assert_eq!(texto(&v, "lineas.0.llamada_desde.0.funcion"), "cerca");
}

/// Las cuentas de una línea de la primera función.
fn cuenta(v: &Node, vista: &str, linea: usize) -> (f64, Node) {
    let camino = format!("{vista}cuentas.funciones.0.lineas");
    let Json::Arr(lineas) = en(v, &camino) else { panic!("{camino}") };
    let l = lineas.iter().find(|l| numero(l, "linea") as usize == linea).unwrap_or_else(|| panic!("falta la línea {linea}"));
    (numero(l, "veces"), l.clone())
}

/// Lo que hace `es_primo` de 0 a `n`: vueltas del bucle, suma de `%r` y cuántos son primos.
fn a_mano(n: u64) -> (u64, u64, u64) {
    let (mut vueltas, mut restos, mut primos) = (0, 0, 0);
    for x in 0..n {
        let (mut d, mut si) = (2, x >= 2);
        for _ in 0..x {
            let cabe = d * d <= x;
            vueltas += 1;
            restos += x % d;
            si &= !(cabe && x % d == 0);
            d += 1;
            if !(cabe && si) {
                break;
            }
        }
        primos += u64::from(si);
    }
    (vueltas, restos, primos)
}

#[test]
fn cuenta_cuantas_veces_pasa_y_con_que_valores() {
    let b = Banco::nuevo();
    let n = 3000;
    let (vueltas, restos, primos) = a_mano(n);
    let informe = b.0.path().join("i.json");
    let corre = |mas: &[&str]| {
        let mut a = vec!["observe", "--count=es_primo", "--format=json", "-o", informe.to_str().unwrap()];
        a.extend(mas);
        a.extend([PRIMOS, "--", "3000"]);
        let o = b.corre(&a);
        assert!(o.status.success(), "{}", mio(&o));
        let t = fs::read_to_string(&informe).unwrap();
        (o.stdout, parse(&t).unwrap_or_else(|e| panic!("{e:?}: {t}")))
    };
    let (salida, v) = corre(&[]);
    assert_eq!(String::from_utf8(salida).unwrap().trim_start_matches('0').trim(), primos.to_string());
    let (veces, bucle) = cuenta(&v, "", 12);
    assert_eq!((veces, numero(&bucle, "vueltas")), (n as f64, vueltas as f64));
    assert_eq!(numero(&bucle, "valores.%vale.se_cumple"), primos as f64);
    let (veces, resto) = cuenta(&v, "", 15);
    assert_eq!((veces, numero(&resto, "valores.%r.suma")), (vueltas as f64, restos as f64));
    let Json::Arr(reparto) = en(&resto, "valores.%r.reparto") else { panic!() };
    assert_eq!(reparto.iter().map(|g| numero(g, "veces")).sum::<f64>(), vueltas as f64);
    // Contar frena: decir ahí dónde se va el tiempo engañaría.
    let Json::Obj(campos) = &v.value else { panic!() };
    assert!(!campos.iter().any(|(k, _)| k.name == "lineas"));
    // Con hilos y varias ejecuciones, se suma todo.
    let (_, v) = corre(&["--threads=4", "--repeat=3"]);
    assert_eq!(cuenta(&v, "", 15).0, 3.0 * vueltas as f64);
    assert_eq!(numero(&cuenta(&v, "", 15).1, "valores.%r.suma"), 3.0 * restos as f64);
}

/// Cada filtro lleva su cuenta, aunque sean del mismo valor, y uno que no se puede comprobar se dice.
#[test]
fn los_filtros_cuentan_solo_lo_que_piden() {
    let b = Banco::nuevo();
    let v = b.observa(&["--count=es_primo:%r si %d < 10,es_primo:%r si %d >= 10.5,es_primo:%r si %cabe == 0,es_primo:%r", PRIMOS, "--", "1000"]);
    let (mut menos, mut mas, mut no_cabe, mut todos) = (0, 0, 0, 0);
    for x in 0..1000u64 {
        for d in (2..).take(x as usize) {
            let cabe = d * d <= x;
            (menos, mas, no_cabe, todos) = (menos + u64::from(d < 10), mas + u64::from(d > 10), no_cabe + u64::from(!cabe), todos + 1);
            if !cabe || x % d == 0 || x < 2 {
                break;
            }
        }
    }
    let Json::Obj(valores) = en(&cuenta(&v, "", 15).1, "valores").clone() else { panic!() };
    let salen: Vec<(&str, f64)> = valores.iter().map(|(k, v)| (k.name.as_str(), numero(v, "veces"))).collect();
    let van = [("%r si %d < 10", menos), ("%r si %d >= 10.5", mas), ("%r si %cabe == 0", no_cabe), ("%r", todos)];
    assert_eq!(salen, van.map(|(k, n)| (k, n as f64)));
    for (que, dice) in [
        ("es_primo:%r si %nada < 3", "«%nada» no existe todavía donde se toma %r"),
        ("es_primo:%d2 si %r < 3", "allí se puede usar %n, %dos, %k, %d, %v, %d2"),
        ("es_primo:%r si %d < tres", "necesita un número"),
        ("nada:%a/%b", "ninguna función «nada»"),
    ] {
        let o = b.corre(&["observe", &format!("--count={que}"), PRIMOS, "--", "10"]);
        assert!(!o.status.success() && mio(&o).contains(dice), "{que}: {}", mio(&o));
    }
}

/// Dos bibliotecas que cuentan, en el mismo proceso: cada una con lo suyo. Al recompilar una sin contar, su índice se va.
#[test]
fn varias_bibliotecas_cuentan_a_la_vez() {
    let b = Banco::nuevo();
    let compila = |nombre: &str, op: &str, mas: &[&str]| {
        let f = b.fichero(&format!("{nombre}.osir"), &format!("module prueba.{nombre} v1\nfn {nombre}<>(x: i64<wrap>) -> (y: i64<wrap>)\n{{\n  %m = i64.{op}<wrap>(0:i64<wrap>, x)\n  %z = i64.mul<wrap>(%m, 3:i64<wrap>)\n  return (%z)\n}}\n"));
        let sale = b.0.path().join(format!("lib{nombre}.so"));
        let o = b.osirc().args(["build-lib", &f, "-o"]).arg(&sale).args(mas).output().unwrap();
        assert!(o.status.success(), "{}", mio(&o));
        sale.display().to_string()
    };
    let (suma, resta) = (compila("suma", "add", &["--count=suma,suma:%m/x"]), compila("resta", "sub", &["--count=resta,resta:%m/x"]));
    let usa = b.fichero("usa.c", "#include <dlfcn.h>\n#include <stdio.h>\ntypedef long f(long);\nint main(int n, char **v) {\n  f *a = (f *)dlsym(dlopen(v[1], RTLD_NOW), \"suma\"), *b = (f *)dlsym(dlopen(v[2], RTLD_NOW), \"resta\");\n  long s = 0;\n  for (long i = 0; i < 4000; ++i) s += a(i) + (i < 3000 ? b(i) : 0);\n  printf(\"%ld\\n\", s);\n  return 0;\n}\n");
    let exe = b.0.path().join("usa").display().to_string();
    assert!(Command::new("clang").args(["-O1", &usa, "-o", &exe, "-ldl"]).status().unwrap().success());
    let v = b.observa(&[&exe, "--", &suma, &resta]);
    let Json::Arr(funciones) = en(&v, "cuentas.funciones") else { panic!() };
    let mut salen: Vec<(&str, f64, f64, f64)> = funciones.iter().map(|f| {
        let l = |n: usize| { let Json::Arr(l) = en(f, "lineas") else { panic!() }; l.iter().find(|l| numero(l, "linea") as usize == n).unwrap() };
        (texto(f, "funcion"), numero(l(4), "veces"), numero(l(5), "valores.%z.menor"), numero(l(5), "valores.%z.mayor"))
    }).collect();
    salen.sort_by(|a, b| a.0.cmp(b.0));
    assert_eq!(salen, [("resta", 3000.0, -8997.0, 0.0), ("suma", 4000.0, 0.0, 11997.0)]);
    // De los pares, los negativos van aparte.
    let t = mio(&b.corre(&["observe", &exe, "--", &suma, &resta]));
    assert!(t.contains("(de −2047 a −1024 / 1024–2047): 34 %") && t.contains("(2048–4095 / 2048–4095): 49 %"), "{t}");
    let indice = format!("{suma}.counts");
    assert!(Path::new(&indice).exists());
    compila("suma", "add", &[]);
    assert!(!Path::new(&indice).exists());
}

/// Lo que cuenta un kernel de la GPU, frente a lo que cuenta el mismo programa en la CPU. Cambian dos cosas (spec/observe.md): los más repetidos no se
/// apuntan, y un extremo que no cabe en 32 bits sale con un error menor que 2^32. Las sumas de reales van en `f32`.
#[test]
fn contar_en_la_gpu_da_lo_mismo_que_en_la_cpu() {
    let b = Banco::nuevo();
    let informe = b.0.path().join("i.json");
    let que = "--count=varios:%grande,varios:%tres,varios:%r,varios:%raiz,varios:%inv,varios:%si,varios:%par/%i,varios:%signo si %i < 100,varios:%raiz si %r >= 12.5,varios:%signo/%par,varios:%par,varios:%j,varios";
    let corre = |target: &str| {
        let o = b.osirc().args(["observe", target, "--threads=4", que, "--format=json", "-o", informe.to_str().unwrap(), "examples/observa/en_la_gpu.osir"])
            .env("OSIR_GPU_PERCENT", "100").output().unwrap();
        assert!(o.status.success(), "{}", mio(&o));
        parse(&fs::read_to_string(&informe).unwrap()).unwrap()
    };
    let (cpu, gpu) = (corre("--target=cpu"), corre("--target=auto"));
    let lineas = |v: &Node| {
        let Json::Arr(l) = en(v, "cuentas.funciones.0.lineas") else { panic!() };
        l.clone()
    };
    let (a, b) = (lineas(&cpu), lineas(&gpu));
    assert_eq!(a.len(), b.len());
    // En la GPU los más repetidos no se apuntan: si están, es que aquí no hay y ha corrido en la CPU.
    let repetidos = |l: &[Node]| l.iter().any(|l| matches!(en(l, "valores"), Json::Obj(v) if v.iter().any(|(k, v)| k.name == "%par" && matches!(en(v, "mas_repetidos"), Json::Arr(r) if !r.is_empty()))));
    assert!(repetidos(&a));
    if repetidos(&b) {
        eprintln!("sin GPU: no se puede comparar");
        return;
    }
    let mut valores = 0;
    for (a, b) in a.iter().zip(&b) {
        assert_eq!((numero(a, "linea"), numero(a, "veces")), (numero(b, "linea"), numero(b, "veces")));
        for que in ["valores", "pares"] {
            let (Json::Obj(va), Json::Obj(vb)) = (en(a, que), en(b, que)) else { panic!() };
            for ((k, a), (kb, b)) in va.iter().zip(vb) {
                assert_eq!(k.name, kb.name);
                compara(&k.name, a, b);
                valores += 1;
            }
        }
    }
    assert!(valores >= 24, "{valores}");
}

/// Dos valores contados, campo a campo.
fn compara(quien: &str, a: &Node, b: &Node) {
    match (&a.value, &b.value) {
        (Json::Obj(x), Json::Obj(y)) => {
            let nombres = |o: &[(osir_plan::json::Key, Node)]| o.iter().map(|(k, _)| k.name.clone()).filter(|k| k != "mas_repetidos").collect::<Vec<_>>();
            assert_eq!(nombres(x), nombres(y), "{quien}");
            for (k, a) in x.iter().filter(|(k, _)| k.name != "mas_repetidos") {
                compara(&format!("{quien}.{}", k.name), a, &y.iter().find(|(o, _)| o.name == k.name).unwrap().1);
            }
        }
        (Json::Arr(x), Json::Arr(y)) => {
            assert_eq!(x.len(), y.len(), "{quien}");
            x.iter().zip(y).enumerate().for_each(|(i, (a, b))| compara(&format!("{quien}.{i}"), a, b));
        }
        (Json::Num(x), Json::Num(y)) => {
            let (x, y) = (x.parse::<f64>().unwrap(), y.parse::<f64>().unwrap());
            let extremo = ["menor", "mayor", "desde", "hasta"].iter().any(|k| quien.ends_with(k)) && x.abs() >= 2147483647.0;
            let cabe = if extremo { 4294967296.0 } else if quien.ends_with("suma") || quien.ends_with("media") { x.abs() * 1e-4 } else { 0.0 };
            assert!((x - y).abs() <= cabe, "{quien}: {x} en la CPU y {y} en la GPU");
        }
        _ => assert_eq!(format!("{:?}", a.value), format!("{:?}", b.value), "{quien}"),
    }
}

#[test]
fn se_elige_que_contar() {
    let b = Banco::nuevo();
    let texto = |que: &str| mio(&b.corre(&["observe", &format!("--count={que}"), PRIMOS, "--", "500"]));
    let un_valor = texto("es_primo:%r");
    assert!(un_valor.contains(" 15 | %r = ") && un_valor.contains("%r: de 0 a ") && !un_valor.contains(" 14 | "), "{un_valor}");
    let unas_lineas = texto("primos.osir:14-15,cuenta");
    assert!(unas_lineas.contains(" 14 | ") && unas_lineas.contains("[500 vueltas, 500 de media]") && !unas_lineas.contains(" 16 | "), "{unas_lineas}");
    for (que, dice) in [("es_prim", "ninguna función «es_prim»; hay es_primo"), ("es_primo:%z", "ningún valor «z»"), ("4", "la línea 4 no tiene nada"), ("a:", "se pide, separado por comas")] {
        let t = texto(que);
        assert!(t.contains(dice), "{que}: {t}");
    }
    let o = b.corre(&["observe", "--count=all", "/bin/ls"]);
    assert!(!o.status.success() && mio(&o).contains("hace falta el .osir"), "{}", mio(&o));
}

#[test]
fn varias_ejecuciones_cortas_se_suman() {
    let b = Banco::nuevo();
    let una = b.json(&["observe", "--repeat=1", "--stdout=/dev/null", "--format=json", "-o", "/dev/stdout", PRIMOS, "--", "300000"]);
    let o = b.corre(&["observe", "--repeat=12", "--format=json", "-o", "/dev/stdout", PRIMOS, "--", "300000"]);
    let v = parse(&String::from_utf8_lossy(&o.stdout)).unwrap_or_else(|e| panic!("{e:?} {}", mio(&o)));
    assert_eq!((numero(&una, "ejecuciones"), numero(&v, "ejecuciones")), (1.0, 12.0));
    // Con el equipo ocupado, alguna puede acabar antes de la primera mirada.
    let vistas = 12.0 - numero(&v, "sin_mirar");
    assert!(vistas >= 1.0 && numero(&v, "observar.muestras") >= vistas);
    assert_eq!(texto(&v, "funciones.0.funcion"), "es_primo");
    assert!(texto(&v, "estado").starts_with("terminado bien"));
    assert!(numero(&v, "entre_s.0") <= numero(&v, "segundos") && numero(&v, "segundos") <= numero(&v, "entre_s.1"));
    // Parada a mitad, no empieza otra.
    let o = b.corre(&["observe", "--background", "--repeat=1000", PRIMOS, "--", "3000000"]);
    let id = String::from_utf8(o.stdout).unwrap().trim().to_string();
    let v = b.json(&["look", &id, "--wait=0.3", "--format=json"]);
    assert_eq!(texto(&v, "estado"), "en marcha, de 1000");
    b.corre(&["look", &id, "--stop"]);
    let cuantas = || b.json(&["look", &id, "--format=json"]);
    let v = cuantas();
    assert!(texto(&v, "estado").contains("SIGTERM") || texto(&v, "estado").starts_with("terminado"), "{}", texto(&v, "estado"));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(numero(&cuantas(), "ejecuciones"), numero(&v, "ejecuciones"));
}

#[test]
fn una_rotura_dice_donde() {
    let b = Banco::nuevo();
    let roto = b.fichero(
        "roto.osir",
        "module prueba.roto v1\n\n@noinline\nfn hondo<>(a: u64<wrap>, b: u64<wrap>) -> (v: u64<trap>)\n{\n  %x = cast<u64<trap>>(a)\n  %y = cast<u64<trap>>(b)\n  %v = u64.sub<trap>(%x, %y)\n  return (%v)\n}\n\nfn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)\n{\n  %v = call hondo<>(argi[0:u64<wrap>], argi[1:u64<wrap>])\n  %w = cast<u32<wrap>>(%v)\n  return (%w, sa, w)\n}\n".replace("@noinline\n", "").as_str(),
    );
    let informe = b.0.path().join("informe.json").display().to_string();
    let o = b.corre(&["observe", &roto, "--format=json", "-o", &informe]);
    assert!(o.status.code().unwrap() > 128, "{:?} {}", o.status, mio(&o));
    let v = parse(&fs::read_to_string(&informe).unwrap()).unwrap();
    assert!(texto(&v, "rotura.motivo").contains("una comprobación de OSIR"), "{}", texto(&v, "rotura.motivo"));
    assert_eq!((texto(&v, "rotura.pila.0.funcion"), numero(&v, "rotura.pila.0.linea")), ("main", 13.0));
    // Con dos comprobaciones en la misma función no se sabe cuál fue: se dice, en vez de dar una línea.
    let dos = fs::read_to_string(&roto).unwrap().replace("cast<u32<wrap>>(%v)", "cast<u32<wrap>>(%u)").replace("  %w = ", "  %u = u64.sub<trap>(%v, 1:u64<trap>)\n  %w = ");
    let dos = b.fichero("dos.osir", &dos);
    assert!(!b.corre(&["observe", &dos, "--format=json", "-o", &informe]).status.success());
    let v = parse(&fs::read_to_string(&informe).unwrap()).unwrap();
    assert_eq!(texto(&v, "rotura.pila.0.funcion"), "main");
    assert!(texto(&v, "rotura.pila.0.texto").starts_with("una de sus comprobaciones") && !format!("{:?}", en(&v, "rotura.pila.0")).contains("linea"), "{v:?}");
}

#[test]
fn compara_una_funcion_en_osir_y_en_binario() {
    let b = Banco::nuevo();
    let c = "#include <stdint.h>\nuint64_t es_primo(uint64_t n) {\n  if (n < 4) return n >= 2;\n  if (n % 2 == 0 || n % 3 == 0) return 0;\n  for (uint64_t d = 5; d * d <= n; d += 6) if (n % d == 0 || n % (d + 2) == 0) return 0;\n  return 1;\n}\n";
    let fuente = b.fichero("es_primo.c", c);
    let objeto = b.0.path().join("es_primo.o").display().to_string();
    assert!(Command::new("clang").args(["-O2", "-fPIC", "-c", &fuente, "-o", &objeto]).status().unwrap().success());
    for con in [OTRA, &objeto, &fuente] {
        let v = b.json(&["compare", PRIMOS, "--function=es_primo", &format!("--with={con}"), "--rounds=6", "--format=json", "--", "200000"]);
        assert_eq!(en(&v, "misma_salida"), &Json::Bool(true), "{con}");
        // Con el equipo cargado el tiempo baila; lo que gasta, mucho menos.
        assert!(numero(&v, "gasta_veces") < 0.95, "{con}: {}", numero(&v, "gasta_veces"));
        assert_eq!(numero(&v, "rondas"), 6.0);
        assert_ne!(texto(&v, "veredicto"), "mas_lenta");
    }
    let o = b.corre(&["compare", PRIMOS, "--function=es_primo"]);
    let t = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(t.contains("uint64_t es_primo(uint64_t n);") && t.contains("define i64 @es_primo(i64 %n)"), "{t}");
}

#[test]
fn una_alternativa_que_no_da_lo_mismo_no_vale() {
    let b = Banco::nuevo();
    let mal = b.fichero("mal.ll", "define i64 @es_primo(i64 %n) {\n  %r = call i64 @ayuda(i64 %n)\n  ret i64 %r\n}\ndefine i64 @ayuda(i64 %n) {\n  %r = and i64 %n, 1\n  ret i64 %r\n}\ndefine i64 @cuenta(i64 %n) {\n  ret i64 0\n}\n");
    let args = ["compare", PRIMOS, "--function=es_primo", &format!("--with={mal}"), "--rounds=1", "--format=json", "--", "1000"];
    let v = b.json(&args);
    assert_eq!((en(&v, "misma_salida"), texto(&v, "veredicto")), (&Json::Bool(false), "no_vale"));
    assert_eq!(b.corre(&args).status.code(), Some(1));
    // Y una que se rompe tampoco.
    let peor = b.fichero("peor.c", "unsigned long es_primo(unsigned long n) { __builtin_trap(); }\n");
    let o = b.corre(&["compare", PRIMOS, "--function=es_primo", &format!("--with={peor}"), "--", "1000"]);
    assert!(String::from_utf8_lossy(&o.stdout).starts_with("NO VALE") && o.status.code() == Some(1), "{}", mio(&o));
    for (que, dice) in [("--function=nada", "no define «fn nada»"), ("--function=cuenta", "no define «fn cuenta»")] {
        let o = b.corre(&["compare", PRIMOS, que, &format!("--with={OTRA}"), "--", "1000"]);
        assert!(!o.status.success() && mio(&o).contains(dice), "{que}: {}", mio(&o));
    }
}

#[test]
fn compara_dos_ejecutables_y_una_sesion() {
    let b = Banco::nuevo();
    let uno = b.compila(PRIMOS, "uno", &[]);
    let v = b.json(&["compare", uno.to_str().unwrap(), &format!("--with={}", uno.display()), "--rounds=6", "--format=json", "--", "20000"]);
    assert_eq!(en(&v, "misma_salida"), &Json::Bool(true));
    // Un ejecutable enlazado no deja cambiar una sola función.
    let o = b.corre(&["compare", uno.to_str().unwrap(), "--function=es_primo", &format!("--with={OTRA}"), "--", "1000"]);
    assert!(mio(&o).contains("hace falta el programa en .osir"), "{}", mio(&o));
    // Una sesión repite su orden: programa, argumentos y fuente.
    assert!(b.corre(&["observe", PRIMOS, "--", "200000"]).status.success());
    let v = b.json(&["compare", "last", "--function=es_primo", &format!("--with={OTRA}"), "--rounds=6", "--format=json"]);
    assert_eq!(en(&v, "misma_salida"), &Json::Bool(true));
    assert!(numero(&v, "gasta_veces") < 0.95);
}

#[test]
fn compara_lo_que_escribe_y_deja_los_ficheros_como_estaban() {
    let b = Banco::nuevo();
    // No escribe encima de lo que ya hay, como hace `lz4`.
    let guion = |nombre: &str, dice: &str| {
        let p = b.fichero(nombre, &format!("#!/bin/sh\n[ -e \"$1\" ] && exit 7\necho {dice} > \"$1\"\n"));
        fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        p
    };
    let (uno, otro, distinto) = (guion("uno", "hola"), guion("otro", "hola"), guion("distinto", "adiós"));
    let sale = b.fichero("sale", "lo que ya había");
    let nuevo = b.0.path().join("nuevo").display().to_string();
    let compara = |con: &str, sale: &str| b.corre(&["compare", &uno, &format!("--with={con}"), &format!("--outputs={sale}"), "--rounds=2", "--format=json", "--", sale]);
    for (con, donde, igual) in [(&otro, &sale, true), (&otro, &nuevo, true), (&distinto, &sale, false)] {
        let o = compara(con, donde);
        let v = parse(&String::from_utf8_lossy(&o.stdout)).unwrap_or_else(|e| panic!("{e:?} {}", mio(&o)));
        assert_eq!(en(&v, "misma_salida"), &Json::Bool(igual), "{con}");
        assert_eq!(numero(&v, "rondas"), 2.0);
        assert_eq!(fs::read_to_string(&sale).unwrap(), "lo que ya había");
        assert!(!Path::new(&nuevo).exists());
    }
    // Sin decir qué escribe, la segunda vez falla: se dice, no se mide.
    let o = b.corre(&["compare", &uno, &format!("--with={otro}"), "--rounds=2", "--", &nuevo]);
    assert!(!o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
    assert_eq!(fs::read_dir(b.0.path()).unwrap().filter(|f| f.as_ref().unwrap().file_name().to_string_lossy().contains(".osirc-")).count(), 0);
}

#[test]
fn compara_una_funcion_de_una_biblioteca() {
    let b = Banco::nuevo();
    let lib = b.fichero("lib.osir", "module prueba.lib v1\nfn doble<>(x: u64<wrap>) -> (y: u64<wrap>)\n{\n  %y = u64.add<wrap>(x, x)\n  return (%y)\n}\n");
    let otra = b.fichero("doble.s", if cfg!(target_arch = "aarch64") {
        if cfg!(target_os = "macos") { ".globl _doble\n.p2align 2\n_doble:\n  lsl x0, x0, #1\n  ret\n" } else { ".globl doble\n.type doble, %function\ndoble:\n  lsl x0, x0, #1\n  ret\n" }
    } else if cfg!(target_os = "macos") {
        ".globl _doble\n_doble:\n  lea (%rdi,%rdi), %rax\n  ret\n"
    } else {
        ".globl doble\n.type doble, @function\ndoble:\n  lea (%rdi,%rdi), %rax\n  ret\n"
    });
    let usa = b.fichero("usa.c", "#include <dlfcn.h>\n#include <stdio.h>\nint main(int n, char **v) {\n  void *l = dlopen(v[1], RTLD_NOW);\n  if (!l) { puts(dlerror()); return 3; }\n  unsigned long (*f)(unsigned long) = (unsigned long (*)(unsigned long))dlsym(l, \"doble\"), s = 0;\n  for (unsigned long i = 0; i < 3000000; ++i) s += f(i);\n  printf(\"%lu\\n\", s);\n  return 0;\n}\n");
    let exe = b.0.path().join("usa").display().to_string();
    assert!(Command::new("clang").args(["-O2", &usa, "-o", &exe, "-ldl"]).status().unwrap().success());
    let v = b.json(&["compare", &lib, "--function=doble", &format!("--with={otra}"), "--rounds=2", "--format=json", "--", &exe, "{}"]);
    assert_eq!(en(&v, "misma_salida"), &Json::Bool(true));
    assert_eq!(texto(&v, "veredicto"), "pocas_rondas");
}

#[test]
fn lo_que_no_se_puede_observar_se_dice() {
    let b = Banco::nuevo();
    let o = b.corre(&["observe", "/no/existe"]);
    assert!(!o.status.success() && mio(&o).contains("no existe"), "{}", mio(&o));
    let o = b.corre(&["look", "last"]);
    assert!(mio(&o).contains("no hay ninguna sesión"), "{}", mio(&o));
    if cfg!(target_os = "macos") {
        let o = b.corre(&["observe", "/bin/ls"]);
        assert!(o.status.code() == Some(1) && mio(&o).contains("no ha cargado el observador"), "{}", mio(&o));
    }
    for (args, dice) in [
        (&["compare", PRIMOS][..], "Falta --with"),
        (&["build-exe", PRIMOS, "--observe", "--lines"], "no se combina"),
        (&["build-exe", PRIMOS, "--replace=es_primo"], "FUNCIÓN:FICHERO"),
        (&["observe", PRIMOS, "--period-us=nada"], "número positivo"),
        (&["observe", "no_existe.py"], "no existe el programa no_existe.py"),
        (&["observe", "guion.py", "--count=f"], "hace falta el .osir"),
    ] {
        let o = b.corre(args);
        assert!(!o.status.success() && mio(&o).contains(dice), "{args:?}: {}", mio(&o));
    }
}

#[test]
fn un_programa_con_hilos_y_entrada_da_lo_mismo_observado() {
    let b = Banco::nuevo();
    let exe = b.compila("examples/bloques.osir", "bloques", &["--threads=4", "--lines"]);
    let dato = b.fichero("dato", &"una línea cualquiera\n".repeat(400_000));
    let sin = Command::new(&exe).stdin(fs::File::open(&dato).unwrap()).output().unwrap();
    let con = b.corre(&["observe", exe.to_str().unwrap(), &format!("--stdin={dato}"), "--period-us=200", "--format=json"]);
    assert!(sin.status.success() && con.status.success(), "{}", mio(&con));
    assert!(sin.stdout == con.stdout);
    let v = parse(mio(&con).trim()).unwrap();
    assert!(texto(&v, "estado").starts_with("terminado bien"));
}

/// Hilos que trabajan unos milisegundos y se duermen: lo que se les apunta es lo que han gastado, y donde.
#[test]
fn los_hilos_que_trabajan_a_ratos_salen_con_lo_que_gastan() {
    let b = Banco::nuevo();
    let fuente = fs::read_to_string(raiz().join("examples/bloques.osir")).unwrap();
    let lento = "    %x0 = cast<u64<wrap>>(%c)\n    %x = theta_while(max = 400:u64<wrap>, init = %x0) |%q, %v| {\n      %v1 = u64.mul<wrap>(%v, 6364136223846793005:u64<wrap>)\n      %v2 = u64.xor(%v1, %q)\n      yield (continue = true, next_acc = %v2)\n    }\n    %pico = cast<u8<wrap>>(%x)\n    %r = select(%letra, %m, %pico)\n";
    let fuente = fuente.replace("    %r = select(%letra, %m, %c)\n", lento);
    let exe = b.compila(&b.fichero("ratos.osir", &fuente), "ratos", &["--threads=4", "--lines"]);
    let dato = b.fichero("dato", &"una línea cualquiera\n".repeat(400_000));
    let o = b.corre(&["observe", exe.to_str().unwrap(), &format!("--stdin={dato}"), "--stdout=/dev/null", "--repeat=3", "--format=json"]);
    let v = parse(mio(&o).trim()).unwrap();
    let explican = numero(&v, "observar.explican_porcentaje_de_la_cpu");
    assert!((60.0..=125.0).contains(&explican), "{explican}: {}", mio(&o));
    assert_eq!(texto(&v, "funciones.0.funcion"), "trabaja");
    assert!(numero(&v, "funciones.0.porcentaje") > 60.0, "{}", mio(&o));
}

/// Un Python con las líneas que se saben leer (3.12 a 3.15), si lo hay. En macOS, el del sistema no deja cargar el observador.
fn python() -> Option<String> {
    ["python3", "python3.12", "python3.13", "python3.14", "python3.15", "/opt/homebrew/bin/python3.13"].into_iter().find_map(|p| {
        let o = Command::new(p).args(["-c", "import ctypes, sys; print(3 << 8 | 12 <= sys.hexversion >> 16 <= 3 << 8 | 15, sys.executable)"]).output().ok()?;
        String::from_utf8_lossy(&o.stdout).trim().strip_prefix("True ").map(str::to_string)
    })
}

const DESDE_PYTHON: &str = r#"import ctypes, sys, threading, time
lib = ctypes.CDLL(sys.argv[1])
lib.vueltas.restype, lib.vueltas.argtypes = ctypes.c_uint64, [ctypes.c_uint64]
gasta = {"en_python": 0, "en_osir": 0}
def en_python(n):
    total = 0
    for i in range(n):
        total += i * i
    return total
def en_osir(n):
    return lib.vueltas(n)
def mide(f, n):
    de = time.thread_time()
    f(n)
    gasta[f.__name__] += time.thread_time() - de
def espera():
    time.sleep(0.5)
otro = threading.Thread(target=espera)
otro.start()
fin = time.time() + 1.5
while time.time() < fin:
    mide(en_python, 200000)
    mide(en_osir, 8000000)
otro.join()
pelean = [threading.Thread(target=lambda: [mide(en_python, 200000) for _ in range(8)]) for _ in range(2)]
[h.start() for h in pelean]
[h.join() for h in pelean]
print(gasta["en_python"], gasta["en_osir"])
if len(sys.argv) > 2:
    lib.vueltas(int(sys.argv[2]))
"#;

/// De un programa en Python salen sus líneas, lo que llaman por debajo en OSIR, y el reparto que él mismo mide.
#[test]
fn las_lineas_de_un_programa_en_python() {
    let Some(python) = python() else {
        eprintln!("[skip] sin Python 3.12 a 3.15");
        return;
    };
    let b = Banco::nuevo();
    let lib = b.fichero(
        "vueltas.osir",
        "module prueba.vueltas v1\nfn vueltas<>(n: u64<wrap>) -> (y: u64<wrap>)\n{\n  %t = cast<u64<trap>>(n)\n  %z = u64.sub<trap>(999999999:u64<trap>, %t)\n  %o = cast<u64<wrap>>(%z)\n  %y = theta_while(max = n, init = %o) |%i, %a| {\n    %b = u64.mul<wrap>(%a, 6364136223846793005:u64<wrap>)\n    %c = u64.shr<wrap>(%b, 7:u64<wrap>)\n    %d = u64.xor(%c, %i)\n    yield (continue = true, next_acc = %d)\n  }\n  return (%y)\n}\n",
    );
    let so = b.0.path().join("libvueltas.so").display().to_string();
    let o = b.corre(&["build-lib", "--lines", &lib, "-o", &so]);
    assert!(o.status.success(), "{}", mio(&o));
    let guion = b.fichero("desde_pythón.py", DESDE_PYTHON);
    let informe = b.0.path().join("informe.json").display().to_string();
    let mira = |mas: &[&str]| {
        let o = b.corre(&[&["observe", "--format=json", "--top=60", "-o", &informe, &python, "--", &guion, &so], mas].concat());
        (parse(&fs::read_to_string(&informe).unwrap()).unwrap(), o)
    };
    let (v, o) = mira(&[]);
    assert!(o.status.success(), "{}", mio(&o));
    let Json::Arr(lineas) = en(&v, "lineas") else { panic!("{v:?}") };
    let de = |f: &str| lineas.iter().filter(|l| texto(l, "funcion") == f).map(|l| numero(l, "segundos_cpu")).sum::<f64>();
    let suyo: Vec<f64> = String::from_utf8_lossy(&o.stdout).split_whitespace().map(|x| x.parse().unwrap()).collect();
    // Son unos cientos de muestras: el total cuadra y el reparto baila unos puntos.
    let (dice, visto) = (suyo[0] + suyo[1], de("en_python") + de("vueltas"));
    assert!((dice - visto).abs() < 0.15 * dice, "él dice {dice} s, y se ven {visto}: {v:?}");
    let (dice, visto) = (100.0 * suyo[0] / dice, 100.0 * de("en_python") / visto);
    assert!((dice - visto).abs() < 18.0, "él dice {dice} %, y se ve {visto} %: {v:?}");
    let osir = lineas.iter().find(|l| texto(l, "funcion") == "vueltas").unwrap();
    assert!(texto(osir, "fichero").ends_with("vueltas.osir"), "{osir:?}");
    assert_eq!((texto(osir, "llamada_desde.0.funcion"), texto(osir, "llamada_desde.0.donde")), ("en_osir", "desde_pythón.py:11"));
    let suya = lineas.iter().find(|l| texto(l, "funcion") == "en_python").unwrap();
    assert!(texto(suya, "fichero").ends_with("/desde_pythón.py"), "{suya:?}");
    assert!([(7.0, "for i in range(n):"), (8.0, "total += i * i")].contains(&(numero(suya, "linea"), texto(suya, "texto"))), "{suya:?}");
    let Json::Arr(esperas) = en(&v, "esperas") else { panic!("{v:?}") };
    let duerme = |e: &Node| texto(e, "funcion") == "espera" && numero(e, "linea") == 17.0 && texto(e, "motivo") == "dormido a propósito";
    assert!(esperas.iter().any(duerme), "{esperas:?}");
    let pelea = |e: &Node| texto(e, "funcion") == "en_python" && texto(e, "motivo") == "espera a que otro hilo suelte Python (GIL)";
    assert!(esperas.iter().any(pelea), "{esperas:?}");
    // También se le puede dar el guion a secas.
    if !b.corre(&["observe", "--format=json", "-o", &informe, &guion, "--", &so]).status.success() {
        panic!("{}", fs::read_to_string(&informe).unwrap_or_default());
    }
    assert!(fs::read_to_string(&informe).unwrap().contains("desde_pythón.py"));
    // Si la biblioteca se rompe, se dice desde qué línea de Python se la llamó.
    let (v, o) = mira(&["1000000000"]);
    assert!(!o.status.success());
    let Json::Arr(pila) = en(&v, "rotura.pila") else { panic!("{v:?}") };
    let pila: Vec<(&str, f64)> = pila.iter().map(|m| (texto(m, "funcion"), numero(m, "linea"))).collect();
    assert_eq!(pila, [("vueltas", 5.0), ("<module>", 30.0)]);
}

#[test]
fn el_agente_lo_usa_por_mcp() {
    let b = Banco::nuevo();
    let mut p = b.osirc().arg("mcp").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let (mut entra, mut sale) = (p.stdin.take().unwrap(), BufReader::new(p.stdout.take().unwrap()));
    let mut pide = |m: String| {
        writeln!(entra, "{m}").unwrap();
        let mut l = String::new();
        sale.read_line(&mut l).unwrap();
        parse(l.trim()).unwrap()
    };
    let v = pide(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#.into());
    assert_eq!(texto(&v, "result.serverInfo.name"), "osirc");
    let usa = |h: &str, a: String| format!(r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"{h}","arguments":{a}}}}}"#);
    let v = pide(usa("osir_observa", format!(r#"{{"programa":"{PRIMOS}","argumentos":["400000000"],"espera_s":0.4}}"#)));
    let id = texto(&v, "result.structuredContent.sesion").to_string();
    let v = hasta_es_primo(|| pide(usa("osir_mira", format!(r#"{{"sesion":"{id}","ultimos_s":0.2,"espera_s":0.2}}"#))), "result.structuredContent.vista.");
    assert!(texto(&v, "result.content.0.text").contains("DÓNDE SE VA LA CPU"));
    let v = pide(usa("osir_para", format!(r#"{{"sesion":"{id}"}}"#)));
    assert!(texto(&v, "result.content.0.text").contains("SIGTERM"));
    let v = pide(usa("osir_compara", format!(r#"{{"actual":"{id}","alternativa":"{OTRA}","funcion":"es_primo","argumentos":["100000"],"rondas":2}}"#)));
    assert_eq!(en(&v, "result.structuredContent.misma_salida"), &Json::Bool(true));
    // Se puede elegir dónde queda lo que escribe.
    let sale = b.0.path().join("sale").display().to_string();
    let v = pide(usa("osir_observa", format!(r#"{{"programa":"{PRIMOS}","argumentos":["20000"],"veces":5,"espera_s":30,"salida":"{sale}"}}"#)));
    assert_eq!(numero(&v, "result.structuredContent.vista.ejecuciones"), 5.0);
    assert_eq!(texto(&v, "result.structuredContent.salida"), "0000000000000002262\n");
    assert_eq!(fs::read_to_string(&sale).unwrap(), "0000000000000002262\n");
    // Cuenta mientras corre, y al pararlo lo contado sigue ahí.
    let v = pide(usa("osir_observa", format!(r#"{{"programa":"{PRIMOS}","argumentos":["400000000"],"cuenta":["es_primo:%r"],"espera_s":0.3}}"#)));
    let id = texto(&v, "result.structuredContent.sesion").to_string();
    let mut mira = || cuenta(&pide(usa("osir_mira", format!(r#"{{"sesion":"{id}","espera_s":0.2}}"#))), "result.structuredContent.vista.", 15).0;
    let tope = Instant::now() + Duration::from_secs(30);
    let mut antes = mira();
    while antes == 0.0 && Instant::now() < tope {
        antes = mira();
    }
    assert!(antes > 0.0 && mira() > antes);
    pide(usa("osir_para", format!(r#"{{"sesion":"{id}"}}"#)));
    let v = pide(usa("osir_mira", format!(r#"{{"sesion":"{id}"}}"#)));
    assert!(cuenta(&v, "result.structuredContent.vista.", 15).0 > antes);
    // Contar no es parte del programa: al compararlo se usa el de siempre.
    let v = pide(usa("osir_compara", format!(r#"{{"actual":"{id}","alternativa":"{OTRA}","funcion":"es_primo","argumentos":["1000"],"rondas":1}}"#)));
    assert_eq!(en(&v, "result.structuredContent.misma_salida"), &Json::Bool(true));
    let v = pide(usa("osir_equipo", "{}".into()));
    assert!(numero(&v, "result.structuredContent.nucleos") >= 1.0);
    drop(entra);
    assert!(p.wait().unwrap().success());
}

/// El otro equipo es otro `osirc mcp` con su propia carpeta: sus sesiones y sus ficheros no son los de aquí.
#[test]
fn el_agente_lo_usa_en_otro_equipo() {
    let (b, alli) = (Banco::nuevo(), Banco::nuevo());
    let mut p = b.osirc().arg("mcp").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let (mut entra, mut sale) = (p.stdin.take().unwrap(), BufReader::new(p.stdout.take().unwrap()));
    let mut usa = |h: &str, a: String| {
        writeln!(entra, r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"{h}","arguments":{a}}}}}"#).unwrap();
        let mut l = String::new();
        sale.read_line(&mut l).unwrap();
        parse(l.trim()).unwrap()
    };
    let casa = alli.0.path().display().to_string();
    // La primera línea no es un mensaje, como el saludo de muchos equipos.
    let equipo = format!("echo Bienvenido; echo $$ >> {casa}/abiertas; HOME={casa} XDG_CACHE_HOME={casa}/cache {} mcp", env!("CARGO_BIN_EXE_osirc"));
    let v = usa("osir_envia", format!(r#"{{"equipo":"{equipo}","ficheros":["{PRIMOS}","{OTRA}"],"a":"{casa}/x"}}"#));
    let mandado = texto(&v, "result.structuredContent.ficheros.0.ruta").to_string();
    assert!(mandado.ends_with("/x/primos.osir"), "{mandado}");
    assert_eq!(fs::read(&mandado).unwrap(), fs::read(raiz().join(PRIMOS)).unwrap());
    let v = usa("osir_observa", format!(r#"{{"equipo":"{equipo}","programa":"{mandado}","argumentos":["20000"],"espera_s":30}}"#));
    let id = texto(&v, "result.structuredContent.sesion").to_string();
    assert_eq!(texto(&v, "result.structuredContent.salida"), "0000000000000002262\n");
    assert!(texto(&usa("osir_mira", format!(r#"{{"equipo":"{equipo}","sesion":"{id}"}}"#)), "result.content.0.text").contains(&id));
    // Aquí esa sesión no existe, y allí sí.
    let v = usa("osir_mira", format!(r#"{{"sesion":"{id}"}}"#));
    assert_eq!(en(&v, "result.isError"), &Json::Bool(true));
    let otra = format!("{casa}/x/{}", OTRA.rsplit('/').next().unwrap());
    let v = usa("osir_compara", format!(r#"{{"equipo":"{equipo}","actual":"{mandado}","alternativa":"{otra}","funcion":"es_primo","argumentos":["1000"],"rondas":1}}"#));
    assert_eq!(en(&v, "result.structuredContent.misma_salida"), &Json::Bool(true));
    assert_eq!(fs::read_to_string(format!("{casa}/abiertas")).unwrap().lines().count(), 1, "se abre una vez para todo");
    // Lo que va mal allí se dice, y una conexión que no se abre también.
    let v = usa("osir_mira", format!(r#"{{"equipo":"{equipo}","sesion":"nada"}}"#));
    assert!(texto(&v, "result.content.0.text").contains("no hay ninguna sesión «nada»"));
    let v = usa("osir_equipo", r#"{"equipo":"echo sin sitio >&2; exit 1"}"#.into());
    assert!(texto(&v, "result.content.0.text").contains("sin sitio"));
    drop(entra);
    assert!(p.wait().unwrap().success());
}
