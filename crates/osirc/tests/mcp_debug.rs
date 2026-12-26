//! Pruebas de integración para las nuevas capacidades de `osirc` y `osirc mcp` (`osir-programas`).
#![cfg(any(target_os = "macos", target_os = "linux"))]
use osir_plan::json::{Json, Node, parse};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const PRIMOS: &str = "examples/observa/primos.osir";
const OTRA: &str = "examples/observa/es_primo.osir";

fn raiz() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

struct Mcp {
    _dir: tempfile::TempDir,
    hijo: Child,
    entra: ChildStdin,
    sale: BufReader<ChildStdout>,
    id: u64,
}

impl Mcp {
    fn abre() -> Self {
        Self::con(&[])
    }

    fn con(entorno: &[(&str, &str)]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut c = Command::new(env!("CARGO_BIN_EXE_osirc"));
        c.arg("mcp")
            .current_dir(raiz())
            .env("HOME", dir.path())
            .env("XDG_CACHE_HOME", dir.path())
            .env_remove("OSIRC_CACHE")
            .envs(entorno.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut hijo = c.spawn().unwrap();
        let entra = hijo.stdin.take().unwrap();
        let sale = BufReader::new(hijo.stdout.take().unwrap());
        let mut m = Self { _dir: dir, hijo, entra, sale, id: 0 };
        m.pide("initialize", r#"{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1"}}"#);
        writeln!(m.entra, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
        m.entra.flush().unwrap();
        m
    }

    fn pide(&mut self, metodo: &str, params: &str) -> Node {
        self.id += 1;
        writeln!(self.entra, r#"{{"jsonrpc":"2.0","id":{},"method":"{metodo}","params":{params}}}"#, self.id).unwrap();
        self.entra.flush().unwrap();
        let mut linea = String::new();
        self.sale.read_line(&mut linea).unwrap();
        parse(&linea).unwrap_or_else(|e| panic!("JSON inválido {e:?}: {linea}"))
    }

    fn usa(&mut self, nombre: &str, args: &str) -> (String, Node) {
        let r = self.pide("tools/call", &format!(r#"{{"name":"{nombre}","arguments":{args}}}"#));
        let is_err = matches!(en(&r, "result.isError"), Json::Bool(true));
        let txt = texto(&r, "result.content.0.text").to_string();
        assert!(!is_err, "{nombre} devolvió error: {txt}");
        (txt, r)
    }

    /// Lo que dice al negarse.
    fn falla(&mut self, nombre: &str, args: &str) -> String {
        let r = self.pide("tools/call", &format!(r#"{{"name":"{nombre}","arguments":{args}}}"#));
        let txt = texto(&r, "result.content.0.text").to_string();
        assert!(matches!(en(&r, "result.isError"), Json::Bool(true)), "{nombre} tenía que negarse: {txt}");
        txt
    }

    fn pon(&self, nombre: &str, texto: &str) -> String {
        let r = self.dir().join(nombre);
        fs::write(&r, texto).unwrap();
        r.display().to_string()
    }

    fn dir(&self) -> &Path {
        self._dir.path()
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.hijo.kill();
        let _ = self.hijo.wait();
    }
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

#[test]
fn herramientas_compilador_y_codigo_en_mcp() {
    let mut m = Mcp::abre();
    let lista = m.pide("tools/list", "{}");
    let tools = match en(&lista, "result.tools") {
        Json::Arr(v) => v.iter().filter_map(|t| match &t.value {
            Json::Obj(o) => o.iter().find(|(k, _)| k.name == "name").and_then(|(_, v)| match &v.value { Json::Str(s) => Some(s.as_str()), _ => None }),
            _ => None,
        }).collect::<Vec<_>>(),
        _ => panic!("tools no es array"),
    };
    for esperada in [
        "osir_verifica", "osir_plan", "osir_consejos", "osir_codigo",
        "osir_corre", "osir_optimiza", "osir_diff", "osir_verifica_numerica",
    ] {
        assert!(tools.contains(&esperada), "falta {esperada} en {tools:?}");
    }

    // verify
    let (txt, r) = m.usa("osir_verifica", &format!(r#"{{"programa":"{PRIMOS}"}}"#));
    assert!(txt.contains("correcta"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.ok"), Json::Bool(true)));

    // plan
    let (txt, _) = m.usa("osir_plan", &format!(r#"{{"programa":"{PRIMOS}","hilos":2}}"#));
    assert!(txt.contains("es_primo"), "{txt}");

    // advise
    let (_, r) = m.usa("osir_consejos", &format!(r#"{{"programa":"{PRIMOS}","hilos":2}}"#));
    assert!(matches!(en(&r, "result.structuredContent.consejos"), Json::Arr(_)));

    // codigo LLVM con desglose
    let (txt, r) = m.usa("osir_codigo", &format!(r#"{{"programa":"{PRIMOS}","tipo":"llvm","funcion":"es_primo","desglose":true}}"#));
    assert!(txt.contains("DESGLOSE DE CÓDIGO"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.desglose.lineas"), Json::Num(_)));

    // emit-gpu --function sobre módulo mixto (función GPU + función con io)
    let mixto = m.dir().join("mixto.osir");
    fs::write(&mixto, r#"module test.mixto v1
fn escala<A, B>(x: slice<A, shr, f32<ieee754>>, y: slice<B, mut, f32<ieee754>>, sa: st<A>, sb: st<B>) -> (sa': st<A>, sb': st<B>)
  where disjoint(A, B), len(x) == len(y)
{
  (%sa1, %sb1) = par_map<A, B>(in = (x, sa), out = (y, sb)) |%i, %v| {
    %r = f32.mul<ieee754>(%v, 2.0:f32<ieee754>)
    yield %r
  }
  return (%sa1, %sb1)
}
fn solo_cpu<A>(x: slice<A, shr, u8<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  (%k, %err, %sa1, %w1) = io.write(1:i32<wrap>, x, sa, w)
  return (%err, %sa1, %w1)
}
"#).unwrap();
    let mixto_s = mixto.display().to_string();
    let (txt, r) = m.usa("osir_codigo", &format!(r#"{{"programa":"{mixto_s}","tipo":"metal","funcion":"escala","ablacion":true}}"#));
    assert!(txt.contains("ABLACIÓN ESTÁTICA"), "{txt}");
    assert!(texto(&r, "result.structuredContent.codigo").contains("kernel "), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.ablacion.cargas"), Json::Num(_)));

    // osir_corre sobre función aislada con --args y --explain
    let (txt, r) = m.usa("osir_corre", &format!(r#"{{"programa":"{PRIMOS}","funcion":"es_primo","argumentos_funcion":"n=97","explicar":true}}"#));
    assert!(txt.contains("1"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.ok"), Json::Bool(true)));

    // osir_verifica_numerica en función y en programa entero
    let (txt, r) = m.usa("osir_verifica_numerica", &format!(r#"{{"programa":"{PRIMOS}","funcion":"cuenta","argumentos_funcion":"n=100"}}"#));
    assert!(txt.contains("Lo que devuelve: igual"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.iguales"), Json::Bool(true)));

    let (txt, r) = m.usa("osir_verifica_numerica", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["200"]}}"#));
    assert!(txt.contains("Idénticos"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.codigos_iguales"), Json::Bool(true)));
}

#[test]
fn contar_condicional_pares_gpu_observe_diff_y_matriz() {
    let mut m = Mcp::abre();

    // 1) Conteo condicional (`si %d < 5`) y par 2D (`%r/%d`)
    let (txt, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["8000"],"cuenta":["es_primo:%r si %d < 5","es_primo:%r/%d"],"espera_s":20}}"#));
    assert!(txt.contains("%r si %d < 5: "), "{txt}");
    assert!(txt.contains("(2D):"), "{txt}");
    let sesion_cnt = texto(&r, "result.structuredContent.sesion").to_string();

    // 2) Observación normal + cruce con cuentas_sesion + diff con otra sesión
    let (_, r1) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["8000"],"veces":3,"espera_s":20}}"#));
    let s1 = texto(&r1, "result.structuredContent.sesion").to_string();
    let (_, r2) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["8000"],"veces":3,"espera_s":20}}"#));
    let s2 = texto(&r2, "result.structuredContent.sesion").to_string();

    let (txt, _) = m.usa("osir_mira", &format!(r#"{{"sesion":"{s2}","referencia":"{s1}","cuentas_sesion":"{sesion_cnt}"}}"#));
    assert!(txt.contains("COMPARACIÓN DE SESIONES"), "{txt}");
    assert!(txt.contains("COSTE MEDIO POR PASADA"), "{txt}");

    // 3) osir_diff de sesiones y de compiladores
    let (txt, _) = m.usa("osir_diff", &format!(r#"{{"sesion_a":"{s1}","sesion_b":"{s2}"}}"#));
    assert!(txt.contains("COMPARACIÓN DE SESIONES"), "{txt}");

    let osirc_bin = env!("CARGO_BIN_EXE_osirc");
    let (txt, r) = m.usa("osir_diff", &format!(r#"{{"compilador_a":"{osirc_bin}","compilador_b":"{osirc_bin}","programas":["{PRIMOS}"],"tipo":"llvm","funcion":"es_primo"}}"#));
    assert!(txt.contains("idéntico"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.distintos"), Json::Num(n) if n == "0"));

    // 4) osir_observa con gpu=true (--observe)
    let (txt, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["1000"],"gpu":true,"gpu_auto":false,"repetir_entradas":true}}"#));
    assert!(txt.contains("OBSERVACIÓN DE FUNCIONES, RESERVAS Y GPU"), "{txt}");
    assert!(txt.contains("cuenta"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.codigo"), Json::Num(n) if n == "0"));

    // 5) osir_optimiza --explain con workload en línea
    let (txt, r) = m.usa(
        "osir_optimiza",
        &format!(r#"{{"programa":"{PRIMOS}","carga":{{"osir_workload":1,"cases":[{{"name":"c","args":["1000"]}}]}},"explicar":true}}"#),
    );
    assert!(matches!(en(&r, "result.structuredContent.ok"), Json::Bool(true)), "{txt}");

    // 6) osir_compara en modo matriz (alternativas + entradas) y fases_ms
    let (txt, r) = m.usa(
        "osir_compara",
        &format!(r#"{{"actual":"{PRIMOS}","alternativas":["{OTRA}"],"funcion":"es_primo","entradas":[["300"],["600"]],"rondas":6,"max_segundos":15}}"#),
    );
    assert!(txt.contains("MATRIZ DE COMPARACIÓN"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.matriz.0.resultado.fases_ms.compilar"), Json::Num(_)));

    // 7) osir_sesiones informa tamaño y aplica cuota limpiar_mb
    let (txt, r) = m.usa("osir_sesiones", r#"{"limpiar_mb":512}"#);
    assert!(txt.contains("Total en disco:"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.total_bytes"), Json::Num(_)));
}

#[test]
fn build_lib_con_count_genera_y_cuenta_en_biblioteca() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("libprueba.osir");
    fs::write(&src, r#"module test.libcnt v1
fn suma_n<>(n: u64<wrap>) -> (r: u64<wrap>)
{
  %r = fold<+, u64<wrap>>(0:u64<wrap>..n, init = 0:u64<wrap>) |%i| {
    yield %i
  }
  return (%r)
}
"#).unwrap();
    let lib = dir.path().join(format!("libprueba.{}", std::env::consts::DLL_EXTENSION));
    let o = Command::new(env!("CARGO_BIN_EXE_osirc"))
        .args(["build-lib", "--count=suma_n", "--advice=off"])
        .arg(&src)
        .arg("-o")
        .arg(&lib)
        .output()
        .unwrap();
    assert!(o.status.success(), "build-lib --count falló: {}", String::from_utf8_lossy(&o.stderr));
    let counts_path = dir.path().join(format!("libprueba.{}.counts", std::env::consts::DLL_EXTENSION));
    assert!(counts_path.exists(), "falta .counts junto a la biblioteca");
}

#[test]
fn gpu_count_ablacion_dinamica_memoria_trampas_y_diff_plan() {
    let mut m = Mcp::abre();

    // 1) Contadores `--count` dentro de un kernel GPU (`--target=auto`) con pasos, valores reales y filtro condicional
    let gpu_prog = m.dir().join("gpu_cnt.osir");
    fs::write(&gpu_prog, r#"module test.gpu_cnt v1
fn escala<A, B>(x: slice<A, shr, f32<ieee754>>, y: slice<B, mut, f32<ieee754>>, sa: st<A>, sb: st<B>) -> (sa': st<A>, sb': st<B>)
  where disjoint(A, B), len(x) == len(y)
{
  (%sa1, %sb1) = par_map<A, B>(in = (x, sa), out = (y, sb)) |%i, %v| {
    %r = f32.mul<ieee754>(%v, 2.0:f32<ieee754>)
    yield %r
  }
  return (%sa1, %sb1)
}
fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>) {
  (%x, %sx) = region.alloc<X>(4096:u64<wrap>, f32<ieee754>)
  (%y, %sy) = region.alloc<Y>(4096:u64<wrap>, f32<ieee754>)
  %sx0 = par_for<X>(out = (%x, %sx)) |%i| {
    %fi = cast<f32<ieee754>>(%i)
    yield %fi
  }
  (%sx1, %sy1) = call escala<X, Y>(%x, %y, %sx0, %sy)
  (%last, %sy2) = load<Y>(%y, 4095:u64<wrap>, %sy1)
  %ok = f32.eq<ieee754>(%last, 8190.0:f32<ieee754>)
  %ret = select(%ok, 0:u32<wrap>, 1:u32<wrap>)
  %w1 = region.escape(X -> world, %sx1, w)
  %w2 = region.escape(Y -> world, %sy2, %w1)
  return (%ret, sa, %w2)
}
"#).unwrap();
    let gpu_s = gpu_prog.display().to_string();
    let (txt, r) = m.usa(
        "osir_observa",
        &format!(
            r#"{{"programa":"{gpu_s}","opciones":["--target=auto"],"entorno":{{"OSIR_GPU_PERCENT":"100"}},"cuenta":["escala","escala:%r","escala:%i si %i < 100"],"espera_s":25}}"#
        ),
    );
    assert!(txt.contains("4.096") || txt.contains("4096"), "{txt}");
    assert!(txt.contains("8.190") || txt.contains("8190"), "{txt}");
    assert!(txt.contains("99"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.vista.cuentas"), Json::Obj(_)));

    // 2) Ablación dinámica real en GPU (en macOS con Metal mide variantes; en entornos sin GPU informa limpio)
    let (txt, r) = m.usa(
        "osir_codigo",
        &format!(r#"{{"programa":"{gpu_s}","tipo":"metal","funcion":"escala","ablacion":true,"dinamico":true,"tamano":65536,"rondas":5}}"#),
    );
    assert!(txt.contains("ABLACIÓN"), "{txt}");
    if cfg!(target_os = "macos") {
        assert!(matches!(en(&r, "result.structuredContent.ablacion_dinamica.disponible"), Json::Bool(true)), "{txt}");
        assert!(matches!(en(&r, "result.structuredContent.ablacion_dinamica.variantes.0.mediana_us"), Json::Num(_)), "{txt}");
    }

    // 3) Memoria dinámica (`memoria: true`) resuelta a líneas OSIR
    let (txt, r) = m.usa(
        "osir_observa",
        &format!(r#"{{"programa":"{PRIMOS}","argumentos":["1500"],"memoria":true,"espera_s":20}}"#),
    );
    assert!(txt.contains("MEMORIA DINÁMICA"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.vista.memoria_dinamica.llamadas"), Json::Num(_)), "{txt}");

    // 4) Registros reales en trampas (`<pid>.crash`)
    let trap_prog = m.dir().join("trap_regs.osir");
    fs::write(&trap_prog, r#"module test.trap_regs v1
fn rompe<>(a: u64<trap>, b: u64<trap>) -> (r: u64<trap>) {
  %q = u64.div<trap>(a, b)
  return (%q)
}
fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>) {
  %r = call rompe<>(10:u64<trap>, 0:u64<trap>)
  %c = cast<u32<wrap>>(%r)
  return (%c, sa, w)
}
"#).unwrap();
    let trap_s = trap_prog.display().to_string();
    let (txt, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{trap_s}","espera_s":20}}"#));
    assert!(txt.contains("SE ROMPIÓ"), "{txt}");
    assert!(txt.contains("Registros:"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.vista.rotura.registros.gpr"), Json::Obj(_)), "{txt}");

    // 5) `osir_diff` incluye diff de `plan` (`plan_identico`)
    let osirc_bin = env!("CARGO_BIN_EXE_osirc");
    let (txt, r) = m.usa(
        "osir_diff",
        &format!(r#"{{"compilador_a":"{osirc_bin}","compilador_b":"{osirc_bin}","programas":["{PRIMOS}"],"tipo":"llvm","funcion":"es_primo"}}"#),
    );
    assert!(txt.contains("plan"), "{txt}");
    assert!(matches!(en(&r, "result.structuredContent.programas.0.plan_identico"), Json::Bool(true)), "{txt}");
}

fn num(n: &Node, camino: &str) -> f64 {
    match en(n, camino) {
        Json::Num(x) => x.parse().unwrap(),
        otro => panic!("{camino} no es un número: {otro:?}"),
    }
}

fn si(n: &Node, camino: &str) -> bool {
    matches!(en(n, camino), Json::Bool(true))
}

const DATOS: &str = "result.structuredContent";

/// Un kernel que rellena `y`, con el cuerpo que se le dé para `%o`.
fn rellena(cuerpo: &str) -> String {
    format!("module prueba.rellena v1
fn k<B>(y: slice<B, mut, f32<ieee754>>, n: u64<wrap>, sb: st<B>) -> (sb': st<B>)
{{
  %sb1 = par_for<B>(out = (y, sb)) |%i| {{
    %f = cast<f32<ieee754>>(%i)
{cuerpo}
    yield %o
  }}
  return (%sb1)
}}
")
}

#[test]
fn la_verificacion_numerica_ve_todos_los_datos() {
    let mut m = Mcp::abre();
    let a = m.pon("a.osir", &rellena("    %o = f32.sqrt<ieee754>(%f)"));
    // Igual en los primeros 32: es lo que enseña `osirc run` cuando recorta.
    let b = m.pon("b.osir", &rellena("    %r = f32.sqrt<ieee754>(%f)\n    %lejos = u64.ge(%i, 60:u64<wrap>)\n    %z = f32.add<ieee754>(%r, 1.0:f32<ieee754>)\n    %o = select(%lejos, %z, %r)"));
    let pide = |alt: &str, mas: &str| format!(r#"{{"programa":"{a}"{alt},"funcion":"k","argumentos_funcion":"y=zeros:64,n=1","tipo_dato":"f32"{mas}}}"#);
    let (t, r) = m.usa("osir_verifica_numerica", &pide("", ""));
    assert!(si(&r, &format!("{DATOS}.iguales")) && t.contains("Idénticos bit a bit (64 elementos f32)"), "{t}");
    let con_b = format!(r#","alternativa":"{b}""#);
    for mas in ["", r#","salida_slice":"y""#] {
        let (t, r) = m.usa("osir_verifica_numerica", &pide(&con_b, mas));
        assert!(!si(&r, &format!("{DATOS}.iguales")), "{t}");
        assert_eq!(num(&r, &format!("{DATOS}.slices.0.comparacion.diferentes")), 4.0, "{t}");
    }
    // Con `funcion`, unas opciones que no se pueden usar no se callan.
    assert!(m.falla("osir_verifica_numerica", &pide("", r#","opciones":["--target=auto"]"#)).contains("no admite «opciones»"));
    assert!(m.falla("osir_verifica_numerica", &pide("", "").replace("\"f32\"", "\"f33\"")).contains("f33"));
}

const VARIABLE: &str = "module prueba.variable v1
fn variable<A, B>(a: slice<A, shr, f32<ieee754>>, y: slice<B, mut, f32<ieee754>>, dim: u64<wrap>, sa: st<A>, sb: st<B>) -> (sa': st<A>, sb': st<B>)
where disjoint(A, B)
{
  %sb1 = par_for<B>(out = (y, sb)) |%i| {
    %s = fold<+, f32<ieee754>>(0:u64<wrap>..dim, init = 0.0:f32<ieee754>) |%j| {
      %m = u64.mul<wrap>(%i, dim)
      %p = u64.add<wrap>(%m, %j)
      %w = f32.mul<ieee754>(a[%p], a[%p])
      yield %w
    }
    yield %s
  }
  return (sa, %sb1)
}
";

#[test]
#[cfg(target_os = "macos")]
fn la_ablacion_mide_con_los_valores_que_se_le_dan() {
    let mut m = Mcp::abre();
    let repartida = VARIABLE.split_once('\n').unwrap().1.replace("fn variable", "fn repartida").replace("fold<+, f32<ieee754>>", "fold<+, f32<reassoc(ulp=4)>>").replace("init = 0.0:f32<ieee754>", "init = 0.0:f32<reassoc(ulp=4)>")
        .replace("%w = f32.mul<ieee754>(a[%p], a[%p])", "%q = cast<f32<reassoc(ulp=4)>>(a[%p])\n      %w = f32.mul<reassoc(ulp=4)>(%q, %q)")
        .replace("yield %s\n", "%t = cast<f32<ieee754>>(%s)\n    yield %t\n");
    let p = m.pon("v.osir", &format!("{VARIABLE}{repartida}"));
    let pide = |v: &str| format!(r#"{{"programa":"{p}","tipo":"metal","funcion":"variable","ablacion":true,"dinamico":true,"tamano":4096,"rondas":9,"valores":{v}}}"#);
    let d = format!("{DATOS}.ablacion_dinamica");
    let (t, r) = m.usa("osir_codigo", &pide("{}"));
    assert!(!si(&r, &format!("{d}.disponible")) && t.contains("faltan en «valores» dim"), "{t}");
    let (t, _) = m.usa("osir_codigo", &pide(r#"{"dimm":3,"dim":4}"#));
    assert!(t.contains("algo que el núcleo no usa") && t.contains("dim"), "{t}");
    // `a` es corto para ese `dim`: el núcleo se para y la medida no vale.
    let (t, r) = m.usa("osir_codigo", &pide(r#"{"dim":64,"a":100}"#));
    assert!(!si(&r, &format!("{d}.disponible")) && t.contains("se para en una comprobación"), "{t}");
    let mut us = [0.0; 2];
    for (k, dim) in [1, 512].into_iter().enumerate() {
        let (t, r) = m.usa("osir_codigo", &pide(&format!(r#"{{"dim":{dim},"a":{}}}"#, 4096 * dim)));
        assert!(si(&r, &format!("{d}.disponible")), "{t}");
        us[k] = num(&r, &format!("{d}.variantes.0.mediana_us"));
    }
    // Sin `tamano` calcula lo que mide su salida, y con los dos tienen que decir lo mismo.
    let sin = |f: &str, v: &str| format!(r#"{{"programa":"{p}","tipo":"metal","funcion":"{f}","ablacion":true,"dinamico":true,"rondas":3,"valores":{v}}}"#);
    let (t, r) = m.usa("osir_codigo", &sin("variable", r#"{"dim":4,"a":4000,"y":1000}"#));
    assert_eq!((num(&r, &format!("{d}.elementos")), num(&r, &format!("{d}.hilos"))), (1000.0, 1000.0), "{t}");
    let (t, _) = m.usa("osir_codigo", &pide(r#"{"dim":1,"a":4096,"y":1000}"#));
    assert!(t.contains("dice 4096 elementos, y el largo de y, que es lo que escribe, 1000"), "{t}");
    // La que se reparte en grupos de 32 hilos los lanza todos: con menos se quedaba sin hacer casi todo.
    let (t, r) = m.usa("osir_codigo", &sin("repartida", r#"{"dim":64,"a":64000,"y":1000}"#));
    assert_eq!((num(&r, &format!("{d}.elementos")), num(&r, &format!("{d}.hilos"))), (1000.0, 32000.0), "{t}");
    // Y se nota: la última fila se sale de `a`.
    let (t, _) = m.usa("osir_codigo", &sin("repartida", r#"{"dim":64,"a":63999,"y":1000}"#));
    assert!(t.contains("se para en una comprobación"), "{t}");
    // Con el equipo cargado, la corta se lleva más de lo suyo.
    assert!(us[1] > 3.0 * us[0], "con 512 vueltas por salida tiene que tardar mucho más que con una: {us:?}");
}

#[test]
fn el_coste_por_pasada_no_depende_de_cuantas_veces_se_ejecute() {
    let mut m = Mcp::abre();
    let mut observa = |mas: &str| {
        let (_, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["800000"],"espera_s":30{mas}}}"#));
        texto(&r, &format!("{DATOS}.sesion")).to_string()
    };
    let mut tiempos: Vec<_> = (0..3).map(|_| (observa(""), observa(r#","veces":4"#))).collect();
    let (cuentas, dobles) = (observa(r#","cuenta":["es_primo"]"#), observa(r#","cuenta":["es_primo"],"veces":2"#));
    let (_, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["500"],"espera_s":30,"cuenta":["es_primo"]}}"#));
    let otra = texto(&r, &format!("{DATOS}.sesion")).to_string();
    let mut coste = |s: &str, c: &str| {
        let (t, r) = m.usa("osir_mira", &format!(r#"{{"sesion":"{s}","cuentas_sesion":"{c}"}}"#));
        let Json::Arr(v) = en(&r, &format!("{DATOS}.coste_por_pasada")) else { panic!("{t}") };
        // Todas juntas: qué línea del bucle se lleva las muestras cambia de una vez a otra.
        v.iter().filter(|l| texto(l, "funcion") == "es_primo").map(|l| num(l, "ns_por_pasada")).sum::<f64>()
    };
    // Otro programa que se cruce cambia una medida, no las tres: un reparto mal hecho las cambia todas.
    let veces: Vec<Vec<f64>> = tiempos
        .iter()
        .map(|(una, varias)| {
            let base = coste(una, &cuentas);
            assert!((0.1..200.0).contains(&base), "{base}");
            [(varias, &cuentas), (una, &dobles), (varias, &dobles)].map(|(s, c)| coste(s, c) / base).to_vec()
        })
        .collect();
    assert!(veces.iter().any(|v| v.iter().all(|x| (0.5..1.8).contains(x))), "{veces:?}");
    let una = tiempos.remove(0).0;
    assert!(m.falla("osir_mira", &format!(r#"{{"sesion":"{una}","cuentas_sesion":"{otra}"}}"#)).contains("no hacen el mismo trabajo"));
}

#[test]
fn el_tope_no_borra_lo_que_hace_falta() {
    let mut m = Mcp::con(&[("OSIR_OBSERVA_MAX_MB", "1")]);
    let observa = |m: &mut Mcp| {
        let (t, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","argumentos":["20000"],"espera_s":30}}"#));
        (t, texto(&r, &format!("{DATOS}.sesion")).to_string())
    };
    let ids: Vec<(String, String)> = (0..4).map(|_| observa(&mut m)).collect();
    // Cada una pasa sola de 1 MB: al empezar la tercera quedan las dos anteriores, y la cuarta borra la primera y lo dice.
    assert!(!ids[2].0.contains("se han borrado"), "{}", ids[2].0);
    assert!(ids[3].0.contains("se han borrado 1 sesiones antiguas") && ids[3].0.contains(&ids[0].1), "{}", ids[3].0);
    let (t, _) = m.usa("osir_sesiones", "{}");
    assert!(!t.contains(&format!("{}:", ids[0].1)) && ids[1..].iter().all(|i| t.contains(&format!("{}:", i.1))), "{t}");
    m.usa("osir_mira", &format!(r#"{{"sesion":"{}","referencia":"{}"}}"#, ids[3].1, ids[2].1));
    // Una recién creada, que aún no ha arrancado, y otra que se quedó así hace días.
    let carpeta = m.dir().join(if cfg!(target_os = "macos") { "Library/Caches/osirc/observe" } else { "osirc/observe" });
    for (id, dias) in [("empieza-1", 0), ("a-medias-1", 2)] {
        fs::create_dir(carpeta.join(id)).unwrap();
        for f in ["conexion", "orden"] {
            fs::copy(carpeta.join(&ids[3].1).join(f), carpeta.join(id).join(f)).unwrap();
        }
        let hace = std::time::SystemTime::now() - std::time::Duration::from_secs(dias * 86400);
        fs::File::options().write(true).open(carpeta.join(id).join("orden")).unwrap().set_modified(hace).unwrap();
    }
    // Si se pide limpiar, sí se borran todas las que han acabado (al empezar esta ha caído otra), pero no la que corre.
    let (_, r) = m.usa("osir_observa", r#"{"programa":"/bin/sh","argumentos":["-c","sleep 60"],"espera_s":0}"#.replace("/bin/sh", &duerme(&m)).as_str());
    let viva = texto(&r, &format!("{DATOS}.sesion")).to_string();
    let (t, r) = m.usa("osir_sesiones", r#"{"limpiar_mb":0}"#);
    assert_eq!(num(&r, &format!("{DATOS}.borradas")), 1.0, "{t}");
    assert!(t.contains(&viva) && t.contains("empieza-1") && !t.contains("a-medias-1"), "{t}");
    m.usa("osir_para", &format!(r#"{{"sesion":"{viva}"}}"#));
}

/// Un programa que espera, sin las protecciones de los del sistema.
fn duerme(m: &Mcp) -> String {
    en_c(m, "duerme", "#include <unistd.h>\nint main(void) { sleep(60); }\n")
}

fn en_c(m: &Mcp, nombre: &str, texto: &str) -> String {
    let (c, exe) = (m.pon(&format!("{nombre}.c"), texto), m.dir().join(nombre).display().to_string());
    assert!(Command::new("clang").args(["-O1", "-g", "-fno-builtin", &c, "-o", &exe]).status().unwrap().success());
    exe
}

/// Dos agentes en el mismo equipo: `last`, la lista y la limpieza son de cada uno.
#[test]
fn cada_conexion_ve_y_borra_solo_lo_suyo() {
    let casa = tempfile::tempdir().unwrap();
    let r = casa.path().to_str().unwrap();
    let abre = || Mcp::con(&[("HOME", r), ("XDG_CACHE_HOME", r)]);
    let (mut a, mut b) = (abre(), abre());
    let observa = format!(r#"{{"programa":"{}","argumentos":["2000"]}}"#, raiz().join(PRIMOS).display());
    let empieza = |m: &mut Mcp| texto(&m.usa("osir_observa", &observa).1, &format!("{DATOS}.sesion")).to_string();
    let de_a = [empieza(&mut a), empieza(&mut a)];
    // Quien no ha empezado ninguna no se lleva la de otro, pero la puede abrir por su nombre.
    let t = b.falla("osir_mira", r#"{"sesion":"last"}"#);
    assert!(t.contains("esta conexión no ha empezado ninguna") && t.contains(&de_a[1]) && t.contains("(test)"), "{t}");
    assert!(b.falla("osir_para", r#"{"sesion":"last"}"#).contains("esta conexión no ha empezado ninguna"));
    b.usa("osir_mira", &format!(r#"{{"sesion":"{}"}}"#, de_a[0]));
    let de_b = empieza(&mut b);
    // La última es la de cada uno, aunque la de `b` sea más nueva.
    for (m, suya) in [(&mut a, &de_a[1]), (&mut b, &de_b)] {
        assert_eq!(texto(&m.usa("osir_mira", r#"{"sesion":"last"}"#).1, &format!("{DATOS}.sesion")), suya);
    }
    let (t, v) = b.usa("osir_sesiones", "{}");
    assert!(t.contains(&de_b) && !t.contains(&de_a[0]) && t.contains("Hay 2 que no son de esta conexión"), "{t}");
    assert_eq!(num(&v, &format!("{DATOS}.otras")), 2.0);
    // En otro equipo también se sabe de quién es: quien pregunta, no el osirc que hace de recadero.
    let otro = format!("{} mcp", env!("CARGO_BIN_EXE_osirc"));
    let (_, r) = b.usa("osir_observa", &observa.replacen('{', &format!(r#"{{"equipo":"{otro}","#), 1));
    let lejos = texto(&r, &format!("{DATOS}.sesion")).to_string();
    let (t, _) = b.usa("osir_sesiones", r#"{"todas":true}"#);
    assert!(t.contains(&format!("{lejos} [test]")), "{t}");
    let (t, _) = b.usa("osir_sesiones", &format!(r#"{{"equipo":"{otro}","limpiar_mb":0,"todas":true}}"#));
    assert!(!t.contains(&lejos) && t.contains(&de_a[0]), "{t}");
    let (t, _) = b.usa("osir_sesiones", r#"{"todas":true}"#);
    assert!(t.contains(&de_b) && t.contains(&format!("{} [test]", de_a[0])) && t.contains(&de_a[1]), "{t}");
    // Limpiar se lleva lo propio y nada del otro mientras siga conectado.
    b.usa("osir_sesiones", r#"{"limpiar_mb":0}"#);
    let (t, _) = a.usa("osir_sesiones", r#"{"todas":true}"#);
    assert!(!t.contains(&de_b) && de_a.iter().all(|s| t.contains(s)), "{t}");
    drop(a);
    let (t, _) = b.usa("osir_sesiones", r#"{"limpiar_mb":0,"todas":true}"#);
    assert!(t.contains("2 sesiones borradas") && t.contains("No hay ninguna sesión"), "{t}");
}

#[test]
fn la_memoria_se_cuenta_entera_y_mientras_corre() {
    let mut m = Mcp::abre();
    let p = en_c(&m, "reserva", r#"
#include <stdlib.h>
#include <unistd.h>
__attribute__((noinline)) void *alineada(size_t n) { void *p; return posix_memalign(&p, 64, n) ? 0 : p; }
__attribute__((noinline)) void *suelta(size_t n) { void *volatile p = malloc(n); return p; }
static void *v[200000];
int main(int n, char **a) {
    for (int i = 0; i < 200000; ++i) v[i] = suelta(24);
    for (int i = 0; i < 200000; ++i) free(v[i]);
    void *g = alineada(5000000);
    g = realloc(g, 7000000);
    void *nada = realloc(g, (size_t)-4096);
    if (nada) return 1;
    if (n > 1) sleep(60);
    _exit(0);
}
"#);
    let d = format!("{DATOS}.vista.memoria_dinamica");
    for args in ["", r#","argumentos":["espera"]"#] {
        let (t, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{p}","memoria":true,"espera_s":{}{args}}}"#, if args.is_empty() { 30 } else { 2 }));
        let Json::Arr(sitios) = en(&r, &format!("{d}.sitios")) else { panic!("{t}") };
        // Llamadas, liberaciones, total, vivos y pico. `main` hace el `realloc`: el que falla no cambia nada.
        for (f, espera) in [("suelta", [200_000, 200_000, 4_800_000, 0, 4_800_000]), ("alineada", [1, 1, 5_000_000, 0, 5_000_000]), ("main", [1, 0, 7_000_000, 7_000_000, 7_000_000])] {
            let s = sitios.iter().find(|s| texto(s, "funcion") == f).unwrap_or_else(|| panic!("falta {f}: {t}"));
            let hay = ["llamadas", "liberaciones", "bytes_totales", "bytes_vivos", "bytes_pico"].map(|k| num(s, k) as u64);
            assert_eq!(hay, espera, "{f}: {t}");
        }
        // Lo que reserva el sistema al arrancar es poco, y el observador no cuenta.
        assert!((7_000_000.0..7_020_000.0).contains(&num(&r, &format!("{d}.bytes_pico"))) && !t.contains("image_add"), "{t}");
        assert_eq!(num(&r, &format!("{d}.sin_apuntar")), 0.0, "{t}");
        assert!(t.contains("alineada") && t.contains("suelta"), "{t}");
        m.usa("osir_para", &format!(r#"{{"sesion":"{}"}}"#, texto(&r, &format!("{DATOS}.sesion"))));
    }
}

#[test]
fn lo_que_no_se_puede_pedir_junto_se_dice() {
    let mut m = Mcp::abre();
    for (args, sobra) in [
        (format!(r#"{{"programa":"{PRIMOS}","gpu":true,"cuenta":["cuenta"]}}"#), "cuenta"),
        (format!(r#"{{"programa":"{PRIMOS}","gpu":true,"memoria":true}}"#), "memoria"),
        (format!(r#"{{"programa":"{PRIMOS}","pmu":true,"veces":3}}"#), "veces"),
        (format!(r#"{{"programa":"{PRIMOS}","pid":1}}"#), "programa"),
    ] {
        let t = m.falla("osir_observa", &args);
        assert!(t.contains(&format!("«{sobra}»")), "{t}");
    }
    let t = m.falla("osir_codigo", &format!(r#"{{"programa":"{PRIMOS}","tipo":"llvm","funcion":"no_existe"}}"#));
    assert!(t.contains("«no_existe» no está") && t.contains("es_primo"), "{t}");
    assert!(m.falla("osir_codigo", &format!(r#"{{"programa":"{PRIMOS}","funcion":"cuenta","ablacion":true}}"#)).contains("metal o cuda"));
}

#[test]
fn un_programa_de_varios_ficheros_y_una_alternativa_que_no_esta() {
    let mut m = Mcp::abre();
    let texto_primos = fs::read_to_string(raiz().join(PRIMOS)).unwrap();
    let corte = texto_primos.find("fn cuenta<>").unwrap();
    let una = m.pon("suya.osir", &texto_primos[..corte]);
    let lenta = m.pon("lenta.osir", &format!("module p v1\n{}", &texto_primos[corte..]));
    let igual = m.pon("igual.osir", &format!("module p v1\n; otra copia\n{}", &texto_primos[corte..]));
    let (t, _) = m.usa("osir_observa", &format!(r#"{{"programa":"{lenta}","argumentos":["400000"],"fuentes":["{una}"],"espera_s":30}}"#));
    // La línea es la del fichero de cada función.
    let linea: usize = t.split("suya.osir:").nth(1).unwrap_or_else(|| panic!("{t}")).split_whitespace().next().unwrap().parse().unwrap();
    assert!(t.contains(texto_primos.lines().nth(linea - 1).unwrap().trim()), "{linea}: {t}");
    let (t, r) = m.usa("osir_compara", &format!(r#"{{"actual":"{lenta}","alternativas":["/no/existe.osir","{igual}"],"argumentos":["20000"],"fuentes":["{una}"],"rondas":6,"max_segundos":10}}"#));
    assert!(matches!(en(&r, &format!("{DATOS}.matriz.0.error")), Json::Str(_)), "{t}");
    assert!(num(&r, &format!("{DATOS}.matriz.1.resultado.tarda_veces")) > 0.0, "{t}");
}

#[test]
fn la_comparacion_de_compiladores_dice_que_funcion_cambia() {
    let mut m = Mcp::abre();
    let osirc = env!("CARGO_BIN_EXE_osirc");
    // Un compilador que escribe otra constante, y otro que no sabe hacer el plan.
    let otro = m.pon("otro.sh", &format!("#!/bin/sh\n\"{osirc}\" \"$@\" | sed '/^define.*@es_primo/,/^}}/s/add i64/add nuw i64/'\n"));
    let cojo = m.pon("cojo.sh", &format!("#!/bin/sh\n[ \"$1\" = plan ] && exit 3\nexec \"{osirc}\" \"$@\"\n"));
    for f in [&otro, &cojo] {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(f, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let (t, r) = m.usa("osir_diff", &format!(r#"{{"compilador_a":"{osirc}","compilador_b":"{otro}","programas":["{PRIMOS}"]}}"#));
    assert!(texto(&r, &format!("{DATOS}.programas.0.cambian.0")).starts_with("es_primo: ") && t.contains("add nuw i64"), "{t}");
    assert!(!t.contains("cuenta: "), "{t}");
    let (t, _) = m.usa("osir_diff", &format!(r#"{{"compilador_a":"{osirc}","compilador_b":"{cojo}","programas":["{PRIMOS}"]}}"#));
    assert!(t.contains("código idéntico; el plan no se ha podido comparar"), "{t}");
}

#[test]
fn comparar_en_varios_equipos_junta_las_tablas() {
    let mut m = Mcp::abre();
    let osirc = env!("CARGO_BIN_EXE_osirc");
    let (t, r) = m.usa("osir_compara", &format!(r#"{{"actual":"{p}","alternativa":"{o}","funcion":"es_primo","argumentos":["1500000"],"rondas":8,"max_segundos":15,"equipos":["","{osirc} mcp"]}}"#, p = raiz().join(PRIMOS).display(), o = raiz().join(OTRA).display()));
    for (k, equipo) in ["local", osirc].into_iter().enumerate() {
        assert!(texto(&r, &format!("{DATOS}.equipos.{k}.equipo")).starts_with(equipo), "{t}");
        // La alternativa divide solo por los impares: tarda menos en los dos.
        assert!(num(&r, &format!("{DATOS}.equipos.{k}.resultado.tarda_veces")) < 0.9, "{t}");
    }

}

/// Un bucle de unos segundos y 64 MB tocados por primera vez.
#[cfg(target_os = "linux")]
const TRABAJA: &str = r#"
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
__attribute__((noinline)) uint64_t toca(char *p, size_t n) { uint64_t s = 0; for (size_t i = 0; i < n; i += 4096) { p[i] = 1; s += i; } return s; }
__attribute__((noinline)) uint64_t gira(uint64_t n) { volatile uint64_t s = 0; for (uint64_t i = 0; i < n; ++i) s += i * i; return s; }
int main(int n, char **a) {
    uint64_t s = toca(malloc(64 << 20), 64 << 20) + gira(n > 1 ? 1000000000000ull : 100000000ull);
    return s == 7;
}
"#;

#[test]
#[cfg(target_os = "linux")]
fn los_contadores_del_procesador_no_se_cuelgan() {
    let mut m = Mcp::abre();
    let p = en_c(&m, "trabaja", TRABAJA);
    let (t, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{p}","pmu":true}}"#));
    assert_eq!(num(&r, &format!("{DATOS}.codigo")), 0.0, "{t}");
    // Según el equipo, el sistema puede no dejar; entonces dice por qué.
    let sin_nada = matches!(en(&r, &format!("{DATOS}.contadores")), Json::Obj(v) if v.is_empty());
    if sin_nada {
        assert!(t.contains("perf_event_paranoid"), "{t}");
    } else {
        assert!(num(&r, &format!("{DATOS}.contadores.paginas_nuevas")) > 100.0, "{t}");
        assert_eq!(texto(&r, &format!("{DATOS}.sitios.0.funcion")), "toca", "{t}");
        assert!(si(&r, &format!("{DATOS}.disponible")) || t.contains("no enseña los contadores"), "{t}");
    }
    assert!(m.falla("osir_observa", r#"{"programa":"/no/existe","pmu":true}"#).contains("/no/existe"));
}

#[test]
#[cfg(target_os = "linux")]
fn se_mira_un_programa_que_ya_esta_en_marcha() {
    let mut m = Mcp::abre();
    let p = en_c(&m, "trabaja", TRABAJA);
    let mut hijo = Command::new(&p).arg("mucho").spawn().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (t, r) = m.usa("osir_observa", &format!(r#"{{"pid":{},"espera_s":0.5}}"#, hijo.id()));
    let sigue = hijo.try_wait().unwrap().is_none();
    hijo.kill().unwrap();
    hijo.wait().unwrap();
    assert!(sigue, "mirarlo no lo para: {t}");
    assert!(num(&r, &format!("{DATOS}.hilos.0.calcula_porcentaje")) > 50.0, "{t}");
    if !t.contains("no deja mirar las pilas") {
        assert_eq!(texto(&r, &format!("{DATOS}.sitios.0.funcion")), "gira", "{t}");
        assert!(texto(&r, &format!("{DATOS}.hilos.0.pila.0")).starts_with("gira"), "{t}");
    } else {
        assert!(t.contains("ptrace_scope"), "{t}");
    }
}

#[test]
#[cfg(target_os = "macos")]
fn lo_que_solo_da_linux_lo_dice() {
    let mut m = Mcp::abre();
    let (t, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{PRIMOS}","pmu":true}}"#));
    assert!(!si(&r, &format!("{DATOS}.disponible")) && t.contains("Linux"), "{t}");
    assert!(m.falla("osir_observa", r#"{"pid":1}"#).contains("Linux"));
}

#[test]
fn en_un_programa_de_rust_se_ve_quien_llama() {
    let mut m = Mcp::abre();
    let fuente = m.pon("rueda.rs", "
#[inline(never)]
fn gira<T: Into<u64> + Copy>(x: T, n: u64) -> u64 { (0..n).fold(x.into(), |s, i| std::hint::black_box(s ^ i.wrapping_mul(s | 1))) }
#[inline(never)]
fn llama(n: u64) -> u64 { gira(3u32, n) + 1 }
fn main() { println!(\"{}\", llama(200_000_000)); }
");
    let exe = m.dir().join("rueda").display().to_string();
    for forma in ["v0", "legacy"] {
        let c = Command::new("rustc").args(["-O", "-Cforce-frame-pointers=yes", "-Zunstable-options", &format!("-Csymbol-mangling-version={forma}"), &fuente, "-o", &exe]).env("RUSTC_BOOTSTRAP", "1").status().unwrap();
        assert!(c.success());
        let (t, r) = m.usa("osir_observa", &format!(r#"{{"programa":"{exe}","espera_s":30}}"#));
        assert_eq!(texto(&r, &format!("{DATOS}.vista.lineas.0.funcion")), "rueda::gira", "{t}");
        assert_eq!(texto(&r, &format!("{DATOS}.vista.lineas.0.llamada_desde.0.funcion")), "rueda::llama", "{t}");
        assert!(!t.contains("en línea en") && !t.contains("_R") && !t.contains("_ZN"), "{t}");
    }
}

#[test]
fn ablacion_de_una_llamada_con_escalares_internos() {
    let mut m = Mcp::abre();
    let fuente = VARIABLE.replace("  %sb1 =", "  %ancho = u64.mul<wrap>(dim, 2:u64<wrap>)\n  %sb1 =")
        .replace("..dim", "..%ancho").replace("%i, dim", "%i, %ancho");
    m.pon("v.osir", &fuente);
    let dir = m.dir().display().to_string();
    fs::write(m.dir().join("a.bin"), [1f32, 2., 3., 4.].map(f32::to_ne_bytes).concat()).unwrap();
    let tipo = if cfg!(target_os = "macos") { "metal" } else { "cuda" };
    let pide = |mas: &str| format!(r#"{{"programa":"v.osir","carpeta":"{dir}","tipo":"{tipo}","funcion":"variable","ablacion":true,"dinamico":true,"rondas":3,"argumentos_funcion":"a=@a.bin,dim=1,y=zeros:2"{mas}}}"#);
    for extra in [r#","tamano":2"#, r#","valores":{}"#] {
        assert!(m.falla("osir_codigo", &pide(extra)).contains("argumentos_funcion"));
    }
    let (t, r) = m.usa("osir_codigo", &pide(""));
    let d = format!("{DATOS}.ablacion_dinamica");
    assert_eq!(num(&r, &format!("{d}.captura.filas")), 2.0, "{t}");
    assert_eq!(num(&r, &format!("{d}.captura.bytes")), 48.0, "{t}");
    if si(&r, &format!("{d}.disponible")) {
        assert_eq!(num(&r, &format!("{d}.repeticiones_iguales")), 3.0, "{t}");
        assert!(t.contains("lectura_0") && t.contains("original"), "{t}");
    } else {
        assert!(t.contains("no hay dispositivo") || t.contains("CUDA") || t.contains("NVIDIA"), "{t}");
    }
}
