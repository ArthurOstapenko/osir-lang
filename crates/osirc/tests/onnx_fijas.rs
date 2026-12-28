//! Modelos ONNX con las formas fijas: `osirc import-model --shapes=auto`. Cada caso se importa, se
//! compila y se ejecuta, y se compara con una cuenta de referencia hecha aquí.
#![cfg(unix)]

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

// Los tipos de ONNX que se usan.
const F32: u64 = 1;
const U8: u64 = 2;
const I32: u64 = 6;
const I64: u64 = 7;
const BOOL: u64 = 9;

fn varint(b: &mut Vec<u8>, mut v: u64) {
    while v > 127 {
        b.push(v as u8 | 128);
        v >>= 7;
    }
    b.push(v as u8);
}

fn trozo(b: &mut Vec<u8>, campo: u64, d: &[u8]) {
    varint(b, campo << 3 | 2);
    varint(b, d.len() as u64);
    b.extend_from_slice(d);
}

fn entero(b: &mut Vec<u8>, campo: u64, v: u64) {
    varint(b, campo << 3);
    varint(b, v);
}

#[derive(Clone)]
struct T {
    tipo: u64,
    forma: Vec<u64>,
    datos: Vec<u8>,
}

fn f(forma: &[u64], x: &[f32]) -> T {
    assert_eq!(forma.iter().product::<u64>(), x.len() as u64);
    T { tipo: F32, forma: forma.to_vec(), datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

fn i(x: &[i64]) -> T {
    T { tipo: I64, forma: vec![x.len() as u64], datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

fn bytes(tipo: u64, forma: &[u64], x: &[u8]) -> T {
    T { tipo, forma: forma.to_vec(), datos: x.to_vec() }
}

impl T {
    /// Un solo valor, sin dimensiones.
    fn solo(mut self) -> T {
        self.forma.clear();
        self
    }

    fn proto(&self, nombre: &str) -> Vec<u8> {
        let mut b = Vec::new();
        for &d in &self.forma {
            entero(&mut b, 1, d);
        }
        entero(&mut b, 2, self.tipo);
        trozo(&mut b, 8, nombre.as_bytes());
        trozo(&mut b, 9, &self.datos);
        b
    }
}

fn at(nombre: &str, tipo: u64, resto: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut b = Vec::new();
    trozo(&mut b, 1, nombre.as_bytes());
    resto(&mut b);
    entero(&mut b, 20, tipo);
    b
}

fn ai(n: &str, v: i64) -> Vec<u8> {
    at(n, 2, |b| entero(b, 3, v as u64))
}

fn ais(n: &str, v: &[i64]) -> Vec<u8> {
    at(n, 7, |b| v.iter().for_each(|&v| entero(b, 8, v as u64)))
}

fn af(n: &str, v: f32) -> Vec<u8> {
    at(n, 1, |b| {
        varint(b, 2 << 3 | 5);
        b.extend_from_slice(&v.to_le_bytes());
    })
}

fn texto(n: &str, v: &str) -> Vec<u8> {
    at(n, 3, |b| trozo(b, 4, v.as_bytes()))
}

fn ag(n: &str, g: &[u8]) -> Vec<u8> {
    at(n, 5, |b| trozo(b, 6, g))
}

fn nodo(op: &str, entran: &[&str], salen: &[&str], ats: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    entran.iter().for_each(|x| trozo(&mut b, 1, x.as_bytes()));
    salen.iter().for_each(|x| trozo(&mut b, 2, x.as_bytes()));
    trozo(&mut b, 4, op.as_bytes());
    ats.iter().for_each(|x| trozo(&mut b, 5, x));
    b
}

/// Una entrada o salida con su tipo y su forma; sin ellos, solo el nombre.
fn valor(nombre: &str, tipo: Option<(u64, &[u64])>) -> Vec<u8> {
    let mut b = Vec::new();
    trozo(&mut b, 1, nombre.as_bytes());
    if let Some((tipo, forma)) = tipo {
        let (mut fo, mut te, mut ti) = (Vec::new(), Vec::new(), Vec::new());
        for &d in forma {
            let mut x = Vec::new();
            entero(&mut x, 1, d);
            trozo(&mut fo, 1, &x);
        }
        entero(&mut te, 1, tipo);
        trozo(&mut te, 2, &fo);
        trozo(&mut ti, 1, &te);
        trozo(&mut b, 2, &ti);
    }
    b
}

fn grafo(nodos: &[Vec<u8>], pesos: &[(&str, T)], entran: &[Vec<u8>], salen: &[&str]) -> Vec<u8> {
    let mut g = Vec::new();
    nodos.iter().for_each(|x| trozo(&mut g, 1, x));
    trozo(&mut g, 2, b"g");
    pesos.iter().for_each(|(n, t)| trozo(&mut g, 5, &t.proto(n)));
    entran.iter().for_each(|x| trozo(&mut g, 11, x));
    salen.iter().for_each(|x| trozo(&mut g, 12, &valor(x, None)));
    g
}

/// El modelo con sus entradas y sus pesos. Las salidas son `y0`, `y1`…
struct Modelo<'a> {
    opset: u64,
    nodos: Vec<Vec<u8>>,
    entran: Vec<(&'a str, T)>,
    pesos: Vec<(&'a str, T)>,
    salen: Vec<&'a str>,
}

impl Modelo<'_> {
    fn proto(&self) -> Vec<u8> {
        let entran: Vec<_> = self.entran.iter().map(|(n, t)| valor(n, Some((t.tipo, &t.forma)))).collect();
        let (mut m, mut v) = (Vec::new(), Vec::new());
        entero(&mut m, 1, 10);
        trozo(&mut m, 7, &grafo(&self.nodos, &self.pesos, &entran, &self.salen));
        entero(&mut v, 2, self.opset);
        trozo(&mut m, 8, &v);
        m
    }
}

/// Un nodo solo, con sus salidas.
fn uno<'a>(opset: u64, op: &str, ats: &[Vec<u8>], entran: &[(&'a str, T)], pesos: &[(&'a str, T)], salen: &[&'a str]) -> Modelo<'a> {
    let nombres: Vec<&str> = entran.iter().chain(pesos).map(|x| x.0).collect();
    Modelo { opset, nodos: vec![nodo(op, &nombres, salen, ats)], entran: entran.to_vec(), pesos: pesos.to_vec(), salen: salen.to_vec() }
}

fn osirc(args: &[&str], dir: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_osirc")).current_dir(dir).args(args).output().unwrap()
}

/// El programa que carga la biblioteca y le pasa cada fichero como un trozo de memoria.
fn anfitrion() -> &'static Path {
    static P: OnceLock<(tempfile::TempDir, std::path::PathBuf)> = OnceLock::new();
    &P.get_or_init(|| {
        let mut c = String::from(
            "#include <dlfcn.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\ntypedef void *V; typedef unsigned long long U;\n\
             int main(int n, char **a) {\n  V h = dlopen(a[1], RTLD_NOW), p[16]; U l[16]; long b[16]; char f[64]; int k = (n - 2);\n  if (!h) { puts(dlerror()); return 3; }\n\
             \x20 V g = dlsym(h, \"onnx_forward\");\n  for (int i = 0; i < k; ++i) {\n    sprintf(f, \"%d.bin\", i); FILE *e = fopen(f, \"rb\"); fseek(e, 0, SEEK_END); b[i] = ftell(e); rewind(e);\n\
             \x20   posix_memalign(&p[i], 64, b[i] + 64); if (fread(p[i], 1, b[i], e) != b[i]) return 4; fclose(e); l[i] = b[i] / atoi(a[i + 2]);\n  }\n  switch (k) {\n",
        );
        for k in 1..=16 {
            let (t, v): (Vec<_>, Vec<_>) = (0..k).map(|j| ("V, U", format!("p[{j}], l[{j}]"))).unzip();
            c += &format!("    case {k}: ((void (*)({}))g)({}); break;\n", t.join(", "), v.join(", "));
        }
        c += "  }\n  for (int i = 0; i < k; ++i) { sprintf(f, \"%d.bin\", i); FILE *e = fopen(f, \"wb\"); fwrite(p[i], 1, b[i], e); fclose(e); }\n  return 0;\n}\n";
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("h.c"), c).unwrap();
        let o = Command::new("clang").current_dir(d.path()).args(["-w", "-O1", "h.c", "-o", "h", "-ldl"]).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let p = d.path().join("h");
        (d, p)
    })
    .1
}

/// Los pesos de un fichero safetensors, por su nombre.
fn safetensors(b: &[u8]) -> HashMap<String, Vec<u8>> {
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let cabecera = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let mut r = HashMap::new();
    for x in cabecera.split("\"data_offsets\"").collect::<Vec<_>>().windows(2) {
        let nombre = &x[0][..x[0].rfind("\"dtype\"").unwrap()];
        let nombre = nombre[..nombre.rfind('"').unwrap()].rsplit('"').next().unwrap();
        let v: Vec<usize> = x[1][x[1].find('[').unwrap() + 1..x[1].find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
        r.insert(nombre.to_string(), b[8 + n + v[0]..8 + n + v[1]].to_vec());
    }
    r
}

/// Lo que sale, con el texto del programa y los tamaños que solo se saben al ejecutar.
struct Sale {
    osir: String,
    y: Vec<Vec<u8>>,
    n: Vec<u64>,
}

impl Sale {
    fn f32(&self, k: usize) -> Vec<f32> {
        self.y[k].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }
    fn i64(&self, k: usize) -> Vec<i64> {
        self.y[k].as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()
    }
    fn i32(&self, k: usize) -> Vec<i32> {
        self.y[k].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    }
    fn cerca(&self, que: &str, k: usize, bien: &[f64]) {
        let y = self.f32(k);
        assert_eq!(y.len(), bien.len(), "{que}");
        for (i, (s, b)) in y.iter().zip(bien).enumerate() {
            assert!((f64::from(*s) - b).abs() < 3e-6 * b.abs().max(1.0) || s.is_nan() && b.is_nan(), "{que} [{i}]: {s} y debe dar {b}");
        }
    }
}

fn corre(m: &Modelo, opciones: &[&str]) -> Sale {
    let d = tempfile::tempdir().unwrap();
    let d = d.path();
    std::fs::write(d.join("m.onnx"), m.proto()).unwrap();
    let mut a = vec!["import-model", "--shapes=auto", "--weights=m.st", "m.onnx", "-o", "m.osir"];
    a.extend(opciones);
    let o = osirc(&a, d);
    assert!(o.status.success(), "import-model: {}", String::from_utf8_lossy(&o.stderr));
    let osir = std::fs::read_to_string(d.join("m.osir")).unwrap();
    let o = osirc(&["build-lib", "--advice=off", "--threads=3", "m.osir", "-o", "m.so"], d);
    assert!(o.status.success(), "build-lib: {}\n{osir}", String::from_utf8_lossy(&o.stderr));
    let pesos = std::fs::read(d.join("m.st")).map(|b| safetensors(&b)).unwrap_or_default();
    // Cada parámetro: `nombre: slice<…, T<…>>`, y en la cabecera, de qué es.
    let firma = &osir[osir.find("fn onnx_forward").unwrap()..];
    let firma = &firma[firma.find(">(").unwrap() + 2..firma.find(") ->").unwrap()];
    let (mut lados, mut salidas, mut n) = (Vec::new(), Vec::new(), None);
    for p in firma.split(": slice<").collect::<Vec<_>>().windows(2) {
        let nombre = p[0].rsplit([' ', ',']).next().unwrap();
        let ty = p[1].split(", ").nth(2).unwrap();
        let lado = ty[1..].split('<').next().unwrap().parse::<usize>().unwrap() / 8;
        let nota = osir.lines().find(|l| l.trim_start_matches([';', ' ']).starts_with(&format!("{nombre}: "))).unwrap();
        let dims = |s: &str| -> usize { s[s.rfind('[').unwrap() + 1..s.rfind(']').unwrap()].split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<usize>().unwrap()).product() };
        let b = if nombre == "n_salidas" {
            n = Some(lados.len());
            vec![0x4d; 8 * dims(nota)]
        } else if nota.contains(": salida ") {
            salidas.push(lados.len());
            vec![0x4d; lado * dims(nota.split(';').nth(1).unwrap())]
        } else if let Some((_, t)) = m.entran.iter().find(|x| nota.contains(&format!(": `{}`", x.0))) {
            t.datos.clone()
        } else {
            pesos.get(nombre).cloned().unwrap_or(vec![7, 0, 0, 0, 0, 0, 0, 0])
        };
        std::fs::write(d.join(format!("{}.bin", lados.len())), b).unwrap();
        lados.push(lado.to_string());
    }
    let o = Command::new(anfitrion()).current_dir(d).arg(d.join("m.so")).args(&lados).output().unwrap();
    assert!(o.status.success(), "{:?} {}\n{osir}", o.status, String::from_utf8_lossy(&o.stdout));
    let lee = |k: usize| std::fs::read(d.join(format!("{k}.bin"))).unwrap();
    let n = n.map_or(vec![], |k| lee(k).as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect());
    Sale { y: salidas.into_iter().map(lee).collect(), osir, n }
}

/// Enteros pequeños al azar: sus productos y sus sumas son exactos en `f32`.
fn azar(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 % 17.0 - 8.0
        })
        .collect()
}

fn doble(x: &[f32]) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

const DOS: [&[&str]; 2] = [&[], &["--contract=reassoc"]];

#[test]
fn los_productos_de_todas_las_formas_dan_lo_mismo_que_la_cuenta() {
    // Con enteros pequeños el orden de las sumas da igual: los dos contratos, exactos.
    let (n, k) = (96usize, 50usize);
    for (que, fuera, m) in [("vector", vec![], 1), ("una fila", vec![1], 1), ("dos filas", vec![2], 2), ("lotes", vec![3, 7], 21), ("muchas", vec![70], 70)] {
        let (a, b, c) = (azar(m * k, 1), azar(k * n, 2), azar(k * 3, 3));
        let forma: Vec<u64> = fuera.iter().copied().chain([k as u64]).collect();
        let bien = |b: &[f32], n: usize| -> Vec<f32> { (0..m * n).map(|i| (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum()).collect() };
        let (kn, k3) = ([k as u64, n as u64], [k as u64, 3]);
        for ops in DOS {
            let nodos = vec![nodo("MatMul", &["a", "b"], &["y"], &[]), nodo("MatMul", &["a", "p"], &["z"], &[]), nodo("MatMul", &["a", "c"], &["w"], &[])];
            let mo = Modelo { opset: 13, nodos, entran: vec![("a", f(&forma, &a)), ("b", f(&kn, &b)), ("c", f(&k3, &c))], pesos: vec![("p", f(&kn, &b))], salen: vec!["y", "z", "w"] };
            let s = corre(&mo, ops);
            // El peso va en paneles de 16 columnas desde el fichero, salvo con una fila sola, que
            // lo recorre como está.
            assert_eq!(s.osir.contains("en paneles de 16 columnas"), m > 1, "{que}");
            assert_eq!(s.f32(0), bien(&b, n), "{que} {ops:?}");
            assert_eq!(s.f32(1), bien(&b, n), "{que}, peso {ops:?}");
            assert_eq!(s.f32(2), bien(&c, 3), "{que}, tres columnas {ops:?}");
        }
    }
}

#[test]
fn dos_productos_seguidos_pasan_por_uno_intermedio() {
    let (a, b, c) = (azar(12, 22), azar(20, 23), azar(10, 24));
    let h: Vec<f32> = (0..15).map(|i| (0..4).map(|j| a[i / 5 * 4 + j] * b[j * 5 + i % 5]).sum()).collect();
    let bien: Vec<f32> = (0..6).map(|i| (0..5).map(|j| h[i / 2 * 5 + j] * c[j * 2 + i % 2]).sum()).collect();
    let nodos = vec![nodo("MatMul", &["a", "b"], &["h"], &[]), nodo("MatMul", &["h", "c"], &["y"], &[])];
    let m = Modelo { opset: 13, nodos, entran: vec![("a", f(&[3, 4], &a)), ("b", f(&[4, 5], &b)), ("c", f(&[5, 2], &c))], pesos: vec![], salen: vec!["y"] };
    assert_eq!(corre(&m, &[]).f32(0), bien);
}

#[test]
fn el_resto_del_cuerpo_se_aplica_a_toda_la_salida_de_un_producto() {
    // Producto, sesgo y función: con las sumas en la salida, el resto va después, por franjas de
    // filas. Más de 1 MiB de salida, y formas que no llenan ni un bloque.
    for (m, k, n) in [(300, 3, 912), (37, 20, 50), (33, 40, 16), (9, 5, 17), (64, 64, 64)] {
        let (a, b, c) = (azar(m * k, 4), azar(k * n, 5), azar(n, 6));
        let d = |x: usize, y: usize| [x as u64, y as u64];
        let nodos = vec![nodo("Gemm", &["a", "b", "c"], &["h"], &[af("alpha", 2.0)]), nodo("Relu", &["h"], &["y"], &[])];
        let mo = Modelo { opset: 13, nodos, entran: vec![("a", f(&d(m, k), &a)), ("b", f(&d(k, n), &b)), ("c", f(&[n as u64], &c))], pesos: vec![], salen: vec!["y"] };
        let bien: Vec<f32> = (0..m * n).map(|i| (2.0 * (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum::<f32>() + c[i % n]).max(0.0)).collect();
        for ops in DOS {
            assert!(corre(&mo, ops).f32(0) == bien, "{m} × {k} × {n} {ops:?}");
        }
    }
}

#[test]
fn las_convoluciones_dan_la_cuenta_directa() {
    let (h, w) = (11usize, 9usize);
    // Grupos, filtro, paso, dilatación y relleno (arriba, izquierda, abajo, derecha).
    type Caso = (usize, usize, usize, [usize; 2], [usize; 2], [usize; 2], [usize; 4]);
    let casos: [Caso; 5] = [
        (1, 4, 8, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1]),
        (1, 3, 16, [1, 1], [1, 1], [1, 1], [0; 4]),
        (4, 4, 4, [3, 2], [2, 1], [1, 2], [0, 2, 1, 1]),
        (2, 4, 6, [5, 3], [1, 2], [2, 1], [4, 0, 4, 2]),
        (1, 1, 1, [11, 9], [1, 1], [1, 1], [0; 4]),
    ];
    for (g, ci, co, q, paso, dil, r) in casos {
        let (x, k, b) = (azar(2 * ci * h * w, 7), azar(co * (ci / g) * q[0] * q[1], 8), azar(co, 9));
        let (oh, ow) = ((h + r[0] + r[2] - dil[0] * (q[0] - 1) - 1) / paso[0] + 1, (w + r[1] + r[3] - dil[1] * (q[1] - 1) - 1) / paso[1] + 1);
        let mut bien = Vec::new();
        for i in 0..2 * co * oh * ow {
            let (l, c, y, z) = (i / (co * oh * ow), i / (oh * ow) % co, i / ow % oh, i % ow);
            let mut s = b[c];
            for d in 0..ci / g {
                for u in 0..q[0] * q[1] {
                    let (a, e) = ((y * paso[0] + u / q[1] * dil[0]).wrapping_sub(r[0]), (z * paso[1] + u % q[1] * dil[1]).wrapping_sub(r[1]));
                    if a < h && e < w {
                        s += k[(c * (ci / g) + d) * q[0] * q[1] + u] * x[((l * ci + c / (co / g) * (ci / g) + d) * h + a) * w + e];
                    }
                }
            }
            bien.push(s);
        }
        let v = |x: &[usize]| x.iter().map(|&x| x as i64).collect::<Vec<_>>();
        let d = |x: &[usize]| x.iter().map(|&x| x as u64).collect::<Vec<_>>();
        let ats = [ai("group", g as i64), ais("strides", &v(&paso)), ais("dilations", &v(&dil)), ais("pads", &v(&r))];
        for ops in DOS {
            let m = uno(11, "Conv", &ats, &[("x", f(&d(&[2, ci, h, w]), &x))], &[("k", f(&d(&[co, ci / g, q[0], q[1]]), &k)), ("b", f(&[co as u64], &b))], &["y"]);
            assert_eq!(corre(&m, ops).f32(0), bien, "grupos {g}, filtro {q:?} {ops:?}");
        }
    }
}

#[test]
fn la_normalizacion_y_el_reparto_van_por_los_ejes_que_dicen() {
    let x: Vec<f32> = azar(24, 10).iter().map(|v| v * 0.375 + 0.1).collect();
    let g = [1.5f32, -0.5, 2.0, 0.25];
    let d = doble(&x);
    // Por filas de `n` seguidos: los resta su media y los divide entre su desviación.
    let capa = |n: usize| -> (Vec<f64>, Vec<f64>) {
        let m: Vec<f64> = d.chunks(n).map(|c| c.iter().sum::<f64>() / n as f64).collect();
        let v: Vec<f64> = d.chunks(n).zip(&m).map(|(c, m)| c.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64).collect();
        ((0..24).map(|i| (d[i] - m[i / n]) / (v[i / n] + 1e-5).sqrt() * f64::from(g[i % 4])).collect(), m)
    };
    let (e, m) = capa(24);
    let xt = ("x", f(&[2, 3, 4], &x));
    let (gt, vacio) = (("g", f(&[4], &g)), [] as [(&str, T); 0]);
    let s = corre(&uno(17, "LayerNormalization", &[ai("axis", 0)], &[xt.clone(), gt.clone()], &vacio, &["y", "m"]), &[]);
    s.cerca("LayerNormalization axis=0", 0, &e);
    s.cerca("su media", 1, &m);
    let (e, m) = capa(4);
    let s = corre(&uno(17, "LayerNormalization", &[], &[xt.clone(), gt.clone()], &vacio, &["y", "m"]), &[]);
    s.cerca("LayerNormalization", 0, &e);
    s.cerca("sus medias", 1, &m);
    // Con `stash_type` de 64 bits, la cuenta se hace en 64 y las medias salen en 64.
    let grande: Vec<f32> = d.iter().map(|x| (x * 0.001 + 1000.0) as f32).collect();
    let (dg, uno_) = (doble(&grande), ("g", f(&[1], &[1.0])));
    let m = dg.iter().sum::<f64>() / 24.0;
    let v = dg.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 24.0;
    let s = corre(&uno(17, "LayerNormalization", &[ai("axis", 0), ai("stash_type", 11), af("epsilon", 0.0)], &[("x", f(&[2, 3, 4], &grande)), uno_], &vacio, &["y", "m"]), &[]);
    s.cerca("stash_type de 64 bits", 0, &dg.iter().map(|x| (x - m) / v.sqrt()).collect::<Vec<_>>());
    assert!((f64::from_le_bytes(s.y[1][..].try_into().unwrap()) - m).abs() < 1e-11, "{m}");
    let r = (d.iter().map(|x| x * x).sum::<f64>() / 24.0 + 1e-5).sqrt();
    let s = corre(&uno(23, "RMSNormalization", &[ai("axis", 0)], &[xt.clone(), gt], &vacio, &["y"]), &[]);
    s.cerca("RMSNormalization axis=0", 0, &d.iter().enumerate().map(|(i, x)| x / r * f64::from(g[i % 4])).collect::<Vec<_>>());
    // Los que comparten reparto con `i`, según el eje.
    let reparto = |de: &dyn Fn(usize) -> usize| -> Vec<f64> { (0..24).map(|i| d[i].exp() / (0..24).filter(|&j| de(i) == de(j)).map(|j| d[j].exp()).sum::<f64>()).collect() };
    for (que, opset, ats, bien) in [
        ("eje 1", 13, vec![ai("axis", 1)], reparto(&|i| i / 12 * 4 + i % 4)),
        ("eje 0", 13, vec![ai("axis", 0)], reparto(&|i| i % 12)),
        ("último", 13, vec![], reparto(&|i| i / 4)),
        // Antes de la versión 13, el eje que falta es el 1 y junta los que le siguen.
        ("versión 11", 11, vec![], reparto(&|i| i / 12)),
        ("versión 11, eje 0", 11, vec![ai("axis", 0)], reparto(&|_| 0)),
    ] {
        for ops in DOS {
            corre(&uno(opset, "Softmax", &ats, std::slice::from_ref(&xt), &vacio, &["y"]), ops).cerca(&format!("Softmax, {que}"), 0, &bien);
        }
        let ln: Vec<f64> = bien.iter().map(|x| x.ln()).collect();
        corre(&uno(opset, "LogSoftmax", &ats, std::slice::from_ref(&xt), &vacio, &["y"]), &[]).cerca(&format!("LogSoftmax, {que}"), 0, &ln);
    }
}

#[test]
fn reducir_da_igual_por_filas_por_columnas_y_por_varios_ejes() {
    let forma = [3usize, 21, 2, 9];
    let n = forma.iter().product::<usize>();
    let x = azar(n, 11);
    let en = |i: usize| [i / 378, i / 18 % 21, i / 9 % 2, i % 9];
    for ejes in [vec![0], vec![1], vec![3], vec![0, 2], vec![1, 3], vec![0, 1, 2, 3]] {
        let sale: Vec<usize> = (0..4).map(|a| if ejes.contains(&a) { 1 } else { forma[a] }).collect();
        let mut grupos = vec![Vec::new(); sale.iter().product()];
        for (i, v) in x.iter().enumerate() {
            let c = en(i);
            grupos[(0..4).fold(0, |s, a| s * sale[a] + if ejes.contains(&a) { 0 } else { c[a] })].push(f64::from(*v));
        }
        let hace = |f: &dyn Fn(&[f64]) -> f64| grupos.iter().map(|g| f(g)).collect::<Vec<_>>();
        let ops = ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceL2", "ReduceSumSquare"];
        let salen = ["y0", "y1", "y2", "y3", "y4", "y5"];
        let nodos = ops.iter().zip(salen).map(|(o, y)| nodo(o, &["x", "e"], &[y], &[])).collect();
        let ejes_ = i(&ejes.iter().map(|&e| e as i64).collect::<Vec<_>>());
        let m = Modelo { opset: 18, nodos, entran: vec![("x", f(&forma.map(|d| d as u64), &x))], pesos: vec![("e", ejes_)], salen: salen.to_vec() };
        for op in DOS {
            let s = corre(&m, op);
            s.cerca("suma", 0, &hace(&|g| g.iter().sum()));
            s.cerca("media", 1, &hace(&|g| g.iter().sum::<f64>() / g.len() as f64));
            s.cerca("mayor", 2, &hace(&|g| g.iter().copied().fold(f64::MIN, f64::max)));
            s.cerca("menor", 3, &hace(&|g| g.iter().copied().fold(f64::MAX, f64::min)));
            s.cerca("norma", 4, &hace(&|g| g.iter().map(|x| x * x).sum::<f64>().sqrt()));
            s.cerca("cuadrados", 5, &hace(&|g| g.iter().map(|x| x * x).sum()));
        }
    }
}

#[test]
fn ordenar_respeta_los_empates_los_ceros_y_los_nan() {
    // Con repetidos, −0 y 0 iguales, y los NaN por encima de todo. 131 no llena los bloques.
    for n in [1usize, 7, 8, 9, 64, 131, 700] {
        let mut x = azar(n, 12);
        for (j, v) in [(3, -0.0), (5, f32::NAN), (6, 0.0), (20, f32::NEG_INFINITY), (99, f32::INFINITY), (100, f32::NAN)] {
            if j < n {
                x[j] = v;
            }
        }
        let peso = |v: f32| if v.is_nan() { (1, 0.0) } else { (0, v + 0.0) };
        let mut sube: Vec<usize> = (0..n).collect();
        sube.sort_by(|&a, &b| peso(x[a]).partial_cmp(&peso(x[b])).unwrap());
        let mut baja: Vec<usize> = (0..n).collect();
        baja.sort_by(|&a, &b| peso(x[b]).partial_cmp(&peso(x[a])).unwrap());
        for k in [1, n.min(10), n / 2 + 1, n] {
            let k = k.min(n);
            for (mayor, orden) in [(1, &baja), (0, &sube)] {
                let s = corre(&uno(11, "TopK", &[ai("largest", mayor)], &[("x", f(&[n as u64], &x))], &[("k", i(&[k as i64]))], &["v", "i"]), &[]);
                assert_eq!(s.i64(1), orden[..k].iter().map(|&j| j as i64).collect::<Vec<_>>(), "{n}, {k}, {mayor}");
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&s.f32(0)), bits(&orden[..k].iter().map(|&j| x[j]).collect::<Vec<_>>()), "{n}, {k}, {mayor}");
            }
        }
    }
    // `Unique` con el orden de aparición y con los valores ordenados.
    let x = [2.0f32, 1.0, 1.0, 3.0, 4.0, 3.0];
    for (ord, v, pri, inv, cu) in [(1, [1.0f32, 2.0, 3.0, 4.0], [1i64, 0, 3, 4], [1i64, 0, 0, 2, 3, 2], [2i64, 1, 2, 1]), (0, [2.0, 1.0, 3.0, 4.0], [0, 1, 3, 4], [0, 1, 1, 2, 3, 2], [1, 2, 2, 1])] {
        let s = corre(&uno(11, "Unique", &[ai("sorted", ord)], &[("x", f(&[6], &x))], &[], &["y", "p", "i", "c"]), &[]);
        assert!(s.n.iter().all(|&n| n == 4), "{:?}", s.n);
        assert_eq!((&s.f32(0)[..4], &s.i64(1)[..4], &s.i64(2)[..], &s.i64(3)[..4]), (&v[..], &pri[..], &inv[..], &cu[..]));
    }
}

#[test]
fn cuantizar_redondea_al_par_y_satura() {
    let x = [0.5f32, 1.5, 2.5, -0.5, -1.5, 254.5, 255.5, 1e9, -1e9, 0.499_999_97, 8_388_607.5, -2.5];
    let nodos = vec![nodo("QuantizeLinear", &["x", "s", "z"], &["y"], &[]), nodo("Round", &["x"], &["r"], &[]), nodo("DequantizeLinear", &["y", "s", "z"], &["w"], &[])];
    let pesos = vec![("s", f(&[1], &[1.0]).solo()), ("z", bytes(U8, &[], &[3]))];
    let s = corre(&Modelo { opset: 13, nodos, entran: vec![("x", f(&[12], &x))], pesos, salen: vec!["y", "r", "w"] }, &[]);
    let par: Vec<f32> = x.iter().map(|v| v.round_ties_even()).collect();
    assert_eq!(s.f32(1).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), par.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let q: Vec<u8> = par.iter().map(|v| (v + 3.0).clamp(0.0, 255.0) as u8).collect();
    assert_eq!(s.y[0], q);
    assert_eq!(s.f32(2), q.iter().map(|&v| f32::from(v) - 3.0).collect::<Vec<_>>());
}

#[test]
fn mover_datos_no_cambia_ningun_valor() {
    let forma = [5usize, 9, 11];
    let x: Vec<f32> = (0..495).map(|v| v as f32).collect();
    let xt = || ("x", f(&[5, 9, 11], &x));
    for p in [[0usize, 2, 1], [2, 0, 1], [1, 0, 2], [2, 1, 0]] {
        let d = p.map(|a| forma[a]);
        let bien: Vec<f32> = (0..495)
            .map(|i| {
                let c = [i / (d[1] * d[2]), i / d[2] % d[1], i % d[2]];
                let mut q = [0; 3];
                (0..3).for_each(|a| q[p[a]] = c[a]);
                x[(q[0] * 9 + q[1]) * 11 + q[2]]
            })
            .collect();
        assert_eq!(corre(&uno(13, "Transpose", &[ais("perm", &p.map(|a| a as i64))], &[xt()], &[], &["y"]), &[]).f32(0), bien, "{p:?}");
    }
    // Grupos de dos y de tres, que se entrelazan.
    for b in [2usize, 3] {
        let (c, h, w) = (2usize, 5usize, 13usize);
        let x = azar(b * b * c * h * w, 25);
        let bien: Vec<f32> = (0..x.len())
            .map(|i| {
                let (q, y, z) = (i / (h * b * w * b), i / (w * b) % (h * b), i % (w * b));
                x[(((y % b * b + z % b) * c + q) * h + y / b) * w + z / b]
            })
            .collect();
        let forma = [1, b * b * c, h, w].map(|d| d as u64);
        let m = uno(13, "DepthToSpace", &[ai("blocksize", b as i64)], &[("x", f(&forma, &x))], &[], &["y"]);
        assert_eq!(corre(&m, &[]).f32(0), bien, "grupos de {b}");
    }
    // Rellenos por los dos lados, más anchos que un registro.
    for (modo, de) in [
        ("reflect", (|v, n| if v < 0 { -v } else if v >= n { 2 * n - 2 - v } else { v }) as fn(i64, i64) -> i64),
        ("edge", |v, n| v.clamp(0, n - 1)),
        ("wrap", |v, n| v.rem_euclid(n)),
        ("constant", |v, n| if v < 0 || v >= n { -1 } else { v }),
    ] {
        let bien: Vec<f32> = (0..5 * 16 * 21)
            .map(|i| {
                let (a, b, c) = (i / (16 * 21), de(i / 21 % 16 - 4, 9), de(i % 21 - 7, 11));
                if b < 0 || c < 0 { 0.0 } else { x[((a * 9 + b) * 11 + c) as usize] }
            })
            .collect();
        let m = uno(19, "Pad", &[texto("mode", modo)], &[xt()], &[("p", i(&[0, 4, 7, 0, 3, 3]))], &["y"]);
        assert_eq!(corre(&m, &[]).f32(0), bien, "{modo}");
    }
    let mut s = corre(&uno(13, "Slice", &[], &[xt()], &[("a", i(&[-1, 1])), ("b", i(&[i64::MIN, 9])), ("e", i(&[2, 1])), ("p", i(&[-3, 2]))], &["y"]), &[]);
    let bien: Vec<f32> = (0..5 * 4 * 4).map(|i| x[(i / 16 * 9 + 1 + i / 4 % 4 * 2) * 11 + 10 - i % 4 * 3]).collect();
    assert_eq!(s.f32(0), bien);
    s = corre(&uno(16, "ScatterND", &[texto("reduction", "add")], &[xt()], &[("i", T { forma: vec![3, 2], ..i(&[0, 0, 4, 8, 0, 0]) }), ("u", f(&[3, 11], &[1.0; 33]))], &["y"]), &[]);
    let suma = |j: usize| [2.0, 0.0, 1.0][if j < 11 { 0 } else if j < 484 { 1 } else { 2 }];
    assert_eq!(s.f32(0), x.iter().enumerate().map(|(j, v)| v + suma(j)).collect::<Vec<_>>());
}

#[test]
fn las_operaciones_con_grafos_dentro_llevan_su_estado() {
    // Diez vueltas o hasta que pase de 40: suma `x` y guarda cada paso.
    let cuerpo = grafo(
        &[nodo("Add", &["a", "x"], &["b"], &[]), nodo("Less", &["b", "t"], &["s"], &[]), nodo("Identity", &["b"], &["p"], &[])],
        &[("t", f(&[1], &[40.0]).solo())],
        &[valor("v", Some((I64, &[]))), valor("c", Some((BOOL, &[]))), valor("a", Some((F32, &[])))],
        &["s", "b", "p"],
    );
    let nodos = vec![nodo("Loop", &["n", "", "i"], &["y", "z"], &[ag("body", &cuerpo)])];
    for (x, vueltas) in [(9.0f32, 5u64), (1.0, 10)] {
        let m = Modelo { opset: 16, nodos: nodos.clone(), entran: vec![("x", f(&[1], &[x]).solo()), ("i", f(&[1], &[0.0]).solo())], pesos: vec![("n", i(&[10]).solo())], salen: vec!["y", "z"] };
        let s = corre(&m, &[]);
        assert_eq!((s.f32(0), &s.n[..]), (vec![x * vueltas as f32], &[vueltas][..]));
        assert_eq!(s.f32(1)[..vueltas as usize], (1..=vueltas).map(|k| x * k as f32).collect::<Vec<_>>());
    }
    let rama = |op: &str| grafo(&[nodo(op, &["x"], &["r"], &[])], &[], &[], &["r"]);
    for (c, bien) in [(1u8, [2.0f32, 3.0]), (0, [-2.0, -3.0])] {
        let nodos = vec![nodo("If", &["c"], &["y"], &[ag("then_branch", &rama("Identity")), ag("else_branch", &rama("Neg"))])];
        let m = Modelo { opset: 16, nodos, entran: vec![("c", bytes(BOOL, &[], &[c])), ("x", f(&[2], &[2.0, 3.0]))], pesos: vec![], salen: vec!["y"] };
        assert_eq!(corre(&m, &[]).f32(0), bien);
    }
}

#[test]
fn una_red_recurrente_sigue_la_formula() {
    let (t, l, e, h) = (6usize, 2usize, 5usize, 4usize);
    let peque = |n, s| azar(n, s).iter().map(|v| v * 0.0625).collect::<Vec<f32>>();
    let (x, w, r, b) = (peque(t * l * e, 13), peque(4 * h * e, 14), peque(4 * h * h, 15), peque(8 * h, 16));
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let (mut ho, mut co, mut y) = (vec![0.0f64; l * h], vec![0.0f64; l * h], Vec::new());
    for s in 0..t {
        let antes = ho.clone();
        for i in 0..l * h {
            let (q, j) = (i / h, i % h);
            // Las puertas van en el orden entrada, salida, olvido y celda.
            let g = |p: usize| {
                let f = p * h + j;
                (0..e).map(|a| f64::from(w[f * e + a]) * f64::from(x[(s * l + q) * e + a])).sum::<f64>()
                    + (0..h).map(|a| f64::from(r[f * h + a]) * antes[q * h + a]).sum::<f64>()
                    + f64::from(b[f])
                    + f64::from(b[4 * h + f])
            };
            co[i] = sig(g(2)) * co[i] + sig(g(0)) * g(3).tanh();
            ho[i] = sig(g(1)) * co[i].tanh();
        }
        y.extend_from_slice(&ho);
    }
    let d = |x: &[usize]| x.iter().map(|&x| x as u64).collect::<Vec<_>>();
    let pesos = [("w", f(&d(&[1, 4 * h, e]), &w)), ("r", f(&d(&[1, 4 * h, h]), &r)), ("b", f(&d(&[1, 8 * h]), &b))];
    for ops in DOS {
        let s = corre(&uno(14, "LSTM", &[ai("hidden_size", h as i64)], &[("x", f(&d(&[t, l, e]), &x))], &pesos, &["y", "h", "c"]), ops);
        s.cerca("todos los pasos", 0, &y);
        s.cerca("el último", 1, &ho);
        s.cerca("la celda", 2, &co);
    }
}

#[test]
fn la_transformada_da_la_suma_directa() {
    for n in [8usize, 12, 17, 45] {
        let x: Vec<f32> = azar(n, 17).iter().map(|v| v * 0.125).collect();
        let bien: Vec<f64> = (0..2 * n)
            .map(|i| {
                let a = |j: usize| -2.0 * std::f64::consts::PI * ((i / 2 * j) % n) as f64 / n as f64;
                (0..n).map(|j| f64::from(x[j]) * if i % 2 == 0 { a(j).cos() } else { a(j).sin() }).sum()
            })
            .collect();
        let m = uno(20, "DFT", &[], &[("x", f(&[1, n as u64, 1], &x))], &[], &["y"]);
        corre(&m, &["--contract=reassoc"]).cerca(&format!("de {n}"), 0, &bien);
    }
}

#[test]
fn recortar_y_elegir_cajas() {
    // Sobre un plano `2·f + c`, la interpolación da el valor justo en el centro de cada casilla.
    let x: Vec<f32> = (0..2 * 100).map(|i| (i % 100 / 10 * 2 + i % 10) as f32 + (i / 100 * 50) as f32).collect();
    let caja = [1.0f32, 2.0, 5.0, 8.0];
    let bien: Vec<f64> = (0..2 * 6).map(|i| 2.0 * (2.0 + (f64::from(i / 2 % 3) + 0.5) * 2.0 - 0.5) + 1.0 + (f64::from(i % 2) + 0.5) * 2.0 - 0.5 + f64::from(i / 6 * 50)).collect();
    for muestras in [2, 0] {
        let ats = [ai("output_height", 3), ai("output_width", 2), ai("sampling_ratio", muestras)];
        let s = corre(&uno(16, "RoiAlign", &ats, &[("x", f(&[1, 2, 10, 10], &x)), ("r", f(&[1, 4], &caja))], &[("i", i(&[0]))], &["y"]), &[]);
        s.cerca(&format!("RoiAlign con {muestras}"), 0, &bien);
    }
    // La segunda caja se solapa con la primera, que tiene menos nota; la tercera va aparte.
    let cajas = f(&[1, 3, 4], &[0.0, 0.0, 1.0, 1.0, 0.0, 0.1, 1.0, 1.1, 0.0, 10.0, 1.0, 11.0]);
    let limite = [("m", i(&[3])), ("u", f(&[1], &[0.5]))];
    let s = corre(&uno(11, "NonMaxSuppression", &[], &[("b", cajas), ("p", f(&[1, 1, 3], &[0.6, 0.9, 0.5]))], &limite, &["y"]), &[]);
    assert_eq!((s.n[0], &s.i64(0)[..6]), (2, &[0, 0, 1, 0, 0, 2][..]));
}

#[test]
fn el_azar_depende_solo_de_la_semilla() {
    let nodos = vec![nodo("RandomUniform", &[], &["y"], &[ais("shape", &[4000]), af("low", -1.0), af("high", 3.0)]), nodo("RandomNormal", &[], &["z"], &[ais("shape", &[4000])])];
    let m = Modelo { opset: 22, nodos, entran: vec![], pesos: vec![], salen: vec!["y", "z"] };
    let (a, b) = (corre(&m, &[]), corre(&m, &[]));
    assert_eq!(a.y, b.y);
    let media = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
    let (u, n) = (a.f32(0), a.f32(1));
    assert!(u.iter().all(|v| (-1.0..3.0).contains(v)) && (media(&u) - 1.0).abs() < 0.1, "{}", media(&u));
    let var = n.iter().map(|v| v * v).sum::<f32>() / 4000.0;
    assert!(media(&n).abs() < 0.1 && (var - 1.0).abs() < 0.15, "{} {var}", media(&n));
}

#[test]
fn los_enteros_y_los_bits_no_pasan_por_flotantes() {
    let a: [i32; 6] = [i32::MAX, -7, 7, i32::MIN + 1, 16_777_217, -1];
    let b: [i32; 6] = [1, 2, -2, -1, 1, 3];
    let e = |x: &[i32]| T { tipo: I32, forma: vec![6], datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let salen = ["y0", "y1", "y2", "y3", "y4"];
    let nodos = ["Add", "Div", "Mod", "BitwiseXor", "Max"].iter().zip(salen).map(|(o, y)| nodo(o, &["a", "b"], &[y], &[])).collect();
    let s = corre(&Modelo { opset: 18, nodos, entran: vec![("a", e(&a)), ("b", e(&b))], pesos: vec![], salen: salen.to_vec() }, &[]);
    let hace = |f: fn(i32, i32) -> i32| a.iter().zip(b).map(|(&a, b)| f(a, b)).collect::<Vec<_>>();
    assert_eq!(s.i32(0), hace(i32::wrapping_add));
    assert_eq!(s.i32(1), hace(|a, b| a / b));
    // `Mod` de enteros lleva el signo del divisor.
    assert_eq!(s.i32(2), hace(|a, b| ((i64::from(a) % i64::from(b) + i64::from(b)) % i64::from(b)) as i32));
    assert_eq!(s.i32(3), hace(|a, b| a ^ b));
    assert_eq!(s.i32(4), hace(i32::max));
}

fn importa_mal(b: &[u8]) -> Option<String> {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("m.onnx"), b).unwrap();
    let o = osirc(&["import-model", "--shapes=auto", "m.onnx", "-o", "m.osir"], d.path());
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.code().is_some_and(|c| c < 100) && !e.contains("panicked") && !e.contains("internal compiler error"), "{:?} {e}", o.status);
    (!o.status.success()).then_some(e)
}

#[test]
fn lo_que_no_se_puede_hacer_se_dice() {
    let x = || ("x", f(&[3, 4], &azar(12, 18)));
    for (dice, m) in [
        ("ImageDecoder", uno(20, "ImageDecoder", &[], &[("x", bytes(U8, &[4], &[1, 2, 3, 4]))], &[], &["y"])),
        ("NoExiste", uno(20, "NoExiste", &[], &[x()], &[], &["y"])),
        ("MatMul", uno(13, "MatMul", &[], &[x(), ("w", f(&[3, 4], &azar(12, 19)))], &[], &["y"])),
        ("Reshape", uno(13, "Reshape", &[], &[x()], &[("s", i(&[5, -1]))], &["y"])),
        ("Concat", uno(13, "Concat", &[ai("axis", 7)], &[x()], &[], &["y"])),
        ("stash_type", uno(17, "LayerNormalization", &[ai("stash_type", 7)], &[x(), ("g", f(&[4], &[1.0; 4]))], &[], &["y"])),
        ("Gelu", uno(20, "Gelu", &[texto("approximate", "otra")], &[x()], &[], &["y"])),
    ] {
        let e = importa_mal(&m.proto()).unwrap_or_else(|| panic!("lo acepta: {dice}"));
        assert!(e.contains(dice), "`{dice}` no sale en: {e}");
    }
}

#[test]
fn un_fichero_estropeado_no_rompe_el_importador() {
    let nodos = vec![nodo("Conv", &["x", "k"], &["h"], &[ais("pads", &[1, 1, 1, 1])]), nodo("Reshape", &["h", "s"], &["g"], &[]), nodo("Softmax", &["g"], &["y"], &[ai("axis", 1)])];
    let pesos = vec![("k", f(&[2, 1, 3, 3], &azar(18, 20))), ("s", i(&[1, -1]))];
    let bien = Modelo { opset: 13, nodos, entran: vec![("x", f(&[1, 1, 4, 4], &azar(16, 21)))], pesos, salen: vec!["y"] }.proto();
    assert!(importa_mal(&bien).is_none());
    let mut s = 1u64;
    for v in 0..160 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mut b = bien.clone();
        let j = (s >> 33) as usize % b.len();
        match v % 3 {
            0 => b.truncate(j),
            1 => b[j] ^= 1 << (s >> 20 & 7),
            _ => b[j] = 255,
        }
        importa_mal(&b);
    }
}
