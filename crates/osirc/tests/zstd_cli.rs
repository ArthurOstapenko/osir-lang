//! El programa `zstd-osir` (`lib/compress/zstd.osir` + `lib/compress/zstd_cli.osir`) frente al
//! `zstd` oficial, en los dos sentidos, y con marcos fijos si no está instalado.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;

const OSIRC: &str = env!("CARGO_BIN_EXE_osirc");

fn tmp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("zstd_cli");
    fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn have(bin: &str) -> bool {
    Command::new(bin).arg("--version").output().is_ok_and(|o| o.status.success())
}

/// El programa con uno o con cuatro hilos, construido una vez para todas las pruebas.
fn exe(threads: usize) -> &'static PathBuf {
    static BUILT: [OnceLock<PathBuf>; 2] = [OnceLock::new(), OnceLock::new()];
    BUILT[threads / 4].get_or_init(|| {
        let exe = tmp(&format!("zstd_osir_{threads}"));
        let script = format!("{}/../../benchmarks/zstd/build_zstd.sh", env!("CARGO_MANIFEST_DIR"));
        let out = Command::new("sh").arg(script).arg(OSIRC).arg(&exe).arg(format!("--threads={threads}")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        exe
    })
}

fn step(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn text(n: usize) -> Vec<u8> {
    let words = [
        "fn main() { println!(\"osir zstd\"); }\n",
        "region.alloc<B>(4096:u64<wrap>, u8<wrap>)\n",
        "io.read_at(fd, %buf, %at, %len, %off, %s, %w)\n",
        "the quick brown fox jumps over the lazy dog 0123456789\n",
    ];
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        v.extend_from_slice(words[(step(&mut s) % 4) as usize].as_bytes());
    }
    v.truncate(n);
    v
}

fn random(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| (step(&mut s) >> 32) as u8).collect()
}

/// Trozos de todo: texto, azar, ceros, pocos símbolos y copias de lo anterior a cualquier distancia.
fn mixed(seed: u64, n: usize) -> Vec<u8> {
    let (mut s, mut v) = (seed, Vec::with_capacity(n + 5000));
    let words = text(9000);
    while v.len() < n {
        let k = (step(&mut s) % 4000) as usize + 1;
        match step(&mut s) % 6 {
            0 => v.extend_from_slice(&words[k..k * 2]),
            1 => v.extend(random(s, k)),
            2 => v.resize(v.len() + k * 8, (s >> 40) as u8),
            3 => v.extend(random(s, k).iter().map(|b| b"aaaabbc\n"[(b & 7) as usize])),
            _ if v.is_empty() => v.push(7),
            _ => {
                let back = (step(&mut s) as usize) % v.len() + 1;
                for _ in 0..k % 700 {
                    v.push(v[v.len() - back]);
                }
            }
        }
    }
    v.truncate(n);
    v
}

/// Marcos llenos, que se comprimen por parejas: copias a las distancias donde cambia algo (los 64 KiB
/// de la tabla cercana y los 2 MiB del marco) y coincidencias de 3 a 70 bytes entre literales sueltos.
fn paired(seed: u64, n: usize) -> Vec<u8> {
    let (mut s, mut v) = (seed, mixed(seed, 70_000));
    while v.len() < n {
        let back = [1, 3, 8, 65_535, 65_536, 65_537, 131_072, (2 << 20) - 1, 2 << 20, (2 << 20) + 1][(step(&mut s) % 10) as usize];
        let (len, lit) = ((step(&mut s) % 68) as usize + 3, (step(&mut s) % 40) as usize);
        let from = v.len() - back.min(v.len());
        for i in 0..len {
            v.push(v[from + i]);
        }
        v.extend(random(s, lit));
    }
    v.truncate(n);
    v
}

/// Pasa `input` por una tubería de verdad.
fn pipe(program: &PathBuf, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(program).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        scope.spawn(move || drop(stdin.write_all(input)));
        child.wait_with_output().unwrap()
    })
}

fn zstd(args: &[&str], input: &[u8]) -> Vec<u8> {
    let out = pipe(&PathBuf::from("zstd"), args, input);
    assert!(out.status.success(), "zstd {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Marcos de `zstd` 1.6.0: nivel 19 con suma, nivel 3 sin tamaño y nivel 1 sin suma.
const FIXED: [(usize, &str); 3] = [
    (700, "\
28b52ffd04689d050072892019307903168a39a4d87858112b0c0c2860290f0ddc0416a6063011f4380db32809f21bd71e4dadfe7e4bfe22f891dd9f\
1cff3679c7decb3219fee5c6f5a742d04631fd9e452e10c1d6e3ce1d7cf50b6267fbfdc6a68831df578f1693d8f0868689d15e9abdfde0192820f28d\
0ab4dda41887949c086188caa232aeb53d36cfdbed0110005a0b10219b423220f0bb4d10d04841b826c242ad3c35d062a41e525491bcc005c0708181\
02e02980a94379029663b7ab"),
    (2500, "\
28b52ffd0458d50800024b2624306bac03b0ac5624150659d18722481dcb928282ec8bd15ff4f5f005decc2e69280b0503eb5a61f838050d01332010\
b09cc1ed0f8f8d770dfa760dfc2939aac21df85d4edc8a2f2c6065b86bd0881f2448a3f3f186939105202395b0a5433c5912aee3f24dea6caab3f758\
9d4917d5195d75f6aa429db5b7e826b475ad304c244e3d8ba4ed09629a6ad03c0bb3220468c131ae2219325c072c2010140134cd07ca3e70cc846b98\
300104b9d004db100c87a06e4c40852770f5c0f2101c99f02d133cf800cf3c6142088e4d188009c32090f7038f6a823b9c6003416020a07e02cb9f40\
d303814170c484613581149eb001c1270dc1604814108b134408a6900c81df7d02819202832b8253a0c088cf7331c4a20e800cc1d0047b"),
    (900, "\
28b52ffd00480d0600020b2623208b5607785e96963a16cf2f2e348e32042044d2e3ee9be37156c329fb7f0d1032c1410d464143c00c08042c0ee1f5\
87c9beb3c87cb306be8c12aa70076e8795dbf18587a30c679119f1834559534ede4eb29200e09bd0753cc49704dd4a0e5b4557125db5c6e80ab287ae\
e6a2ab461de86ab53437612d6b05bbc4f2c4edea30e8d513b7abc334d4a0692c98f420380f7e6f15901d84750b004f2b81c110a180587b8208d91492\
0181df6d0281460a0cae45706aa0c0483d6f15236506"),
];

#[test]
fn fixed_frames_and_every_size() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let osir = exe(4);
    for (n, frame) in FIXED {
        let out = pipe(osir, &["-dc"], &hex(frame));
        assert!(out.status.success() && out.stdout == text(n), "{n}");
    }
    let whole = mixed(3, 5000);
    for n in (0..70).chain([127, 128, 255, 256, 257, 511, 1023, 1024, 4095, 4096, 4097, 5000]) {
        let packed = pipe(osir, &["-c"], &whole[..n]);
        assert!(packed.status.success(), "{n}");
        let back = pipe(osir, &["-dc"], &packed.stdout);
        assert!(back.status.success() && back.stdout == whole[..n], "{n}");
        // Lo peor: la cabecera, la suma y tres bytes por bloque.
        assert!(packed.stdout.len() <= n + 18, "{n}: {}", packed.stdout.len());
    }
}

/// Lo que uno comprime lo descomprime el otro, por fichero y por tubería.
#[test]
fn two_way_interop() {
    if !have("clang") || !have("zstd") {
        eprintln!("[skip] clang or zstd not found");
        return;
    }
    let osir = exe(4);
    let inputs = [
        ("vacio", vec![]),
        ("uno", vec![9]),
        ("texto", text(700_000)),
        ("azar", random(5, 400_000)),
        ("ceros", vec![0; 3_000_000]),
        ("mezcla", mixed(11, 5 << 20)),
        ("justo", mixed(12, 4 << 20)),
        ("bloque", mixed(13, 128 << 10)),
        ("parejas", paired(14, (12 << 20) + 5)),
        ("ceros largos", vec![0; 8 << 20]),
        ("azar largo", random(6, 4 << 20)),
    ];
    std::thread::scope(|scope| {
        for (name, data) in &inputs {
            scope.spawn(move || {
                let (raw, packed, back) = (tmp(&format!("{name}.dat")), tmp(&format!("{name}.zst")), tmp(&format!("{name}.out")));
                fs::write(&raw, data).unwrap();
                for flags in [&[][..], &["-T1"], &["--no-check"]] {
                    let run = Command::new(osir).arg("-qf").args(flags).arg(&raw).arg("-o").arg(&packed).status().unwrap();
                    assert!(run.success(), "{name} {flags:?}");
                    let bytes = fs::read(&packed).unwrap();
                    assert!(zstd(&["-dcq"], &bytes) == *data, "{name} {flags:?}");
                    assert!(pipe(osir, &["-dc"], &bytes).stdout == *data, "{name} {flags:?}");
                    assert!(pipe(osir, &[flags, &["-c"][..]].concat(), data).stdout == bytes, "{name} {flags:?} por tubería");
                }
                for flags in ["-1", "-3", "-7 --no-check", "-13", "-19", "--ultra -22", "--fast=4", "-3 --no-content-size", "-5 --long=27", "-3 -T3 -B600000"] {
                    let args: Vec<&str> = flags.split(' ').chain(["-cq"]).collect();
                    let bytes = zstd(&args, data);
                    fs::write(&packed, &bytes).unwrap();
                    let run = Command::new(osir).arg("-df").arg(&packed).arg("-o").arg(&back).status().unwrap();
                    assert!(run.success() && fs::read(&back).unwrap() == *data, "{name} {flags}");
                    let out = pipe(osir, &["-dc", "-T2"], &bytes);
                    assert!(out.status.success() && out.stdout == *data, "{name} {flags} por tubería");
                }
                for path in [raw, packed, back] {
                    fs::remove_file(path).unwrap();
                }
            });
        }
    });
}

/// Los bytes no dependen de cuántos bloques haya en vuelo ni de los hilos.
#[test]
fn slots_and_threads_do_not_change_the_bytes() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let (serial, parallel) = (exe(1), exe(4));
    let data = mixed(21, (9 << 20) + 17);
    let expected = pipe(serial, &["-c"], &data).stdout;
    for slots in ["-T0", "-T1", "-T2", "-T3", "-T64", "-T999"] {
        for program in [serial, parallel] {
            assert!(pipe(program, &["-c", slots], &data).stdout == expected, "{slots}");
            let back = pipe(program, &["-dc", slots], &expected);
            assert!(back.status.success() && back.stdout == data, "-d {slots}");
        }
    }
}

/// Marcos seguidos, saltables, vacíos, y uno que no cabe entre otros que sí.
#[test]
fn frames_one_after_another() {
    if !have("clang") || !have("zstd") {
        eprintln!("[skip] clang or zstd not found");
        return;
    }
    let osir = exe(4);
    let skip = |n: usize| [&0x184D2A53u32.to_le_bytes()[..], &(n as u32).to_le_bytes(), &vec![7; n]].concat();
    let (small, large) = (mixed(31, 90_000), mixed(32, 7 << 20));
    let parts: [(Vec<u8>, &[u8]); 9] = [
        (skip(0), &[]),
        (pipe(osir, &["-c"], &small).stdout, &small),
        (zstd(&["-3cq"], &large), &large),
        (skip(5_000_000), &[]),
        (zstd(&["-19cq"], &small), &small),
        (pipe(osir, &["-c"], &[]).stdout, &[]),
        (zstd(&["-1cq", "--no-content-size"], &large), &large),
        (pipe(osir, &["-c", "--no-check"], &large).stdout, &large),
        (zstd(&["-3cq"], b"x"), b"x"),
    ];
    let bytes: Vec<u8> = parts.iter().flat_map(|p| p.0.clone()).collect();
    let data: Vec<u8> = parts.iter().flat_map(|p| p.1.to_vec()).collect();
    for slots in ["-T1", "-T2", "-T0"] {
        let out = pipe(osir, &["-dc", slots], &bytes);
        assert!(out.status.success() && out.stdout == data, "{slots}");
    }
    assert!(pipe(osir, &["-dc"], &skip(3)).status.success());
}

/// Pocas distancias que vuelven una y otra vez, para que las tres últimas pasen de un bloque a otro.
fn returning(seed: u64, n: usize) -> Vec<u8> {
    let (mut s, mut v) = (seed, random(seed, 5000));
    let mut known = [1usize, 9, 300, 4000];
    while v.len() < n {
        let r = step(&mut s) as usize;
        if r.is_multiple_of(50) {
            known[r / 64 % 4] = (r >> 20) % v.len().min([40, 3000, 2 << 20][r / 512 % 3]) + 1;
        }
        let back = (known[r / 4096 % 4] - (r / 16384).is_multiple_of(4) as usize).max(1);
        for _ in 0..[3, 5, 9, 40, 400][r / 65536 % 5] {
            v.push(v[v.len() - back]);
        }
        v.extend(random(s, [0, 0, 1, 2, 20][(r >> 32) % 5]));
    }
    v.truncate(n);
    v
}

/// Un marco largo se descifra por trozos a la vez: tablas y distancias de un trozo valen en el siguiente.
#[test]
fn one_long_frame_in_parts() {
    if !have("clang") || !have("zstd") {
        eprintln!("[skip] clang or zstd not found");
        return;
    }
    let inputs = [returning(51, 3 << 20), mixed(52, (5 << 20) + 3), text(6 << 20)];
    std::thread::scope(|scope| {
        for (k, data) in inputs.iter().enumerate() {
            scope.spawn(move || {
                for flags in ["-1", "-3", "-9 --no-check", "-16", "-3 --target-compressed-block-size=1340", "-9 --target-compressed-block-size=5000"] {
                    let args: Vec<&str> = flags.split(' ').chain(["-cq"]).collect();
                    let good = zstd(&args, data);
                    for (threads, slots) in [(1, "-T0"), (4, "-T0"), (4, "-T1"), (4, "-T3")] {
                        let out = pipe(exe(threads), &["-dc", slots], &good);
                        assert!(out.status.success() && out.stdout == *data, "{k} {flags} {slots}");
                    }
                    let mut s = 91 + k as u64;
                    for _ in 0..12 {
                        let mut bad = good.clone();
                        let at = (step(&mut s) as usize) % bad.len();
                        bad[at] ^= 1 << (step(&mut s) % 8);
                        let out = pipe(exe(4), &["-dc"], &bad);
                        let same = out.status.success() && (good[4] & 4 == 0 || out.stdout == *data);
                        assert!(matches!(out.status.code(), Some(3 | 4)) || same, "{k} {flags}: {:?} con el byte {at}", out.status);
                    }
                }
            });
        }
    });
}

/// Lo mismo con marcos hechos a mano: bloques sin comprimir, y otro que pide una tabla que no hay.
#[test]
fn long_frames_by_hand() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    // 2 MiB de ventana y sin tamaño.
    let (mut frame, mut data) = (hex("28b52ffd0058"), vec![]);
    for k in 0..40u8 {
        let raw = k % 3 == 0;
        frame.extend(&((131072u32 << 3) | if raw { 0 } else { 2 }).to_le_bytes()[..3]);
        let part = if raw { random(k as u64 + 1, 131072) } else { vec![k; 131072] };
        frame.extend(&part[..if raw { part.len() } else { 1 }]);
        data.extend(part);
    }
    let end = |block: &str| [&frame[..], &hex(block)].concat();
    // El último: vacío; una secuencia con las tablas «de antes»; y literales con el árbol «de antes».
    let good = end("010000");
    for slots in ["-T0", "-T1", "-T2"] {
        let out = pipe(exe(4), &["-dc", slots], &good);
        assert!(out.status.success() && out.stdout == data, "{slots}");
        // La misma secuencia con las tablas de serie sí vale.
        assert_eq!(pipe(exe(4), &["-t", slots], &end("350000000100000002")).status.code(), Some(0), "{slots}");
        for bad in ["3500000001fc000002", "2d00001340000100"] {
            assert_eq!(pipe(exe(4), &["-t", slots], &end(bad)).status.code(), Some(3), "{bad} {slots}");
            // Las del marco anterior no cuentan.
            let after = [hex(FIXED[0].1), end(bad)].concat();
            assert_eq!(pipe(exe(4), &["-t", slots], &after).status.code(), Some(3), "{bad} {slots}");
        }
        assert_eq!(pipe(exe(4), &["-t", slots], &good[..good.len() - 200_000]).status.code(), Some(3));
    }
}

/// Bloques de nueve octetos con todas las secuencias que caben en 128 KiB: lo más que llega a ocupar un
/// puesto. Con una más, error y no una trampa.
#[test]
fn blocks_with_the_most_sequences() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let frame = |blocks: usize, count: u32| {
        let (mut frame, mut data) = (hex("28b52ffd0058"), random(5, 131072));
        frame.extend(&(131072u32 << 3).to_le_bytes()[..3]);
        frame.extend(&data);
        let many = (count - 32512).to_le_bytes();
        // Sin literales; tres octetos por secuencia, a distancia 4 y 1 por turnos (las repetidas).
        let block = [0, 255, many[0], many[1], 0x54, 0, 0, 0, 1];
        for k in 0..blocks {
            frame.extend(&((9u32 << 3) | 4 | (k == blocks - 1) as u32).to_le_bytes()[..3]);
            frame.extend(block);
            for turn in 0..count as usize {
                let back = if turn.is_multiple_of(2) { 4 } else { 1 };
                for _ in 0..3 {
                    data.push(data[data.len() - back]);
                }
            }
        }
        (frame, data)
    };
    for slots in ["-T0", "-T1", "-T2"] {
        for blocks in [1, 8, 17] {
            let (good, data) = frame(blocks, 43690);
            let out = pipe(exe(4), &["-dc", slots], &good);
            assert!(out.status.success() && out.stdout == data, "{blocks} {slots}");
            for count in [43691, 43699, 43700] {
                let bad = frame(blocks, count).0;
                assert_eq!(pipe(exe(4), &["-t", slots], &bad).status.code(), Some(3), "{blocks} {count} {slots}");
            }
        }
    }
}

/// Un bloque con los literales sin comprimir y una sola secuencia: `ll` literales, `ml` octetos de
/// los que hay `dist` más atrás y el resto de los literales. Las tres tablas, de un solo símbolo.
fn one_copy(lits: &[u8], ll: u32, ml: u32, dist: u32, last: bool) -> Vec<u8> {
    let (lcode, lbits, lbase) = if ll < 16 { (ll, 0, ll) } else { [(16, 1, 16), (21, 2, 28), (22, 3, 32)][(ll >= 28) as usize + (ll >= 32) as usize] };
    let (mcode, mbits, mbase) = match ml {
        3..=34 => (ml - 3, 0, ml),
        59..=66 => (39, 3, 59),
        _ => (44, 8, 259),
    };
    let ocode = (dist + 3).ilog2();
    let bits = (((1u64 << ocode | (dist + 3 - (1 << ocode)) as u64) << mbits | (ml - mbase) as u64) << lbits) | (ll - lbase) as u64;
    // Los bits acaban con un 1, que ya está puesto delante de los de la distancia.
    let mut body = ((lits.len() as u16) << 4 | 4).to_le_bytes().to_vec();
    body.extend(lits);
    body.extend([1, 0x54, lcode as u8, ocode as u8, mcode as u8]);
    body.extend(&bits.to_le_bytes()[..(bits.ilog2() / 8 + 1) as usize]);
    [&((body.len() as u32) << 3 | 4 | last as u32).to_le_bytes()[..3], &body[..]].concat()
}

/// Las copias van por tres caminos según literales, longitud y distancia. Los dos lados de cada
/// límite, en un marco que se abre entero y en otro que se reparte.
#[test]
fn copies_on_both_sides_of_every_limit() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let mut data = random(21, 600);
    let mut blocks = [&(600u32 << 3).to_le_bytes()[..3], &data[..]].concat();
    let (lls, mls, dists) = ([0, 1, 15, 16, 17, 31, 32, 33], [3, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513], [1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 64]);
    let total = lls.len() * mls.len() * dists.len();
    for k in 0..total {
        let (ll, ml, dist) = (lls[k % 8], mls[k / 8 % 12], dists[k / 96]);
        let lits = random(k as u64 + 100, ll as usize + k % 5);
        blocks.extend(one_copy(&lits, ll, ml, dist, k + 1 == total));
        data.extend(&lits[..ll as usize]);
        for _ in 0..ml {
            data.push(data[data.len() - dist as usize]);
        }
        data.extend(&lits[ll as usize..]);
    }
    let whole = [&hex("28b52ffd8058")[..], &(data.len() as u32).to_le_bytes(), &blocks].concat();
    let long = [&hex("28b52ffd0058")[..], &blocks].concat();
    for (name, frame) in [("entero", whole), ("repartido", long)] {
        if have("zstd") {
            assert!(zstd(&["-dcq"], &frame) == data, "{name}: la prueba está mal hecha");
        }
        for slots in ["-T0", "-T1", "-T2"] {
            let out = pipe(exe(4), &["-dc", slots], &frame);
            assert!(out.status.success(), "{name} {slots}: {:?}", out.status);
            let at = out.stdout.iter().zip(&data).position(|(a, b)| a != b);
            assert!(at.is_none() && out.stdout.len() == data.len(), "{name} {slots}: distinto desde {at:?}");
        }
    }
}

/// Cortado o dañado da 3, y nunca se cuelga ni atrapa.
#[test]
fn broken_frames_end_with_their_code() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let osir = exe(4);
    let code = |bytes: &[u8]| pipe(osir, &["-t"], bytes).status.code();
    let mut frames: Vec<Vec<u8>> = FIXED.iter().map(|f| hex(f.1)).collect();
    frames.push(pipe(osir, &["-c"], &mixed(41, 300_000)).stdout);
    let mut s = 77u64;
    for good in &frames {
        let n = good.len();
        let whole = pipe(osir, &["-dc"], good).stdout;
        assert_eq!(code(good), Some(0));
        for cut in [1, 3, 4, 5, 6, 7, 8, 9, 12, n / 3, n / 2, n - 4, n - 1] {
            assert_eq!(code(&good[..cut]), Some(3), "cortado en {cut} de {n}");
        }
        assert_eq!(code(&[&good[..], b"basura"].concat()), Some(3));
        assert_eq!(code(&[&good[..], good].concat()), Some(0));
        for _ in 0..150 {
            let mut bad = good.clone();
            let span = [16, 200, n][(step(&mut s) % 3) as usize].min(n);
            let at = (step(&mut s) as usize) % span;
            bad[at] ^= 1 << (step(&mut s) % 8);
            // Hay bits que no cuentan (relleno, el tamaño de la ventana). Con suma, o da error o
            // salen los mismos datos; sin ella pueden salir otros. Una ventana enorme es 4.
            let out = pipe(osir, &["-dc"], &bad);
            let same = out.status.success() && (good[4] & 4 == 0 || out.stdout == whole);
            assert!(matches!(out.status.code(), Some(3 | 4)) || same, "{:?} con el byte {at}", out.status);
        }
    }
    assert_eq!(code(b""), Some(3));
    assert_eq!(code(b"no es un marco"), Some(3));
    // Con diccionario, o con 256 MiB de ventana: 4.
    assert_eq!(code(&hex("28b52ffd2107050100007a")), Some(4));
    assert_eq!(code(&hex("28b52ffd00900100007a")), Some(4));
    // Un bloque mayor que la ventana que dice el marco (1 KiB).
    assert_eq!(code(&hex("28b52ffd000003200061")), Some(0));
    assert_eq!(code(&hex("28b52ffd00000b200061")), Some(3));
}

#[test]
fn command_line() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let osir = exe(4);
    let dir = tmp("linea");
    fs::create_dir_all(&dir).unwrap();
    let (raw, packed) = (dir.join("x"), dir.join("x.zst"));
    let data = text(20_000);
    fs::write(&raw, &data).unwrap();
    let run = |args: &[&str]| Command::new(osir).current_dir(&dir).args(args).stdin(Stdio::null()).output().unwrap();
    let code = |args: &[&str]| run(args).status.code();
    assert_eq!(code(&["x"]), Some(0));
    assert_eq!(code(&["x"]), Some(1), "no se escribe encima sin -f");
    assert_eq!(code(&["-f", "x"]), Some(0));
    assert_eq!(code(&["-f", "x", "-o", "x"]), Some(1), "ni encima de lo que se lee");
    assert_eq!(fs::read(&raw).unwrap(), data);
    fs::remove_file(&raw).unwrap();
    assert_eq!(code(&["-d", "x.zst"]), Some(0));
    assert_eq!(fs::read(&raw).unwrap(), data);
    assert_eq!(code(&["-d", "x"]), Some(1), "no acaba en .zst");
    assert_eq!(run(&["-dcqk", "x.zst"]).stdout, data);
    assert_eq!(run(&["--decompress", "--stdout", "x.zst"]).stdout, data);
    assert_eq!(code(&["--test", "x.zst"]), Some(0));
    let same = run(&["-c", "x"]).stdout;
    assert_eq!(same, fs::read(&packed).unwrap());
    assert_eq!(run(&["-19", "--ultra", "--long=27", "--fast=3", "-T0", "-c", "x"]).stdout, same);
    for bad in [&["--nada", "x"][..], &["-x", "x"], &["x", "x.zst"], &["x", "-o"], &["-T2x", "x"]] {
        assert_eq!(code(bad), Some(2), "{bad:?}");
    }
    assert_eq!(code(&["no-existe"]), Some(1));
    assert_eq!(code(&["x", "-o", "no/existe"]), Some(1));
    // Una entrada vacía da un marco vacío.
    assert_eq!(pipe(osir, &["-dc"], &run(&["-c"]).stdout).status.code(), Some(0));
    if fs::metadata("/dev/full").is_ok() {
        let out = fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        assert_eq!(Command::new(osir).arg("-c").arg(&raw).stdout(out).status().unwrap().code(), Some(1));
    }
    // En Linux, los de /proc dicen que miden cero y no es verdad.
    if let Ok(cpu) = fs::read("/proc/filesystems") {
        let out = run(&["-c", "/proc/filesystems"]);
        assert_eq!(pipe(osir, &["-dc"], &out.stdout).stdout, cpu);
    }
    fs::remove_dir_all(dir).unwrap();
}
