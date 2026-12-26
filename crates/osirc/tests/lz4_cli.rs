//! Pruebas de interoperabilidad bidireccional del binario completo `lz4` escrito en OSIR
//! (`lib/compress/lz4.osir` + `lib/compress/lz4_cli.osir`) frente al `lz4` oficial.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const OSIRC: &str = env!("CARGO_BIN_EXE_osirc");

fn tmp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("lz4_cli");
    fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn have(bin: &str) -> bool {
    Command::new(bin).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn text_sample(n: usize) -> Vec<u8> {
    let words = [
        "fn main() { println!(\"osir lz4 cli\"); }\n",
        "region.alloc<B>(4096:u64<wrap>, u8<wrap>)\n",
        "io.write_start<P>(fd, %buf, %len, %s, %w)\n",
        "the quick brown fox jumps over the lazy dog 0123456789\n",
    ];
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.extend_from_slice(words[(s as usize) % words.len()].as_bytes());
    }
    v.truncate(n);
    v
}

fn random_sample(n: usize) -> Vec<u8> {
    let mut s = 0x243f6a8885a308d3u64;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        v.extend_from_slice(&s.to_le_bytes());
    }
    v.truncate(n);
    v
}

#[test]
fn lz4_cli_full_two_way_interop() {
    if !have("clang") || !have("lz4") {
        eprintln!("[skip] clang or lz4 not found");
        return;
    }
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let lib = fs::read_to_string(format!("{root}/lib/compress/lz4.osir")).unwrap();
    let cli = fs::read_to_string(format!("{root}/lib/compress/lz4_cli.osir")).unwrap();
    let full = format!("module compress.lz4_cli v1\n{}\n{}", lib.split_once('\n').unwrap().1, cli.split_once('\n').unwrap().1);
    let src = tmp("lz4_cli.osir");
    let exe = tmp("lz4_osir");
    fs::write(&src, &full).unwrap();
    let out = Command::new(OSIRC)
        .arg("build-exe")
        .arg(&src)
        .arg("--threads=4")
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(out.status.success(), "build failed:\n{}", String::from_utf8_lossy(&out.stderr));

    // Datasets: empty, tiny, incompressible random (forces raw blocks), 2 MB text.
    let datasets = [
        ("empty", vec![]),
        ("tiny", b"hello osir!\n!".to_vec()),
        ("rand", random_sample(256 * 1024)),
        ("text", text_sample(2 * 1024 * 1024 + 123)),
    ];

    // 1. OSIR compress -> official `lz4 -t` and `lz4 -d`
    for (name, data) in &datasets {
        let raw = tmp(&format!("{name}.bin"));
        fs::write(&raw, data).unwrap();
        let flag_sets: &[&[&str]] = &[
            &["-f"],
            &["-f", "--no-frame-crc"],
            &["-f", "--content-size"],
            &["-f", "-BX"],
            &["-f", "-B4"],
            &["-f", "-B5"],
            &["-f", "-B6"],
            &["-f", "-B7"],
            &["-f", "-B5", "-BX", "--content-size"],
        ];
        for (fi, flags) in flag_sets.iter().enumerate() {
            let lz = tmp(&format!("{name}.osir.{fi}.lz4"));
            let back = tmp(&format!("{name}.osir.{fi}.out"));
            let st = Command::new(&exe).args(*flags).arg(&raw).arg(&lz).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir compress {name} {flags:?}");
            let st = Command::new("lz4").args(["-t", "-q"]).arg(&lz).status().unwrap();
            assert!(st.success(), "official lz4 -t failed on osir {name} {flags:?}");
            let st = Command::new("lz4").args(["-d", "-q", "-f"]).arg(&lz).arg(&back).status().unwrap();
            assert!(st.success(), "official lz4 -d failed on osir {name} {flags:?}");
            assert_eq!(&fs::read(&back).unwrap(), data, "mismatch osir->lz4 {name} {flags:?}");
            // Also verify OSIR itself tests & decompresses its own output!
            let st = Command::new(&exe).arg("-t").arg(&lz).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir -t failed on osir {name} {flags:?}");
        }
    }

    // 2. Official `lz4` compress -> OSIR `-t` and `-d` (including default -B7+CRC, -BD, -BX, --content-size, --no-frame-crc)
    for (name, data) in &datasets {
        let raw = tmp(&format!("{name}.bin"));
        let official_sets: &[&[&str]] = &[
            &[],
            &["-B4"],
            &["-B5"],
            &["-B6"],
            &["-B7"],
            &["-B4", "-BD"],
            &["-B5", "-BD"],
            &["-B7", "-BD"],
            &["-BX"],
            &["-B4", "-BX", "--content-size"],
            &["-B4", "--no-frame-crc"],
            &["--content-size"],
        ];
        for (fi, flags) in official_sets.iter().enumerate() {
            let lz = tmp(&format!("{name}.off.{fi}.lz4"));
            let back = tmp(&format!("{name}.off.{fi}.out"));
            let st = Command::new("lz4").args(["-q", "-f"]).args(*flags).arg(&raw).arg(&lz).status().unwrap();
            assert!(st.success(), "official compress {name} {flags:?}");
            let st = Command::new(&exe).arg("-t").arg(&lz).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir -t failed on official {name} {flags:?}");
            let st = Command::new(&exe).args(["-df"]).arg(&lz).arg(&back).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir -df failed on official {name} {flags:?}");
            assert_eq!(&fs::read(&back).unwrap(), data, "mismatch lz4->osir {name} {flags:?}");
        }
    }

    // More than two chunks, incompressible data, both checksums and a short tail.
    let large = tmp("pipeline.bin");
    fs::write(&large, random_sample(2 * 4194304 + 17)).unwrap();
    for file in [tmp("empty.bin"), tmp("tiny.bin"), tmp("text.bin"), large] {
        for flags in [
            &["-B4", "-BX", "--content-size"][..], &["-B5", "--no-frame-crc"],
            &["-B6"], &["-B7", "-BX"],
        ] {
            let encode = |extra: &[&str]| {
                let out = Command::new(&exe).arg("-c").args(extra).args(flags).arg(&file).output().unwrap();
                assert!(out.status.success(), "{file:?} {flags:?} {extra:?}");
                out.stdout
            };
            let packed = encode(&["-P"]);
            assert!(packed == encode(&[]), "different frame for {file:?} {flags:?}");
            let frame = tmp("pipeline.lz4");
            fs::write(&frame, packed).unwrap();
            let decoded = Command::new("lz4").args(["-dcq"]).arg(&frame).output().unwrap();
            assert!(decoded.status.success() && decoded.stdout == fs::read(&file).unwrap());
        }
    }

    // 3. Concatenated frames -> OSIR `-d`
    let a = tmp("text.off.0.lz4");
    let b = tmp("rand.off.1.lz4");
    let cat = tmp("concat.lz4");
    let mut cat_bytes = fs::read(&a).unwrap();
    cat_bytes.extend_from_slice(&fs::read(&b).unwrap());
    fs::write(&cat, &cat_bytes).unwrap();
    let cat_out = tmp("concat.out");
    let st = Command::new(&exe).args(["-df"]).arg(&cat).arg(&cat_out).status().unwrap();
    assert_eq!(st.code(), Some(0), "osir concat decode");
    let mut expected = text_sample(2 * 1024 * 1024 + 123);
    expected.extend_from_slice(&random_sample(256 * 1024));
    assert_eq!(fs::read(&cat_out).unwrap(), expected);

    // 4. Pipe stdin -> stdout (compress and decompress)
    let pipe_data = text_sample(300_000);
    let mut c_child = Command::new(&exe).arg("-c").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        c_child.stdin.as_mut().unwrap().write_all(&pipe_data).unwrap();
    }
    let c_out = c_child.wait_with_output().unwrap();
    assert_eq!(c_out.status.code(), Some(0), "pipe compress failed");
    let mut d_child = Command::new(&exe).arg("-dc").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        d_child.stdin.as_mut().unwrap().write_all(&c_out.stdout).unwrap();
    }
    let d_out = d_child.wait_with_output().unwrap();
    assert_eq!(d_out.status.code(), Some(0), "pipe decompress failed");
    assert_eq!(d_out.stdout, pipe_data);

    // Repeated full blocks, a short tail and EOF exactly at a block boundary.
    // Redirect stdout to a file so incompressible data cannot fill the pipe.
    for size in [0, 65536, 2 * 65536 + 17] {
        let data = random_sample(size);
        let packed = tmp("stream.lz4");
        let mut child = Command::new(&exe)
            .args(["-c", "-B4", "-BX"])
            .stdin(Stdio::piped())
            .stdout(fs::File::create(&packed).unwrap())
            .spawn().unwrap();
        use std::io::Write;
        child.stdin.take().unwrap().write_all(&data).unwrap();
        assert!(child.wait().unwrap().success());
        let decoded = Command::new("lz4").args(["-dq", "-c"]).arg(&packed).output().unwrap();
        assert!(decoded.status.success());
        assert_eq!(decoded.stdout, data);
        fs::remove_file(packed).unwrap();
    }
    // A real pipe, including a partial final read and a two-buffer rollover.
    for size in [0, 7, 65536, 4 << 20, (8 << 20) + 37] {
        let data = text_sample(size);
        let packed = tmp("pipe_pipeline.lz4");
        let encode = |extra: &[&str]| {
            use std::io::Write;
            let mut child = Command::new(&exe)
                .args(["-c", "-B4", "-BX", "--no-frame-crc"]).args(extra)
                .stdin(Stdio::piped()).stdout(fs::File::create(&packed).unwrap())
                .spawn().unwrap();
            child.stdin.take().unwrap().write_all(&data).unwrap();
            assert!(child.wait().unwrap().success());
            fs::read(&packed).unwrap()
        };
        let reference = encode(&[]);
        assert!(reference == encode(&["-P"]), "pipe size {size}");
        let decoded = Command::new("lz4").args(["-dq", "-c"]).arg(&packed).output().unwrap();
        assert!(decoded.status.success() && decoded.stdout == data);
    }
    // Redirected stdin uses pread. Cross the reader's 4 MiB refill boundary
    // and make sure the second read does not restart at offset zero.
    let redirected = tmp("redirected");
    let source = text_sample((4 << 20) + 37);
    fs::write(&redirected, &source).unwrap();
    let frame = Command::new(&exe)
        .args(["-c", "-B6"])
        .stdin(fs::File::open(&redirected).unwrap())
        .output().unwrap();
    assert!(frame.status.success());
    fs::write(&redirected, frame.stdout).unwrap();
    let decoded = Command::new("lz4").args(["-dq", "-c"]).arg(&redirected).output().unwrap();
    assert!(decoded.status.success() && decoded.stdout == source);
    fs::remove_file(redirected).unwrap();
    // Also official lz4 pipe -> OSIR -dc pipe
    let mut off_c = Command::new("lz4").args(["-c", "-q"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        off_c.stdin.as_mut().unwrap().write_all(&pipe_data).unwrap();
    }
    let off_c_out = off_c.wait_with_output().unwrap();
    assert!(off_c_out.status.success());
    let mut d_child2 = Command::new(&exe).args(["-dc"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        d_child2.stdin.as_mut().unwrap().write_all(&off_c_out.stdout).unwrap();
    }
    let d_out2 = d_child2.wait_with_output().unwrap();
    assert_eq!(d_out2.status.code(), Some(0), "official pipe -> osir -dc failed");
    assert_eq!(d_out2.stdout, pipe_data);

    // 5. Auto-decompress on `.lz4` extension without `-d`
    let auto_out = tmp("auto.out");
    let st = Command::new(&exe).arg("-f").arg(&a).arg(&auto_out).status().unwrap();
    assert_eq!(st.code(), Some(0));
    assert_eq!(fs::read(&auto_out).unwrap(), text_sample(2 * 1024 * 1024 + 123));

    // 6. Existing output without `-f` fails with exit code 1; corrupted checksum fails with 3.
    let st = Command::new(&exe).arg("-d").arg(&a).arg(&auto_out).status().unwrap();
    assert_eq!(st.code(), Some(1), "expected exit 1 when output exists without -f");

    let mut bad_crc = fs::read(&a).unwrap();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xff;
    let bad_path = tmp("bad_crc.lz4");
    fs::write(&bad_path, &bad_crc).unwrap();
    let st = Command::new(&exe).arg("-t").arg(&bad_path).status().unwrap();
    assert_eq!(st.code(), Some(3), "expected exit 3 on corrupted content checksum");
    let bx_path = tmp("text.off.9.lz4");
    let mut bad_bx = fs::read(&bx_path).unwrap();
    let mid = bad_bx.len() / 2;
    bad_bx[mid] ^= 0xaa;
    let bad_bx_path = tmp("bad_bx.lz4");
    fs::write(&bad_bx_path, &bad_bx).unwrap();
    let st = Command::new(&exe).arg("-t").arg(&bad_bx_path).status().unwrap();
    assert_eq!(st.code(), Some(3), "expected exit 3 on corrupted block checksum");

    // 7. Multi-block parallel -B6 (5 MiB) and -B7 (9 MiB) with/without -BX and --no-frame-crc.
    for (name, size, flag) in [("b6_5m", 5 * 1024 * 1024 + 777, "-B6"), ("b7_9m", 9 * 1024 * 1024 + 333, "-B7")] {
        let data = text_sample(size);
        let raw_p = tmp(&format!("{name}.bin"));
        fs::write(&raw_p, &data).unwrap();
        for (tag, extra) in [("def", vec![]), ("bx", vec!["-BX"]), ("nocrc", vec!["--no-frame-crc"])] {
            let lz4_p = tmp(&format!("{name}.{tag}.lz4"));
            let dec_off = tmp(&format!("{name}.{tag}.off"));
            let dec_osir = tmp(&format!("{name}.{tag}.osir"));
            let st = Command::new(&exe).args(["-f", flag]).args(&extra).arg(&raw_p).arg(&lz4_p).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir encode {name} {tag}");
            let st = Command::new("lz4").args(["-df", "-q"]).arg(&lz4_p).arg(&dec_off).status().unwrap();
            assert!(st.success(), "official decode of osir {name} {tag}");
            assert_eq!(fs::read(&dec_off).unwrap(), data, "mismatch off decode {name} {tag}");
            let st = Command::new(&exe).arg("-df").arg(&lz4_p).arg(&dec_osir).status().unwrap();
            assert_eq!(st.code(), Some(0), "osir decode of osir {name} {tag}");
            assert_eq!(fs::read(&dec_osir).unwrap(), data, "mismatch osir decode {name} {tag}");
        }
    }
}

fn build(name: &str, threads: u32) -> PathBuf {
    let exe = tmp(name);
    let script = format!("{}/../../benchmarks/lz4/build_lz4.sh", env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("sh").arg(script).arg(OSIRC).arg(&exe).arg(format!("--threads={threads}")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    exe
}

/// Los bytes no dependen de cuántos bloques haya en vuelo ni de los hilos, por fichero y por tubería.
#[test]
fn slots_and_threads_do_not_change_the_bytes() {
    if !have("clang") || !have("lz4") {
        eprintln!("[skip] clang or lz4 not found");
        return;
    }
    let (serial, parallel) = (build("slots_serial", 1), build("slots_parallel", 4));
    let (input, packed) = (tmp("slots.data"), tmp("slots.lz4"));
    let mut data = text_sample((9 << 20) + 17);
    // Un bloque sin comprimir y un final que no llena una vuelta de la suma.
    data[..65536].copy_from_slice(&random_sample(65536));
    fs::write(&input, &data).unwrap();
    let run = |exe: &PathBuf, args: &[&str], file: &PathBuf, pipe: bool| {
        let mut c = Command::new(exe);
        c.arg("-c").args(args);
        if pipe {
            // `cat` da una tubería de verdad, con lecturas parciales.
            let mut cat = Command::new("cat").arg(file).stdout(Stdio::piped()).spawn().unwrap();
            let out = c.stdin(cat.stdout.take().unwrap()).output().unwrap();
            cat.wait().unwrap();
            out
        } else {
            c.arg(file).output().unwrap()
        }
    };
    for flags in [&["-B4"][..], &["-B5", "-BX"], &["-B6"], &["-B7", "-BX"], &["-B4", "--no-frame-crc"]] {
        let expected = run(&serial, flags, &input, false);
        assert!(expected.status.success(), "{flags:?}");
        fs::write(&packed, &expected.stdout).unwrap();
        let decoded = Command::new("lz4").args(["-dq", "-c"]).arg(&packed).output().unwrap();
        assert!(decoded.status.success() && decoded.stdout == data, "{flags:?}");
        for slots in ["-T1", "-T2", "-T3", "-T0", "-T64", "-T999"] {
            for pipe in [false, true] {
                let args = [flags, &[slots]].concat();
                assert!(run(&parallel, &args, &input, pipe).stdout == expected.stdout, "{args:?} {pipe}");
                let back = run(&parallel, &["-d", slots], &packed, pipe);
                assert!(back.status.success() && back.stdout == data, "-d {args:?} {pipe}");
            }
        }
        assert!(run(&serial, &["-d"], &packed, true).stdout == data);
    }
    let bad = Command::new(&parallel).args(["-c", "-T2x"]).arg(&input).output().unwrap();
    assert_eq!(bad.status.code(), Some(2));
    for path in [input, packed, serial, parallel] {
        fs::remove_file(path).unwrap();
    }
}

/// Un marco cortado o dañado da 3 y no se cuelga; los saltables y los diccionarios, lo suyo.
/// Descomprime un marco sin sumas comprobando las reglas del bloque: distancias de 1 a 65535
/// dentro de lo ya escrito, cinco literales al final y ninguna coincidencia que empiece en los
/// últimos doce bytes. `lz4 -d` no se queja de todas.
fn strict_blocks(frame: &[u8]) -> (u8, Vec<u8>) {
    let u32_at = |p: usize| u32::from_le_bytes(frame[p..p + 4].try_into().unwrap());
    assert_eq!(u32_at(0), 0x184D_2204);
    assert_eq!(frame[4] & 0x1c, 0, "sin sumas ni tamaño");
    let (mut p, mut out) = (7, Vec::new());
    loop {
        let word = u32_at(p);
        p += 4;
        if word == 0 {
            assert_eq!(p, frame.len());
            return (frame[5] >> 4, out);
        }
        let b = &frame[p..p + (word & 0x7fff_ffff) as usize];
        p += b.len();
        if word >> 31 == 1 {
            out.extend_from_slice(b);
            continue;
        }
        let (start, mut q, mut last) = (out.len(), 0, None);
        let long = |q: &mut usize, nibble: u8| {
            let mut n = nibble as usize;
            if nibble == 15 {
                loop {
                    n += b[*q] as usize;
                    *q += 1;
                    if b[*q - 1] != 255 {
                        break;
                    }
                }
            }
            n
        };
        loop {
            let token = b[q];
            q += 1;
            let lits = long(&mut q, token >> 4);
            out.extend_from_slice(&b[q..q + lits]);
            q += lits;
            if q == b.len() {
                if let Some(at) = last {
                    assert!(lits >= 5, "{lits} literales al final");
                    assert!(out.len() - at >= 12, "coincidencia a {} del final", out.len() - at);
                }
                break;
            }
            let dist = u16::from_le_bytes([b[q], b[q + 1]]) as usize;
            q += 2;
            let len = long(&mut q, token & 15) + 4;
            assert!(dist >= 1 && dist <= out.len() - start, "distancia {dist} en {}", out.len() - start);
            last = Some(out.len());
            for _ in 0..len {
                out.push(out[out.len() - dist]);
            }
        }
    }
}

/// Trozos ya vistos, a distancias y con longitudes elegidas en torno a los límites del bucle
/// corto del compresor (8, 16 y 24 bytes de una vez, 273 en un byte, 65535 de distancia).
fn pieces(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    let mut next = move |k: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 20) as usize % k
    };
    let mut v = if next(2) == 0 { vec![0u8; 1 + next(40)] } else { (0..1 + next(40)).map(|_| next(256) as u8).collect() };
    while v.len() < n {
        let dist = match next(8) {
            0 => 65535,
            1 => 65536,
            2 => 65534 + next(5),
            3 | 4 => 1 + next(9),
            _ => 1 + next(v.len()),
        };
        let len = match next(6) {
            0 => 272 + next(5),
            1 => 15 + next(12),
            2 => 1 + next(600),
            _ => 3 + next(24),
        };
        if dist <= v.len() {
            for _ in 0..len {
                v.push(v[v.len() - dist]);
            }
        }
        for _ in 0..[0, 0, 0, 1, 2, next(20)][next(6)] {
            v.push(if next(3) == 0 { 0 } else { next(256) as u8 });
        }
    }
    v.truncate(n);
    v
}

#[test]
fn blocks_follow_the_format_at_every_edge() {
    if !have("clang") || !have("lz4") {
        eprintln!("[skip] clang or lz4 not found");
        return;
    }
    let exe = build("format", 4);
    let pack = |data: &[u8], flags: &[&str]| {
        let raw = tmp("format.bin");
        fs::write(&raw, data).unwrap();
        let out = Command::new(&exe).args(["-c", "--no-frame-crc"]).args(flags).arg(&raw).output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{} bytes, {flags:?}", data.len());
        out.stdout
    };
    let text = text_sample(400_000);
    let mut inputs: Vec<Vec<u8>> = Vec::new();
    for n in (0..76).chain([65535, 65536, 65537, 65547, 65548, 65566, 131_101]) {
        inputs.extend([vec![0; n], text[..n].to_vec(), b"ab".iter().copied().cycle().take(n).collect()]);
    }
    for k in 0..160u64 {
        inputs.push(pieces(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(k + 1), [40, 300, 5_000, 65_536 + 90, 180_000][k as usize % 5] + k as usize));
    }
    for (i, data) in inputs.iter().enumerate() {
        let flags: &[&str] = [&["-B4"][..], &[]][i % 2];
        let (code, back) = strict_blocks(&pack(data, flags));
        assert!(back == *data, "entrada {i} de {} bytes", data.len());
        // Sin opciones, bloques de 1 MiB.
        assert_eq!(code, if i % 2 == 0 { 4 } else { 6 });
    }
    // El fichero no sale mayor que el de `lz4`, con sus bloques o sin opciones.
    let source = fs::read(format!("{}/../../lib/compress/lz4_cli.osir", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let raw = tmp("format.bin");
    for flags in [&["-B4"][..], &[]] {
        let ours = pack(&source, flags).len();
        let theirs = Command::new("lz4").args(["-q", "-c", "--no-frame-crc"]).args(flags).arg(&raw).output().unwrap().stdout.len();
        assert!(ours <= theirs, "{flags:?}: {ours} frente a {theirs} de lz4");
    }
}

/// `n` bytes al azar con parejas de cinco bytes distintos que dan la misma casilla de la tabla
/// del compresor: `lz4_mix` y `lz4_entry` guardan la mezcla más la posición, y aquí las dos sumas
/// son iguales. Quien lo tome por una distancia escribe una coincidencia de cero.
fn collisions(seed: u64, n: usize) -> (Vec<u8>, usize) {
    const MIX: u64 = 506_832_829;
    let program = include_str!("../../../lib/compress/lz4_cli.osir");
    assert!(program.contains(&format!("u64.mul<wrap>(five, {MIX}:u64<wrap>)")), "otra mezcla: cambia MIX");
    let mix = |five: u64| five.wrapping_mul(MIX);
    let slot = |h: u64| h >> 27 & 8191;
    let mut inverse = MIX as u32;
    for _ in 0..5 {
        inverse = inverse.wrapping_mul(2u32.wrapping_sub((MIX as u32).wrapping_mul(inverse)));
    }
    let mut data = random_sample(n);
    let (mut made, mut at) = (0, 100 + seed as usize % 50);
    while at + 700 < n {
        let dist = 20 + (at * 7 + seed as usize) % 600;
        let five = (0..5).fold(0u64, |v, k| v | u64::from(data[at + k]) << (8 * k));
        let low = (mix(five) as u32).wrapping_sub(dist as u32).wrapping_mul(inverse);
        if let Some(top) = (0..256u64).find(|top| slot(mix(u64::from(low) | top << 32)) == slot(mix(five))) {
            data[at + dist..at + dist + 4].copy_from_slice(&low.to_le_bytes());
            data[at + dist + 4] = top as u8;
            made += 1;
        }
        at += 640;
    }
    (data, made)
}

#[test]
fn equal_slots_of_different_bytes_are_not_a_match() {
    if !have("clang") || !have("lz4") {
        eprintln!("[skip] clang or lz4 not found");
        return;
    }
    let exe = build("collisions", 4);
    let raw = tmp("collisions.bin");
    for (seed, n) in [(1, 60_000), (2, 65_536), (3, 300_000), (4, (1 << 20) + 5_000), (5, 4 << 20)] {
        let (data, made) = collisions(seed, n);
        assert!(made * 1000 > n, "{made} parejas en {n} bytes");
        fs::write(&raw, &data).unwrap();
        for flags in [&["-B4"][..], &["-B5"], &["-B6"], &["-B7"]] {
            let out = Command::new(&exe).args(["-c", "--no-frame-crc"]).args(flags).arg(&raw).output().unwrap();
            assert!(out.status.success());
            assert!(strict_blocks(&out.stdout).1 == data, "{n} bytes, {flags:?}");
        }
    }
    fs::remove_file(raw).unwrap();
    fs::remove_file(exe).unwrap();
}

/// Cuando un tramo acaba, se queda con la mitad de lo que le falta al más atrasado: con partes
/// que encogen mucho y otras nada, eso pasa varias veces en el mismo bloque.
#[test]
fn a_block_of_uneven_parts_is_split_again() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let exe = build("uneven", 8);
    let raw = tmp("uneven.bin");
    let (noise, words) = (random_sample(4 << 20), text_sample(4 << 20));
    for n in [(1 << 20) - 7, 1 << 20, 4 << 20] {
        for part in 0..12 {
            // Ruido en un cuarto o en un dieciseisavo, y texto o un byte repetido en lo demás.
            let (at, len) = if part < 4 { (part * n / 4, n / 4) } else { ((2 * part - 7) * n / 16, n / 16) };
            let mut data = if part % 2 == 0 { vec![7; n] } else { words[..n].to_vec() };
            data[at..at + len].copy_from_slice(&noise[..len]);
            fs::write(&raw, &data).unwrap();
            for block in ["-B4", "-B6", "-B7"] {
                let run = |threads: &str| Command::new(&exe).args(["-c", "--no-frame-crc", block, threads]).arg(&raw).output().unwrap().stdout;
                let frame = run("-T1");
                assert!(strict_blocks(&frame).1 == data, "{n} bytes, parte {part}, {block}");
                assert!(frame == run("-T8"), "{n} bytes, parte {part}, {block}: con ocho hilos sale otra cosa");
            }
        }
    }
    fs::remove_file(raw).unwrap();
    fs::remove_file(exe).unwrap();
}

/// Coincidencias que se pisan a sí mismas, con todas las distancias cortas y longitudes a los dos
/// lados de cada potencia de dos: el descompresor copia cada vez el doble. El bloque se hace a mano
/// y acaba justo en los 64 KiB que caben.
#[test]
fn a_match_repeats_its_own_bytes() {
    if !have("clang") {
        eprintln!("[skip] clang not found");
        return;
    }
    let exe = build("repeats", 4);
    let file = tmp("repeats.lz4");
    let noise = random_sample(1 << 16);
    let count = |block: &mut Vec<u8>, nibble: usize| {
        if nibble >= 15 {
            block.extend(vec![255; (nibble - 15) / 255]);
            block.push(((nibble - 15) % 255) as u8);
        }
    };
    let sequence = |block: &mut Vec<u8>, raw: &mut Vec<u8>, lit: usize, dist: usize, len: usize| {
        block.push((lit.min(15) << 4 | (len - 4).min(15)) as u8);
        count(block, lit);
        let from = raw.len();
        block.extend(&noise[from..from + lit]);
        raw.extend(&noise[from..from + lit]);
        block.extend((dist as u16).to_le_bytes());
        count(block, len - 4);
        for _ in 0..len {
            raw.push(raw[raw.len() - dist]);
        }
    };
    let frame = |block: &[u8]| [&[0x04, 0x22, 0x4D, 0x18, 0x60, 0x40, 0x82][..], &(block.len() as u32).to_le_bytes(), block, &[0; 4]].concat();
    let unpack = |block: &[u8]| {
        fs::write(&file, frame(block)).unwrap();
        Command::new(&exe).args(["-q", "-d", "-c"]).arg(&file).output().unwrap()
    };
    for dist in (1..=40).chain([63, 64, 65, 255, 256]) {
        let (mut block, mut raw) = (vec![], vec![]);
        // Con los literales justos, la coincidencia empieza en el primero; con más, detrás.
        for len in (4..=40).chain([63, 64, 65, 96, 97, 127, 128, 129, 255, 256, 257, 4999]) {
            sequence(&mut block, &mut raw, dist + len % 3, dist, len);
        }
        assert!(raw.len() < 1 << 16);
        let left = (1 << 16) - raw.len();
        sequence(&mut block, &mut raw, dist, dist, left - dist - 5);
        block.push(5 << 4);
        block.extend(b"final");
        raw.extend(b"final");
        assert_eq!(raw.len(), 1 << 16);
        let out = unpack(&block);
        assert!(out.status.success() && out.stdout == raw, "distancia {dist}");
        if have("lz4") {
            assert!(Command::new("lz4").args(["-q", "-d", "-c"]).arg(&file).output().unwrap().stdout == raw, "distancia {dist}: el bloque está mal hecho");
        }
    }
    // Distancia 0, anterior al principio, y una longitud que no cabe en el bloque.
    for (dist, len) in [(0u16, 40), (0, 5000), (9, 40), (9, 5000), (3, 70_000)] {
        let mut block = vec![0x8F];
        block.extend(b"principi");
        block.extend(dist.to_le_bytes());
        count(&mut block, len - 4);
        block.extend(b"\x50final");
        assert_eq!(unpack(&block).status.code(), Some(3), "distancia {dist}, longitud {len}");
    }
    fs::remove_file(file).unwrap();
    fs::remove_file(exe).unwrap();
}

#[test]
fn broken_frames_end_with_their_code() {
    if !have("clang") || !have("lz4") {
        eprintln!("[skip] clang or lz4 not found");
        return;
    }
    let exe = build("broken", 4);
    let (raw, file) = (tmp("broken.data"), tmp("broken.lz4"));
    let data = text_sample((2 << 20) + 5);
    fs::write(&raw, &data).unwrap();
    let code = |bytes: &[u8]| {
        fs::write(&file, bytes).unwrap();
        let by_name = Command::new(&exe).arg("-t").arg(&file).status().unwrap().code();
        let mut cat = Command::new("cat").arg(&file).stdout(Stdio::piped()).spawn().unwrap();
        let by_pipe = Command::new(&exe).args(["-t", "-"]).stdin(cat.stdout.take().unwrap()).status().unwrap().code();
        cat.wait().unwrap();
        assert_eq!(by_name, by_pipe);
        by_name
    };
    for flags in [&["-B4", "-BX", "--content-size"][..], &["-B7"], &["-B4", "-BD"]] {
        let good = Command::new("lz4").args(["-q", "-c"]).args(flags).arg(&raw).output().unwrap().stdout;
        assert_eq!(code(&good), Some(0), "{flags:?}");
        let n = good.len();
        for cut in [1, 4, 6, 7, 9, 14, 15, 18, 19, 20, 30, n / 3, n / 2, n - 9, n - 8, n - 5, n - 4, n - 1] {
            assert_eq!(code(&good[..cut]), Some(3), "{flags:?} cortado en {cut}");
        }
        // Lo que sobra detrás no es un marco; un marco saltable, aunque sea grande, sí.
        assert_eq!(code(&[&good[..], b"basura"].concat()), Some(3));
        let mut skip = 0x184D2A53u32.to_le_bytes().to_vec();
        skip.extend(5_000_000u32.to_le_bytes());
        skip.resize(8 + 5_000_000, 7);
        assert_eq!(code(&[&skip[..], &good, &skip, &good].concat()), Some(0));
        assert_eq!(code(&[&good[..], &skip[..skip.len() - 1]].concat()), Some(3));
        // Versión, reservados, suma de la cabecera, bloque mayor que el máximo y suma final.
        for (at, bit) in [(4, 0x80), (4, 0x02), (5, 0x80), (6, 0x01), (n - 1, 0x40)] {
            let mut bad = good.clone();
            bad[at] ^= bit;
            assert_eq!(code(&bad), Some(3), "{flags:?} byte {at}");
        }
    }
    assert_eq!(code(b""), Some(0));
    // Un diccionario no se admite: 4.
    let mut dict = vec![0x04, 0x22, 0x4d, 0x18, 0x61, 0x40, 1, 0, 0, 0, 0];
    dict.extend([0; 4]);
    assert_eq!(code(&dict), Some(4));
    // Escribir en una salida que falla es un error de E/S.
    if fs::metadata("/dev/full").is_ok() {
        let out = fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        assert_eq!(Command::new(&exe).arg("-c").arg(&raw).stdout(out).status().unwrap().code(), Some(1));
    }
    for path in [raw, file, exe] {
        fs::remove_file(path).unwrap();
    }
}

#[test]
#[ignore = "reads a sparse 4 GiB input; run explicitly on a 64-bit host"]
fn frame_checksum_survives_length_wrap() {
    let dir = tmp("xxh_wrap");
    fs::create_dir_all(&dir).unwrap();
    let input = dir.join("sparse");
    let packed = dir.join("sparse.lz4");
    let exe = build("wrap", 4);

    // At 2^32 + 7, total_lo alone would select the short-input digest.
    fs::File::create(&input).unwrap().set_len((1u64 << 32) + 7).unwrap();
    let mut reference = None;
    for slots in ["-T1", "-T0"] {
        let out = Command::new(&exe)
            .args(["-c", slots, "-B7", "--content-size"]).arg(&input).output().unwrap();
        assert!(out.status.success());
        if let Some(bytes) = &reference {
            assert!(bytes == &out.stdout, "{slots}: different frame");
        } else {
            fs::write(&packed, &out.stdout).unwrap();
            assert!(Command::new("lz4").arg("-t").arg(&packed).status().unwrap().success());
            // Decode with the mutable incremental checksum path as well.
            assert!(Command::new(&exe).arg("-t").arg(&packed).status().unwrap().success());
            reference = Some(out.stdout);
        }
    }
    fs::remove_dir_all(dir).unwrap();
    fs::remove_file(exe).unwrap();
}
