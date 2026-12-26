//! Compilación nativa de LLVM IR a WebAssembly (`--target=wasm32`).
//!
//! Optimiza el IR como `wasm64` (porque los índices de OSIR son de 64 bits y con
//! punteros de 32 LLVM vectoriza el cálculo de direcciones), escalariza las cadenas
//! vectoriales de direcciones de carril 0, opcionalmente baja `fmuladd`/`contract` a
//! `wasm.relaxed.madd` (sin tocar `fma` IEEE estricto) y enlaza el objeto `wasm32`
//! junto a `runtime/osir_wasm.c`.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const APOYO_C: &str = include_str!("../../../runtime/osir_wasm.c");
const MADD: &str = "@llvm.wasm.relaxed.madd.v4f32";
const V4: &str = "<4 x float>";
/// El producto de bytes con un operando probado en `[0, 127]` que emite `osir-llvm`, y su equivalente relajado.
const DOT_I7: &str = osir_llvm::WASM_DOT_I7;
const CUERPO_DOT: &str = "  %r = call <4 x i32> @llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed(<16 x i8> %a, <16 x i8> %b, <4 x i32> %acc)\n  ret <4 x i32> %r\n";
const DECL_DOT: &str = "\ndeclare <4 x i32> @llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed(<16 x i8>, <16 x i8>, <4 x i32>)\n";
const DECL_MADD: &str = "\ndeclare <4 x float> @llvm.wasm.relaxed.madd.v4f32(<4 x float>, <4 x float>, <4 x float>)\n";

/// Funciones públicas exportadas del módulo LLVM IR.
pub fn exportadas(ll: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in ll.lines() {
        let Some(rest) = line.strip_prefix("define ") else { continue };
        if rest.starts_with("internal ") || rest.starts_with("private ") {
            continue;
        }
        let Some(at) = rest.find('@') else { continue };
        let after = &rest[at + 1..];
        let Some(paren) = after.find('(') else { continue };
        let name = &after[..paren];
        if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')) {
            out.push(name.to_string());
        }
    }
    out
}

/// Cambia `@llvm.fmuladd.vNf32` por `@llvm.wasm.relaxed.madd.v4f32` en bloques de 4 carriles.
/// No toca `@llvm.fma.*` estrictos.
pub fn fusiona(ll: &str) -> Result<String, String> {
    let mut usados = BTreeSet::new();
    let needle = "@llvm.fmuladd.v";
    let mut scan = ll;
    while let Some(pos) = scan.find(needle) {
        let after = &scan[pos + needle.len()..];
        if let Some(end) = after.find("f32(")
            && let Ok(n) = after[..end].parse::<usize>()
        {
            usados.insert(n);
        }
        scan = &scan[pos + needle.len()..];
    }
    if usados.is_empty() {
        return Ok(ll.to_string());
    }
    let mut out = String::with_capacity(ll.len() + 512);
    for line in ll.lines() {
        if line.starts_with("declare ") && line.contains("@llvm.fmuladd.v") && line.contains("f32(") {
            continue;
        }
        let mut l = line.to_string();
        for &n in &usados {
            let from = format!("@llvm.fmuladd.v{n}f32(");
            let to = format!("@osir.wasm.fma{n}(");
            if l.contains(&from) {
                l = l.replace(&from, &to);
            }
        }
        out.push_str(&l);
        out.push('\n');
    }
    out.push_str(DECL_MADD);
    let lista = |n: usize, base: usize| -> String {
        (0..n).map(|i| format!("i32 {}", base + i)).collect::<Vec<_>>().join(", ")
    };
    for n in usados {
        if !n.is_multiple_of(4) || !n.is_power_of_two() {
            return Err(format!("fmuladd de {n} elementos no admitido en WASM"));
        }
        let t = format!("<{n} x float>");
        let _ = writeln!(out, "define internal {t} @osir.wasm.fma{n}({t} %a, {t} %b, {t} %c) alwaysinline {{");
        if n == 4 {
            let _ = writeln!(out, "  %r = call {V4} {MADD}({V4} %a, {V4} %b, {V4} %c)");
        } else {
            let mut partes = Vec::new();
            for i in (0..n).step_by(4) {
                for x in ['a', 'b', 'c'] {
                    let _ = writeln!(
                        out,
                        "  %{x}{i} = shufflevector {t} %{x}, {t} poison, <4 x i32> <{}>",
                        lista(4, i)
                    );
                }
                let _ = writeln!(out, "  %p{i} = call {V4} {MADD}({V4} %a{i}, {V4} %b{i}, {V4} %c{i})");
                partes.push(format!("%p{i}"));
            }
            let mut k = 4;
            while partes.len() > 1 {
                let mut next = Vec::with_capacity(partes.len() / 2);
                for (i, pair) in partes.as_chunks::<2>().0.iter().enumerate() {
                    let r = if 2 * k == n { "%r".to_string() } else { format!("%j{k}.{i}") };
                    let _ = writeln!(
                        out,
                        "  {r} = shufflevector <{k} x float> {}, <{k} x float> {}, <{} x i32> <{}>",
                        pair[0],
                        pair[1],
                        2 * k,
                        lista(2 * k, 0)
                    );
                    next.push(r);
                }
                partes = next;
                k *= 2;
            }
        }
        let _ = writeln!(out, "  ret {t} %r\n}}\n");
    }
    Ok(out)
}

/// Cambia el cuerpo de [`DOT_I7`] por `i32x4.relaxed_dot_i8x16_i7x16_add_s`. Solo el suyo: con otros intervalos el
/// resultado depende del navegador. Aquí la suma de dos productos no pasa de 32.512 y cabe en 16 bits.
pub fn relaja_bytes(ll: &str) -> String {
    let Some(at) = ll.find(&format!("define internal <4 x i32> @{DOT_I7}(")) else { return ll.to_string() };
    let from = at + ll[at..].find("{\n").map_or(0, |i| i + 2);
    let to = from + ll[from..].find("\n}").map_or(0, |i| i + 1);
    format!("{}{CUERPO_DOT}{}{DECL_DOT}", &ll[..from], &ll[to..])
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

/// Extrae todos los tokens `%ident` de una línea o bloque.
fn ssa_uses(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            if i > start + 1 {
                out.push(&text[start..i]);
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Reescribe llamadas `fma`/`fmuladd` con permiso `contract` y pares `fmul contract` + `fadd contract`
/// en `<4 x float>` hacia `wasm.relaxed.madd` (con `fma = true`) o `@llvm.fmuladd` (con `fma = false`).
/// Nunca toca `@llvm.fma.*` sin `contract`.
pub fn relaja(ll: &str, fma: bool) -> String {
    let mut out = String::with_capacity(ll.len() + 256);
    for line in ll.split_inclusive('\n') {
        out.push_str(&relax_call_line(line, fma));
    }
    if fma {
        out = fuse_contract_pairs(&out);
    }
    for (name, decl) in [
        (MADD, DECL_MADD),
        ("@llvm.fmuladd.v4f32", "\ndeclare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>)\n"),
        ("@llvm.fmuladd.f32", "\ndeclare float @llvm.fmuladd.f32(float, float, float)\n"),
    ] {
        let call = format!("{name}(");
        let declared = out.lines().any(|l| l.starts_with("declare ") && l.contains(&call));
        if out.contains(&call) && !declared {
            out.push_str(decl);
        }
    }
    out
}

fn relax_call_line(line: &str, fma: bool) -> String {
    for (kind, ty, suffix) in [
        ("fma", "<4 x float>", "v4f32"),
        ("fma", "float", "f32"),
        ("fmuladd", "<4 x float>", "v4f32"),
        ("fmuladd", "float", "f32"),
    ] {
        let pat = format!("{ty} @llvm.{kind}.{suffix}(");
        let Some(pos) = line.find(&pat) else { continue };
        let Some(call_pos) = line[..pos].rfind("call ") else { continue };
        let prefix = &line[..call_pos + 5];
        let flags = &line[call_pos + 5..pos];
        let tail = &line[pos + pat.len()..];
        if kind == "fma" && !flags.split_whitespace().any(|w| w == "contract") {
            return line.to_string();
        }
        if fma && suffix == "v4f32" {
            return format!("{prefix}{V4} {MADD}({tail}");
        }
        return format!("{prefix}{flags}{ty} @llvm.fmuladd.{suffix}({tail}");
    }
    line.to_string()
}

fn parse_v4f32_binop<'a>(line: &'a str, op: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let trimmed = line.strip_prefix("  ")?;
    let (lhs, rhs) = trimmed.split_once(" = ")?;
    if !lhs.starts_with('%') {
        return None;
    }
    let after_op = rhs.strip_prefix(op)?.strip_prefix(' ')?;
    let (flags, rest) = after_op.split_once("<4 x float> ")?;
    if !flags.split_whitespace().any(|w| w == "contract") {
        return None;
    }
    let clean = rest.split(", !").next().unwrap_or(rest).trim_end();
    let (a, b) = split_pair_operands(clean)?;
    Some((lhs, a, b))
}

fn split_pair_operands(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let a = s[..i].trim();
                let b = s[i + 1..].trim();
                if !a.is_empty() && !b.is_empty() {
                    return Some((a, b));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn split_functions(ll: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let bytes = ll.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' && ll[i + 1..].starts_with("define ") {
            parts.push(&ll[start..=i]);
            start = i + 1;
        }
        i += 1;
    }
    parts.push(&ll[start..]);
    parts
}

fn fuse_contract_pairs(ll: &str) -> String {
    let mut result = String::with_capacity(ll.len());
    for chunk in split_functions(ll) {
        if !chunk.starts_with("define ") {
            result.push_str(chunk);
            continue;
        }
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for tok in ssa_uses(chunk) {
            *uses.entry(tok).or_default() += 1;
        }
        let mut prods: HashMap<&str, (&str, &str)> = HashMap::new();
        for line in chunk.lines() {
            if let Some((r, a, b)) = parse_v4f32_binop(line, "fmul")
                && uses.get(r).copied() == Some(2)
            {
                prods.insert(r, (a, b));
            }
        }
        if prods.is_empty() {
            result.push_str(chunk);
            continue;
        }
        for line in chunk.split_inclusive('\n') {
            let nl = line.ends_with('\n');
            let raw = line.strip_suffix('\n').unwrap_or(line);
            if let Some((r, a, b)) = parse_v4f32_binop(raw, "fadd") {
                if let Some(&(x, y)) = prods.get(a) {
                    let _ = write!(result, "  {r} = call {V4} {MADD}({V4} {x}, {V4} {y}, {V4} {b})");
                    if nl { result.push('\n'); }
                    continue;
                }
                if let Some(&(x, y)) = prods.get(b) {
                    let _ = write!(result, "  {r} = call {V4} {MADD}({V4} {x}, {V4} {y}, {V4} {a})");
                    if nl { result.push('\n'); }
                    continue;
                }
            }
            result.push_str(line);
        }
    }
    result
}

/// Escalariza cadenas vectoriales `<N x i64>` de direcciones cuyo único uso externo es el carril 0.
pub fn escalariza(ll: &str) -> String {
    let mut out = String::with_capacity(ll.len());
    for chunk in split_functions(ll) {
        if !chunk.starts_with("define ") {
            out.push_str(chunk);
            continue;
        }
        out.push_str(&scalarize_fn(chunk));
    }
    out
}

#[derive(Clone)]
struct VecDef {
    line_idx: usize,
    op: String,
    flags: String,
    rest: String,
}

fn parse_vec_i64_def(line: &str) -> Option<(String, VecDef)> {
    let trimmed = line.strip_prefix("  ")?;
    let (lhs, rhs) = trimmed.split_once(" = ")?;
    if !lhs.starts_with('%') {
        return None;
    }
    let mut parts = rhs.split_whitespace();
    let op = parts.next()?;
    if !matches!(op, "add" | "sub" | "mul" | "shl" | "phi") {
        return None;
    }
    let after_op = rhs.strip_prefix(op)?;
    let vec_pos = after_op.find(" <")?;
    let flags = &after_op[..vec_pos];
    if !flags.split_whitespace().all(|w| matches!(w, "nuw" | "nsw")) {
        return None;
    }
    let after_lt = &after_op[vec_pos + 1..];
    let vec_end = after_lt.find(" x i64> ")?;
    let width_str = &after_lt[1..vec_end];
    if !width_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let rest_raw = &after_lt[vec_end + " x i64> ".len()..];
    let rest = rest_raw.split(", !").next().unwrap_or(rest_raw).to_string();
    Some((lhs.to_string(), VecDef { line_idx: 0, op: op.to_string(), flags: flags.to_string(), rest }))
}

fn parse_extract_lane0(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.strip_prefix("  ")?;
    let (lhs, rhs) = trimmed.split_once(" = extractelement <")?;
    let (_, after) = rhs.split_once(" x i64> ")?;
    let var = after.strip_suffix(", i64 0")?;
    if lhs.starts_with('%') && var.starts_with('%') { Some((lhs, var)) } else { None }
}

fn parse_phi_incoming(rest: &str) -> Option<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut s = rest.trim();
    while !s.is_empty() {
        s = s.strip_prefix('[')?.trim_start();
        let close = s.find(']')?;
        let item = &s[..close];
        let (val, blk) = item.rsplit_once(',')?;
        out.push((val.trim().to_string(), blk.trim().to_string()));
        s = s[close + 1..].trim_start();
        if let Some(after) = s.strip_prefix(',') {
            s = after.trim_start();
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn lane0_const(x: &str) -> Option<String> {
    if x == "zeroinitializer" {
        return Some("0".to_string());
    }
    let after = x.strip_prefix("<i64 ")?;
    let end = after.find(|c: char| !c.is_ascii_digit() && c != '-')?;
    Some(after[..end].to_string())
}

fn scalarize_fn(chunk: &str) -> String {
    let mut lines: Vec<String> = chunk.lines().map(str::to_string).collect();
    let trailing_nl = chunk.ends_with('\n');
    let mut defs: HashMap<String, VecDef> = HashMap::new();
    let mut uses: HashMap<String, Vec<usize>> = HashMap::new();
    let mut insertelem: HashMap<String, String> = HashMap::new();
    let mut splats: HashMap<String, String> = HashMap::new();

    for (i, line) in lines.iter().enumerate() {
        if let Some((lhs, mut d)) = parse_vec_i64_def(line) {
            d.line_idx = i;
            defs.insert(lhs, d);
        }
        let body_start = line.strip_prefix("  ").and_then(|t| t.find(" = ")).map_or(0, |p| p + 5);
        for tok in ssa_uses(&line[body_start.min(line.len())..]) {
            uses.entry(tok.to_string()).or_default().push(i);
        }
        if let Some(trimmed) = line.strip_prefix("  ")
            && let Some((lhs, rhs)) = trimmed.split_once(" = insertelement <")
            && let Some((_, rest)) = rhs.split_once(" x i64> poison, i64 ")
            && let Some(val) = rest.strip_suffix(", i64 0")
        {
            insertelem.insert(lhs.to_string(), val.to_string());
        }
    }
    if defs.is_empty() {
        return chunk.to_string();
    }
    for line in &lines {
        if let Some(trimmed) = line.strip_prefix("  ")
            && let Some((lhs, rhs)) = trimmed.split_once(" = shufflevector <")
            && let Some((_, rest)) = rhs.split_once(" x i64> ")
            && let Some((src, tail)) = rest.split_once(", <")
            && tail.contains(" x i64> poison, <")
            && tail.ends_with(" x i32> zeroinitializer")
            && let Some(val) = insertelem.get(src)
        {
            splats.insert(lhs.to_string(), val.clone());
        }
    }

    let mut vale: HashSet<String> = defs.keys().cloned().collect();
    let first_of = |x: &str, vale: &HashSet<String>| -> Option<String> {
        if x.starts_with('%') {
            if defs.contains_key(x) && vale.contains(x) {
                Some(x.to_string())
            } else {
                splats.get(x).cloned()
            }
        } else {
            lane0_const(x)
        }
    };
    loop {
        let before = vale.len();
        let keys: Vec<String> = vale.iter().cloned().collect();
        for v in keys {
            let d = &defs[&v];
            let uses_ok = uses.get(&v).is_none_or(|us| {
                us.iter().all(|&idx| {
                    parse_extract_lane0(&lines[idx]).is_some()
                        || parse_vec_i64_def(&lines[idx]).is_some_and(|(lhs, _)| vale.contains(&lhs))
                })
            });
            let ops_ok = if d.op == "phi" {
                parse_phi_incoming(&d.rest).is_some_and(|inc| inc.iter().all(|(x, _)| first_of(x, &vale).is_some()))
            } else {
                split_pair_operands(&d.rest).is_some_and(|(a, b)| first_of(a, &vale).is_some() && first_of(b, &vale).is_some())
            };
            if !(uses_ok && ops_ok) {
                vale.remove(&v);
            }
        }
        if vale.len() == before {
            break;
        }
    }

    for v in &vale {
        let d = &defs[v];
        lines[d.line_idx] = if d.op == "phi" {
            let inc = parse_phi_incoming(&d.rest).unwrap();
            let items: Vec<String> = inc
                .into_iter()
                .map(|(x, blk)| format!("[ {}, {blk} ]", first_of(&x, &vale).unwrap()))
                .collect();
            format!("  {v} = phi i64 {}", items.join(", "))
        } else {
            let (a, b) = split_pair_operands(&d.rest).unwrap();
            format!(
                "  {v} = {}{} i64 {}, {}",
                d.op,
                d.flags,
                first_of(a, &vale).unwrap(),
                first_of(b, &vale).unwrap()
            )
        };
    }
    for line in &mut lines {
        if let Some((lhs, src)) = parse_extract_lane0(line)
            && vale.contains(src)
        {
            *line = format!("  {lhs} = add i64 {src}, 0");
        }
    }
    let mut res = lines.join("\n");
    if trailing_nl {
        res.push('\n');
    }
    res
}

/// Busca un `clang` con destino `wasm32` y su enlazador (`wasm-ld` o `lld`).
pub fn herramientas() -> Result<(PathBuf, PathBuf), String> {
    let mut clangs: Vec<PathBuf> = Vec::new();
    if let Ok(c) = env::var("CLANG_WASM") && !c.is_empty() {
        clangs.push(PathBuf::from(c));
    }
    let mut ndk_roots = Vec::new();
    if let Ok(n) = env::var("ANDROID_NDK_HOME") && !n.is_empty() {
        ndk_roots.push(PathBuf::from(n));
    }
    if let Ok(home) = env::var("HOME") {
        for sub in ["Library/Android/sdk/ndk", "Android/Sdk/ndk"] {
            let base = Path::new(&home).join(sub);
            if let Ok(rd) = fs::read_dir(base) {
                let mut versions: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
                versions.sort();
                versions.reverse();
                ndk_roots.extend(versions);
            }
        }
    }
    for root in ndk_roots {
        let prebuilt = root.join("toolchains/llvm/prebuilt");
        if let Ok(rd) = fs::read_dir(prebuilt) {
            for e in rd.flatten() {
                clangs.push(e.path().join("bin/clang"));
            }
        }
    }
    clangs.push(PathBuf::from("/opt/homebrew/opt/llvm/bin/clang"));
    clangs.push(PathBuf::from("/usr/local/opt/llvm/bin/clang"));
    clangs.push(PathBuf::from("/usr/bin/clang"));

    let env_lld = env::var("LLD_WASM").ok().filter(|s| !s.is_empty()).map(PathBuf::from);
    for clang in clangs {
        if !clang.exists() {
            continue;
        }
        let Ok(out) = Command::new(&clang).arg("--print-targets").output() else { continue };
        if !out.status.success() || !String::from_utf8_lossy(&out.stdout).contains("wasm32") {
            continue;
        }
        let bin_dir = clang.parent().unwrap_or_else(|| Path::new("."));
        let lld_candidates = [
            env_lld.clone(),
            Some(bin_dir.join("wasm-ld")),
            Some(bin_dir.join("lld")),
            find_in_path("wasm-ld"),
        ];
        if let Some(lld) = lld_candidates.into_iter().flatten().find(|p| p.exists()) {
            return Ok((clang, lld));
        }
    }
    Err("No hay un clang con destino wasm32 y enlazador wasm-ld/lld. Indica CLANG_WASM y LLD_WASM.".into())
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path).map(|d| d.join(name)).find(|p| p.exists())
}

fn strip_target_headers(ll: &str) -> String {
    ll.lines()
        .filter(|l| !l.starts_with("target datalayout = ") && !l.starts_with("target triple = "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// Compila el LLVM IR emitido con `CpuArch::Wasm32` a un módulo `.wasm` autocontenido.
pub fn build_wasm(ll: &str, out_path: &str, relaxed_simd: bool) -> Result<(), String> {
    let (clang, lld) = herramientas()?;
    let tmp = tempfile::tempdir().map_err(|e| format!("wasm tempdir: {e}"))?;
    let base = tmp.path();
    let mut simd = vec!["-msimd128", "-mbulk-memory", "-mnontrapping-fptoint"];
    if relaxed_simd {
        simd.push("-mrelaxed-simd");
    }

    let libre = relaja(ll, false);
    let m_ll = if relaxed_simd { relaja_bytes(&fusiona(&libre)?) } else { libre };
    let m_ll_path = base.join("m.ll");
    let o_ll_path = base.join("o.ll");
    let m_obj = base.join("m.o");
    let apoyo_c = base.join("apoyo.c");
    let apoyo_obj = base.join("apoyo.o");

    fs::write(&m_ll_path, &m_ll).map_err(|e| format!("write m.ll: {e}"))?;
    fs::write(&apoyo_c, APOYO_C).map_err(|e| format!("write apoyo.c: {e}"))?;

    let run_clang = |extra: &[&str]| -> Result<(), String> {
        let out = Command::new(&clang)
            .args(&simd)
            .arg("-Wno-override-module")
            .args(extra)
            .output()
            .map_err(|e| format!("clang ({}): {e}", clang.display()))?;
        if !out.status.success() {
            return Err(format!("clang wasm falló:\n{}", String::from_utf8_lossy(&out.stderr)));
        }
        Ok(())
    };

    run_clang(&[
        "--target=wasm64",
        "-O3",
        "-S",
        "-emit-llvm",
        m_ll_path.to_str().unwrap(),
        "-o",
        o_ll_path.to_str().unwrap(),
    ])?;

    let opt_ll = fs::read_to_string(&o_ll_path).map_err(|e| format!("read o.ll: {e}"))?;
    let clean = escalariza(&relaja(&strip_target_headers(&opt_ll), relaxed_simd));
    fs::write(&o_ll_path, clean).map_err(|e| format!("write o.ll: {e}"))?;

    run_clang(&[
        "--target=wasm32",
        "-O3",
        "-Xclang",
        "-disable-llvm-passes",
        "-c",
        o_ll_path.to_str().unwrap(),
        "-o",
        m_obj.to_str().unwrap(),
    ])?;

    run_clang(&[
        "--target=wasm32",
        "-O2",
        "-nostdlib",
        "-fno-builtin",
        "-c",
        apoyo_c.to_str().unwrap(),
        "-o",
        apoyo_obj.to_str().unwrap(),
    ])?;

    if let Some(parent) = Path::new(out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }

    let mut link = Command::new(&lld);
    if !lld.file_name().is_some_and(|n| n == "wasm-ld") {
        link.args(["-flavor", "wasm"]);
    }
    link.args([
        "--no-entry",
        "--gc-sections",
        "--strip-all",
        "-z",
        "stack-size=1048576",
        "--fatal-warnings",
    ]);
    for name in exportadas(ll) {
        link.arg(format!("--export={name}"));
    }
    link.args([m_obj.to_str().unwrap(), apoyo_obj.to_str().unwrap(), "-o", out_path]);
    let out = link.output().map_err(|e| format!("lld ({}): {e}", lld.display()))?;
    if !out.status.success() {
        return Err(format!("wasm-ld falló:\n{}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fusiona_splits_wide_fmuladd_and_keeps_strict_fma() {
        let strict = "define void @f() {\n  %a = call <4 x float> @llvm.fma.v4f32(<4 x float> %x, <4 x float> %y, <4 x float> %z)\n}\n";
        assert_eq!(fusiona(strict).unwrap(), strict);
        let mixed = format!("declare <16 x float> @llvm.fmuladd.v16f32(<16 x float>, <16 x float>, <16 x float>)\n{strict}  %b = call <16 x float> @llvm.fmuladd.v16f32(<16 x float> %x)\n");
        let got = fusiona(&mixed).unwrap();
        assert!(got.contains("@llvm.fma.v4f32"));
        assert!(!got.contains("llvm.fmuladd"));
        assert_eq!(got.matches("@llvm.wasm.relaxed.madd.v4f32(<4 x float> %a").count(), 4);
        assert_eq!(
            exportadas("define internal void @a() {\ndefine void @b() {\ndefine i64 @c.d(i64 %x) {\n"),
            vec!["b".to_string(), "c.d".to_string()]
        );
    }

    #[test]
    fn relaja_bytes_changes_only_the_proven_dot() {
        let dot = |name: &str| format!("define internal <4 x i32> @{name}(<4 x i32> %acc, <16 x i8> %a, <16 x i8> %b) alwaysinline nounwind {{\n  %x = add <4 x i32> %acc, %acc\n  ret <4 x i32> %x\n}}\n");
        let other = format!("{}define void @f() {{\n  ret void\n}}\n", dot("osir.wasm.dot.ss"));
        assert_eq!(relaja_bytes(&other), other);
        let got = relaja_bytes(&format!("{}{other}", dot(DOT_I7)));
        assert_eq!(got.matches("call <4 x i32> @llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed(<16 x i8> %a, <16 x i8> %b, <4 x i32> %acc)").count(), 1);
        assert!(got.contains(&other) && got.matches("%x = add").count() == 1, "{got}");
    }

    #[test]
    fn relaja_only_fuses_contract_ops() {
        let body = |ls: &[&str]| format!("define void @f() {{\n{}\n}}\n", ls.iter().map(|x| format!("  {x}")).collect::<Vec<_>>().join("\n"));
        let fma_strict = "%r = tail call <4 x float> @llvm.fma.v4f32(<4 x float> %x, <4 x float> %y, <4 x float> %z)";
        assert_eq!(relaja(&body(&[fma_strict]), true), body(&[fma_strict]));
        let fma_c = "%r = tail call reassoc contract <4 x float> @llvm.fma.v4f32(<4 x float> %x, <4 x float> %y, <4 x float> %z)";
        assert!(relaja(&body(&[fma_c]), true).contains("relaxed.madd"));
        assert!(relaja(&body(&[fma_c]), false).contains("@llvm.fmuladd.v4f32"));
        let pair = body(&[
            "%m = fmul reassoc contract <4 x float> %x, %y",
            "%s = fadd reassoc contract <4 x float> %z, %m",
            "store <4 x float> %s, ptr %p",
        ]);
        assert!(relaja(&pair, true).contains("%s = call <4 x float> @llvm.wasm.relaxed.madd.v4f32(<4 x float> %x, <4 x float> %y, <4 x float> %z)"));
        let strict_pair = body(&[
            "%m = fmul <4 x float> %x, %y",
            "%s = fadd <4 x float> %z, %m",
            "store <4 x float> %s, ptr %p",
        ]);
        assert_eq!(relaja(&strict_pair, true), strict_pair);
    }
}
