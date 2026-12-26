//! Productos escalares `i8 × i8` de varias filas de A a la vez en ARM64, sin empaquetar.
//!
//! Con una fila de A se leen cinco vectores por cada cuatro `sdot`, y el M4 se queda esperando a
//! las lecturas. Con cuatro filas son ocho por cada dieciséis: 1,2–1,8× (hasta 2,7× si K no es múltiplo
//! de 16), con los mismos bits.
//! `smmla` no gana: en el M4 hace el doble de productos por instrucción a la mitad de ritmo, y
//! además hay que entrelazar las filas (`benchmarks/results/2026-12-26-smmla.md`).
use super::*;

/// Filas de A que se calculan a la vez: 16 sumas de las 32 que caben en registros.
const TOGETHER: usize = 4;
/// Elementos por registro.
const STEP: usize = 16;

const ARGS: &str = "(ptr noalias readonly %a, i64 %lda, i64 %m, ptr noalias readonly %b, i64 %ldb, i64 %rows, i64 %k, ptr noalias %c, i64 %ldc)";

/// `c[i·ldc + s] = Σ_j a[i·lda + j] · b[s·ldb + j]` para `i < m` (al menos una), `s < rows` (hasta 16)
/// y `j < k`. Una fila sola con `k` múltiplo de 16, y todas si `k < 16`, van con [`Em::gemm_dot_kernel`].
///
/// Esa parte se integra en quien la llama, y con `k` constante LLVM la especializa. La de varias filas
/// queda aparte: integrada, los registros que guarda los pagaba también una fila sola (un 4 % con 64 × 256).
pub(super) fn kernel(decls: &mut BTreeSet<String>) -> &'static str {
    let one = Em::gemm_dot_kernel(decls, GemmKind::I8);
    let place = |s: &mut String, tag: &str, at: &str| {
        let _ = write!(s, "  %a{tag}.o = mul i64 {at}, %lda\n  %a{tag} = getelementptr i8, ptr %a, i64 %a{tag}.o\n  %c{tag}.o = mul i64 {at}, %ldc\n  %c{tag} = getelementptr i32, ptr %c, i64 %c{tag}.o\n");
    };
    let mut s = format!("define internal void @osir.gemm.dots.i8{ARGS} nounwind alwaysinline {{\nentry:\n");
    let _ = write!(
        s,
        "  %over = and i64 %k, {}\n  %even = icmp eq i64 %over, 0\n  %single = icmp eq i64 %m, 1\n  %plain = and i1 %single, %even\n  %short = icmp ult i64 %k, {STEP}\n  \
         %simple = or i1 %short, %plain\n  br i1 %simple, label %row, label %many\nrow:\n  %r = phi i64 [ 0, %entry ], [ %r.next, %row ]\n",
        STEP - 1
    );
    place(&mut s, "r", "%r");
    let _ = write!(
        s,
        "  call void @{one}(ptr %ar, ptr %b, i64 %ldb, i64 %rows, i64 %k, ptr %cr)\n  %r.next = add nuw i64 %r, 1\n  %r.done = icmp eq i64 %r.next, %m\n  br i1 %r.done, label %exit, label %row\n\
         many:\n  call void @osir.gemm.dots.many.i8(ptr %a, i64 %lda, i64 %m, ptr %b, i64 %ldb, i64 %rows, i64 %k, ptr %c, i64 %ldc)\n  br label %exit\nexit:\n  ret void\n}}\n"
    );
    decls.insert(s);

    let mut s = format!("define internal void @osir.gemm.dots.many.i8{ARGS} nounwind noinline \"target-features\"=\"+dotprod\" {{\nentry:\n");
    let _ = write!(
        s,
        "  %whole = and i64 %m, -{TOGETHER}\n  %left = and i64 %m, {}\n  %few = icmp eq i64 %whole, 0\n  br i1 %few, label %rest, label %four\nfour:\n  %i = phi i64 [ 0, %entry ], [ %i.next, %four ]\n",
        TOGETHER - 1
    );
    let call = |s: &mut String, rows: usize, at: &str| {
        place(s, &rows.to_string(), at);
        let _ = writeln!(s, "  call void @osir.gemm.dot{rows}x4.i8(ptr %a{rows}, i64 %lda, ptr %b, i64 %ldb, i64 %rows, i64 %k, ptr %c{rows}, i64 %ldc)");
    };
    call(&mut s, TOGETHER, "%i");
    let _ = write!(s, "  %i.next = add nuw i64 %i, {TOGETHER}\n  %i.done = icmp eq i64 %i.next, %whole\n  br i1 %i.done, label %rest, label %four\nrest:\n  switch i64 %left, label %exit [");
    for rows in 1..TOGETHER {
        let _ = write!(s, " i64 {rows}, label %rest{rows}");
    }
    s.push_str(" ]\n");
    for rows in 1..TOGETHER {
        let _ = writeln!(s, "rest{rows}:");
        call(&mut s, rows, "%whole");
        s.push_str("  br label %exit\n");
    }
    s.push_str("exit:\n  ret void\n}\n");
    decls.insert(s);
    for rows in 1..=TOGETHER {
        decls.insert(block_kernel(rows));
    }
    "osir.gemm.dots.i8"
}

/// `af` filas de A por todas las de B, de cuatro en cuatro, con `k ≥ 16`. Los `k % 16` últimos
/// salen de leer otra vez los 16 últimos de cada fila, con un cero en los que ya se han sumado.
fn block_kernel(af: usize) -> String {
    const V: &str = "<4 x i32>";
    // Con una o dos filas de A hacen falta dos sumas por pareja para no esperar a la anterior.
    let sums = if af <= 2 { 2 } else { 1 };
    let wide = STEP * sums;
    let accs: Vec<(usize, usize, usize)> = (0..af).flat_map(|f| (0..4).flat_map(move |r| (0..sums).map(move |u| (f, r, u)))).collect();
    let mut s = format!(
        "define internal void @osir.gemm.dot{af}x4.i8(ptr noalias readonly %a, i64 %lda, ptr noalias readonly %b, i64 %ldb, i64 %rows, i64 %k, ptr noalias %c, i64 %ldc) nounwind \"target-features\"=\"+dotprod\" {{\nentry:\n"
    );
    let mut w = |l: String| {
        s.push_str(&l);
        s.push('\n');
    };
    // Un grupo de 16 columnas en `at`: lee A (con `mask` si la hay) y B, y suma en `to` lo de `from`.
    let group = |w: &mut dyn FnMut(String), tag: &str, at: &str, mask: Option<&str>, to: &dyn Fn(usize, usize) -> String, from: &dyn Fn(usize, usize) -> String| {
        for f in 0..af {
            w(format!("  %x{tag}{f}.p = getelementptr inbounds i8, ptr %a{f}, i64 {at}"));
            let name = if mask.is_some() { format!("%x{tag}{f}.all") } else { format!("%x{tag}{f}") };
            w(format!("  {name} = load <16 x i8>, ptr %x{tag}{f}.p, align 1"));
            if let Some(m) = mask {
                w(format!("  %x{tag}{f} = and <16 x i8> {name}, {m}"));
            }
        }
        for r in 0..4 {
            w(format!("  %y{tag}{r}.p = getelementptr inbounds i8, ptr %b{r}, i64 {at}"));
            w(format!("  %y{tag}{r} = load <16 x i8>, ptr %y{tag}{r}.p, align 1"));
            for f in 0..af {
                w(format!("  {} = call {V} @llvm.aarch64.neon.sdot.v4i32.v16i8({V} {}, <16 x i8> %x{tag}{f}, <16 x i8> %y{tag}{r})", to(f, r), from(f, r)));
            }
        }
    };
    w("  %last = add i64 %rows, -1".into());
    w(format!("  %kw = and i64 %k, -{wide}\n  %k16 = and i64 %k, -{STEP}\n  %over = and i64 %k, {}", STEP - 1));
    w(format!("  %nowide = icmp eq i64 %kw, 0\n  %nomid = icmp eq i64 %kw, %k16\n  %noend = icmp eq i64 %over, 0\n  %end.at = add i64 %k, -{STEP}"));
    // Los `over` últimos carriles.
    w(format!("  %skip = sub i64 {STEP}, %over\n  %skip.b = trunc i64 %skip to i8\n  %skip.i = insertelement <16 x i8> poison, i8 %skip.b, i32 0"));
    w("  %skip.v = shufflevector <16 x i8> %skip.i, <16 x i8> poison, <16 x i32> zeroinitializer".into());
    let lanes = (0..STEP).map(|i| format!("i8 {i}")).collect::<Vec<_>>().join(", ");
    w(format!("  %keep = icmp uge <16 x i8> <{lanes}>, %skip.v\n  %mask = sext <16 x i1> %keep to <16 x i8>"));
    for f in 0..af {
        w(format!("  %a{f}.o = mul i64 %lda, {f}\n  %a{f} = getelementptr i8, ptr %a, i64 %a{f}.o\n  %c{f}.o = mul i64 %ldc, {f}\n  %c{f} = getelementptr i32, ptr %c, i64 %c{f}.o"));
    }
    w("  br label %four\nfour:\n  %s = phi i64 [ 0, %entry ], [ %s.next, %sum ]".into());
    for r in 0..4 {
        // Las filas que faltan repiten la última; su resultado no se lee.
        w(format!("  %r{r}.i = add i64 %s, {r}\n  %r{r}.c = call i64 @llvm.umin.i64(i64 %r{r}.i, i64 %last)\n  %r{r}.o = mul i64 %r{r}.c, %ldb\n  %b{r} = getelementptr i8, ptr %b, i64 %r{r}.o"));
    }
    w("  br i1 %nowide, label %join, label %loop\nloop:\n  %j = phi i64 [ 0, %four ], [ %j.next, %loop ]".into());
    for (f, r, u) in &accs {
        w(format!("  %v{f}{r}{u} = phi {V} [ zeroinitializer, %four ], [ %n{f}{r}{u}, %loop ]"));
    }
    for u in 0..sums {
        w(format!("  %j{u} = add nuw i64 %j, {}", u * STEP));
        group(&mut w, &format!("l{u}"), &format!("%j{u}"), None, &|f, r| format!("%n{f}{r}{u}"), &|f, r| format!("%v{f}{r}{u}"));
    }
    w(format!("  %j.next = add nuw i64 %j, {wide}\n  %j.done = icmp eq i64 %j.next, %kw\n  br i1 %j.done, label %join, label %loop\njoin:"));
    for (f, r, u) in &accs {
        w(format!("  %w{f}{r}{u} = phi {V} [ zeroinitializer, %four ], [ %n{f}{r}{u}, %loop ]"));
    }
    for f in 0..af {
        for r in 0..4 {
            w(if sums == 2 { format!("  %g{f}{r} = add {V} %w{f}{r}0, %w{f}{r}1") } else { format!("  %g{f}{r} = add {V} %w{f}{r}0, zeroinitializer") });
        }
    }
    w("  br i1 %nomid, label %end.in, label %mid\nmid:".into());
    group(&mut w, "m", "%kw", None, &|f, r| format!("%h{f}{r}"), &|f, r| format!("%g{f}{r}"));
    w("  br label %end.in\nend.in:".into());
    for f in 0..af {
        for r in 0..4 {
            w(format!("  %d{f}{r} = phi {V} [ %g{f}{r}, %join ], [ %h{f}{r}, %mid ]"));
        }
    }
    w("  br i1 %noend, label %sum, label %end\nend:".into());
    group(&mut w, "e", "%end.at", Some("%mask"), &|f, r| format!("%q{f}{r}"), &|f, r| format!("%d{f}{r}"));
    w("  br label %sum\nsum:".into());
    for f in 0..af {
        for r in 0..4 {
            w(format!("  %z{f}{r} = phi {V} [ %d{f}{r}, %end.in ], [ %q{f}{r}, %end ]"));
        }
    }
    for f in 0..af {
        // Las cuatro sumas horizontales a la vez (`addp`).
        for (to, x, y) in [("lo", "z0", "z1"), ("hi", "z2", "z3"), ("all", "lo", "hi")] {
            let name = |v: &str| if let Some(r) = v.strip_prefix('z') { format!("%z{f}{r}") } else { format!("%{v}{f}") };
            let (x, y) = (name(x), name(y));
            w(format!("  %{to}{f}.e = shufflevector {V} {x}, {V} {y}, <4 x i32> <i32 0, i32 2, i32 4, i32 6>\n  %{to}{f}.o = shufflevector {V} {x}, {V} {y}, <4 x i32> <i32 1, i32 3, i32 5, i32 7>\n  %{to}{f} = add {V} %{to}{f}.e, %{to}{f}.o"));
        }
        w(format!("  %c{f}.p = getelementptr inbounds i32, ptr %c{f}, i64 %s\n  store {V} %all{f}, ptr %c{f}.p, align 4"));
    }
    w("  %s.next = add nuw i64 %s, 4\n  %s.more = icmp ult i64 %s.next, %rows\n  br i1 %s.more, label %four, label %exit\nexit:\n  ret void\n}".into());
    s
}
