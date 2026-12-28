use std::process::Command;

fn osirc() -> &'static str {
    env!("CARGO_BIN_EXE_osirc")
}

fn import_model_cli(filename: &str, bytes: &[u8], extra: &[&str]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join(filename);
    std::fs::write(&input, bytes).unwrap();
    let out = Command::new(osirc())
        .arg("import-model")
        .args(extra)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "import-model failed ({filename}, {extra:?}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn verify_and_build_lib(osir_src: &str) {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("model.osir");
    let lib_path = dir.path().join(if cfg!(target_os = "macos") {
        "libmodel.dylib"
    } else {
        "libmodel.so"
    });
    std::fs::write(&src_path, osir_src).unwrap();
    let verify = Command::new(osirc())
        .args(["verify", &src_path.to_string_lossy()])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "verify failed:\n{}\n{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    let build = Command::new(osirc())
        .args(["build-lib", "--advice=off"])
        .arg(&src_path)
        .arg("-o")
        .arg(&lib_path)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build-lib failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(lib_path.exists());
}

#[test]
fn imports_hf_deepseek_mla_moe_mtp_and_qwen35_hybrid() {
    let deepseek_cfg = r#"{
        "model_type": "deepseek_v3",
        "vocab_size": 129280,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_nextn_predict_layers": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0
    }"#;
    let ds_osir = import_model_cli(
        "deepseek_v3.json",
        deepseek_cfg.as_bytes(),
        &["--contract=ieee754", "--lora-rank=8"],
    );
    assert!(ds_osir.contains("fn mla_compress_kv<"));
    assert!(ds_osir.contains("fn mla_absorbed_decode<"));
    assert!(ds_osir.contains("fn moe_router_probs<"));
    assert!(ds_osir.contains("fn mtp_project<"));
    assert!(ds_osir.contains("fn lora_linear<"));
    assert!(ds_osir.contains("fn lora_linear_grad<"));
    verify_and_build_lib(&ds_osir);

    let qwen_hybrid_cfg = r#"{
        "text_config": {
            "model_type": "qwen3_5_moe",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "num_experts": 64,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }
    }"#;
    let qwen_osir = import_model_cli(
        "qwen35.json",
        qwen_hybrid_cfg.as_bytes(),
        &["--contract=reassoc", "--mma"],
    );
    assert!(qwen_osir.contains("fn deltanet_step<"));
    assert!(qwen_osir.contains("fn gqa_decode<"));
    assert!(qwen_osir.contains("fn moe_router_probs<"));
    verify_and_build_lib(&qwen_osir);

    // Verify --mma attaches `mma(auto)` to `linear`'s schedule in the parsed Module
    let (_, m_mma) = osir_core::frontend::import_model_bytes(
        "qwen35",
        qwen_hybrid_cfg.as_bytes(),
        &osir_core::frontend::EmitOptions {
            use_mma: true,
            contract: osir_core::frontend::NumericContract::Reassoc(4),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        m_mma.schedules.get("linear").is_some_and(|s| s.mma.is_some()),
        "expected mma schedule attached to linear"
    );
}

#[test]
fn imports_binary_gguf_v3_metadata() {
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    gguf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    gguf.extend_from_slice(&9u64.to_le_bytes()); // kv_count
    push_kv_str(&mut gguf, "general.architecture", "gemma3");
    push_kv_str(&mut gguf, "general.name", "gemma3_mini");
    push_kv_u32(&mut gguf, "gemma3.embedding_length", 1024);
    push_kv_u32(&mut gguf, "gemma3.feed_forward_length", 4096);
    push_kv_u32(&mut gguf, "gemma3.block_count", 12);
    push_kv_u32(&mut gguf, "gemma3.attention.head_count", 8);
    push_kv_u32(&mut gguf, "gemma3.attention.head_count_kv", 2);
    push_kv_u32(&mut gguf, "gemma3.attention.sliding_window", 512);
    push_kv_f32(&mut gguf, "gemma3.attention.layer_norm_rms_epsilon", 1e-6);

    let osir = import_model_cli("gemma3.gguf", &gguf, &[]);
    assert!(osir.contains("1024:u64<wrap>"));
    assert!(osir.contains("4096:u64<wrap>"));
    assert!(osir.contains("512:u64<wrap>")); // sliding window emitted in gqa_decode!
    assert!(osir.contains("-1.702:f32<ieee754>")); // GeGLU activation for Gemma!
    verify_and_build_lib(&osir);
}

fn varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}
fn field_bytes(buf: &mut Vec<u8>, field: u64, data: &[u8]) {
    varint(buf, (field << 3) | 2);
    varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}
fn field_int(buf: &mut Vec<u8>, field: u64, v: u64) {
    varint(buf, field << 3);
    varint(buf, v);
}
fn value_info(name: &str) -> Vec<u8> {
    let mut b = Vec::new();
    field_bytes(&mut b, 1, name.as_bytes());
    b
}
fn attr_int(name: &str, v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    field_bytes(&mut b, 1, name.as_bytes());
    field_int(&mut b, 3, v);
    b
}
fn onnx_node(op: &str, ins: &[&str], outs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    for i in ins {
        field_bytes(&mut b, 1, i.as_bytes());
    }
    for o in outs {
        field_bytes(&mut b, 2, o.as_bytes());
    }
    field_bytes(&mut b, 4, op.as_bytes());
    for a in attrs {
        field_bytes(&mut b, 5, a);
    }
    b
}

#[test]
fn imports_binary_onnx_protobuf_and_matches_reference_numerically() {
    // Graph: y = Softmax(Relu(Gemm(x, w, b, transB=1)))
    let n1 = onnx_node("Gemm", &["x", "w", "b"], &["h1"], &[attr_int("transB", 1)]);
    let n2 = onnx_node("Relu", &["h1"], &["h2"], &[]);
    let n3 = onnx_node("Softmax", &["h2"], &["y"], &[]);

    let mut graph = Vec::new();
    field_bytes(&mut graph, 1, &n1);
    field_bytes(&mut graph, 1, &n2);
    field_bytes(&mut graph, 1, &n3);
    field_bytes(&mut graph, 2, b"mlp_head");
    field_bytes(&mut graph, 11, &value_info("x"));
    field_bytes(&mut graph, 11, &value_info("w"));
    field_bytes(&mut graph, 11, &value_info("b"));
    field_bytes(&mut graph, 12, &value_info("y"));

    let mut model = Vec::new();
    field_int(&mut model, 1, 9); // ir_version
    field_bytes(&mut model, 7, &graph);

    let osir = import_model_cli("mlp_head.onnx", &model, &[]);
    assert!(osir.contains("fn onnx_forward<"));

    // Compile and run `onnx_forward` natively on M=2, K=3, N=4 and verify against reference math!
    let prog = format!(
        r#"{osir}
fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, wo: st<world>) -> (code: u32<wrap>, sa': st<A>, wo': st<world>)
{{
  (%x, %sx0) = region.alloc<RX>(6:u64<wrap>, f32<ieee754>)
  %sx1 = par_for<RX>(out = (%x, %sx0)) |%i| {{
    %f = cast<f32<ieee754>>(%i)
    %a = f32.mul<ieee754>(%f, 0.3:f32<ieee754>)
    %v = f32.sub<ieee754>(%a, 0.5:f32<ieee754>)
    yield %v
  }}
  (%xr, %sxr) = region.freeze<RX -> RXR>(%x, %sx1)

  (%w, %sw0) = region.alloc<RW>(12:u64<wrap>, f32<ieee754>)
  %sw1 = par_for<RW>(out = (%w, %sw0)) |%i| {{
    %f = cast<f32<ieee754>>(%i)
    %a = f32.mul<ieee754>(%f, 0.2:f32<ieee754>)
    %v = f32.sub<ieee754>(%a, 0.8:f32<ieee754>)
    yield %v
  }}
  (%wr, %swr) = region.freeze<RW -> RWR>(%w, %sw1)

  (%b, %sb0) = region.alloc<RB>(4:u64<wrap>, f32<ieee754>)
  %sb1 = par_for<RB>(out = (%b, %sb0)) |%i| {{
    %f = cast<f32<ieee754>>(%i)
    %v = f32.mul<ieee754>(%f, 0.15:f32<ieee754>)
    yield %v
  }}
  (%br, %sbr) = region.freeze<RB -> RBR>(%b, %sb1)

  (%y, %sy0) = region.alloc<RY>(8:u64<wrap>, f32<ieee754>)
  (%sy1, %wo1) = call onnx_forward<RXR, RWR, RBR, RY>(%xr, %wr, %br, 3:u64<wrap>, 4:u64<wrap>, %y, %sy0, wo)

  (%yb, %syb) = region.view<RY -> RYB, u8<wrap>>(%y, %sy1)
  (%k, %err, %syb2, %wo2) = io.write(1:i32<wrap>, %yb, %syb, %wo1)
  %ok = u32.eq(%err, 0:u32<wrap>)
  %code = select(%ok, 0:u32<wrap>, 1:u32<wrap>)
  %sy2 = region.unview<RYB -> RY>(%syb2)
  %wo3 = region.escape(RY -> world, %sy2, %wo2)
  %wo4 = region.escape(RXR -> world, %sxr, %wo3)
  %wo5 = region.escape(RWR -> world, %swr, %wo4)
  %wo6 = region.escape(RBR -> world, %sbr, %wo5)
  return (%code, sa, %wo6)
}}
"#
    );

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("onnx_run.osir");
    let exe = dir.path().join("onnx_run");
    std::fs::write(&p, &prog).unwrap();
    let build = Command::new(osirc())
        .args(["build-exe", "--advice=off"])
        .arg(&p)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build-exe failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&exe).output().unwrap();
    assert!(run.status.success());
    let got: Vec<f32> = run
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got.len(), 8);

    // Reference math in f32
    let x: Vec<f32> = (0..6).map(|i| i as f32 * 0.3 - 0.5).collect();
    let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.2 - 0.8).collect();
    let b: Vec<f32> = (0..4).map(|i| i as f32 * 0.15).collect();
    for r in 0..2 {
        let mut h = [0.0f32; 4];
        for c in 0..4 {
            let mut d = 0.0f32;
            for k in 0..3 {
                d += x[r * 3 + k] * w[c * 3 + k];
            }
            h[c] = (d + b[c]).max(0.0);
        }
        let mx = h.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = h.iter().map(|v| (v - mx).exp()).collect();
        let se: f32 = exps.iter().sum();
        for c in 0..4 {
            let expected = exps[c] / se;
            assert!(
                (got[r * 4 + c] - expected).abs() < 1e-5,
                "onnx output [{r},{c}] mismatch: got {} vs {expected}",
                got[r * 4 + c]
            );
        }
    }
}

fn attr_float(name: &str, v: f32) -> Vec<u8> {
    let mut b = Vec::new();
    field_bytes(&mut b, 1, name.as_bytes());
    varint(&mut b, (2 << 3) | 5);
    b.extend_from_slice(&v.to_le_bytes());
    b
}

fn attr_str(name: &str, v: &str) -> Vec<u8> {
    let mut b = Vec::new();
    field_bytes(&mut b, 1, name.as_bytes());
    field_bytes(&mut b, 4, v.as_bytes());
    b
}

fn con_dominio(mut nodo: Vec<u8>, dominio: &str) -> Vec<u8> {
    field_bytes(&mut nodo, 7, dominio.as_bytes());
    nodo
}

/// Un modelo con sus nodos, sus entradas con la forma que declaran y la salida `y`.
fn modelo_onnx(opset: u64, nodos: &[Vec<u8>], entradas: &[(&str, &[u64])]) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodos {
        field_bytes(&mut g, 1, n);
    }
    field_bytes(&mut g, 2, b"g");
    for (nombre, dims) in entradas {
        let mut forma = Vec::new();
        for d in *dims {
            let mut dim = Vec::new();
            field_int(&mut dim, 1, *d);
            field_bytes(&mut forma, 1, &dim);
        }
        let mut tensor = Vec::new();
        field_int(&mut tensor, 1, 1); // FLOAT
        field_bytes(&mut tensor, 2, &forma);
        let mut tipo = Vec::new();
        field_bytes(&mut tipo, 1, &tensor);
        let mut v = value_info(nombre);
        field_bytes(&mut v, 2, &tipo);
        field_bytes(&mut g, 11, &v);
    }
    field_bytes(&mut g, 12, &value_info("y"));
    let mut version = Vec::new();
    field_int(&mut version, 2, opset);
    let mut m = Vec::new();
    field_int(&mut m, 1, 10); // ir_version
    field_bytes(&mut m, 7, &g);
    field_bytes(&mut m, 8, &version);
    m
}

/// Importa el modelo, lo compila con las entradas dentro y devuelve lo que escribe.
fn corre_onnx(modelo: &[u8], entradas: &[&[f32]], k: usize, n: usize, largo: usize) -> Vec<f32> {
    use std::fmt::Write as _;
    let mut s = import_model_cli("m.onnx", modelo, &[]);
    s.push_str("\nfn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, wo: st<world>) -> (code: u32<wrap>, sa': st<A>, wo': st<world>)\n{\n");
    let (mut regs, mut args) = (String::new(), String::new());
    for (i, x) in entradas.iter().enumerate() {
        let _ = writeln!(s, "  (%x{i}, %s{i}_0) = region.alloc<R{i}>({}:u64<wrap>, f32<ieee754>)", x.len());
        for (j, v) in x.iter().enumerate() {
            let _ = writeln!(s, "  %s{i}_{} = store<R{i}>(%x{i}, {j}:u64<wrap>, {v:.12}:f32<ieee754>, %s{i}_{j})", j + 1);
        }
        let _ = writeln!(s, "  (%z{i}, %sz{i}) = region.freeze<R{i} -> F{i}>(%x{i}, %s{i}_{})", x.len());
        let _ = write!(regs, "F{i}, ");
        let _ = write!(args, "%z{i}, ");
    }
    let _ = writeln!(
        s,
        r#"  (%y, %sy0) = region.alloc<RY>({largo}:u64<wrap>, f32<ieee754>)
  (%sy1, %w1) = call onnx_forward<{regs}RY>({args}{k}:u64<wrap>, {n}:u64<wrap>, %y, %sy0, wo)
  (%yb, %syb) = region.view<RY -> RYB, u8<wrap>>(%y, %sy1)
  (%k, %err, %syb2, %w2) = io.write(1:i32<wrap>, %yb, %syb, %w1)
  %sy2 = region.unview<RYB -> RY>(%syb2)
  %e0 = region.escape(RY -> world, %sy2, %w2)"#
    );
    for i in 0..entradas.len() {
        let _ = writeln!(s, "  %e{} = region.escape(F{i} -> world, %sz{i}, %e{i})", i + 1);
    }
    let _ = writeln!(s, "  return (%err, sa, %e{})\n}}", entradas.len());
    let dir = tempfile::tempdir().unwrap();
    let (p, exe) = (dir.path().join("m.osir"), dir.path().join("m"));
    std::fs::write(&p, &s).unwrap();
    let build = Command::new(osirc()).args(["build-exe", "--advice=off"]).arg(&p).arg("-o").arg(&exe).output().unwrap();
    assert!(build.status.success(), "build-exe: {}\n{s}", String::from_utf8_lossy(&build.stderr));
    let run = Command::new(&exe).output().unwrap();
    assert!(run.status.success(), "{:?}\n{s}", run.status);
    assert_eq!(run.stdout.len(), largo * 4);
    run.stdout.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn compara(que: &str, sale: &[f32], bien: &[f64]) {
    assert_eq!(sale.len(), bien.len(), "{que}");
    for (i, (s, b)) in sale.iter().zip(bien).enumerate() {
        assert!((f64::from(*s) - b).abs() < 2e-6 * b.abs().max(1.0), "{que} [{i}]: {s} y debe dar {b}\n{sale:?}\n{bien:?}");
    }
}

fn importa_mal(modelo: &[u8]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.onnx");
    std::fs::write(&p, modelo).unwrap();
    let out = Command::new(osirc()).arg("import-model").arg(&p).output().unwrap();
    assert!(!out.status.success(), "lo acepta:\n{}", String::from_utf8_lossy(&out.stdout));
    let e = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!e.contains("internal compiler error"), "{e}");
    e
}

const X34: [f32; 12] = [0.5, -1.25, 2.0, 0.75, -3.0, 0.125, 1.5, -0.5, 4.0, 3.5, -2.25, 1.0];
const X33: [f32; 9] = [0.5, -1.25, 2.0, 0.75, -3.0, 0.125, 1.5, -0.5, 4.0];
const V4: [f32; 4] = [1.5, -0.5, 2.0, 0.25];
const B4: [f32; 4] = [0.1, 0.2, -0.3, 0.4];

/// `LayerNormalization` según la especificación, por filas de `n`.
fn capa(x: &[f64], n: usize, g: &[f32], b: &[f32], eps: f64) -> Vec<f64> {
    x.chunks(n)
        .flat_map(|f| {
            let m = f.iter().sum::<f64>() / n as f64;
            let v = f.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64;
            f.iter().enumerate().map(move |(c, x)| {
                (x - m) / (v + eps).sqrt() * f64::from(g[c % g.len()]) + b.get(c % b.len().max(1)).map_or(0.0, |b| f64::from(*b))
            }).collect::<Vec<_>>()
        })
        .collect()
}

fn doble(x: &[f32]) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

#[test]
fn onnx_layer_normalization_resta_la_media_y_suma_el_sesgo() {
    let ln = |ins: &[&str], at: &[Vec<u8>]| onnx_node("LayerNormalization", ins, &["y"], at);
    let f: [(&str, &[u64]); 3] = [("x", &[3, 4]), ("g", &[4]), ("b", &[4])];
    let x = doble(&X34);
    let r = corre_onnx(&modelo_onnx(17, &[ln(&["x", "g"], &[])], &f[..2]), &[&X34, &V4], 4, 4, 12);
    compara("sin sesgo", &r, &capa(&x, 4, &V4, &[], 1e-5));
    // `axis=1` es el último de dos.
    let r = corre_onnx(&modelo_onnx(17, &[ln(&["x", "g", "b"], &[attr_int("axis", 1), attr_float("epsilon", 0.5)])], &f), &[&X34, &V4, &B4], 4, 4, 12);
    compara("con sesgo", &r, &capa(&x, 4, &V4, &B4, 0.5));
    // Una fila constante: la salida es el sesgo, y con un `epsilon` que se quede en cero sería NaN.
    let r = corre_onnx(&modelo_onnx(17, &[ln(&["x", "g", "b"], &[attr_float("epsilon", 1e-12)])], &f), &[&[3.0; 12], &V4, &B4], 4, 4, 12);
    compara("fila constante", &r, &[0.1, 0.2, -0.3, 0.4].repeat(3));
}

#[test]
fn onnx_la_normalizacion_antes_del_producto_va_por_sus_propias_filas() {
    // Las filas de `x` son de 4 y las de la salida de 3.
    let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 - 1.0).collect();
    let nodos = [onnx_node("LayerNormalization", &["x", "g"], &["h"], &[]), onnx_node("MatMul", &["h", "w"], &["y"], &[])];
    let m = modelo_onnx(17, &nodos, &[("x", &[3, 4]), ("g", &[4]), ("w", &[4, 3])]);
    let h = capa(&doble(&X34), 4, &V4, &[], 1e-5);
    let bien: Vec<f64> = (0..9).map(|i| (0..4).map(|k| h[i / 3 * 4 + k] * f64::from(w[k * 3 + i % 3])).sum()).collect();
    compara("norma y producto", &corre_onnx(&m, &[&X34, &V4, &w], 4, 3, 9), &bien);
}

#[test]
fn onnx_gelu_es_la_de_la_especificacion() {
    // erf(z) = 2/√π · e^(-z²) · Σ 2ⁿ z^(2n+1) / (2n+1)!!, sin restas.
    fn erf(z: f64) -> f64 {
        let (mut t, mut s) = (z, z);
        for n in 1..200 {
            t *= 2.0 * z * z / (2 * n + 1) as f64;
            s += t;
        }
        s * 2.0 / std::f64::consts::PI.sqrt() * (-z * z).exp()
    }
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1875).collect();
    let exacta: Vec<f64> = x.iter().map(|v| f64::from(*v)).map(|v| 0.5 * v * (1.0 + erf(v / 2f64.sqrt()))).collect();
    let tanh: Vec<f64> = x.iter().map(|v| f64::from(*v)).map(|v| 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh())).collect();
    let f: [(&str, &[u64]); 1] = [("x", &[8, 8])];
    let g = |at: &[Vec<u8>]| onnx_node("Gelu", &["x"], &["y"], at);
    for (que, nodo, bien) in [
        ("sin atributo", g(&[]), &exacta),
        ("none", g(&[attr_str("approximate", "none")]), &exacta),
        ("tanh", g(&[attr_str("approximate", "tanh")]), &tanh),
        ("com.microsoft", con_dominio(g(&[]), "com.microsoft"), &exacta),
    ] {
        compara(que, &corre_onnx(&modelo_onnx(20, &[nodo], &f), &[&x], 8, 8, 64), bien);
    }
}

#[test]
fn onnx_gemm_aplica_alpha_beta_y_las_trasposiciones() {
    let gemm = |ins: &[&str], at: &[Vec<u8>]| onnx_node("Gemm", ins, &["y"], at);
    let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 - 1.0).collect();
    // A es de 3 × 4 y B de 4 × 3; con `transA`, A se guarda como 4 × 3.
    let a = |r: usize, k: usize| f64::from(X34[r * 4 + k]);
    let at: Vec<f32> = (0..12).map(|i| X34[i % 3 * 4 + i / 3]).collect();
    let bt: Vec<f32> = (0..12).map(|i| w[i % 4 * 3 + i / 4]).collect();
    let bien = |alpha: f64, beta: f64, c: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..9).map(|i| alpha * (0..4).map(|k| a(i / 3, k) * f64::from(w[k * 3 + i % 3])).sum::<f64>() + beta * c(i / 3, i % 3)).collect()
    };
    let f = |c: &'static [u64]| -> Vec<(&'static str, &'static [u64])> { vec![("a", &[3, 4]), ("b", &[4, 3]), ("c", c)] };
    let ab = [attr_float("alpha", 2.5), attr_float("beta", -3.0)];
    let c3 = [0.5f32, -1.0, 2.0];
    let r = corre_onnx(&modelo_onnx(13, &[gemm(&["a", "b", "c"], &ab)], &f(&[3])), &[&X34, &w, &c3], 4, 3, 9);
    compara("alpha y beta", &r, &bien(2.5, -3.0, &|_, c| f64::from(c3[c])));
    let r = corre_onnx(&modelo_onnx(13, &[gemm(&["a", "b", "c"], &ab)], &f(&[3, 1])), &[&X34, &w, &c3], 4, 3, 9);
    compara("C por filas", &r, &bien(2.5, -3.0, &|r, _| f64::from(c3[r])));
    let r = corre_onnx(&modelo_onnx(13, &[gemm(&["a", "b", "c"], &ab)], &f(&[3, 3])), &[&X34, &w, &X33], 4, 3, 9);
    compara("C entera", &r, &bien(2.5, -3.0, &|r, c| f64::from(X33[r * 3 + c])));
    let r = corre_onnx(&modelo_onnx(13, &[gemm(&["a", "b", "c"], &[attr_float("beta", 0.0)])], &f(&[])), &[&X34, &w, &[7.0]], 4, 3, 9);
    compara("beta cero", &r, &bien(1.0, 0.0, &|_, _| 0.0));
    let tr = [attr_int("transA", 1), attr_int("transB", 1), attr_float("alpha", 0.5)];
    let m = modelo_onnx(13, &[gemm(&["a", "b"], &tr)], &[("a", &[4, 3]), ("b", &[3, 4])]);
    compara("las dos traspuestas", &corre_onnx(&m, &[&at, &bt], 4, 3, 9), &bien(0.5, 0.0, &|_, _| 0.0));
}

#[test]
fn onnx_softmax_va_por_el_eje_que_dice() {
    let s = |at: &[Vec<u8>]| onnx_node("Softmax", &["x"], &["y"], at);
    let f: [(&str, &[u64]); 1] = [("x", &[3, 4])];
    let e: Vec<f64> = X34.iter().map(|v| f64::from(*v).exp()).collect();
    let filas: Vec<f64> = (0..12).map(|i| e[i] / e[i / 4 * 4..][..4].iter().sum::<f64>()).collect();
    let columnas: Vec<f64> = (0..12).map(|i| e[i] / (0..3).map(|r| e[r * 4 + i % 4]).sum::<f64>()).collect();
    for (que, opset, at, bien) in [
        ("sin eje", 13, vec![], &filas),
        ("sin eje, versión antigua", 11, vec![], &filas),
        ("axis=1", 13, vec![attr_int("axis", 1)], &filas),
        ("axis=0", 13, vec![attr_int("axis", 0)], &columnas),
        ("axis=-2", 13, vec![attr_int("axis", -2i64 as u64)], &columnas),
    ] {
        compara(que, &corre_onnx(&modelo_onnx(opset, &[s(&at)], &f), &[&X34], 4, 4, 12), bien);
    }
    // Todo muy negativo: una fila de iguales reparte por igual.
    compara("muy negativo", &corre_onnx(&modelo_onnx(13, &[s(&[])], &f), &[&[-4e6; 12]], 4, 4, 12), &[0.25; 12]);
}

#[test]
fn onnx_suma_resta_y_multiplica_con_difusion() {
    let x = doble(&X34);
    type Caso<'a> = (&'a str, &'a [u64], &'a [f32], fn(usize) -> usize);
    let casos: [Caso; 4] =
        [("fila", &[4], &V4, |i| i % 4), ("fila de 1 × 4", &[1, 4], &V4, |i| i % 4), ("columna", &[3, 1], &V4[..3], |i| i / 4), ("escalar", &[], &V4[..1], |_| 0)];
    for (que, dims, b, en) in casos {
        let f = [("x", &[3u64, 4][..]), ("b", dims)];
        let r = corre_onnx(&modelo_onnx(14, &[onnx_node("Add", &["x", "b"], &["y"], &[])], &f), &[&X34, b], 4, 4, 12);
        compara(que, &r, &(0..12).map(|i| x[i] + f64::from(b[en(i)])).collect::<Vec<_>>());
    }
    // El pequeño delante: en la resta el orden importa.
    let m = modelo_onnx(14, &[onnx_node("Sub", &["b", "x"], &["y"], &[])], &[("b", &[4]), ("x", &[3, 4])]);
    compara("b - x", &corre_onnx(&m, &[&V4, &X34], 4, 4, 12), &(0..12).map(|i| f64::from(V4[i % 4]) - x[i]).collect::<Vec<_>>());
}

#[test]
fn onnx_rechaza_lo_que_calcularia_mal() {
    let x: (&str, &[u64]) = ("x", &[3, 4]);
    let g: (&str, &[u64]) = ("g", &[4]);
    let uno = |op: &str, ins: &[&str], at: &[Vec<u8>]| vec![onnx_node(op, ins, &["y"], at)];
    let producto = |a: &str, b: &str, s: &str| onnx_node("MatMul", &[a, b], &[s], &[]);
    type Caso<'a> = (&'a str, u64, Vec<Vec<u8>>, Vec<(&'a str, &'a [u64])>);
    let casos: Vec<Caso> = vec![
        ("approximate", 20, uno("Gelu", &["x"], &[attr_str("approximate", "otra")]), vec![x]),
        // El `broadcast` de antes de la versión 7.
        ("versión 6", 6, uno("Add", &["x", "g"], &[attr_int("broadcast", 1)]), vec![x, g]),
        ("dominio", 13, vec![con_dominio(uno("Relu", &["x"], &[]).remove(0), "propio")], vec![x]),
        ("forma", 14, uno("Add", &["x", "g"], &[]), vec![x, ("g", &[3])]),
        ("no se pueden multiplicar", 13, vec![producto("x", "w", "h"), producto("h", "v", "y")], vec![x, ("w", &[4, 5]), ("v", &[4, 2])]),
    ];
    for (dice, opset, nodos, entradas) in casos {
        let e = importa_mal(&modelo_onnx(opset, &nodos, &entradas));
        assert!(e.contains(dice), "`{dice}` no sale en: {e}");
    }
}
