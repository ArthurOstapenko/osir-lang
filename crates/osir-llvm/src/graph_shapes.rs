//! Exact-shape dispatch for local CPU graph profiles.
use super::*;
use osir_plan::GraphProfile;

/// Text size up to which a kernel may be expanded in place for a tiny call.
/// Vector loops are written out in the IR, so the text is about four times
/// longer than what LLVM finally keeps once the length is constant.
const SMALL_IR: usize = 128 * 1024;

// Only called for checked shape-preserving kernels with read-only parameters. The runtime
// joins all workers before returning, so the stack context stays live.
// Each worker owns a disjoint interval of whole rows and its own scratch.
pub(super) fn split_rows(
    name: &str,
    linkage: &str,
    rows: osir_core::GraphRows,
    bytes: usize,
    parameters: usize,
) -> String {
    let osir_core::GraphRows {
        width,
        threads,
        parts,
        single_row,
    } = rows;
    // Carry immutable scale and bias vectors verbatim to each worker.
    // The outer profile guard establishes all lengths before dispatch.
    let mut signature = String::new();
    let mut params = String::new();
    let mut loads = String::new();
    let mut stores = String::new();
    for i in 0..parameters {
        let slot = i + 2;
        write!(signature, "ptr %p{i}, i64 %np{i}, ").unwrap();
        write!(params, "ptr %p{i}, i64 {width}, ").unwrap();
        writeln!(
            stores,
            "  %slot{i} = getelementptr ptr, ptr %ctx, i64 {slot}\n  store ptr %p{i}, ptr %slot{i}"
        )
        .unwrap();
        writeln!(
            loads,
            "  %slot{i} = getelementptr ptr, ptr %ctx, i64 {slot}\n  %p{i} = load ptr, ptr %slot{i}"
        )
        .unwrap();
    }
    let slots = parameters + 2;
    // A one-row invocation needs neither a pool nor a loop. Expose the
    // checked constant length to LLVM in calibration and final dispatch.
    let fast = if width <= 64 && bytes <= SMALL_IR {
        format!(
            r#"  %one = icmp eq i64 %nx, {width}
  br i1 %one, label %tiny, label %many
tiny:
  tail call void @{name}.serial(ptr %x, i64 {width}, {params}ptr %y, i64 {width}) alwaysinline
  ret void
many:"#
        )
    } else {
        String::new()
    };
    let call = if single_row {
        let inline = if bytes <= SMALL_IR {
            " alwaysinline"
        } else {
            ""
        };
        format!(
            r#"  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body
body:
  %xi = getelementptr float, ptr %src, i64 %i
  %yi = getelementptr float, ptr %dst, i64 %i
  call void @{name}.serial(ptr %xi, i64 {width}, {params}ptr %yi, i64 {width}){inline}
  %next = add i64 %i, {width}
  br label %loop
exit:"#
        )
    } else {
        format!("  tail call void @{name}.serial(ptr %src, i64 %n, {params}ptr %dst, i64 %n)")
    };
    let dispatch = if threads == 1 {
        format!("  call void @{name}.rows(i64 0, i64 %rows, i64 0, ptr %ctx)")
    } else {
        format!(
            "  %used = call i64 @osir_rt_grouped_parts(i64 %rows, i64 {threads}, i64 1, ptr @{name}.rows, ptr %ctx, i64 {parts}, i64 1, i64 1)"
        )
    };
    format!(
        r#"
define internal void @{name}.rows(i64 %lo, i64 %hi, i64 %part, ptr %ctx) {{
entry:
  %x = load ptr, ptr %ctx
  %out = getelementptr ptr, ptr %ctx, i64 1
  %y = load ptr, ptr %out
{loads}  %offset = mul i64 %lo, {width}
  %r = sub i64 %hi, %lo
  %n = mul i64 %r, {width}
  %src = getelementptr float, ptr %x, i64 %offset
  %dst = getelementptr float, ptr %y, i64 %offset
{call}
  ret void
}}
define {linkage}void @{name}(ptr %x, i64 %nx, {signature}ptr %y, i64 %ny) {{
{fast}
  %ctx = alloca [{slots} x ptr]
  store ptr %x, ptr %ctx
  %out = getelementptr ptr, ptr %ctx, i64 1
  store ptr %y, ptr %out
{stores}  %rows = udiv i64 %nx, {width}
{dispatch}
  ret void
}}
"#
    )
}

pub(super) fn emit(
    profile: &GraphProfile,
    out: &mut String,
    decls: &mut BTreeSet<String>,
) -> Result<(), LowerError> {
    let name = &profile.name;
    let arity = profile.kernels[0].lengths[0].len();
    let args = (0..arity)
        .map(|i| format!("ptr %p{i}, i64 %n{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut cases = String::new();
    let mut bodies = String::new();
    for (i, kernel) in profile.kernels.iter().enumerate() {
        let symbol = format!("{name}.graph{i}");
        let start = out.len();
        for (f, p) in kernel.module.functions.iter().zip(&kernel.functions) {
            let code =
                generic::GenericLlvmEmitter::emit_with_linkage(&kernel.module, f, p, "internal ")?;
            // These are isolated compiler-generated modules. Rename helpers
            // and parallel workers together with their private entry point.
            out.push_str(&code.ir.replace("@candidate_kernel", &format!("@{symbol}")));
            decls.extend(code.decls);
        }
        let mut tiny = false;
        for lengths in &kernel.lengths {
            let nx = lengths[0];
            writeln!(cases, "    i64 {nx}, label %shape{nx}").unwrap();
            writeln!(bodies, "shape{nx}:").unwrap();
            let mut ok = "true".to_owned();
            for (j, len) in lengths.iter().enumerate().skip(1) {
                writeln!(bodies, "  %eq{nx}_{j} = icmp eq i64 %n{j}, {len}").unwrap();
                writeln!(bodies, "  %ok{nx}_{j} = and i1 {ok}, %eq{nx}_{j}").unwrap();
                ok = format!("%ok{nx}_{j}");
            }
            // Sharing a serial loop across several shapes otherwise hides the
            // trip count of tiny calls from LLVM. Specialize at most one call
            // per kernel, after checking every length. A private scalar
            // helper (e.g. exp) does not make the entry point parallel.
            // Bound the entire emitted expansion, including its helpers.
            if kernel.lengths.len() > 1
                && lengths == &kernel.lengths[0]
                && arity == 2
                && nx <= 64
                && kernel.functions.iter().all(|p| p.cpu_threads == 1)
                && kernel.module.schedules["candidate_kernel"]
                    .graph_rows
                    .is_none()
                && out.len() - start <= SMALL_IR
            {
                tiny = true;
                writeln!(bodies, "  br i1 {ok}, label %tiny{i}, label %fallback").unwrap();
                writeln!(bodies, "tiny{i}:\n  tail call void @{symbol}(ptr %p0, i64 {nx}, ptr %p1, i64 {}) alwaysinline\n  ret void",lengths[1]).unwrap();
            } else {
                writeln!(bodies, "  br i1 {ok}, label %run{i}, label %fallback").unwrap();
            }
        }
        let serial_stages = kernel.lengths.len() == 1
            && kernel.lengths[0][0] > 64
            && kernel.module.schedules["candidate_kernel"].graph_rows.is_none()
            && kernel.functions.iter().all(|p| p.cpu_threads == 1)
            && kernel.module.functions.len() > 1;
        if tiny || serial_stages {
            // The other shapes keep the code that was calibrated, which takes the
            // length as an argument. With only one shape left LLVM would propagate
            // its constant, and 17 rows of 32 ran 1.6x slower on Zen 2.
            writeln!(bodies, "run{i}:").unwrap();
            for j in 0..arity {
                writeln!(bodies, "  %len{i}_{j} = call i64 asm \"\", \"=r,0\"(i64 %n{j})").unwrap();
            }
            let hidden = (0..arity).map(|j| format!("ptr %p{j}, i64 %len{i}_{j}")).collect::<Vec<_>>().join(", ");
            writeln!(bodies, "  tail call void @{symbol}({hidden})\n  ret void").unwrap();
        } else {
            writeln!(
                bodies,
                "run{i}:\n  tail call void @{symbol}({args})\n  ret void"
            )
            .unwrap();
        }
    }
    writeln!(out,"define void @{name}({args}) {{\nentry:\n  switch i64 %n0, label %fallback [\n{cases}  ]\n{bodies}fallback:\n  tail call void @{name}.default({args})\n  ret void\n}}").unwrap();
    Ok(())
}
