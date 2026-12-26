//! A single exact, per-thread entry for generated graphs. Every exposed
//! slice has 32-bit elements. Only the final slice is written.
use osir_core::{FnDecl, TypeExpr};
use std::fmt::Write;

pub(super) fn wrapper(f: &FnDecl, budget: u64) -> String {
    let slices: Vec<_> = f
        .params
        .iter()
        .filter_map(|(name, ty)| matches!(ty, TypeExpr::Slice { .. }).then_some(name))
        .collect();
    let last = slices.len() - 1;
    let args = (0..=last)
        .map(|i| format!("ptr %a{i}, i64 %n{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let name = &f.name;
    // The usual reset hook clears the valid flag between calibration sequences.
    let cap = budget.saturating_sub(40 + 8 * slices.len() as u64) / 4;
    if cap == 0 {
        return format!(
            "@{name}.state = internal thread_local global {}\ndefine void @{name}({args}) {{\n call void @{name}.compute({args})\n ret void\n}}\n",
            super::ROW_STATE
        );
    }
    let mut ir = format!(
        "@{name}.state = internal thread_local global {}
@{name}.sizes = internal thread_local global [{} x i64] zeroinitializer
@{name}.data = internal thread_local global [{cap} x i32] zeroinitializer
define void @{name}({args}) {{
entry:
  %sum0 = add i64 0, 0
  %ok0 = icmp eq i64 0, 0
  %valid = load i64, ptr @{name}.state
  %hit0 = icmp eq i64 %valid, 1
",
        super::ROW_STATE,
        slices.len()
    );
    let mut compare = String::new();
    let mut save = String::new();
    for (i, param) in slices.iter().enumerate() {
        let j = i + 1;
        // The relative_bias generator uses scratch only as a length witness.
        // Its payload may be uninitialized, so never even compare it.
        let scratch = param.as_str() == "scratch";
        let len = if scratch {
            "0".into()
        } else {
            format!("%n{i}")
        };
        writeln!(
            ir,
            "  %size{i} = getelementptr i64, ptr @{name}.sizes, i64 {i}
  %prior{i} = load i64, ptr %size{i}
  %same{i} = icmp eq i64 %prior{i}, %n{i}
  %hit{j} = and i1 %hit{i}, %same{i}
  %nonzero{i} = icmp ugt i64 %n{i}, 0
  %fits{i} = icmp ule i64 %n{i}, {cap}
  %safe{i} = and i1 %nonzero{i}, %fits{i}
  %ok{j} = and i1 %ok{i}, %safe{i}
  %sum{j} = add i64 %sum{i}, {len}
  %slot{i} = getelementptr i32, ptr @{name}.data, i64 %sum{i}
  %bytes{i} = mul i64 %n{i}, 4"
        )
        .unwrap();
        writeln!(save, "  store i64 %n{i}, ptr %size{i}").unwrap();
        if !scratch {
            writeln!(save, "  call void @llvm.memcpy.p0.p0.i64(ptr %slot{i}, ptr %a{i}, i64 %bytes{i}, i1 false)").unwrap();
        }
        if i < last {
            writeln!(compare, "check{i}:").unwrap();
            if scratch {
                writeln!(compare, "  br label %check{j}").unwrap();
            } else {
                writeln!(
                    compare,
                    "  %eq{i} = call i1 @{name}.equal(ptr %a{i}, ptr %slot{i}, i64 %n{i})
  br i1 %eq{i}, label %check{j}, label %miss"
                )
                .unwrap();
            }
        }
    }
    let n = slices.len();
    writeln!(
        ir,
        "  %fits = icmp ule i64 %sum{n}, {cap}
  %cache = and i1 %ok{n}, %fits
  %try = and i1 %cache, %hit{n}
  br i1 %try, label %check0, label %miss
{compare}check{last}:
  call void @llvm.memcpy.p0.p0.i64(ptr %a{last}, ptr %slot{last}, i64 %bytes{last}, i1 false)
  ret void
miss:
  call void @{name}.compute({args})
  br i1 %cache, label %save, label %done
save:
{save}  store i64 1, ptr @{name}.state
  br label %done
done:
  ret void
}}"
    )
    .unwrap();
    ir + &include_str!("tiles/equal.ll").replace("$FN", name)
}
