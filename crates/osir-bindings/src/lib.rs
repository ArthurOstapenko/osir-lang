//! `osir-bindings`: Generador automático de interfaces *zero-copy* para
//! bibliotecas nativas compiladas por OSIR Compiler.
//!
//! Soporta:
//!   - **Java 22+ FFM (Project Panama):** genera una clase Java usando `Linker`,
//!     `SymbolLookup`, `FunctionDescriptor` y `MemorySegment` (cero copias,
//!     comprobación de longitudes en la frontera para no comprometer la JVM).
//!   - **C ABI Header (`.h`):** firma C estable lista para C, C++, Rust FFI y Python ctypes.

use osir_core::*;
use osir_plan::*;
use std::fmt::Write;

/// Genera un header C (`.h`) con la ABI exacta producida por `OSIR-Plan`.
pub fn emit_c_header(module: &Module, plan: &ModulePlan) -> String {
    let mut out = String::new();
    let guard = module.name.to_uppercase().replace('.', "_") + "_H";
    let _ = writeln!(out, "// Generated automatically by osirc (OSIR Bindings — C ABI)");
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}\n");
    let _ = writeln!(out, "#include <stdbool.h>");
    let _ = writeln!(out, "#include <stddef.h>");
    let _ = writeln!(out, "#include <stdint.h>\n");
    let _ = writeln!(out, "#ifdef __cplusplus\nextern \"C\" {{\n#endif\n");

    if module.schedules.values().any(|s| s.storage.compressed_bytes != 0) {
        out.push_str(include_str!("../../../runtime/osir_compressed.h"));
    }

    // Structs C de los `record` que algún plan pasa en AoS (mismo layout que `%struct.T`).
    let mut aos_types: Vec<&str> = Vec::new();
    for fplan in &plan.functions {
        for (tname, (layout, _)) in &fplan.record_layouts {
            if *layout == ChosenLayout::AoS && !aos_types.contains(&tname.as_str()) {
                aos_types.push(tname);
            }
        }
    }
    aos_types.sort();
    // Un campo `record` va anidado por valor: sus structs se declaran antes.
    let mut declared: Vec<String> = Vec::new();
    for tname in aos_types {
        let mut order = osir_core::nested_records(module, tname);
        order.push(tname.to_string());
        for t in order {
            if declared.contains(&t) {
                continue;
            }
            if let Some(td) = module.find_type(&t) {
                let _ = writeln!(out, "typedef struct {t} {{");
                for (f, fty) in &td.fields {
                    let cty = match fty {
                        TypeExpr::Named(inner) => inner.clone(),
                        t => c_scalar_ty(t).to_string(),
                    };
                    let _ = writeln!(out, "    {cty} {f};");
                }
                let _ = writeln!(out, "}} {t};\n");
            }
            declared.push(t);
        }
    }

    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if func.is_internal() {
            continue;
        }
        if fplan.kernel == Kernel::BatchDotF32 {
            let name = &func.name;
            let _ = writeln!(
                out,
                "void {name}(\n    const float* query,\n    const float* db,\n    float* scores,\n    int64_t m,\n    int64_t dim\n);\n"
            );
            continue;
        }
        emit_generic_c_decl(module, func, fplan, &mut out);
    }

    let variant_sites: usize = module
        .functions
        .iter()
        .zip(&plan.functions)
        .filter(|(_, p)| p.variant_force.is_none() && p.target == osir_plan::TargetDevice::Cpu)
        .map(|(f, _)| osir_core::variant_sites(module, f).len())
        .sum();
    if variant_sites > 0 {
        let (elegida, forzar) = osir_plan::variant_api(module);
        let _ = writeln!(
            out,
            "// `variant`: {variant_sites} sitios, numerados en el orden de las funciones y, dentro, en\n\
             // preorden (osirc plan los lista). Ramas: 0.. en orden, `else` la última.\n\
             // elegida: rama de la última ejecución (-1: aún ninguna; -2: no hay ese sitio).\n\
             // forzar: fija la rama (-1 quita el forzado); 0, o -1 si no hay ese sitio o rama.\n\
             int64_t {elegida}(int64_t sitio);\n\
             int64_t {forzar}(int64_t sitio, int64_t rama);\n\
             // Valor de env.* (0 mem_available, 1 mem_total, 2 cpu_threads, 3 cache_l2_bytes,\n\
             // 4 gpu, 5 gpu_memory_bytes, 6 gpu_free_bytes, 7 gpu_unified) y\n\
             // presupuesto de la aplicación, que manda sobre el sistema (UINT64_MAX lo quita).\n\
             uint64_t osir_rt_env(int32_t consulta);\n\
             void osir_rt_env_fijar(int32_t consulta, uint64_t valor);\n"
        );
    }
    if plan.options.runtime_table {
        let (cargar, exportar) = osir_plan::runtime_table_api(module);
        let _ = writeln!(
            out,
            "// Tabla de decisiones en ejecución (--runtime-table): umbrales de tamaño que no\n\
             // cambian el resultado. Formato: [\"OSIRTAB1\", 1, huella, n, (clave, valor) x n].\n\
             // Cargar devuelve los umbrales aplicados, o -1 si rechaza la tabla sin tocar nada;\n\
             // exportar escribe la tabla activa si caben y devuelve cuántos valores hacen falta.\n\
             int64_t {cargar}(const uint64_t* tabla, int64_t len);\n\
             int64_t {exportar}(uint64_t* tabla, int64_t cap);\n"
        );
    }
    let _ = writeln!(out, "#ifdef __cplusplus\n}}\n#endif");
    let _ = writeln!(out, "#endif // {guard}");
    out
}

/// Piezas Java de una función: campo `MethodHandle`, inicialización en el constructor
/// (único para toda la clase) y método público.
struct JavaFn {
    field: String,
    init: String,
    method: String,
}

/// Genera un wrapper Java 22+ FFM (Project Panama) *zero-copy* sobre `MemorySegment`.
///
/// La clase tiene un único constructor que resuelve todos los símbolos del módulo.
/// Cada método comprueba antes de cruzar a código nativo: longitudes no negativas,
/// tamaño de cada segmento (con `Math.multiplyExact`, sin desbordamiento) y las
/// precondiciones `where len(a) == len(b)` de la firma OSIR, de las que depende el
/// código nativo para no escribir fuera de los buffers.
pub fn emit_java_ffm(module: &Module, plan: &ModulePlan, class_name: &str) -> String {
    emit_java_ffm_with(module, plan, class_name, &JavaOptions::default())
}

/// Lo que cambia de la clase Java según dónde se use.
#[derive(Debug, Clone, Copy, Default)]
pub struct JavaOptions<'a> {
    /// Paquete Java de la clase (`package a.b;`). Sin él, la clase va en el paquete sin
    /// nombre, que un proyecto con paquetes no puede importar.
    pub package: Option<&'a str>,
    /// Ruta donde queda la biblioteca (la de `osirc install`): la clase la lleva en
    /// `LIBRARY` y gana un constructor, `new Clase(arena)`, que la carga de ahí.
    pub library: Option<&'a str>,
}

/// Literal de cadena Java con el texto exacto (UTF-8 en el fuente). Los caracteres de
/// control van en octal: javac traduce `\uXXXX` antes de leer la cadena, y `\u000a`
/// sería un salto de línea dentro del literal.
fn java_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                let _ = write!(out, "\\{:03o}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Como [`emit_java_ffm`], con las opciones de [`JavaOptions`].
pub fn emit_java_ffm_with(module: &Module, plan: &ModulePlan, class_name: &str, opts: &JavaOptions) -> String {
    let mut fns = Vec::new();
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if func.is_internal() {
            continue;
        }
        if fplan.kernel == Kernel::BatchDotF32 {
            fns.push(java_batch_dot_f32(&func.name));
        } else if let Some(ty) = abi_params(module, func, fplan)
            .into_iter()
            .filter_map(|p| match p { AbiParam::Scalar { ty, .. } => Some(ty), _ => None })
            .chain(func.returns.iter().map(|(_, t)| t.clone()))
            .find(java_by_value_unsupported)
        {
            // Sin `ValueLayout` que viaje como el ABI C: se omite y se dice por qué.
            fns.push(JavaFn {
                field: format!(
                    "    // `{}` no se expone: Java FFM no tiene un ValueLayout para `{}` por valor \
                     (usa el header C o pásalo dentro de un slice).",
                    func.name,
                    osir_core::printer::fmt_type(&ty)
                ),
                init: String::new(),
                method: String::new(),
            });
        } else {
            fns.push(java_generic_fn(module, func, fplan));
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "// Generated automatically by osirc (OSIR Bindings — Java 22+ FFM)");
    let _ = writeln!(out, "// Zero-copy native interface via java.lang.foreign.MemorySegment");
    if let Some(package) = opts.package {
        let _ = writeln!(out, "package {package};\n");
    }
    let _ = writeln!(out, "import java.lang.foreign.*;");
    let _ = writeln!(out, "import java.lang.invoke.MethodHandle;");
    let _ = writeln!(out, "import java.nio.file.Path;\n");
    let _ = writeln!(out, "public final class {class_name} {{");
    let _ = writeln!(out, "    private static final Linker LINKER = Linker.nativeLinker();\n");
    for f in &fns {
        let _ = writeln!(out, "{}", f.field);
    }
    let _ = writeln!(out);
    if let Some(library) = opts.library {
        let _ = writeln!(out, "    /** Ruta de la biblioteca instalada. */");
        let _ = writeln!(out, "    public static final Path LIBRARY = Path.of({});\n", java_string(library));
        let _ = writeln!(out, "    /** Carga la biblioteca instalada ({{@link #LIBRARY}}). */");
        let _ = writeln!(out, "    public {class_name}(Arena arena) {{");
        let _ = writeln!(out, "        this(LIBRARY, arena);");
        let _ = writeln!(out, "    }}\n");
    }
    let _ = writeln!(out, "    public {class_name}(Path libraryPath, Arena arena) {{");
    let _ = writeln!(
        out,
        "        SymbolLookup lookup = SymbolLookup.libraryLookup(libraryPath, arena);"
    );
    for f in &fns {
        let _ = writeln!(out, "{}", f.init);
    }
    let _ = writeln!(out, "    }}\n");
    for f in &fns {
        let _ = writeln!(out, "{}\n", f.method);
    }
    let _ = writeln!(out, "}}");
    out
}

fn java_batch_dot_f32(name: &str) -> JavaFn {
    let field = format!("MH_{}", name.to_uppercase());
    let method = to_camel_case(name);
    JavaFn {
        field: format!("    private final MethodHandle {field};"),
        init: format!("        this.{field} = LINKER.downcallHandle(\n\
               \x20           lookup.find(\"{name}\").orElseThrow(),\n\
               \x20           FunctionDescriptor.ofVoid(\n\
               \x20               ValueLayout.ADDRESS,\n\
               \x20               ValueLayout.ADDRESS,\n\
               \x20               ValueLayout.ADDRESS,\n\
               \x20               ValueLayout.JAVA_LONG,\n\
               \x20               ValueLayout.JAVA_LONG\n\
               \x20           )\n\
               \x20       );"),
        method: format!("    public void {method}(\n\
                 \x20           MemorySegment query,\n\
                 \x20           MemorySegment db,\n\
                 \x20           MemorySegment scores,\n\
                 \x20           long m,\n\
                 \x20           long dim) {{\n\
                 \x20       if (m < 0 || dim < 0) throw new IllegalArgumentException(\"negative size\");\n\
                 \x20       if (query.byteSize() < Math.multiplyExact(dim, 4L)\n\
                 \x20               || db.byteSize() < Math.multiplyExact(Math.multiplyExact(m, dim), 4L)\n\
                 \x20               || scores.byteSize() < Math.multiplyExact(m, 4L)) {{\n\
                 \x20           throw new IndexOutOfBoundsException(\"MemorySegment too small\");\n\
                 \x20       }}\n\
                 \x20       try {{\n\
                 \x20           {field}.invokeExact(query, db, scores, m, dim);\n\
                 \x20       }} catch (Throwable e$) {{\n\
                 \x20           throw new RuntimeException(\"OSIR native call failed\", e$);\n\
                 \x20       }}\n\
                 \x20   }}"),
    }
}


/// Precondiciones de longitud de la firma (`where len(a) op len(b)` / `op N`) sobre
/// parámetros slice, como `(expresión Java, descripción)`.
fn len_preconditions(func: &FnDecl) -> Vec<(String, String, String, String)> {
    let is_slice = |n: &str| {
        func.params
            .iter()
            .any(|(p, t)| p == n && matches!(t, TypeExpr::Slice { .. }))
    };
    // La longitud de un slice comprimido es la de su parte `sm` (un byte por elemento).
    let c_name = |n: &str| match osir_core::param_codec(func, n) {
        Some(_) => format!("{n}_sm"),
        None => n.to_string(),
    };
    let mut out = Vec::new();
    for wc in &func.where_clauses {
        let WhereClause::LenCmp { left, op, right } = wc else {
            continue;
        };
        if !is_slice(left) {
            continue;
        }
        let op_s = match op {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        };
        let (rhs_java, rhs_c) = match right {
            LenExpr::LenOf(r) if is_slice(r) => {
                let r = c_name(r);
                (format!("{}Len", to_camel_case(&r)), format!("{r}_len"))
            }
            LenExpr::LenOf(_) => continue,
            LenExpr::Const(c) => (format!("{c}L"), c.to_string()),
        };
        out.push((
            c_name(left),
            op_s.to_string(),
            rhs_java,
            rhs_c,
        ));
    }
    out
}

/// Un parámetro del ABI nativo tal como lo emite `osir-llvm`.
enum AbiParam {
    /// Puntero a elementos (`elem_bytes` por elemento); `c_ty` es el tipo C del elemento.
    Ptr {
        name: String,
        c_ty: String,
        is_const: bool,
        elem_bytes: u64,
        /// Slice al que pertenece (su longitud es `{slice}_len`).
        slice: String,
    },
    /// Longitud (`int64_t`) de un slice.
    Len { slice: String },
    Scalar { name: String, ty: TypeExpr },
}

/// Parámetros del ABI: slices de escalares = `(ptr, len)`; slices de `record` en SoA =
/// un puntero por campo caliente (en orden de declaración) y la longitud; en AoS =
/// puntero al struct C y la longitud; escalares por valor (`bool` como `bool` C).
fn abi_params(module: &Module, func: &FnDecl, fplan: &FunctionPlan) -> Vec<AbiParam> {
    let mut out = Vec::new();
    for (pname, pty) in &func.params {
        if pty.is_erased() {
            continue;
        }
        // Un slice comprimido (`where compress(R, codec)`) llega como las partes del
        // contenedor, cada una con su puntero y su longitud: `{slice}_{parte}`.
        if let Some(parts) = osir_core::param_codec(func, pname).and_then(osir_core::codec_parts) {
            for part in parts {
                let int = TypeExpr::Int {
                    signed: false,
                    width: part.width,
                    sem: osir_core::IntSem::Wrap,
                };
                let name = format!("{pname}_{}", part.name);
                out.push(AbiParam::Ptr {
                    name: name.clone(),
                    c_ty: c_scalar_ty(&int).to_string(),
                    is_const: true,
                    elem_bytes: type_byte_size(&int),
                    slice: name.clone(),
                });
                out.push(AbiParam::Len { slice: name });
            }
            continue;
        }
        match pty {
            TypeExpr::Slice { cap, elem, .. } => {
                let is_const = matches!(cap, CapMode::Shr);
                match elem.as_ref() {
                    TypeExpr::Named(tname) => {
                        let td = module.find_type(tname);
                        match (fplan.record_layouts.get(tname), td) {
                            // Una hoja anidada `a.x` se llama `{slice}_a_x` en C y Java.
                            (Some((ChosenLayout::SoA, hot)), Some(_)) => {
                                for leaf in osir_core::record_leaves(module, tname).unwrap_or_default() {
                                    if hot.contains(&leaf.name()) {
                                        out.push(AbiParam::Ptr {
                                            name: format!("{pname}_{}", leaf.path.join("_")),
                                            c_ty: c_scalar_ty(&leaf.ty).to_string(),
                                            is_const,
                                            elem_bytes: type_byte_size(&leaf.ty),
                                            slice: pname.clone(),
                                        });
                                    }
                                }
                            }
                            (_, td) => out.push(AbiParam::Ptr {
                                name: pname.clone(),
                                c_ty: tname.clone(),
                                is_const,
                                elem_bytes: td
                                    .and_then(|td| osir_core::c_layout(module, &td.name))
                                    .map_or(8, |(size, _)| size),
                                slice: pname.clone(),
                            }),
                        }
                    }
                    e => out.push(AbiParam::Ptr {
                        name: pname.clone(),
                        c_ty: c_scalar_ty(e).to_string(),
                        is_const,
                        elem_bytes: type_byte_size(e),
                        slice: pname.clone(),
                    }),
                }
                out.push(AbiParam::Len {
                    slice: pname.clone(),
                });
            }
            _ => out.push(AbiParam::Scalar {
                name: pname.clone(),
                ty: pty.clone(),
            }),
        }
    }
    // Match the native expansion, protecting generated names against
    // collisions with scalars, slice lengths and SoA pointers.
    if !func.params.iter().any(|(_, t)| matches!(t, TypeExpr::Named(_))) {
        return out;
    }
    let mut names: std::collections::HashSet<_> = out.iter().map(|p| match p {
        AbiParam::Len { slice } => format!("{slice}_len"),
        AbiParam::Ptr { name, .. } | AbiParam::Scalar { name, .. } => name.clone(),
    }).collect();
    let mut expanded = Vec::new();
    for p in out {
        if let AbiParam::Scalar { name, ty: TypeExpr::Named(t) } = &p
            && let Some(leaves) = record_leaves(module, t)
        {
            for (i, leaf) in leaves.into_iter().enumerate() {
                let mut field = format!("{name}_field{i}");
                while !names.insert(field.clone()) {
                    field.push('_');
                }
                expanded.push(AbiParam::Scalar { name: field, ty: leaf.ty });
            }
        } else {
            expanded.push(p);
        }
    }
    expanded
}

fn emit_generic_c_decl(module: &Module, func: &FnDecl, fplan: &FunctionPlan, out: &mut String) {
    let ret_ty = func
        .returns
        .iter()
        .find(|(_, t)| !t.is_erased())
        .map(|(_, t)| c_scalar_ty(t))
        .unwrap_or("void");
    let params: Vec<String> = abi_params(module, func, fplan)
        .into_iter()
        .map(|p| match p {
            AbiParam::Ptr {
                name,
                c_ty,
                is_const,
                ..
            } => format!("{}{c_ty}* {name}", if is_const { "const " } else { "" }),
            AbiParam::Len { slice } => format!("int64_t {slice}_len"),
            AbiParam::Scalar { name, ty } => format!("{} {name}", c_scalar_ty(&ty)),
        })
        .collect();
    for (pname, _) in &func.params {
        if osir_core::param_codec(func, pname) == Some("float_exp3") {
            let _ = writeln!(
                out,
                "/* `{pname}` arrives compressed with float_exp3 (lib/compress/float_exp3.osir, fe3_encode): \
                 n = {pname}_sm_len weights, G = max(1, ceil(n/64)), S = ceil(G/64); {pname}_tab_len == 8, \
                 {pname}_p0/p1/p2/gb_len >= G, {pname}_sb_len >= S, {pname}_esc_len >= 1. Checked on entry (trap). */"
            );
        }
    }
    let pre = len_preconditions(func);
    let mut conds: Vec<String> = pre
            .iter()
            .map(|(l, op, _, rhs_c)| format!("{l}_len {op} {rhs_c}"))
            .collect();
    for wc in &func.where_clauses {
        match wc {
            WhereClause::Nonzero(n) => conds.push(format!("{n} != 0")),
            WhereClause::Index { index, slice } => {
                let suffix = if osir_core::param_codec(func, slice).is_some() { "_sm" } else { "" };
                conds.push(format!("{index} < {slice}{suffix}_len"));
            }
            _ => {}
        }
    }
    if !conds.is_empty() {
        let _ = writeln!(
            out,
            "/* Preconditions (OSIR `where`): {}. The native code checks them on entry and traps (aborts) if violated. */",
            conds.join(", ")
        );
    }
    // En C, `f()` declara argumentos sin especificar: sin parámetros es `f(void)`.
    let params = if params.is_empty() { "void".to_string() } else { params.join(", ") };
    let _ = writeln!(out, "{ret_ty} {}({params});\n", func.name);
}

fn java_generic_fn(module: &Module, func: &FnDecl, fplan: &FunctionPlan) -> JavaFn {
    let handle_field = format!("MH_{}", func.name.to_uppercase());
    let java_method = to_camel_case(&func.name);
    let ret_ty = func
        .returns
        .iter()
        .find(|(_, t)| !t.is_erased())
        .map(|(_, t)| t.clone());

    let mut desc_args = Vec::new();
    let mut java_params = Vec::new();
    let mut call_args = Vec::new();
    let mut checks = Vec::new();

    for p in abi_params(module, func, fplan) {
        match p {
            AbiParam::Ptr {
                name,
                elem_bytes,
                slice,
                ..
            } => {
                let jn = to_camel_case(&name);
                let jlen = format!("{}Len", to_camel_case(&slice));
                desc_args.push("ValueLayout.ADDRESS".to_string());
                java_params.push(format!("MemorySegment {jn}"));
                call_args.push(jn.clone());
                checks.push(format!(
                    "        if ({jlen} < 0 || {jn}.byteSize() < Math.multiplyExact({jlen}, {elem_bytes}L)) \
                     throw new IndexOutOfBoundsException(\"MemorySegment `{jn}` too small\");"
                ));
            }
            AbiParam::Len { slice } => {
                let jlen = format!("{}Len", to_camel_case(&slice));
                desc_args.push("ValueLayout.JAVA_LONG".to_string());
                java_params.push(format!("long {jlen}"));
                call_args.push(jlen);
            }
            AbiParam::Scalar { name, ty } => {
                desc_args.push(java_value_layout(&ty).to_string());
                java_params.push(format!("{} {name}", java_prim_ty(&ty)));
                call_args.push(name);
            }
        }
    }
    for (left, op, rhs, _) in len_preconditions(func) {
        checks.push(format!(
            "        if (!({}Len {op} {rhs})) \
             throw new IllegalArgumentException(\"precondition violated: len({left}) {op} {rhs}\");",
            to_camel_case(&left)
        ));
    }

    for wc in &func.where_clauses {
        let invalid = match wc {
            WhereClause::Nonzero(n) => format!("{n} == 0"),
            WhereClause::Index { index, slice } => {
                let x = if osir_core::param_codec(func, slice).is_some() { format!("{slice}_sm") } else { slice.clone() };
                format!("{index} < 0 || {index} >= {}Len", to_camel_case(&x))
            }
            _ => continue,
        };
        checks.push(format!("        if ({invalid}) throw new IllegalArgumentException(\"scalar precondition violated\");"));
    }

    let desc_expr = match &ret_ty {
        Some(rt) => format!(
            "FunctionDescriptor.of(\n                {},\n                {}\n            )",
            java_value_layout(rt),
            desc_args.join(",\n                ")
        ),
        None => format!(
            "FunctionDescriptor.ofVoid(\n                {}\n            )",
            desc_args.join(",\n                ")
        ),
    };

    let field = format!("    private final MethodHandle {handle_field};");
    let init = format!(
        "        this.{handle_field} = LINKER.downcallHandle(\n\
         \x20           lookup.find(\"{}\").orElseThrow(),\n\
         \x20           {desc_expr}\n\
         \x20       );",
        func.name
    );

    let jret = ret_ty.as_ref().map(java_prim_ty).unwrap_or("void");
    let mut method = String::new();
    let _ = writeln!(
        method,
        "    public {jret} {java_method}({}) {{",
        java_params.join(", ")
    );
    for chk in &checks {
        let _ = writeln!(method, "{chk}");
    }
    let _ = writeln!(method, "        try {{");
    if let Some(rt) = &ret_ty {
        let _ = writeln!(
            method,
            "            return ({}) {handle_field}.invokeExact({});",
            java_prim_ty(rt),
            call_args.join(", ")
        );
    } else {
        let _ = writeln!(
            method,
            "            {handle_field}.invokeExact({});",
            call_args.join(", ")
        );
    }
    // `e$`: Java admite `$` en un nombre y OSIR no, así que no choca con ningún parámetro
    // (con `t` fallaba una función con un parámetro `t`).
    let _ = write!(
        method,
        "        }} catch (Throwable e$) {{\n\
         \x20           throw new RuntimeException(\"OSIR native call failed\", e$);\n\
         \x20       }}\n\
         \x20   }}"
    );
    JavaFn { field, init, method }
}

fn c_scalar_ty(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Unit => "void",
        TypeExpr::Bool => "bool",
        TypeExpr::Int { signed: true, width: IntWidth::W8, .. } => "int8_t",
        TypeExpr::Int { signed: false, width: IntWidth::W8, .. } => "uint8_t",
        TypeExpr::Int { signed: true, width: IntWidth::W16, .. } => "int16_t",
        TypeExpr::Int { signed: false, width: IntWidth::W16, .. } => "uint16_t",
        TypeExpr::Float { width: FloatWidth::F16, .. } => "_Float16",
        TypeExpr::Int { signed: true, width: IntWidth::W32, .. } => "int32_t",
        TypeExpr::Int { signed: false, width: IntWidth::W32, .. } => "uint32_t",
        TypeExpr::Int { signed: true, width: IntWidth::W64, .. } => "int64_t",
        TypeExpr::Int { signed: false, width: IntWidth::W64, .. } => "uint64_t",
        TypeExpr::Float { width: FloatWidth::F32, .. } => "float",
        TypeExpr::Float { width: FloatWidth::F64, .. } => "double",
        TypeExpr::Int { signed: true, width: IntWidth::W128, .. } => "__int128",
        TypeExpr::Int { signed: false, width: IntWidth::W128, .. } => "unsigned __int128",
        _ => "void*",
    }
}

fn java_prim_ty(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Unit => "void",
        TypeExpr::Bool => "boolean",
        TypeExpr::Int { width: IntWidth::W8, .. } => "byte",
        TypeExpr::Int { width: IntWidth::W16, .. } => "short",
        TypeExpr::Int { width: IntWidth::W32, .. } => "int",
        TypeExpr::Int { width: IntWidth::W64, .. } => "long",
        TypeExpr::Float { width: FloatWidth::F32, .. } => "float",
        TypeExpr::Float { width: FloatWidth::F64, .. } => "double",
        _ => "MemorySegment",
    }
}

/// `f16` viaja en un registro de coma flotante y los enteros de 128 bits en dos
/// registros: ningún `ValueLayout` de Java FFM los representa por valor.
fn java_by_value_unsupported(ty: &TypeExpr) -> bool {
    matches!(
        ty,
        TypeExpr::Float { width: FloatWidth::F16, .. } | TypeExpr::Int { width: IntWidth::W128, .. }
    )
}

fn java_value_layout(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Bool => "ValueLayout.JAVA_BOOLEAN",
        TypeExpr::Int { width: IntWidth::W8, .. } => "ValueLayout.JAVA_BYTE",
        TypeExpr::Int { width: IntWidth::W16, .. } => "ValueLayout.JAVA_SHORT",
        TypeExpr::Int { width: IntWidth::W32, .. } => "ValueLayout.JAVA_INT",
        TypeExpr::Int { width: IntWidth::W64, .. } => "ValueLayout.JAVA_LONG",
        TypeExpr::Float { width: FloatWidth::F32, .. } => "ValueLayout.JAVA_FLOAT",
        TypeExpr::Float { width: FloatWidth::F64, .. } => "ValueLayout.JAVA_DOUBLE",
        _ => "ValueLayout.ADDRESS",
    }
}

fn type_byte_size(ty: &TypeExpr) -> u64 {
    match ty {
        TypeExpr::Bool | TypeExpr::Int { width: IntWidth::W8, .. } => 1,
        TypeExpr::Int { width: IntWidth::W16, .. } | TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
        TypeExpr::Int { width: IntWidth::W32, .. } | TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
        TypeExpr::Int { width: IntWidth::W64, .. } | TypeExpr::Float { width: FloatWidth::F64, .. } => 8,
        _ => 8,
    }
}

fn to_camel_case(snake: &str) -> String {
    let mut out = String::new();
    let mut upper = false;
    for ch in snake.chars() {
        if ch == '_' {
            upper = true;
        } else if upper {
            out.push(ch.to_ascii_uppercase());
            upper = false;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Lo que cambia del módulo Rust según dónde se use.
#[derive(Debug, Clone, Copy, Default)]
pub struct RustOptions<'a> {
    /// Ruta donde queda la biblioteca (la de `osirc install`): el módulo la lleva en
    /// `LIBRARY` y gana `Struct::load()`, que la carga de ahí.
    pub library: Option<&'a str>,
}

/// Genera un módulo Rust sin dependencias que carga la biblioteca con `dlopen` desde
/// su ruta (como la clase Java), así que el programa no necesita `rpath` ni enlazarla
/// al compilar. Cada función con slices y escalares tiene un método seguro sobre
/// `&[T]` / `&mut [T]` que comprueba las precondiciones `where len(..)` de la firma
/// antes de cruzar a código nativo (si no se cumplen, `panic!`). Las que reciben
/// slices de `record`, slices comprimidos o tipos sin equivalente en Rust no se exponen: el
/// módulo dice por qué y remite al header C.
pub fn emit_rust(module: &Module, plan: &ModulePlan, struct_name: &str, opts: &RustOptions) -> String {
    let mut fields = Vec::new();
    let mut inits = Vec::new();
    let mut methods = Vec::new();
    let mut skipped = Vec::new();
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if func.is_internal() {
            continue;
        }
        match rust_fn(module, func, fplan) {
            Ok((field, init, method)) => {
                fields.push(field);
                inits.push(init);
                methods.push(method);
            }
            Err(why) => skipped.push(format!("// `{}` no se expone en Rust: {why}. Usa el header C.", func.name)),
        }
    }
    let mut out = String::new();
    let _ = writeln!(out, "// Generated automatically by osirc (OSIR Bindings — Rust)");
    let _ = writeln!(out, "// Carga la biblioteca nativa con dlopen; sin dependencias.");
    let _ = writeln!(out, "#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]\n");
    let _ = writeln!(out, "use core::ffi::{{c_char, c_int, c_void}};");
    let _ = writeln!(out, "use std::ffi::{{CStr, CString}};");
    let _ = writeln!(out, "use std::path::Path;\n");
    let _ = writeln!(out, "#[cfg_attr(target_os = \"linux\", link(name = \"dl\"))]");
    let _ = writeln!(out, "extern \"C\" {{");
    let _ = writeln!(out, "    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;");
    let _ = writeln!(out, "    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;");
    let _ = writeln!(out, "    fn dlerror() -> *mut c_char;");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "const RTLD_NOW: c_int = 2;\n");
    let _ = writeln!(out, "fn last_error() -> String {{");
    let _ = writeln!(out, "    let e = unsafe {{ dlerror() }};");
    let _ = writeln!(out, "    if e.is_null() {{ \"dlerror sin mensaje\".into() }} else {{ unsafe {{ CStr::from_ptr(e) }}.to_string_lossy().into_owned() }}");
    let _ = writeln!(out, "}}\n");
    for s in &skipped {
        let _ = writeln!(out, "{s}");
    }
    if !skipped.is_empty() {
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "/// Las funciones de la biblioteca `{}`. La biblioteca queda cargada hasta que", module.name);
    let _ = writeln!(out, "/// termina el proceso (sus hilos pueden seguir vivos).");
    let _ = writeln!(out, "#[derive(Clone, Copy)]");
    let _ = writeln!(out, "pub struct {struct_name} {{");
    for f in &fields {
        let _ = writeln!(out, "{f}");
    }
    let _ = writeln!(out, "}}\n");
    let _ = writeln!(out, "impl {struct_name} {{");
    if let Some(library) = opts.library {
        let _ = writeln!(out, "    /// Ruta de la biblioteca instalada.");
        let _ = writeln!(out, "    pub const LIBRARY: &'static str = {library:?};\n");
        let _ = writeln!(out, "    /// Carga la biblioteca instalada ([`Self::LIBRARY`]).");
        let _ = writeln!(out, "    pub fn load() -> Result<Self, String> {{");
        let _ = writeln!(out, "        Self::open(Self::LIBRARY)");
        let _ = writeln!(out, "    }}\n");
    }
    let _ = writeln!(out, "    /// Carga la biblioteca de `path` y resuelve todos sus símbolos.");
    let _ = writeln!(out, "    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {{");
    let _ = writeln!(out, "        let path = path.as_ref();");
    let _ = writeln!(out, "        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;");
    let _ = writeln!(out, "        let handle = unsafe {{ dlopen(c.as_ptr(), RTLD_NOW) }};");
    let _ = writeln!(out, "        if handle.is_null() {{");
    let _ = writeln!(out, "            return Err(format!(\"no se pudo cargar {{}}: {{}}\", path.display(), last_error()));");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "        let sym = |name: &CStr| {{");
    let _ = writeln!(out, "            let p = unsafe {{ dlsym(handle, name.as_ptr()) }};");
    let _ = writeln!(out, "            if p.is_null() {{ Err(format!(\"falta el símbolo {{}} en {{}}\", name.to_string_lossy(), path.display())) }} else {{ Ok(p) }}");
    let _ = writeln!(out, "        }};");
    let _ = writeln!(out, "        Ok(Self {{");
    for i in &inits {
        let _ = writeln!(out, "{i}");
    }
    let _ = writeln!(out, "        }})");
    let _ = writeln!(out, "    }}");
    for m in &methods {
        let _ = writeln!(out, "\n{m}");
    }
    let _ = writeln!(out, "}}");
    out
}

fn rust_scalar_ty(ty: &TypeExpr) -> Option<&'static str> {
    Some(match ty {
        TypeExpr::Bool => "bool",
        TypeExpr::Int { signed: true, width: IntWidth::W8, .. } => "i8",
        TypeExpr::Int { signed: false, width: IntWidth::W8, .. } => "u8",
        TypeExpr::Int { signed: true, width: IntWidth::W16, .. } => "i16",
        TypeExpr::Int { signed: false, width: IntWidth::W16, .. } => "u16",
        TypeExpr::Int { signed: true, width: IntWidth::W32, .. } => "i32",
        TypeExpr::Int { signed: false, width: IntWidth::W32, .. } => "u32",
        TypeExpr::Int { signed: true, width: IntWidth::W64, .. } => "i64",
        TypeExpr::Int { signed: false, width: IntWidth::W64, .. } => "u64",
        TypeExpr::Float { width: FloatWidth::F32, .. } => "f32",
        TypeExpr::Float { width: FloatWidth::F64, .. } => "f64",
        // `i128`/`u128` de Rust no siguen el ABI C en todas las plataformas, y `f16`
        // aún no es estable.
        _ => return None,
    })
}

/// (campo, inicialización, método) de una función, o por qué no se expone.
fn rust_fn(module: &Module, func: &FnDecl, fplan: &FunctionPlan) -> Result<(String, String, String), String> {
    if fplan.kernel == Kernel::BatchDotF32 {
        return Err("es un núcleo batch_dot con ABI propio".into());
    }
    if func.params.iter().any(|(p, _)| osir_core::param_codec(func, p).is_some()) {
        return Err("recibe un slice comprimido".into());
    }
    let name = &func.name;
    let ret = match func.returns.iter().find(|(_, t)| !t.is_erased()) {
        Some((_, t)) => Some(rust_scalar_ty(t).ok_or_else(|| format!("devuelve `{}`", osir_core::printer::fmt_type(t)))?),
        None => None,
    };
    let mut ffi = Vec::new();
    let mut params = Vec::new();
    let mut args = Vec::new();
    for p in abi_params(module, func, fplan) {
        match p {
            AbiParam::Ptr { name: pn, is_const, slice, .. } => {
                let (_, ty) = func.params.iter().find(|(n, _)| *n == slice).expect("slice del ABI");
                let TypeExpr::Slice { elem, .. } = ty else { return Err("slice sin tipo".into()) };
                let elem = rust_scalar_ty(elem)
                    .ok_or_else(|| format!("`{pn}` es un slice de `{}`", osir_core::printer::fmt_type(elem)))?;
                if is_const {
                    ffi.push(format!("*const {elem}"));
                    params.push(format!("{pn}: &[{elem}]"));
                    args.push(format!("{pn}.as_ptr()"));
                } else {
                    ffi.push(format!("*mut {elem}"));
                    params.push(format!("{pn}: &mut [{elem}]"));
                    args.push(format!("{pn}.as_mut_ptr()"));
                }
            }
            AbiParam::Len { slice } => {
                ffi.push("i64".into());
                args.push(format!("{slice}.len() as i64"));
            }
            AbiParam::Scalar { name: pn, ty } => {
                let t = rust_scalar_ty(&ty)
                    .ok_or_else(|| format!("`{pn}` es `{}` por valor", osir_core::printer::fmt_type(&ty)))?;
                ffi.push(t.into());
                params.push(format!("{pn}: {t}"));
                args.push(pn);
            }
        }
    }
    let ret_s = ret.map(|r| format!(" -> {r}")).unwrap_or_default();
    let fn_ty = format!("unsafe extern \"C\" fn({}){ret_s}", ffi.join(", "));
    let field = format!("    {name}: {fn_ty},");
    let init = format!(
        "            {name}: unsafe {{ core::mem::transmute::<*mut c_void, {fn_ty}>(sym(c\"{name}\")?) }},"
    );
    let mut checks = String::new();
    for (left, op, _, rhs_c) in len_preconditions(func) {
        let rhs = match rhs_c.strip_suffix("_len") {
            Some(r) if func.params.iter().any(|(n, _)| n == r) => format!("{r}.len()"),
            _ => rhs_c.clone(),
        };
        let _ = writeln!(
            checks,
            "        assert!({left}.len() {op} {rhs}, \"precondición de {name}: len({left}) {op} {rhs_c}\");"
        );
    }
    for wc in &func.where_clauses {
        let valid = match wc {
            WhereClause::Nonzero(n) => format!("{n} != 0"),
            WhereClause::Index { index, slice } => format!("{index} < {slice}.len() as u64"),
            _ => continue,
        };
        let _ = writeln!(checks, "        assert!({valid}, \"precondición escalar de {name}\");");
    }
    let mut method = String::new();
    if !checks.is_empty() {
        let _ = writeln!(method, "    /// # Panics\n    ///\n    /// Si no se cumplen las precondiciones `where` de la firma OSIR.");
    }
    let _ = writeln!(method, "    pub fn {name}(&self{}{}){ret_s} {{", if params.is_empty() { "" } else { ", " }, params.join(", "));
    method.push_str(&checks);
    let _ = writeln!(method, "        unsafe {{ (self.{name})({}) }}", args.join(", "));
    let _ = write!(method, "    }}");
    Ok((field, init, method))
}
