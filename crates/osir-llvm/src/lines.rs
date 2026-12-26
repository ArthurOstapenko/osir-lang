//! De qué línea de OSIR sale cada instrucción, para `--lines` (spec/observe.md).
//!
//! No cambia el código que se emite. Mientras se baja una función se apunta la línea en la que
//! nace cada registro, y al final, con el texto ya cerrado, [`Lines::annotate`] cuelga de cada
//! instrucción su `!dbg`. Sin [`record`] no se apunta nada.
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::rc::Rc;

thread_local! {
    static RECORDED: RefCell<Option<HashMap<String, Rc<Function>>>> = const { RefCell::new(None) };
}

struct Function {
    name: String,
    line: usize,
    registers: HashMap<String, usize>,
}

/// La función que se está bajando.
pub(crate) struct Recorder {
    pub line: usize,
    registers: HashMap<String, usize>,
}

impl Recorder {
    pub fn start(line: usize) -> Option<Self> {
        RECORDED.with_borrow(Option::is_some).then(|| Self { line, registers: HashMap::new() })
    }

    pub fn define(&mut self, register: &str) {
        self.registers.insert(register.to_string(), self.line);
    }

    /// `ir` trae la función y los bucles que se sacaron de ella: comparten registros.
    pub fn finish(self, name: &str, line: usize, ir: &str) {
        let function = Rc::new(Function { name: name.to_string(), line, registers: self.registers });
        RECORDED.with_borrow_mut(|r| {
            if let Some(map) = r {
                map.extend(ir.lines().filter_map(defined).map(|s| (s.to_string(), function.clone())));
            }
        });
    }
}

/// El símbolo que define una línea `define ... @símbolo(`.
fn defined(line: &str) -> Option<&str> {
    let rest = &line.strip_prefix("define ")?[line.find('@')? - "define ".len() + 1..];
    match rest.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next(),
        None => rest.split('(').next(),
    }
}

pub struct Lines {
    functions: HashMap<String, Rc<Function>>,
}

/// Dónde está escrita una línea: la ruta del fichero y su línea en él.
pub type Place = (String, usize);

/// Baja con `emit` y devuelve además las líneas.
pub fn record<T>(emit: impl FnOnce() -> T) -> (T, Lines) {
    RECORDED.set(Some(HashMap::new()));
    let out = emit();
    let functions = RECORDED.take().unwrap_or_default();
    (out, Lines { functions })
}

impl Lines {
    /// La función de OSIR a la que pertenece un símbolo. Las envolturas y las variantes que no
    /// pasan por el emisor general se reconocen por el nombre: `f.default`, `f.cpu0`.
    fn owner(&self, symbol: &str) -> Option<(&Rc<Function>, bool)> {
        if let Some(f) = self.functions.get(symbol) {
            return Some((f, true));
        }
        let mut head = symbol;
        while let Some((shorter, _)) = head.rsplit_once('.') {
            if let Some(f) = self.functions.get(shorter) {
                return Some((f, false));
            }
            head = shorter;
        }
        let inside = |f: &&Rc<Function>| symbol == f.name || symbol.strip_prefix(&f.name).is_some_and(|r| r.starts_with('.'));
        self.functions.values().filter(inside).max_by_key(|f| f.name.len()).map(|f| (f, false))
    }

    /// Añade a `ll` la información de líneas de DWARF. `place` dice en qué fichero está la línea
    /// `n` de una función. `renamed` son los símbolos que cambiaron de nombre: (nuevo, antiguo).
    ///
    /// Las piezas que pone el compilador (`f.bias`, `osir.tile.normalize`) llevan su propio nombre: así, copiadas dentro de `f`, se
    /// sabe cuánto tarda cada una. Las que comparten varias funciones no tienen línea.
    pub fn annotate(&self, ll: &str, renamed: &[(&str, &str)], place: impl Fn(&str, usize) -> Place) -> String {
        let Some(first) = self.functions.values().map(|f| place(&f.name, f.line).0).min() else { return ll.to_string() };
        let used = ll.lines().filter_map(|l| l.strip_prefix('!')?.split_once(" = ")?.0.parse::<usize>().ok());
        let mut meta = Metadata { next: used.max().map_or(0, |n| n + 1).max(1000), ..Default::default() };
        let unit = meta.id();
        let types = meta.id();
        let mut out = String::with_capacity(ll.len() * 5 / 4);
        let mut current: Option<Scope> = None;
        // Una instrucción puede ocupar varias líneas (`switch ... [`): la marca va en la última.
        let mut open = 0i32;
        for line in ll.lines() {
            if let Some(symbol) = defined(line) {
                let old = renamed.iter().find(|(new, _)| *new == symbol).map_or(symbol, |(_, old)| old);
                current = Some(line.trim_end().ends_with('{')).filter(|x| *x).map(|_| {
                    let (f, exact) = self.owner(old).map_or_else(
                        || (Rc::new(Function { name: symbol.to_string(), line: 0, registers: HashMap::new() }), false),
                        |(f, exact)| (f.clone(), exact),
                    );
                    let (file, at) = if f.line == 0 { (first.clone(), 0) } else { place(&f.name, f.line) };
                    let file = meta.file(&file);
                    let program = meta.id();
                    let _ = writeln!(
                        meta.text,
                        "!{program} = distinct !DISubprogram(name: \"{}\", linkageName: \"{symbol}\", scope: !{file}, file: !{file}, line: {at}, type: !{types}, scopeLine: {at}, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !{unit})",
                        if exact { &f.name } else { old }
                    );
                    Scope { function: f.clone(), registers: exact, program, line: f.line, ids: BTreeMap::new(), checks: BTreeMap::new(), block: String::new() }
                });
                match &current {
                    Some(s) => {
                        let head = line.trim_end();
                        let _ = writeln!(out, "{}!dbg !{} {{", &head[..head.len() - 1], s.program);
                    }
                    None => {
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                open = 0;
                continue;
            }
            if line == "}" {
                current = None;
            }
            let code = without_comment(line).trim_end();
            if let (Some(scope), Some(label)) = (current.as_mut(), code.strip_suffix(':').filter(|l| !l.starts_with(' '))) {
                scope.block = label.to_string();
            }
            let Some(scope) = current.as_mut().filter(|_| !code.is_empty() && (open > 0 || line.starts_with([' ', '\t']))) else {
                out.push_str(line);
                out.push('\n');
                continue;
            };
            if open == 0
                && scope.registers
                && let Some((register, _)) = code.trim_start().split_once(" = ")
                && let Some(&l) = scope.function.registers.get(register)
            {
                scope.line = l;
            }
            open += balance(code);
            if open > 0 || code.ends_with(',') {
                out.push_str(line);
                out.push('\n');
                continue;
            }
            open = 0;
            // Las comprobaciones de una función comparten la instrucción que la para. Si llega una sola línea, es de esa; si llegan
            // varias, de ninguna.
            let mut from = scope.line;
            if code.trim_start().starts_with("br ") {
                for label in code.split("label %").skip(1) {
                    let label = label.split(|c: char| c == ',' || c.is_whitespace()).next().unwrap_or(label);
                    if label.starts_with("trap") {
                        scope.checks.entry(label.to_string()).and_modify(|l| if *l != from { *l = 0 }).or_insert(from);
                    }
                }
            } else if code.contains("@llvm.trap(") && let Some(&l) = scope.checks.get(&scope.block) {
                from = l;
            }
            let id = match scope.ids.get(&from) {
                Some(&id) => id,
                None => {
                    let id = meta.id();
                    let (at, column) = if from == 0 { (0, 0) } else { (place(&scope.function.name, from).1, 1) };
                    let _ = writeln!(meta.text, "!{id} = !DILocation(line: {at}, column: {column}, scope: !{})", scope.program);
                    scope.ids.insert(from, id);
                    id
                }
            };
            let _ = writeln!(out, "{code}, !dbg !{id}");
        }
        if meta.files.is_empty() {
            return ll.to_string();
        }
        let first = *meta.files.values().min().expect("hay un fichero");
        let flags = [meta.id(), meta.id()];
        let _ = writeln!(
            out,
            "\n!llvm.dbg.cu = !{{!{unit}}}\n!llvm.module.flags = !{{!{}, !{}}}\n\
             !{} = !{{i32 7, !\"Dwarf Version\", i32 4}}\n!{} = !{{i32 2, !\"Debug Info Version\", i32 3}}\n\
             !{unit} = distinct !DICompileUnit(language: DW_LANG_C99, file: !{first}, producer: \"osirc\", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)\n\
             !{types} = !DISubroutineType(types: !{{null}})",
            flags[0], flags[1], flags[0], flags[1]
        );
        out.push_str(&meta.text);
        out
    }
}

struct Scope {
    function: Rc<Function>,
    registers: bool,
    program: usize,
    line: usize,
    ids: BTreeMap<usize, usize>,
    /// Por bloque que para el programa, la línea desde la que se llega; 0 si son varias.
    checks: BTreeMap<String, usize>,
    block: String,
}

#[derive(Default)]
struct Metadata {
    next: usize,
    files: BTreeMap<String, usize>,
    text: String,
}

impl Metadata {
    fn id(&mut self) -> usize {
        self.next += 1;
        self.next - 1
    }

    fn file(&mut self, path: &str) -> usize {
        if let Some(&id) = self.files.get(path) {
            return id;
        }
        let id = self.id();
        let escaped = |s: &str| s.replace('\\', "\\5C").replace('"', "\\22");
        let _ = writeln!(self.text, "!{id} = !DIFile(filename: \"{}\", directory: \"\")", escaped(path));
        self.files.insert(path.to_string(), id);
        id
    }
}

/// La línea sin su comentario. Un `;` entre comillas (`asm`) no lo es.
fn without_comment(line: &str) -> &str {
    let mut quoted = false;
    for (i, c) in line.bytes().enumerate() {
        match c {
            b'"' => quoted = !quoted,
            b';' if !quoted => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Paréntesis y corchetes que la línea deja abiertos.
fn balance(code: &str) -> i32 {
    let mut quoted = false;
    let mut open = 0;
    for c in code.bytes() {
        match c {
            b'"' => quoted = !quoted,
            b'(' | b'[' | b'{' if !quoted => open += 1,
            b')' | b']' | b'}' if !quoted => open -= 1,
            _ => {}
        }
    }
    open
}
