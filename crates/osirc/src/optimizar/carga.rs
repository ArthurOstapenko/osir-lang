//! La carga real de un programa (`osir_workload` 1): cómo se ejecuta, cuánto pesa cada caso, qué
//! tiene que salir igual y qué opciones suyas se pueden mover (spec/optimize.md).

use osir_plan::json::{self, Json, Key, Node};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Medida {
    /// Lo que tarda el proceso, de principio a fin.
    Pared,
    /// Lo que dice el propio cliente: una línea `osir-ms NÚMERO` por petición.
    Declarada,
}

#[derive(Clone, Debug)]
pub struct Caso {
    pub name: String,
    /// Con `args`, el programa; con `command`, un cliente que lo usa.
    pub command: Option<Vec<String>>,
    pub args: Vec<String>,
    pub stdin: Option<PathBuf>,
    pub env: BTreeMap<String, String>,
    pub weight: u64,
    /// Copias a la vez.
    pub parallel: u32,
    /// Cuántas peticiones tiene en marcha el programa, si lo dice la carga: para las opciones por nivel.
    pub level: Option<u32>,
    pub measure: Medida,
    pub check_output: bool,
    pub outputs: Vec<String>,
    /// Solo valida: la búsqueda no lo ve.
    pub holdout: bool,
}

/// Un ajuste del propio programa. El primer valor es el que se usa hoy.
#[derive(Clone, Debug)]
pub struct Opcion {
    pub name: String,
    pub values: Vec<Vec<String>>,
    /// El programa admite un valor por nivel: `4:5,3` es 5 con hasta 4 peticiones en marcha y 3 con más.
    pub by_level: bool,
}

#[derive(Clone, Debug)]
pub struct Carga {
    pub cases: Vec<Caso>,
    pub options: Vec<Opcion>,
    pub cwd: PathBuf,
    /// Ejecuciones por ronda, si las cuenta la carga: el cliente calienta él, y cada una trae varias peticiones.
    pub runs: Option<usize>,
    pub fingerprint: String,
}

type Falla = (Option<json::Pos>, String);
type Miembros = [(Key, Node)];

fn fail<T>(n: &Node, message: impl Into<String>) -> Result<T, Falla> {
    Err((Some(n.pos), message.into()))
}

fn object<'a>(n: &'a Node, what: &str, known: &[&str]) -> Result<&'a Miembros, Falla> {
    let Json::Obj(members) = &n.value else {
        return fail(n, format!("{what} tiene que ser un objeto y es {}", n.value.kind()));
    };
    if let Some((k, _)) = members.iter().find(|(k, _)| !known.contains(&k.name.as_str())) {
        return Err((Some(k.pos), format!("clave desconocida «{}» en {what}: se admiten {}", k.name, known.join(", "))));
    }
    Ok(members)
}

fn get<'a>(members: &'a Miembros, key: &str) -> Option<&'a Node> {
    members.iter().find(|(k, _)| k.name == key).map(|(_, v)| v)
}

fn list<'a>(n: &'a Node, what: &str) -> Result<&'a [Node], Falla> {
    match &n.value {
        Json::Arr(v) => Ok(v),
        other => fail(n, format!("{what} tiene que ser una lista y es {}", other.kind())),
    }
}

fn string(n: &Node, what: &str) -> Result<String, Falla> {
    match &n.value {
        Json::Str(s) if !s.contains('\0') => Ok(s.clone()),
        other => fail(n, format!("{what} tiene que ser una cadena y es {}", other.kind())),
    }
}

fn strings(n: &Node, what: &str) -> Result<Vec<String>, Falla> {
    list(n, what)?.iter().map(|v| string(v, what)).collect()
}

fn uint(n: &Node, what: &str, max: u64) -> Result<u64, Falla> {
    match &n.value {
        Json::Num(s) => match s.parse::<u64>() {
            Ok(v) if (1..=max).contains(&v) => Ok(v),
            _ => fail(n, format!("{what} tiene que ser un entero de 1 a {max}")),
        },
        other => fail(n, format!("{what} tiene que ser un número y es {}", other.kind())),
    }
}

fn boolean(n: &Node, what: &str) -> Result<bool, Falla> {
    match n.value {
        Json::Bool(b) => Ok(b),
        _ => fail(n, format!("{what} tiene que ser true o false")),
    }
}

fn name(n: &Node, what: &str) -> Result<String, Falla> {
    let s = string(n, what)?;
    if s.is_empty() || s.len() > 64 || !s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
        return fail(n, format!("{what} lleva letras, cifras, «_» o «-»"));
    }
    Ok(s)
}

/// Los huecos `{...}` de un texto que conoce la carga.
fn placeholders(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('{').filter_map(|(i, _)| {
        let rest = &text[i + 1..];
        let body = &rest[..rest.find('}')?];
        (body == "program" || body == "tmp" || body.starts_with("option:")).then_some(body)
    })
}

impl Carga {
    pub fn read(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("error reading {path}: {e}"))?;
        let dir = std::fs::canonicalize(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).ok_or("la carga necesita un directorio")?;
        Self::parse(&text, &dir).map_err(|(pos, m)| match pos {
            Some(p) => format!("{path}:{p}: {m}"),
            None => format!("{path}: {m}"),
        })
    }

    fn parse(text: &str, dir: &Path) -> Result<Self, Falla> {
        let root = json::parse(text).map_err(|(p, m)| (Some(p), m))?;
        let top = object(&root, "la carga", &["osir_workload", "description", "cwd", "cases", "options", "runs"])?;
        match get(top, "osir_workload").map(|n| &n.value) {
            Some(Json::Num(v)) if v == "1" => {}
            _ => return fail(&root, "falta \"osir_workload\": 1"),
        }
        if let Some(n) = get(top, "description") {
            string(n, "description")?;
        }
        let cwd = match get(top, "cwd") {
            None => dir.to_path_buf(),
            Some(n) => match dir.join(string(n, "cwd")?).canonicalize() {
                Ok(p) if p.is_dir() => p,
                _ => return fail(n, "cwd no es un directorio"),
            },
        };
        let mut options = Vec::new();
        for n in get(top, "options").map_or(Ok(&[][..]), |n| list(n, "options"))? {
            let o = object(n, "una opción", &["name", "values", "by_level"])?;
            let name = name(get(o, "name").ok_or((Some(n.pos), "a la opción le falta name".into()))?, "name")?;
            let values = get(o, "values").ok_or((Some(n.pos), format!("a la opción «{name}» le falta values")))?;
            let values = list(values, "values")?.iter()
                .map(|v| if matches!(v.value, Json::Arr(_)) { strings(v, "un valor") } else { string(v, "un valor").map(|s| vec![s]) })
                .collect::<Result<Vec<_>, _>>()?;
            if !(2..=16).contains(&values.len()) || values.iter().collect::<BTreeSet<_>>().len() != values.len() {
                return fail(n, format!("«{name}» necesita de 2 a 16 valores distintos; el primero es el de hoy"));
            }
            if options.iter().any(|o: &Opcion| o.name == name) {
                return fail(n, format!("opción repetida «{name}»"));
            }
            let by_level = get(o, "by_level").map(|v| boolean(v, "by_level")).transpose()?.unwrap_or(false);
            if by_level && !values.iter().all(|v| matches!(&v[..], [one] if !one.is_empty() && !one.contains([',', ':']))) {
                return fail(n, format!("«{name}» va por nivel: cada valor es una palabra sin «,» ni «:», que juntan los de varios niveles, como 4:5,3"));
            }
            options.push(Opcion { name, values, by_level });
        }
        let node = get(top, "cases").ok_or((Some(root.pos), "falta cases".into()))?;
        let mut cases: Vec<Caso> = Vec::new();
        for n in list(node, "cases")? {
            let c = object(n, "un caso", &["name", "args", "command", "stdin", "env", "weight", "parallel", "level", "measure", "check", "outputs", "holdout"])?;
            let title = name(get(c, "name").ok_or((Some(n.pos), "al caso le falta name".into()))?, "name")?;
            if cases.iter().any(|c| c.name == title) {
                return fail(n, format!("caso repetido «{title}»"));
            }
            let command = get(c, "command").map(|v| strings(v, "command")).transpose()?;
            if command.as_ref().is_some_and(Vec::is_empty) || command.is_some() && get(c, "args").is_some() {
                return fail(n, format!("«{title}»: args son los argumentos del programa y command, un cliente que lo usa. Va uno de los dos"));
            }
            if let Some(v) = &command && !v.iter().any(|a| a.contains("{program}")) {
                return fail(n, format!("«{title}»: command no usa {{program}}, así que no mide el programa"));
            }
            let mut env = BTreeMap::new();
            if let Some(e) = get(c, "env") {
                let Json::Obj(members) = &e.value else { return fail(e, "env tiene que ser un objeto") };
                for (k, v) in members {
                    if k.name.is_empty() || k.name.contains(['=', '\0']) {
                        return Err((Some(k.pos), "nombre de variable incorrecto".into()));
                    }
                    env.insert(k.name.clone(), string(v, "una variable")?);
                }
            }
            let measure = match get(c, "measure").map(|v| string(v, "measure")).transpose()?.as_deref() {
                None | Some("wall") => Medida::Pared,
                Some("reported") if command.is_some() => Medida::Declarada,
                Some("reported") => return fail(n, format!("«{title}»: \"measure\": \"reported\" necesita command: los tiempos los da el cliente")),
                Some(_) => return fail(n, "measure es wall o reported"),
            };
            let check_output = match get(c, "check").map(|v| string(v, "check")).transpose()?.as_deref() {
                // Lo que escribe un cliente lleva sus tiempos.
                None => measure == Medida::Pared,
                Some("output") if measure == Medida::Pared => true,
                Some("output") => return fail(n, format!("«{title}»: la salida de un cliente lleva tiempos y no se repite. Que compruebe él las respuestas y salga con error")),
                Some("status") => false,
                Some(_) => return fail(n, "check es output o status"),
            };
            let stdin = match get(c, "stdin") {
                None => None,
                Some(v) => {
                    let p = cwd.join(string(v, "stdin")?);
                    if !p.is_file() {
                        return fail(v, format!("stdin: no existe {}", p.display()));
                    }
                    Some(p)
                }
            };
            let caso = Caso {
                command,
                args: get(c, "args").map(|v| strings(v, "args")).transpose()?.unwrap_or_default(),
                stdin,
                env,
                weight: get(c, "weight").map(|v| uint(v, "weight", 1_000_000)).transpose()?.unwrap_or(1),
                parallel: get(c, "parallel").map(|v| uint(v, "parallel", 256)).transpose()?.unwrap_or(1) as u32,
                level: get(c, "level").map(|v| uint(v, "level", 255)).transpose()?.map(|n| n as u32),
                measure,
                check_output,
                outputs: get(c, "outputs").map(|v| strings(v, "outputs")).transpose()?.unwrap_or_default(),
                holdout: get(c, "holdout").map(|v| boolean(v, "holdout")).transpose()?.unwrap_or(false),
                name: title,
            };
            if caso.outputs.iter().any(|o| !o.starts_with("{tmp}/") || o.contains("..")) {
                return fail(n, format!("«{}»: outputs son ficheros que escribe el programa en {{tmp}}/", caso.name));
            }
            if caso.parallel > 1 && !caso.outputs.is_empty() {
                return fail(n, format!("«{}»: varias copias a la vez escribirían el mismo fichero", caso.name));
            }
            for text in caso.texts() {
                for p in placeholders(text) {
                    if let Some(o) = p.strip_prefix("option:") && !options.iter().any(|x| x.name == o) {
                        return fail(n, format!("«{}»: no hay ninguna opción «{o}»", caso.name));
                    }
                }
            }
            cases.push(caso);
        }
        if cases.len() > 64 || !cases.iter().any(|c| !c.holdout) {
            return fail(node, "hacen falta de 1 a 64 casos, y al menos uno sin holdout");
        }
        let runs = get(top, "runs").map(|v| uint(v, "runs", 31)).transpose()?.map(|n| n as usize);
        if let Some(c) = cases.iter().find(|c| runs.is_some() && c.measure != Medida::Declarada) {
            return fail(get(top, "runs").unwrap(), format!("runs es para clientes que calientan y dicen sus tiempos, y «{}» no lleva \"measure\": \"reported\"", c.name));
        }
        for o in &options {
            let hole = format!("{{option:{}}}", o.name);
            if !cases.iter().any(|c| !c.holdout && c.texts().any(|t| t.contains(&hole))) {
                return fail(&root, format!("ningún caso usa {hole}"));
            }
            if o.values.iter().any(|v| v.len() != 1) && cases.iter().any(|c| c.texts().any(|t| t.contains(&hole) && *t != hole)) {
                return fail(&root, format!("un valor de «{}» son varios argumentos, o ninguno: {hole} tiene que ir solo", o.name));
            }
            if o.by_level {
                let seen: Vec<&Caso> = cases.iter().filter(|c| !c.holdout).collect();
                if let Some(c) = seen.iter().find(|c| c.level.is_none()) {
                    return fail(&root, format!("«{}» va por nivel y «{}» no dice el suyo: \"level\": cuántas peticiones hay en marcha", o.name, c.name));
                }
                if seen.iter().all(|c| c.level == seen[0].level) {
                    return fail(&root, format!("«{}» va por nivel y todos los casos son del mismo", o.name));
                }
            }
            if o.values.iter().any(|v| v.len() != 1) && cases.iter().any(|c| c.env.values().any(|t| t.contains(&hole))) {
                return fail(&root, format!("«{}» va en una variable de entorno: cada valor es una cadena", o.name));
            }
        }
        let mut hash = Sha256::new();
        hash.update(text);
        Ok(Carga { cases, options, cwd, runs, fingerprint: format!("{:x}", hash.finalize()) })
    }
}

impl Caso {
    fn texts(&self) -> impl Iterator<Item = &String> {
        self.command.iter().flatten().chain(&self.args).chain(self.env.values()).chain(&self.outputs)
    }

    /// Los huecos con sus valores. `{option:x}` solo da tantos argumentos como tenga el valor.
    pub fn fill(&self, words: &[String], program: &Path, tmp: &Path, chosen: &BTreeMap<String, Vec<String>>) -> Vec<String> {
        let mut out = Vec::new();
        for w in words {
            if let Some(v) = w.strip_prefix("{option:").and_then(|r| r.strip_suffix('}')).and_then(|o| chosen.get(o)) {
                out.extend(v.iter().cloned());
                continue;
            }
            let mut t = w.replace("{program}", &program.display().to_string()).replace("{tmp}", &tmp.display().to_string());
            for (o, v) in chosen {
                if let [one] = &v[..] {
                    t = t.replace(&format!("{{option:{o}}}"), one);
                }
            }
            out.push(t);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(cases: &str, rest: &str) -> Result<Carga, String> {
        Carga::parse(&format!("{{\"osir_workload\": 1, \"cases\": [{cases}]{rest}}}"), Path::new("/")).map_err(|e| e.1)
    }

    #[test]
    fn a_workload_says_how_the_program_runs() {
        let c = parse(
            r#"{"name": "uno", "args": ["-q", "{option:hilos}", "--k={option:k}"], "weight": 3, "parallel": 2},
               {"name": "dos", "command": ["cliente", "{program}"], "measure": "reported", "holdout": true}"#,
            r#", "options": [{"name": "hilos", "values": [[], ["-T", "1"]]}, {"name": "k", "values": ["8", "16"]}]"#,
        ).unwrap();
        assert_eq!((c.cases[0].weight, c.cases[0].parallel, c.cases[0].check_output), (3, 2, true));
        assert_eq!((c.cases[1].measure, c.cases[1].check_output, c.cases[1].holdout), (Medida::Declarada, false, true));
        let pick = |h: usize| BTreeMap::from([("hilos".to_string(), c.options[0].values[h].clone()), ("k".to_string(), c.options[1].values[1].clone())]);
        let fill = |h| c.cases[0].fill(&c.cases[0].args, Path::new("p"), Path::new("t"), &pick(h));
        assert_eq!(fill(0), ["-q", "--k=16"]);
        assert_eq!(fill(1), ["-q", "-T", "1", "--k=16"]);
        let c = parse(
            r#"{"name": "uno", "args": ["{option:k}"], "level": 1}, {"name": "dos", "level": 8}, {"name": "mezcla", "holdout": true}"#,
            r#", "options": [{"name": "k", "values": ["3", "5"], "by_level": true}]"#,
        ).unwrap();
        assert!(c.options[0].by_level && c.cases.iter().map(|c| c.level).eq([Some(1), Some(8), None]));
    }

    #[test]
    fn mistakes_are_explained_instead_of_measured() {
        let bad = |cases: &str, rest: &str, why: &str| {
            let e = parse(cases, rest).unwrap_err();
            assert!(e.contains(why), "{e}");
        };
        bad("", "", "de 1 a 64 casos");
        bad(r#"{"name": "a", "holdout": true}"#, "", "al menos uno sin holdout");
        bad(r#"{"name": "a"}, {"name": "a"}"#, "", "repetido");
        bad(r#"{"name": "a", "arg": []}"#, "", "clave desconocida «arg»");
        bad(r#"{"name": "a", "command": ["x"]}"#, "", "no usa {program}");
        bad(r#"{"name": "a", "args": [], "command": ["{program}"]}"#, "", "uno de los dos");
        bad(r#"{"name": "a", "measure": "reported"}"#, "", "necesita command");
        bad(r#"{"name": "a", "weight": 0}"#, "", "de 1 a");
        bad(r#"{"name": "a", "args": ["{option:x}"]}"#, "", "ninguna opción «x»");
        bad(r#"{"name": "a", "outputs": ["/etc/x"]}"#, "", "{tmp}/");
        bad(r#"{"name": "a"}"#, r#", "options": [{"name": "x", "values": ["1", "2"]}]"#, "ningún caso usa");
        bad(r#"{"name": "a", "args": ["-{option:x}"]}"#, r#", "options": [{"name": "x", "values": [[], ["2"]]}]"#, "tiene que ir solo");
        bad(r#"{"name": "a", "args": ["{option:x}"]}"#, r#", "options": [{"name": "x", "values": ["1"]}]"#, "de 2 a 16");
        let two = r#"{"name": "a", "args": ["{option:x}"], "level": 1}, {"name": "b", "level": 2}"#;
        bad(two, r#", "options": [{"name": "x", "values": ["1", "2:3"], "by_level": true}]"#, "sin «,» ni «:»");
        bad(two, r#", "options": [{"name": "x", "values": ["1", []], "by_level": true}]"#, "sin «,» ni «:»");
        bad(two, r#", "options": [{"name": "x", "values": ["1", "2"], "by_level": 1}]"#, "true o false");
        bad(&two.replace("2}", "1}"), r#", "options": [{"name": "x", "values": ["1", "2"], "by_level": true}]"#, "todos los casos son del mismo");
        bad(&two.replace(", \"level\": 2", ""), r#", "options": [{"name": "x", "values": ["1", "2"], "by_level": true}]"#, "«b» no dice el suyo");
        bad(r#"{"name": "a", "level": 256}"#, "", "de 1 a 255");
    }
}
