//! Un módulo con solo unas funciones y las que llaman. El análisis de `osirc advise` prueba cada
//! cambio en el módulo entero: con uno pequeño se puede hacer mientras se escribe.
use osir_core::facts::child_regions;
use osir_core::*;
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Los nodos y las regiones que no hacen falta no se copian. Las posiciones son las mismas.
pub fn recorta(m: &Module, pide: impl Fn(&str) -> bool) -> Module {
    let usadas = alcanza(m, pide);
    let de = |n: &String| usadas.contains(n);
    let mut out = Module {
        types: m.types.clone(),
        foreigns: m.foreigns.clone(),
        prepared_tiles: m.prepared_tiles.clone(),
        prepared_caches: m.prepared_caches.clone(),
        memoized: m.memoized.clone(),
        relative_attention: m.relative_attention.clone(),
        schedules: m.schedules.iter().filter(|(n, _)| de(n)).map(|(n, s)| (n.clone(), s.clone())).collect(),
        graph_savings: m.graph_savings.iter().filter(|g| de(&g.function)).cloned().collect(),
        approximations: m.approximations.iter().filter(|a| de(&a.function)).cloned().collect(),
        tuned_constants: m.tuned_constants.clone(),
        library_functions: m.library_functions.clone(),
        ..Module::new(m.name.clone(), m.version)
    };
    let mut copia = Copia { de: m, a: &mut out, hechas: HashMap::new() };
    let funciones: Vec<FnDecl> = m.functions.iter().filter(|f| de(&f.name)).map(|f| FnDecl { body: copia.region(f.body), ..f.clone() }).collect();
    out.functions = funciones;
    out
}

/// Los nombres de esas funciones y de todas a las que llegan sus llamadas.
fn alcanza(m: &Module, pide: impl Fn(&str) -> bool) -> BTreeSet<String> {
    let mut usadas: BTreeSet<String> = m.functions.iter().map(|f| &f.name).filter(|n| pide(n)).cloned().collect();
    let mut quedan: VecDeque<String> = usadas.iter().cloned().collect();
    while let Some(f) = quedan.pop_front().and_then(|n| m.find_function(&n)) {
        for n in llama(m, f) {
            if usadas.insert(n.clone()) {
                quedan.push_back(n.clone());
            }
        }
    }
    usadas
}

/// Las funciones a las que llama esta.
pub fn llama<'a>(m: &'a Module, f: &FnDecl) -> BTreeSet<&'a String> {
    let mut out = BTreeSet::new();
    let mut regiones = vec![f.body];
    while let Some(r) = regiones.pop() {
        for &n in &m.region(r).nodes {
            let kind = &m.node(n).kind;
            match kind {
                NodeKind::Call { callee, .. } => out.extend(Some(callee)),
                // `task.start<P>(f, …)` recibe una función como un valor más.
                NodeKind::Io { args, .. } => out.extend(args.iter().filter_map(|a| if let Expr::Var(v) = a { Some(v) } else { None })),
                _ => {}
            }
            regiones.extend(child_regions(kind));
        }
    }
    out.retain(|n| m.find_function(n).is_some());
    out
}

struct Copia<'a> {
    de: &'a Module,
    a: &'a mut Module,
    hechas: HashMap<RegionId, RegionId>,
}

impl Copia<'_> {
    fn region(&mut self, id: RegionId) -> RegionId {
        if let Some(r) = self.hechas.get(&id) {
            return *r;
        }
        let mut region = self.de.region(id).clone();
        for n in &mut region.nodes {
            let mut nodo = self.de.node(*n).clone();
            for r in regiones(&mut nodo.kind) {
                *r = self.region(*r);
            }
            *n = self.a.alloc_node(nodo);
        }
        let nueva = self.a.alloc_region(region);
        if let Some(t) = self.de.tensor_loops.get(&id) {
            self.a.tensor_loops.insert(nueva, *t);
        }
        self.hechas.insert(id, nueva);
        nueva
    }
}

/// Las subregiones de un nodo, para cambiarlas. Van en el orden de [`child_regions`].
fn regiones(kind: &mut NodeKind) -> Vec<&mut RegionId> {
    match kind {
        NodeKind::Gamma { then_region, else_region, .. } => vec![then_region, else_region],
        NodeKind::ThetaSeq { body, .. }
        | NodeKind::ParMap { body, .. }
        | NodeKind::ParCompact { body, .. }
        | NodeKind::ParMapReduce { body, .. }
        | NodeKind::ParFor { body, .. }
        | NodeKind::ParBlocks { body, .. }
        | NodeKind::ThetaWhile { body, .. }
        | NodeKind::Fold { body, .. } => vec![body],
        NodeKind::Contract { fast, fallback, .. } => vec![fast, fallback],
        NodeKind::Alt { branches, .. } => branches.iter_mut().collect(),
        NodeKind::Variant { arms, otherwise, .. } => arms.iter_mut().map(|(_, r)| r).chain([otherwise]).collect(),
        otro => {
            debug_assert!(child_regions(otro).is_empty());
            vec![]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copia_solo_lo_que_se_alcanza() {
        let src = include_str!("../../../../examples/observa/primos.osir");
        let m = parse_module(src).unwrap();
        let entero = recorta(&m, |_| true);
        assert_eq!(print_module(&entero), print_module(&m));
        for f in &m.functions {
            let r = recorta(&m, |n| n == f.name);
            assert!(r.nodes.len() <= m.nodes.len());
            assert!(!osir_verify::verify_module(r).has_errors(), "{}", f.name);
        }
    }
}
