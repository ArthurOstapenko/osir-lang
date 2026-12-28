//! Espacio conjunto **grafo + tesela + memoria** (`graph-space`) sobre RVSDG.
//!
//! Combina en un solo espacio verificable:
//! 1. **Fusión de bucles y eliminación de temporales** ([`super::par_for_fusion::FusionMode`]):
//!    ninguna, 1:1 exacta, o rematerialización acotada en accesos indexados (`SwiGLU → e16`,
//!    `RMSNorm → e16`, `RMSNorm → GEMM`).
//! 2. **Política de teselas** ([`TileAxis`]): por defecto del backend o particiones explícitas
//!    compatibles con CIVIC.
//! 3. **Política de memoria** ([`MemoryAxis`]): reservas separadas, reciclaje local (`buffers`),
//!    cesión en el sitio (`inplace`) o espacio compartido (`workspace`).
//!
//! Cada candidata conserva el contrato numérico exacto del módulo original y puede volver a
//! verificarse con `osir_verify::verify_module`.

use super::par_for_fusion::{FusionMode, FusionReport, fuse_module};
use super::{OptOptions, OptStats, optimize_module_with};
use osir_core::{Module, Schedule};

/// Eje de teselas del espacio conjunto `graph-space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileAxis {
    Default,
    Block([u64; 3]),
}

/// Eje de gestión de memoria del espacio conjunto `graph-space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAxis {
    Original,
    ReuseBuffers,
    ReuseInplace,
    Workspace(u64),
}

/// Un punto del espacio conjunto `(fusión, tesela, memoria)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphSpacePoint {
    pub fusion: FusionMode,
    pub tile: TileAxis,
    pub memory: MemoryAxis,
}

impl GraphSpacePoint {
    pub fn label(&self) -> String {
        let f = match self.fusion {
            FusionMode::None => "fusion=none",
            FusionMode::Exact1to1 => "fusion=1to1",
            FusionMode::Rematerialize { preserve_gemm: true, .. } => "fusion=safe",
            FusionMode::Rematerialize { .. } => "fusion=remat",
        };
        let t = match self.tile {
            TileAxis::Default => "tile=auto".to_string(),
            TileAxis::Block([m, n, k]) => format!("tile={m}x{}x{n}", k * 16),
        };
        let m = match self.memory {
            MemoryAxis::Original => "mem=original",
            MemoryAxis::ReuseBuffers => "mem=buffers",
            MemoryAxis::ReuseInplace => "mem=inplace",
            MemoryAxis::Workspace(_) => "mem=workspace",
        };
        format!("{f} {t} {m}")
    }
}

/// Candidata materializada y deduplicada del espacio `graph-space`.
#[derive(Clone, Debug)]
pub struct GraphSpaceCandidate {
    pub point: GraphSpacePoint,
    pub module: Module,
    pub stats: OptStats,
    pub fusion_report: FusionReport,
}

/// Identificadores estables del perfil de programa. Solo se ofrecen las
/// combinaciones que afectan a bucles sin política explícita.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Resources {
    #[default]
    Original,
    Buffers,
    Tile,
    Both,
}

impl Resources {
    pub fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Buffers => "buffers",
            Self::Tile => "24x128x64",
            Self::Both => "buffers+24x128x64",
        }
    }

    pub fn candidates(m: &Module) -> Vec<Self> {
        let (mut buffers, mut tile) = (false, false);
        for f in &m.functions {
            let (b, t) = eligible(m, f);
            buffers |= b;
            tile |= t;
            if buffers && tile {
                break;
            }
        }
        let mut v = vec![Self::Original];
        if buffers {
            v.push(Self::Buffers);
        }
        if tile {
            v.push(Self::Tile);
        }
        if buffers && tile {
            v.push(Self::Both);
        }
        v
    }

    fn point(self, fusion: FusionMode) -> GraphSpacePoint {
        GraphSpacePoint {
            fusion,
            tile: if matches!(self, Self::Tile | Self::Both) {
                // Schedule guarda MC, KC y el número de paneles de 16 columnas.
                TileAxis::Block([24, 64, 128 / 16])
            } else {
                TileAxis::Default
            },
            memory: if matches!(self, Self::Buffers | Self::Both) {
                MemoryAxis::ReuseBuffers
            } else {
                MemoryAxis::Original
            },
        }
    }

    pub fn apply(self, m: &mut Module) {
        apply_memory_and_tile(m, self.point(FusionMode::None));
    }
}

/// Solo temporales locales escritos de principio a fin y congelados. La
/// referencia congelada solo se puede leer por índice en un par_for. Así
/// ni una subvista ni una llamada pueden prolongar el intervalo calculado.
/// Cada préstamo termina en su propio receptor, sin cadenas de alias.
fn slots(m: &Module, f: &osir_core::FnDecl) -> std::collections::BTreeMap<String, String> {
    use osir_core::{Expr, NodeKind, facts::count_var_uses};
    let nodes = &m.region(f.body).nodes;
    let mut result = std::collections::BTreeMap::new();
    if nodes
        .iter()
        .filter(|&&id| matches!(m.node(id).kind, NodeKind::RegionAlloc { .. }))
        .take(2)
        .count()
        < 2
    {
        return result;
    }
    let uses = count_var_uses(m, f.body);
    let mut free = Vec::new();
    for (i, win) in nodes.windows(3).enumerate() {
        let (alloc, producer, freeze) = (m.node(win[0]), m.node(win[1]), m.node(win[2]));
        let NodeKind::RegionAlloc { len, elem_ty, .. } = &alloc.kind else {
            continue;
        };
        let [tmp, init] = alloc.bindings.as_slice() else {
            continue;
        };
        let NodeKind::ParFor {
            out_slice: Expr::Var(y),
            out_state: Expr::Var(start),
            ..
        } = &producer.kind
        else {
            continue;
        };
        let NodeKind::RegionFreeze {
            slice: Expr::Var(z),
            state: Expr::Var(end),
            ..
        } = &freeze.kind
        else {
            continue;
        };
        let [frozen, _] = freeze.bindings.as_slice() else {
            continue;
        };
        if tmp != y
            || tmp != z
            || init != start
            || producer.bindings.first() != Some(end)
            || uses.get(tmp) != Some(&2)
        {
            continue;
        }
        let mut last = i + 2;
        let mut reads = 0;
        for (j, &id) in nodes.iter().enumerate().skip(i + 3) {
            if let NodeKind::ParFor { body, .. } = m.node(id).kind {
                let (n, _, _) = super::par_for_fusion::analyze_slice_uses(m, body, frozen);
                if n != 0 {
                    last = j;
                    reads += n;
                }
            }
        }
        if reads == 0 || uses.get(frozen) != Some(&reads) {
            continue;
        }
        if let Some(j) = free
            .iter()
            .position(|&(until, n, ty, _)| until < i && n == len && ty == elem_ty)
        {
            let (_, _, _, src) = free.swap_remove(j);
            result.insert(tmp.clone(), src);
        } else {
            free.push((last, len, elem_ty, tmp.clone()));
        }
    }
    result
}

fn eligible(m: &Module, f: &osir_core::FnDecl) -> (bool, bool) {
    use osir_core::NodeKind;
    if m.schedules.contains_key(&f.name) || m.memoized.contains_key(&f.name) {
        return (false, false);
    }
    let mut allocations = 0;
    let mut tensor = false;
    for &id in &m.region(f.body).nodes {
        match m.node(id).kind {
            NodeKind::RegionAlloc { .. } => allocations += 1,
            NodeKind::ParFor { body, .. } => tensor |= m.tensor_loops.contains_key(&body),
            _ => {}
        }
    }
    (allocations >= 2 && !slots(m, f).is_empty(), tensor)
}

/// Genera y deduplica las candidatas del espacio conjunto para `module`.
pub fn enumerate_candidates(base: &Module) -> Vec<GraphSpaceCandidate> {
    let resources = Resources::candidates(base);
    let points = [
        FusionMode::None,
        FusionMode::Exact1to1,
        FusionMode::safe_rematerialize(),
        FusionMode::default(),
    ]
    .into_iter()
    .flat_map(|f| resources.iter().map(move |r| r.point(f)));
    let mut out = Vec::new();
    let mut seen_ir: Vec<String> = Vec::new();
    for point in points {
        let mut m = base.clone();
        let fusion_report = fuse_module(&mut m, point.fusion);
        let stats = optimize_module_with(
            &mut m,
            OptOptions {
                par_for_fusion: FusionMode::None, // ya aplicada arriba con informe propio
            },
        );
        apply_memory_and_tile(&mut m, point);
        let key = format!("{}\n{:?}", osir_core::print_module(&m), m.schedules);
        if seen_ir.contains(&key) {
            continue;
        }
        seen_ir.push(key);
        out.push(GraphSpaceCandidate {
            point,
            module: m,
            stats,
            fusion_report,
        });
    }
    out
}

fn apply_memory_and_tile(m: &mut Module, point: GraphSpacePoint) {
    if point.memory == MemoryAxis::Original && point.tile == TileAxis::Default {
        return;
    }
    for f in &m.functions {
        let (buffers, tile) = eligible(m, f);
        let mut s = Schedule::default();
        if buffers && point.memory != MemoryAxis::Original {
            s.buffer_sources = slots(m, f);
            match point.memory {
                MemoryAxis::Original => {}
                MemoryAxis::ReuseBuffers => {
                    s.reuse_buffers = true;
                    s.inferred_temporaries = true;
                }
                MemoryAxis::ReuseInplace => {
                    s.reuse_buffers = true;
                    s.reuse_inplace = true;
                    s.inferred_temporaries = true;
                }
                MemoryAxis::Workspace(limit) => {
                    s.reuse_buffers = true;
                    s.workspace = true;
                    s.scratch_limit = Some(limit);
                    s.inferred_temporaries = true;
                }
            }
        }
        if tile && let TileAxis::Block(b) = point.tile {
            s.block = b;
        }
        if s != Schedule::default() {
            m.schedules.insert(f.name.clone(), s);
        }
    }
}
