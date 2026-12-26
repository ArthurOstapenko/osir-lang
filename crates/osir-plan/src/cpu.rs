//! CPU row kernels eligible for calibration. No source symbol names are assumed.
use osir_core::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub struct CpuSchedule {
    pub affinity: CpuAffinity,
    pub threads: u32,
    /// 0 keeps the existing work-based heuristic.
    pub parts_per_thread: u32,
    /// 0 delegates to LLVM, 1 disables loop vectorization, 4/8 request SIMD.
    pub width: u32,
    /// Number of independent loop iterations requested from LLVM (0: automatic).
    pub interleave: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct CpuVariant {
    pub dim: u32,
    pub rows: u32,
    pub schedule: CpuSchedule,
}

/// Minimum work per partition shared with the generic LLVM lowering.
pub const PAR_MIN_PART_WORK: u64 = 8192;

/// `hint.likely(%c, p)` con `SPEC_MIN_P <= p <= 1 - SPEC_MIN_P`: el backend CPU genera sin
/// saltos un `gamma` sobre `%c` con ramas pequeñas y puras (calcula las dos y elige con
/// `select`). Con p = 0,1 el salto aún gana (0,93×); con p = 0,25, sin saltos va 1,65× más
/// rápido y con p = 0,5, 2,9× (docs/07 §5.25).
pub const SPEC_MIN_P: f64 = 0.15;

impl CpuSchedule {
    pub fn fits_work(self, dim: u32, rows: u32) -> bool {
        let cost = u64::from(dim) + 3 * u64::from(dim % 4);
        let parts = self.threads.saturating_mul(self.parts_per_thread).min(64);
        parts == 0 || u64::from(rows / parts) * cost >= PAR_MIN_PART_WORK
    }
}

impl super::FunctionPlan {
    /// Resolve author choices before adding any calibrated shapes.
    pub fn add_profile(&mut self, variants: Vec<CpuVariant>) {
        for v in variants {
            if !self.is_author_variant(v.dim, v.rows) {
                self.cpu_variants.push(v);
            }
        }
    }

    pub(super) fn set_rules(&mut self, hints: &[Hint]) {
        for h in hints {
            let Hint::Strategy { rule, .. } = h else {
                continue;
            };
            self.cpu_rules.push(*rule);
            if self.cpu_threads <= 1 || rule.strategy == CpuStrategy::Default {
                continue;
            }
            let serial = rule.strategy == CpuStrategy::Serial;
            self.cpu_variants.push(CpuVariant {
                dim: rule.dim,
                rows: rule.rows,
                schedule: CpuSchedule {
                    affinity: self.affinity,
                    threads: if serial { 1 } else { self.cpu_threads },
                    parts_per_thread: if serial { 0 } else { 1 },
                    width: 0,
                    interleave: 0,
                },
            });
        }
    }
}
