//! Álgebra unificada de layouts y teselas `(forma, paso, swizzle)` con jerarquía
//! `Global → Shared → Register` y verificación formal [`civic`].
//!
//! Unifica la representación geométrica y de reparto de los cuatro generadores de
//! teselas de `osir-llvm`:
//! - CPU GEMM ([`crate::generic::auto_gemm`]): `MR × NR`, SME `SR × NR`, paneles
//!   `[N/NR, K/W, NR, W]`.
//! - GPU por filas/warps ([`crate::metal::tesela`]): bandas `Reparto`, teselas
//!   `R × T`, subgrupos `hUxS`.
//! - Metal matrices 8×8 ([`crate::metal::tesela::matrices`]): `Cadenas` y `Matrices`
//!   con staging `threadgroup` 8×8 y reducción determinista en 8 cadenas.
//! - CUDA Tensor Cores ([`crate::metal::coop`] y [`crate::metal::coop::filas`]):
//!   fragmentos `m16n8`, `cp.async` SMEM y lecturas compartidas `Comun`.

pub(crate) mod civic;

/// Permutación XOR de bits en desplazamientos de memoria compartida (estilo CuTe
/// `Swizzle<B, M, S>`): `offset ^ (((offset >> (base + shift)) & ((1 << bits) - 1)) << base)`.
///
/// Es una involución biyectiva sobre cualquier dominio alineado a `1 << (base + shift + bits)`:
/// `s.apply(s.apply(x)) == x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Swizzle {
    pub bits: u32,
    pub base: u32,
    pub shift: u32,
}

impl Swizzle {
    pub const IDENTITY: Self = Self { bits: 0, base: 0, shift: 0 };

    pub const fn new(bits: u32, base: u32, shift: u32) -> Self {
        Self { bits, base, shift }
    }

    pub const fn is_identity(self) -> bool {
        self.bits == 0 || self.shift == 0
    }

    /// Es biyectivo cuando los dos rangos de bits no se solapan (`shift >= bits`) y
    /// caben en 64 bits.
    pub const fn is_valid(self) -> bool {
        if self.bits == 0 {
            return true;
        }
        self.shift >= self.bits && self.base + self.shift + self.bits <= 64
    }

    #[inline]
    pub const fn apply(self, offset: u64) -> u64 {
        if self.bits == 0 || self.shift == 0 {
            return offset;
        }
        let mask = ((1u64 << self.bits) - 1) << (self.base + self.shift);
        offset ^ ((offset & mask) >> self.shift)
    }

    /// Inversa exacta (el swizzle es autoinverso).
    #[inline]
    pub const fn inverse(self, offset: u64) -> u64 {
        self.apply(offset)
    }
}

/// Layout algebraico `(shape, stride, swizzle)` sobre coordenadas enteras
/// `0 <= c_i < shape[i]`, con evaluación `swizzle.apply(base + Σ c_i * stride[i])`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    pub shape: Vec<u64>,
    pub stride: Vec<u64>,
    pub swizzle: Swizzle,
    pub offset: u64,
}

impl Layout {
    pub fn new(shape: Vec<u64>, stride: Vec<u64>) -> Option<Self> {
        if shape.len() != stride.len() {
            return None;
        }
        Some(Self { shape, stride, swizzle: Swizzle::IDENTITY, offset: 0 })
    }

    pub fn with_swizzle(mut self, swizzle: Swizzle) -> Option<Self> {
        swizzle.is_valid().then(|| {
            self.swizzle = swizzle;
            self
        })
    }

    pub fn with_offset(mut self, offset: u64) -> Self {
        self.offset = offset;
        self
    }

    /// Layout contiguo por filas (último modo con paso 1): `C[m, n] = m*N + n`.
    pub fn row_major(shape: &[u64]) -> Self {
        let mut stride = vec![1u64; shape.len()];
        let mut acc = 1u64;
        for i in (0..shape.len()).rev() {
            stride[i] = acc;
            acc = acc.saturating_mul(shape[i]);
        }
        Self { shape: shape.to_vec(), stride, swizzle: Swizzle::IDENTITY, offset: 0 }
    }

    /// Layout contiguo por columnas (primer modo con paso 1, estilo CuTe): `C[m, n] = m + n*M`.
    pub fn col_major(shape: &[u64]) -> Self {
        let mut stride = vec![1u64; shape.len()];
        let mut acc = 1u64;
        for i in 0..shape.len() {
            stride[i] = acc;
            acc = acc.saturating_mul(shape[i]);
        }
        Self { shape: shape.to_vec(), stride, swizzle: Swizzle::IDENTITY, offset: 0 }
    }

    /// Panel empaquetado `[N/panel, K/wide, panel, wide]` (usado por `auto_gemm` en CPU
    /// y paneles de pesos en GPU).
    pub fn tiled_panel(panels: u64, k_groups: u64, panel: u64, wide: u64) -> Self {
        Self::row_major(&[panels, k_groups, panel, wide])
    }

    /// Bloques contiguos de `8 × 8` en memoria compartida (usado por `metal/tesela/matrices.rs`).
    pub fn shared_blocks_8x8(k_blocks: u64, row_blocks: u64, transposed: bool) -> Self {
        if transposed {
            // `[k_block, row_block, col_in_8, row_in_8]` -> `64 * (kb * rb_n + rb) + k8 * 8 + r8`
            Self::row_major(&[k_blocks, row_blocks, 8, 8])
        } else {
            // `[k_block, row_block, row_in_8, col_in_8]` -> `64 * (kb * rb_n + rb) + r8 * 8 + k8`
            Self::row_major(&[k_blocks, row_blocks, 8, 8])
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Número de coordenadas del dominio (`Π shape[i]`).
    pub fn size(&self) -> u64 {
        self.shape.iter().try_fold(1u64, |acc, &s| acc.checked_mul(s)).unwrap_or(u64::MAX)
    }

    /// Tamaño del codominio `1 + max_coord eval_linear(c)` (0 si dominio vacío).
    pub fn cosize(&self) -> u64 {
        if self.size() == 0 {
            return 0;
        }
        if self.swizzle.is_identity() {
            let max_off: u64 = self
                .shape
                .iter()
                .zip(&self.stride)
                .map(|(&s, &d)| s.saturating_sub(1).saturating_mul(d))
                .sum();
            return self.offset.saturating_add(max_off).saturating_add(1);
        }
        // Con swizzle el máximo puede variar dentro de la potencia de dos que cubre el bloque.
        let mut max_v = 0u64;
        for idx in 0..self.size() {
            max_v = max_v.max(self.eval_linear(idx));
        }
        max_v.saturating_add(1)
    }

    /// Descompone un índice lineal `idx` en coordenadas colexicográficas (modo 0 varía más rápido).
    pub fn idx2crd(&self, mut idx: u64) -> Vec<u64> {
        let mut crd = Vec::with_capacity(self.shape.len());
        for &s in &self.shape {
            if s <= 1 {
                crd.push(0);
            } else {
                crd.push(idx % s);
                idx /= s;
            }
        }
        crd
    }

    /// Evalúa una coordenada multidimensional.
    pub fn eval(&self, coord: &[u64]) -> Option<u64> {
        if coord.len() != self.shape.len() {
            return None;
        }
        let mut acc = self.offset;
        for ((&c, &s), &d) in coord.iter().zip(&self.shape).zip(&self.stride) {
            if c >= s {
                return None;
            }
            acc = acc.checked_add(c.checked_mul(d)?)?;
        }
        Some(self.swizzle.apply(acc))
    }

    /// Evalúa un índice lineal `0 <= idx < self.size()` en orden colexicográfico.
    pub fn eval_linear(&self, idx: u64) -> u64 {
        let mut rem = idx;
        let mut acc = self.offset;
        for (&s, &d) in self.shape.iter().zip(&self.stride) {
            let c = if s <= 1 { 0 } else {
                let c = rem % s;
                rem /= s;
                c
            };
            acc = acc.wrapping_add(c.wrapping_mul(d));
        }
        self.swizzle.apply(acc)
    }

    /// Fusiona modos adyacentes contiguos: `(s0, d0), (s1, s0 * d0) -> (s0 * s1, d0)`
    /// y descarta modos triviales de tamaño 1 (salvo dejar al menos uno).
    pub fn coalesce(&self) -> Self {
        let mut out_s: Vec<u64> = Vec::new();
        let mut out_d: Vec<u64> = Vec::new();
        for (&s, &d) in self.shape.iter().zip(&self.stride) {
            if s == 0 {
                return Self { shape: vec![0], stride: vec![0], swizzle: self.swizzle, offset: self.offset };
            }
            if s == 1 {
                continue;
            }
            if let (Some(ps), Some(pd)) = (out_s.last_mut(), out_d.last_mut()) {
                if *pd == 0 && d == 0 {
                    *ps = ps.saturating_mul(s);
                    continue;
                }
                if ps.checked_mul(*pd) == Some(d) {
                    *ps = ps.saturating_mul(s);
                    continue;
                }
            }
            out_s.push(s);
            out_d.push(d);
        }
        if out_s.is_empty() {
            out_s.push(1);
            out_d.push(0);
        }
        Self { shape: out_s, stride: out_d, swizzle: self.swizzle, offset: self.offset }
    }

    /// Complemento `A*` respecto a un codominio `cosize` (estilo CuTe `complement(A, cosize)`):
    /// ordena los modos no-broadcast de `A` por paso ascendente y rellena los huecos entre
    /// `s_i * d_i` y `d_{i+1}`, terminando hasta `cosize`.
    pub fn complement(&self, cosize: u64) -> Option<Self> {
        if !self.swizzle.is_identity() || self.offset != 0 {
            return None;
        }
        let mut modes: Vec<(u64, u64)> = self
            .shape
            .iter()
            .copied()
            .zip(self.stride.iter().copied())
            .filter(|&(s, d)| s > 1 && d > 0)
            .collect();
        modes.sort_by_key(|&(_, d)| d);
        let mut shape = Vec::new();
        let mut stride = Vec::new();
        let mut current = 1u64;
        for (s, d) in modes {
            if d < current || !d.is_multiple_of(current) {
                return None;
            }
            let gap = d / current;
            if gap > 1 {
                shape.push(gap);
                stride.push(current);
            }
            current = s.checked_mul(d)?;
        }
        if cosize > current {
            let tail = cosize.div_ceil(current);
            shape.push(tail);
            stride.push(current);
        }
        if shape.is_empty() {
            shape.push(1);
            stride.push(current);
        }
        Some(Self { shape, stride, swizzle: Swizzle::IDENTITY, offset: 0 }.coalesce())
    }

    /// Composición `A ∘ B`: `(A ∘ B)(x) = A(B(x))` para `B` sin swizzle (conserva el swizzle de `A`).
    pub fn compose(&self, b: &Self) -> Option<Self> {
        if !b.swizzle.is_identity() {
            return None;
        }
        let a = self.coalesce();
        let mut out_s = Vec::new();
        let mut out_d = Vec::new();
        let mut base_off = a.offset;
        if b.offset > 0 {
            if b.offset >= a.size() {
                return None;
            }
            // Evaluar el desplazamiento sin swizzle para conservar linealidad antes del swizzle de A.
            let a_lin = Self { swizzle: Swizzle::IDENTITY, offset: 0, ..a.clone() };
            base_off = base_off.checked_add(a_lin.eval_linear(b.offset))?;
        }
        for (&bs, &bd) in b.shape.iter().zip(&b.stride) {
            if bs == 0 {
                return Some(Self { shape: vec![0], stride: vec![0], swizzle: a.swizzle, offset: base_off });
            }
            if bs == 1 || bd == 0 {
                out_s.push(bs);
                out_d.push(0);
                continue;
            }
            let mut rem_s = bs;
            let mut rem_d = bd;
            for (&as_, &ad) in a.shape.iter().zip(&a.stride) {
                if rem_s == 1 {
                    break;
                }
                if rem_d >= as_ {
                    if !rem_d.is_multiple_of(as_) {
                        return None;
                    }
                    rem_d /= as_;
                    continue;
                }
                if !as_.is_multiple_of(rem_d) {
                    return None;
                }
                let avail = as_ / rem_d;
                let take = avail.min(rem_s);
                if rem_s > avail && !rem_s.is_multiple_of(avail) {
                    return None;
                }
                out_s.push(take);
                out_d.push(rem_d.checked_mul(ad)?);
                rem_s /= take;
                rem_d = 1;
            }
            if rem_s != 1 {
                // El último modo de A se extiende más allá (broadcast/extrapolación legal si es el último).
                let last_ad = a.stride.last().copied().unwrap_or(1);
                let last_as = a.shape.last().copied().unwrap_or(1);
                out_s.push(rem_s);
                out_d.push(rem_d.checked_mul(last_as)?.checked_mul(last_ad)?);
            }
        }
        Some(Self { shape: out_s, stride: out_d, swizzle: a.swizzle, offset: base_off }.coalesce())
    }

    /// División lógica `A ⊘ T = (A ∘ T, A ∘ T*)`: devuelve `(tesela_interna, rejilla_externa)`.
    pub fn logical_divide(&self, tile: &Self) -> Option<(Self, Self)> {
        let comp = tile.complement(self.size())?;
        let inner = self.compose(tile)?;
        let outer = self.compose(&comp)?;
        Some((inner, outer))
    }

    /// Producto lógico `A ⊗ B = (A, A* ∘ B)`: replica la tesela `A` sobre la rejilla `B`.
    pub fn logical_product(&self, b: &Self) -> Option<Self> {
        if !self.swizzle.is_identity() || !b.swizzle.is_identity() || self.offset != 0 || b.offset != 0 {
            return None;
        }
        let target = self.size().checked_mul(b.cosize())?;
        let comp = self.complement(target)?;
        let outer = comp.compose(b)?;
        let mut shape = self.shape.clone();
        let mut stride = self.stride.clone();
        shape.extend(outer.shape);
        stride.extend(outer.stride);
        Some(Self { shape, stride, swizzle: Swizzle::IDENTITY, offset: 0 })
    }

    /// Partición local por hilo/warp: dado un layout 2D `[M, N]` y una tesela `(tm, tn)`,
    /// devuelve el layout de la tesela `(tile_m, tile_n)` con su desplazamiento exacto.
    pub fn local_tile_2d(&self, tile_m: u64, tile_n: u64, coord_m: u64, coord_n: u64) -> Option<Self> {
        if self.rank() != 2 || tile_m == 0 || tile_n == 0 {
            return None;
        }
        let m0 = coord_m.checked_mul(tile_m)?;
        let n0 = coord_n.checked_mul(tile_n)?;
        if m0 >= self.shape[0] || n0 >= self.shape[1] {
            return None;
        }
        let rem_m = (self.shape[0] - m0).min(tile_m);
        let rem_n = (self.shape[1] - n0).min(tile_n);
        let base_off = self.offset.checked_add(m0.checked_mul(self.stride[0])?)?.checked_add(n0.checked_mul(self.stride[1])?)?;
        Some(Self {
            shape: vec![rem_m, rem_n],
            stride: self.stride.clone(),
            swizzle: self.swizzle,
            offset: base_off,
        })
    }

    /// Comprueba inyectividad exacta por enumeración (acotada a layouts de tesela/staging).
    pub fn is_injective(&self) -> bool {
        let n = self.size();
        if n > (1 << 20) {
            return false;
        }
        let mut seen = std::collections::HashSet::with_capacity(n as usize);
        (0..n).all(|i| seen.insert(self.eval_linear(i)))
    }

    /// Comprueba biyectividad exacta sobre `[0, codomain)`.
    pub fn is_bijective(&self, codomain: u64) -> bool {
        let n = self.size();
        if n != codomain || n > (1 << 20) {
            return false;
        }
        let mut hit = vec![false; codomain as usize];
        for i in 0..n {
            let v = self.eval_linear(i);
            if v >= codomain || hit[v as usize] {
                return false;
            }
            hit[v as usize] = true;
        }
        true
    }

    /// Analiza conflictos de bancos de memoria compartida para un warp de `warp_size` hilos
    /// leyendo elementos de `elem_bytes` en `banks` bancos de `bank_width` bytes (en GPU típica:
    /// `warp_size = 32`, `banks = 32`, `bank_width = 4`). Devuelve el máximo número de vías en
    /// conflicto por acceso de un warp (`1` = sin conflictos).
    pub fn bank_conflicts(&self, elem_bytes: u64, warp_size: u64, banks: u64, bank_width: u64) -> u64 {
        if self.size() == 0 || warp_size == 0 || banks == 0 || bank_width == 0 {
            return 0;
        }
        let lanes = warp_size.min(self.size());
        let mut by_bank: std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> = std::collections::BTreeMap::new();
        for lane in 0..lanes {
            let byte_off = self.eval_linear(lane).saturating_mul(elem_bytes);
            let word = byte_off / bank_width;
            let bank = word % banks;
            by_bank.entry(bank).or_default().insert(word);
        }
        by_bank.values().map(|words| words.len() as u64).max().unwrap_or(1)
    }
}

/// Nivel de la jerarquía de memoria donde reside una tesela o fragmento.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemorySpace {
    Global,
    Shared { capacity_bytes: usize, banks: u32, bank_width: u32 },
    Register { warp_lanes: u32, regs_per_thread: u32 },
}

/// Contrato numérico de la reducción sobre el eje K de una tesela.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionOrder {
    /// Suma estricta en orden de `k = 0..K` (obligatoria para `f32<ieee754>`).
    InOrder,
    /// Árbol fijo de `chains` cadenas independientes de la forma del lote (invariante al lote).
    FixedTree { chains: u32, chunk: u32 },
    /// Suma asociativa/conmutativa permitida (`i32<wrap>`, `reassoc`, `approx`).
    Associative,
}

/// Descriptor unificado de la jerarquía `Global → Shared → Register` de una tesela.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileHierarchy {
    pub name: &'static str,
    /// Forma lógica de salida `[tile_m, tile_n]` de una unidad (bloque o microkernel).
    pub output_tile: [u64; 2],
    /// Forma del bloque de hilos/warps `[warps_m, warps_n]`, `[1, 1]` en CPU.
    pub warp_grid: [u32; 2],
    /// Layout del operando A (o pesos) en global y, si aplica, en memoria compartida.
    pub global_a: Layout,
    pub shared_a: Option<Layout>,
    /// Layout del operando B (o entrada) en global y, si aplica, en memoria compartida.
    pub global_b: Layout,
    pub shared_b: Option<Layout>,
    /// Bytes totales de memoria compartida consumidos por la jerarquía.
    pub shared_bytes: usize,
    /// Capacidad máxima del destino en memoria compartida (`0` si no usa compartida).
    pub shared_limit: usize,
    /// Contrato de orden de reducción.
    pub reduction: ReductionOrder,
}

impl TileHierarchy {
    pub fn fits_shared(&self) -> bool {
        self.shared_limit == 0 || self.shared_bytes <= self.shared_limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_is_exact_involution_and_eliminates_bank_conflicts() {
        // Matriz 8×8 de f32 leída por columna: stride = 8 palabras -> 2-way conflict en 32 bancos
        // (0 y 32 caen al banco 0, etc.), y con stride 32 -> 8-way conflict.
        let col = Layout::new(vec![8, 4], vec![8, 1]).unwrap();
        assert_eq!(col.bank_conflicts(4, 32, 32, 4), 2);
        // Swizzle<3, 0, 3>: mezcla los bits [3..6) sobre [0..3) eliminando conflictos.
        let sw = Swizzle::new(3, 0, 3);
        assert!(sw.is_valid());
        for x in 0..64u64 {
            assert_eq!(sw.inverse(sw.apply(x)), x);
        }
        let swizzled = col.clone().with_swizzle(sw).unwrap();
        assert_eq!(swizzled.bank_conflicts(4, 32, 32, 4), 1);

        // Matriz 8×32 leída por columna (4 columnas en bits [0..2), 8 filas en bits [5..8)):
        // sin swizzle -> 8-way bank conflict; con Swizzle<B=3, M=2, S=3> -> bits [5..8) pasan a [2..5) -> 1-way.
        let col32 = Layout::new(vec![8, 4], vec![32, 1]).unwrap();
        assert_eq!(col32.bank_conflicts(4, 32, 32, 4), 8);
        let sw_m2 = Swizzle::new(3, 2, 3);
        assert!(sw_m2.is_valid());
        assert_eq!(col32.with_swizzle(sw_m2).unwrap().bank_conflicts(4, 32, 32, 4), 1);
    }

    #[test]
    fn cute_algebra_compose_complement_divide_product() {
        // Matriz 16×8 en column-major: (16, 8) : (1, 16)
        let a = Layout::col_major(&[16, 8]);
        assert_eq!(a.size(), 128);
        assert_eq!(a.cosize(), 128);
        assert!(a.is_bijective(128));

        // Coalesce colapsa modos contiguos en (128):(1).
        let c = a.coalesce();
        assert_eq!(c.shape, vec![128]);
        assert_eq!(c.stride, vec![1]);

        // División lógica por tesela 4×1 (stride 1): inner = (4):(1), outer = (32):(4).
        let tile = Layout::new(vec![4], vec![1]).unwrap();
        let (inner, outer) = a.logical_divide(&tile).unwrap();
        assert_eq!(inner.size(), 4);
        assert_eq!(outer.size(), 32);
        for ot in 0..outer.size() {
            for it in 0..inner.size() {
                let got = inner.eval_linear(it) + outer.eval_linear(ot);
                let want = a.eval_linear(ot * 4 + it);
                assert_eq!(got, want);
            }
        }

        // Producto lógico: tesela (4, 2):(1, 4) replicada sobre (2, 2):(1, 2) -> biyectivo en 32.
        let base = Layout::col_major(&[4, 2]);
        let grid = Layout::col_major(&[2, 2]);
        let prod = base.logical_product(&grid).unwrap();
        assert_eq!(prod.size(), 32);
        assert!(prod.is_bijective(32));

        // Composición exacta: verificar identidad puntual (A ∘ B)(i) == A(B(i)).
        let m = Layout::new(vec![4, 8], vec![1, 4]).unwrap();
        let b = Layout::new(vec![2, 4], vec![2, 8]).unwrap();
        let ab = m.compose(&b).unwrap();
        for i in 0..b.size() {
            assert_eq!(ab.eval_linear(i), m.eval_linear(b.eval_linear(i)));
        }
    }

    #[test]
    fn tiled_panel_layout_is_bijective_over_matrix() {
        // Panel CPU [N/16, K/4, 16, 4] (i8 SME) con N=32, K=16 -> 2 × 4 × 16 × 4 = 512.
        let p = Layout::tiled_panel(2, 4, 16, 4);
        assert_eq!(p.size(), 512);
        assert!(p.is_bijective(512));
        // Coordenada (panel=1, kg=2, lane=5, w=3) -> 1*(4*16*4) + 2*(16*4) + 5*4 + 3 = 256 + 128 + 20 + 3 = 407
        assert_eq!(p.eval(&[1, 2, 5, 3]), Some(407));
    }
}
