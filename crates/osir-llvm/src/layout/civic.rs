//! Verificador formal **CIVIC** unificado para los cuatro generadores de teselas
//! (`auto_gemm`, `tesela`, `tesela/matrices`, `coop` y `coop/filas`).
//!
//! Comprueba antes de emitir código:
//! 1. **Cobertura y unicidad de escritura** ([`verify_write_coverage`]): cada celda del
//!    rectángulo `[0..t) × [0..r)` se escribe exactamente una vez (sin carreras ni huecos),
//!    invariante bajo recorte rectangular en bordes/colas.
//! 2. **Partición por bandas entre warps y subgrupos** ([`BandPartition::verify`]).
//! 3. **Equivalencia de lecturas y staging `Global → Shared → Register`**
//!    ([`verify_read_staging`], [`verify_metal_matrix_tile`], [`verify_cpu_gemm_tile`],
//!    [`verify_coop_tile`], [`verify_filas_tile`]): cada hilo/warp lee exactamente la misma
//!    coordenada fuente que el bucle de referencia, sin aliasing ni desbordamientos en SMEM.
//! 4. **Equivalencia del orden de reducción** ([`verify_reduction_contract`]): el orden de
//!    suma de la tesela respeta el contrato numérico del IR (`ieee754` vs árbol fijo vs asociativo).

use super::{Layout, ReductionOrder, TileHierarchy};

/// Desplazamiento afín `(dt, peso)` respecto al origen `(t0, o0)` de una tesela.
/// El destino en salida es `(t0 + dt) * n + (o0 + peso)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TileCell {
    pub dt: usize,
    pub peso: usize,
}

impl TileCell {
    pub const fn new(dt: usize, peso: usize) -> Self {
        Self { dt, peso }
    }

    /// Emite la escritura CUDA/Metal con guardas rectangulares de borde, preservando la
    /// biyección para cualquier cola `osir_tb - osir_t0` y `osir_ob - osir_o0`.
    pub fn write_stmt(self, valor: &str) -> String {
        let Self { dt, peso } = self;
        let mut guardas = Vec::new();
        if dt > 0 {
            guardas.push(format!("{dt}ul <= osir_tb - osir_t0"));
        }
        if peso > 0 {
            guardas.push(format!("{peso}ul < osir_ob - osir_o0"));
        }
        let orden = format!("out_buf[(uint)((osir_t0 + {dt}ul) * osir_n + osir_o0 + {peso}ul - osir_lo)] = {valor};");
        if guardas.is_empty() { orden } else { format!("if ({}) {{ {orden} }}", guardas.join(" && ")) }
    }
}

/// Comprueba que `cells` forma una biyección exacta sobre el rectángulo `[0..t) × [0..r)`:
/// sin elementos fuera de rango, sin escritores duplicados y sin celdas sin cubrir.
///
/// Funciona para cualquier tamaño `r × t` (sin límite de 32×32). Al cortar ambos conjuntos
/// con las mismas desigualdades de borde `dt < rem_t && peso < rem_r`, la biyección se
/// conserva automáticamente en todas las colas.
pub fn verify_write_coverage(r: u32, t: u32, cells: impl Iterator<Item = TileCell>) -> bool {
    if r == 0 || t == 0 {
        return false;
    }
    let (r_us, t_us) = (r as usize, t as usize);
    let Some(total) = r_us.checked_mul(t_us) else {
        return false;
    };
    let mut seen = vec![false; total];
    let mut count = 0usize;
    for TileCell { dt, peso } in cells {
        if dt >= t_us || peso >= r_us {
            return false;
        }
        let idx = dt * r_us + peso;
        if seen[idx] {
            return false;
        }
        seen[idx] = true;
        count += 1;
    }
    count == total
}

/// Partición verificada de una banda de filas en bloques de `ancho` columnas (warps y
/// subgrupos de 32 carriles). Reemplaza y generaliza `metal::tesela::Reparto`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BandPartition {
    pub ancho: u32,
    /// `(altura_maxima, teselas_por_bloque)` para cada versión de la banda.
    pub bandas: Vec<(u32, u32)>,
}

impl BandPartition {
    pub fn verify(una: u32, formas: &[(u32, u32)], hilos: Option<u32>) -> Option<Self> {
        let ancho = formas.iter().map(|f| f.0).max()?;
        let valido = |x: u32| (1..=32).contains(&x);
        if !valido(una) || !valido(ancho) {
            return None;
        }
        if hilos.is_some_and(|s| !valido(s) || !32u32.is_multiple_of(s) || una != 32 / s || formas.iter().any(|f| f.0 != una)) {
            return None;
        }
        let mut bandas = Vec::new();
        let mut previa = 0;
        for &(r, t) in formas {
            if !valido(r) || !valido(t) || t <= previa || !ancho.is_multiple_of(r) {
                return None;
            }
            let piezas = ancho / r;
            let columnas = (0..piezas).flat_map(|jo| (0..r).map(move |i| TileCell::new(0, (jo * r + i) as usize)));
            if !verify_write_coverage(ancho, 1, columnas) {
                return None;
            }
            bandas.push((t, piezas));
            previa = t;
        }
        for &(paso, _) in &bandas {
            for quedan in 1..=paso {
                let &(alto, piezas) = bandas.iter().find(|&&(t, _)| t >= quedan)?;
                let &(r, _) = formas.iter().find(|&&(_, t)| t >= quedan)?;
                if alto > paso || piezas * r != ancho {
                    return None;
                }
            }
        }
        Some(Self { ancho, bandas })
    }
}

/// Verifica equivalencia de lecturas a través de memoria compartida (`Global → Shared → Register`):
/// - Cada par `(smem_slot, global_coord)` escrito en la etapa de carga escribe en un slot válido
///   y nunca dos escritores depositan coordenadas globales distintas en el mismo slot.
/// - Cada par `(smem_slot, expected_global_coord)` consumido por la etapa de cálculo lee un slot
///   previamente escrito con exactamente la misma coordenada global.
pub fn verify_read_staging(
    smem_elems: usize,
    writes: impl Iterator<Item = (usize, (usize, usize))>,
    reads: impl Iterator<Item = (usize, (usize, usize))>,
) -> bool {
    let mut mem: Vec<Option<(usize, usize)>> = vec![None; smem_elems];
    for (slot, coord) in writes {
        if slot >= smem_elems {
            return false;
        }
        if let Some(prev) = mem[slot]
            && prev != coord
        {
            return false;
        }
        mem[slot] = Some(coord);
    }
    for (slot, expected) in reads {
        if slot >= smem_elems || mem[slot] != Some(expected) {
            return false;
        }
    }
    true
}

/// Comprueba que el orden de reducción de una tesela respeta el contrato numérico del IR.
pub fn verify_reduction_contract(requires_ieee_order: bool, order: ReductionOrder) -> bool {
    if requires_ieee_order {
        matches!(order, ReductionOrder::InOrder)
    } else {
        true
    }
}

/// Construye y verifica la jerarquía CIVIC completa de una forma de Metal (`Cadenas` o
/// `Matrices` 8×8 de [`crate::metal::tesela::matrices`]):
/// 1. Biyección de escritura de los hilos/subgrupos sobre la tesela de salida.
/// 2. En `Matrices`: equivalencia exacta de lecturas `Global → threadgroup 8×8 → simdgroup_load`
///    para `osir_w` (pesos) y `osir_x` (entrada), y capacidad dentro del límite de 32 KiB.
/// 3. Invariancia de la permutación de las 8 cadenas y del árbol de suma binario fijo.
pub fn verify_metal_matrix_tile(
    pesos: u32,
    entrada: u32,
    ancho: u32,
    alto: u32,
    tramos: u32,
    es_matrices: bool,
) -> Option<TileHierarchy> {
    const CADENAS: u32 = 8;
    const TRAMO: u32 = 32;
    if pesos == 0 || entrada == 0 || ancho == 0 || alto == 0 || tramos == 0 {
        return None;
    }
    // 1. Verificar que el orden de las 8 cadenas + reducción binaria produce siempre
    //    el árbol fijo `(((c0+c4)+(c2+c6))+((c1+c5)+(c3+c7)))` (invariante al lote).
    let mut stack: [Option<u32>; 3] = [None; 3];
    let mut fin = None;
    for c in 0..CADENAS {
        let q = ((c & 1) << 2) | (c & 2) | (c >> 2);
        let mut acc = 1u32 << q;
        let mut d = 0usize;
        while d < 3 && ((c >> d) & 1) != 0 {
            acc |= stack[d].take()?;
            d += 1;
        }
        if d < 3 {
            stack[d] = Some(acc);
        } else {
            fin = Some(acc);
        }
    }
    if fin != Some(0xff) {
        return None;
    }

    if !es_matrices {
        // `Cadenas`: un grupo SIMD (32 hilos) = 4 subgrupos de 8 hilos; cada subgrupo
        // calcula `pesos` filas de pesos por `entrada` filas de entrada.
        let filas_o = (32 / CADENAS) * pesos;
        let filas_t = entrada;
        let cells = (0..32u32).flat_map(|lane| {
            let escribe = lane % CADENAS == 0;
            let sg_o = lane / CADENAS;
            (0..pesos).flat_map(move |i| {
                (0..entrada).filter_map(move |j| {
                    escribe.then_some(TileCell::new(j as usize, (sg_o * pesos + i) as usize))
                })
            })
        });
        if !verify_write_coverage(filas_o, filas_t, cells) {
            return None;
        }
        return Some(TileHierarchy {
            name: "metal.cadenas",
            output_tile: [u64::from(filas_o), u64::from(filas_t)],
            warp_grid: [1, 1],
            global_a: Layout::row_major(&[u64::from(filas_o), u64::from(TRAMO)]),
            shared_a: None,
            global_b: Layout::row_major(&[u64::from(filas_t), u64::from(TRAMO)]),
            shared_b: None,
            shared_bytes: 0,
            shared_limit: 0,
            reduction: ReductionOrder::FixedTree { chains: CADENAS, chunk: TRAMO },
        });
    }

    // `Matrices`: `ancho × alto` grupos SIMD, cada uno con `8*pesos × 8*entrada` salidas.
    let hilos = 32 * ancho * alto;
    let filas_o = 8 * pesos * ancho;
    let filas_t = 8 * entrada * alto;
    let todas = pesos * entrada;
    let shared_bytes = (TRAMO * tramos * (filas_o + filas_t) + 2 * hilos + hilos / 32) as usize * 4;
    const METAL_TG_LIMIT: usize = 32 << 10;
    if shared_bytes > METAL_TG_LIMIT {
        return None;
    }

    // 2. Biyección de escritura: cada hilo `lid` de `0..hilos` extrae `2 * todas` salidas.
    let write_cells = (0..hilos).flat_map(|lid| {
        let lane = lid % 32;
        let sg = lid / 32;
        (0..2 * todas).map(move |i| {
            let f = lane + (i % 2) * 32;
            let o = (sg % ancho) * 8 * pesos + (i / 2 % pesos) * 8 + (f % 8);
            let t = (sg / ancho) * 8 * entrada + (i / 2 / pesos) * 8 + (f / 8);
            TileCell::new(t as usize, o as usize)
        })
    });
    if !verify_write_coverage(filas_o, filas_t, write_cells) {
        return None;
    }

    // 3. Equivalencia de staging `abre()` -> `simdgroup_load()` para `osir_w` y `osir_x`.
    let check_side = |filas: u32, de_t: bool| -> bool {
        let medios = (hilos / (filas * tramos)).clamp(1, 4);
        let trozos = tramos * medios;
        let step = TRAMO / medios;
        let smem_elems = (TRAMO * tramos * filas) as usize;
        let writes = (0..filas * trozos).flat_map(|tarea| {
            let f = tarea / trozos;
            let h = (tarea % trozos) / medios;
            let i0 = (tarea % medios) * step;
            (0..step).map(move |j| {
                let k = h * TRAMO + i0 + j;
                let (row8, col8) = if de_t { (f % 8, j % 8) } else { (j % 8, f % 8) };
                let slot = (64 * ((h * (TRAMO / 8) + (i0 + j) / 8) * (filas / 8) + f / 8) + row8 * 8 + col8) as usize;
                (slot, (f as usize, k as usize))
            })
        });
        let n_sub = if de_t { entrada } else { pesos };
        let grid_n = if de_t { alto } else { ancho };
        let reads = (0..grid_n).flat_map(|sg_axis| {
            (0..tramos * (TRAMO / 8)).flat_map(move |kb| {
                (0..n_sub).flat_map(move |sub| {
                    let base = kb * 8 * filas + sg_axis * 64 * n_sub + 64 * sub;
                    (0..8u32).flat_map(move |r8| {
                        (0..8u32).map(move |c8| {
                            let slot = (base + r8 * 8 + c8) as usize;
                            let (f, k) = if de_t {
                                (sg_axis * 8 * n_sub + sub * 8 + r8, kb * 8 + c8)
                            } else {
                                (sg_axis * 8 * n_sub + sub * 8 + c8, kb * 8 + r8)
                            };
                            (slot, (f as usize, k as usize))
                        })
                    })
                })
            })
        });
        verify_read_staging(smem_elems, writes, reads)
    };
    if !check_side(filas_o, false) || !check_side(filas_t, true) {
        return None;
    }

    let k_blocks = u64::from(tramos * (TRAMO / 8));
    Some(TileHierarchy {
        name: "metal.matrices8x8",
        output_tile: [u64::from(filas_o), u64::from(filas_t)],
        warp_grid: [ancho, alto],
        global_a: Layout::row_major(&[u64::from(filas_o), u64::from(tramos * TRAMO)]),
        shared_a: Some(Layout::shared_blocks_8x8(k_blocks, u64::from(filas_o / 8), true)),
        global_b: Layout::row_major(&[u64::from(filas_t), u64::from(tramos * TRAMO)]),
        shared_b: Some(Layout::shared_blocks_8x8(k_blocks, u64::from(filas_t / 8), false)),
        shared_bytes,
        shared_limit: METAL_TG_LIMIT,
        reduction: ReductionOrder::FixedTree { chains: CADENAS, chunk: TRAMO },
    })
}

/// Construye y verifica la jerarquía CIVIC de una forma CUDA cooperativa (`m16n8`,
/// [`crate::metal::coop`]):
/// 1. Biyección de escritura de todos los `32 * p * x` hilos del bloque sobre
///    `[0..16*f*p) × [0..8*v*x)` (incluyendo filas intercaladas `juntas > 1`).
/// 2. Capacidad y ausencia de solapamiento del staging `cp.async` en memoria compartida.
#[allow(clippy::too_many_arguments)]
pub fn verify_coop_tile(
    f: u32,
    v: u32,
    p: u32,
    x: u32,
    juntas: u32,
    copias_por_hilo: usize,
    usa_copia_smem: bool,
    shared_limit: usize,
) -> Option<TileHierarchy> {
    if f == 0 || v == 0 || p == 0 || x == 0 || juntas == 0 || !f.is_multiple_of(juntas) {
        return None;
    }
    let tile_a = 16 * f * p;
    let tile_b = 8 * v * x;
    let hilos = 32 * p * x;
    let shared_bytes = if usa_copia_smem { 2 * 16 * copias_por_hilo * hilos as usize } else { 0 };
    if usa_copia_smem && shared_bytes > shared_limit {
        return None;
    }

    // Cada hilo `(wp, wx, g, r)` escribe las 4*f*v salidas `acc[i, c][2*mm + d]`.
    let cells = (0..p).flat_map(|wp| {
        (0..x).flat_map(move |wx| {
            let a0 = wp * 16 * f;
            let b0 = wx * 8 * v;
            (0..8u32).flat_map(move |g| {
                (0..4u32).flat_map(move |r| {
                    (0..f).flat_map(move |i| {
                        (0..v).flat_map(move |c| {
                            (0..2u32).flat_map(move |mm| {
                                (0..2u32).map(move |d| {
                                    let de_a = if juntas == 1 {
                                        16 * i + 8 * mm
                                    } else {
                                        (juntas - 1) * g + juntas * (16 * (i / juntas) + 8 * mm) + (i % juntas)
                                    };
                                    let o = a0 + g + de_a;
                                    let t = b0 + 2 * r + 8 * c + d;
                                    TileCell::new(t as usize, o as usize)
                                })
                            })
                        })
                    })
                })
            })
        })
    });
    if !verify_write_coverage(tile_a, tile_b, cells) {
        return None;
    }

    // Verificar inyectividad del búfer `osir_sh` de `cp.async` cuando se activa.
    let shared_a = if usa_copia_smem && copias_por_hilo > 0 {
        let lay = Layout::row_major(&[2, copias_por_hilo as u64, u64::from(hilos)]);
        if !lay.is_bijective(2 * copias_por_hilo as u64 * u64::from(hilos)) {
            return None;
        }
        Some(lay)
    } else {
        None
    };

    Some(TileHierarchy {
        name: "cuda.coop.m16n8",
        output_tile: [u64::from(tile_a), u64::from(tile_b)],
        warp_grid: [p, x],
        global_a: Layout::row_major(&[u64::from(tile_a), 16]),
        shared_a,
        global_b: Layout::row_major(&[u64::from(tile_b), 16]),
        shared_b: None,
        shared_bytes,
        shared_limit,
        reduction: ReductionOrder::Associative,
    })
}

/// Construye y verifica la jerarquía CIVIC del generador por filas de CUDA
/// ([`crate::metal::coop::filas`]):
/// 1. Distribución bit-eje del warp (1 fila o lote de 16 filas × `2^bits_c` columnas):
///    biyección exacta sobre cada salida del warp.
/// 2. Staging `Comun` en memoria compartida entre `juntos` warps (`16 + juntos` filas).
pub fn verify_filas_tile(
    lote: bool,
    bits_c: u32,
    juntos: u64,
    shared_bytes: usize,
    shared_limit: usize,
) -> Option<TileHierarchy> {
    if !(5..=12).contains(&bits_c) || juntos == 0 {
        return None;
    }
    if juntos > 1 && shared_bytes > shared_limit {
        return None;
    }
    let cols = 1u32 << bits_c;
    let rows = if lote { 16u32 } else { 1u32 };
    let cells: Box<dyn Iterator<Item = TileCell>> = if lote {
        let nm = bits_c - 3;
        let copies_c = cols / 4;
        Box::new((0..8u32).flat_map(move |g| {
            (0..4u32).flat_map(move |r| {
                (0..2u32).flat_map(move |qf| {
                    (0..copies_c).map(move |qc| {
                        let f = g | (qf << 3);
                        let c = (qc >> 1) | ((qc & 1) << nm) | (r << (nm + 1));
                        TileCell::new(f as usize, c as usize)
                    })
                })
            })
        }))
    } else {
        let copies_c = cols / 32;
        let shift = bits_c - 5;
        Box::new((0..32u32).flat_map(move |h| {
            (0..copies_c).map(move |qc| {
                let c = qc | (h << shift);
                TileCell::new(0, c as usize)
            })
        }))
    };
    if !verify_write_coverage(cols, rows, cells) {
        return None;
    }

    // Verificar que el búfer compartido de `16 + juntos` filas cubre todos los desplazamientos
    // `jd in 0..juntos`, `o in 0..16` sin salirse del rango.
    let shared_b = if juntos > 1 {
        let sitios = 16 + juntos;
        let lay = Layout::row_major(&[sitios, u64::from(cols)]);
        for jd in 0..juntos {
            for o in 0..16u64 {
                if jd + o >= sitios {
                    return None;
                }
            }
        }
        Some(lay)
    } else {
        None
    };

    Some(TileHierarchy {
        name: if lote { "cuda.filas.lote16" } else { "cuda.filas.warp" },
        output_tile: [u64::from(cols), u64::from(rows)],
        warp_grid: [juntos as u32, 1],
        global_a: Layout::row_major(&[u64::from(rows), u64::from(cols)]),
        shared_a: None,
        global_b: Layout::row_major(&[16 + juntos.saturating_sub(1), u64::from(cols)]),
        shared_b,
        shared_bytes,
        shared_limit,
        reduction: ReductionOrder::Associative,
    })
}

/// Verifica la jerarquía CIVIC del microkernel CPU (`auto_gemm`: `MR × NR` o SME `SR × NR`)
/// y la biyección exacta del empaquetado de paneles de B `[panels, K/wide, NR, wide]` frente
/// a las lecturas originales `(n, k)`.
pub fn verify_cpu_gemm_tile(
    mr: u64,
    nr: u64,
    wide: u64,
    ordered: bool,
) -> Option<TileHierarchy> {
    if mr == 0 || nr == 0 || wide == 0 || !matches!(wide, 1 | 2 | 4) {
        return None;
    }
    let reduction = if ordered { ReductionOrder::InOrder } else { ReductionOrder::Associative };
    if !verify_reduction_contract(ordered, reduction) {
        return None;
    }
    // Verificar biyección de escritura del microkernel MR × NR.
    let write_cells = (0..mr as usize).flat_map(|i| (0..nr as usize).map(move |j| TileCell::new(i, j)));
    if !verify_write_coverage(nr as u32, mr as u32, write_cells) {
        return None;
    }
    // Verificar equivalencia exacta del empaquetado de B en un panel representativo (2 paneles, 2*wide columnas K).
    let panels = 2u64;
    let k_groups = 2u64;
    let k_len = k_groups * wide;
    let n_len = panels * nr;
    let panel_layout = Layout::tiled_panel(panels, k_groups, nr, wide);
    if !panel_layout.is_bijective(n_len * k_len) {
        return None;
    }
    // Comprobar que empaquetar B[n, k] -> panel[n/NR, k/wide, n%NR, k%wide] y leer desde el
    // microkernel recupera exactamente (n, k) para todo n, k.
    let pl = &panel_layout;
    let writes = (0..n_len).flat_map(|n| {
        (0..k_len).map(move |k| {
            let slot = pl.eval(&[n / nr, k / wide, n % nr, k % wide]).unwrap() as usize;
            (slot, (n as usize, k as usize))
        })
    });
    let reads = (0..panels).flat_map(|p| {
        (0..k_groups).flat_map(move |kg| {
            (0..nr).flat_map(move |lane| {
                (0..wide).map(move |w| {
                    let slot = pl.eval(&[p, kg, lane, w]).unwrap() as usize;
                    let n = (p * nr + lane) as usize;
                    let k = (kg * wide + w) as usize;
                    (slot, (n, k))
                })
            })
        })
    });
    if !verify_read_staging((n_len * k_len) as usize, writes, reads) {
        return None;
    }

    Some(TileHierarchy {
        name: if ordered { "cpu.auto_gemm.ordered" } else { "cpu.auto_gemm" },
        output_tile: [mr, nr],
        warp_grid: [1, 1],
        global_a: Layout::row_major(&[mr, k_len]),
        shared_a: None,
        global_b: Layout::row_major(&[n_len, k_len]),
        shared_b: Some(panel_layout),
        shared_bytes: 0,
        shared_limit: 0,
        reduction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civic_verifies_all_four_generators_and_catches_injected_bugs() {
        // 1. CPU auto_gemm (F32, F16, I8, ordered y WASM MR=4)
        for (mr, nr, wide, ordered) in [(6, 16, 1, false), (4, 16, 1, false), (6, 16, 1, true), (32, 16, 2, false), (32, 16, 4, false)] {
            assert!(verify_cpu_gemm_tile(mr, nr, wide, ordered).is_some());
        }
        assert!(verify_cpu_gemm_tile(6, 16, 3, false).is_none());
        assert!(!verify_reduction_contract(true, ReductionOrder::Associative));

        // 2. Metal Cadenas y Matrices 8×8 (todas las formas de FORMAS)
        for (p, e) in [(2, 1), (2, 2), (2, 3), (2, 4)] {
            assert!(verify_metal_matrix_tile(p, e, 1, 1, 1, false).is_some());
        }
        for (p, e, w, h, tr) in [(2, 1, 4, 1, 2), (2, 2, 4, 1, 2), (4, 2, 2, 2, 2), (4, 2, 4, 2, 1), (4, 2, 2, 4, 1)] {
            assert!(verify_metal_matrix_tile(p, e, w, h, tr, true).is_some());
        }
        // Desborda los 32 KiB de memoria compartida en Metal -> rechazado.
        assert!(verify_metal_matrix_tile(4, 2, 4, 2, 4, true).is_none());

        // 3. CUDA coop m16n8 (todas las medidas y juntas = 1, 2, 4, con y sin cp.async)
        for (f, v, p, x, j) in [(1, 1, 1, 4, 1), (3, 1, 1, 4, 1), (2, 2, 2, 2, 1), (4, 2, 1, 4, 1), (4, 4, 2, 4, 1), (4, 2, 1, 4, 2), (4, 2, 1, 4, 4)] {
            assert!(verify_coop_tile(f, v, p, x, j, 4, true, 48 << 10).is_some());
        }
        assert!(verify_coop_tile(3, 1, 1, 4, 2, 4, false, 48 << 10).is_none()); // f no divisible por juntas

        // 4. CUDA filas (1 fila y lote de 16 filas, con y sin Comun SMEM)
        for bits_c in 5..=10 {
            assert!(verify_filas_tile(false, bits_c, 1, 0, 48 << 10).is_some());
            assert!(verify_filas_tile(true, bits_c, 1, 0, 48 << 10).is_some());
            assert!(verify_filas_tile(true, bits_c, 4, 20 << 10, 48 << 10).is_some());
        }
        assert!(verify_filas_tile(true, 7, 4, 64 << 10, 48 << 10).is_none());

        // 5. Inyección de fallo de lectura en staging: el verificador caza el error al instante.
        let bad_writes = [(0, (0, 0)), (1, (0, 1)), (2, (1, 0)), (3, (1, 1))];
        let good_reads = [(0, (0, 0)), (1, (0, 1)), (2, (1, 0)), (3, (1, 1))];
        let swapped_reads = [(0, (0, 0)), (1, (1, 0)), (2, (0, 1)), (3, (1, 1))];
        assert!(verify_read_staging(4, bad_writes.into_iter(), good_reads.into_iter()));
        assert!(!verify_read_staging(4, bad_writes.into_iter(), swapped_reads.into_iter()));
        // Conflicto de escritura (dos coordenadas globales distintas en el mismo slot SMEM).
        let race_writes = [(0, (0, 0)), (0, (0, 1))];
        assert!(!verify_read_staging(4, race_writes.into_iter(), [(0, (0, 0))].into_iter()));
    }
}
