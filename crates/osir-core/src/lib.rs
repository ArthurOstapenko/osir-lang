//! `osir-core`: núcleo de datos en arenas contiguas (RVSDG estructurado),
//! sistema de tipos/regiones/efectos y parser/impresor canónico de OSIR-Core v1.
//!
//! Diseño orientado a datos (lección empírica de V8 Turboshaft vs. Sea of Nodes):
//! nodos y regiones viven en `Vec` contiguos indexados por `u32` (`NodeId`, `RegionId`),
//! evitando punteros dispersos en el heap.

pub mod autodiff;
pub mod compress;
pub mod counts;
pub mod egraph;
pub mod facts;
pub mod frontend;
pub mod half;
pub mod ir;
pub mod parser;
pub mod printer;
pub mod record;
mod row;
pub use row::{RowShape, row_kernel, row_shape};

pub use compress::{CodecPart, codec_parts, param_codec};
pub use counts::COUNT;
pub use facts::{ENV_QUERIES, RegionFacts, env_query, slice_regions, stream_overlaps, variant_sites};
pub use ir::*;
pub use parser::{ParseError, is_magnitude_name, parse_module};
pub use printer::{fmt_hint, print_module};
pub use record::{Leaf, c_layout, nested_records, record_leaves};

/// Intrínseco reservado para productos escalares por filas contiguas.
pub const BATCH_DOT_F32: &str = "osir.batch_dot_f32";

/// ReLU in situ sobre un slice mutable de f32.
pub const RELU_F32: &str = "osir.relu_f32";
