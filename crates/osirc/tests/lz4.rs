//! LZ4 escrito en OSIR (`lib/compress/lz4.osir`; PLAN.md, «Compresión escrita en OSIR»):
//! bloques independientes de 64 KiB con el formato de bloque de LZ4. Ida y vuelta en el
//! intérprete (con un descompresor LZ4 de referencia escrito aquí que comprueba el formato)
//! y en código nativo con 1 y 8 hilos, frente a la biblioteca oficial en los dos sentidos:
//! lo que comprime OSIR lo descomprime `LZ4_decompress_safe`, y lo que comprime
//! `LZ4_compress_default` lo descomprime OSIR. Una entrada corrupta atrapa o da bytes malos,
//! nunca lee ni escribe fuera.

use osir_core::{IntSem, IntWidth, Module, parse_module};
use osir_eval::{Value, eval_function};
use osir_llvm::emit_llvm_ir;
use osir_plan::{PlanOptions, plan_module};
use osir_verify::{Severity, verify_module};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const B: usize = 65536;

fn codec() -> Module {
    codec_with("")
}

fn codec_with(policy: &str) -> Module {
    let src = format!("{}\n{policy}", include_str!("../../../lib/compress/lz4.osir"));
    let r = verify_module(parse_module(&src).expect("parse"));
    let errs: Vec<_> = r.diagnostics.iter().filter(|d| d.severity == Severity::Error).collect();
    assert!(errs.is_empty(), "unexpected verifier errors: {errs:?}");
    r.module
}

/// Texto sintético con repeticiones (palabras de un vocabulario pequeño), bytes al azar y
/// tramos de un solo byte, mezclados según `kind`.
fn input(n: usize, seed: u64, kind: u32) -> Vec<u8> {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let words = ["osir ", "region ", "theta_seq ", "slice ", "gamma ", "fold ", "par_for ", "compress ", "\n", "lz4 "];
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        match kind {
            0 => v.extend_from_slice(words[(next() % 10) as usize].as_bytes()),
            1 => v.push(next() as u8),
            2 => v.push(b'a'),
            _ => {
                let r = next() % 100;
                if r < 70 {
                    v.extend_from_slice(words[(next() % 10) as usize].as_bytes());
                } else if r < 90 {
                    v.push(next() as u8);
                } else {
                    v.extend(std::iter::repeat_n(b'z', (next() % 700) as usize));
                }
            }
        }
    }
    v.truncate(n);
    v
}

/// Descompresor de un bloque LZ4 de referencia (formato de bloque de LZ4).
fn lz4_block_decode(src: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut p = 0;
    let len = |p: &mut usize, base: usize| {
        let mut l = base;
        if base == 15 {
            loop {
                let b = src[*p] as usize;
                *p += 1;
                l += b;
                if b != 255 {
                    break;
                }
            }
        }
        l
    };
    while out.len() < out_len {
        let t = src[p] as usize;
        p += 1;
        let ll = len(&mut p, t >> 4);
        out.extend_from_slice(&src[p..p + ll]);
        p += ll;
        if out.len() == out_len {
            break;
        }
        let off = src[p] as usize | (src[p + 1] as usize) << 8;
        p += 2;
        let ml = len(&mut p, t & 15) + 4;
        assert!(off > 0 && off <= out.len(), "offset {off} out of window");
        for _ in 0..ml {
            out.push(out[out.len() - off]);
        }
    }
    assert_eq!(p, src.len(), "block must be consumed exactly");
    assert_eq!(out.len(), out_len);
    out
}

fn u8s(v: &[u8]) -> Value {
    Value::Slice(v.iter().map(|&x| Value::int(x as i128, false, IntWidth::W8, IntSem::Wrap)).collect())
}

fn u64s(v: &[u64]) -> Value {
    Value::Slice(v.iter().map(|&x| Value::int(x as i128, false, IntWidth::W64, IntSem::Wrap)).collect())
}

fn u16s(v: &[u16]) -> Value {
    Value::Slice(v.iter().map(|&x| Value::int(x as i128, false, IntWidth::W16, IntSem::Wrap)).collect())
}

fn bytes(r: &osir_eval::EvalResult, name: &str) -> Vec<u8> {
    r.out_slices[name].iter().map(|v| v.as_i128() as u8).collect()
}

fn nblocks(n: usize) -> usize {
    n.div_ceil(B).max(1)
}

fn interp_encode(m: &Module, x: &[u8]) -> (Vec<u64>, Vec<u8>) {
    interp_encode_with(m, "lz4_encode", x)
}

fn interp_encode_with(m: &Module, fun: &str, x: &[u8]) -> (Vec<u64>, Vec<u8>) {
    let n = x.len();
    let cap = n + n / 255 + 16 * nblocks(n);
    let args = HashMap::from([
        ("src".to_string(), u8s(x)),
        ("starts".to_string(), u64s(&vec![0; nblocks(n)])),
        ("data".to_string(), u8s(&vec![0; cap])),
        ("ssrc".to_string(), Value::Token),
        ("sst".to_string(), Value::Token),
        ("sd".to_string(), Value::Token),
        ("world".to_string(), Value::Token),
    ]);
    let r = eval_function(m, fun, args, false).unwrap_or_else(|e| panic!("{e:?}"));
    let total = r.returns[0].as_i128() as u64;
    assert!(total <= cap as u64, "{fun} did not fit: {total}");
    let starts = r.out_slices["starts"].iter().map(|v| v.as_i128() as u64).collect();
    (starts, bytes(&r, "data")[..total as usize].to_vec())
}

fn interp_decode(m: &Module, starts: &[u64], data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let args = HashMap::from([
        ("starts".to_string(), u64s(starts)),
        ("data".to_string(), u8s(if data.is_empty() { &[0] } else { data })),
        ("out".to_string(), u8s(&vec![0; n])),
        ("so".to_string(), Value::Token),
        ("world".to_string(), Value::Token),
    ]);
    eval_function(m, "lz4_decode", args, false).map(|r| bytes(&r, "out")).map_err(|e| format!("{e:?}"))
}

#[test]
fn direct_block_emission_matches_the_interpreter_with_exact_capacity() {
    let m = codec();
    for (n, kind) in [(1, 0), (15, 1), (270, 1), (600, 2), (1024, 0), (2048, 3)] {
        let x = input(n, 77, kind);
        // La selección anterior (lz4_encode_phases) es la referencia de lz4_emit_block y de
        // lz4_encode_block; lz4_encode usa lz4_compat_block (docs/07 §5.91).
        let (_, expected) = interp_encode_with(&m, "lz4_encode_phases", &x);
        let (_, current) = interp_encode(&m, &x);
        let compat = |cap| {
            let args = HashMap::from([
                ("src".to_string(), u8s(&x)),
                ("tab".to_string(), u16s(&[0; 8192])),
                ("data".to_string(), u8s(&vec![0; cap])),
                ("sh".to_string(), Value::Token),
                ("sd".to_string(), Value::Token),
            ]);
            eval_function(&m, "lz4_compat_block", args, false)
        };
        let r = compat(current.len()).unwrap();
        assert_eq!(r.returns[0].as_i128() as usize, current.len());
        assert_eq!(bytes(&r, "data"), current);
        assert!(compat(current.len() - 1).is_err());
        let zero = Value::int(0, false, IntWidth::W32, IntSem::Wrap);
        let args = HashMap::from([
            ("src".to_string(), u8s(&x)),
            ("tab".to_string(), Value::Slice(vec![zero; 4096])),
            ("rec".to_string(), u64s(&vec![0; n])),
            ("ssrc".to_string(), Value::Token),
            ("sh".to_string(), Value::Token),
            ("sr".to_string(), Value::Token),
        ]);
        let matches = eval_function(&m, "lz4_match", args, false).unwrap();
        let emit = |cap| {
            let args = HashMap::from([
                ("src".to_string(), u8s(&x)),
                ("rec".to_string(), Value::Slice(matches.out_slices["rec"].clone())),
                ("data".to_string(), u8s(&vec![0; cap])),
                ("sd".to_string(), Value::Token),
            ]);
            eval_function(&m, "lz4_emit_block", args, false)
        };
        let r = emit(expected.len()).unwrap();
        assert_eq!(r.returns[0].as_i128() as usize, expected.len());
        assert_eq!(bytes(&r, "data"), expected);
        assert!(emit(expected.len() - 1).is_err());

        let fused = |cap| {
            let args = HashMap::from([
                ("src".to_string(), u8s(&x)),
                ("tab".to_string(), u64s(&[0; 4096])),
                ("data".to_string(), u8s(&vec![0; cap])),
                ("sh".to_string(), Value::Token),
                ("sd".to_string(), Value::Token),
            ]);
            eval_function(&m, "lz4_encode_block", args, false)
        };
        let r = fused(expected.len()).unwrap();
        assert_eq!(r.returns[0].as_i128() as usize, expected.len());
        assert_eq!(bytes(&r, "data"), expected);
        assert!(fused(expected.len() - 1).is_err());

        let cap = n + n / 255 + 16;
        let args = HashMap::from([
            ("src".to_string(), u8s(&x)),
            ("tab".to_string(), u64s(&[0; 1024])),
            ("data".to_string(), u8s(&vec![0; cap])),
            ("sh".to_string(), Value::Token),
            ("sd".to_string(), Value::Token),
        ]);
        let r = eval_function(&m, "lz4_fast_block", args, false).unwrap();
        let size = r.returns[0].as_i128() as usize;
        assert!(size <= n + 1 + (n + 240) / 255);
        assert_eq!(lz4_block_decode(&bytes(&r, "data")[..size], n), x);

        // Algoritmo de liblz4 (docs/07 §5.89): ida y vuelta con el descompresor de referencia.
        let args = HashMap::from([
            ("src".to_string(), u8s(&x)),
            ("tab".to_string(), u16s(&[0; 8192])),
            ("data".to_string(), u8s(&vec![0; cap])),
            ("sh".to_string(), Value::Token),
            ("sd".to_string(), Value::Token),
        ]);
        let r = eval_function(&m, "lz4_compat_block", args, false).unwrap();
        let size = r.returns[0].as_i128() as usize;
        assert!(size <= n + 1 + (n + 240) / 255);
        assert_eq!(lz4_block_decode(&bytes(&r, "data")[..size], n), x);
    }
}

#[test]
fn the_interpreter_compresses_and_decompresses_exactly() {
    let m = codec();
    for (n, kind) in [(0usize, 0u32), (1, 0), (12, 0), (13, 0), (40, 2), (300, 0), (5000, 3), (70000, 0), (66000, 1), (9000, 2)] {
        let x = input(n, 7 + n as u64, kind);
        let (starts, data) = interp_encode(&m, &x);
        // Cada bloque es un bloque LZ4 válido.
        for j in 0..n.div_ceil(B) {
            let end = if j + 1 < starts.len() { starts[j + 1] as usize } else { data.len() };
            let blk = &data[starts[j] as usize..end];
            let want = &x[j * B..((j + 1) * B).min(n)];
            assert_eq!(lz4_block_decode(blk, want.len()), want, "n = {n}, kind {kind}, block {j}");
        }
        assert_eq!(interp_decode(&m, &starts, &data, n).unwrap(), x, "lz4_decode, n = {n}, kind {kind}");
        if kind == 2 && n >= 9000 {
            assert!(data.len() * 50 < n, "a run of one byte must compress: {} of {n}", data.len());
        }
        if kind == 0 && n >= 70000 {
            assert!(data.len() * 2 < n, "repetitive text must compress at least 2x: {} of {n}", data.len());
        }
    }
    // Corrupto: atrapa o da otra cosa, sin salirse.
    let x = input(3000, 99, 3);
    let (starts, mut data) = interp_encode(&m, &x);
    let mut traps = 0;
    for k in 0..40 {
        let p = (k * 7919) % data.len();
        data[p] ^= 0x5a;
        if interp_decode(&m, &starts, &data, x.len()).is_err() {
            traps += 1;
        }
    }
    assert!(traps > 0, "some corruption must be detected");
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <lz4.h>
uint64_t lz4_encode_phases(const uint8_t*, int64_t, uint64_t*, int64_t, uint8_t*, int64_t);
uint64_t lz4_encode(const uint8_t*, int64_t, uint64_t*, int64_t, uint8_t*, int64_t);
void lz4_decode(const uint64_t*, int64_t, const uint8_t*, int64_t, uint8_t*, int64_t);
void lz4_match(const uint8_t*, int64_t, uint32_t*, int64_t, uint64_t*, int64_t);
void lz4_next(const uint64_t*, int64_t, uint64_t*, int64_t);
void lz4_sizes(const uint64_t*, int64_t, const uint64_t*, int64_t, uint64_t*, int64_t);
uint64_t lz4_emit(const uint8_t*, int64_t, const uint64_t*, int64_t,
                  const uint64_t*, int64_t, uint8_t*, int64_t);
uint64_t lz4_emit_block(const uint8_t*, int64_t, const uint64_t*, int64_t, uint8_t*, int64_t);
uint64_t lz4_encode_block(const uint8_t*, int64_t, uint64_t*, int64_t, uint8_t*, int64_t);
uint64_t lz4_fast_block(const uint8_t*, int64_t, uint64_t*, int64_t, uint8_t*, int64_t);
uint64_t lz4_compat_block(const uint8_t*, int64_t, uint16_t*, int64_t, uint8_t*, int64_t);
#include "lz4_parallel.h"
/* lz4_compat_block da los mismos bytes que LZ4_compress_default en cada bloque, y no
   escribe más allá de lo que devuelve con la capacidad justa de n + n/255 + 16. */
static int check_compat(const uint8_t* src, int64_t n) {
  for (int64_t start = 0; start < n || start == 0; start += 65536) {
    int64_t len = n - start < 65536 ? n - start : 65536;
    int64_t cap = len + len / 255 + 16;
    uint16_t tab[8192] = {0};
    uint8_t* out = malloc(cap + 1);
    char* ref = malloc(LZ4_compressBound(65536));
    memset(out, 0x5a, cap + 1);
    uint64_t size = lz4_compat_block(src + start, len, tab, 8192, out, cap);
    int want = LZ4_compress_default((const char*)src + start, ref, (int)len, LZ4_compressBound(65536));
    int bad = want <= 0 || size > (uint64_t)cap || out[cap] != 0x5a;
    // The pinned byte-for-byte reference is 1.11.1. Ubuntu 24.04's
    // 1.9.4 can choose other matches. Require exact decoded bytes there.
    if (!bad && LZ4_versionNumber() == 10904) {
      char* decoded = malloc(len + 1);
      bad = LZ4_decompress_safe((const char*)out, decoded, (int)size, (int)len) != len ||
            memcmp(decoded, src + start, len);
      free(decoded);
    } else if (!bad) {
      bad = size != (uint64_t)want || memcmp(out, ref, size);
    }
    free(out); free(ref);
    if (bad) { printf("compat: bloque distinto de liblz4 en %lld (n=%lld)\n", (long long)start, (long long)n); return 1; }
    if (n == 0) break;
  }
  return 0;
}
static uint64_t st = 88172645463325252ull;
static uint64_t rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; }
static const char* words[] = {"osir ", "region ", "theta_seq ", "slice ", "gamma ", "fold ", "par_for ", "compress ", "\n", "lz4 "};
static void fill(uint8_t* x, int64_t n, int kind) {
  if (kind == 4) {
    for (int64_t j = 0; j < n; ++j) x[j] = (uint8_t)(j % 64);
    return;
  }
  int64_t i = 0;
  while (i < n) {
    uint64_t r = rnd() % 100;
    if (kind == 1 || (kind == 3 && r >= 70 && r < 90)) { x[i++] = (uint8_t)rnd(); continue; }
    if (kind == 2 || (kind == 3 && r >= 90)) { int64_t k = kind == 2 ? n : (int64_t)(rnd() % 700); for (; k > 0 && i < n; --k) x[i++] = 'z'; continue; }
    const char* w = words[rnd() % 10];
    for (; *w && i < n; ++w) x[i++] = (uint8_t)*w;
  }
}
/* Comparar todos los registros y las 4096 entradas, incluso las que el
   emisor nunca consulta. La referencia usa límites absolutos por bloque. */
static int check_match(const uint8_t* src, int64_t n) {
  uint32_t tab[4096] = {0}, ref[4096] = {0};
  uint64_t* rec = calloc(n + 1, sizeof(*rec));
  rec[n] = UINT64_MAX;
  lz4_match(src, n, tab, 4096, rec, n);
  int bad = rec[n] != UINT64_MAX;
  for (int64_t start = 0; start < n; start += 65536) {
    int64_t end = start + 65536 < n ? start + 65536 : n, next = start;
    uint64_t packed[4096] = {0}, expected[4096] = {0};
    uint8_t out[OSIR_LZ4_STRIDE + 1];
    out[OSIR_LZ4_STRIDE] = 0x5a;
    uint64_t size = lz4_encode_block(src + start, end-start, packed, 4096, out, OSIR_LZ4_STRIDE);
    if (!size || size > OSIR_LZ4_STRIDE || out[OSIR_LZ4_STRIDE] != 0x5a) bad = 1;
    for (int64_t i = start; i < end; ++i) {
      uint64_t want = i < next ? 0 : (i == next ? 3 : 2);
      if (end - i >= 12) {
        uint32_t word = 0;
        for (int j = 0; j < 4; ++j) word |= (uint32_t)src[i+j] << (8*j);
        uint32_t h = (word * 2654435761u) >> 20;
        int64_t candidate = (int64_t)ref[h] - 1;
        ref[h] = (uint32_t)(i + 1);
        expected[h] = ((uint64_t)word << 32) | (uint64_t)(i-start+1);
        if (i >= next && candidate >= start && !memcmp(src+candidate, src+i, 4)) {
          int64_t len = 4;
          while (i+len < end-5 && src[candidate+len] == src[i+len]) ++len;
          want = (i == next) | ((uint64_t)len << 2) | ((uint64_t)(i-candidate) << 20);
          next = i + len;
        }
      }
      if (rec[i] != want) { printf("registro incorrecto en %lld\n", (long long)i); bad = 1; break; }
    }
    if (memcmp(packed, expected, sizeof(packed))) bad = 1;
  }
  free(rec);
  return bad || memcmp(tab, ref, sizeof(tab));
}
static int run(int64_t n, int kind) {
  int64_t nb = n > 0 ? (n + 65535) / 65536 : 1, cap = n + n / 255 + 16 * nb;
  uint8_t* x = malloc(n + 1); uint8_t* back = malloc(n + 1); uint8_t* data = malloc(cap + 1); uint64_t* starts = calloc(nb, 8);
  fill(x, n, kind);
  int bad = check_match(x, n) | check_compat(x, n);
  /* OSIR comprime; la biblioteca oficial y OSIR descomprimen */
  memset(data, 0xab, cap + 1);
  uint64_t m = lz4_encode(x, n, starts, nb, data, cap);
  if (data[cap] != 0xab) return 1;
  for (uint64_t i = m; i < (uint64_t)cap; ++i) if (data[i]) return 1;
  if (m > (uint64_t)cap) { printf("n=%lld kind %d: encode overflow\n", (long long)n, kind); return 1; }
  uint64_t* offsets = malloc(nb * sizeof(*offsets));
  uint8_t* encoded = malloc(cap + 1);
  memset(encoded, 0x5a, cap + 1);
  // Comparar también el relleno, el último lote parcial y los límites de capacidad.
  /* lz4_encode_phases conserva la selección anterior (lz4_encode_block): la misma salida que
     lz4_encode_dense, también el relleno a cero. */
  {
    uint8_t* dense = malloc(cap + 1);
    uint64_t* dstarts = calloc(nb, 8);
    memset(dense, 0x5a, cap + 1);
    uint64_t dm = lz4_encode_dense(x, n, dstarts, nb, dense, cap, 1);
    if (lz4_encode_phases(x,n,offsets,nb,encoded,cap)!=dm ||
        memcmp(encoded,dense,cap) || memcmp(dstarts,offsets,nb*8) || encoded[cap]!=0x5a) {
      printf("n=%lld kind %d: lz4_encode_phases differs from lz4_encode_dense\n", (long long)n, kind);
      return 1;
    }
    free(dense); free(dstarts);
  }
  if (n >= 4096) {
    encoded[m]=0x5a;
    if (lz4_encode(x,n,offsets,nb,encoded,m)!=m || memcmp(encoded,data,m) ||
        memcmp(starts,offsets,nb*8) || encoded[m]!=0x5a) return 1;
    encoded[m-1]=0x5a;
    if (lz4_encode(x,n,offsets,nb,encoded,m-1)!=UINT64_MAX || encoded[m-1]!=0x5a) return 1;
  }
  memset(encoded, 0x5a, cap + 1);
  uint64_t got_bytes = lz4_encode_parallel(x, n, offsets, nb, encoded, m, THREADS);
  if (got_bytes != m || memcmp(encoded, data, m) || memcmp(starts, offsets, nb * 8) ||
      encoded[m] != 0x5a) return 1;
  // Con espacio de sobra se escribe directamente, conservando el relleno
  // a cero de la ruta secuencial. Comprobar también la guarda exterior.
  if (THREADS == 1 || nb == 1) {
    memset(encoded, 0x5a, cap + 1);
    if (lz4_encode_parallel(x, n, offsets, nb, encoded, cap, THREADS) != m ||
        memcmp(encoded, data, cap) || memcmp(starts, offsets, nb * 8) || encoded[cap] != 0x5a)
      return 1;
    if (n && lz4_encode_parallel(x, n, offsets, nb, NULL, 0, THREADS) != UINT64_MAX)
      return 1;
  }
  if (THREADS > 1 && nb > 64) {
    memset(encoded, 0x5a, cap + 1);
    if (lz4_encode_parallel(x, n, offsets, nb, encoded, m, 3) != m ||
        memcmp(encoded, data, m) || memcmp(starts, offsets, nb * 8) || encoded[m] != 0x5a)
      return 1;
  }
  if (m) encoded[m-1] = 0x5a;
  if (m && (lz4_encode_parallel(x, n, offsets, nb, encoded, m-1, THREADS) != UINT64_MAX ||
            encoded[m-1] != 0x5a)) return 1;
  if (lz4_encode_parallel(x, n, offsets, nb-1, encoded, cap, THREADS) != UINT64_MAX) return 1;
  // El modo rápido puede elegir otras secuencias. Exigir la misma salida
  // con y sin espacio temporal, y validar cada bloque contra liblz4.
  if (n) {
    memset(encoded, 0x5a, cap + 1);
    uint64_t fast = lz4_encode_fast(x, n, offsets, nb, encoded, cap, THREADS);
    if (!fast || fast > (uint64_t)cap || encoded[cap] != 0x5a || offsets[0]) return 1;
    for (int64_t j = 0; j < nb; ++j) {
      uint64_t end = j+1 < nb ? offsets[j+1] : fast;
      int64_t off = j*65536;
      int len = n-off < 65536 ? (int)(n-off) : 65536;
      if (end > fast || offsets[j] >= end ||
          LZ4_decompress_safe((const char*)encoded+offsets[j], (char*)back+off,
                              (int)(end-offsets[j]), len) != len) return 1;
    }
    if (memcmp(back, x, n)) return 1;
    memset(back, 0, n);
    lz4_decode(offsets, nb, encoded, fast, back, n);
    if (memcmp(back, x, n)) return 1;
    uint8_t* exact = malloc(fast+1);
    exact[fast] = 0x5a;
    if (lz4_encode_fast(x, n, offsets, nb, exact, fast, THREADS) != fast ||
        exact[fast] != 0x5a || memcmp(exact, encoded, fast)) return 1;
    exact[fast-1] = 0x5a;
    if (lz4_encode_fast(x, n, offsets, nb, exact, fast-1, THREADS) != UINT64_MAX ||
        exact[fast-1] != 0x5a) return 1;
    free(exact);
  }
  /* lz4_encode y lz4_encode_parallel: los bloques de LZ4_compress_default seguidos, también
     con la capacidad justa, y fallando con un byte menos. */
  {
    uint8_t* ref = calloc(cap + 1, 1);
    uint64_t* rstarts = calloc(nb, 8);
    uint64_t rm = 0;
    /* Con n = 0 el contenedor queda vacío (m = 0), como en lz4_encode. */
    for (int64_t j = 0; n && j < nb; ++j) {
      int64_t bl = n - j * 65536 < 65536 ? n - j * 65536 : 65536;
      rstarts[j] = rm;
      if (LZ4_versionNumber() == 10904) {
        // Check the two parallel paths against independent single-block
        // calls. Interoperability in both directions is tested below.
        uint16_t tab[8192] = {0};
        rm += lz4_compat_block(x + j * 65536, bl, tab, 8192, ref + rm, cap - rm);
      } else {
        rm += (uint64_t)LZ4_compress_default((const char*)x + j * 65536, (char*)ref + rm, (int)bl, (int)(cap - rm));
      }
    }
    memset(encoded, 0x5a, cap + 1);
    if (m != rm || memcmp(data, ref, cap) || memcmp(starts, rstarts, nb * 8)) {
      printf("n=%lld kind %d: lz4_encode differs from liblz4\n", (long long)n, kind);
      return 1;
    }
    /* El resto a cero solo con un trabajador. */
    uint64_t want = THREADS == 1 || nb == 1 ? (uint64_t)cap : rm;
    if (lz4_encode_parallel(x, n, offsets, nb, encoded, cap, THREADS) != rm ||
        memcmp(encoded, ref, want) || memcmp(offsets, rstarts, nb * 8) || encoded[cap] != 0x5a) {
      printf("n=%lld kind %d: lz4_encode_parallel differs from liblz4\n", (long long)n, kind);
      return 1;
    }
    if (n) {
      memset(encoded, 0x5a, cap + 1);
      if (lz4_encode_parallel(x, n, offsets, nb, encoded, rm, THREADS) != rm ||
          memcmp(encoded, ref, rm) || encoded[rm] != 0x5a) return 1;
      if (lz4_encode_parallel(x, n, offsets, nb, encoded, rm - 1, THREADS) != UINT64_MAX) return 1;
    }
    free(ref); free(rstarts);
  }
  free(encoded); free(offsets);
  for (int64_t j = 0; j < (n + 65535) / 65536; ++j) {
    int64_t bl = n - j * 65536 < 65536 ? n - j * 65536 : 65536;
    int64_t end = j + 1 < nb ? (int64_t)starts[j + 1] : (int64_t)m;
    int got = LZ4_decompress_safe((const char*)data + starts[j], (char*)back + j * 65536, (int)(end - starts[j]), (int)bl);
    if (got != bl || memcmp(back + j * 65536, x + j * 65536, bl)) { printf("n=%lld kind %d: liblz4 rejects block %lld (%d)\n", (long long)n, kind, (long long)j, got); bad = 1; break; }
  }
  memset(back, 0, n + 1);
  lz4_decode(starts, nb, data, m > 0 ? (int64_t)m : 1, back, n);
  if (memcmp(back, x, n)) { printf("n=%lld kind %d: osir roundtrip differs\n", (long long)n, kind); bad = 1; }
  /* la biblioteca oficial comprime; OSIR descomprime */
  int64_t off = 0;
  for (int64_t j = 0; j < (n + 65535) / 65536; ++j) {
    int64_t bl = n - j * 65536 < 65536 ? n - j * 65536 : 65536;
    starts[j] = (uint64_t)off;
    off += LZ4_compress_default((const char*)x + j * 65536, (char*)data + off, (int)bl, (int)(cap - off));
  }
  memset(back, 0, n + 1);
  lz4_decode(starts, nb, data, off > 0 ? off : 1, back, n);
  if (memcmp(back, x, n)) { printf("n=%lld kind %d: osir cannot decode liblz4\n", (long long)n, kind); bad = 1; }
  free(x); free(back); free(data); free(starts);
  return bad;
}
/* Tramo inicial seguido de literales finales. Ambos lados de los límites
   de extensión, copia y margen. Se comprueba también el sufijo de guarda. */
static int edges(void) {
  const int ls[] = {14, 15, 16, 95, 96, 97};
  const int ms[] = {18, 19, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97};
  for (int i = 0; i < 6; ++i) for (size_t j = 0; j < sizeof(ms)/sizeof(ms[0]); ++j)
  for (int d = 1; d <= 17 && d <= ls[i]; ++d) for (int n = 143; n <= 204; ++n) {
    int l = ls[i], m = ms[j], tail = n-l-m;
    if (tail < 5) continue;
    uint64_t start = 0;
    uint8_t data[256], out[224], ref[224];
    memset(ref, 0xab, sizeof(ref));
    memset(out, 0xab, sizeof(out));
    int p = 0;
    data[p++] = (l < 15 ? l : 15)*16 + (m < 19 ? m-4 : 15);
    if (l >= 15) data[p++] = l-15;
    for (int k = 0; k < l; ++k) data[p++] = ref[k] = k*37;
    data[p++] = d;
    data[p++] = 0;
    if (m >= 19) data[p++] = m-19;
    for (int k = l; k < l+m; ++k) ref[k] = ref[k-d];
    data[p++] = (tail < 15 ? tail : 15)*16;
    if (tail >= 15) data[p++] = tail-15;
    for (int k = l+m; k < n; ++k) data[p++] = ref[k] = 3*k;
    lz4_decode(&start, 1, data, p, out, n);
    if (memcmp(out, ref, sizeof(out))) return 1;
  }
  return 0;
}
/* Dos coincidencias consecutivas (cero literales en la segunda), seguidas
   de cinco literales. Construir los registros evita depender del hash. */
static int emit_edges(void) {
  const int lengths[] = {14, 15, 16, 269, 270, 271, 524, 525, 526};
  for (size_t j = 0; j < sizeof(lengths)/sizeof(lengths[0]); ++j) {
    int l = lengths[j], m = l + 4, n = l + m + 7 + 5;
    uint64_t rec[1100] = {0}, nmr[1100];
    uint8_t src[1100], data[1100], expected[1100];
    memset(src, 'z', n);
    for (int i = 0; i < l; ++i) rec[i] = 2;
    rec[0] |= 1;
    rec[l] = ((uint64_t)l << 20) | (m << 2);
    rec[l+m] = (1 << 20) | (7 << 2) | 1;
    for (int i = n-5; i < n; ++i) rec[i] = 2;
    rec[n-5] |= 1;
    lz4_next(rec, n, nmr, n);
    int p = 0;
    expected[p++] = l < 15 ? 0xee : 0xff;
    for (int r = l-15; r >= 0; r -= 255) expected[p++] = r < 255 ? r : 255;
    memset(expected+p, 'z', l); p += l;
    expected[p++] = (uint8_t)l;
    expected[p++] = l >> 8;
    for (int r = m-19; r >= 0; r -= 255) expected[p++] = r < 255 ? r : 255;
    expected[p++] = 3; expected[p++] = 1; expected[p++] = 0;
    expected[p++] = 0x50;
    memset(expected+p, 'z', 5); p += 5;
    data[p] = 0x5a;
    if (lz4_emit_block(src, n, rec, n, data, p) != (uint64_t)p ||
        memcmp(data, expected, p) || data[p] != 0x5a) return 1;
    for (int cap = 0; cap <= p; ++cap) {
      data[cap] = 0x5a;
      uint64_t done = lz4_emit(src, n, rec, n, nmr, n, data, cap);
      if ((done == (uint64_t)n) != (cap == p) || data[cap] != 0x5a ||
          memcmp(data, expected, cap)) return 1;
    }
  }
  return 0;
}
static int literal_blocks(int truncate) {
  const int ns[] = {2054, 2055, 2056, 2309, 2310, 4095, 65535, 65536};
  for (size_t j = 0; j < sizeof(ns)/sizeof(ns[0]); ++j) {
    uint64_t start = 3;
    uint8_t data[65810], out[65537];
    int n = ns[j], p = start;
    if (truncate && n != 65536) continue;
    data[p++] = 0xf0;
    for (int r = n - 15; r >= 0; r -= 255) data[p++] = r < 255 ? r : 255;
    for (int k = 0; k < n; ++k) data[p+k] = k*37;
    out[n] = 0x7d;
    lz4_decode(&start, 1, data, p+n-truncate, out, n);
    if (memcmp(out, data+p, n) || out[n] != 0x7d) return 1;
  }
  return 0;
}
int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "literal_cut")) {
    literal_blocks(1);
    return 0;
  }
  if (argc > 1 && !strncmp(argv[1], "dist", 4)) {
    uint64_t start = 0;
    uint8_t data[193] = {0x10, 'a', 0, 0, 0xf0, 172}, out[192];
    if (argv[1][5] == 'e') { // coincidencia de 19, después 172 literales
      data[0] = 0x1f; data[4] = 0; data[5] = 0xf0; data[6] = 157;
    }
    data[2] = atoi(argv[1]+4);
    lz4_decode(&start, 1, data, sizeof(data), out, sizeof(out));
    return 0;
  }
  // El desplazamiento empieza en una dirección impar y termina justo en el límite.
  // Al truncarlo, los bytes siguen físicamente presentes pero el slice los excluye.
  if (argc > 1 && !strncmp(argv[1], "cut", 3)) {
    uint64_t start = 0;
    uint8_t data[] = {0x20, 'a', 'b', 2, 0}, out[6];
    lz4_decode(&start, 1, data, 5 - atoi(argv[1] + 3), out, 6);
    return 0;
  }
  if (argc > 1) { /* corrupto: no debe salirse (ASan no hace falta: atrapa o termina) */
    int64_t n = 200000, nb = 4, cap = n + n / 255 + 64; uint8_t* x = malloc(n); uint8_t* back = malloc(n); uint8_t* data = malloc(cap); uint64_t starts[4];
    fill(x, n, 3); uint64_t m = lz4_encode(x, n, starts, nb, data, cap);
    for (int k = 0; k < 20; ++k) data[(k * 7919 + atoi(argv[1]) * 104729) % m] ^= 0xa5;
    lz4_decode(starts, nb, data, (int64_t)m, back, n);
    printf("survived\n"); return 0;
  }
  int bad = 0;
  {
    uint64_t start = 0;
    uint8_t data[] = {0x20, 'a', 'b', 2, 0}, out[6];
    lz4_decode(&start, 1, data, 5, out, 6);
    if (memcmp(out, "ababab", 6)) return 1;
  }
  bad |= edges();
  bad |= literal_blocks(0);
  bad |= emit_edges();
  /* Clave cero: colisiones con el bloque anterior y últimas posiciones
     con 11, 12 y 13 bytes disponibles. */
  static const uint8_t zeros[65536 + 13] = {0};
  for (int tail = 11; tail <= 13; ++tail) bad |= check_match(zeros, 65536 + tail);
  // En una repetición de un byte, quedan n-10 bytes por comparar
  // tras el literal inicial, la primera palabra y los cinco literales finales.
  for (int k = 0; k <= 3; ++k)
    for (int d = -1; d <= 1; ++d) bad |= run(18 + 64*k + d, 2);
  bad |= run(512, 4);
  for (int n=4095; n<=4097; ++n) bad |= run(n, 3);
  bad |= run(2 * 65536, 1);
  bad |= run(64 * 65536, 3);
  bad |= run(64 * 65536, 1);
  bad |= run(64 * 65536 + 17, 3);
  const int64_t ns[] = {0, 1, 12, 13, 100, 65535, 65536, 65537, 300001, 1000003};
  for (int k = 0; k < 10; ++k) for (int kind = 0; kind < 4; ++kind) bad |= run(ns[k], kind);
  printf(bad ? "fail\n" : "ok\n");
  return bad;
}
"#;

fn lz4_flags() -> Option<Vec<String>> {
    if let Ok(o) = Command::new("pkg-config").args(["--cflags", "--libs", "liblz4"]).output()
        && o.status.success()
    {
        return Some(String::from_utf8_lossy(&o.stdout).split_whitespace().map(str::to_string).collect());
    }
    for prefix in ["/opt/homebrew", "/usr/local", "/usr"] {
        if PathBuf::from(format!("{prefix}/include/lz4.h")).exists() {
            return Some(vec![format!("-I{prefix}/include"), format!("-L{prefix}/lib"), "-llz4".into()]);
        }
    }
    None
}

#[test]
fn native_code_matches_the_official_lz4_both_ways() {
    let have = Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success());
    let Some(lz4) = lz4_flags().filter(|_| have) else {
        eprintln!("[skip] clang or liblz4 not found");
        return;
    };
    for (target, threads, policy) in [
        ("cpu", 1, ""), ("cpu", 8, ""), ("auto", 8, ""),
        ("cpu", 4, "block_layout"), ("cpu", 4, "block_dictionary"), ("cpu", 4, "block_storage"),
        ("cpu", 4, "block_retained"), ("cpu", 4, "block_with_input"),
    ] {
        let m = if policy.is_empty() {
            codec()
        } else {
            codec_with(&format!(
                "{}\noptimize lz4_encode using {policy}\noptimize lz4_encode_phases using {policy}\n",
                include_str!("../../../lib/optim/storage.osirlib")
            ))
        };
        let plan = plan_module(&m, PlanOptions::for_target(target).unwrap().with_cpu_threads(threads));
        let ll = emit_llvm_ir(&m, &plan).unwrap_or_else(|e| panic!("{e}"));
        // Las transformaciones de la CPU valen con `cpu` y con `auto` si hay hilos.
        let parallel = usize::from(threads > 1);
        let calls: Vec<_> = ll.lines().filter(|l| l.contains("call i64 @osir_rt_pack_auto(")).collect();
        assert_eq!(calls.len(), 2 * parallel);
        for call in calls {
            let mode: u32 = call.rsplit_once("i32 ").unwrap().1.trim_end_matches(')').parse().unwrap();
            assert_ne!(mode & (1 << 30), 0);
            assert_eq!(mode == 1 << 30, policy.is_empty());
        }
        assert_eq!(ll.matches("call void @osir_rt_table(").count(), parallel);
        assert_eq!(ll.matches("call void @osir_rt_scan(").count(), parallel);
        assert_eq!(ll.matches("call void @osir_rt_scan_sum(").count(), parallel);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("lz4_{target}_{threads}_{policy}"));
        fs::create_dir_all(&dir).unwrap();
        let rt = format!("{}/../../runtime/osir_rt.c", env!("CARGO_MANIFEST_DIR"));
        fs::write(dir.join("kernel.ll"), &ll).unwrap();
        fs::write(dir.join("driver.c"), format!("#include \"{rt}\"\n{DRIVER}")).unwrap();
        let exe = dir.join("prog");
        let out = Command::new("clang")
            .args(["-O2", "-Wno-override-module", "-w"])
            .arg(format!("-DTHREADS={threads}"))
            .arg(concat!("-I", env!("CARGO_MANIFEST_DIR"), "/../../lib/compress"))
            .arg(dir.join("driver.c"))
            .arg(dir.join("kernel.ll"))
            .args(&lz4)
            .arg("-o")
            .arg(&exe)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        let text = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success() && text.trim() == "ok", "{threads} threads:\n{text}");
        for cut in ["cut1", "cut2", "dist0", "dist2", "dist0e", "dist2e", "literal_cut"] {
            let r = Command::new(&exe).arg(cut).output().unwrap();
            assert!(!r.status.success(), "{threads} threads: invalid input {cut} must trap");
        }
        for seed in 1..6 {
            // Corrupto: atrapa (señal) o termina, pero no se cuelga ni escribe fuera.
            let r = Command::new(&exe).arg(seed.to_string()).output().unwrap();
            let s = String::from_utf8_lossy(&r.stdout);
            assert!(!r.status.success() || s.trim() == "survived", "seed {seed}: {s}");
        }
    }
}

#[test]
fn short_literals_bypass_extension_and_offset_uses_one_load() {
    let m = codec();
    for threads in [1, 8] {
        let plan = plan_module(&m, PlanOptions { cpu_threads: threads, ..Default::default() });
        let ir = emit_llvm_ir(&m, &plan).unwrap();
        assert!(ir.lines().any(|l| l.contains("phi i64") && l.contains("%bradd")));
        assert!(ir.lines().any(|l| l.contains("load <2 x i8>") && l.contains("align 1")));
    }
}

#[test]
fn packed_spans_require_the_whole_pattern() {
    let source = include_str!("../../../lib/compress/lz4.osir");
    let lower = |text: &str| {
        let r = verify_module(parse_module(text).unwrap());
        assert!(!r.diagnostics.iter().any(|d| d.severity == Severity::Error));
        let plan = plan_module(&r.module, PlanOptions { cpu_threads: 8, ..Default::default() });
        emit_llvm_ir(&r.module, &plan).unwrap()
    };
    let renamed = source.replace("lz4_decode", "unpack").replace("%mnib", "%lower");
    let ir = lower(&renamed);
    let decode = ir.split("define void @unpack(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(!decode.contains("store ptr %buf"), "unused input escaped to the worker");
    // Como el backend: TBL en AArch64 o PSHUFB en x86-64 con SSSE3.
    #[cfg(target_arch = "x86_64")]
    let shuffle = std::arch::is_x86_feature_detected!("ssse3");
    #[cfg(not(target_arch = "x86_64"))]
    let shuffle = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
    let wide = shuffle && cfg!(target_endian = "little");
    assert_eq!(ir.contains(".extra_m:"), wide);
    assert_eq!(ir.contains("call i64 @osir.literal.block("), wide);
    assert_eq!(ir.contains("@.osir.span.period"), wide);
    for (old, new) in [
        ("u64.or(%o0, %o1s)", "u64.and(%o0, %o1s)"),
        ("u64.ge(%lit, %rest)", "u64.gt(%lit, %rest)"),
        ("u64.add<wrap>(%lower, 4:", "u64.add<wrap>(%lower, 5:"),
        ("u64.eq(%b, 255:", "u64.eq(%b, 254:"),
        ("back_len = %ml", "back_len = %off"),
    ] {
        let changed = renamed.replacen(old, new, 1);
        assert!(changed != renamed, "missing {old}");
        let ir = lower(&changed);
        assert!(!ir.contains(".extra_m:"), "specialized after changing {old}");
        assert!(!ir.contains("@osir.literal.block("), "literal path after changing {old}");
    }
}

#[test]
fn variable_blocks_require_independent_production_and_ordered_copy() {
    let source = include_str!("../../../lib/compress/lz4.osir");
    let lower = |text: &str| {
        let v = verify_module(parse_module(text).unwrap());
        assert!(!v.diagnostics.iter().any(|d| d.severity == Severity::Error), "{:?}", v.diagnostics);
        let plan = plan_module(&v.module, PlanOptions::for_target("auto").unwrap().with_cpu_threads(4));
        let ir = emit_llvm_ir(&v.module, &plan).unwrap();
        ir.split("define i64 @lz4_encode(").nth(1).unwrap().split("\n}").next().unwrap().to_owned()
    };
    let renamed = source.replace("lz4_compat_block", "produce").replace("lz4_extension", "append");
    assert!(lower(&renamed).contains("ptr @produce, i32 1073741824)"));
    // Sin borrado explícito no se puede paralelizar si falta un byte,
    // si una vuelta puede cortar la copia o si un auxiliar lee el destino.
    for (before, after) in [
        ("(%p1, 1:u64<wrap>)\n          (%p3", "(%p1, 2:u64<wrap>)\n          (%p3"),
        ("(%p, 1:u64<wrap>)\n      yield (continue = %more", "(%p, 2:u64<wrap>)\n      yield (continue = %more"),
        ("data, %b, src[%a], %st)\n            yield (continue = true", "data, %b, src[%a], %st)\n            yield (continue = false"),
        ("%s1 = store<D>(data, %p, %byte, %s)", "(%unused, %read) = load<D>(data, %p, %s)\n      %s1 = store<D>(data, %p, %byte, %read)"),
        ("(%anz, %oz, %tz, %sz)", "(%anz, %anz, %tz, %sz)"),
    ] {
        let changed = renamed.replacen(before, after, 1);
        assert_ne!(changed, renamed, "{before}");
        assert!(!lower(&changed).contains("call i64 @osir_rt_pack"), "{before}");
    }
    assert!(lower(&renamed).contains("call i64 @osir_rt_pack_auto("));
    let renamed = format!("{renamed}\nschedule compact {{ compress(auto) layout(auto) }}\noptimize lz4_encode using compact\n");
    assert!(lower(&renamed).contains("call i64 @osir_rt_pack_auto("));
    let shifted = renamed.replacen("u64.mul<wrap>(%j, 65536:", "u64.shl<wrap>(%j, 16:", 1);
    assert_ne!(shifted, renamed);
    assert!(lower(&shifted).contains("call i64 @osir_rt_pack_auto("));
    for changed in [
        shifted.replacen("%start = u64.shl<wrap>(%j, 16:", "%start = u64.shl<wrap>(%j, 15:", 1),
        shifted.replacen("(%left, 65536:u64", "(%left, 65537:u64", 1),
    ] {
        assert!(!lower(&changed).contains("call i64 @osir_rt_pack"));
    }
    for (before, after) in [
        ("(%pos, %k)", "(%k, %k)"),
        ("(%pos, %size)", "(%pos, %nb)"),
        ("(%left, 65536:u64", "(%left, 65535:u64"),
        ("starts, %j, %pos", "starts, %j, %j"),
        ("continue = true, next_reader", "continue = false, next_reader"),
        ("continue = true, next_pos", "continue = false, next_pos"),
        ("yield 0:u16<wrap>", "yield 1:u16<wrap>"),
        ("(%buf, %k, %reader)", "(%buf, %pos, %reader)"),
    ] {
        let changed = renamed.replacen(before, after, 1);
        assert_ne!(changed, renamed);
        assert!(!lower(&changed).contains("call i64 @osir_rt_pack"), "{before}");
    }
}

#[test]
fn stream_fusion_requires_all_five_stages() {
    // Módulo sin productor por bloques ni auxiliares de la otra ruta.
    let src = include_str!("../../../lib/compress/lz4.osir");
    let start = src.find("fn lz4_encode_phases").unwrap();
    let end = src.find("; Para un único bloque").unwrap();
    let source = format!("module sample v1\n{}", &src[start..end])
        .replace("lz4_", "stage_")
        .replace("%written", "%within")
        .replace("%nmr", "%reverse");
    let lower = |text: &str, target: &str, threads| {
        let v = verify_module(parse_module(text).unwrap());
        assert!(!v.diagnostics.iter().any(|d| d.severity == Severity::Error), "{:?}", v.diagnostics);
        let plan = plan_module(&v.module, PlanOptions::for_target(target).unwrap().with_cpu_threads(threads));
        emit_llvm_ir(&v.module, &plan).unwrap()
    };
    let fused = lower(&source, "auto", 4);
    assert!(fused.contains("@osir.stage_encode_phases.stream("));
    assert!(fused.contains("call i64 @osir_rt_pack_auto("));
    assert!(fused.contains("call i64 @osir.stage_encode_phases.stream("));
    assert!(fused.contains("call void @stage_match(")); // respaldo por capacidad y forma
    assert!(lower(&source, "cpu", 4).contains("call i64 @osir.stage_encode_phases.stream("));
    for (target, threads) in [("cpu", 1), ("auto", 1)] {
        assert!(!lower(&source, target, threads).contains("@osir.span.write"));
    }
    let different_hash = source.replace("2654435761", "1234567891")
        .replace("4096", "2048").replace("20:u32", "21:u32");
    let smaller = different_hash.replace("65536:u64", "4096:u64")
        .replace("65535:u64", "4095:u64").replace("65524:u64", "4084:u64")
        .replace("16:u64", "12:u64");
    let ir = lower(&smaller, "auto", 4);
    // Bloque, entradas de la tabla, bytes por entrada y hueco de salida.
    assert!(ir.contains("i64 4096, i64 2048, i64 8, i64 4128"));
    let worker = ir.split("define internal i64 @osir.stage_encode_phases.stream(")
        .nth(1).unwrap().split("\n}").next().unwrap();
    assert!(worker.contains("1234567891"));
    assert!(worker.contains("load i64, ptr %cell"));
    assert_eq!(worker.matches("load i32,").count(), 1);
    assert!(!worker.contains("@llvm.trap"));
    for (old, new) in [
        ("u64.le(%dist, %within)", "u64.lt(%dist, %within)"),
        ("select(%last, %be, %acc)", "select(%last, %acc, %be)"),
        ("u64.add<wrap>(%nx, 1:", "u64.add<wrap>(%nx, 2:"),
        ("u64.add<wrap>(%acc, %v)", "u64.sub<wrap>(%acc, %v)"),
        ("u64.lt(%at, %limit)", "u64.le(%at, %limit)"),
        ("u64.min(%cap, %tot)", "u64.min(%cap, %n)"),
        ("yield 0:u8<wrap>", "yield 1:u8<wrap>"),
        ("u64.ge(%done, %n)", "u64.gt(%done, %n)"),
    ] {
        let changed = source.replacen(old, new, 1);
        assert_ne!(changed, source, "{old}");
        assert!(!lower(&changed, "auto", 4).contains("@osir.span.write"), "{old}");
    }
}

#[test]
fn lz4_block_and_span_write_use_inline_copy_without_libc_memcpy() {
    let m = codec();
    let plan = plan_module(&m, PlanOptions::for_target("auto").unwrap().with_cpu_threads(8));
    let ir = emit_llvm_ir(&m, &plan).unwrap();
    assert!(ir.contains("define internal i64 @osir.prefix.v64("), "missing @osir.prefix.v64 helper");
    for fun in ["lz4_encode_block", "lz4_fast_block", "lz4_compat_block"] {
        let body = ir
            .split(&format!("define i64 @{fun}("))
            .nth(1)
            .unwrap()
            .split("\n}")
            .next()
            .unwrap();
        assert!(body.contains("call void @osir.copy.inline("), "{fun} missing inline copy");
        assert!(!body.contains("@llvm.usub.sat.i64("), "{fun} still emits redundant four_bytes bounds check");
        assert!(body.contains(".prep16:") && body.contains(".done16:"), "{fun} missing 16B byte_prefix loop");
        assert!(body.contains("call i64 @osir.prefix.v64("), "{fun} missing @osir.prefix.v64 call");
    }
    let span_write = ir
        .split("define internal i64 @osir.span.write(")
        .nth(1)
        .unwrap()
        .split("\n}")
        .next()
        .unwrap();
    assert!(span_write.contains("call void @osir.copy.inline("));
    assert!(!span_write.contains("@llvm.memcpy"));
    assert!(!span_write.contains("@llvm.memset"));
}

#[test]
fn byte_prefix_16b_edges_match_interpreter() {
    let src = r#"module test.prefix v1
fn lcp<RA, RB>(a: slice<RA, shr, u8<wrap>>, b: slice<RB, shr, u8<wrap>>, off: u64<wrap>, lim: u64<wrap>) -> (u64<wrap>)
{
  %n = theta_while(max = lim, init = 0:u64<wrap>) |%k, %acc| {
    %ia = u64.add<wrap>(off, %k)
    %ib = u64.add<wrap>(off, %k)
    %eq = u8.eq(a[%ia], b[%ib])
    %inc = u64.add<wrap>(%acc, 1:u64<wrap>)
    %nx = select(%eq, %inc, %acc)
    yield (continue = %eq, next = %nx)
  }
  return (%n)
}
"#;
    let m = verify_module(parse_module(src).unwrap()).module;
    let plan = plan_module(&m, PlanOptions::for_target("auto").unwrap().with_cpu_threads(1));
    let ir = emit_llvm_ir(&m, &plan).unwrap();
    assert!(
        ir.contains(".prep16:")
            && ir.contains(".done16:")
            && ir.contains("call i64 @osir.prefix.v64(")
            && ir.contains("define internal i64 @osir.prefix.v64("),
        "missing 16B/64B byte_prefix loop:\n{ir}"
    );
    if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("osir_prefix16_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ll = dir.join("prefix.ll");
    let c = dir.join("driver.c");
    let exe = dir.join("driver");
    fs::write(&ll, &ir).unwrap();
    fs::write(
        &c,
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>
uint64_t lcp(const uint8_t* a, int64_t alen, const uint8_t* b, int64_t blen, uint64_t off, uint64_t lim);
int main(void) {
  uint8_t a[512], b[512];
  const uint64_t lims[] = {0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 87, 88, 89, 151, 152, 153, 215, 216, 217, 300};
  for (int li = 0; li < (int)(sizeof(lims)/sizeof(lims[0])); ++li) {
    uint64_t lim = lims[li];
    for (uint64_t mm = 0; mm <= lim; ++mm) {
      for (int off = 0; off <= 3; off += 3) {
        for (int i = 0; i < 512; ++i) a[i] = b[i] = (uint8_t)(i * 37 + 13);
        if (mm < lim) b[off + mm] ^= 0x40;
        uint64_t got = lcp(a, 512, b, 512, (uint64_t)off, lim);
        if (got != mm) {
          printf("FAIL lim=%llu mm=%llu off=%d got=%llu\n",
                 (unsigned long long)lim, (unsigned long long)mm, off, (unsigned long long)got);
          return 1;
        }
      }
    }
  }
  for (uint64_t mm = 0; mm <= 300; ++mm) {
    for (int i = 0; i < 512; ++i) a[i] = (uint8_t)(i % 10);
    if (mm < 300) a[10 + mm] = (uint8_t)((a[10 + mm] + 1) % 10);
    uint64_t got = lcp(a, 512, a + 10, 502, 0, 300);
    if (got != mm) {
      printf("FAIL overlap mm=%llu got=%llu\n", (unsigned long long)mm, (unsigned long long)got);
      return 1;
    }
  }
  printf("OK\n");
  return 0;
}
"#,
    )
    .unwrap();
    assert!(Command::new("clang").args(["-O2", "-Wno-override-module"]).arg(&ll).arg(&c).arg("-o").arg(&exe).status().unwrap().success());
    let out = Command::new(&exe).output().unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}
