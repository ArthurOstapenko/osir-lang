//! `f16` (IEEE 754 binary16) sin depender de un tipo `f16` de Rust: conversión
//! exacta desde y hacia `f64`, y redondeo al más cercano (empate a par) de cualquier
//! valor `mag · 2^exp2`. Lo comparten el backend (literales `0xH...`) y el intérprete.

/// Bits de `f16` más cercanos a `±mag · 2^exp2` (empate a par). Desborda a `±∞`.
pub fn f16_round(neg: bool, mag: u128, exp2: i32) -> u16 {
    let sign = if neg { 0x8000 } else { 0 };
    if mag == 0 {
        return sign;
    }
    let top = 127 - mag.leading_zeros() as i32; // bit más alto: valor en [2^e, 2^(e+1))
    let e = top + exp2;
    if e > 15 {
        return sign | 0x7c00;
    }
    // Unidad del resultado: 11 bits significativos, o 2^-24 en la zona subnormal.
    let unit = (e - 10).max(-24);
    let shift = unit - exp2;
    let mut r = if shift <= 0 {
        mag << (-shift) as u32
    } else if shift > 128 {
        0
    } else {
        let s = shift as u32;
        let q = if s == 128 { 0 } else { mag >> s };
        let rem = if s == 128 { mag } else { mag & ((1u128 << s) - 1) };
        let half = 1u128 << (s - 1);
        if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
    };
    let mut unit = unit;
    if r == 1 << 11 {
        // El redondeo llevó al siguiente binade.
        r >>= 1;
        unit += 1;
    }
    if r >= 1 << 10 {
        let biased = unit + 25;
        if biased >= 31 {
            return sign | 0x7c00;
        }
        sign | ((biased as u16) << 10) | (r as u16 & 0x3ff)
    } else {
        sign | r as u16
    }
}

/// `f64` -> `f16` con un solo redondeo (como `fptrunc double to half`). Un NaN sigue
/// siendo NaN silencioso con los bits altos de su carga.
pub fn f16_from_f64(x: f64) -> u16 {
    let b = x.to_bits();
    let neg = b >> 63 == 1;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let man = b & ((1u64 << 52) - 1);
    if exp == 0x7ff {
        let sign = if neg { 0x8000 } else { 0 };
        return if man == 0 { sign | 0x7c00 } else { sign | 0x7e00 | ((man >> 42) as u16 & 0x3ff) };
    }
    if exp == 0 {
        return f16_round(neg, man as u128, -1074);
    }
    f16_round(neg, (man | 1 << 52) as u128, exp - 1075)
}

/// Entero -> `f16` con un solo redondeo (como `sitofp`/`uitofp ... to half`).
pub fn f16_from_int(neg: bool, mag: u128) -> u16 {
    f16_round(neg, mag, 0)
}

/// `f16` -> `f64`, exacto.
pub fn f16_to_f64(h: u16) -> f64 {
    let neg = h & 0x8000 != 0;
    let exp = (h >> 10) & 0x1f;
    let man = (h & 0x3ff) as u64;
    let bits = if exp == 31 {
        // ±∞ o NaN (la carga pasa a los bits altos de la mantisa).
        (0x7ffu64 << 52) | (man << 42)
    } else if exp == 0 {
        if man == 0 {
            0
        } else {
            return if neg { -(man as f64) } else { man as f64 } * 2f64.powi(-24);
        }
    } else {
        ((exp as u64 + 1008) << 52) | (man << 42)
    };
    f64::from_bits(bits | if neg { 1 << 63 } else { 0 })
}

/// `fma(a, b, c)` en `f16` con un solo redondeo. Los valores finitos de `f16` son
/// múltiplos de 2^-24 menores que 2^16: `a·b + c` cabe exacto en un `i128`
/// (múltiplo de 2^-48), así que no hay doble redondeo.
pub fn f16_fma(a: u16, b: u16, c: u16) -> u16 {
    let (x, y, z) = (f16_to_f64(a), f16_to_f64(b), f16_to_f64(c));
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return f16_from_f64(x.mul_add(y, z));
    }
    let scaled = |v: f64| (v * 2f64.powi(24)) as i128; // exacto
    let n = scaled(x) * scaled(y) + scaled(z) * (1i128 << 24);
    if n == 0 {
        // Cero exacto: `mul_add` da el signo que fija IEEE.
        return f16_from_f64(x.mul_add(y, z));
    }
    f16_round(n < 0, n.unsigned_abs(), -48)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_f16() {
        for h in 0..=u16::MAX {
            let v = f16_to_f64(h);
            if v.is_nan() {
                assert!(f16_to_f64(f16_from_f64(v)).is_nan());
                continue;
            }
            assert_eq!(f16_from_f64(v), h, "{h:#06x} {v}");
        }
    }

    #[test]
    fn rounds_to_nearest_even() {
        assert_eq!(f16_from_f64(1.0), 0x3c00);
        assert_eq!(f16_from_f64(65504.0), 0x7bff);
        assert_eq!(f16_from_f64(65519.99), 0x7bff);
        assert_eq!(f16_from_f64(65520.0), 0x7c00); // empate: el par es 2^16 -> ∞
        assert_eq!(f16_from_f64(1.0 + 2f64.powi(-11)), 0x3c00); // empate hacia el par
        assert_eq!(f16_from_f64(1.0 + 3.0 * 2f64.powi(-11)), 0x3c02);
        assert_eq!(f16_from_f64(2f64.powi(-25)), 0); // mitad del menor subnormal: par 0
        assert_eq!(f16_from_f64(3.0 * 2f64.powi(-26)), 1);
        assert_eq!(f16_from_f64(-0.0), 0x8000);
        assert_eq!(f16_from_int(false, 2049), 0x6800); // 2049 -> 2048 (empate a par)
        assert_eq!(f16_from_int(true, 70000), 0xfc00);
        // fma con un solo redondeo: a·a - 1 es exacto en f64 y se redondea una vez;
        // redondear antes a·a a f16 pierde los bits bajos.
        let av = 1.0 + 2f64.powi(-6) + 2f64.powi(-10);
        let a = f16_from_f64(av);
        let fused = f16_fma(a, a, 0xbc00);
        assert_eq!(fused, f16_from_f64(av * av - 1.0));
        assert_ne!(fused, f16_from_f64(f16_to_f64(f16_from_f64(av * av)) - 1.0));
        assert_eq!(f16_fma(0x8000, 0x3c00, 0x0000), 0x0000); // -0·1 + 0 = +0
        assert_eq!(f16_fma(0x8000, 0x3c00, 0x8000), 0x8000); // -0·1 + -0 = -0
    }
}
