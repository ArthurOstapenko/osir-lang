//! Mínimo y máximo de `f16` con enteros, para las CPU x86 que no operan en `f16`.
use super::*;

impl Em<'_> {
    /// Compara signo y magnitud como enteros. Los dos ceros son iguales y entre ellos decide el
    /// signo; si alguno es NaN, sale ese NaN sin señal.
    pub(super) fn half_extreme(&mut self, b: &mut Body, op: &str, args: &[&str], ty: TypeExpr) -> V {
        let mut inst = |line: String| {
            let v = self.tmp("hbits");
            emit(b, format!("{v} = {line}"));
            v
        };
        let x = inst(format!("bitcast half {} to i16", args[0]));
        let ax = inst(format!("and i16 {x}, 32767"));
        let y = inst(format!("bitcast half {} to i16", args[1]));
        let ay = inst(format!("and i16 {y}, 32767"));
        let nx = inst(format!("icmp ugt i16 {ax}, 31744"));
        let ny = inst(format!("icmp ugt i16 {ay}, 31744"));
        let nan = inst(format!("or i1 {nx}, {ny}"));
        let mut key = |v: &str, a: &str| {
            let neg = inst(format!("icmp slt i16 {v}, 0"));
            let minus = inst(format!("sub i16 0, {a}"));
            inst(format!("select i1 {neg}, i16 {minus}, i16 {a}"))
        };
        let (kx, ky) = (key(&x, &ax), key(&y, &ay));
        let (cmp, tie) = if op == "min" { ("slt", "or") } else { ("sgt", "and") };
        let c = inst(format!("icmp {cmp} i16 {kx}, {ky}"));
        let same = inst(format!("icmp eq i16 {kx}, {ky}"));
        let zero = inst(format!("{tie} i16 {x}, {y}"));
        let v = inst(format!("select i1 {c}, i16 {x}, i16 {y}"));
        let ordered = inst(format!("select i1 {same}, i16 {zero}, i16 {v}"));
        let payload = inst(format!("select i1 {nx}, i16 {x}, i16 {y}"));
        let quiet = inst(format!("or i16 {payload}, 512"));
        let bits = inst(format!("select i1 {nan}, i16 {quiet}, i16 {ordered}"));
        V::S(inst(format!("bitcast i16 {bits} to half")), ty)
    }
}
