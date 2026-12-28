//! Lo que no es «una cuenta por elemento»: bucles con estado, saltos y escrituras sueltas.
//!
//! Se escribe como un programa corriente y aquí se llevan los testigos de cada memoria. Dentro de
//! un salto o de un bucle nada se adelanta: leer o dividir ahí puede no ser válido fuera.

use super::emite::{Cerrada, Emisor, Hueco};
use super::expr::{Ex, Ty, cte, u, var};
use std::collections::HashMap;

pub struct Guion<'a> {
    pub em: &'a mut Emisor,
    mem: Vec<Hueco>,
    /// Si además lleva el testigo del mundo: hace falta para llamar a funciones con memoria propia.
    mundo: bool,
}

/// Una de las memorias del guion.
#[derive(Clone, Copy)]
pub struct Mem(usize);

impl Emisor {
    /// Ejecuta `f` con esas memorias abiertas para leer y escribir, y las devuelve.
    pub fn guion<T>(&mut self, mem: Vec<Hueco>, f: impl FnOnce(&mut Guion, &[Mem]) -> T) -> (Vec<Hueco>, T) {
        let ms: Vec<Mem> = (0..mem.len()).map(Mem).collect();
        let mut g = Guion { em: self, mem, mundo: false };
        let r = f(&mut g, &ms);
        (g.mem, r)
    }

    /// Como `guion`, y puede llamar a funciones.
    pub fn guion_que_llama<T>(&mut self, mem: Vec<Hueco>, f: impl FnOnce(&mut Guion, &[Mem]) -> T) -> (Vec<Hueco>, T) {
        let ms: Vec<Mem> = (0..mem.len()).map(Mem).collect();
        let mut g = Guion { em: self, mem, mundo: true };
        let r = f(&mut g, &ms);
        (g.mem, r)
    }
}

impl Guion<'_> {
    fn nombra(&mut self, ty: Ty, s: &str) -> Ex {
        let v = var(ty, 0);
        self.em.ata(v, s);
        v
    }

    /// Fija el valor ahora: a partir de aquí no se vuelve a calcular.
    pub fn sea(&mut self, e: Ex) -> Ex {
        self.em.valor(e);
        e
    }

    pub fn lee(&mut self, m: Mem, i: Ex) -> Ex {
        let i = self.em.valor(i);
        let (v, t) = (self.em.nuevo_nombre(), self.em.nuevo_nombre());
        let h = &self.mem[m.0];
        let ty = h.ty;
        let l = format!("({v}, {t}) = load<{}>({}, {i}, {})", h.region, h.nombre, h.tok);
        self.em.linea(&l);
        self.mem[m.0].tok = t;
        self.nombra(ty, &v)
    }

    pub fn pon(&mut self, m: Mem, i: Ex, x: Ex) {
        assert_eq!(x.ty(), self.mem[m.0].ty);
        let (i, x) = (self.em.valor(i), self.em.valor(x));
        let t = self.em.nuevo_nombre();
        let h = &self.mem[m.0];
        let l = format!("{t} = store<{}>({}, {i}, {x}, {})", h.region, h.nombre, h.tok);
        self.em.linea(&l);
        self.mem[m.0].tok = t;
    }

    fn toks(&mut self) -> Vec<String> {
        let mut v: Vec<String> = self.mem.iter().map(|h| h.tok.clone()).collect();
        if self.mundo {
            v.push(self.em.mundo().clone());
        }
        v
    }

    fn pon_tok(&mut self, i: usize, t: &str) {
        match self.mem.get_mut(i) {
            Some(h) => h.tok = t.into(),
            None => *self.em.mundo() = t.into(),
        }
    }

    /// Llama a `c`, que lee unas memorias y escribe otras; de estas, el trozo que empieza donde se
    /// diga y mide lo que se diga. Devuelve el `bool` que da la función, si da alguno.
    pub fn llama(&mut self, c: &Cerrada, sueltos: &[(&str, Ex)], lee: &[(String, Mem)], escribe: &[(String, Mem, Option<(Ex, u64)>)], da: bool) -> Option<Ex> {
        let (mut arg, mut reg): (HashMap<String, String>, HashMap<String, String>) = Default::default();
        for (n, e) in sueltos {
            let v = self.em.valor(*e);
            arg.insert(n.to_string(), v);
        }
        for &z in &c.capturas {
            arg.insert(format!("c{z}"), self.em.nombre_trozo(z));
            reg.insert(format!("RC{z}"), self.em.region_trozo(z));
        }
        for (n, m) in lee {
            arg.insert(n.clone(), self.mem[m.0].nombre.clone());
            reg.insert(format!("R{n}"), self.mem[m.0].region.clone());
        }
        for (n, m, trozo) in escribe {
            let mut x = self.mem[m.0].nombre.clone();
            if let Some((i, ancho)) = trozo {
                let i = self.em.valor(*i);
                let s = self.em.nuevo_nombre();
                self.em.linea(&format!("{s} = slice.sub({x}, {i}, {ancho}:u64<wrap>)"));
                x = s;
            }
            arg.insert(n.clone(), x);
            arg.insert(format!("s_{n}"), self.mem[m.0].tok.clone());
            reg.insert(format!("R{n}"), self.mem[m.0].region.clone());
        }
        arg.insert("wo".into(), self.em.mundo().clone());
        let bien = |v: &[String], m: &HashMap<String, String>| v.iter().map(|n| m.get(n).unwrap_or_else(|| panic!("falta {n}")).clone()).collect::<Vec<_>>().join(", ");
        let (r, a) = (bien(&c.regiones, &reg), bien(&c.params, &arg));
        let suelto = da.then(|| self.em.nuevo_nombre());
        let mut dev: Vec<String> = suelto.iter().cloned().collect();
        for (_, m, _) in escribe {
            let t = self.em.nuevo_nombre();
            dev.push(t.clone());
            self.mem[m.0].tok = t;
        }
        let w = self.em.nuevo_nombre();
        dev.push(w.clone());
        *self.em.mundo() = w;
        let mut presta = String::new();
        if !lee.is_empty() {
            presta = format!(" lend({})", lee.iter().map(|(_, m)| self.mem[m.0].tok.clone()).collect::<Vec<_>>().join(", "));
            for (_, m) in lee {
                let t = self.em.nuevo_nombre();
                dev.push(t.clone());
                self.mem[m.0].tok = t;
            }
        }
        let dev = if dev.len() == 1 { dev[0].clone() } else { format!("({})", dev.join(", ")) };
        let r = if r.is_empty() { "<>".to_string() } else { format!("<{r}>") };
        self.em.linea(&format!("{dev} = call {}{r}({a}){presta}", c.nombre));
        suelto.map(|s| self.nombra(Ty::Bool, &s))
    }

    /// Rellena la memoria entera con `t`.
    pub fn llena(&mut self, m: Mem, t: &super::emite::Tensor) {
        self.em.llena(&mut self.mem[m.0], t);
    }

    /// Rellena la memoria con lo que diga `f` para cada posición.
    pub fn rellena(&mut self, m: Mem, f: impl FnOnce(Ex) -> Ex) {
        let h = &mut self.mem[m.0];
        let i = if h.n == 1 { u(0) } else { var(Ty::U64, h.n) };
        self.em.llena_en(h, i, f(i));
    }

    /// La suma de todo lo que hay en la memoria, con el contrato del modelo.
    pub fn suma(&mut self, m: Mem) -> Ex {
        let (v, t, i) = (self.em.nuevo_nombre(), self.em.nuevo_nombre(), self.em.nuevo_nombre());
        let h = &self.mem[m.0];
        let ty = self.em.tipo(h.ty);
        let cero = if h.ty.flotante() { "0.0" } else { "0" };
        let l = format!("({v}, {t}) = fold<+, {ty}>(0:u64<wrap>..{}:u64<wrap>, init = {cero}:{ty}) lend({}) |{i}| {{\n    yield ({}[{i}])\n  }}", h.n, h.tok, h.nombre);
        let de = h.ty;
        self.em.linea(&l);
        self.mem[m.0].tok = t;
        self.nombra(de, &v)
    }

    /// `b = a`.
    pub fn copia(&mut self, a: Mem, b: Mem) {
        let ty = self.mem[a.0].ty;
        let f = format!("onnx_copia_{}", ty.corto());
        self.em.plantilla(&f, |em| {
            let t = em.tipo(ty);
            format!("fn {f}<RX, RY>(x: slice<RX, shr, {t}>, y: slice<RY, mut, {t}>, s: st<RY>) -> (s': st<RY>)\nwhere disjoint(RX, RY), len(x) == len(y)\n{{\n  %s = par_for<RY>(out = (y, s)) |%i| {{\n    yield x[%i]\n  }}\n  return (%s)\n}}\n")
        });
        let (ta, tb) = (self.em.nuevo_nombre(), self.em.nuevo_nombre());
        let (x, y) = (&self.mem[a.0], &self.mem[b.0]);
        let l = format!("({tb}, {ta}) = call {f}<{}, {}>({}, {}, {}) lend({})", x.region, y.region, x.nombre, y.nombre, y.tok, x.tok);
        self.em.linea(&l);
        self.mem[a.0].tok = ta;
        self.mem[b.0].tok = tb;
    }

    fn pon_toks(&mut self, t: &[String]) {
        for (i, t) in t.iter().enumerate() {
            self.pon_tok(i, t);
        }
    }

    /// Hace una de las dos cosas. Las dos dan los mismos valores.
    pub fn si(&mut self, c: Ex, a: impl FnOnce(&mut Self) -> Vec<Ex>, b: impl FnOnce(&mut Self) -> Vec<Ex>) -> Vec<Ex> {
        if let Some(c) = c.cte() {
            return if c != 0 { a(self) } else { b(self) };
        }
        let c = self.em.valor(c);
        let antes = self.toks();
        let rama = |g: &mut Self, f: Box<dyn FnOnce(&mut Self) -> Vec<Ex> + '_>| {
            g.pon_toks(&antes);
            g.em.entra();
            let r = f(g);
            let v: Vec<String> = r.iter().map(|&e| g.em.valor(e)).collect();
            let t = g.toks();
            (g.em.sale(), v, t, r)
        };
        let (ta, va, ka, ra) = rama(self, Box::new(a));
        let (tb, vb, kb, rb) = rama(self, Box::new(b));
        assert_eq!(ra.iter().map(|e| e.ty()).collect::<Vec<_>>(), rb.iter().map(|e| e.ty()).collect::<Vec<_>>());
        let cambia: Vec<usize> = (0..antes.len()).filter(|&i| ka[i] != antes[i] || kb[i] != antes[i]).collect();
        let da = |v: Vec<String>, k: &[String]| {
            let v: Vec<String> = v.into_iter().chain(cambia.iter().map(|&i| k[i].clone())).collect();
            if v.len() == 1 { v[0].clone() } else { format!("({})", v.join(", ")) }
        };
        let (ya, yb) = (da(va, &ka), da(vb, &kb));
        let s: Vec<String> = (0..ra.len() + cambia.len()).map(|_| self.em.nuevo_nombre()).collect();
        if s.is_empty() {
            self.pon_toks(&antes);
            return vec![];
        }
        let izq = if s.len() == 1 { s[0].clone() } else { format!("({})", s.join(", ")) };
        self.em.linea(&format!("{izq} = gamma({c}, then = {{"));
        self.em.pega(&ta);
        self.em.linea(&format!("  yield {ya}"));
        self.em.linea("}, else = {");
        self.em.pega(&tb);
        self.em.linea(&format!("  yield {yb}"));
        self.em.linea("})");
        self.pon_toks(&antes);
        for (j, &i) in cambia.iter().enumerate() {
            self.pon_tok(i, &s[ra.len() + j]);
        }
        ra.iter().zip(&s).map(|(e, s)| self.nombra(e.ty(), s)).collect()
    }

    /// Repite como mucho `max` veces, mientras el cuerpo diga que sigue.
    pub fn mientras(&mut self, max: Ex, ini: &[Ex], f: impl FnOnce(&mut Self, Ex, &[Ex]) -> (Ex, Vec<Ex>)) -> Vec<Ex> {
        // Con un tope conocido, el contador no llega a él: las cuentas de dentro se simplifican.
        let cota = max.cte().map_or(0, |n| n as u64);
        let max = self.em.valor(max);
        let mut vi: Vec<String> = ini.iter().map(|&e| self.em.valor(e)).collect();
        vi.extend(self.toks());
        assert!(!vi.is_empty(), "un bucle que no hace nada");
        let k = self.em.nuevo_nombre();
        let dentro: Vec<String> = vi.iter().map(|_| self.em.nuevo_nombre()).collect();
        self.em.entra();
        self.pon_toks(&dentro[ini.len()..]);
        let kv = var(Ty::U64, cota);
        self.em.ata(kv, &k);
        let est: Vec<Ex> = ini.iter().zip(&dentro).map(|(e, s)| self.nombra(e.ty(), s)).collect();
        let (sigue, nuevos) = f(self, kv, &est);
        assert_eq!(nuevos.len(), ini.len());
        let sigue = self.em.valor(sigue);
        let mut vn: Vec<String> = nuevos.iter().map(|&e| self.em.valor(e)).collect();
        vn.extend(self.toks());
        let cuerpo = self.em.sale();
        let s: Vec<String> = vi.iter().map(|_| self.em.nuevo_nombre()).collect();
        let (izq, init, args, da) = if vi.len() == 1 {
            (s[0].clone(), vi[0].clone(), dentro[0].clone(), format!("next_acc = {}", vn[0]))
        } else {
            let da: Vec<String> = dentro.iter().zip(&vn).map(|(d, v)| format!("next_{} = {v}", &d[1..])).collect();
            (format!("({})", s.join(", ")), format!("({})", vi.join(", ")), format!("({})", dentro.join(", ")), da.join(", "))
        };
        self.em.linea(&format!("{izq} = theta_while(max = {max}, init = {init}) |{k}, {args}| {{"));
        self.em.pega(&cuerpo);
        self.em.linea(&format!("  yield (continue = {sigue}, {da})"));
        self.em.linea("}");
        self.pon_toks(&s[ini.len()..]);
        ini.iter().zip(&s).map(|(e, s)| self.nombra(e.ty(), s)).collect()
    }

    /// Repite `n` veces.
    pub fn veces(&mut self, n: Ex, ini: &[Ex], f: impl FnOnce(&mut Self, Ex, &[Ex]) -> Vec<Ex>) -> Vec<Ex> {
        self.mientras(n, ini, |g, k, e| (cte(Ty::Bool, 1), f(g, k, e)))
    }

    /// Reparte la memoria `m` en `filas` trozos iguales y trabaja en cada uno por separado: no
    /// dependen entre sí y pueden ir en hilos distintos.
    pub fn por_filas(&mut self, m: Mem, filas: u64, f: impl FnOnce(&mut Self, Ex, Mem)) {
        let ancho = self.mem[m.0].n / filas;
        if filas == 1 {
            return f(self, u(0), m);
        }
        let z = self.em.numero();
        let (vj, b, sb) = (self.em.nuevo_nombre(), self.em.nuevo_nombre(), self.em.nuevo_nombre());
        let h = &self.mem[m.0];
        let cab = format!("par_blocks<{} -> B{z}>(count = {filas}:u64<wrap>, out = ({}, {}, {ancho}:u64<wrap>)) |{vj}, ({b}, {sb})| {{", h.region, h.nombre, h.tok);
        let trozo = Hueco { ty: h.ty, n: ancho, nombre: b, region: format!("B{z}"), tok: sb, salida: None };
        self.em.entra();
        let j = var(Ty::U64, filas);
        self.em.ata(j, &vj);
        // Dentro solo se ve su trozo.
        let fuera = std::mem::replace(&mut self.mem, vec![trozo]);
        f(self, j, Mem(0));
        let t = self.mem[0].tok.clone();
        self.mem = fuera;
        self.em.linea(&format!("yield {t}"));
        let c = self.em.sale();
        let s = self.em.nuevo_nombre();
        self.em.linea(&format!("{s} = {cab}"));
        self.em.pega(&c);
        self.em.linea("}");
        self.mem[m.0].tok = s;
    }
}
