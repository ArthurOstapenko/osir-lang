//! Lo que se hace con el bytecode antes de traducirlo. Trabaja en una copia: `ayuda` sigue usando el
//! original, así que los registros que ella toca no cambian de nombre.
use super::*;
use crate::Param;

/// Una fila de bits por registro.
struct Bits {
    ancho: usize,
    v: Vec<u64>,
}

impl Bits {
    fn nuevo(filas: usize, n: usize) -> Bits {
        let ancho = n.div_ceil(64);
        Bits { ancho, v: vec![0; filas * ancho] }
    }
    fn hay(&self, f: usize, x: usize) -> bool {
        self.v[f * self.ancho + x / 64] >> (x % 64) & 1 != 0
    }
    fn pon(&mut self, f: usize, x: usize, si: bool) {
        let (p, b) = (&mut self.v[f * self.ancho + x / 64], 1 << (x % 64));
        if si { *p |= b } else { *p &= !b }
    }
    /// Añade los de la fila `de`; dice si faltaba alguno.
    fn suma(&mut self, f: usize, de: usize) -> bool {
        let mut nuevo = false;
        for k in 0..self.ancho {
            let y = self.v[de * self.ancho + k];
            let x = &mut self.v[f * self.ancho + k];
            nuevo |= y & !*x != 0;
            *x |= y;
        }
        nuevo
    }
    fn vacia(&mut self, f: usize) {
        self.v[f * self.ancho..][..self.ancho].fill(0);
    }
}

/// Por encima de esto, buscar qué copias sobran tarda más de lo que ahorra.
const MUCHOS: usize = 3000;

impl<M: Maquina> Traduce<'_, M> {
    /// Quita las copias entre dos registros que nunca valen cosas distintas a la vez: pasan a ser el
    /// mismo. Son sobre todo las del final de un bucle y las de las ramas.
    pub(super) fn junta_copias(&mut self) {
        let (p, n, regs) = (self.p, self.cod.len(), self.p.regs);
        let copia = |i: &Ins| i.cod == Cod::Mueve && i.d != i.a;
        if regs > MUCHOS || !self.cod.iter().any(copia) {
            return;
        }
        // Las constantes no se juntan con nada. Lo que toca `ayuda`, los argumentos y lo que se
        // devuelve conservan su nombre.
        let mut suyo = vec![false; regs];
        p.retornos.iter().for_each(|r| suyo[r.0 as usize] = true);
        p.params.iter().filter(|x| matches!(x.0, Param::Escalar { .. })).for_each(|x| suyo[x.1 as usize] = true);
        let mut flotante = vec![0i32; regs];
        let (mut lee, mut pone, mut donde) = (vec![], vec![], vec![(0, 0)]);
        for j in 0..n {
            self.usos(j, |x, u| {
                let x = x as usize;
                if x >= regs {
                    return;
                }
                match u {
                    Lee(_) | LeeCasa => lee.push(x),
                    Pone(_) | PoneCasa => pone.push(x),
                }
                suyo[x] |= matches!(u, LeeCasa | PoneCasa);
                match u {
                    Lee(FLO) | Pone(FLO) => flotante[x] += 1,
                    Lee(ENT) | Pone(ENT) => flotante[x] -= 1,
                    _ => {}
                }
            });
            if self.cod[j].cod == Cod::Fin {
                lee.extend(p.retornos.iter().map(|r| r.0 as usize));
            }
            donde.push((lee.len(), pone.len()));
        }
        // Qué hace falta después de cada instrucción, de atrás adelante. La fila 0 es la de ahora y
        // las demás, las de los sitios a los que se salta.
        let mut fila = vec![0; n + 1];
        let mut filas = 1;
        for i in self.cod.iter().filter(|i| i.salta()) {
            if fila[i.k as usize] == 0 {
                fila[i.k as usize] = filas;
                filas += 1;
            }
        }
        let mut vive = Bits::nuevo(filas, regs);
        let mut choca = Bits::nuevo(regs, regs);
        let (mut cambia, mut ultima) = (true, false);
        while !ultima {
            ultima = !cambia;
            cambia = false;
            vive.vacia(0);
            for j in (0..n).rev() {
                let i = &self.cod[j];
                if let Cod::Fin | Cod::Atrapa | Cod::Salta = i.cod {
                    vive.vacia(0);
                }
                if i.salta() {
                    vive.suma(0, fila[i.k as usize]);
                }
                for &x in &pone[donde[j].1..donde[j + 1].1] {
                    if ultima {
                        // Recién copiado vale lo mismo que el original: eso no es chocar.
                        let igual = (copia(i) && vive.hay(0, i.a as usize)).then_some(i.a as usize);
                        if let Some(a) = igual {
                            vive.pon(0, a, false);
                        }
                        let f = x * choca.ancho;
                        choca.v[f..][..vive.ancho].iter_mut().zip(&vive.v[..vive.ancho]).for_each(|(c, v)| *c |= v);
                        if let Some(a) = igual {
                            vive.pon(0, a, true);
                        }
                    }
                    vive.pon(0, x, false);
                }
                for &x in &lee[donde[j].0..donde[j + 1].0] {
                    vive.pon(0, x, true);
                }
                if fila[j] > 0 {
                    cambia |= vive.suma(fila[j], 0);
                }
            }
        }
        // Lo que ya vale algo al empezar.
        (0..regs).filter(|&x| vive.hay(0, x)).for_each(|x| suyo[x] = true);

        // Primero las de los bucles de más adentro, que son las que más se hacen.
        let mut orden: Vec<(i32, usize)> = vec![];
        let mut hondo = vec![0i32; n + 1];
        for (j, i) in self.cod.iter().enumerate().filter(|(j, i)| i.salta() && i.k as usize <= *j) {
            hondo[i.k as usize] += 1;
            hondo[j + 1] -= 1;
        }
        let mut h = 0;
        for (j, i) in self.cod.iter().enumerate() {
            h += hondo[j];
            if copia(i) && self.fijo[i.a as usize].is_none() && self.fijo[i.d as usize].is_none() {
                orden.push((-h, j));
            }
        }
        orden.sort_unstable();
        let mut es: Vec<u16> = (0..regs as u16).collect();
        fn quien(es: &mut [u16], mut x: u16) -> u16 {
            while es[x as usize] != x {
                es[x as usize] = es[es[x as usize] as usize];
                x = es[x as usize];
            }
            x
        }
        for (_, j) in orden {
            let (d, a) = (quien(&mut es, self.cod[j].d) as usize, quien(&mut es, self.cod[j].a) as usize);
            let (queda, se_va) = if suyo[a] { (a, d) } else { (d, a) };
            let distintos = flotante[a].signum() * flotante[d].signum() < 0;
            if a == d || suyo[se_va] || distintos || choca.hay(a, d) || choca.hay(d, a) {
                continue;
            }
            choca.suma(queda, se_va);
            (0..regs).filter(|&y| choca.hay(y, se_va)).collect::<Vec<_>>().into_iter().for_each(|y| choca.pon(y, queda, true));
            flotante[queda] += flotante[se_va];
            es[se_va] = queda as u16;
        }
        if let Some(b) = self.bucle {
            let f = fila[b];
            self.nombres = (0..regs as u16).filter(|&y| vive.hay(f, y as usize)).map(|y| (y, quien(&mut es, y))).filter(|(y, x)| x != y).collect();
        }
        for i in self.cod.iter_mut() {
            use Cod::*;
            // En las demás, `b` y `d` son registros; estas llevan ahí una vista.
            let (b, d) = match i.cod {
                LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | LeePalabra | Longitud => (false, true),
                Pon8 | Pon16 | Pon32 | Pon64 | PonPalabra => (false, true),
                Parte => (false, false),
                Reserva | Mira | Bloque | Es | Nativa | Tantea | Acaba => continue,
                _ => (true, true),
            };
            i.a = quien(&mut es, i.a);
            i.c = quien(&mut es, i.c);
            if b {
                i.b = quien(&mut es, i.b);
            }
            if d {
                i.d = quien(&mut es, i.d);
            }
            if i.cod == Mueve && i.d == i.a {
                i.cod = Nada;
            }
        }
    }

    /// Apunta los accesos `x[i]` de un bucle que va hasta `len(x)`: no hace falta comprobarlos.
    pub(super) fn acota_indices(&mut self) {
        let (n, regs) = (self.cod.len(), self.p.regs);
        let bucles: Vec<(usize, usize)> = (0..n).filter(|&j| self.cod[j].cod == Cod::Repite).map(|j| (self.cod[j].k as usize, j)).collect();
        if bucles.is_empty() {
            return;
        }
        // Dónde se escribe cada valor, por orden.
        let mut pone: Vec<(Valor, usize)> = vec![];
        for j in 0..n {
            self.usos(j, |x, u| {
                if let Pone(_) | PoneCasa = u {
                    pone.push((x, j));
                }
            });
        }
        pone.sort_unstable();
        let escrituras = |x: Valor| {
            let k = pone.partition_point(|y| y.0 < x);
            pone[k..].iter().take_while(move |y| y.0 == x).map(|y| y.1)
        };
        // La vista de la que un registro es la longitud, si no puede ser otra cosa.
        let vista = |x: u16| {
            let mut e = escrituras(x as Valor);
            let (w, None) = (e.next()?, e.next()) else { return None };
            let i = &self.cod[w];
            let v = self.vp(i.b);
            let quieta = || escrituras(v).all(|y| y < w) && escrituras(v).count() <= 1;
            (i.cod == Cod::Longitud && quieta()).then_some((i.b, w))
        };
        // Al empezar se comprueba que algunas longitudes son iguales.
        let mut iguales: Vec<(u16, u16)> = vec![];
        for i in &self.cod {
            match i.cod {
                Cod::SiNoIgual if self.cod.get(i.k as usize).is_some_and(|x| x.cod == Cod::Atrapa) => iguales.push((i.a, i.b)),
                _ if i.salta() && self.cod.get(i.k as usize).is_none_or(|x| x.cod != Cod::Atrapa) => break,
                Cod::Longitud | Cod::Mueve | Cod::Nada => {}
                _ if i.salta() => {}
                _ if i.corta() || i.cod == Cod::Fin => break,
                _ => {}
            }
        }
        let vistas: Vec<Option<(u16, u16)>> = iguales.iter().map(|&(a, b)| Some((vista(a)?.0, vista(b)?.0))).collect();
        let mut dentro = vec![false; n];
        for (t, j) in bucles {
            let (i, tope) = (self.cod[j].d, self.cod[j].b);
            let entra = t > 0 && matches!(self.cod[t - 1], Ins { cod: Cod::SiNoMenorU, a, b, .. } if a == i && b == tope);
            let en_bucle = |x: Valor| escrituras(x).filter(|w| (t..=j).contains(w)).count();
            if !entra || en_bucle(i as Valor) != 1 || en_bucle(tope as Valor) != 0 {
                continue;
            }
            let Some((v, w)) = vista(tope) else { continue };
            if w >= t || (tope as usize) >= regs {
                continue;
            }
            // Se entra en el bucle solo por arriba.
            if self.cod.iter().enumerate().any(|(q, x)| x.salta() && (t..=j).contains(&(x.k as usize)) && !(t..=j).contains(&q)) {
                continue;
            }
            let misma = |u: u16| {
                u == v || vistas.iter().flatten().any(|&(a, b)| (a, b) == (u, v) || (b, a) == (u, v))
            };
            for (x, d) in self.cod[t..j].iter().zip(&mut dentro[t..j]) {
                use Cod::*;
                if let LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | Pon8 | Pon16 | Pon32 | Pon64 = x.cod
                    && (x.a == i && self.fijo[x.c as usize] == Some(0) || x.c == i && self.fijo[x.a as usize] == Some(0))
                    && misma(x.b)
                {
                    *d = true;
                }
            }
        }
        self.dentro = dentro;
    }
}
