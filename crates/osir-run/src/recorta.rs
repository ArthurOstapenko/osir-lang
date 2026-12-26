//! Junta instrucciones del bytecode y quita las que sobran. No cambia ningún resultado:
//! solo mueve un cálculo a la instrucción que lo usa, si es la única y sus operandos no
//! han cambiado por el camino.
use crate::maquina::{Cod, Ins};
use std::collections::HashMap;

pub struct Uso {
    pub lecturas: Vec<u32>,
    pub escrituras: Vec<u32>,
}

/// `marcas[i]` es la posición a la que salta la marca `i`; los saltos llevan la marca en
/// `k`. `uso`: lo que se lee y se escribe desde fuera del bytecode. `fijo`: los registros que
/// valen siempre lo mismo. `pura(i)`: la operación `i` de `Llama` no atrapa. Deja los saltos
/// con su posición final.
pub fn recorta(
    cod: &mut Vec<Ins>,
    marcas: &mut [usize],
    mut uso: Uso,
    fijo: &HashMap<u16, u64>,
    pura: impl Fn(i32) -> bool,
) {
    for i in cod.iter() {
        for r in i.lee() {
            uso.lecturas[r as usize] += 1;
        }
        if let Some(r) = i.escribe() {
            uso.escrituras[r as usize] += 1;
        }
    }
    let mut empieza = vec![false; cod.len() + 1];
    for &m in marcas.iter() {
        empieza[m] = true;
    }
    for (j, i) in cod.iter().enumerate() {
        if i.corta() {
            empieza[j + 1] = true;
        }
    }
    // Instrucción del mismo tramo recto que calcula `r` para `j`, si nadie más la usa.
    let unica = |cod: &[Ins], uso: &Uso, j: usize, r: u16| -> Option<usize> {
        if uso.lecturas[r as usize] != 1 || uso.escrituras[r as usize] != 1 {
            return None;
        }
        let mut p = j;
        while !empieza[p] && p > 0 {
            p -= 1;
            if cod[p].escribe() == Some(r) {
                return Some(p);
            }
        }
        None
    };
    let quita = |cod: &mut [Ins], uso: &mut Uso, i: usize| {
        for r in cod[i].lee() {
            uso.lecturas[r as usize] -= 1;
        }
        if let Some(r) = cod[i].escribe() {
            uso.escrituras[r as usize] -= 1;
        }
        cod[i].cod = Cod::Nada;
    };
    let pon = |cod: &mut [Ins], uso: &mut Uso, j: usize, nueva: Ins| {
        quita(cod, uso, j);
        for r in nueva.lee() {
            uso.lecturas[r as usize] += 1;
        }
        if let Some(r) = nueva.escribe() {
            uso.escrituras[r as usize] += 1;
        }
        cod[j] = nueva;
    };
    // `i` desaparece y `j` pasa a ser `nueva`.
    let cambia = |cod: &mut [Ins], uso: &mut Uso, i: usize, j: usize, nueva: Ins| {
        quita(cod, uso, i);
        pon(cod, uso, j, nueva);
    };

    for j in 0..cod.len() {
        use Cod::*;
        let x = cod[j];
        match x.cod {
            LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | Pon8 | Pon16 | Pon32 | Pon64 if x.c == 0 => {
                if let Some(i) = unica(cod, &uso, j, x.a)
                    && cod[i].cod == Add64
                    && quieto(cod, i, j, cod[i].a)
                    && quieto(cod, i, j, cod[i].b)
                {
                    let (a, c) = (cod[i].a, cod[i].b);
                    cambia(cod, &mut uso, i, j, Ins { a, c, ..x });
                }
            }
            Add64 | Add32 | AddF32 | AddF64 => {
                let (mul, junta) = match x.cod {
                    Add64 => (Mul64, MulAdd64),
                    Add32 => (Mul32, MulAdd32),
                    AddF32 => (MulF32, MulAddF32),
                    _ => (MulF64, MulAddF64),
                };
                for (t, otro) in [(x.b, x.a), (x.a, x.b)] {
                    if let Some(i) = unica(cod, &uso, j, t)
                        && cod[i].cod == mul
                        && quieto(cod, i, j, cod[i].a)
                        && quieto(cod, i, j, cod[i].b)
                    {
                        let (a, b) = (cod[i].a, cod[i].b);
                        cambia(cod, &mut uso, i, j, Ins { cod: junta, a, b, c: otro, ..x });
                        break;
                    }
                }
            }
            SiNo => {
                if let Some(i) = unica(cod, &uso, j, x.a)
                    && let Some(salto) = match cod[i].cod {
                        Igual => Some(SiNoIgual),
                        Distinto => Some(SiNoDistinto),
                        MenorU => Some(SiNoMenorU),
                        MenorIgualU => Some(SiNoMenorIgualU),
                        MenorS => Some(SiNoMenorS),
                        MenorIgualS => Some(SiNoMenorIgualS),
                        _ => None,
                    }
                    && quieto(cod, i, j, cod[i].a)
                    && quieto(cod, i, j, cod[i].b)
                {
                    let (a, b) = (cod[i].a, cod[i].b);
                    cambia(cod, &mut uso, i, j, Ins { cod: salto, a, b, ..x });
                }
            }
            Mueve => {
                // El cálculo escribe directamente en el destino de la copia.
                if let Some(i) = unica(cod, &uso, j, x.a)
                    && cod[i + 1..j].iter().all(|y| y.escribe() != Some(x.d) && y.lee().all(|r| r != x.d))
                {
                    let nueva = Ins { d: x.d, ..cod[i] };
                    quita(cod, &mut uso, j);
                    uso.escrituras[x.a as usize] -= 1;
                    uso.escrituras[x.d as usize] += 1;
                    cod[i] = nueva;
                }
            }
            _ => {}
        }
        // Con los índices ya fundidos.
        let palabra = match cod[j].cod {
            Or => lee_palabra(cod, j, fijo, |j, r| unica(cod, &uso, j, r)),
            Pon8 if j >= 7 && !empieza[j - 6..=j].contains(&true) => {
                pon_palabra(cod, j, fijo, |j, r| unica(cod, &uso, j, r))
            }
            _ => None,
        };
        if let Some((sobran, nueva)) = palabra {
            sobran.into_iter().for_each(|i| quita(cod, &mut uso, i));
            pon(cod, &mut uso, j, nueva);
        }
    }
    for j in (0..cod.len()).rev() {
        let x = cod[j];
        if x.escribe().is_some_and(|r| uso.lecturas[r as usize] == 0)
            && (x.pura() || x.cod == Cod::Llama && pura(x.k))
        {
            quita(cod, &mut uso, j);
        }
    }

    let mut nueva = vec![0usize; cod.len() + 1];
    let mut n = 0;
    for (j, i) in cod.iter().enumerate() {
        nueva[j] = n;
        n += (i.cod != Cod::Nada) as usize;
    }
    nueva[cod.len()] = n;
    for m in marcas.iter_mut() {
        *m = nueva[*m];
    }
    cod.retain(|i| i.cod != Cod::Nada);
    for i in cod.iter_mut().filter(|i| i.salta()) {
        i.k = marcas[i.k as usize] as i32;
    }
}

/// Nadie escribe `r` entre `i` y `j`.
fn quieto(cod: &[Ins], i: usize, j: usize, r: u16) -> bool {
    cod[i + 1..j].iter().all(|x| x.escribe() != Some(r))
}

/// Dónde está un elemento: la vista, el registro que se suma y el desplazamiento fijo.
fn sitio(i: &Ins, fijo: &HashMap<u16, u64>) -> Option<(u16, u16, u64)> {
    match fijo.get(&i.a) {
        Some(&n) => Some((i.b, i.c, n)),
        None => fijo.get(&i.c).map(|&n| (i.b, i.a, n)),
    }
}

/// Las instrucciones que sobran y la que queda en su lugar.
type Junta = Option<(Vec<usize>, Ins)>;

/// Un `Or` que junta ocho bytes seguidos, cada uno desplazado a su sitio, es una lectura de
/// ocho bytes. `unica(j, r)`: quien calcula `r` para `j`, si nadie más lo usa.
fn lee_palabra(cod: &[Ins], j: usize, fijo: &HashMap<u16, u64>, unica: impl Fn(usize, u16) -> Option<usize>) -> Junta {
    let mut bytes = [None; 8];
    let mut sobran = vec![];
    let mut quedan = vec![cod[j].a, cod[j].b];
    while let Some(r) = quedan.pop() {
        let mut p = unica(j, r)?;
        sobran.push(p);
        let mut n = 0;
        match cod[p].cod {
            Cod::Or => {
                quedan.extend([cod[p].a, cod[p].b]);
                continue;
            }
            Cod::Shl64 => {
                n = *fijo.get(&cod[p].b)?;
                p = unica(j, cod[p].a)?;
                sobran.push(p);
            }
            _ => {}
        }
        if cod[p].cod != Cod::LeeU8 || n % 8 != 0 || bytes.get_mut(n as usize / 8)?.replace(p).is_some() {
            return None;
        }
    }
    let primero = bytes[0]?;
    let (v, r, n) = sitio(&cod[primero], fijo)?;
    let seguidos = |k: usize| bytes[k].is_some_and(|p| sitio(&cod[p], fijo) == n.checked_add(k as u64).map(|n| (v, r, n)));
    // Leer más tarde da lo mismo si entre medias no se escribe en memoria ni se cambia la
    // vista, y si lo único que puede atrapar es otra lectura.
    let pasa = |x: &Ins| match x.cod {
        Cod::Nada | Cod::LeeU8 | Cod::Lee64 | Cod::LeePalabra => true,
        Cod::Parte => x.d != v,
        _ => x.pura(),
    };
    let i = *sobran.iter().min()?;
    if (0..8).all(seguidos) && quieto(cod, i, j, r) && cod[i..j].iter().all(pasa) {
        Some((sobran, Ins { cod: Cod::LeePalabra, d: cod[j].d, ..cod[primero] }))
    } else {
        None
    }
}

/// Ocho `Pon8` seguidos que reparten los bytes de un registro son una escritura de ocho bytes.
fn pon_palabra(cod: &[Ins], j: usize, fijo: &HashMap<u16, u64>, unica: impl Fn(usize, u16) -> Option<usize>) -> Junta {
    let grupo = j - 7..j + 1;
    if cod[grupo.clone()].iter().any(|x| x.cod != Cod::Pon8) {
        return None;
    }
    let sitios: Vec<_> = grupo.clone().map(|q| sitio(&cod[q], fijo)).collect::<Option<_>>()?;
    let primero = (0..8).min_by_key(|&q| sitios[q].2)?;
    let (v, r, n) = sitios[primero];
    let mut hay = [false; 8];
    let mut sobran: Vec<_> = grupo.clone().take(7).collect();
    let mut palabra = None;
    for (q, s) in grupo.zip(&sitios) {
        let k = s.2 - n;
        if (s.0, s.1) != (v, r) || std::mem::replace(hay.get_mut(usize::try_from(k).ok()?)?, true) {
            return None;
        }
        // El byte `k` de `x` es `(x >> 8k) & 255`.
        let m = unica(q, cod[q].d)?;
        if cod[m].cod != Cod::And || fijo.get(&cod[m].b) != Some(&255) {
            return None;
        }
        sobran.push(m);
        let mut x = cod[m].a;
        if k > 0 {
            let h = unica(m, x)?;
            if cod[h].cod != Cod::Shr64 || fijo.get(&cod[h].b) != Some(&(8 * k)) {
                return None;
            }
            sobran.push(h);
            x = cod[h].a;
        }
        if *palabra.get_or_insert(x) != x {
            return None;
        }
    }
    let x = palabra?;
    if !quieto(cod, *sobran.iter().min()?, j, x) {
        return None;
    }
    Some((sobran, Ins { cod: Cod::PonPalabra, d: x, ..cod[j - 7 + primero] }))
}
