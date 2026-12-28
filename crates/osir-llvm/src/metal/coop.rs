//! Productos de matrices con los núcleos tensor de NVIDIA, desde los registros.
//!
//! Un `par_for` con `t = e / n` y `o = e % n` cuyo cuerpo suma productos de algo que depende de `o` (los pesos) por algo que
//! depende de `t` (la entrada) se puede hacer por teselas: un warp lleva 16·F filas de pesos y 8·V de entrada, y cada
//! instrucción `mma` suma 16×8 productos sobre 16, 32 o 64 columnas. Aquí se decide si un cuerpo tiene esa forma y se
//! escribe su kernel. No se mira qué función es ni cómo desempaqueta sus datos:
//!
//! - [`simbolico`] ejecuta el cuerpo con cada columna y dice de qué bit de memoria sale cada bit de los dos factores.
//! - [`reparto`] elige qué columnas pone cada hilo y con qué lecturas de 16 bytes y qué cuentas forma sus registros. Un factor
//!   de más bits de los que admite la instrucción va en varios planos.
//! - [`formas`] dice cuántas filas lleva cada warp y qué warps van juntos en un bloque.
//!
//! **Qué es exacto.** Una suma de enteros `wrap` da los mismos bits en cualquier orden: los productos de enteros son los del
//! cuerpo elemento a elemento, y lo que va alrededor (la escala de cada grupo, la suma de los grupos) lo traduce
//! [`KernelBuilder`] tal cual, en el mismo orden. Los reales piden `approx`: la instrucción suma en un orden que NVIDIA no
//! fija, y un f32 entra como suma de números de 16 bits, tantos como pida el error admitido. Partido así, un infinito puede
//! acabar en NaN, y un NaN en infinito: lo que no sale finito se repite elemento a elemento, que es quien sabe qué era.
//!
//! **Qué se comprueba.** El kernel mira al empezar que los índices no se salen ni dan la vuelta, que las lecturas de 16 bytes
//! van alineadas y que hay pesos para una tesela. Si algo falla, corre el cuerpo elemento a elemento, que atrapa igual que
//! siempre.

use super::*;
use osir_core::MmaCopy;
use reparto::*;
use simbolico::*;

pub(crate) mod caso;
mod filas;
pub(crate) mod formas;
mod reparto;
mod simbolico;

pub(super) use formas::Forma;

/// Un `par_for` con la forma de un producto.
struct Esquema {
    /// Filas de pesos, como expresión de fuera.
    n: Expr,
    /// El `fold` de los grupos, o el de las columnas si no hay grupos.
    fuera: NodeId,
    /// El `fold` de las columnas de un grupo.
    dentro: Option<NodeId>,
    /// Vueltas del bucle, y las columnas de cada vuelta si las decide el compilador.
    grupos: Poli,
    trozo: Option<u64>,
    producto: Producto,
    lecturas: Vec<Lee>,
    /// El argumento o el número con las filas de entrada de cada lote, si van por lotes, y lo que sale de él.
    lote: Option<Expr>,
    de_lote: Vec<DeLote>,
    /// Las que se han mirado para otros tamaños de vuelta, que el núcleo no hace.
    de_prueba: Vec<std::ops::Range<usize>>,
    sin_vuelta: BTreeSet<Poli>,
    /// Lo que se sabe de cada nombre del cuerpo y del grupo.
    valores: Entorno,
    /// Números de 16 bits por cada f32 de la entrada.
    reales: u32,
    /// El error relativo que admite cada producto, si son reales.
    eps: f64,
    /// Lo que puede atrapar y tiene que hacer también el núcleo.
    dudas: Vec<NodeId>,
}

impl Esquema {
    fn new(m: &Module, idx_var: &str, body: RegionId, tipos: &HashMap<String, TypeExpr>) -> Option<Self> {
        let nodos = || m.region(body).nodes.iter().map(|id| (*id, &m.node(*id).kind));
        let u64t = TypeExpr::u64_wrap();
        let de_fuera = |e: &Expr| match e {
            Expr::Var(v) if tipos.get(v) == Some(&u64t) => Some(Poli::var(v)),
            Expr::Lit(Literal::UInt(c), _) if *c > 0 => Some(Poli::lit(*c)),
            _ => None,
        };
        let n = nodos().find_map(|(_, k)| match k {
            NodeKind::PrimOp { name, args, .. } if matches!(name.as_str(), "u64.div" | "u64.rem") && args[0] == Expr::Var(idx_var.into()) => Some(args[1].clone()),
            _ => None,
        })?;
        let pn = de_fuera(&n)?;
        // Si los pesos cambian cada tantas filas de entrada, el cuerpo divide la fila por ese número.
        let filas: Vec<&String> = nodos()
            .filter(|(_, k)| matches!(k, NodeKind::PrimOp { name, args, .. } if name == "u64.div" && args[0] == Expr::Var(idx_var.into()) && args[1] == n))
            .flat_map(|(id, _)| &m.node(id).bindings)
            .collect();
        let mut lotes: Vec<Option<Expr>> = vec![None];
        for (_, k) in nodos() {
            if let NodeKind::PrimOp { name, args, .. } = k
                && matches!(name.as_str(), "u64.div" | "u64.rem")
                && matches!(&args[0], Expr::Var(v) if filas.contains(&v))
                && de_fuera(&args[1]).is_some()
                && !lotes.contains(&Some(args[1].clone()))
            {
                lotes.push(Some(args[1].clone()));
            }
        }
        lotes.into_iter().find_map(|lote| {
            let pl = lote.as_ref().and_then(de_fuera);
            Self::con_lote(m, (idx_var, body), tipos, (&n, &pn), (lote, pl))
        })
    }

    fn con_lote(m: &Module, (idx_var, body): (&str, RegionId), tipos: &HashMap<String, TypeExpr>, (n, pn): (&Expr, &Poli), (lote, pl): (Option<Expr>, Option<Poli>)) -> Option<Self> {
        let mut s = Simbolico::new(m, tipos, pn.clone(), pl);
        let e = s.fila().por(pn).mas(&Poli::var(O));
        let mut valores = Entorno::from([(idx_var.to_string(), Valor::Indice(e))]);
        s.region(body, &mut valores);
        let unico = |r: RegionId| -> Option<Option<NodeId>> {
            let mut f = m.region(r).nodes.iter().filter(|id| matches!(m.node(**id).kind, NodeKind::Fold { .. }));
            let uno = f.next().copied();
            f.next().is_none().then_some(uno)
        };
        let fuera = unico(body)??;
        let NodeKind::Fold { op, acc_ty, start, end, idx_var: kv, body: fb, .. } = &m.node(fuera).kind else { return None };
        if !matches!(start, Expr::Lit(Literal::UInt(0), _)) {
            return None;
        }
        let Valor::Indice(fin) = s.valor(end, &valores) else { return None };
        if fin.cambia() {
            return None;
        }
        // Lo que se suma, en enteros que envuelven o en reales con licencia para reordenar, y el error que admite cada producto.
        let licencia = |op: &ReduceOp, t: &TypeExpr| match t {
            TypeExpr::Int { width: IntWidth::W32, sem: IntSem::Wrap, .. } if *op == ReduceOp::Add => Some(0.0),
            TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { eps } } if *op == ReduceOp::Add => Some(*eps),
            _ => None,
        };
        let dentro = unico(*fb)?;
        let (grupos, trozo, vueltas, eps);
        let mut de_prueba = Vec::new();
        let mut dudas: Vec<NodeId> = std::mem::take(&mut s.dudas);
        if let Some(d) = dentro {
            valores.insert(kv.clone(), Valor::Indice(Poli::var(G)));
            s.region(*fb, &mut valores);
            dudas.append(&mut s.dudas);
            let NodeKind::Fold { op, acc_ty, start, end, idx_var: jv, body: cuerpo, .. } = &m.node(d).kind else { return None };
            let (Expr::Lit(Literal::UInt(0), _), Expr::Lit(Literal::UInt(k), _)) = (start, end) else { return None };
            eps = licencia(op, acc_ty)?;
            if *k == 0 || *k > 4096 {
                return None;
            }
            vueltas = (0..*k).map(|j| s.vuelta(*cuerpo, &valores, jv, Poli::lit(j))).collect::<Option<Vec<_>>>()?;
            (grupos, trozo) = (fin, None);
        } else {
            eps = licencia(op, acc_ty)?;
            // Sin grupos, el bucle va por trozos de columnas: los más cortos con los que cada hilo lee de 16 en 16 bytes.
            let mut mejor: Option<(u64, u64, Vec<Valor>)> = None;
            let mut suyas = 0..0;
            for b in [16u64, 32, 64, 128, 256] {
                let antes = s.lecturas.len();
                let vs: Option<Vec<_>> = (0..b).map(|j| s.vuelta(*fb, &valores, kv, Poli::var(G).escala(b).mas(&Poli::lit(j)))).collect();
                de_prueba.push(antes..s.lecturas.len());
                let Some(vs) = vs else { continue };
                let Some(p) = producto(&s.lecturas, vs.clone()) else { continue };
                let lee = [4, 8, 16].iter().filter_map(|a| reparte(&p, &s.lecturas, *a, p.partes(eps))).map(|r| r.lee()).min();
                let Some(lee) = lee else { continue };
                let por = lee * 256 / b;
                if mejor.as_ref().is_none_or(|m| por < m.0) {
                    mejor = Some((por, b, vs));
                    suyas = antes..s.lecturas.len();
                }
            }
            let (_, b, vs) = mejor?;
            de_prueba.retain(|r| *r != suyas);
            (vueltas, trozo, grupos) = (vs, Some(b), fin);
        }
        let producto = producto(&s.lecturas, vueltas)?;
        let reales = producto.partes(eps);
        dudas.retain(|d| *d != fuera && Some(*d) != dentro);
        Some(Esquema { n: n.clone(), fuera, dentro, grupos, trozo, producto, lecturas: s.lecturas, lote, de_lote: s.de_lote, de_prueba, sin_vuelta: s.sin_vuelta, valores, reales, eps, dudas })
    }
}

impl Simbolico<'_> {
    /// Lo que suma una vuelta de un `fold`, con su índice.
    fn vuelta(&mut self, cuerpo: RegionId, env: &Entorno, var: &str, i: Poli) -> Option<Valor> {
        let mut env = env.clone();
        env.insert(var.to_string(), Valor::Indice(i));
        self.dudas.clear();
        let suma = match self.region(cuerpo, &mut env).as_slice() {
            [v @ Valor::Suma(_)] => Some(v.clone()),
            _ => None,
        };
        // La instrucción no atrapa.
        suma.filter(|_| std::mem::take(&mut self.dudas).is_empty())
    }
}

/// Un puntero del kernel: una zona vista desde una fila del warp que depende del hilo.
struct Puntero {
    zona: Zona,
    /// Lo que se suma a la primera fila del warp, y las columnas y bytes que se suman a la dirección por cada r.
    hilo: &'static str,
    por_r: (u64, u64),
    /// Columnas y bytes que se leen desde el principio de la fila y el grupo, con lo de todos los hilos, y su alineación.
    hasta: (u64, u64),
    alinea: u64,
    /// Cuántas filas de pesos cuenta como una.
    juntas: u32,
}

/// Lo que se suma a una dirección por cada fila, panel o columna: un número, o tantas veces uno de los de antes del bucle.
#[derive(Clone, Copy)]
enum Paso {
    Fijo(u64),
    De(usize, u64),
}

/// Dónde está lo que lee el resto del cuerpo: puntero, bytes desde él y tipo.
type Sueltas = HashMap<(String, String), (usize, u64, TypeExpr)>;

/// Los nodos de una región que hacen falta para lo que da, y las lecturas que hacen. Los índices no: salen del polinomio.
fn necesarios(m: &Module, r: RegionId, valores: &Entorno, dados: &[NodeId]) -> (Vec<NodeId>, Vec<(String, String)>) {
    let mut faltan: HashSet<String> = HashSet::new();
    let mut lecturas = Vec::new();
    let mut mira = |e: &Expr, faltan: &mut HashSet<String>| {
        fn baja(e: &Expr, faltan: &mut HashSet<String>, lecturas: &mut Vec<(String, String)>) {
            match e {
                Expr::Var(v) => {
                    faltan.insert(v.clone());
                }
                Expr::Index(s, i) => {
                    if let (Expr::Var(s), Expr::Var(i)) = (&**s, &**i)
                        && !lecturas.contains(&(s.clone(), i.clone()))
                    {
                        lecturas.push((s.clone(), i.clone()));
                    }
                }
                Expr::Field(b, _) => baja(b, faltan, lecturas),
                Expr::Lit(..) => {}
            }
        }
        baja(e, faltan, &mut lecturas);
    };
    terminator_exprs(&m.region(r).term).into_iter().for_each(|e| mira(e, &mut faltan));
    let mut nodos = Vec::new();
    for id in m.region(r).nodes.iter().rev() {
        let nodo = m.node(*id);
        let hace_falta = nodo.bindings.iter().any(|b| faltan.contains(b) && !matches!(valores.get(b), Some(Valor::Indice(_))));
        if !hace_falta {
            continue;
        }
        nodos.push(*id);
        if !dados.contains(id) {
            for_each_expr_in_kind(&nodo.kind, &mut |e| mira(e, &mut faltan));
        }
    }
    nodos.reverse();
    (nodos, lecturas)
}

/// De qué filas depende cada nodo de `nodos`: 1 si de `t`, 2 si de `o`, 4 si de la suma de productos.
fn de_que(m: &Module, nodos: &[NodeId], dados: &[NodeId], valores: &Entorno, slices: &dyn Fn(&str, &str) -> u8) -> Vec<u8> {
    let mut de: HashMap<&String, u8> = HashMap::new();
    let mut salen = Vec::new();
    for id in nodos {
        let nodo = m.node(*id);
        let mut d = if dados.contains(id) { 4 } else { 0 };
        if d == 0 {
            for_each_expr_in_kind(&nodo.kind, &mut |e| {
                fn mira(e: &Expr, de: &HashMap<&String, u8>, valores: &Entorno, slices: &dyn Fn(&str, &str) -> u8) -> u8 {
                    match e {
                        Expr::Var(v) => match valores.get(v) {
                            Some(Valor::Indice(p)) => u8::from(p.tiene(T)) | u8::from(p.alguno(de_pesos)) << 1,
                            _ => de.get(v).copied().unwrap_or(0),
                        },
                        Expr::Index(s, i) => match (&**s, &**i) {
                            (Expr::Var(s), Expr::Var(i)) => slices(s, i),
                            _ => 7,
                        },
                        Expr::Field(b, _) => mira(b, de, valores, slices),
                        Expr::Lit(..) => 0,
                    }
                }
                d |= mira(e, &de, valores, slices);
            });
        }
        nodo.bindings.iter().for_each(|b| {
            de.insert(b, d);
        });
        salen.push(d);
    }
    salen
}

impl KernelBuilder<'_> {
    /// Un polinomio como expresión C, con cada átomo por su expresión. Envuelve, como `u64<wrap>`.
    fn poli(&mut self, p: &Poli, atomos: &[(&str, String)]) -> MResult<String> {
        self.poli_con(p, atomos, "", "")
    }

    /// Lo mismo, marcando `osir_ov` si da la vuelta.
    fn poli_justo(&mut self, p: &Poli, atomos: &[(&str, String)]) -> MResult<String> {
        self.poli_con(p, atomos, "osir_mulj", "osir_addo")
    }

    fn poli_con(&mut self, p: &Poli, atomos: &[(&str, String)], por: &str, mas: &str) -> MResult<String> {
        let mut suma: Option<String> = None;
        for (m, c) in &p.0 {
            let mut e: Option<String> = (*c != 1 || m.is_empty()).then(|| format!("{c}ul"));
            for v in m {
                let x = match atomos.iter().find(|a| a.0 == v) {
                    Some((_, x)) => x.clone(),
                    None => self.expr(&Expr::Var(v.clone()), Some(&TypeExpr::u64_wrap()))?.0,
                };
                e = Some(match e {
                    None => x,
                    Some(e) if por.is_empty() => format!("{e} * {x}"),
                    Some(e) => format!("{por}({e}, {x}, osir_ov)"),
                });
            }
            let e = e.unwrap_or_else(|| "1ul".into());
            suma = Some(match suma {
                None => e,
                Some(s) if mas.is_empty() => format!("{s} + {e}"),
                Some(s) => format!("{mas}({s}, {e}, osir_ov)"),
            });
        }
        Ok(suma.map_or("0ul".into(), |s| if por.is_empty() { format!("({s})") } else { s }))
    }
}

/// El nombre de un bloque de 16 bytes ya leído.
fn bloque(quien: &str, (zona, col, byte): Bloque) -> String {
    if col == 0 { format!("{quien}_{zona}_{byte}") } else { format!("{quien}_{zona}_c{col}_{byte}") }
}

/// `(16, "a.x")` y demás: la palabra de un bloque de 16 bytes.
fn palabra(v: &str, i: u32) -> String {
    format!("{v}.{}", ["x", "y", "z", "w"][i as usize])
}

impl FnLowerer<'_> {
    /// Los kernels de un producto, uno por forma y con el número de filas desde el que va cada uno. `None` si el cuerpo no es un producto
    /// o las formas lo apagan.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cooperativo(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<Vec<(String, MetalKernel)>> {
        let politica = cuda().then(|| formas::politica(self.m.schedules.get(&self.func.name)))??;
        let e = Esquema::new(self.m, idx_var, body, types)?;
        let repartos: Vec<Reparto> = [4, 8, 16].into_iter().filter_map(|a| reparte(&e.producto, &e.lecturas, a, e.reales)).filter(|r| e.dentro.is_none() || r.juntas() == 1).collect();
        let mejor = repartos.iter().min_by_key(|r| r.instrucciones())?;
        let mut elegidas = formas::elige(mejor, e.dentro.is_some(), &politica);
        if politica == osir_core::MmaPolicy::Auto {
            let eps = (mejor.ancho == 16).then_some(e.eps);
            self.out.casos.borrow_mut().push(caso::MmaCase::new(&e, mejor, eps, &elegidas));
        }
        if !self.out.ranged {
            // Quien lanza los kernels del texto suelto espera uno por bucle.
            elegidas.truncate(1);
        }
        let mut salen: Vec<(String, MetalKernel)> = Vec::new();
        for (desde, f) in &elegidas {
            let r = if f.ancho == 0 { mejor } else { repartos.iter().find(|r| r.ancho == f.ancho)? };
            let regs = f.registros(r, e.dentro.is_some());
            self.out.formas.borrow_mut().push(format!(
                "desde {desde} fila{}{}: {}, {} instrucciones mma de {} bits por vuelta, unos {} registros",
                if *desde == 1 { "" } else { "s" },
                if f.unica { ", si sus bloques llenan la tarjeta de una vez" } else { "" },
                f.nombre(),
                r.instrucciones() * (f.f * f.v) as usize,
                r.ancho,
                regs,
            ) + &f.no_cabe(regs));
        }
        for (i, (desde, f)) in elegidas.iter().enumerate() {
            let r = if f.ancho == 0 { mejor } else { repartos.iter().find(|r| r.ancho == f.ancho)? };
            let suyo = if i == 0 { name.to_string() } else { format!("{name}_{desde}{}", if f.unica { "u" } else { "" }) };
            let k = self.escribe_coop(nid, (out_name, out_ty), idx_var, body, types, &suyo, threads, &e, r, *desde, f)?;
            // Todas reciben los mismos argumentos.
            if salen.first().is_some_and(|p| p.1.buffers != k.1.buffers) {
                return None;
            }
            salen.push(k);
        }
        Some(salen)
    }

    #[allow(clippy::too_many_arguments)]
    fn escribe_coop(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
        e: &Esquema,
        r: &Reparto,
        desde: u32,
        f: &Forma,
    ) -> Option<(String, MetalKernel)> {
        let m = self.m;
        let u64t = TypeExpr::u64_wrap();
        let mut k = KernelBuilder::new(m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        let tout = k.ty(out_ty).ok()?;
        let NodeKind::Fold { op, acc_ty, init, idx_var: kv, body: grupo, .. } = &m.node(e.fuera).kind else { return None };
        let at = k.ty(acc_ty).ok()?;
        let (filas_a, filas_b) = (16 * f.f, 8 * f.v);
        let juntas = r.juntas();
        crate::layout::civic::verify_coop_tile(
            f.f,
            f.v,
            f.p,
            f.x,
            juntas,
            f.copias(r),
            f.copia != MmaCopy::No,
            formas::COMPARTIDA,
        )?;

        // Los punteros: los de los registros, y los de lo que leen el resto del grupo y el final.
        let mut punteros: Vec<Puntero> = Vec::new();
        for (z, por_r) in r.zonas.iter().zip(&r.por_r) {
            let bloques: Vec<Bloque> = r.bloques_a().union(&Reparto::bloques(&r.b)).filter(|b| r.zonas[b.0] == *z).copied().collect();
            let columnas = bloques.iter().map(|b| b.1).max().unwrap_or(0) + 3 * por_r.0;
            let hasta = bloques.iter().map(|b| b.2).max().map_or(0, |b| b + 16 + 3 * por_r.1);
            punteros.push(Puntero { zona: z.clone(), hilo: "osir_g", por_r: *por_r, hasta: (columnas, hasta), alinea: 16, juntas: if z.de_pesos { juntas } else { 1 } });
        }
        let de_registros = punteros.len();
        let dados: Vec<NodeId> = e.dentro.into_iter().collect();
        let (nodos_grupo, lee_grupo) = if e.dentro.is_some() { necesarios(m, *grupo, &e.valores, &dados) } else { (Vec::new(), Vec::new()) };
        let (nodos_final, lee_final) = necesarios(m, body, &e.valores, &[e.fuera]);
        // Lo que no hace falta para el resultado no se hace, pero si puede atrapar tiene que atrapar.
        if e.dudas.iter().any(|d| !nodos_grupo.contains(d) && !nodos_final.contains(d)) {
            return None;
        }
        // Con una suma de reales que no es finita, y que luego se repite elemento a elemento, no se puede atrapar antes de repetirla.
        let de_la_suma = de_que(m, &nodos_final, &[e.fuera], &e.valores, &|_, _| 0);
        if r.ancho == 16 && nodos_final.iter().zip(&de_la_suma).any(|(id, de)| de & 4 != 0 && e.dudas.contains(id)) {
            return None;
        }
        let mut sueltas: [Sueltas; 2] = [HashMap::new(), HashMap::new()];
        for (cual, lee) in [&lee_grupo, &lee_final].into_iter().enumerate() {
            for (s, i) in lee {
                let Some(TypeExpr::Slice { cap: CapMode::Shr, elem, .. }) = types.get(s) else { return None };
                let Valor::Indice(p) = e.valores.get(i)? else { return None };
                let l = e.lecturas.iter().find(|l| l.slice == *s && l.indice == *p)?;
                let (zona, fijo) = zona_de(l)?;
                if (cual == 1 && !zona.grupo.0.is_empty()) || (zona.de_pesos && juntas > 1) {
                    return None;
                }
                let hilo = if zona.de_pesos { "osir_g" } else { "2u * osir_r" };
                let q = (de_registros..punteros.len()).find(|q| punteros[*q].zona == zona).unwrap_or_else(|| {
                    punteros.push(Puntero { zona: zona.clone(), hilo, por_r: (0, 0), hasta: (0, 0), alinea: zona.bytes, juntas: 1 });
                    punteros.len() - 1
                });
                punteros[q].hasta.1 = punteros[q].hasta.1.max(fijo + l.bytes);
                sueltas[cual].insert((s.clone(), i.clone()), (q, fijo, (**elem).clone()));
            }
        }
        // Dos números de 4 bytes seguidos, de una vez.
        let pares: HashSet<(usize, u64)> = sueltas[0]
            .values()
            .filter(|(q, fijo, _)| punteros[*q].zona.bytes == 4 && fijo % 8 == 0 && sueltas[0].values().any(|o| o.0 == *q && o.1 == fijo + 4))
            .map(|(q, fijo, _)| (*q, *fijo))
            .collect();
        pares.iter().for_each(|(q, _)| punteros[*q].alinea = 8);

        // Las cuentas de antes del bucle.
        let (n, _) = k.expr(&e.n, Some(&u64t)).ok()?;
        let vueltas = k.poli(&e.grupos, &[]).ok()?;
        let (inicial, _) = k.expr(init, Some(acc_ty)).ok()?;
        // Lo que sale del lote: su valor en cada warp y el mayor.
        let atomos_l: Vec<String> = (0..e.de_lote.len()).map(DeLote::atomo).collect();
        let del_lote = |v: &str| -> Vec<(&str, String)> {
            let mut a = vec![(L, format!("osir_l{v}"))];
            a.extend(atomos_l.iter().enumerate().map(|(i, x)| (x.as_str(), format!("osir_l{v}{i}"))));
            a
        };
        let t_max = if e.lote.is_some() { "osir_tm" } else { "osir_tb" };
        let de_panel = |o: &str| PANELES.into_iter().flat_map(|(tam, p, f)| [(p, format!("({o} / {tam}ul)")), (f, format!("({o} % {tam}ul)"))]).collect::<Vec<_>>();
        let topes_de = |o: String| {
            // La última fila de un panel, no la de la última.
            let paneles = PANELES.into_iter().flat_map(|(tam, p, f)| [(p, format!("((osir_ob - 1ul) / {tam}ul)")), (f, format!("{}ul", tam - 1))]);
            [vec![(T, t_max.to_string()), (O, o), (G, "(osir_ng - 1ul)".to_string())], paneles.collect(), del_lote("m")].concat()
        };
        let topes = topes_de("(osir_ob - 1ul)".into());
        let (mut lote_antes, mut lote_warp) = (String::new(), String::new());
        for (i, d) in e.de_lote.iter().enumerate() {
            let (y, x, tope) = (k.poli(&d.y, &[]).ok()?, k.poli(&d.x, &del_lote("")).ok()?, k.poli_justo(&d.x, &topes).ok()?);
            let op = if d.resto { '%' } else { '/' };
            let mayor = if d.resto { format!("(osir_x{i} < osir_y{i} ? osir_x{i} : osir_y{i} - 1ul)") } else { format!("osir_x{i} / osir_y{i}") };
            let _ = writeln!(lote_antes, "\tconst ulong osir_y{i} = {y}, osir_x{i} = {tope}, osir_lm{i} = osir_y{i} ? {mayor} : 0ul;\n\tosir_ok = osir_ok && osir_y{i} != 0ul;");
            let _ = writeln!(lote_warp, "\t\tconst ulong osir_l{i} = {x} {op} osir_y{i};");
        }
        let mut guardas: Vec<String> = Vec::new();
        let mut pasos: Vec<String> = Vec::new(); // Lo que hay de una fila a otra, cada uno una vez.
        let mut antes: Vec<String> = Vec::new();
        let mut fila_de: Vec<[Paso; 3]> = Vec::new(); // De una fila a otra o de un panel a otro, dentro del panel, y de una columna a otra.
        if juntas > 1 {
            guardas.push(format!("((osir_oa | osir_ob | osir_lo | (ulong)n) & {}ul) == 0ul", juntas - 1));
        }
        // Los paneles enteros: el hilo cuenta con que su tesela empieza en uno.
        if let Some(tam) = punteros.iter().filter_map(|q| Some(q.zona.panel.as_ref()?.0)).max() {
            guardas.push(format!("((osir_oa | osir_ob) & {}ul) == 0ul", tam - 1));
        }
        for (i, q) in punteros.iter().enumerate() {
            let (buf, _) = k.read_slice(&q.zona.slice).ok()?;
            let z = &q.zona;
            let de_filas = match &z.panel {
                Some((tam, por)) => {
                    let (_, panel, dentro) = PANELES.into_iter().find(|p| p.0 == *tam)?;
                    por.por(&Poli::var(panel)).mas(&z.fila.por(&Poli::var(dentro)))
                }
                None => z.fila.por(&Poli::var(if z.de_pesos { O } else { T })),
            };
            let todo = de_filas.mas(&z.grupo.por(&Poli::var(G))).mas(&z.resto).mas(&z.col.escala(q.hasta.0)).mas(&Poli::lit(q.hasta.1));
            let suyos = if q.juntas > 1 { topes_de(format!("((osir_ob - 1ul) / {}ul)", q.juntas)) } else { topes.clone() };
            guardas.push(format!("{} <= osir_mulj({buf}_len, {}ul, osir_ov)", k.poli_justo(&todo, &suyos).ok()?, z.bytes));
            let resto = k.poli(&z.resto, &del_lote("")).ok()?;
            let (fila, grupo) = (k.poli(&z.fila, &[]).ok()?, k.poli(&z.grupo, &[]).ok()?);
            if q.alinea > 1 {
                // Lo que se suma por cada lote, por cada fila y por cada columna, cada cosa por su lado.
                let (lote, fuera): (Vec<_>, Vec<_>) = z.resto.0.iter().map(|(m, c)| (m.clone(), *c)).partition(|(m, _)| m.iter().any(|v| de_lote(v)));
                let mut partes = vec![format!("((ulong){buf} + {})", k.poli(&Poli(fuera.into_iter().collect()), &[]).ok()?), fila.clone(), grupo.clone()];
                if let Some((_, por)) = &z.panel {
                    partes.push(k.poli(por, &[]).ok()?);
                }
                for (m, c) in lote {
                    partes.push(k.poli(&Poli([(m.into_iter().filter(|v| !de_lote(v)).collect(), c)].into()), &[]).ok()?);
                }
                if !z.col.0.is_empty() {
                    partes.push(k.poli(&z.col, &[]).ok()?);
                }
                guardas.push(format!("(({}) & {}ul) == 0ul", partes.join(" | "), q.alinea - 1));
            }
            // La fila, como un número por lo de fuera: dos zonas que se llevan una constante comparten registro.
            let mut paso_de = |p: &Poli, veces: u64| -> Option<Paso> {
                if let Some(c) = p.como_lit().filter(|_| z.panel.is_some()) {
                    return Some(Paso::Fijo(c));
                }
                let (paso, por) = match p.0.iter().next() {
                    Some((v, c)) if p.0.len() == 1 && !v.is_empty() => (k.poli(&Poli([(v.clone(), 1)].into()), &[]).ok()?, *c),
                    None => ("0ul".to_string(), 0),
                    _ => (k.poli(p, &[]).ok()?, 1),
                };
                // `osir_salta` multiplica por un número de 32 bits.
                if por.checked_mul(veces)? > u64::from(u32::MAX) {
                    return None;
                }
                let s = pasos.iter().position(|p| *p == paso).unwrap_or_else(|| {
                    pasos.push(paso.clone());
                    pasos.len() - 1
                });
                Some(Paso::De(s, por))
            };
            let col = if z.col.0.is_empty() { Paso::Fijo(0) } else { paso_de(&z.col, q.hasta.0)? };
            fila_de.push(match &z.panel {
                // El hilo lleva las filas de un panel, o las de dos si son de 8.
                Some((tam, _)) if u64::from(filas_a) <= *tam => [Paso::Fijo(0), paso_de(&z.fila, *tam)?, col],
                Some((tam, por)) => [paso_de(por, u64::from(filas_a) / tam)?, paso_de(&z.fila, *tam)?, col],
                None => [paso_de(&z.fila, u64::from(filas_a.max(filas_b)))?, Paso::Fijo(0), col],
            });
            let primera = match (&z.panel, z.de_pesos, q.juntas) {
                (Some((tam, por)), ..) => format!("{} * (osir_a0 / {tam}ul) + {fila} * (0ul", k.poli(por, &[]).ok()?),
                (None, true, 1) => format!("{fila} * (osir_a0"),
                (None, true, j) => format!("{fila} * (osir_a0 / {j}ul"),
                _ => format!("{fila} * (osir_b0"),
            };
            let mut r_mas = if q.por_r.1 > 0 { format!(" + {}ul * osir_r", q.por_r.1) } else { String::new() };
            if q.por_r.0 > 0 {
                r_mas += &format!(" + {} * {}ul * osir_r", k.poli(&z.col, &[]).ok()?, q.por_r.0);
            }
            antes.push(format!("const uchar* osir_p{i} = (const uchar*){buf} + {resto} + {primera} + {}){r_mas};", q.hilo));
        }
        // Lo que el cuerpo lee y no hace falta para el resultado también tiene que estar: si no, va elemento a elemento, que atrapa.
        let leidas = e.producto.leidas();
        for (i, l) in e.lecturas.iter().enumerate() {
            let suelta = |s: &Sueltas| s.keys().any(|(s, i)| *s == l.slice && matches!(e.valores.get(i), Some(Valor::Indice(p)) if *p == l.indice));
            let de_prueba = l.indice.tiene(G) && e.de_prueba.iter().any(|r| r.contains(&i));
            if !de_prueba && !leidas.contains(&(i as u32)) && !sueltas.iter().any(suelta) {
                let (buf, _) = k.read_slice(&l.slice).ok()?;
                guardas.push(format!("{} < {buf}_len", k.poli_justo(&l.indice, &topes).ok()?));
            }
        }
        for (i, p) in pasos.iter().enumerate() {
            guardas.push(format!("{p} <= 0xfffffffful"));
            antes.push(format!("const uint osir_e{i} = (uint){p};"));
        }
        for p in &e.sin_vuelta {
            guardas.push(format!("{} != 0xfffffffffffffffful", k.poli_justo(p, &topes).ok()?));
        }
        let dentro = f.direcciones_dentro(r, e.dentro.is_some());
        let apretada = f.apretada(r, e.dentro.is_some());
        // `delante`: las vueltas de más adelante. Fuera del bucle, lo que hay de una fila a otra solo está en `osir_e`.
        let salto: Vec<Option<String>> = punteros.iter().map(|q| if q.zona.grupo.0.is_empty() { None } else { k.poli(&q.zona.grupo, &[]).ok() }).collect();
        let en_col_de = |q: usize, filas: u32, columnas: u64, mas: u64, delante: u32, dentro_del_bucle: bool| {
            let (mut base, mut mas, filas) = (format!("osir_p{q}"), mas, u64::from(filas));
            if let Some(salto) = salto[q].as_ref().filter(|_| delante > 0) {
                base = format!("({base} + {delante}ul * {salto})");
            }
            let (filas, en_panel) = punteros[q].zona.panel.as_ref().map_or((filas, 0), |(tam, _)| (filas / tam, filas % tam));
            for (veces, paso) in [filas, en_panel, columnas].into_iter().zip(fila_de[q]) {
                match paso {
                    Paso::Fijo(por) => mas += veces * por,
                    Paso::De(s, por) if veces * por > 0 => {
                        base = if apretada && dentro_del_bucle {
                            format!("({base} + (ulong)osir_d{s} * {}ul)", veces * por)
                        } else if dentro {
                            format!("osir_salta({base}, osir_e{s}, {}u)", veces * por)
                        } else { format!("({base} + (ulong)osir_e{s} * {}ul)", veces * por) };
                    }
                    Paso::De(..) => {}
                }
            }
            if mas == 0 { base } else { format!("{base} + {mas}") }
        };
        let en_col = |q: usize, filas: u32, columnas: u64, mas: u64| en_col_de(q, filas, columnas, mas, 0, true);
        let en = |q: usize, filas: u32, mas: u64| en_col(q, filas, 0, mas);

        // El bucle.
        k.depth = 1;
        k.vistos = Some(HashMap::new());
        let directo = e.dentro.is_none() && at == "float";
        for a in &antes {
            k.push(a);
        }
        // En reales, un bit por elemento del hilo, de 64 en 64: los que no dan un número finito se repiten uno a uno. Lo que hace el grupo
        // con su suma puede esconderlo, así que se mira también en cada grupo.
        let real = r.ancho == 16;
        let raros = (4 * f.f * f.v).div_ceil(64);
        let por_grupo = real && e.dentro.is_some();
        let bit_de = |i: u32, mm: u32, c: u32, d: u32| (2 * i + mm) * 2 * f.v + 2 * c + d;
        if por_grupo {
            (0..raros).for_each(|w| k.push(format!("ulong osir_rg{w} = 0ul;")));
        }
        // Con varias filas seguidas, cada cuatro números de 4 bytes van de una vez.
        let de_vez = if juntas >= 4 && matches!(tout.as_str(), "float" | "int" | "uint") { 4 } else { 1 };
        let global = if e.lote.is_some() { "osir_l * osir_lt + " } else { "" };
        // Lo que hay de la primera fila de pesos de la tesela a una de las del hilo.
        let de_a = |i: u32, mm: u32| {
            if juntas == 1 { format!("{}ul", 16 * i + 8 * mm) } else { format!("{}ul * osir_g + {}ul", juntas - 1, juntas * (16 * (i / juntas) + 8 * mm) + i % juntas) }
        };
        let fila_t = |c: u32, d: u32| format!("(osir_b0 + 2ul * osir_r + {}ul)", 8 * c + d);
        let fila_o = |i: u32, mm: u32| format!("(osir_a0 + osir_g + {})", de_a(i, mm));
        let sitio_de = |i: u32, mm: u32, c: u32, d: u32| {
            let t = if e.lote.is_some() { format!("({global}{})", fila_t(c, d)) } else { fila_t(c, d) };
            format!("{t} * osir_n + {} - osir_lo", fila_o(i, mm))
        };
        // Las que están y son de este tramo, que puede empezar o acabar a mitad de una fila de entrada.
        let escribe = |i: u32, mm: u32, c: u32, d: u32| {
            format!("osir_quedan_u > {} && osir_a0 + osir_g + {} >= osir_a1 && {} < (ulong)n", 8 * c + d, de_a(i, mm), sitio_de(i, mm, c, d))
        };
        if apretada {
            // Dónde escribe el hilo y qué, ya calculado: durante el bucle basta con guardar dos números. `n` tiene 32 bits.
            let bits: Vec<String> = [(0, 0), (0, 1), (1, 0), (1, 1)].iter().zip(0..).map(|((mm, d), b)| format!("(({}) ? {}u : 0u)", escribe(0, *mm, 0, *d), 1 << b)).collect();
            k.push(format!("uint osir_si = {}, osir_i0 = (uint)({});", bits.join(" | "), sitio_de(0, 0, 0, 0)));
            k.push("osir_guarda(osir_si, osir_i0);");
        }
        for i in 0..f.f {
            for c in 0..f.v {
                k.push(format!("{at} osir_acc{i}_{c}[4] = {{{inicial}, {inicial}, {inicial}, {inicial}}};"));
            }
        }
        let avanza: Vec<String> = punteros
            .iter()
            .enumerate()
            .filter(|(_, q)| !q.zona.grupo.0.is_empty())
            .map(|(i, q)| Some(format!(", osir_p{i} += {}", k.poli(&q.zona.grupo, &[]).ok()?)))
            .collect::<Option<_>>()?;
        // Lo que lee de los pesos cada hilo en una vuelta: sus filas de 16 en 16, la mitad de ellas, y el bloque.
        let bloques_a = r.bloques_a();
        let de_pesos: Vec<(u32, u32, Bloque)> =
            (0..f.f / juntas).flat_map(|i| (0..2).flat_map(move |mm| [(i, mm)])).flat_map(|(i, mm)| bloques_a.iter().map(move |b| (i, mm, *b))).collect();
        let (hilos, copias) = (32 * f.p * f.x, de_pesos.len());
        debug_assert_eq!(copias, f.copias(r));
        // Cada hilo copia lo que él va a leer, así que no hay que esperar a los demás. Los de esta vuelta y los de la siguiente se turnan el sitio.
        let copia = |k: &mut KernelBuilder, etapa: &str, delante: u32, dentro_del_bucle: bool| {
            let por = if f.copia == MmaCopy::L1 { "osir_copia16_l1" } else { "osir_copia16" };
            for (z, (i, mm, b)) in de_pesos.iter().enumerate() {
                let de = en_col_de(b.0, 16 * i + 8 * mm, b.1, b.2, delante, dentro_del_bucle);
                k.push(format!("{por}(&osir_sh[({etapa} * {copias}u + {z}u) * {hilos}u + osir_lid()], (const uint*)({de}));"));
            }
            k.push("osir_copias();");
        };
        if f.copia != MmaCopy::No {
            k.push(format!("OSIR_SHARED osir_v4<uint> osir_sh[{}];", 2 * copias * hilos as usize));
            copia(&mut k, "0u", 0, false);
        }
        k.push(format!("for (uint osir_gr = 0u; osir_gr < (uint)osir_ng; ++osir_gr{}) {{", avanza.concat()));
        k.depth += 1;
        if apretada {
            // La fila de cada lectura se calcula en cada vuelta: guardarlas llena los registros.
            for i in 0..pasos.len() {
                k.push(format!("uint osir_d{i} = osir_e{i};"));
            }
            for i in (0..pasos.len()).step_by(2) {
                k.push(if i + 1 < pasos.len() { format!("osir_guarda(osir_d{i}, osir_d{});", i + 1) } else { format!("osir_guarda(osir_d{i});") });
            }
        }
        if f.copia != MmaCopy::No {
            k.push("osir_copias_listas();");
            k.push("const uint osir_et = osir_gr & 1u;");
            k.push("if (osir_gr + 1u < (uint)osir_ng) {");
            k.depth += 1;
            copia(&mut k, "(osir_et ^ 1u)", 1, true);
            k.depth -= 1;
            k.push("}");
        }
        if f.adelanta > 0 {
            // Entre los warps que leen los mismos pesos, solo uno. La caché va de 32 en 32 bytes: si las dos lecturas de un hilo son los 128
            // de una fila, con una petición por hilo se cubren todos.
            k.push(format!("if (osir_pide && osir_gr + {}u < (uint)osir_ng) {{", f.adelanta));
            k.depth += 1;
            let seguidas = |a: &Bloque, b: &Bloque| (a.0, a.1, a.2 + 64) == *b && r.por_r[a.0] == (0, 16);
            let fila_entera = matches!(bloques_a.iter().collect::<Vec<_>>().as_slice(), [a, b] if seguidas(a, b));
            for (i, mm, b) in de_pesos.iter().filter(|x| !fila_entera || Some(&x.2) == bloques_a.first()) {
                let de = en_col_de(b.0, 16 * i + 8 * mm, b.1, b.2, f.adelanta, true);
                k.push(format!("osir_pide_l2({de}{});", if fila_entera { " + 16ul * osir_r" } else { "" }));
            }
            k.depth -= 1;
            k.push("}");
        }
        // Lo que depende solo de los pesos se pide ya, aunque se use al final del grupo.
        let de = de_que(m, &nodos_grupo, &dados, &e.valores, &|s, i| {
            sueltas[0].get(&(s.to_string(), i.to_string())).map_or(7, |x| if punteros[x.0].zona.de_pesos { 2 } else { 1 })
        });
        let soloe = |d: u8| -> Vec<NodeId> { nodos_grupo.iter().zip(&de).filter(|(_, x)| **x & !d == 0).map(|(n, _)| *n).collect() };
        let (de_o, de_t) = (soloe(2), soloe(1));
        let atomos = |i: u32, mm: u32, c: u32, d: u32| {
            let mut a = vec![
                (T, fila_t(c, d)),
                (O, fila_o(i, mm)),
                (G, "(ulong)osir_gr".to_string()),
            ];
            a.extend(de_panel(&fila_o(i, mm)));
            if e.lote.is_some() {
                a.extend(del_lote(""));
            }
            a
        };
        let mut leidos_o: Vec<Leidos> = Vec::new();
        for i in 0..f.f {
            for mm in 0..2 {
                let suyas = k.lee_sueltas(&sueltas[0], &pares, &|q| punteros[q].zona.de_pesos, &|q, mas| en(q, 16 * i + 8 * mm, mas), None)?;
                k.pon_locales(&e.valores, &atomos(i, mm, 0, 0)).ok()?;
                k.leidos = Some(suyas.clone());
                k.nodos(*grupo, &de_o).ok()?;
                leidos_o.push(suyas);
            }
        }
        // Los registros de los pesos.
        for (z, (i, mm, b)) in de_pesos.iter().enumerate() {
            let de = match f.copia {
                MmaCopy::No => format!("osir_lee4((const uint*)({}))", en_col(b.0, 16 * i + 8 * mm, b.1, b.2)),
                _ => format!("osir_sh[(osir_et * {copias}u + {z}u) * {hilos}u + osir_lid()]"),
            };
            k.push(format!("const osir_v4<uint> {} = {de};", bloque(&format!("osir_a{i}{mm}"), *b)));
        }
        let mut hechos = BTreeSet::new();
        for i in 0..f.f {
            for mm in 0..2 {
                k.registros(r.a_de(i % juntas), &format!("osir_a{}{mm}", i / juntas), &format!("osir_a{i}{mm}"), &mut hechos);
            }
        }
        let bloques_b = Reparto::bloques(&r.b);
        for c in 0..f.v {
            // Igual en todo el warp: la instrucción pide los 32 hilos.
            let (fuera, vistos) = (k.lines.len(), k.vistos.clone());
            k.push(format!("if (osir_hay > {}) {{", 8 * c));
            k.depth += 1;
            for b in &bloques_b {
                k.push(format!("const osir_v4<uint> {} = osir_lee4_si(osir_quedan > {}, (const uint*)({}));", bloque(&format!("osir_b{c}"), *b), 8 * c, en_col(b.0, 8 * c, b.1, b.2)));
            }
            k.registros(&r.b, &format!("osir_b{c}"), &format!("osir_b{c}"), &mut hechos);
            let mut leidos_t: Vec<Leidos> = Vec::new();
            for d in 0..2 {
                let fila = 8 * c + d;
                let suyas = k.lee_sueltas(&sueltas[0], &pares, &|q| !punteros[q].zona.de_pesos, &|q, mas| en(q, fila, mas), Some(&format!("osir_quedan_u > {fila}")))?;
                k.pon_locales(&e.valores, &atomos(0, 0, c, d)).ok()?;
                k.leidos = Some(suyas.clone());
                k.nodos(*grupo, &de_t).ok()?;
                leidos_t.push(suyas);
            }
            if directo {
                for i in 0..f.f {
                    k.instrucciones(r, &[i], c, &|i, _| format!("osir_acc{i}_{c}"), None);
                }
            } else {
                k.suma_entera(r, f, c);
                for i in 0..f.f {
                    for mm in 0..2 {
                        for d in 0..2 {
                            let en = format!("[{}]", 2 * mm + d);
                            let (s, acc) = (format!("osir_s{i}{en}"), format!("osir_acc{i}_{c}{en}"));
                            let y = match e.dentro {
                                None => s,
                                Some(dentro) => {
                                    let NodeKind::Fold { acc_ty: st, init: si, .. } = &m.node(dentro).kind else { return None };
                                    let (si, _) = k.expr(si, Some(st)).ok()?;
                                    let suma = if matches!(si.as_str(), "static_cast<int>(0ul)" | "static_cast<uint>(0ul)" | "0.0f") {
                                        s
                                    } else {
                                        k.reduce_step(ReduceOp::Add, st, &si, &s).ok()?
                                    };
                                    let st = k.ty(st).ok()?;
                                    let suma = format!("({st}){suma}");
                                    if por_grupo {
                                        let bit = bit_de(i, mm, c, d);
                                        k.push(format!("if (!({suma} - {suma} == 0.0f)) osir_rg{} |= 1ul << {};", bit / 64, bit % 64));
                                    }
                                    k.dados = HashMap::from([(dentro, suma)]);
                                    k.pon_locales(&e.valores, &atomos(i, mm, c, d)).ok()?;
                                    k.leidos = Some(leidos_o[(2 * i + mm) as usize].iter().chain(&leidos_t[d as usize]).map(|(a, b)| (a.clone(), b.clone())).collect());
                                    // Cada elemento tiene su suma: sus temporales no valen para otro con el mismo texto.
                                    k.nodos(*grupo, &nodos_grupo).ok()?;
                                    let ys = k.salida(*grupo, &[Some(acc_ty.clone())]).ok()?;
                                    let [(y, yt)] = ys.as_slice() else { return None };
                                    if k.ty(yt).ok()? != at {
                                        return None;
                                    }
                                    y.clone()
                                }
                            };
                            let mas = k.reduce_step(*op, acc_ty, &acc, &y).ok()?;
                            k.push(format!("{acc} = {mas};"));
                        }
                    }
                }
            }
            k.depth -= 1;
            k.push("}");
            debug_assert!(k.lines.len() > fuera);
            k.vistos = vistos;
        }
        k.depth -= 1;
        k.push("}");

        // Una operación que atrapa no se puede hacer con las filas de relleno. A partir de aquí son elementos de verdad, y sí puede.
        if k.traps {
            return None;
        }
        // El resto del cuerpo de cada elemento y las escrituras.
        let mut cola = e.trozo.is_some();
        if real {
            (0..raros).for_each(|w| k.push(format!("ulong osir_raros{w} = 0ul;")));
        }
        for tanda in (0..f.f).step_by(de_vez) {
            for c in 0..f.v {
                for mm in 0..2 {
                    for d in 0..2 {
                        let fila_b = 8 * c + d;
                        let (sitio, si) = if apretada {
                            let (fila, col) = (if d == 1 { " + (uint)osir_n" } else { "" }, if mm == 1 { " + 8u" } else { "" });
                            (format!("osir_i0{fila}{col}"), format!("osir_si >> {} & 1u", 2 * mm + d))
                        } else {
                            (sitio_de(tanda, mm, c, d), escribe(tanda, mm, c, d))
                        };
                        k.push(format!("if ({si}) {{"));
                        k.depth += 1;
                        let mut dan = Vec::new();
                        for i in tanda..tanda + de_vez as u32 {
                        let fila_a = 16 * (i / juntas) + 8 * mm;
                        let atomos = atomos(i, mm, c, d);
                        let acc = format!("osir_acc{i}_{c}[{}]", 2 * mm + d);
                        if let Some(b) = e.trozo.filter(|_| cola) {
                            // Las columnas que no llenan una vuelta, de una en una. El orden de la suma no importa.
                            let antes = k.lines.len();
                            (k.vistos, k.leidos) = (None, None);
                            k.dados.clear();
                            k.push("if (osir_cola) {");
                            k.depth += 1;
                            k.pon_locales(&e.valores, &atomos).ok()?;
                            let suma = k.fold(*op, acc_ty, &format!("(osir_ng * {b}ul)"), &vueltas, &u64t, &acc, kv, *grupo);
                            if let Ok(suma) = &suma {
                                k.push(format!("{acc} = {suma};"));
                            }
                            k.depth -= 1;
                            k.push("}");
                            if suma.is_err() {
                                cola = false;
                                k.lines.truncate(antes);
                            }
                        }
                        k.vistos = Some(HashMap::new());
                        let suyas = k.lee_sueltas(&sueltas[1], &HashSet::new(), &|_| true, &|q, mas| en(q, if punteros[q].zona.de_pesos { fila_a } else { fila_b }, mas), None)?;
                        k.dados = HashMap::from([(e.fuera, acc.clone())]);
                        k.leidos = Some(suyas);
                        if real {
                            let bit = bit_de(i, mm, c, d);
                            let (w, bit) = (bit / 64, bit % 64);
                            let raro = if por_grupo { format!(" || (osir_rg{w} >> {bit} & 1ul) != 0ul") } else { String::new() };
                            k.push(format!("if (!({acc} - {acc} == 0.0f){raro}) osir_raros{w} |= 1ul << {bit};"));
                        }
                        k.pon_locales(&e.valores, &atomos).ok()?;
                        k.nodos(body, &nodos_final).ok()?;
                        let ys = k.salida(body, &[Some(out_ty.clone())]).ok()?;
                        let [(y, yt)] = ys.as_slice() else { return None };
                        if k.ty(yt).ok()? != tout {
                            return None;
                        }
                        dan.push(y.clone());
                        }
                        k.push(match dan.as_slice() {
                            [y] => format!("out_buf[{sitio}] = {y};"),
                            _ => format!("osir_pon4(out_buf + ({sitio}), {});", dan.join(", ")),
                        });
                        k.depth -= 1;
                        k.push("}");
                    }
                }
            }
        }
        if !k.atomic_slices.is_empty() {
            return None;
        }
        k.finish();
        if let Some(b) = e.trozo.filter(|_| !cola) {
            guardas.push(format!("{vueltas} % {b}ul == 0ul"));
        }
        let rapido = std::mem::take(&mut k.lines).join("\n");

        // Lo que no cabe en teselas, elemento a elemento.
        (k.vistos, k.leidos, k.depth) = (None, None, 1);
        k.dados.clear();
        k.locals = HashMap::from([(idx_var.to_string(), ("idx".into(), u64t.clone()))]);
        let ys = k.body(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, _)] = ys.as_slice() else { return None };
        k.push(format!("out_buf[gid] = {y};"));
        k.finish();
        let siempre = std::mem::take(&mut k.lines).join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let mut params: Vec<CudaParam> = vec![(tout, "out_buf".into(), false), ("uint".into(), "n".into(), true)];
        let (xp, xb) = k.extra_params_cuda().ok()?;
        params.extend(xp);
        bufs.extend(xb);
        let (lista, pro) = cuda_params(&params);
        // `n`, un número o el argumento que lo lleva, para que el runtime cuente los warps.
        let dato_de = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(c), _) => Some(c.to_string()),
            Expr::Var(v) => Some(format!("@{}", bufs.iter().position(|b| *b == MetalBuffer::Capture(v.clone()))?)),
            _ => None,
        };
        let dato = dato_de(&e.n)?;
        let fname = self.func.name.clone();
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let repite: String = (0..if real { raros } else { 0 })
            .map(|w| {
                // La mitad de tesela del elemento, que son 8 filas de pesos por hilo, y su fila.
                let (cual, media) = (if w == 0 { "osir_cual".to_string() } else { format!("(osir_cual + {}u)", 64 * w) }, format!("osir_media / 2u / {juntas}u * 16ul + osir_media % 2u * 8ul"));
                let fila = if juntas == 1 { "osir_g + 8ul * osir_media".to_string() } else { format!("{juntas}ul * (osir_g + {media}) + osir_media / 2u % {juntas}u") };
                format!(
                    "\t\tfor (; osir_raros{w}; osir_raros{w} &= osir_raros{w} - 1ul) {{\n\
                     \t\t\tconst uint osir_cual = popcount((osir_raros{w} & (0ul - osir_raros{w})) - 1ul), osir_media = {cual} / {dos_v}u;\n\
                     \t\t\tconst ulong idx = ({global}osir_b0 + 2ul * osir_r + 8ul * ({cual} % {dos_v}u / 2u) + osir_cual % 2u) * osir_n + osir_a0 + {fila};\n\
                     \t\t\tconst uint gid = (uint)(idx - osir_lo);\n\
                     {siempre}\n\
                     \t\t}}\n",
                    dos_v = 2 * f.v
                )
            })
            .collect();
        // Los números que el runtime necesita para contar los warps.
        let (lote_dato, lote_pro, lotes, lote_de) = match &e.lote {
            None => (String::new(), String::new(), String::new(), String::new()),
            Some(b) => {
                let v = k.expr(b, Some(&u64t)).ok()?.0;
                (
                    format!(" {}", dato_de(b)?),
                    // De cada lote van todas sus filas, salvo si solo hay uno.
                    format!(
                        "\tconst ulong osir_lt = (ulong)({v});\n\
                         \tosir_ok = osir_ok && osir_lt != 0ul;\n\
                         \tconst ulong osir_la = osir_ok ? osir_ta / osir_lt : 0ul, osir_lm = osir_ok ? osir_tb / osir_lt : 0ul;\n\
                         \tconst ulong osir_lb = osir_la == osir_lm ? osir_ta - osir_la * osir_lt : 0ul;\n\
                         \tconst ulong osir_le = osir_la == osir_lm ? osir_tb - osir_la * osir_lt + 1ul : osir_lt, osir_tm = osir_le - 1ul;\n\
                         {lote_antes}"
                    ),
                    " * (osir_lm - osir_la + 1ul)".to_string(),
                    format!("\t\tconst ulong osir_l = osir_la + osir_warp / (osir_np * osir_nx), osir_wl = osir_warp % (osir_np * osir_nx);\n{lote_warp}"),
                )
            }
        };
        let con_lote = e.lote.is_some();
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic CUDA kernel lowered from RVSDG `par_for` in `{fname}`, con núcleos tensor ({forma}, {detalle})\n\
             // Buffers: {desc}\n\
             extern \"C\" __global__ void {name}(\n{lista}) {{\n{pro}\
             \t// osir-lanes 32: un warp por tesela\n\
             \t// osir-tile {filas_a} {filas_a} {filas_a} {filas_b} {dato}{lote_dato}: {filas_a} filas de pesos por {filas_b} de entrada\n\
             \t// osir-forma {desde}{unica} {hilos} {filas_a} {filas_b} {name}: desde cuántas filas de entrada, y con qué bloque y teselas\n\
             \tconst uint osir_lane = osir_gid() % 32u, osir_g = osir_lane / 4u, osir_r = osir_lane % 4u;\n\
             \tconst ulong osir_warp = (ulong)(osir_gid() / 32u);\n\
             \tconst ulong osir_nw = osir_hilos() >= 32u ? (ulong)(osir_hilos() / 32u) : ((ulong)n + {menos}ul) / {filas_a}ul;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
             \tconst ulong osir_n = (ulong)({n});\n\
             #if OSIR_COOP\n\
             \tbool osir_ok = osir_n != 0ul, osir_ov = false;\n\
             \t// Filas de entrada [ta, tb] y de pesos [oa, ob): si hay varias de entrada, con todas las de pesos.\n\
             \tconst ulong osir_ta = osir_ok ? osir_lo / osir_n : 0ul;\n\
             \tconst ulong osir_tb = osir_ok ? (osir_hi - 1ul) / osir_n : 0ul;\n\
             \tconst bool osir_una = osir_ta == osir_tb;\n\
             \tconst ulong osir_oa = osir_una ? osir_lo - osir_ta * osir_n : 0ul;\n\
             \tconst ulong osir_ob = osir_una ? osir_hi - osir_ta * osir_n : osir_n;\n\
             \tconst ulong osir_ng = {vueltas}{entre};\n\
             {lote_pro}\
             {sobran}\
             \tosir_ok = osir_ok && osir_ng != 0ul && osir_ng <= 0xfffffffful && osir_ob - osir_oa >= {filas_a}ul;\n\
             \tosir_ok = osir_ok && {guardas};\n\
             \tconst ulong osir_np = (osir_ob - osir_oa + {menos}ul) / {filas_a}ul, osir_nx = {una_x};\n\
             \tif (osir_ok && !osir_ov && osir_np * osir_nx{lotes} <= osir_nw) {{\n\
             \t\tif (osir_warp >= osir_np * osir_nx{lotes}) return;\n\
             {lote_de}\
             \t\t// Cada {p} grupos de filas de pesos van seguidos, y con ellos todas las de entrada: los warps de un bloque leen lo mismo.\n\
             \t\tconst ulong osir_banda = {warp} / ({p}ul * osir_nx), osir_en = {warp} - osir_banda * {p}ul * osir_nx;\n\
             \t\tconst ulong osir_ancha = osir_np - osir_banda * {p}ul < {p}ul ? osir_np - osir_banda * {p}ul : {p}ul;\n\
             \t\t// Las últimas filas de pesos repiten las que falten para una tesela, sin escribirlas.\n\
             \t\tconst ulong osir_a1 = osir_oa + (osir_banda * {p}ul + osir_en % osir_ancha) * {filas_a}ul;\n\
             \t\tconst ulong osir_a0 = osir_a1 + {filas_a}ul > osir_ob ? osir_ob - {filas_a}ul : osir_a1;\n\
             \t\tconst ulong osir_b0 = {primera_b} + osir_en / osir_ancha * {filas_b}ul;\n\
             \t\t// Las filas de entrada que hay, y las que quedan desde la primera de este hilo en B y en el resultado.\n\
             {hay}\
             {pide}\
             \t\tconst int osir_quedan = osir_hay - (int)osir_g, osir_quedan_u = osir_hay - (int)(2u * osir_r);\n\
             {rapido}\n\
             {repite}\
             {sub_flag_2}\
             \t\treturn;\n\
             \t}}\n\
             #endif\n\
             \tfor (ulong osir_i = osir_warp * 32ul + osir_lane; osir_i < (ulong)n; osir_i += osir_nw * 32ul) {{\n\
             \t\tconst uint gid = (uint)osir_i;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             {siempre}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            una_x = if con_lote { format!("(osir_le - osir_lb + {}ul) / {filas_b}ul", filas_b - 1) } else { format!("(osir_tb - osir_ta + {filas_b}ul) / {filas_b}ul") },
            warp = if con_lote { "osir_wl" } else { "osir_warp" },
            primera_b = if con_lote { "osir_lb" } else { "osir_ta" },
            hay = if con_lote {
                format!(
                    "\t\tconst ulong osir_fin = osir_l * osir_lt + osir_le <= osir_tb + 1ul ? osir_le : osir_tb + 1ul - osir_l * osir_lt;\n\
                     \t\tif (osir_b0 >= osir_fin) return; // El último lote puede no estar entero.\n\
                     \t\tconst int osir_hay = osir_fin - osir_b0 < {filas_b}ul ? (int)(osir_fin - osir_b0) : {filas_b};\n"
                )
            } else {
                format!("\t\tconst int osir_hay = osir_tb + 1ul - osir_b0 < {filas_b}ul ? (int)(osir_tb + 1ul - osir_b0) : {filas_b};\n")
            },
            pide = if f.adelanta > 0 { format!("\t\tconst bool osir_pide = osir_en / osir_ancha % {}ul == 0ul;\n", f.x) } else { String::new() },
            forma = f.nombre(),
            detalle = format_args!("{} bits, {} por grupo", r.ancho, r.instrucciones() * (f.f * f.v) as usize),
            desc = describe(&bufs),
            unica = if f.unica { format!("u{}", f.por_procesador(f.registros(r, e.dentro.is_some()))) } else { String::new() },
            hilos = 32 * f.p * f.x,
            menos = filas_a - 1,
            base = if k.ranged { "osir_base" } else { "0ul" },
            sobran = e.trozo.filter(|_| cola).map_or(String::new(), |b| format!("\tconst bool osir_cola = osir_ng * {b}ul != {vueltas};\n")),
            entre = e.trozo.map_or(String::new(), |b| format!(" / {b}ul")),
            guardas = guardas.join(" && "),
            p = f.p,
            sub_flag_2 = sub_flag,
        );
        let kernel = MetalKernel {
            function: fname,
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile: filas_a,
        };
        Some((text, kernel))
    }
}

/// Las lecturas ya hechas: (slice, nombre del índice) -> (variable C, tipo).
pub(super) type Leidos = HashMap<(String, String), (String, TypeExpr)>;

impl KernelBuilder<'_> {
    /// Los nombres que valen un índice, por su polinomio.
    fn pon_locales(&mut self, valores: &Entorno, atomos: &[(&str, String)]) -> MResult<()> {
        self.locals.clear();
        for (v, x) in valores {
            if let Valor::Indice(p) = x {
                let c = self.poli(p, atomos)?;
                self.locals.insert(v.clone(), (c, TypeExpr::u64_wrap()));
            }
        }
        Ok(())
    }

    /// Lee lo que pide `cuales` de las lecturas sueltas. Con `si`, ceros cuando no se cumple.
    fn lee_sueltas(&mut self, sueltas: &Sueltas, pares: &HashSet<(usize, u64)>, cuales: &dyn Fn(usize) -> bool, en: &dyn Fn(usize, u64) -> String, si: Option<&str>) -> Option<Leidos> {
        let mut orden: Vec<_> = sueltas.iter().filter(|(_, x)| cuales(x.0)).collect();
        orden.sort_by_key(|(c, x)| (x.0, x.1, (*c).clone()));
        let mut hechas: HashMap<(usize, u64), String> = HashMap::new();
        let mut salen = HashMap::new();
        for (clave, (q, mas, elem)) in orden {
            let et = self.ty(elem).ok()?;
            let v = match hechas.get(&(*q, *mas)) {
                Some(v) => v.clone(),
                None => {
                    let par = if pares.contains(&(*q, *mas)) { Some(*mas) } else { mas.checked_sub(4).filter(|m| pares.contains(&(*q, *m))) };
                    match par {
                        Some(p) => {
                            let v = self.fresh();
                            self.push(format!("const osir_v2 {v} = osir_lee2_si({}, (const uint*)({}));", si.unwrap_or("true"), en(*q, p)));
                            hechas.insert((*q, p), format!("as_type<{et}>({v}.x)"));
                            hechas.insert((*q, p + 4), format!("as_type<{et}>({v}.y)"));
                            hechas[&(*q, *mas)].clone()
                        }
                        None => {
                            let v = self.fresh();
                            self.push(format!("{et} {v} = {et}();"));
                            let lee = format!("{v} = *(const {et}*)({});", en(*q, *mas));
                            self.push(match si {
                                Some(c) => format!("if ({c}) {{ {lee} }}"),
                                None => lee,
                            });
                            hechas.insert((*q, *mas), v.clone());
                            v
                        }
                    }
                }
            };
            salen.insert(clave.clone(), (v, elem.clone()));
        }
        Some(salen)
    }

    /// Los registros de un lado que hay que formar moviendo bits o partiendo un f32, cada uno en su temporal.
    /// `leido` es de quién son los bloques, y `quien`, de quién los registros.
    fn registros(&mut self, lado: &[Vec<Registro>], leido: &str, quien: &str, hechos: &mut BTreeSet<String>) {
        for (p, unidades) in lado.iter().enumerate() {
            for (u, reg) in unidades.iter().enumerate() {
                // Lo que queda de una palabra al quitarle `nivel` veces sus 16 bits altos.
                for t in &reg.trozos {
                    let suyo = bloque(leido, t.en());
                    let w = palabra(&suyo, t.palabra);
                    for nivel in 1..=t.nivel {
                        let nombre = format!("{suyo}_{}_{nivel}", t.palabra);
                        if hechos.insert(nombre.clone()) {
                            let de = if nivel == 1 { w.clone() } else { format!("{suyo}_{}_{}", t.palabra, nivel - 1) };
                            self.push(format!("const uint {nombre} = osir_resto16({de});"));
                        }
                    }
                }
                let partes: Vec<String> = reg
                    .trozos
                    .iter()
                    .map(|t| {
                        let bloque = bloque(leido, t.en());
                        let w = if t.nivel == 0 { palabra(&bloque, t.palabra) } else { format!("{bloque}_{}_{}", t.palabra, t.nivel) };
                        let movida = match t.desp {
                            0 => w,
                            d if d > 0 => format!("({w} >> {d})"),
                            d => format!("({w} << {})", -d),
                        };
                        if t.recorta() { format!("({movida} & 0x{:x}u)", t.masc) } else { movida }
                    })
                    .chain((reg.fijo != 0).then(|| format!("0x{:x}u", reg.fijo)))
                    .collect();
                let texto = if partes.is_empty() { "0u".to_string() } else { partes.join(" | ") };
                self.push(format!("const uint {quien}r{p}_{u} = {texto};"));
            }
        }
    }

    /// Las instrucciones de las filas de pesos `cuales` por el bloque `c` de filas de entrada, solo las que valen 2^`exp` si se dice.
    fn instrucciones(&mut self, r: &Reparto, cuales: &[u32], c: u32, acc: &dyn Fn(u32, u32) -> String, exp: Option<u32>) {
        let unidades = r.a.first().map_or(0, Vec::len);
        for u in (0..unidades).step_by(2) {
            for i in cuales {
                for (pa, a) in r.planos_a.iter().enumerate() {
                    for (pb, b) in r.planos_b.iter().enumerate() {
                        let real = r.ancho == 16;
                        let suyo = if real { 0 } else { a.desde + b.desde };
                        if exp.is_some_and(|e| e != suyo) || suyo >= 32 {
                            continue;
                        }
                        let tipo = |p: &Plano| format!("{}{}", if p.signo { 's' } else { 'u' }, r.ancho);
                        let nombre = match (real, a.desde) {
                            (true, 0) => "f16".to_string(),
                            (true, _) => "bf16".to_string(),
                            _ => tipo(a) + &tipo(b),
                        };
                        self.push(format!(
                            "osir_mma_{nombre}({}, osir_a{i}0r{pa}_{u}, osir_a{i}1r{pa}_{u}, osir_a{i}0r{pa}_{v}, osir_a{i}1r{pa}_{v}, osir_b{c}r{pb}_{u}, osir_b{c}r{pb}_{v});",
                            acc(*i, suyo),
                            v = u + 1,
                        ));
                    }
                }
            }
        }
    }

    /// `osir_s{i}`: la suma de productos de enteros de un grupo. Cada exponente vale 2^`exp`: o se suman todos en el mismo sitio, del más
    /// alto al más bajo y multiplicando entre medias, o cada uno aparte y se juntan al final. Es la misma suma módulo 2^32.
    fn suma_entera(&mut self, r: &Reparto, f: &Forma, c: u32) {
        let t = if r.ancho == 16 { "float" } else { "int" };
        let exps = r.exponentes();
        let filas: Vec<u32> = (0..f.f).collect();
        if f.aparte && exps.len() > 1 {
            for i in &filas {
                for x in &exps {
                    self.push(format!("int osir_s{i}_{x}[4] = {{0, 0, 0, 0}};"));
                }
            }
            self.instrucciones(r, &filas, c, &|i, x| format!("osir_s{i}_{x}"), None);
            for i in &filas {
                let junta = |j: u32| {
                    let mut e = format!("(uint)osir_s{i}_{}[{j}]", exps[0]);
                    for p in exps.windows(2) {
                        e = format!("({e} * {}u + (uint)osir_s{i}_{}[{j}])", 1u32 << (p[0] - p[1]), p[1]);
                    }
                    format!("(int)({e} * {}u)", 1u32 << exps[exps.len() - 1])
                };
                self.push(format!("const int osir_s{i}[4] = {{{}}};", (0..4).map(junta).collect::<Vec<_>>().join(", ")));
            }
            return;
        }
        for i in &filas {
            self.push(format!("{t} osir_s{i}[4] = {{0, 0, 0, 0}};"));
        }
        for (z, x) in exps.iter().enumerate() {
            self.instrucciones(r, &filas, c, &|i, _| format!("osir_s{i}"), (t == "int").then_some(*x));
            let baja = x - exps.get(z + 1).copied().unwrap_or(0);
            if baja > 0 {
                for i in &filas {
                    self.push(format!("osir_por2(osir_s{i}, {baja}u);"));
                }
            }
        }
    }
}
