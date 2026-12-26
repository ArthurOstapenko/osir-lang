//! `io.stream`: un anillo de puestos (spec/io.md §3.4).
//!
//! `feed` llena los puestos y `drain` los recoge, los dos en orden. A partir del segundo bloque en
//! vuelo hay más hilos, que duran lo que el anillo:
//!
//! - los trabajadores: toman en orden los bloques que nadie ha tomado y les pasan `work`. Hay los
//!   que hagan falta, uno por puesto como mucho;
//! - el de `feed`, si lo que hacen `feed` y `drain` no se estorba: así quien escribe no para a
//!   leer. Llena los mismos puestos que si fueran por turnos, también cuando `drain` corta;
//! - el de `order`, que espera a cada `work` y pasa por su puesto en orden.
//!
//! Con cinco funciones cada puesto son dos búferes, el de entrada y el de salida, uno detrás del
//! otro. El trabajador pasa por `fill` y por `work`. `order` solo lee la entrada, así que espera a
//! `fill` y no a `work`, y va a la vez que él. `drain` espera a los dos.
//!
//! Lo que comparten va en una estructura en la pila de quien llama, con su cerrojo. Quien llama
//! no vuelve hasta que todos han acabado. Quien necesita un bloque que nadie ha tomado lo hace él
//! mismo: por eso un solo bloque no crea hilos, y si no se puede crear uno todo sigue.
use super::*;

const MAX: u64 = osir_core::STREAM_SLOTS;
const PAGE: u64 = 16384;

/// Los campos de la estructura compartida. Detrás van los argumentos de `feed`, los de `order`
/// y los de `work`. Un `mutex` o un `cond` ocupa 64 bytes en macOS y 48 en Linux, como mucho.
#[derive(Clone, Copy)]
enum At {
    Mutex,
    /// Se avisa cuando hay otro puesto lleno o no va a haber más.
    Fed,
    /// Se avisa cuando otro puesto ha pasado por `order`.
    Ready,
    /// Se avisa cuando queda un puesto libre o `drain` corta.
    Room,
    /// Se avisa cuando hay un bloque que tomar.
    Work,
    /// Se avisa cuando un bloque ha pasado por `work`.
    Over,
    /// Se avisa cuando un bloque ha pasado por `fill`.
    Filled,
    /// Puestos llenados, recogidos y pasados por `order`, desde el principio.
    Head,
    Tail,
    Done,
    /// Bloques que ya ha tomado alguien para pasarles `work`.
    Taken,
    /// Trabajadores que esperan o que acaban de crearse, y todos los creados.
    Idle,
    Made,
    /// `feed` no ha dicho todavía que no hay más.
    Open,
    /// Ya no habrá más bloques: acaban los trabajadores y el hilo de `order`.
    Closed,
    /// `drain` ha cortado.
    Stopped,
    Slots,
    /// Lo que ocupa un puesto y lo que mide el búfer que ve `feed`.
    Size,
    Bytes,
    /// El búfer de salida: dónde empieza dentro del puesto y cuánto mide.
    Out,
    Wide,
    /// Por puesto, su memoria sin alinear, o nulo si no se ha llenado nunca.
    Raw,
    Tids,
    /// Por puesto, uno más que el último bloque que ha pasado por `work`.
    Ended,
    /// Lo mismo con `fill`.
    Full,
    Args,
}

/// Un argumento ya evaluado: tipo, atributos y registro.
type Arg = (String, String, String);

fn split_arg(a: &str) -> Arg {
    let (ty, reg) = a.rsplit_once(' ').unwrap_or((a, ""));
    let (ty, attrs) = ty.split_once(' ').unwrap_or((ty, ""));
    (ty.into(), attrs.into(), reg.into())
}

fn field(cty: &str, p: &str, f: usize) -> String {
    format!("getelementptr inbounds {cty}, ptr {p}, i32 0, i32 {f}")
}

/// Lee de la estructura los argumentos desde `from` y los da para la llamada.
fn load_args(t: &mut String, cty: &str, from: usize, args: &[Arg]) -> String {
    let mut out = String::new();
    for (j, (ty, attrs, _)) in args.iter().enumerate() {
        let _ = writeln!(t, "  %q{j} = {}\n  %a{j} = load {ty}, ptr %q{j}", field(cty, "%c", from + j));
        let _ = write!(out, ", {ty} {attrs} %a{j}");
    }
    out
}

impl Em<'_> {
    pub(super) fn gen_stream(&mut self, b: &mut Body, node: &Node, args: &[Expr]) -> LResult<Vec<V>> {
        let NodeKind::Io { regions: names, .. } = &node.kind else {
            return Err(self.err("`io.stream` outside its node"));
        };
        let parts = osir_core::stream_args(self.module, names, args).ok_or_else(|| self.err("`io.stream` with unknown functions"))?;
        let fs: Vec<FnDecl> = names.iter().filter_map(|n| self.module.find_function(n).cloned()).collect();
        let last = fs.len() - 1;
        let (split, roles) = (osir_core::stream_split(names), osir_core::stream_roles(names));
        let order = roles.contains(&StreamRole::Order);
        let threads = self.plan.cpu_threads > 1;
        let overlap = threads && osir_core::stream_overlaps(self.module, names);
        let helped = overlap || threads && order;
        let k = self.id();
        let slots = self.index_reg(b, &args[0])?;
        let bytes = self.index_reg(b, &args[1])?;
        let wide = if split { self.index_reg(b, &args[2])? } else { "0".into() };
        // Los argumentos se evalúan una vez, antes del anillo.
        let mut given: Vec<Vec<Expr>> = Vec::new();
        let mut bound: Vec<String> = Vec::new();
        for (j, (f, own)) in fs.iter().zip(parts).enumerate() {
            let mut vars = Vec::new();
            for (i, ((_, ty), a)) in f.params[roles[j].sides(split).len()..].iter().zip(own).enumerate() {
                let name = format!("$arg{k}.{j}.{i}");
                let v = if ty.is_erased() { V::Tok } else { self.eval(b, a, Some(ty))? };
                b.vals.insert(name.clone(), v);
                bound.push(name.clone());
                vars.push(Expr::Var(name));
            }
            given.push(vars);
        }
        // Los de la función `j`, sin los búferes del puesto, que los pone cada hilo.
        let mut own = |em: &mut Self, j: usize| -> LResult<Vec<Arg>> {
            let decl = FnDecl { params: fs[j].params[roles[j].sides(split).len()..].to_vec(), ..fs[j].clone() };
            Ok(em.call_args(b, &decl, &given[j])?.iter().map(|a| split_arg(a)).collect())
        };
        let feeds = own(self, 0)?;
        let fills = if split { own(self, 1)? } else { Vec::new() };
        let works = own(self, 1 + usize::from(split))?;
        let orders = if order { own(self, last - 1)? } else { Vec::new() };

        let [some, few, one, small, ok] = ["stz", "stm", "stn", "sts", "stok"].map(|x| self.tmp(x));
        emit(b, format!("{some} = icmp ne i64 {slots}, 0"));
        emit(b, format!("{few} = icmp ule i64 {slots}, {MAX}"));
        emit(b, format!("{one} = and i1 {some}, {few}"));
        emit(b, format!("{small} = icmp ule i64 {bytes}, {}", 1u64 << 48));
        emit(b, format!("{ok} = and i1 {one}, {small}"));
        self.trap_unless(b, &ok);
        if split {
            let fits = self.tmp("stok");
            emit(b, format!("{fits} = icmp ule i64 {wide}, {}", 1u64 << 48));
            self.trap_unless(b, &fits);
        }
        // Cada búfer, en sus páginas.
        let whole = |em: &mut Self, b: &mut Body, bytes: &str| {
            let [round, pages, none, size] = ["str", "stq", "stw", "stst"].map(|x| em.tmp(x));
            emit(b, format!("{round} = add i64 {bytes}, {}", PAGE - 1));
            emit(b, format!("{pages} = and i64 {round}, -{PAGE}"));
            emit(b, format!("{none} = icmp eq i64 {pages}, 0"));
            emit(b, format!("{size} = select i1 {none}, i64 {PAGE}, i64 {pages}"));
            size
        };
        let first = whole(self, b, &bytes);
        let size = if split {
            let (second, both) = (whole(self, b, &wide), self.tmp("stst"));
            emit(b, format!("{both} = add i64 {first}, {second}"));
            both
        } else {
            first.clone()
        };

        // La estructura compartida.
        let rest: Vec<&Arg> = feeds.iter().chain(&orders).chain(&fills).chain(&works).collect();
        let cty = format!(
            "{{ {} i64, i64, i64, i64, i64, i64, i1, i1, i1, i64, i64, i64, i64, i64, [{MAX} x ptr], [{MAX} x ptr], [{MAX} x i64], [{MAX} x i64]{} }}",
            "[128 x i8], ".repeat(7),
            rest.iter().map(|(t, ..)| format!(", {t}")).collect::<String>()
        );
        let [ctx, feeder, orderer, feeding, ordering, tried] = ["stc", "stft", "stot", "stfm", "stom", "sttry"].map(|x| self.tmp(x));
        let _ = writeln!(b.entry_allocas, "  {ctx} = alloca {cty}, align 16");
        if helped {
            for (p, ty) in [(&feeder, "ptr"), (&orderer, "ptr"), (&feeding, "i1"), (&ordering, "i1"), (&tried, "i1")] {
                let _ = writeln!(b.entry_allocas, "  {p} = alloca {ty}, align 8");
            }
            for p in [&feeding, &ordering, &tried] {
                emit(b, format!("store i1 false, ptr {p}"));
            }
        }
        let f = |em: &mut Self, b: &mut Body, at: At| -> String {
            let p = em.tmp("stf");
            emit(b, format!("{p} = {}", field(&cty, &ctx, at as usize)));
            p
        };
        use At::*;
        let [mutex, fed, ready, room, work, over, headp, tailp, donep, takenp, idlep, madep, openp, closedp, stoppedp, ended] =
            [Mutex, Fed, Ready, Room, Work, Over, Head, Tail, Done, Taken, Idle, Made, Open, Closed, Stopped, Ended].map(|at| f(self, b, at));
        for (at, v) in [(Slots, &slots), (Size, &size), (Bytes, &bytes), (Out, &first), (Wide, &wide)] {
            let p = f(self, b, at);
            emit(b, format!("store i64 {v}, ptr {p}"));
        }
        let tag = format!("{}.{k}", self.fname);
        self.decl(CALLOC.into());
        self.decl(FREE.into());
        self.decl("declare ptr @llvm.ptrmask.p0.i64(ptr, i64)".into());
        self.heap_sites += 1;
        let raws = f(self, b, Raw);
        emit(b, format!("store [{MAX} x ptr] zeroinitializer, ptr {raws}"));
        for p in [&headp, &tailp, &donep, &takenp, &idlep, &madep] {
            emit(b, format!("store i64 0, ptr {p}"));
        }
        emit(b, format!("store [{MAX} x i64] zeroinitializer, ptr {ended}"));
        // Con cinco funciones también se espera a que un bloque pase por `fill`.
        let filled = f(self, b, Filled);
        let mut conds = vec![&fed, &ready, &room, &work, &over];
        if split {
            conds.push(&filled);
            let full = f(self, b, Full);
            emit(b, format!("store [{MAX} x i64] zeroinitializer, ptr {full}"));
        }
        for (p, v) in [(&openp, true), (&closedp, false), (&stoppedp, false)] {
            emit(b, format!("store i1 {v}, ptr {p}"));
        }
        for (j, (ty, _, reg)) in rest.iter().enumerate() {
            let p = self.tmp("stf");
            emit(b, format!("{p} = {}", field(&cty, &ctx, Args as usize + j)));
            emit(b, format!("store {ty} {reg}, ptr {p}"));
        }
        if threads {
            self.decl("declare i32 @pthread_create(ptr, ptr, ptr, ptr)".into());
            self.decl("declare i32 @pthread_join(ptr, ptr)".into());
            for d in [
                "mutex_init(ptr, ptr)",
                "mutex_lock(ptr)",
                "mutex_unlock(ptr)",
                "mutex_destroy(ptr)",
                "cond_init(ptr, ptr)",
                "cond_wait(ptr, ptr)",
                "cond_signal(ptr)",
                "cond_broadcast(ptr)",
                "cond_destroy(ptr)",
            ] {
                self.decl(format!("declare i32 @pthread_{d}"));
            }
            emit(b, format!("call i32 @pthread_mutex_init(ptr {mutex}, ptr null)"));
            for c in &conds {
                emit(b, format!("call i32 @pthread_cond_init(ptr {c}, ptr null)"));
            }
        }
        self.stream_slots(&tag, &cty);
        let skip = feeds.len() + orders.len();
        if split {
            self.stream_passes(&tag, &cty, (&names[1], &names[2]), skip, (&fills, &works), threads);
        } else {
            self.stream_work(&tag, &cty, &names[1], skip, &works);
        }
        self.stream_step(&tag, &cty, &names[0], &feeds, threads);
        if threads {
            self.stream_workers(&tag, &cty, split);
        }
        if overlap {
            self.stream_feeder(&tag, &cty);
        }
        if helped && order {
            self.stream_orderer(&tag, &cty, &names[last - 1], feeds.len(), &orders, split);
        }

        let l = |x: &str| format!("st{k}.{x}");
        let sides = [format!("$slot{k}"), format!("$slot{k}o")];
        // Los búferes del puesto del contador `n`, para llamar desde aquí.
        let place = |em: &mut Self, b: &mut Body, n: &str| {
            let p = em.tmp("stp");
            emit(b, format!("{p} = call ptr @osir.stream.slot.{tag}(ptr {ctx}, i64 {n})"));
            let mut put = |name: &String, p: &str, len: &str| {
                let sv = SliceV {
                    name: name.clone(),
                    elem: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
                    len: len.into(),
                    mem: Mem::Scalar(p.into()),
                    attrs: PtrAttrs { noalias: true, readonly: false, writeonly: false },
                    atomic: None,
                };
                b.vals.insert(name.clone(), V::Slice(Rc::new(sv)));
            };
            put(&sides[0], &p, &bytes);
            if split {
                let q = em.tmp("stp");
                put(&sides[1], &q, &wide);
                emit(b, format!("{q} = getelementptr inbounds i8, ptr {p}, i64 {first}"));
            }
        };
        let run = |em: &mut Self, b: &mut Body, j: usize| -> LResult<Option<String>> {
            let mut full: Vec<Expr> = roles[j].sides(split).iter().map(|s| Expr::Var(sides[usize::from(s.out)].clone())).collect();
            full.extend(given[j].iter().cloned());
            Ok(match em.gen_call(b, &names[j], &full)?.first() {
                Some(V::S(r, _)) => Some(r.clone()),
                _ => None,
            })
        };
        let load = |em: &mut Self, b: &mut Body, ty: &str, p: &str| {
            let r = em.tmp("stv");
            emit(b, format!("{r} = load {ty}, ptr {p}"));
            r
        };
        let lock = |b: &mut Body| emit(b, format!("call i32 @pthread_mutex_lock(ptr {mutex})"));
        let unlock = |b: &mut Body| emit(b, format!("call i32 @pthread_mutex_unlock(ptr {mutex})"));
        let wake = |b: &mut Body, c: &str| emit(b, format!("call i32 @pthread_cond_broadcast(ptr {c})"));
        let go = |b: &mut Body, to: &str| emit(b, format!("br label %{to}"));
        let fork = |b: &mut Body, c: &str, yes: &str, no: &str| emit(b, format!("br i1 {c}, label %{yes}, label %{no}"));
        // Espera al hilo de `t`, si `made`, y sigue en `next`.
        let join = |em: &mut Self, b: &mut Body, made: &str, t: &str, next: &str| {
            let yes = em.lbl("stjoin");
            fork(b, made, &yes, next);
            block(b, &yes);
            let id = load(em, b, "ptr", t);
            emit(b, format!("call i32 @pthread_join(ptr {id}, ptr null)"));
            go(b, next);
        };
        // Espera a que el puesto del bloque `n` esté listo para `drain`.
        let arrive = |em: &mut Self, b: &mut Body, n: &str, next: &str| -> LResult<()> {
            if helped && order {
                let [look, seen, sleep, there, alone] = ["stlook", "stseen", "stslp", "stthere", "stown"].map(|x| em.lbl(x));
                let made = load(em, b, "i1", &ordering);
                fork(b, &made, &look, &alone);
                block(b, &look);
                lock(b);
                go(b, &seen);
                block(b, &seen);
                let done = load(em, b, "i64", &donep);
                let has = em.tmp("sthas");
                emit(b, format!("{has} = icmp ugt i64 {done}, {n}"));
                fork(b, &has, &there, &sleep);
                block(b, &sleep);
                emit(b, format!("call i32 @pthread_cond_wait(ptr {ready}, ptr {mutex})"));
                go(b, &seen);
                block(b, &there);
                unlock(b);
                if split {
                    emit(b, format!("call void @osir.stream.finish.{tag}(ptr {ctx}, i64 {n})"));
                }
                go(b, next);
                block(b, &alone);
            }
            if threads {
                emit(b, format!("call void @osir.stream.finish.{tag}(ptr {ctx}, i64 {n})"));
            }
            if order {
                run(em, b, last - 1)?;
            }
            go(b, next);
            Ok(())
        };
        go(b, &l("top"));

        // --- Llenar, mientras no haya un hilo que lo haga.
        block(b, &l("top"));
        if overlap {
            let made = load(self, b, "i1", &feeding);
            fork(b, &made, &l("take"), &l("look"));
            block(b, &l("look"));
        }
        let hd = load(self, b, "i64", &headp);
        let tl = load(self, b, "i64", &tailp);
        let open = load(self, b, "i1", &openp);
        let [busy, free, both, more] = ["stu", "strm", "stgo", "stmore"].map(|x| self.tmp(x));
        emit(b, format!("{busy} = sub i64 {hd}, {tl}"));
        emit(b, format!("{free} = icmp ult i64 {busy}, {slots}"));
        emit(b, format!("{both} = and i1 {open}, {free}"));
        fork(b, &both, &l("feed"), &l("take"));
        block(b, &l("feed"));
        emit(b, format!("{more} = call zeroext i1 @osir.stream.step.{tag}(ptr {ctx})"));
        if helped {
            // Con un segundo bloque en vuelo ya compensa la ayuda. Se intenta una vez.
            fork(b, &more, &l("fed"), &l("top"));
            block(b, &l("fed"));
            let was = load(self, b, "i1", &tried);
            let [first, not] = ["stfst", "stnt"].map(|x| self.tmp(x));
            emit(b, format!("{first} = icmp eq i64 {busy}, 0"));
            emit(b, format!("{not} = or i1 {first}, {was}"));
            fork(b, &not, &l("top"), &l("help"));
            block(b, &l("help"));
            emit(b, format!("store i1 true, ptr {tried}"));
            emit(b, format!("store i64 {tl}, ptr {donep}"));
            for (on, what, t, made) in [(order, "orderer", &orderer, &ordering), (overlap, "feeder", &feeder, &feeding)] {
                if on {
                    let [r, yes] = ["stpc", "stmade"].map(|x| self.tmp(x));
                    emit(b, format!("{r} = call i32 @pthread_create(ptr {t}, ptr null, ptr @osir.stream.{what}.{tag}, ptr {ctx})"));
                    emit(b, format!("{yes} = icmp eq i32 {r}, 0"));
                    emit(b, format!("store i1 {yes}, ptr {made}"));
                }
            }
        }
        go(b, &l("top"));

        // --- Recoger el siguiente, cuando esté.
        block(b, &l("take"));
        let tl = load(self, b, "i64", &tailp);
        if overlap {
            let made = load(self, b, "i1", &feeding);
            fork(b, &made, &l("wait"), &l("idle"));
            block(b, &l("wait"));
            lock(b);
            go(b, &l("seen"));
            block(b, &l("seen"));
            let hd = load(self, b, "i64", &headp);
            let open = load(self, b, "i1", &openp);
            let has = self.tmp("sthas");
            emit(b, format!("{has} = icmp ugt i64 {hd}, {tl}"));
            fork(b, &has, &l("some"), &l("none"));
            block(b, &l("none"));
            fork(b, &open, &l("sleep"), &l("over"));
            block(b, &l("sleep"));
            emit(b, format!("call i32 @pthread_cond_wait(ptr {fed}, ptr {mutex})"));
            go(b, &l("seen"));
            block(b, &l("over"));
            unlock(b);
            go(b, &l("done"));
            block(b, &l("some"));
            unlock(b);
            go(b, &l("next"));
            block(b, &l("idle"));
        }
        let hd = load(self, b, "i64", &headp);
        let idle = self.tmp("stidle");
        emit(b, format!("{idle} = icmp eq i64 {hd}, {tl}"));
        fork(b, &idle, &l("done"), &l("next"));
        block(b, &l("next"));
        place(self, b, &tl);
        arrive(self, b, &tl, &l("ready"))?;
        block(b, &l("ready"));
        let more = run(self, b, last)?.ok_or_else(|| self.err("`io.stream` needs a `bool` from its functions"))?;
        let tl2 = self.tmp("stl");
        emit(b, format!("{tl2} = add i64 {tl}, 1"));
        fork(b, &more, &l("on"), &l("halt"));
        block(b, &l("on"));
        if overlap {
            lock(b);
        }
        emit(b, format!("store i64 {tl2}, ptr {tailp}"));
        if overlap {
            wake(b, &room);
            unlock(b);
        }
        go(b, &l("top"));

        // --- Cortar: se acaba de llenar el anillo, como si se hubiera llenado antes de recoger
        // este bloque, y se espera a los que siguen, que aún usan sus puestos.
        block(b, &l("halt"));
        if overlap {
            let made = load(self, b, "i1", &feeding);
            fork(b, &made, &l("stop"), &l("halted"));
            block(b, &l("stop"));
            lock(b);
            emit(b, format!("store i1 true, ptr {stoppedp}"));
            wake(b, &room);
            unlock(b);
            join(self, b, "true", &feeder, &l("stopped"));
            block(b, &l("stopped"));
            emit(b, format!("store i1 false, ptr {feeding}"));
            go(b, &l("halted"));
            block(b, &l("halted"));
        }
        emit(b, format!("store i64 {tl2}, ptr {tailp}"));
        go(b, &l("quit"));
        block(b, &l("quit"));
        let left = load(self, b, "i64", &tailp);
        let hd = load(self, b, "i64", &headp);
        let none = self.tmp("stnone");
        emit(b, format!("{none} = icmp eq i64 {left}, {hd}"));
        fork(b, &none, &l("done"), &l("drop"));
        block(b, &l("drop"));
        place(self, b, &left);
        arrive(self, b, &left, &l("dropped"))?;
        block(b, &l("dropped"));
        let left2 = self.tmp("stl");
        emit(b, format!("{left2} = add i64 {left}, 1"));
        emit(b, format!("store i64 {left2}, ptr {tailp}"));
        go(b, &l("quit"));

        // --- Todos los hilos acaban antes de soltar la memoria.
        block(b, &l("done"));
        if overlap {
            let made = load(self, b, "i1", &feeding);
            join(self, b, &made, &feeder, &l("fedall"));
            block(b, &l("fedall"));
        }
        if threads {
            lock(b);
            emit(b, format!("store i1 true, ptr {closedp}"));
            wake(b, &fed);
            wake(b, &work);
            unlock(b);
            if order {
                let made = load(self, b, "i1", &ordering);
                join(self, b, &made, &orderer, &l("ordered"));
                block(b, &l("ordered"));
            }
            emit(b, format!("call void @osir.stream.close.{tag}(ptr {ctx})"));
            for c in &conds {
                emit(b, format!("call i32 @pthread_cond_destroy(ptr {c})"));
            }
            emit(b, format!("call i32 @pthread_mutex_destroy(ptr {mutex})"));
        }
        emit(b, format!("call void @osir.stream.free.{tag}(ptr {ctx})"));
        for name in bound.iter().chain(&sides) {
            b.vals.remove(name);
        }
        let tokens = osir_core::stream_tokens(self.module, names).unwrap_or(0) + 1;
        Ok(vec![V::Tok; tokens])
    }

    /// Pasa el bloque `n` por `callee`: su puesto y los números, que son los mismos para todos.
    fn stream_work(&mut self, tag: &str, cty: &str, callee: &str, skip: usize, args: &[Arg]) {
        let f = |at: At| field(cty, "%c", at as usize);
        let mut own = String::new();
        let pass = load_args(&mut own, cty, At::Args as usize + skip, args);
        let _ = write!(
            self.extra,
            "define internal void @osir.stream.work.{tag}(ptr noundef %c, i64 noundef %n) nounwind {{
  %bytes.p = {}
  %bytes = load i64, ptr %bytes.p
{own}  %slot = call ptr @osir.stream.slot.{tag}(ptr %c, i64 %n)
  call void @{callee}(ptr %slot, i64 %bytes{pass})
  ret void
}}

",
            f(At::Bytes),
        );
    }

    /// La memoria de los puestos. Cada uno tiene la suya, que pide `feed` la primera vez que lo
    /// llena: el sistema da las páginas nuevas de una misma reserva de una en una, y al empezar
    /// las piden todos los hilos a la vez.
    fn stream_slots(&mut self, tag: &str, cty: &str) {
        let f = |at: At| field(cty, "%c", at as usize);
        let _ = write!(
            self.extra,
            "; El puesto del bloque %n, que empieza en una página.
define internal ptr @osir.stream.slot.{tag}(ptr noundef %c, i64 noundef %n) nounwind {{
  %slots.p = {slots}
  %slots = load i64, ptr %slots.p
  %raws = {raw}
  %i = urem i64 %n, %slots
  %p = getelementptr inbounds [{MAX} x ptr], ptr %raws, i64 0, i64 %i
  %m = load ptr, ptr %p
  %up = getelementptr inbounds i8, ptr %m, i64 {}
  %slot = call ptr @llvm.ptrmask.p0.i64(ptr %up, i64 -{PAGE})
  ret ptr %slot
}}

define internal void @osir.stream.free.{tag}(ptr noundef %c) nounwind {{
start:
  %slots.p = {slots}
  %slots = load i64, ptr %slots.p
  %raws = {raw}
  br label %next
next:
  %k = phi i64 [ 0, %start ], [ %k1, %one ]
  %some = icmp ult i64 %k, %slots
  br i1 %some, label %one, label %out
one:
  %p = getelementptr inbounds [{MAX} x ptr], ptr %raws, i64 0, i64 %k
  %m = load ptr, ptr %p
  call void @free(ptr %m)
  %k1 = add i64 %k, 1
  br label %next
out:
  ret void
}}

",
            PAGE - 1,
            slots = f(At::Slots),
            raw = f(At::Raw),
        );
    }

    /// Con dos búferes por puesto: el bloque `n` pasa por `fill`, se avisa de que ya se puede leer
    /// su entrada y pasa por `work`.
    fn stream_passes(&mut self, tag: &str, cty: &str, (fill, work): (&str, &str), skip: usize, (fills, works): (&[Arg], &[Arg]), threads: bool) {
        let f = |at: At| field(cty, "%c", at as usize);
        let both: Vec<Arg> = fills.iter().chain(works).cloned().collect();
        let mut own = String::new();
        for (r, at) in [("slots", At::Slots), ("bytes", At::Bytes), ("out", At::Out), ("wide", At::Wide)] {
            let _ = writeln!(own, "  %{r}.p = {}\n  %{r} = load i64, ptr %{r}.p", f(at));
        }
        load_args(&mut own, cty, At::Args as usize + skip, &both);
        let pass = |from: usize, args: &[Arg]| args.iter().enumerate().map(|(j, (ty, attrs, _))| format!(", {ty} {attrs} %a{}", from + j)).collect::<String>();
        let tell = if threads {
            format!(
                "  %mutex = {}
  %filled = {}
  %full = {}
  %i = urem i64 %n, %slots
  %e = getelementptr inbounds [{MAX} x i64], ptr %full, i64 0, i64 %i
  %n1 = add i64 %n, 1
  call i32 @pthread_mutex_lock(ptr %mutex)
  store i64 %n1, ptr %e
  call i32 @pthread_cond_signal(ptr %filled)
  call i32 @pthread_mutex_unlock(ptr %mutex)
",
                f(At::Mutex),
                f(At::Filled),
                f(At::Full)
            )
        } else {
            String::new()
        };
        let _ = write!(
            self.extra,
            "define internal void @osir.stream.work.{tag}(ptr noundef %c, i64 noundef %n) nounwind {{
{own}  %slot = call ptr @osir.stream.slot.{tag}(ptr %c, i64 %n)
  %side = getelementptr inbounds i8, ptr %slot, i64 %out
  call void @{fill}(ptr %slot, i64 %bytes{})
{tell}  call void @{work}(ptr %slot, i64 %bytes, ptr %side, i64 %wide{})
  ret void
}}

",
            pass(0, fills),
            pass(fills.len(), works),
        );
    }

    /// Llena un puesto y deja su bloque para quien lo tome. `false` si `feed` dice que no hay más.
    /// Solo la llama un hilo a la vez: el de `feed` o, si no lo hay, el principal.
    fn stream_step(&mut self, tag: &str, cty: &str, callee: &str, args: &[Arg], threads: bool) {
        let f = |at: At| field(cty, "%c", at as usize);
        let mut t = format!("define internal zeroext i1 @osir.stream.step.{tag}(ptr noundef %c) nounwind {{\nstart:\n");
        for (r, at) in [("n", At::Head), ("slots", At::Slots), ("size", At::Size), ("bytes", At::Bytes)] {
            let _ = writeln!(t, "  %{r}.p = {}\n  %{r} = load i64, ptr %{r}.p", f(at));
        }
        for (r, at) in [
            ("mutex", At::Mutex),
            ("fed", At::Fed),
            ("work", At::Work),
            ("open", At::Open),
            ("tail", At::Tail),
            ("taken", At::Taken),
            ("idle", At::Idle),
            ("made", At::Made),
            ("tids", At::Tids),
            ("raws", At::Raw),
        ] {
            let _ = writeln!(t, "  %{r} = {}", f(at));
        }
        let pass = load_args(&mut t, cty, At::Args as usize, args);
        let _ = write!(
            t,
            "  %i = urem i64 %n, %slots
  %raw = getelementptr inbounds [{MAX} x ptr], ptr %raws, i64 0, i64 %i
  %old = load ptr, ptr %raw
  %has = icmp ne ptr %old, null
  br i1 %has, label %fill, label %new
new:
  %more = add i64 %size, {PAGE}
  %mem = call ptr @calloc(i64 %more, i64 1)
  store ptr %mem, ptr %raw
  %got = icmp ne ptr %mem, null
  br i1 %got, label %fill, label %fail
fail:
  call void @llvm.trap()
  unreachable
fill:
  %slot = call ptr @osir.stream.slot.{tag}(ptr %c, i64 %n)
  %go = call zeroext i1 @{callee}(ptr %slot, i64 %bytes{pass})
  %n1 = add i64 %n, 1
"
        );
        // Un trabajador más si, con otro bloque en vuelo, quedan más por tomar que hilos libres.
        // El recién creado cuenta como libre hasta que arranca.
        t.push_str(&if threads {
            format!(
                "  call i32 @pthread_mutex_lock(ptr %mutex)
  br i1 %go, label %launch, label %end
end:
  store i1 false, ptr %open
  call i32 @pthread_cond_broadcast(ptr %fed)
  br label %out
launch:
  store i64 %n1, ptr %n.p
  call i32 @pthread_cond_broadcast(ptr %fed)
  call i32 @pthread_cond_signal(ptr %work)
  br label %check
check:
  %tl = load i64, ptr %tail
  %tk = load i64, ptr %taken
  %id = load i64, ptr %idle
  %md = load i64, ptr %made
  %left = sub i64 %n1, %tk
  %c0 = icmp ugt i64 %n, %tl
  %c1 = icmp ugt i64 %left, %id
  %c2 = icmp ult i64 %md, %slots
  %c3 = and i1 %c0, %c1
  %need = and i1 %c3, %c2
  br i1 %need, label %make, label %out
make:
  %id1 = add i64 %id, 1
  store i64 %id1, ptr %idle
  call i32 @pthread_mutex_unlock(ptr %mutex)
  %tid = getelementptr inbounds [{MAX} x ptr], ptr %tids, i64 0, i64 %md
  %r = call i32 @pthread_create(ptr %tid, ptr null, ptr @osir.stream.worker.{tag}, ptr %c)
  call i32 @pthread_mutex_lock(ptr %mutex)
  %made1 = icmp eq i32 %r, 0
  br i1 %made1, label %count, label %undo
count:
  %md1 = add i64 %md, 1
  store i64 %md1, ptr %made
  br label %check
undo:
  %id2 = load i64, ptr %idle
  %id3 = sub i64 %id2, 1
  store i64 %id3, ptr %idle
  br label %out
out:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  ret i1 %go
}}

"
            )
        } else {
            format!(
                "  br i1 %go, label %launch, label %end
end:
  store i1 false, ptr %open
  ret i1 false
launch:
  call void @osir.stream.work.{tag}(ptr %c, i64 %n)
  store i64 %n1, ptr %n.p
  ret i1 true
}}

"
            )
        });
        self.extra.push_str(&t);
    }

    /// Los trabajadores, cómo se espera a un bloque y cómo acaban.
    fn stream_workers(&mut self, tag: &str, cty: &str, split: bool) {
        let f = |at: At| field(cty, "%c", at as usize);
        self.stream_wait(tag, cty, "finish", (At::Over, At::Ended), split);
        if split {
            self.stream_wait(tag, cty, "filled", (At::Filled, At::Full), split);
        }
        let _ = write!(
            self.extra,
            "define internal noundef ptr @osir.stream.worker.{tag}(ptr noundef %c) nounwind {{
start:
  %mutex = {mutex}
  %work = {work}
  %over = {over}
  %head = {head}
  %taken = {taken}
  %idle = {idle}
  %closed = {closed}
  %ended = {ended}
  %slots.p = {slots}
  %slots = load i64, ptr %slots.p
  call i32 @pthread_mutex_lock(ptr %mutex)
  br label %awake
awake:
  %id = load i64, ptr %idle
  %id1 = sub i64 %id, 1
  store i64 %id1, ptr %idle
  br label %look
look:
  %n = load i64, ptr %taken
  %h = load i64, ptr %head
  %has = icmp ult i64 %n, %h
  br i1 %has, label %take, label %empty
take:
  %n1 = add i64 %n, 1
  store i64 %n1, ptr %taken
  call i32 @pthread_mutex_unlock(ptr %mutex)
  call void @osir.stream.work.{tag}(ptr %c, i64 %n)
  call i32 @pthread_mutex_lock(ptr %mutex)
  %i = urem i64 %n, %slots
  %e = getelementptr inbounds [{MAX} x i64], ptr %ended, i64 0, i64 %i
  store i64 %n1, ptr %e
  call i32 @pthread_cond_broadcast(ptr %over)
  br label %look
empty:
  %shut = load i1, ptr %closed
  br i1 %shut, label %end, label %sleep
sleep:
  %id2 = load i64, ptr %idle
  %id3 = add i64 %id2, 1
  store i64 %id3, ptr %idle
  call i32 @pthread_cond_wait(ptr %work, ptr %mutex)
  br label %awake
end:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  ret ptr null
}}

define internal void @osir.stream.close.{tag}(ptr noundef %c) nounwind {{
start:
  %made.p = {made}
  %made = load i64, ptr %made.p
  %tids = {tids}
  br label %next
next:
  %k = phi i64 [ 0, %start ], [ %k1, %join ]
  %more = icmp ult i64 %k, %made
  br i1 %more, label %join, label %out
join:
  %tp = getelementptr inbounds [{MAX} x ptr], ptr %tids, i64 0, i64 %k
  %tid = load ptr, ptr %tp
  call i32 @pthread_join(ptr %tid, ptr null)
  %k1 = add i64 %k, 1
  br label %next
out:
  ret void
}}

",
            mutex = f(At::Mutex),
            work = f(At::Work),
            over = f(At::Over),
            head = f(At::Head),
            taken = f(At::Taken),
            idle = f(At::Idle),
            closed = f(At::Closed),
            ended = f(At::Ended),
            slots = f(At::Slots),
            made = f(At::Made),
            tids = f(At::Tids),
        );
    }

    /// Vuelve cuando el bloque `n`, que ya está en su puesto, ha pasado por el trabajo o, con
    /// `Full`, por `fill`. Si nadie lo ha tomado, lo hace.
    fn stream_wait(&mut self, tag: &str, cty: &str, name: &str, (cond, list): (At, At), split: bool) {
        let f = |at: At| field(cty, "%c", at as usize);
        // Con dos búferes esperan dos hilos: quien hace el bloque tiene que avisar al otro.
        let tell = if split {
            format!(
                "  %over = {}
  %ended = {}
  %d = getelementptr inbounds [{MAX} x i64], ptr %ended, i64 0, i64 %i
  call i32 @pthread_mutex_lock(ptr %mutex)
  store i64 %n1, ptr %d
  call i32 @pthread_cond_broadcast(ptr %over)
  call i32 @pthread_mutex_unlock(ptr %mutex)
",
                f(At::Over),
                f(At::Ended)
            )
        } else {
            String::new()
        };
        let _ = write!(
            self.extra,
            "define internal void @osir.stream.{name}.{tag}(ptr noundef %c, i64 noundef %n) nounwind {{
start:
  %mutex = {}
  %cond = {}
  %taken = {}
  %list = {}
  %slots.p = {}
  %slots = load i64, ptr %slots.p
  %i = urem i64 %n, %slots
  %e = getelementptr inbounds [{MAX} x i64], ptr %list, i64 0, i64 %i
  %n1 = add i64 %n, 1
  call i32 @pthread_mutex_lock(ptr %mutex)
  br label %look
look:
  %x = load i64, ptr %e
  %has = icmp eq i64 %x, %n1
  br i1 %has, label %there, label %miss
miss:
  %t = load i64, ptr %taken
  %mine = icmp eq i64 %t, %n
  br i1 %mine, label %own, label %sleep
own:
  store i64 %n1, ptr %taken
  call i32 @pthread_mutex_unlock(ptr %mutex)
  call void @osir.stream.work.{tag}(ptr %c, i64 %n)
{tell}  ret void
sleep:
  call i32 @pthread_cond_wait(ptr %cond, ptr %mutex)
  br label %look
there:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  ret void
}}

",
            f(At::Mutex),
            f(cond),
            f(At::Taken),
            f(list),
            f(At::Slots),
        );
    }

    /// El hilo de `feed`: llena mientras haya sitio. Si `drain` corta, acaba de llenar el anillo.
    fn stream_feeder(&mut self, tag: &str, cty: &str) {
        let f = |at: At| field(cty, "%c", at as usize);
        let _ = write!(
            self.extra,
            "define internal noundef ptr @osir.stream.feeder.{tag}(ptr noundef %c) nounwind {{
start:
  %mutex = {}
  %room = {}
  %head = {}
  %tail = {}
  %stopped = {}
  %slots.p = {}
  %slots = load i64, ptr %slots.p
  br label %next
next:
  call i32 @pthread_mutex_lock(ptr %mutex)
  br label %look
look:
  %h = load i64, ptr %head
  %t = load i64, ptr %tail
  %busy = sub i64 %h, %t
  %has = icmp ult i64 %busy, %slots
  br i1 %has, label %step, label %full
full:
  %s = load i1, ptr %stopped
  br i1 %s, label %end, label %sleep
sleep:
  call i32 @pthread_cond_wait(ptr %room, ptr %mutex)
  br label %look
step:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  %more = call zeroext i1 @osir.stream.step.{tag}(ptr %c)
  br i1 %more, label %next, label %out
end:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  br label %out
out:
  ret ptr null
}}

",
            f(At::Mutex),
            f(At::Room),
            f(At::Head),
            f(At::Tail),
            f(At::Stopped),
            f(At::Slots),
        );
    }

    /// El hilo de `order`: espera a que haya un bloque más y a que acabe su trabajo (o su `fill`,
    /// con dos búferes), lo pasa por `callee` y lo da por listo.
    fn stream_orderer(&mut self, tag: &str, cty: &str, callee: &str, skip: usize, args: &[Arg], split: bool) {
        let wait = if split { "filled" } else { "finish" };
        let f = |at: At| field(cty, "%c", at as usize);
        let mut own = String::new();
        let pass = load_args(&mut own, cty, At::Args as usize + skip, args);
        let _ = write!(
            self.extra,
            "define internal noundef ptr @osir.stream.orderer.{tag}(ptr noundef %c) nounwind {{
start:
  %mutex = {}
  %fed = {}
  %ready = {}
  %head = {}
  %done = {}
  %closed = {}
  %bytes.p = {}
  %bytes = load i64, ptr %bytes.p
{own}  %n0 = load i64, ptr %done
  br label %next
next:
  %n = phi i64 [ %n0, %start ], [ %n1, %take ]
  call i32 @pthread_mutex_lock(ptr %mutex)
  br label %look
look:
  %h = load i64, ptr %head
  %has = icmp ugt i64 %h, %n
  br i1 %has, label %take, label %empty
empty:
  %shut = load i1, ptr %closed
  br i1 %shut, label %end, label %sleep
sleep:
  call i32 @pthread_cond_wait(ptr %fed, ptr %mutex)
  br label %look
take:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  call void @osir.stream.{wait}.{tag}(ptr %c, i64 %n)
  %slot = call ptr @osir.stream.slot.{tag}(ptr %c, i64 %n)
  call void @{callee}(ptr %slot, i64 %bytes{pass})
  %n1 = add i64 %n, 1
  call i32 @pthread_mutex_lock(ptr %mutex)
  store i64 %n1, ptr %done
  call i32 @pthread_cond_broadcast(ptr %ready)
  call i32 @pthread_mutex_unlock(ptr %mutex)
  br label %next
end:
  call i32 @pthread_mutex_unlock(ptr %mutex)
  ret ptr null
}}

",
            f(At::Mutex),
            f(At::Fed),
            f(At::Ready),
            f(At::Head),
            f(At::Done),
            f(At::Closed),
            f(At::Bytes),
        );
    }
}
