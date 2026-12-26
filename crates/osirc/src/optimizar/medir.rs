//! Ejecuta el programa entero con su carga y compara versiones. Todas pasan por turnos en cada
//! ronda y en orden distinto: lo que estorbe el equipo se lo reparten.

use super::Objetivo;
use super::carga::{Carga, Caso, Medida};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Error, Read, Result};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Una versión del programa con los valores de sus opciones.
#[derive(Clone, Debug, PartialEq)]
pub struct Brazo {
    pub program: PathBuf,
    pub chosen: BTreeMap<String, Vec<String>>,
}

/// Lo que deja una ejecución de un caso.
#[derive(Clone, Debug, Default)]
pub struct Toma {
    /// Milisegundos del proceso, o de cada petición si los da el cliente.
    pub ms: Vec<f64>,
    /// Milisegundos por unidad de trabajo: una copia o una petición.
    pub per_unit: f64,
    /// El ritmo que dice el cliente, o 0.
    pub rate: f64,
    pub rss: u64,
    pub output: Option<String>,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() as f64 * q).ceil() as usize).clamp(1, sorted.len()) - 1]
}

pub fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let lo = v[(v.len() - 1) / 2];
    lo + (v[v.len() / 2] - lo) / 2.0
}

pub fn p95(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    quantile(&v, 0.95)
}

/// Mata lo que se cuelga. El proceso no se recoge hasta avisar aquí, así que su número no
/// puede ser ya el de otro.
pub struct Guardia(Arc<(Mutex<bool>, Condvar)>, std::thread::JoinHandle<bool>);

impl Guardia {
    pub fn new(target: i32, limit: Duration) -> Self {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let shared = done.clone();
        Guardia(done, std::thread::spawn(move || {
            let (finished, timeout) = shared.1.wait_timeout_while(shared.0.lock().unwrap(), limit, |d| !*d).unwrap();
            let kill = timeout.timed_out() && !*finished;
            if kill {
                // SAFETY: `target` es un hijo sin recoger (o su grupo): lo garantiza el cerrojo.
                unsafe { libc::kill(target, libc::SIGKILL) };
            }
            kill
        }))
    }

    /// `true` si hubo que matarlo.
    pub fn finish(self) -> bool {
        *self.0.0.lock().unwrap() = true;
        self.0.1.notify_all();
        self.1.join().unwrap_or(false)
    }
}

/// Los grupos de procesos que hay en marcha, para que una señal no los deje sueltos. Caben las
/// copias de un caso (256) y las compilaciones.
static GROUPS: [AtomicI32; 300] = [const { AtomicI32::new(0) }; 300];
static STOPPED: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_: libc::c_int) {
    STOPPED.store(true, Ordering::SeqCst);
    for g in &GROUPS {
        let pid = g.load(Ordering::SeqCst);
        // SAFETY: `kill` se puede llamar desde una señal, y el grupo es de un hijo sin recoger.
        if pid > 0 { unsafe { libc::kill(-pid, libc::SIGKILL) }; }
    }
}

/// Con Ctrl-C o al pedirle que acabe: mata lo que haya en marcha y deja que `optimize` termine y
/// borre sus ficheros. La segunda vez acaba sin más.
pub fn stop_on_signals() {
    // SAFETY: `stop` solo usa atómicos y `kill`, y `action` está completa.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESETHAND | libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            libc::sigaction(signal, &action, std::ptr::null_mut());
        }
    }
}

/// Un error si ha llegado una señal.
pub fn go_on() -> Result<()> {
    if STOPPED.load(Ordering::SeqCst) { Err(Error::other("interrumpido")) } else { Ok(()) }
}

/// Un hijo que es jefe de su propio grupo de procesos.
pub struct Grupo(i32, Option<usize>);

impl Grupo {
    pub fn new(pid: u32) -> Self {
        let pid = pid as i32;
        let at = GROUPS.iter().position(|g| g.compare_exchange(0, pid, Ordering::SeqCst, Ordering::SeqCst).is_ok());
        let g = Self(pid, at);
        // La señal pudo llegar entre lanzarlo y apuntarlo.
        if STOPPED.load(Ordering::SeqCst) { g.kill(); }
        g
    }

    pub fn kill(&self) {
        // SAFETY: es un hijo sin recoger, así que su número no puede ser ya el de otro.
        unsafe { libc::kill(-self.0, libc::SIGKILL) };
    }
}

/// Se suelta antes de recoger al hijo: lo que haya dejado en segundo plano se va con él.
impl Drop for Grupo {
    fn drop(&mut self) {
        self.kill();
        if let Some(i) = self.1 { GROUPS[i].store(0, Ordering::SeqCst); }
    }
}

/// Lo que ocupa un proceso no lo dice bien Linux si lo lanza osirc: ver `lanza.c`.
pub fn launcher(dir: &Path) -> Result<Option<PathBuf>> {
    if !cfg!(target_os = "linux") { return Ok(None); }
    let (source, exe) = (dir.join("lanza.c"), dir.join("lanza"));
    fs::write(&source, include_str!("lanza.c"))?;
    let made = Command::new("clang").args(["-O1", "-o"]).arg(&exe).arg(&source).output()?;
    if !made.status.success() {
        return Err(Error::other(format!("clang no compila el lanzador:\n{}", String::from_utf8_lossy(&made.stderr))));
    }
    Ok(Some(exe))
}

/// Espera a que acabe sin recogerlo.
pub fn wait_exit(pid: i32) {
    // SAFETY: `info` es del tipo que pide `waitid` y `pid` es un hijo nuestro.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        while libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOWAIT) == -1
            && Error::last_os_error().raw_os_error() == Some(libc::EINTR) {}
    }
}

/// Si ya ha acabado, sin recogerlo.
pub fn exited(pid: u32) -> bool {
    // SAFETY: como en `wait_exit`, sin esperar.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOWAIT | libc::WNOHANG) == -1 || info.si_pid() == pid as i32
    }
}

pub struct Uso {
    pub estado: i32,
    /// De todos sus hilos, en milisegundos.
    pub cpu_ms: f64,
    /// La máxima, en bytes.
    pub memoria: u64,
}

/// Lo recoge.
pub fn reap(pid: i32) -> Uso {
    // SAFETY: `estado` y `usage` son nuestros y `pid` es un hijo sin recoger.
    unsafe {
        let mut estado = 0;
        let mut usage: libc::rusage = std::mem::zeroed();
        while libc::wait4(pid, &mut estado, 0, &mut usage) == -1 && Error::last_os_error().raw_os_error() == Some(libc::EINTR) {}
        let ms = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
        Uso { estado, cpu_ms: ms(usage.ru_utime) + ms(usage.ru_stime), memoria: usage.ru_maxrss as u64 * if cfg!(target_os = "macos") { 1 } else { 1024 } }
    }
}

/// Lee hasta el final. Deja la huella en `into` y, con `keep`, los primeros 64 MiB en lo que devuelve.
pub fn drain(mut from: impl Read, into: &mut Sha256, keep: bool) -> Result<Vec<u8>> {
    let mut text = Vec::new();
    let mut buf = vec![0; 1 << 16];
    loop {
        let n = from.read(&mut buf)?;
        if n == 0 { return Ok(text); }
        into.update(&buf[..n]);
        if keep && text.len() < 1 << 26 { text.extend_from_slice(&buf[..n]); }
    }
}

pub struct Banco<'a> {
    pub carga: &'a Carga,
    pub tmp: &'a Path,
    pub objective: Objetivo,
    /// Cuánto se deja a cada caso antes de darlo por colgado: midiendo, y mirando lo que escribe.
    pub limits: Vec<[Duration; 2]>,
    pub seed: u64,
    /// El de [`launcher`].
    pub launcher: Option<PathBuf>,
    /// Por qué se quedó fuera cada versión en el último [`Banco::compare`].
    pub why: Vec<String>,
}

impl Banco<'_> {
    /// Ejecuta un caso. Con `check`, mira también lo que escribe, y no sirve para cronometrar.
    pub fn run(&self, k: usize, arm: &Brazo, check: bool, extra: &[(&str, String)]) -> Result<Toma> {
        go_on()?;
        let c = &self.carga.cases[k];
        let out_dir = self.tmp.join("salida");
        fs::create_dir_all(&out_dir)?;
        let outputs: Vec<PathBuf> = c.fill(&c.outputs, &arm.program, &out_dir, &arm.chosen).into_iter().map(PathBuf::from).collect();
        for o in &outputs {
            let _ = fs::remove_file(o);
        }
        let limit = self.limits[k][usize::from(check)];
        let copies = if check { 1 } else { c.parallel };
        let words = c.fill(c.command.as_ref().unwrap_or(&c.args), &arm.program, &out_dir, &arm.chosen);
        let errors = self.tmp.join("errores.txt");
        let log = File::create(&errors)?;
        let read = check && c.check_output || c.measure == Medida::Declarada;
        let mut ready = Vec::new();
        let size_of = |i: u32| self.tmp.join(format!("memoria{i}"));
        for i in 0..copies {
            let (program, words) = match &c.command {
                Some(_) => (Path::new(&words[0]), &words[1..]),
                None => (arm.program.as_path(), &words[..]),
            };
            let mut cmd = match &self.launcher {
                Some(l) => { let _ = fs::remove_file(size_of(i)); let mut p = Command::new(l); p.arg(size_of(i)).arg(program); p }
                None => Command::new(program),
            };
            cmd.args(words);
            cmd.current_dir(&self.carga.cwd).stderr(log.try_clone()?);
            cmd.stdout(if read { Stdio::piped() } else { Stdio::null() });
            cmd.stdin(match &c.stdin { Some(p) => Stdio::from(File::open(p)?), None => Stdio::null() });
            // El valor de una variable es siempre una cadena: la carga ya lo ha comprobado.
            for (name, v) in &c.env {
                cmd.env(name, c.fill(std::slice::from_ref(v), &arm.program, &out_dir, &arm.chosen).concat());
            }
            cmd.envs(extra.iter().map(|(k, v)| (*k, v)));
            // Un cliente puede tener un servidor suyo: si se cuelga, se van los dos.
            cmd.process_group(0);
            ready.push(cmd);
        }
        let start = Instant::now();
        let mut children = Vec::new();
        let mut groups = Vec::new();
        for cmd in &mut ready {
            match cmd.spawn() {
                Ok(p) => { groups.push(Grupo::new(p.id())); children.push(p); }
                Err(e) => {
                    drop(groups);
                    for p in &mut children { let _ = p.wait(); }
                    return Err(Error::other(format!("«{}»: no se puede ejecutar: {e}", c.name)));
                }
            }
        }
        let guards: Vec<_> = children.iter().map(|p| Guardia::new(-(p.id() as i32), limit)).collect();
        // Las tuberías se vacían a la vez: una llena para a quien escribe, y ya no irían en paralelo.
        let keep = c.measure == Medida::Declarada;
        let pipes: Vec<_> = children.iter_mut().filter_map(|p| p.stdout.take()).collect();
        let read: Vec<Result<(Sha256, Vec<u8>)>> = std::thread::scope(|s| {
            let drained = |pipe| { let mut h = Sha256::new(); drain(pipe, &mut h, keep).map(|t| (h, t)) };
            let threads: Vec<_> = pipes.into_iter().map(|p| s.spawn(move || drained(p))).collect();
            threads.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(Error::other("no se puede leer la salida")))).collect()
        });
        for p in &children { wait_exit(p.id() as i32); }
        let wall = start.elapsed().as_secs_f64() * 1e3;
        let mut toma = Toma::default();
        let mut wrong = None;
        for (i, ((p, g), group)) in children.iter().zip(guards).zip(groups).enumerate() {
            let killed = g.finish();
            drop(group);
            let Uso { estado: status, memoria: rss, .. } = reap(p.id() as i32);
            let told = self.launcher.as_ref().and_then(|_| fs::read_to_string(size_of(i as u32)).ok()?.trim().parse::<u64>().ok());
            toma.rss += told.map_or(rss, |k| k << 10);
            if killed {
                wrong = Some(format!("no acaba en {:.0} s", limit.as_secs_f64()));
            } else if status != 0 {
                wrong = Some(if libc::WIFSIGNALED(status) { format!("acaba con la señal {}", libc::WTERMSIG(status)) } else { format!("sale con {}", libc::WEXITSTATUS(status)) });
            }
        }
        go_on()?;
        if let Some(why) = wrong {
            let said = fs::read(&errors).unwrap_or_default();
            let last = String::from_utf8_lossy(&said).lines().last().unwrap_or_default().chars().take(300).collect::<String>();
            return Err(Error::other(format!("«{}» {why}{}", c.name, if last.is_empty() { String::new() } else { format!(": {last}") })));
        }
        let read = read.into_iter().collect::<Result<Vec<_>>>()?;
        match c.measure {
            Medida::Pared => {
                toma.ms.push(wall);
                toma.per_unit = wall / f64::from(copies);
            }
            Medida::Declarada => {
                // Cada copia dice lo suyo: los tiempos se juntan, el ritmo se suma y de la memoria vale la mayor,
                // que si comparten servidor es la misma.
                let text: String = read.iter().map(|(_, t)| String::from_utf8_lossy(t) + "\n").collect();
                let number = |l: &str, p: &str| l.strip_prefix(p).and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
                toma.ms = text.lines().filter_map(|l| number(l, "osir-ms ")).collect();
                if toma.ms.is_empty() {
                    return Err(Error::other(format!("«{}»: el cliente no ha dicho ningún tiempo (una línea «osir-ms NÚMERO» por petición)", c.name)));
                }
                let rate: f64 = text.lines().filter_map(|l| number(l, "osir-per-second ")).sum();
                toma.rate = rate;
                toma.per_unit = if rate > 0.0 { 1e3 / rate } else { wall / toma.ms.len() as f64 };
                // El cliente sabe lo que ocupa el servidor o la GPU; el sistema solo da el mayor de sus procesos.
                if let Some(b) = text.lines().filter_map(|l| number(l, "osir-memory-bytes ")).max_by(f64::total_cmp) {
                    toma.rss = b as u64;
                }
            }
        }
        if check {
            // Al comprobar solo hay una copia.
            // Lo que escribe un cliente lleva sus tiempos: de él solo cuentan los ficheros.
            let said = read.into_iter().next().filter(|_| c.measure == Medida::Pared);
            let mut hash = said.map_or_else(Sha256::new, |(h, _)| h);
            for o in &outputs {
                hash.update(o.file_name().unwrap_or_default().as_encoded_bytes());
                File::open(o).and_then(|f| drain(f, &mut hash, false)).map_err(|e| Error::other(format!("«{}»: {}: {e}", c.name, o.display())))?;
            }
            toma.output = (c.check_output || !outputs.is_empty()).then(|| format!("{:x}", hash.finalize()));
        }
        Ok(toma)
    }

    /// Los números de una mezcla repetible (xorshift).
    fn next(&mut self) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed
    }

    /// `rounds` rondas de todas las versiones, tras una de calentamiento: `[versión][caso] → tomas`.
    /// Una versión que falla se queda sin tomas, y por qué queda en `why`; si falla la primera, es un error.
    /// Con `runs`, el cliente ya calienta, y en cada ejecución se mira también que dé lo que dice `want`.
    pub fn compare(&mut self, arms: &[&Brazo], cases: &[usize], rounds: usize, want: &[Option<String>]) -> Result<Vec<Option<Vec<Vec<Toma>>>>> {
        let own = self.carga.runs.is_some();
        self.why = vec![String::new(); arms.len()];
        let mut out: Vec<Option<Vec<Vec<Toma>>>> = vec![Some(vec![Vec::new(); cases.len()]); arms.len()];
        for r in usize::from(own)..=rounds {
            for (j, &k) in cases.iter().enumerate() {
                let mut order: Vec<usize> = (0..arms.len()).collect();
                for i in (1..order.len()).rev() {
                    order.swap(i, (self.next() % (i as u64 + 1)) as usize);
                }
                for i in order {
                    if out[i].is_none() { continue; }
                    let c = &self.carga.cases[k];
                    let check = own && c.parallel == 1;
                    let done = self.run(k, arms[i], check, &[]).and_then(|t| {
                        if check && t.output != want[k] { Err(Error::other(format!("da otro resultado en «{}»", c.name))) } else { Ok(t) }
                    });
                    match done {
                        Ok(t) if r > 0 => out[i].as_mut().unwrap()[j].push(t),
                        Ok(_) => {}
                        Err(e) if i == 0 => return Err(e),
                        Err(e) => { self.why[i] = e.to_string(); out[i] = None; }
                    }
                }
            }
        }
        Ok(out)
    }

    fn weights(&self, cases: &[usize]) -> Vec<f64> {
        cases.iter().map(|&k| self.carga.cases[k].weight as f64).collect()
    }

    /// Lo que se quiere bajar y lo que no puede subir.
    pub fn score(&self, tomas: &[Vec<Toma>], cases: &[usize]) -> (f64, f64) {
        self.score_for(self.objective, tomas, cases)
    }

    fn score_for(&self, objective: Objetivo, tomas: &[Vec<Toma>], cases: &[usize]) -> (f64, f64) {
        let sum = |f: &dyn Fn(&[Toma]) -> f64| tomas.iter().zip(self.weights(cases)).map(|(t, w)| w * f(t)).sum::<f64>();
        let ms = |t: &[Toma]| t.iter().flat_map(|t| t.ms.iter().copied()).collect::<Vec<_>>();
        let mid = sum(&|t| median(&ms(t)));
        let tail = sum(&|t| p95(&ms(t)));
        let unit = |t: &[Toma]| median(&t.iter().map(|t| t.per_unit).collect::<Vec<_>>());
        match objective {
            Objetivo::Latencia => (mid, tail),
            Objetivo::Cola => (tail, mid),
            Objetivo::Rendimiento => (sum(&unit), tail),
            // Son magnitudes distintas: se juntan con la media geométrica, y así un 1 % de cualquiera de las dos, en
            // cualquier caso, vale lo mismo.
            Objetivo::Servicio => ((sum(&|t| (median(&ms(t)) * unit(t)).ln() / 2.0) / self.weights(cases).iter().sum::<f64>()).exp(), tail),
            Objetivo::Memoria => (peak(tomas) as f64, mid),
        }
    }

    /// Para cribar: cada ronda se compara con la mitad de esa misma ronda, y cuenta la mediana.
    /// Así una racha mala del equipo no se la lleva la versión que tocó.
    pub fn ranking(&self, all: &[Option<Vec<Vec<Toma>>>], cases: &[usize], rounds: usize) -> Vec<Option<f64>> {
        self.ranking_for(self.objective, all, cases, rounds)
    }

    /// El control de cada versión frente a la primera. Solo cuando es una mediana: con las pocas
    /// muestras del cribado, un p95 es la peor de ellas y echaría a quien no debe.
    pub fn guards(&self, all: &[Option<Vec<Vec<Toma>>>], cases: &[usize], rounds: usize) -> Vec<f64> {
        if !matches!(self.objective, Objetivo::Memoria | Objetivo::Cola) {
            return vec![1.0; all.len()];
        }
        let r = self.ranking_for(Objetivo::Latencia, all, cases, rounds);
        r.iter().map(|v| v.unwrap_or(f64::INFINITY) / r[0].unwrap_or(f64::INFINITY)).collect()
    }

    /// Lo que tarda cada caso con cada versión, frente a la primera: `[versión][caso]`.
    pub fn by_case(&self, all: &[Option<Vec<Vec<Toma>>>], cases: &[usize], rounds: usize) -> Vec<Vec<f64>> {
        let mut out = vec![Vec::new(); all.len()];
        for (j, k) in cases.iter().enumerate() {
            let one: Vec<_> = all.iter().map(|a| a.as_ref().map(|t| vec![t[j].clone()])).collect();
            let r = self.ranking_for(Objetivo::Latencia, &one, &[*k], rounds);
            for (into, v) in out.iter_mut().zip(&r) {
                into.push(v.unwrap_or(f64::INFINITY) / r[0].unwrap_or(f64::INFINITY));
            }
        }
        out
    }

    fn ranking_for(&self, objective: Objetivo, all: &[Option<Vec<Vec<Toma>>>], cases: &[usize], rounds: usize) -> Vec<Option<f64>> {
        if objective == Objetivo::Memoria {
            return all.iter().map(|a| a.as_ref().map(|t| room(t))).collect();
        }
        let one = |t: &[Vec<Toma>], r: usize| self.score_for(objective, &t.iter().map(|c| vec![c[r].clone()]).collect::<Vec<_>>(), cases).0;
        let mut relative: Vec<Vec<f64>> = vec![Vec::new(); all.len()];
        for r in 0..rounds {
            let row: Vec<Option<f64>> = all.iter().map(|a| a.as_ref().map(|t| one(t, r))).collect();
            let middle = median(&row.iter().flatten().copied().collect::<Vec<_>>());
            for (into, v) in relative.iter_mut().zip(row) {
                into.extend(v.map(|v| v / middle));
            }
        }
        relative.into_iter().map(|v| (!v.is_empty()).then(|| if objective == Objetivo::Cola { p95(&v) } else { median(&v) })).collect()
    }
}

/// La memoria, para buscar: manda el caso que más ocupa, y los demás cuentan una décima parte. Solo con
/// el primero, lo que baja otro caso es un empate, y lo decidía el ruido. Al aceptar solo cuenta `peak`.
fn room(tomas: &[Vec<Toma>]) -> f64 {
    let all: f64 = tomas.iter().map(|c| peak(std::slice::from_ref(c)) as f64).sum();
    0.9 * peak(tomas) as f64 + 0.1 * all / tomas.len().max(1) as f64
}

pub fn peak(tomas: &[Vec<Toma>]) -> u64 {
    tomas.iter().flatten().map(|t| t.rss).max().unwrap_or(0)
}

/// El nombre de un caso para los avisos.
pub fn title(c: &Caso) -> String {
    if c.holdout { format!("{} (reservado)", c.name) } else { c.name.clone() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_of_small_samples() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(p95(&[1.0, 5.0, 2.0]), 5.0);
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(p95(&v), 95.0);
    }

    #[test]
    fn a_smaller_case_breaks_the_tie_but_never_wins_over_the_peak() {
        let run = |mib: &[u64]| -> Vec<Vec<Toma>> { mib.iter().map(|m| vec![Toma { ms: vec![1.0], per_unit: 1.0, rate: 0.0, rss: m << 20, output: None }]).collect() };
        let base = room(&run(&[110, 90, 60]));
        assert!(room(&run(&[110, 90, 20])) < base * 0.99);
        assert!(room(&run(&[100, 100, 70])) < base * 0.95);
        assert_eq!(peak(&run(&[110, 90, 20])), 110 << 20);
    }

    /// Mejorar un caso un 10 % compensa empeorar otro un 9 %, aunque el segundo tarde cien veces más.
    #[test]
    fn serving_weighs_latency_and_rate_the_same_in_every_case() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.json");
        fs::write(&path, r#"{"osir_workload": 1, "cases": [{"name": "a"}, {"name": "b", "weight": 3}]}"#).unwrap();
        let carga = Carga::read(path.to_str().unwrap()).unwrap();
        let bench = Banco { carga: &carga, tmp: dir.path(), objective: Objetivo::Servicio, limits: vec![], seed: 1, launcher: None, why: vec![] };
        let score = |v: [(f64, f64); 2]| bench.score(&v.map(|(ms, per_unit)| vec![Toma { ms: vec![ms], per_unit, ..Toma::default() }]), &[0, 1]).0;
        let base = score([(4.0, 25.0), (400.0, 1.0)]);
        assert!((base - (10f64.powi(1) * 20f64.powi(3)).powf(0.25)).abs() < 1e-9);
        for other in [[(4.4, 25.0 / 1.1), (400.0, 1.0)], [(4.0, 25.0 / 1.331), (440.0, 1.0)], [(4.0, 25.0), (440.0, 1.0 / 1.1)]] {
            assert!((score(other) / base - 1.0).abs() < 1e-9);
        }
        assert!(score([(4.0, 25.0), (400.0, 0.9)]) < base * 0.97);
    }

    /// Un caso con `sh` como programa. El tope es holgado: con el equipo cargado, `sh` tarda.
    fn sh(case: &str, check: bool) -> Result<Toma> {
        sh_for(Duration::from_secs(20), case, check)
    }

    fn sh_for(limit: Duration, case: &str, check: bool) -> Result<Toma> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.json");
        fs::write(&path, format!("{{\"osir_workload\": 1, \"cases\": [{{\"name\": \"uno\", {case}}}]}}")).unwrap();
        let carga = Carga::read(path.to_str().unwrap()).unwrap();
        let limits = vec![[limit; 2]];
        let bench = Banco { carga: &carga, tmp: dir.path(), objective: Objetivo::Latencia, limits, seed: 1, launcher: launcher(dir.path()).unwrap(), why: vec![] };
        bench.run(0, &Brazo { program: "/bin/sh".into(), chosen: BTreeMap::new() }, check, &[])
    }

    #[test]
    fn what_hangs_is_killed_with_everything_it_started() {
        let start = Instant::now();
        let sh = |case: &str, check| sh_for(Duration::from_millis(300), case, check);
        for case in [r#""args": ["-c", "exec sleep 20"]"#, r#""command": ["{program}", "-c", "sleep 20 & sleep 20; wait"]"#] {
            assert!(sh(case, false).unwrap_err().to_string().contains("no acaba"), "{case}");
            assert!(sh(case, true).unwrap_err().to_string().contains("no acaba"), "{case}");
        }
        assert!(start.elapsed() < Duration::from_secs(15));
    }

    /// Lo que un cliente deja en segundo plano se va con él, aunque no use su salida.
    #[test]
    fn nothing_is_left_running() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        sh(&format!(r#""command": ["{{program}}", "-c", "sleep 30 >/dev/null 2>&1 & echo $! > {}"]"#, pid.display()), false).unwrap();
        let pid: i32 = fs::read_to_string(&pid).unwrap().trim().parse().unwrap();
        let alive = || Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).output().is_ok_and(|o| !o.stdout.is_empty() && !o.stdout.starts_with(b"Z"));
        for _ in 0..100 {
            if !alive() { return; }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("sigue vivo");
    }

    /// La memoria es la del programa, no la de quien lo lanza.
    #[test]
    fn memory_is_the_one_of_the_program() {
        let mine = std::hint::black_box(vec![1u8; 200 << 20]);
        let t = sh(r#""args": ["-c", ":"]"#, false).unwrap();
        assert!(t.rss > 0 && t.rss < 60 << 20, "{} con {}", t.rss, mine.len());
    }

    /// Dos copias que se esperan y escriben mucho: si se leyera una detrás de otra, no acabarían.
    #[test]
    fn copies_are_read_at_the_same_time() {
        let t = sh(r#""parallel": 2, "measure": "reported", "command": ["{program}", "-c", "i=0; while [ $i -lt 3000 ]; do echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; i=$((i+1)); done; mkdir {tmp}/a 2>/dev/null || touch {tmp}/b; while [ ! -e {tmp}/b ]; do :; done; echo osir-ms 3; echo osir-per-second 100; echo osir-memory-bytes 5"]"#, false).unwrap();
        assert_eq!((t.ms, t.per_unit, t.rss), (vec![3.0, 3.0], 5.0, 5));
    }

    #[test]
    fn failures_and_what_is_written_are_told_apart() {
        let why = |case: &str| sh(case, true).unwrap_err().to_string();
        assert!(why(r#""args": ["-c", "echo que pasa >&2; exit 3"]"#).contains("sale con 3: que pasa"));
        assert!(why(r#""args": ["-c", "kill -SEGV $$"]"#).contains("señal 11"));
        assert!(why(r#""args": ["-c", ":"], "outputs": ["{tmp}/nada"]"#).contains("nada"));
        let out = |case: &str| sh(case, true).unwrap().output;
        assert_eq!(out(r#""args": ["-c", "echo a"]"#), out(r#""args": ["-c", "echo a"]"#));
        assert_ne!(out(r#""args": ["-c", "echo a"]"#), out(r#""args": ["-c", "echo b"]"#));
        let file = |t: &str| out(&format!(r#""args": ["-c", "echo {t} > {{tmp}}/f"], "outputs": ["{{tmp}}/f"]"#));
        assert_ne!(file("a"), file("b"));
        assert_eq!(out(r#""args": ["-c", "echo $$"], "check": "status""#), None);
    }

    #[test]
    fn a_client_reports_one_time_per_request() {
        let t = sh(r#""measure": "reported", "command": ["{program}", "-c", "echo osir-ms 3; echo hola; echo osir-ms 5; echo osir-per-second 400; echo osir-memory-bytes 77"]"#, false).unwrap();
        assert_eq!((t.ms, t.per_unit, t.rss), (vec![3.0, 5.0], 2.5, 77));
        assert!(sh(r#""measure": "reported", "command": ["{program}", "-c", "echo hola"]"#, false).unwrap_err().to_string().contains("ningún tiempo"));
    }
}
