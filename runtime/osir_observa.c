/* Observador de `osirc observe` (spec/observe.md).
 *
 * Es una biblioteca aparte que el cargador mete en el proceso solo cuando lo lanza `osirc observe`.
 * Los programas compilados no la llevan ni saben de ella.
 *
 * Un hilo propio mira a los demás cada milisegundo: para el que está en marcha, copia sus registros
 * y lo que hay al final de su pila, lo suelta, y con la copia averigua por dónde iba. El que espera
 * no se toca. Todo va a un fichero proyectado en memoria, que otro proceso puede leer mientras tanto.
 *
 * Regla que no se puede romper: con un hilo parado no se llama a nada que pueda tomar un cerrojo
 * (malloc, dladdr, stdio), porque ese hilo podría tenerlo.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <sys/ucontext.h>
#else
#include <dirent.h>
#include <elf.h>
#include <link.h>
#include <linux/perf_event.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <ucontext.h>
#endif

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

/* ---- El fichero. `crates/osirc/src/observa/registro.rs` lee estos mismos campos. ---- */

#define N_THREADS 256
#define N_IMAGES 1024
#define N_PCS (1u << 15)
#define N_STACKS (1u << 14)
#define N_RING (1u << 17)
#define N_TICKS (1u << 13)
#define N_TEXT (1u << 20)
#define DEPTH 30

typedef struct {
    char magic[8];
    u32 version, pid;
    u64 wall_ns;          /* hora de inicio */
    u64 now_ns;           /* desde el inicio, en la última vuelta */
    u64 period_ns;        /* ahora mismo: se alarga si mirar cuesta demasiado */
    u64 samples, agent_cpu_ns, stopped_ns, lost_stacks;
    u64 ring_head, tick_head;
    u32 n_threads, n_images, n_text, n_stacks;
    u32 state;            /* 1 en marcha, 2 terminado, 3 roto por una señal */
    u32 signal, crash_stack, crash_thread;
    u64 crash_address;
    u32 counters;         /* bit 0: ciclos e instrucciones; bit 1: por tipo de núcleo */
    u32 pad;
} head_t;

typedef struct {
    u64 id;
    char name[40];
    u64 first_ns, last_ns, cpu_ns, run_ns, wait_ns;
    u64 cycles[2], instructions[2], level_ns[2]; /* [0] núcleos rápidos, [1] de bajo consumo */
    u32 stack, state, cpu, alive; /* state: 1 en marcha, 2 esperando, 3 listo pero sin núcleo */
} thread_t_;

typedef struct {
    u64 base, start, end; /* desplazamiento respecto al fichero, y código cargado */
    u32 path, program;    /* program: no es del sistema */
    u8 uuid[16];
} image_t;

typedef struct {
    u64 pc, symbol;
    u32 name, image; /* image + 1; 0 si no se sabe */
} pc_t;

typedef struct {
    u64 hash, run_ns, wait_ns;
    u32 depth, pad;
    u32 pcs[DEPTH];
} stack_t_;

typedef struct {
    u64 from_ns, to_ns;
    u32 stack, samples;
    u16 thread;
    u8 state, cpu;
    u32 pad;
} ring_t;

typedef struct {
    u64 t_ns, user_ns, system_ns;
    u64 cycles[2], instructions[2], level_ns[2];
    u64 runnable_ns; /* listo para seguir, sin núcleo libre */
    u64 minor_faults, major_faults, voluntary, involuntary;
    u64 resident, disk_read, disk_written, energy_nj;
} tick_t;

typedef struct {
    union {
        head_t h;
        char page[4096];
    };
    thread_t_ threads[N_THREADS];
    image_t images[N_IMAGES];
    pc_t pcs[N_PCS];
    stack_t_ stacks[N_STACKS];
    ring_t ring[N_RING];
    tick_t ticks[N_TICKS];
    char text[N_TEXT];
} file_t;

_Static_assert(sizeof(thread_t_) == 152, "threads");
_Static_assert(sizeof(image_t) == 48, "images");
_Static_assert(sizeof(pc_t) == 24, "pcs");
_Static_assert(sizeof(stack_t_) == 152, "stacks");
_Static_assert(sizeof(ring_t) == 32, "ring");
_Static_assert(sizeof(tick_t) == 144, "ticks");

static file_t *F;
static pid_t owner;
static _Atomic int stopping, stopped;
static u64 n_stops; /* veces que se ha parado un hilo */
static pthread_t agent;
static u64 base_period = 1000000;

/* ---- Relojes ---- */

static u64 now_abs(void) {
    struct timespec t;
#if defined(__APPLE__)
    clock_gettime(CLOCK_UPTIME_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return (u64)t.tv_sec * 1000000000ull + (u64)t.tv_nsec;
}
static u64 start_abs;
static u64 now_rel(void) { return now_abs() - start_abs; }

static u64 agent_cpu(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (u64)t.tv_sec * 1000000000ull + (u64)t.tv_nsec;
}

/* ---- Textos y tablas. Solo escribe el hilo observador. ---- */

static u32 text_add(const char *s) {
    size_t n = strnlen(s, 1023) + 1;
    u32 at = F->h.n_text;
    if (at + n > N_TEXT) return 0;
    memcpy(F->text + at, s, n - 1);
    F->text[at + n - 1] = 0;
    atomic_thread_fence(memory_order_release);
    F->h.n_text = at + (u32)n;
    return at;
}

/* Dónde empieza cada función de las imágenes que no son del sistema. Una imagen puede tener varios tramos de código, y entre ellos,
 * nada: cada uno va aparte. */
typedef struct {
    u64 start, end;
    u32 *functions; /* desplazamientos ordenados desde `start` */
    u32 count, image;
} code_t;
static code_t codes[64];
static u32 n_codes;

static const code_t *code_of(u64 pc) {
    for (u32 i = 0; i < n_codes; ++i)
        if (pc >= codes[i].start && pc < codes[i].end) return &codes[i];
    return 0;
}

static u64 function_of(const code_t *c, u64 pc) {
    if (!c || !c->count) return 0;
    u32 off = (u32)(pc - c->start), lo = 0, hi = c->count;
    while (hi - lo > 1) {
        u32 mid = (lo + hi) / 2;
        if (c->functions[mid] <= off) lo = mid;
        else hi = mid;
    }
    return c->functions[lo] <= off ? c->start + c->functions[lo] : 0;
}

static void images_update(void);
static u32 image_of(u64 pc) {
    for (u32 i = F->h.n_images; i-- > 0;)
        if (pc >= F->images[i].start && pc < F->images[i].end) return i + 1;
    return 0;
}

/* Una línea de Python no tiene dirección. Se guarda con este bit, el número de su función y la línea. */
#define PYTHON (1ull << 63)

static u32 pc_index(u64 pc) {
    u32 at = (u32)((pc * 0x9e3779b97f4a7c15ull) >> 49);
    for (u32 k = 0; k < 64; ++k, at = (at + 1) & (N_PCS - 1)) {
        pc_t *p = &F->pcs[at];
        if (p->pc == pc) return at;
        if (p->pc) continue;
        if (pc & PYTHON) return UINT32_MAX;
        p->image = image_of(pc);
        /* De una biblioteca que se acaba de cargar: lo que se apunte ahora de esta dirección ya no se cambia. */
        if (!p->image) images_update(), p->image = image_of(pc);
        /* Los nombres de los programas salen de su fichero, con los locales incluidos. */
        if (!p->image || !F->images[p->image - 1].program) {
            Dl_info info;
            if (dladdr((void *)(uintptr_t)pc, &info)) {
                p->symbol = (u64)(uintptr_t)info.dli_saddr;
                if (info.dli_sname) p->name = text_add(info.dli_sname);
                else if (info.dli_fname) {
                    const char *slash = strrchr(info.dli_fname, '/');
                    p->name = text_add(slash ? slash + 1 : info.dli_fname);
                }
            }
        }
        atomic_thread_fence(memory_order_release);
        p->pc = pc;
        return at;
    }
    return UINT32_MAX;
}

/* Lo que se copia de un hilo parado. */
#define PY_DEPTH 200
typedef struct {
    u64 pc, lr, sp, fp;
    u64 python[PY_DEPTH][2]; /* de dentro afuera: función de Python y por dónde va */
    u64 window[256];         /* para leer varias de una vez */
    u32 n_python;
    u32 call;     /* Linux: la llamada al sistema en que espera, más uno, y su primer argumento */
    u64 argument;
    u64 chain[DEPTH], slot[DEPTH]; /* marcos con puntero: vuelta y dónde está guardada */
    u32 n_chain, words;
    u64 stack[4096];
} snap_t;

#define ADDRESS(x) ((x) & 0x00007fffffffffffull) /* sin la firma del puntero */

static int read_own(u64 from, void *to, size_t n);

/* Si `ra` es la vuelta de una llamada: 1 directa (deja el destino), 2 indirecta, 0 no lo es. Se mira solo la primera vez, y con una
 * lectura que no puede fallar: `ra` es un número que había en la pila, y donde hubo una biblioteca puede que ya no haya nada. */
static int after_call(u64 ra, u64 *target) {
    static struct {
        u64 ra, target;
        int kind;
    } known[1 << 13], *k;
    k = &known[(ra * 0x9e3779b97f4a7c15ull) >> 51];
    if (k->ra != ra) {
        k->ra = ra, k->target = 0, k->kind = 0;
#if defined(__aarch64__)
        u32 w;
        if (!(ra & 3) && read_own(ra - 4, &w, 4)) {
            if ((w & 0xfc000000u) == 0x94000000u) k->kind = 1, k->target = ra - 4 + (u64)((int64_t)((int32_t)(w << 6) >> 6) * 4);
            else if ((w & 0xfffffc1fu) == 0xd63f0000u || (w & 0xfffff000u) == 0xd73f0000u) k->kind = 2;
        }
#elif defined(__x86_64__)
        u8 p[7];
        int32_t d;
        if (read_own(ra - 7, p, 7)) {
            memcpy(&d, p + 3, 4);
            if (p[2] == 0xe8) k->kind = 1, k->target = ra + (u64)(int64_t)d;
            else
                for (int n = 2; n <= 7; ++n)
                    if (p[7 - n] == 0xff && ((p[8 - n] >> 3) & 7) == 2) k->kind = 2;
        }
#endif
    }
    *target = k->target;
    return k->kind;
}

/* ¿Llegó la llamada anterior a `ra` a la función `callee`? A la que no es de un programa se entra por
 * un trampolín, que tampoco es el principio de ninguna función conocida. */
static int calls(u64 ra, u64 callee) {
    const code_t *c = code_of(ra - 1);
    if (!c || ra - c->start < 8) return 0;
    u64 target = 0;
    int kind = after_call(ra, &target);
    if (kind != 1) return kind == 2;
    if (callee) return target == callee;
    const code_t *t = code_of(target);
    return !t || function_of(t, target) != target;
}

/* Reconstruye la pila. OSIR no guarda puntero de marco (costaría rendimiento), así que entre los
 * marcos que sí lo tienen se buscan vueltas de llamadas que cuadren con la función de abajo. */
static u32 unwind(const snap_t *s, u64 *out) {
    u32 n = 0;
    out[n++] = s->pc;
    u64 callee = function_of(code_of(s->pc), s->pc);
    u32 link = 0;
    /* Los marcos por debajo de `sp` no existen. */
    while (link < s->n_chain && s->slot[link] < s->sp) ++link;
    u64 lr = ADDRESS(s->lr);
    int leaf = 0;
    if (lr && code_of(lr - 1) && calls(lr, callee)) {
        leaf = 1;
        out[n++] = lr;
        callee = function_of(code_of(lr - 1), lr - 1);
    }
    for (u32 w = 0; n < DEPTH; ++w) {
        u64 at = s->sp + 8ull * w;
        if (w >= s->words) {
            /* Más arriba no hay copia: queda la cadena de marcos. */
            for (; link < s->n_chain && n < DEPTH; ++link) out[n++] = s->chain[link];
            break;
        }
        if (link < s->n_chain && at == s->slot[link]) {
            u64 ra = s->chain[link++];
            /* La hoja que ya guardó su vuelta la tiene a la vez en el registro. */
            if (!(leaf && n == 2 && out[1] == ra)) out[n++] = ra;
            const code_t *c = code_of(ra - 1);
            callee = function_of(c, ra - 1);
            continue;
        }
        u64 v = ADDRESS(s->stack[w]);
        if (!n_codes || !code_of(v - 1) || !calls(v, callee)) continue;
        if (leaf && n == 2 && out[1] == v) continue;
        out[n++] = v;
        callee = function_of(code_of(v - 1), v - 1);
    }
    return n;
}

static u32 stack_index(const u64 *pcs, u32 depth) {
    u64 hash = 1469598103934665603ull;
    for (u32 i = 0; i < depth; ++i) hash = (hash ^ pcs[i]) * 1099511628211ull;
    hash |= 1;
    u32 at = (u32)((hash * 0x9e3779b97f4a7c15ull) >> 50);
    for (u32 k = 0; k < 64; ++k, at = (at + 1) & (N_STACKS - 1)) {
        stack_t_ *s = &F->stacks[at];
        if (s->hash == hash) return at;
        if (s->hash) continue;
        u32 d = 0;
        for (u32 i = 0; i < depth; ++i) {
            /* La vuelta apunta a la instrucción siguiente: la línea es la de la llamada. */
            u32 p = pc_index(i && !(pcs[i] & PYTHON) ? pcs[i] - 1 : pcs[i]);
            if (p != UINT32_MAX) s->pcs[d++] = p;
        }
        s->depth = d;
        atomic_thread_fence(memory_order_release);
        s->hash = hash;
        F->h.n_stacks++;
        return at;
    }
    F->h.lost_stacks++;
    return UINT32_MAX;
}

/* ---- Un hilo observado ---- */

typedef struct {
    u64 id, port;
    u64 stack_end;
    u64 last_cpu;
    u64 last_sp, last_pc;
    u64 ring; /* + 1 */
    int seen, mute, awake;
    u64 ran, ready; /* lo que había corrido y esperado núcleo en la última muestra */
    double owed;    /* lo corrido que falta por apuntar */
    u64 from;       /* desde cuándo hay que apuntar en esta vuelta */
    int todo;       /* 1 corría al mirar, 2 esperaba */
    u64 cpu;        /* lo que lleva gastado */
    int moved;      /* espera en otro sitio que la última vez */
    u64 asked;      /* cuándo se le preguntó dónde espera, si el sistema no lo dice */
    int fd_syscall, fd_stat, fd_sched;
    u64 python; /* el hilo de Python que es, o 0 */
    u32 call;   /* lo último que se supo de dónde espera, como en snap_t */
    u64 argument;
} local_t;
static local_t L[N_THREADS];
/* Lo que el hilo principal gastó en arrancar no es de lo que se le ve hacer después. */
static u64 main_id, main_spent;
static u64 own_cpu(u32 t, u64 cpu) { return L[t].id != main_id ? cpu : cpu > main_spent ? cpu - main_spent : 0; }
/* Un hilo que podía seguir: 1 si ha corrido, 3 si le ha faltado núcleo. El sistema los llama igual a
 * los dos, pero sabe cuánto ha corrido cada uno: se reparte para que las sumas salgan como las suyas.
 * Sin escasez de núcleos, lo que no ha corrido es que durmió un poco. */
static u8 ran_or_ready(local_t *l, u64 dt, u64 ran, int scarce, int seen) {
    if (!l->awake) {
        /* Primera vez, o acaba de despertar: lo anterior no dice nada de ahora. */
        l->awake = 1, l->owed = 0;
        return seen ? 1 : 3;
    }
    l->owed += (double)(scarce ? ran : dt);
    if (l->owed < (double)dt / 2) return 3;
    l->owed -= (double)dt;
    return 1;
}

static snap_t crash_snap;
static _Atomic int crash_ready;
static _Atomic u64 crash_tid;

static void record(u32 t, u32 stack, u8 state, u64 from, u64 to) {
    thread_t_ *th = &F->threads[t];
    local_t *l = &L[t];
    u64 dt = to - from;
    th->last_ns = to;
    if (state == 1) th->run_ns += dt;
    else th->wait_ns += dt;
    if (stack != UINT32_MAX) {
        if (state == 1) F->stacks[stack].run_ns += dt;
        else F->stacks[stack].wait_ns += dt;
    }
    F->h.samples++;
    ring_t *r = l->ring ? &F->ring[(l->ring - 1) % N_RING] : 0;
    if (r && F->h.ring_head - (l->ring - 1) < N_RING && r->stack == stack && r->state == state && r->to_ns == from
        && r->cpu == (u8)th->cpu) {
        r->to_ns = to;
        r->samples++;
    } else {
        u64 at = F->h.ring_head;
        r = &F->ring[at % N_RING];
        *r = (ring_t){.from_ns = from, .to_ns = to, .stack = stack, .samples = 1, .thread = (u16)t, .state = state,
                      .cpu = (u8)th->cpu};
        atomic_thread_fence(memory_order_release);
        F->h.ring_head = at + 1;
        l->ring = at + 1;
    }
    th->stack = stack;
    th->state = state;
}

static u32 thread_slot(u64 id) {
    u32 free_slot = UINT32_MAX;
    for (u32 i = 0; i < F->h.n_threads; ++i) {
        if (F->threads[i].alive && L[i].id == id) return i;
    }
    if (F->h.n_threads < N_THREADS) free_slot = F->h.n_threads;
    else {
        /* Llena: se reutiliza la entrada del hilo que acabó hace más tiempo. */
        u64 oldest = UINT64_MAX;
        for (u32 i = 0; i < N_THREADS; ++i)
            if (!F->threads[i].alive && F->threads[i].last_ns < oldest) oldest = F->threads[i].last_ns, free_slot = i;
        if (free_slot == UINT32_MAX) return UINT32_MAX;
    }
    memset(&F->threads[free_slot], 0, sizeof(thread_t_));
    memset(&L[free_slot], 0, sizeof(local_t));
    L[free_slot].id = id;
    L[free_slot].fd_stat = L[free_slot].fd_syscall = L[free_slot].fd_sched = -1;
    F->threads[free_slot].id = id;
    F->threads[free_slot].alive = 1;
    F->threads[free_slot].first_ns = F->threads[free_slot].last_ns = now_rel();
    F->threads[free_slot].stack = UINT32_MAX;
    if (free_slot == F->h.n_threads) F->h.n_threads++;
    return free_slot;
}

/* Sigue la cadena de marcos. El hilo está parado: su pila no cambia. */
static void chain(snap_t *s, u64 end) {
    u64 fp = s->fp;
    s->n_chain = 0;
    while (s->n_chain < DEPTH && fp >= s->sp && fp + 16 <= end && !(fp & 7)) {
        u64 next = ((u64 *)(uintptr_t)fp)[0], ra = ADDRESS(((u64 *)(uintptr_t)fp)[1]);
        if (ra < 4096) break;
        s->slot[s->n_chain] = fp + 8;
        s->chain[s->n_chain++] = ra;
        next = ADDRESS(next);
        if (next <= fp) break;
        fp = next;
    }
}

static void copy_stack(snap_t *s, u64 end) {
    u64 n = end > s->sp && !(s->sp & 7) ? (end - s->sp) / 8 : 0;
    if (n > sizeof s->stack / 8) n = sizeof s->stack / 8;
    /* Sin memcpy: en Linux esto corre dentro de una señal y en macOS con otro hilo parado. */
    const volatile u64 *from = (const volatile u64 *)(uintptr_t)s->sp;
    for (u64 i = 0; i < n; ++i) s->stack[i] = from[i];
    s->words = (u32)n;
}

/* Lee de este mismo proceso sin riesgo: si ahí ya no hay nada, devuelve 0. Se puede usar dentro de una señal y con hilos parados. */
#if defined(__APPLE__)
static int read_own(u64 from, void *to, size_t n) {
    mach_vm_size_t got = 0;
    return mach_vm_read_overwrite(mach_task_self(), from, n, (mach_vm_address_t)(uintptr_t)to, &got) == KERN_SUCCESS && got == n;
}
#else
static int own_memory = -1;
static int read_own(u64 from, void *to, size_t n) {
    return own_memory >= 0 && pread(own_memory, to, n, (off_t)from) == (ssize_t)n;
}
#endif

/* ======================== Python ======================== */

/* De un programa en Python, las líneas que interesan son las suyas y no las del intérprete. Cada hilo tiene en memoria la lista de
 * funciones de Python por las que va: se lee cuando se copia su pila, y lo demás (nombre, fichero y línea), después. Todo son lecturas
 * que no pueden fallar: no se llama a Python ni se le pide su cerrojo, así que da igual en qué momento se le pille.
 *
 * Dónde está cada cosa cambia con la versión. Desde la 3.13 lo publica él mismo (`_Py_DebugOffsets`, al principio de `_PyRuntime`);
 * en la 3.12, que no, se sabe por sus cabeceras. Con otras no se enseñan sus líneas. */
static struct {
    int found;
    u16 next, native, frame, through;           /* hilo; en la 3.12 a la función actual se llega por otro puntero */
    u16 previous, executable, instruction, owner; /* función en marcha */
    u16 file, name, table, first, code;         /* objeto código */
    u16 state, ascii, data, size, type;         /* textos y bytes */
    u16 lock;                                   /* del intérprete, el puntero al cerrojo que solo puede tener un hilo */
    u64 code_type, eval, start, end, gil;       /* y el intérprete: su bucle, su imagen y ese cerrojo */
    void *(*main)(void), *(*threads)(void *);
} py;

static void python_find(void) {
    static u32 seen;
    if (py.found || seen == F->h.n_images) return;
    seen = F->h.n_images;
    const unsigned long *version = dlsym(RTLD_DEFAULT, "Py_Version");
    void *type = dlsym(RTLD_DEFAULT, "PyCode_Type"), *eval = dlsym(RTLD_DEFAULT, "_PyEval_EvalFrameDefault");
    *(void **)&py.main = dlsym(RTLD_DEFAULT, "PyInterpreterState_Main");
    *(void **)&py.threads = dlsym(RTLD_DEFAULT, "PyInterpreterState_ThreadHead");
    if (!version || !type || !eval || !py.main || !py.threads) return;
    const u32 minor = (u32)(*version >> 16);
    /* Puesto en `_Py_DebugOffsets`, en palabras: los de cada versión, en el orden de abajo. */
    static const u8 at[3][18] = {
        {21, 25, 23, 29, 30, 31, 33, 35, 37, 38, 39, 43, 68, 70, 66, 65, 45, 14},
        {24, 28, 26, 32, 33, 34, 36, 40, 42, 43, 44, 48, 78, 80, 76, 75, 51, 15},
        {24, 31, 26, 40, 41, 42, 44, 48, 50, 51, 52, 56, 90, 92, 88, 87, 59, 15}};
    static const u16 fixed[18] = {8, 144, 56, 8, 0, 56, 70, 112, 128, 136, 68, 192, 32, 40, 32, 16, 8, 384};
    u16 *const to[18] = {&py.next, &py.native, &py.frame, &py.previous, &py.executable, &py.instruction, &py.owner, &py.file, &py.name,
                         &py.table, &py.first, &py.code, &py.state, &py.ascii, &py.data, &py.size, &py.type, &py.lock};
    if (minor == 0x030c) {
        for (int i = 0; i < 18; ++i) *to[i] = fixed[i];
        py.through = 1;
    } else if (minor >= 0x030d && minor <= 0x030f) {
        const u64 *o = dlsym(RTLD_DEFAULT, "_PyRuntime");
        if (!o || memcmp(o, "xdebugpy", 8) || o[1] >> 16 != minor) return;
        for (int i = 0; i < 18; ++i) *to[i] = (u16)o[at[minor - 0x030d][i]];
    } else return;
    if (py.previous > 80 || py.executable > 80 || py.instruction > 80 || py.owner > 87 || py.native > 240 || py.frame > 240) return;
    py.code_type = (u64)(uintptr_t)type;
    py.eval = (u64)(uintptr_t)eval;
    u32 image = image_of(py.eval);
    if (image) py.start = F->images[image - 1].start, py.end = F->images[image - 1].end;
    py.found = 1;
}

/* Qué hilo del sistema es cada hilo de Python. La lista puede cambiar mientras se recorre: a lo sumo falta uno hasta la próxima vez. */
static void python_threads(void) {
    if (!py.found) return;
    for (u32 i = 0; i < F->h.n_threads; ++i) L[i].python = 0;
    void *main = py.main();
    u64 gil, every;
    /* Lo primero que hay en él es cada cuántos microsegundos se cede: sirve para saber que es eso. */
    if (main && read_own((u64)(uintptr_t)main + py.lock, &gil, 8) && read_own(gil, &every, 8) && every && every <= 10000000) py.gil = gil;
    u64 at = main ? (u64)(uintptr_t)py.threads(main) : 0;
    for (int k = 0; at && k < 1024; ++k) {
        u64 t[32];
        if (!read_own(at, t, sizeof t)) return;
        for (u32 i = 0; i < F->h.n_threads; ++i)
            if (F->threads[i].alive && L[i].id == t[py.native / 8]) L[i].python = at;
        at = t[py.next / 8];
    }
}

/* Por qué funciones de Python va este hilo, que está parado o es quien llama. */
static void python_chain(snap_t *s, u64 thread, u64 id) {
    u64 t[32], at, from = 0;
    s->n_python = 0;
    if (!thread || !read_own(thread, t, sizeof t) || t[py.native / 8] != id) return;
    at = t[py.frame / 8];
    if (py.through && !read_own(at, &at, 8)) return;
    for (int k = 0; at && !(at & 7) && k < 2 * PY_DEPTH && s->n_python < PY_DEPTH; ++k) {
        /* Las que se llaman unas a otras suelen estar seguidas, cada una detrás de la que la llama. */
        const u64 need = 88, all = sizeof s->window;
        if (!from || at < from || at + need > from + all) {
            from = at + need - all;
            if (!read_own(from, s->window, all) && (from = at, !read_own(at, s->window, need))) break;
        }
        const u64 *f = &s->window[(at - from) / 8];
        /* Los de tipo 3 y 4 los pone el intérprete entre una llamada desde C y otra. */
        if (((const u8 *)f)[py.owner] < 3) {
            s->python[s->n_python][0] = f[py.executable / 8] & ~3ull;
            s->python[s->n_python++][1] = f[py.instruction / 8];
        }
        at = f[py.previous / 8];
    }
}

/* Un texto de Python, en UTF-8. */
static int python_text(u64 at, char *to, size_t cap) {
    u64 head[8];
    if (!at || !read_own(at, head, sizeof head)) return 0;
    const u32 state = *(u32 *)((u8 *)head + py.state), width = state >> 2 & 7;
    /* Compacto: los caracteres van detrás, de 1, 2 o 4 bytes. */
    if (!(state >> 5 & 1) || (width != 1 && width != 2 && width != 4)) return 0;
    u64 n = head[py.size / 8];
    if (n > 500) n = 500;
    u8 raw[2000];
    if (n && !read_own(at + py.ascii + (state >> 6 & 1 ? 0 : 16), raw, n * width)) return 0;
    size_t k = 0;
    for (u64 i = 0; i < n && k + 5 < cap; ++i) {
        u32 c = width == 1 ? raw[i] : width == 2 ? ((u16 *)raw)[i] : ((u32 *)raw)[i];
        if (c < 0x80) to[k++] = (char)c;
        else if (c < 0x800) to[k++] = (char)(0xc0 | c >> 6), to[k++] = (char)(0x80 | (c & 63));
        else if (c < 0x10000) to[k++] = (char)(0xe0 | c >> 12), to[k++] = (char)(0x80 | (c >> 6 & 63)), to[k++] = (char)(0x80 | (c & 63));
        else to[k++] = (char)(0xf0 | c >> 18), to[k++] = (char)(0x80 | (c >> 12 & 63)), to[k++] = (char)(0x80 | (c >> 6 & 63)), to[k++] = (char)(0x80 | (c & 63));
    }
    to[k] = 0;
    return 1;
}

/* La línea de una instrucción: la tabla va por tramos, y cada uno dice cuántas ocupa y cuánto cambia la línea (PEP 626). */
static u32 python_line(u64 table, u32 first, u64 instruction) {
    u64 head[4], left;
    if (!read_own(table, head, sizeof head)) return first;
    left = head[py.size / 8];
    static u8 b[4096 + 16];
    u64 at = table + py.data, done = 0;
    int64_t line = first, found = first;
    for (size_t have = 0, i = 0; left || i < have;) {
        /* Que quepa siempre un tramo entero, que son 16 bytes como mucho. */
        if (have - i < 32 && left) {
            memmove(b, b + i, have - i);
            have -= i, i = 0;
            size_t more = sizeof b - have < left ? sizeof b - have : (size_t)left;
            if (!read_own(at, b + have, more)) break;
            have += more, at += more, left -= more;
        }
        const u8 kind = b[i] >> 3 & 15, units = (b[i] & 7) + 1;
        int64_t delta = 0;
        size_t k = i + 1;
        if (kind == 13 || kind == 14) {
            u32 v = 0, shift = 0;
            for (;; shift += 6) {
                if (k == have || shift > 24) return first;
                v |= (u32)(b[k] & 63) << shift;
                if (!(b[k++] & 64)) break;
            }
            delta = v & 1 ? -(int64_t)(v >> 1) : (int64_t)(v >> 1);
        } else if (kind >= 10 && kind <= 12) delta = kind - 10;
        line += delta;
        /* Las que pone él, sin línea, valen por la anterior. */
        if (kind != 15) found = line;
        done += units;
        if (instruction < done) break;
        while (k < have && !(b[k] & 0x80)) ++k;
        i = k;
    }
    return found > 0 ? (u32)found : first;
}

/* Las funciones de Python ya vistas. Otra puede ocupar el sitio de una que desapareció: por eso se comprueba de vez en cuando. */
typedef struct {
    u64 code, name, file, table, checked;
    u32 first, index, name_at, file_at, own; /* own: ni de Python ni instalado con pip */
} py_code_t;
static py_code_t py_codes[1u << 13];
static struct { u64 key; u32 line; } py_lines[1u << 14];

static u32 python_file(const char *path) {
    static u32 files[512], n;
    for (u32 i = 0; i < n; ++i)
        if (!strcmp(F->text + files[i], path)) return files[i];
    u32 at = text_add(path);
    if (n < 512) files[n++] = at;
    return at;
}

/* Lo que se guarda en la pila por una función de Python, o 0. */
static u64 python_frame(u64 code, u64 instruction, u64 now, u32 *own) {
    static u32 count;
    if (code & 7) return 0;
    py_code_t *c = 0;
    u32 at = (u32)((code * 0x9e3779b97f4a7c15ull) >> 51);
    for (u32 k = 0; k < 64 && !c; ++k, at = (at + 1) & ((1u << 13) - 1))
        if (py_codes[at].code == code || !py_codes[at].code) c = &py_codes[at];
    if (!c) return 0;
    if (c->code != code || now - c->checked > 100000000) {
        u64 o[32];
        if (!read_own(code, o, sizeof o) || o[py.type / 8] != py.code_type) return 0;
        const u32 first = *(u32 *)((u8 *)o + py.first);
        if (c->code != code || c->name != o[py.name / 8] || c->file != o[py.file / 8] || c->table != o[py.table / 8] || c->first != first) {
            char name[1024], file[1024];
            if (!python_text(o[py.name / 8], name, sizeof name) || !python_text(o[py.file / 8], file, sizeof file)) return 0;
            *c = (py_code_t){.code = code, .name = o[py.name / 8], .file = o[py.file / 8], .table = o[py.table / 8], .first = first};
            c->index = ++count & 0x7fffffff;
            c->name_at = text_add(name), c->file_at = python_file(file);
            c->own = file[0] != '<' && !strstr(file, "/lib/python3") && !strstr(file, "/site-packages/") && !strstr(file, "/dist-packages/");
        }
        c->checked = now;
    }
    *own = c->own;
    const u64 offset = instruction - (code + py.code);
    const u64 unit = offset >> 63 ? 0 : offset / 2, key = (u64)c->index << 32 | (u32)unit;
    const u32 slot = (u32)((key * 0x9e3779b97f4a7c15ull) >> 50);
    if (py_lines[slot].key != key) py_lines[slot].line = python_line(c->table, c->first, unit), py_lines[slot].key = key;
    const u64 pc = PYTHON | (u64)c->index << 32 | py_lines[slot].line;
    u32 to = (u32)((pc * 0x9e3779b97f4a7c15ull) >> 49);
    for (u32 k = 0; k < 64; ++k, to = (to + 1) & (N_PCS - 1)) {
        pc_t *p = &F->pcs[to];
        if (p->pc == pc) return pc;
        if (p->pc) continue;
        p->name = c->name_at, p->image = UINT32_MAX;
        p->symbol = (u64)c->file_at << 32 | (u32)pc;
        atomic_thread_fence(memory_order_release);
        p->pc = pc;
        return pc;
    }
    return 0;
}

/* Pone las funciones de Python en lugar de las del intérprete: debajo queda lo que llaman, que es lo que se ejecuta. */
static u32 python_join(const snap_t *s, u64 *pcs, u32 n) {
    u32 cut = 0;
    int inside = 0;
    for (; cut < n; ++cut) {
        const u64 pc = pcs[cut] - (cut ? 1 : 0);
        if (function_of(code_of(pc), pc) == py.eval) break;
        const int here = pc >= py.start && pc < py.end;
        if (inside && !here) break;
        inside = here;
    }
    const u32 room = s->n_python < 12 ? s->n_python : 12;
    if (cut > DEPTH - room) cut = DEPTH - room;
    const u64 now = now_rel();
    n = cut;
    /* Si no caben todas, las de dentro y, de las demás, las del programa: al importar hay decenas de por medio. */
    const u32 near = s->n_python <= DEPTH - cut ? DEPTH : cut + (DEPTH - cut) / 2;
    for (u32 i = 0; i < s->n_python && n < DEPTH; ++i) {
        u32 own = 0;
        const u64 pc = python_frame(s->python[i][0], s->python[i][1], now, &own);
        if (pc && (own || n < near)) pcs[n++] = pc;
    }
    return n;
}

#if defined(__linux__)
/* Lo que no tiene dirección ni línea pero sí nombre. */
#define NAMED (1ull << 62)
static u64 named(u64 key, const char *name) {
    u32 at = (u32)((key * 0x9e3779b97f4a7c15ull) >> 49);
    for (u32 k = 0; k < 64; ++k, at = (at + 1) & (N_PCS - 1)) {
        pc_t *p = &F->pcs[at];
        if (p->pc == key) return key;
        if (p->pc) continue;
        p->name = text_add(name);
        atomic_thread_fence(memory_order_release);
        p->pc = key;
        return key;
    }
    return 0;
}

/* En qué llamada al sistema se espera. La biblioteca de C no suele traer los nombres de sus funciones internas. */
static const char *call_name(u32 n) {
    static const struct { u16 n; const char *name; } names[] = {
        {SYS_futex, "futex"}, {SYS_read, "read"}, {SYS_write, "write"}, {SYS_readv, "readv"}, {SYS_writev, "writev"},
        {SYS_pread64, "pread"}, {SYS_pwrite64, "pwrite"}, {SYS_ppoll, "ppoll"}, {SYS_pselect6, "pselect"}, {SYS_epoll_pwait, "epoll_wait"},
        {SYS_nanosleep, "nanosleep"}, {SYS_clock_nanosleep, "clock_nanosleep"}, {SYS_recvfrom, "recvfrom"}, {SYS_recvmsg, "recvmsg"},
        {SYS_sendto, "sendto"}, {SYS_sendmsg, "sendmsg"}, {SYS_accept, "accept"}, {SYS_accept4, "accept"}, {SYS_connect, "connect"},
        {SYS_fsync, "fsync"}, {SYS_fdatasync, "fsync"}, {SYS_openat, "openat"}, {SYS_close, "close"}, {SYS_ioctl, "ioctl"},
        {SYS_wait4, "wait4"}, {SYS_waitid, "waitid"},
#ifdef SYS_poll
        {SYS_poll, "poll"}, {SYS_select, "select"}, {SYS_epoll_wait, "epoll_wait"}, {SYS_open, "open"},
#endif
    };
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
        if (names[i].n == n) return names[i].name;
    return 0;
}
#endif

static u32 store(const snap_t *s) {
    u64 pcs[DEPTH];
    if (!image_of(s->pc)) images_update();
    u32 n = unwind(s, pcs);
#if defined(__linux__)
    if (s->call || s->argument) {
        const u32 at = pc_index(s->pc);
        const char *call = s->call ? call_name(s->call - 1) : 0;
        /* Sin símbolo y fuera del programa. */
        if (at != UINT32_MAX && call && !F->pcs[at].symbol && !(F->pcs[at].image && F->images[F->pcs[at].image - 1].program)) {
            const u64 key = named(NAMED | s->call, call);
            if (key) pcs[0] = key;
        }
        /* Quien espera ese cerrojo de Python espera dentro de él. */
        if (s->n_python && py.gil && s->argument >= py.gil && s->argument < py.gil + 256) {
            const u64 key = named(NAMED | 1ull << 32, "take_gil");
            if (key) pcs[0] = key;
        }
    }
#endif
    if (s->n_python) n = python_join(s, pcs, n);
    return stack_index(pcs, n);
}

#if defined(__APPLE__)
/* ======================== macOS ======================== */

static mach_timebase_info_data_t timebase;
static u64 mach_ns(u64 t) { return timebase.denom ? t * timebase.numer / timebase.denom : t; }

static struct {
    const struct mach_header_64 *header;
    int64_t slide;
} pending[N_IMAGES];
static _Atomic u32 n_pending;
static u32 done_pending;

static void image_added(const struct mach_header *mh, intptr_t slide) {
    u32 at = atomic_fetch_add(&n_pending, 1);
    if (at >= N_IMAGES) return;
    pending[at].slide = slide;
    atomic_store_explicit((_Atomic(const struct mach_header_64 *) *)&pending[at].header,
                          (const struct mach_header_64 *)mh, memory_order_release);
}

static void image_add(const struct mach_header_64 *mh, int64_t slide) {
    Dl_info info;
    if (mh->magic != MH_MAGIC_64 || F->h.n_images >= N_IMAGES || !dladdr(mh, &info) || !info.dli_fname) return;
    image_t *im = &F->images[F->h.n_images];
    memset(im, 0, sizeof *im);
    im->base = (u64)slide;
    /* Ni las del sistema ni el propio observador. */
    int own = !(mh->flags & 0x80000000u) && strncmp(info.dli_fname, "/usr/lib/", 9) && strncmp(info.dli_fname, "/System/", 8);
    Dl_info self;
    if (dladdr((void *)image_add, &self) && self.dli_fbase == (void *)mh) own = 0;
    im->program = (u32)own;
    const struct load_command *lc = (const void *)(mh + 1);
    u64 linkedit = 0;
    const struct linkedit_data_command *starts = 0;
    for (u32 i = 0; i < mh->ncmds; ++i, lc = (const void *)((const char *)lc + lc->cmdsize)) {
        if (lc->cmd == LC_SEGMENT_64) {
            const struct segment_command_64 *g = (const void *)lc;
            if (!strcmp(g->segname, "__TEXT")) {
                im->start = g->vmaddr + (u64)slide;
                im->end = im->start + g->vmsize;
            } else if (!strcmp(g->segname, "__LINKEDIT")) linkedit = g->vmaddr + (u64)slide - g->fileoff;
        } else if (lc->cmd == LC_UUID) memcpy(im->uuid, ((const struct uuid_command *)lc)->uuid, 16);
        else if (lc->cmd == LC_FUNCTION_STARTS) starts = (const void *)lc;
    }
    im->path = text_add(info.dli_fname);
    atomic_thread_fence(memory_order_release);
    u32 index = F->h.n_images++;
    if (!own || n_codes == sizeof codes / sizeof *codes) return;
    code_t *c = &codes[n_codes];
    *c = (code_t){.start = im->start, .end = im->end, .image = index};
    if (starts && linkedit) {
        const u8 *p = (const u8 *)(uintptr_t)(linkedit + starts->dataoff), *end = p + starts->datasize;
        u32 cap = starts->datasize; /* cada función ocupa al menos un byte */
        c->functions = malloc(4ull * (cap + 1));
        u64 at = 0;
        while (c->functions && p < end && *p) {
            u64 v = 0;
            int shift = 0;
            do v |= (u64)(*p & 0x7f) << shift, shift += 7;
            while (p < end && *p++ & 0x80);
            at += v;
            c->functions[c->count++] = (u32)at;
        }
    }
    n_codes++;
}

static void images_update(void) {
    u32 n = atomic_load(&n_pending);
    if (n > N_IMAGES) n = N_IMAGES;
    for (; done_pending < n; ++done_pending) {
        const struct mach_header_64 *mh = atomic_load_explicit(
            (_Atomic(const struct mach_header_64 *) *)&pending[done_pending].header, memory_order_acquire);
        if (!mh) return;
        image_add(mh, pending[done_pending].slide);
    }
}

static u64 current_tid(void) {
    u64 id = 0;
    pthread_threadid_np(0, &id);
    return id;
}

static void threads_update(void) {
    thread_act_array_t list;
    mach_msg_type_number_t n;
    if (task_threads(mach_task_self(), &list, &n) != KERN_SUCCESS) return;
    for (u32 i = 0; i < F->h.n_threads; ++i) L[i].seen = 0;
    u64 me = current_tid();
    for (u32 k = 0; k < n; ++k) {
        thread_identifier_info_data_t id;
        mach_msg_type_number_t c = THREAD_IDENTIFIER_INFO_COUNT;
        u32 slot = UINT32_MAX;
        if (thread_info(list[k], THREAD_IDENTIFIER_INFO, (thread_info_t)&id, &c) == KERN_SUCCESS && id.thread_id != me)
            slot = thread_slot(id.thread_id);
        if (slot == UINT32_MAX || L[slot].port) {
            if (slot != UINT32_MAX) L[slot].seen = 1;
            mach_port_deallocate(mach_task_self(), list[k]);
            continue;
        }
        L[slot].port = list[k];
        L[slot].seen = 1;
        thread_extended_info_data_t ext;
        c = THREAD_EXTENDED_INFO_COUNT;
        if (thread_info(list[k], THREAD_EXTENDED_INFO, (thread_info_t)&ext, &c) == KERN_SUCCESS)
            strlcpy(F->threads[slot].name, ext.pth_name, sizeof F->threads[slot].name);
    }
    vm_deallocate(mach_task_self(), (vm_address_t)list, n * sizeof *list);
    for (u32 i = 0; i < F->h.n_threads; ++i) {
        if (!F->threads[i].alive || L[i].seen) continue;
        F->threads[i].alive = 0;
        if (L[i].port) mach_port_deallocate(mach_task_self(), (mach_port_t)L[i].port);
        L[i].port = 0;
    }
}

static u64 region_end(u64 sp) {
    mach_vm_address_t at = sp;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t c = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = 0;
    if (mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &c, &object)
            != KERN_SUCCESS || at > sp || !(info.protection & VM_PROT_READ))
        return 0;
    return at + size;
}

static int read_registers(mach_port_t port, snap_t *s) {
#if defined(__aarch64__)
    arm_thread_state64_t r;
    mach_msg_type_number_t c = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(port, ARM_THREAD_STATE64, (thread_state_t)&r, &c) != KERN_SUCCESS) return 0;
    s->pc = ADDRESS(arm_thread_state64_get_pc(r));
    s->lr = ADDRESS(arm_thread_state64_get_lr(r));
    s->sp = ADDRESS(arm_thread_state64_get_sp(r));
    s->fp = ADDRESS(arm_thread_state64_get_fp(r));
#else
    x86_thread_state64_t r;
    mach_msg_type_number_t c = x86_THREAD_STATE64_COUNT;
    if (thread_get_state(port, x86_THREAD_STATE64, (thread_state_t)&r, &c) != KERN_SUCCESS) return 0;
    s->pc = r.__rip, s->lr = 0, s->sp = r.__rsp, s->fp = r.__rbp;
#endif
    return 1;
}

/* Si a este proceso le faltan núcleos: más de un 5 % del tiempo con algún hilo a la espera de uno. */
static int short_of_cores(u64 now) {
    static u64 at, before;
    static int scarce;
    if (!at || now - at > 20000000) {
        struct rusage_info_v6 r;
        if (proc_pid_rusage(owner, RUSAGE_INFO_V6, (rusage_info_t *)&r) != 0) return 0;
        u64 ready = mach_ns(r.ri_runnable_time);
        scarce = ready - before > (now - at) / 20;
        at = now, before = ready;
    }
    return scarce;
}

static int look(u32 t) {
    local_t *l = &L[t];
    thread_basic_info_data_t b;
    mach_msg_type_number_t c = THREAD_BASIC_INFO_COUNT;
    if (!l->port || thread_info((mach_port_t)l->port, THREAD_BASIC_INFO, (thread_info_t)&b, &c) != KERN_SUCCESS) return 0;
    l->cpu = ((u64)b.user_time.seconds + (u64)b.system_time.seconds) * 1000000000ull
           + ((u64)b.user_time.microseconds + (u64)b.system_time.microseconds) * 1000ull;
    F->threads[t].cpu_ns = own_cpu(t, l->cpu);
    return b.run_state == TH_STATE_RUNNING ? 1 : 2;
}

static void sample(u32 t, u64 to) {
    static snap_t snap;
    local_t *l = &L[t];
    u64 from = l->from, cpu = l->cpu;
    u8 state = (u8)l->todo;
    if (state == 2 && F->threads[t].state == 2 && cpu == l->last_cpu && F->threads[t].stack != UINT32_MAX) {
        record(t, F->threads[t].stack, 2, from, to); /* sigue donde estaba */
        return;
    }
    if (state == 1) {
        /* Listo antes y ahora sin haber corrido nada: no durmió, no le tocó núcleo. El contador del
         * proceso solo lo sabe cuando la espera acaba. */
        u64 ran = cpu - l->last_cpu, dt = to - from;
        state = ran_or_ready(l, dt, ran, ran < dt / 20 || (ran < dt && short_of_cores(to)), 1);
    } else l->awake = 0;
    l->last_cpu = cpu;
    u64 a = now_abs();
    if (thread_suspend((mach_port_t)l->port) != KERN_SUCCESS) return;
    int ok = read_registers((mach_port_t)l->port, &snap);
    if (ok) {
        if (snap.sp >= l->stack_end || l->stack_end - snap.sp > (1ull << 30)) l->stack_end = region_end(snap.sp);
        chain(&snap, l->stack_end);
        copy_stack(&snap, l->stack_end);
        python_chain(&snap, l->python, l->id);
    }
    thread_resume((mach_port_t)l->port);
    F->h.stopped_ns += now_abs() - a;
    ++n_stops;
    if (ok) record(t, store(&snap), state, from, to);
}

/* Parar a un hilo espera a que acabe su llamada al sistema, y eso suele despertar a otro. Por eso
 * se apunta primero quién corría, y a los que corrían se les mira cada vez en otro orden. */
static void sample_all(u64 to) {
    static u32 first;
    u32 n = F->h.n_threads;
    for (u32 i = 0; i < n; ++i)
        if (L[i].todo) L[i].todo = look(i);
    for (u32 i = 0; i < n; ++i)
        if (L[i].todo == 2) sample(i, to);
    ++first;
    for (u32 i = 0; i < n; ++i) {
        u32 t = (first + i) % n;
        if (L[t].todo == 1) sample(t, to);
    }
}

static void last_look(u32 t) { (void)look(t); }

/* Ciclos e instrucciones de un hilo por tipo de núcleo. No está en las cabeceras públicas; si el
 * sistema no lo da, los campos se quedan a cero. */
static void thread_counters(u32 t) {
    struct {
        u16 len, r0;
        u32 r1;
        struct {
            u64 instructions, cycles, user, system, energy;
        } level[4];
    } c;
    memset(&c, 0, sizeof c);
    int n = proc_pidinfo(owner, 34, F->threads[t].id, &c, sizeof c);
    if (n < 8 || !c.len || c.len > 4) return;
    F->h.counters |= 3;
    for (int k = 0; k < c.len && k < 2; ++k) {
        F->threads[t].cycles[k] = c.level[k].cycles;
        F->threads[t].instructions[k] = c.level[k].instructions;
        F->threads[t].level_ns[k] = mach_ns(c.level[k].user + c.level[k].system);
    }
}

static void process_counters(tick_t *k) {
    struct rusage_info_v6 r;
    if (proc_pid_rusage(owner, RUSAGE_INFO_V6, (rusage_info_t *)&r) != 0) return;
    k->user_ns = mach_ns(r.ri_user_time);
    k->system_ns = mach_ns(r.ri_system_time);
    /* El sistema no suma los dos tipos de núcleo en el mismo instante: el total puede quedarse un poco corto. */
#define REST(all, part) ((all) > (part) ? (all) - (part) : 0)
    k->cycles[0] = r.ri_pcycles, k->cycles[1] = REST(r.ri_cycles, r.ri_pcycles);
    k->instructions[0] = r.ri_pinstructions, k->instructions[1] = REST(r.ri_instructions, r.ri_pinstructions);
    k->level_ns[0] = mach_ns(r.ri_user_ptime + r.ri_system_ptime);
    k->level_ns[1] = REST(k->user_ns + k->system_ns, k->level_ns[0]);
    k->runnable_ns = mach_ns(r.ri_runnable_time);
    k->resident = r.ri_phys_footprint;
    k->disk_read = r.ri_diskio_bytesread, k->disk_written = r.ri_diskio_byteswritten;
    k->energy_nj = r.ri_energy_nj;
    if (r.ri_cycles) F->h.counters |= 1;
}

static void platform_start(void) {
    mach_timebase_info(&timebase);
    _dyld_register_func_for_add_image(image_added);
}
static void nap(u64 ns) {
    mach_wait_until(mach_absolute_time() + ns * timebase.denom / timebase.numer);
}

#else
/* ======================== Linux ======================== */

static int perf_fd[2] = {-1, -1};
static u64 seen_adds;
static u64 exe_base;

static u64 current_tid(void) { return (u64)syscall(SYS_gettid); }

static int by_value(const void *a, const void *b) {
    u32 x = *(const u32 *)a, y = *(const u32 *)b;
    return (x > y) - (x < y);
}

/* Dónde empieza cada función: la tabla de símbolos está en el fichero, no en memoria. */
static void functions_from(const char *path, u64 bias, code_t *c) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0) return;
    const u8 *b = fstat(fd, &st) || st.st_size < 64 ? MAP_FAILED : mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (b == MAP_FAILED) return;
    const ElfW(Ehdr) *e = (const void *)b;
    u64 size = (u64)st.st_size;
    if (!memcmp(e->e_ident, ELFMAG, 4) && e->e_shoff && e->e_shoff + (u64)e->e_shnum * sizeof(ElfW(Shdr)) <= size) {
        const ElfW(Shdr) *s = (const void *)(b + e->e_shoff);
        for (int want = SHT_SYMTAB; !c->count; want = SHT_DYNSYM) {
            for (int i = 0; i < e->e_shnum; ++i) {
                if ((int)s[i].sh_type != want || s[i].sh_offset + s[i].sh_size > size) continue;
                const ElfW(Sym) *y = (const void *)(b + s[i].sh_offset);
                u64 n = s[i].sh_size / sizeof *y;
                c->functions = malloc(4 * (n + 1));
                for (u64 k = 0; c->functions && k < n; ++k)
                    if (ELF64_ST_TYPE(y[k].st_info) == STT_FUNC && y[k].st_value + bias >= c->start && y[k].st_value + bias < c->end)
                        c->functions[c->count++] = (u32)(y[k].st_value + bias - c->start);
            }
            if (want == SHT_DYNSYM) break;
        }
        if (c->count) qsort(c->functions, c->count, 4, by_value);
    }
    munmap((void *)b, (size_t)st.st_size);
}

typedef struct {
    u64 base, start, end;
    u64 part[4][2]; /* sus tramos de código: BOLT, por ejemplo, deja dos, con un hueco en medio */
    u32 parts;
    char path[512];
} found_t;
static found_t found[N_IMAGES];
static u32 n_found;

static int each_image(struct dl_phdr_info *i, size_t size, void *all) {
    (void)size;
    if (!*(int *)all) {
        /* Solo saber si hay imágenes nuevas. */
        *(int *)all = i->dlpi_adds != seen_adds ? 2 : 3;
        seen_adds = i->dlpi_adds;
        return 1;
    }
    if (n_found == N_IMAGES) return 1;
    found_t *f = &found[n_found];
    f->base = i->dlpi_addr;
    f->start = UINT64_MAX, f->end = 0, f->parts = 0;
    for (int k = 0; k < i->dlpi_phnum; ++k) {
        const ElfW(Phdr) *p = &i->dlpi_phdr[k];
        if (p->p_type != PT_LOAD || !(p->p_flags & PF_X)) continue;
        u64 a = i->dlpi_addr + p->p_vaddr;
        if (a < f->start) f->start = a;
        if (a + p->p_memsz > f->end) f->end = a + p->p_memsz;
        if (f->parts < 4) f->part[f->parts][0] = a, f->part[f->parts++][1] = a + p->p_memsz;
    }
    snprintf(f->path, sizeof f->path, "%s", i->dlpi_name ? i->dlpi_name : "");
    if (f->end) n_found++;
    return 0;
}

static void images_update(void) {
    int all = 0;
    dl_iterate_phdr(each_image, &all);
    if (all != 2) return;
    n_found = 0;
    all = 1;
    dl_iterate_phdr(each_image, &all);
    Dl_info self;
    if (!dladdr((void *)(uintptr_t)images_update, &self)) self.dli_fbase = 0;
    for (u32 i = 0; i < n_found; ++i) {
        found_t *f = &found[i];
        int known = 0;
        for (u32 k = 0; k < F->h.n_images; ++k) known |= F->images[k].start == f->start && F->images[k].end == f->end;
        if (known || F->h.n_images >= N_IMAGES) continue;
        int exe = i == 0;
        if (exe) {
            ssize_t n = readlink("/proc/self/exe", f->path, sizeof f->path - 1);
            f->path[n > 0 ? n : 0] = 0;
            exe_base = f->base;
        }
        const char *p = f->path;
        int own = exe || (p[0] == '/' && strncmp(p, "/lib", 4) && strncmp(p, "/usr/lib", 8) && f->base != (u64)(uintptr_t)self.dli_fbase);
        image_t *im = &F->images[F->h.n_images];
        *im = (image_t){.base = f->base, .start = f->start, .end = f->end, .program = (u32)own};
        im->path = text_add(p);
        atomic_thread_fence(memory_order_release);
        u32 index = F->h.n_images++;
        for (u32 k = 0; own && k < f->parts && n_codes < sizeof codes / sizeof *codes; ++k) {
            codes[n_codes] = (code_t){.start = f->part[k][0], .end = f->part[k][1], .image = index};
            functions_from(p, f->base, &codes[n_codes]);
            n_codes++;
        }
    }
}

static void threads_update(void) {
    DIR *d = opendir("/proc/self/task");
    if (!d) return;
    for (u32 i = 0; i < F->h.n_threads; ++i) L[i].seen = 0;
    u64 me = current_tid();
    for (struct dirent *e; (e = readdir(d));) {
        u64 id = strtoull(e->d_name, 0, 10);
        if (!id || id == me) continue;
        u32 t = thread_slot(id);
        if (t == UINT32_MAX) continue;
        L[t].seen = 1;
        if (L[t].fd_stat >= 0) continue;
        char path[64];
        snprintf(path, sizeof path, "/proc/self/task/%llu/stat", (unsigned long long)id);
        L[t].fd_stat = open(path, O_RDONLY | O_CLOEXEC);
        snprintf(path, sizeof path, "/proc/self/task/%llu/syscall", (unsigned long long)id);
        L[t].fd_syscall = open(path, O_RDONLY | O_CLOEXEC);
        snprintf(path, sizeof path, "/proc/self/task/%llu/schedstat", (unsigned long long)id);
        L[t].fd_sched = open(path, O_RDONLY | O_CLOEXEC);
    }
    closedir(d);
    for (u32 i = 0; i < F->h.n_threads; ++i) {
        if (!F->threads[i].alive || L[i].seen) continue;
        F->threads[i].alive = 0;
        if (L[i].fd_stat >= 0) close(L[i].fd_stat);
        if (L[i].fd_syscall >= 0) close(L[i].fd_syscall);
        if (L[i].fd_sched >= 0) close(L[i].fd_sched);
        L[i].fd_stat = L[i].fd_syscall = L[i].fd_sched = -1;
    }
}

/* Nombre, CPU gastada, núcleo y estado. */
static char thread_stat(u32 t) {
    char b[512];
    ssize_t n = L[t].fd_stat >= 0 ? pread(L[t].fd_stat, b, sizeof b - 1, 0) : 0;
    if (n <= 0) return 0;
    b[n] = 0;
    char *open_ = strchr(b, '('), *close_ = strrchr(b, ')');
    if (!open_ || !close_) return 0;
    size_t len = (size_t)(close_ - open_ - 1);
    if (len >= sizeof F->threads[t].name) len = sizeof F->threads[t].name - 1;
    memcpy(F->threads[t].name, open_ + 1, len);
    F->threads[t].name[len] = 0;
    char state = close_[2];
    u64 v[40] = {0};
    int k = 3;
    for (char *p = close_ + 3; *p && k < 40; ++k) v[k] = strtoull(p, &p, 10);
    static long hz;
    if (!hz) hz = sysconf(_SC_CLK_TCK);
    /* Campos 14 y 15 (tiempos) y 39 (núcleo) de proc(5), contando desde 1. */
    if (L[t].fd_sched < 0) F->threads[t].cpu_ns = (v[13] + v[14]) * (1000000000ull / (u64)hz);
    F->threads[t].cpu = (u32)v[38];
    return state;
}

static u64 region_end(u64 sp) {
    FILE *f = fopen("/proc/self/maps", "re");
    if (!f) return 0;
    char line[512];
    u64 end = 0;
    while (!end && fgets(line, sizeof line, f)) {
        unsigned long long a, b;
        if (sscanf(line, "%llx-%llx r", &a, &b) == 2 && sp >= a && sp < b) end = b;
    }
    fclose(f);
    return end;
}

/* La señal copia los registros del hilo que la recibe. El que pide y el que copia se ponen de
 * acuerdo con `request`: una petición abandonada no la puede contestar nadie más tarde. Se pide a
 * todos los hilos a la vez: de uno en uno, el segundo se miraría justo cuando el primero acaba su
 * llamada al sistema, que es lo que suele despertarlo, y saldría trabajando más de lo que trabaja. */
#define N_SHOTS 32
typedef struct {
    _Atomic u64 request; /* turno * 4 + (1 pedida, 2 copiando, 3 hecha) */
    _Atomic u64 tid, end, python;
    u64 wanted, ns;
    u32 thread;
    int asleep, pending;
    int idle; /* esperaba al preguntarle */
    snap_t snap;
} shot_t;
static shot_t shots[N_SHOTS];
static u32 n_shots;
static u64 turn;
static int signal_number;

static void registers_of(void *context, snap_t *s) {
    ucontext_t *u = context;
#if defined(__aarch64__)
    s->pc = u->uc_mcontext.pc, s->sp = u->uc_mcontext.sp;
    s->fp = u->uc_mcontext.regs[29], s->lr = u->uc_mcontext.regs[30];
#else
    s->pc = (u64)u->uc_mcontext.gregs[REG_RIP], s->sp = (u64)u->uc_mcontext.gregs[REG_RSP];
    s->fp = (u64)u->uc_mcontext.gregs[REG_RBP], s->lr = 0;
#endif
}

/* La señal despierta a un hilo dormido: vuelve a la instrucción que lo durmió, o con EINTR. Corría
 * al mirarlo y se durmió antes de que le llegara. */
static int was_asleep(void *context) {
    ucontext_t *u = context;
#if defined(__aarch64__)
    u64 pc = u->uc_mcontext.pc;
    const u32 *p = (const u32 *)(uintptr_t)pc;
    if (*p == 0xd4000001u) return 1;
    return (pc & 4095) >= 4 && p[-1] == 0xd4000001u && (long)u->uc_mcontext.regs[0] == -EINTR;
#else
    u64 pc = (u64)u->uc_mcontext.gregs[REG_RIP];
    const u8 *p = (const u8 *)(uintptr_t)pc;
    if ((pc & 4095) < 4095 && p[0] == 0x0f && p[1] == 0x05) return 1;
    return (pc & 4095) >= 2 && p[-2] == 0x0f && p[-1] == 0x05 && u->uc_mcontext.gregs[REG_RAX] == -EINTR;
#endif
}

/* Qué llamada era. Si vuelve con EINTR, en x86-64 ya no se sabe cuál, pero sí su primer argumento. */
static void call_of(void *context, snap_t *s) {
    ucontext_t *u = context;
#if defined(__aarch64__)
    s->call = u->uc_mcontext.regs[8] < 1000 ? (u32)u->uc_mcontext.regs[8] + 1 : 0;
    s->argument = u->uc_mcontext.regs[0];
#else
    s->call = (u64)u->uc_mcontext.gregs[REG_RAX] < 1000 ? (u32)u->uc_mcontext.gregs[REG_RAX] + 1 : 0;
    s->argument = (u64)u->uc_mcontext.gregs[REG_RDI];
#endif
}

static void on_sample(int sig, siginfo_t *info, void *context) {
    (void)sig;
    (void)info;
    int saved = errno;
    u64 me = current_tid();
    for (u32 k = 0; k < N_SHOTS; ++k) {
        shot_t *s = &shots[k];
        u64 r = atomic_load(&s->request);
        if ((r & 3) != 1 || atomic_load(&s->tid) != me || !atomic_compare_exchange_strong(&s->request, &r, r + 1)) continue;
        u64 a = now_abs(), end = atomic_load(&s->end);
        registers_of(context, &s->snap);
        if (s->snap.sp >= end) end = 0;
        chain(&s->snap, end);
        copy_stack(&s->snap, end);
        python_chain(&s->snap, atomic_load(&s->python), me);
        s->asleep = was_asleep(context);
        s->snap.call = 0, s->snap.argument = 0;
        if (s->asleep) call_of(context, &s->snap);
        s->ns = now_abs() - a;
        atomic_store(&s->request, r + 2);
        break;
    }
    errno = saved;
}

static int shoot(u32 t, int idle) {
    shot_t *s = &shots[n_shots];
    s->idle = idle;
    s->thread = t, s->wanted = ++turn * 4 + 1, s->pending = 1;
    atomic_store(&s->tid, L[t].id);
    atomic_store(&s->end, L[t].stack_end);
    atomic_store(&s->python, L[t].python);
    atomic_store(&s->request, s->wanted);
    ++n_stops;
    if (syscall(SYS_tgkill, owner, (pid_t)L[t].id, signal_number)) {
        atomic_store(&s->request, 0);
        return 0;
    }
    ++n_shots;
    return 1;
}

static ssize_t task_file(u32 t, const char *name, char *b, size_t n) {
    char path[64];
    snprintf(path, sizeof path, "/proc/self/task/%llu/%s", (unsigned long long)L[t].id, name);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    ssize_t k = read(fd, b, n - 1);
    close(fd);
    b[k > 0 ? k : 0] = 0;
    return k;
}

/* Un hilo que no ha contestado: 0 si la señal ya le llegó, 1 si aún no le ha tocado núcleo para
 * atenderla, 2 si tiene las señales bloqueadas. */
static int unanswered(u32 t) {
    char b[4096];
    if (task_file(t, "status", b, sizeof b) <= 0) return 0;
    u64 bit = 1ull << (signal_number - 1);
    char *pending = strstr(b, "SigPnd:"), *blocked = strstr(b, "SigBlk:");
    if (!pending || !(strtoull(pending + 7, 0, 16) & bit)) return 0;
    return blocked && (strtoull(blocked + 7, 0, 16) & bit) ? 2 : 1;
}

/* Lo que ha corrido y lo que ha esperado núcleo desde la última vez, en nanosegundos. */
static int schedstat(u32 t, u64 *ran, u64 *ready) {
    local_t *l = &L[t];
    char b[96];
    ssize_t n = l->fd_sched >= 0 ? pread(l->fd_sched, b, sizeof b - 1, 0) : 0;
    if (n <= 0) return 0;
    b[n] = 0;
    char *p = b;
    u64 now_ran = strtoull(p, &p, 10), now_ready = strtoull(p, &p, 10);
    *ran = now_ran - l->ran, *ready = now_ready - l->ready;
    l->ran = now_ran, l->ready = now_ready;
    F->threads[t].cpu_ns = own_cpu(t, now_ran);
    return 1;
}

/* Uno que corría al mirar. `s` es lo que contestó, si contestó. */
static void running(u32 t, u64 to, const shot_t *s, int why) {
    local_t *l = &L[t];
    u64 from = l->from, ran = 0, ready = 0;
    int known = schedstat(t, &ran, &ready);
    if (s && s->snap.sp && (s->snap.sp >= l->stack_end || l->stack_end - s->snap.sp > (1ull << 30))) l->stack_end = region_end(s->snap.sp);
    if (s && s->asleep) {
        l->awake = 0;
        record(t, store(&s->snap), 2, from, to);
        return;
    }
    u8 state = !known ? 1 : ran_or_ready(l, to - from, ran, l->mute || ready > (to - from) / 10, !l->mute);
    /* Sin contestar, sigue donde estaba, o sin poder saberse si no deja que le llegue la señal. */
    record(t, s ? store(&s->snap) : why == 2 ? UINT32_MAX : F->threads[t].stack, state, from, to);
}

static void waiting(u32 t, u64 to) {
    local_t *l = &L[t];
    u64 pc = l->last_pc, sp = l->last_sp, from = l->from, ran, ready;
    if (!pc || (F->threads[t].state == 2 && !l->moved && F->threads[t].stack != UINT32_MAX)) {
        record(t, F->threads[t].stack, 2, from, to);
        return;
    }
    static snap_t snap;
    l->awake = 0;
    snap = (snap_t){.pc = pc, .sp = sp, .call = l->call, .argument = l->argument};
    if (sp >= l->stack_end || l->stack_end - sp > (1ull << 30)) l->stack_end = region_end(sp);
    /* Está fuera de su código: su pila se lee sin molestarlo, y si desaparece no pasa nada. */
    u64 words = l->stack_end > sp && !(sp & 7) ? (l->stack_end - sp) / 8 : 0;
    if (words > sizeof snap.stack / 8) words = sizeof snap.stack / 8;
    if (words && read_own(sp, snap.stack, words * 8)) snap.words = (u32)words;
    python_chain(&snap, l->python, l->id);
    (void)schedstat(t, &ran, &ready);
    record(t, store(&snap), 2, from, to);
}

/* Uno que esperaba, donde no hay `/proc/…/syscall` (gVisor, que es lo que usan algunas nubes): ha dicho él mismo dónde está. */
static void told(u32 t, u64 to, const shot_t *s) {
    local_t *l = &L[t];
    u64 ran, ready;
    l->awake = 0;
    l->asked = to;
    if (s->snap.sp && (s->snap.sp >= l->stack_end || l->stack_end - s->snap.sp > (1ull << 30))) l->stack_end = region_end(s->snap.sp);
    (void)schedstat(t, &ran, &ready);
    record(t, store(&s->snap), 2, l->from, to);
}

/* Si toca preguntarle. La señal corta algunas esperas antes de tiempo, así que se pregunta al empezar a esperar y luego poco: los programas
 * vuelven a esperar, pero que no sea su trabajo. */
static int ask(u32 t, u64 to) {
    return L[t].fd_syscall < 0 && (F->threads[t].state != 2 || !L[t].asked || to - L[t].asked > 50000000);
}

/* 1 si corre, 2 si espera, 0 si ya no está. */
static int look(u32 t) {
    local_t *l = &L[t];
    char b[256];
    ssize_t n = l->fd_syscall >= 0 ? pread(l->fd_syscall, b, sizeof b - 1, 0) : -1;
    if (n <= 0) {
        char s = thread_stat(t);
        l->moved = 0;
        return !s ? 0 : s == 'R' ? 1 : 2;
    }
    b[n] = 0;
    if (!strncmp(b, "running", 7)) return 1;
    char *rest;
    const u64 call = strtoull(b, &rest, 10);
    l->call = call < 1000 ? (u32)call + 1 : 0;
    l->argument = strtoull(rest, 0, 16);
    /* Espera: las dos últimas columnas son la pila y la instrucción. */
    char *last = strrchr(b, ' ');
    u64 pc = last ? strtoull(last + 1, 0, 16) : 0, sp = 0;
    if (last) {
        *last = 0;
        char *before = strrchr(b, ' ');
        sp = before ? strtoull(before + 1, 0, 16) : 0;
    }
    l->moved = pc != l->last_pc || sp != l->last_sp;
    l->last_pc = pc, l->last_sp = sp;
    return 2;
}

/* Recoge lo que contestan, con un plazo para todos: al que no le toque núcleo no se le espera. */
static void collect(u64 to) {
    for (int i = 0, left = 1; left; ++i) {
        left = 0;
        for (u32 k = 0; k < n_shots; ++k) {
            shot_t *s = &shots[k];
            if (!s->pending) continue;
            u64 now = atomic_load(&s->request);
            u32 t = s->thread;
            if (now == s->wanted + 2) {
                s->pending = 0, L[t].mute = 0;
                /* Lo que tarda en tocarle núcleo no es por mirarlo. Entrar y salir de la señal, sí. */
                F->h.stopped_ns += s->ns + 5000;
                if (s->idle) told(t, to, s);
                else running(t, to, s, 0);
            } else if (i > 16 && now == s->wanted && atomic_compare_exchange_strong(&s->request, &now, 0)) {
                s->pending = 0, L[t].mute = 1;
                if (s->idle) L[t].asked = to, waiting(t, to);
                else running(t, to, 0, unanswered(t));
            } else left = 1;
        }
        if (left && i < 8) sched_yield();
        else if (left) nanosleep(&(struct timespec){0, 25000}, 0);
    }
    n_shots = 0;
}

static void sample_all(u64 to) {
    u32 n = F->h.n_threads;
    for (u32 t = 0; t < n; ++t) {
        local_t *l = &L[t];
        if (!l->todo) continue;
        l->todo = look(t);
        int idle = l->todo == 2 && ask(t, to);
        if (l->todo != 1 && !idle) continue;
        l->last_pc = l->last_sp = 0;
        /* Con una señal todavía sin atender no se manda otra: se acumularían. */
        int why = l->mute ? unanswered(t) : 0;
        if (idle && why) continue;
        if (!why && shoot(t, idle)) {
            if (idle) l->todo = 0;
            if (n_shots == N_SHOTS) collect(to);
            continue;
        }
        if (idle) continue;
        l->mute = 1;
        running(t, to, 0, why);
    }
    for (u32 t = 0; t < n; ++t)
        if (L[t].todo == 2) waiting(t, to);
    collect(to);
}

static void last_look(u32 t) {
    u64 ran, ready;
    (void)schedstat(t, &ran, &ready);
}

static void thread_counters(u32 t) { (void)thread_stat(t); }

static void process_counters(tick_t *k) {
    struct timespec c;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c);
    u64 total = (u64)c.tv_sec * 1000000000ull + (u64)c.tv_nsec;
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    k->system_ns = (u64)r.ru_stime.tv_sec * 1000000000ull + (u64)r.ru_stime.tv_usec * 1000ull;
    k->user_ns = total > k->system_ns ? total - k->system_ns : 0;
    for (int i = 0; i < 2; ++i) {
        u64 v = 0;
        if (perf_fd[i] >= 0 && read(perf_fd[i], &v, 8) == 8) *(i ? &k->instructions[0] : &k->cycles[0]) = v, F->h.counters |= 1;
    }
    char b[1024];
    int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    ssize_t n = fd >= 0 ? read(fd, b, sizeof b - 1) : 0;
    if (fd >= 0) close(fd);
    if (n > 0) {
        b[n] = 0;
        char *p = strchr(b, ' ');
        if (p) k->resident = strtoull(p, 0, 10) * (u64)sysconf(_SC_PAGESIZE);
    }
    fd = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    n = fd >= 0 ? read(fd, b, sizeof b - 1) : 0;
    if (fd >= 0) close(fd);
    if (n > 0) {
        b[n] = 0;
        char *p = strstr(b, "read_bytes: "), *q = strstr(b, "write_bytes: ");
        if (p) k->disk_read = strtoull(p + 12, 0, 10);
        if (q) k->disk_written = strtoull(q + 13, 0, 10);
    }
    fd = open("/proc/self/schedstat", O_RDONLY | O_CLOEXEC);
    n = fd >= 0 ? read(fd, b, sizeof b - 1) : 0;
    if (fd >= 0) close(fd);
    if (n > 0) {
        b[n] = 0;
        char *p = strchr(b, ' ');
        if (p) k->runnable_ns = strtoull(p, 0, 10); /* solo el hilo principal */
    }
}

static void platform_start(void) {
    signal_number = SIGRTMAX - 5;
    own_memory = open("/proc/self/mem", O_RDONLY | O_CLOEXEC);
    struct sigaction s = {.sa_sigaction = on_sample, .sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK};
    sigemptyset(&s.sa_mask);
    sigaction(signal_number, &s, 0);
    for (int i = 0; i < 2; ++i) {
        /* Lo heredan los hilos que se creen después. Sin permiso, se queda sin contadores. */
        struct perf_event_attr a = {.type = PERF_TYPE_HARDWARE, .size = sizeof a, .inherit = 1, .exclude_kernel = 1, .exclude_hv = 1};
        a.config = i ? PERF_COUNT_HW_INSTRUCTIONS : PERF_COUNT_HW_CPU_CYCLES;
        perf_fd[i] = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 1ul << 3 /* CLOEXEC */);
    }
}
static void nap(u64 ns) {
    nanosleep(&(struct timespec){(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)}, 0);
}
#endif

/* ---- Fallos ---- */

static const int fatal[] = {SIGTRAP, SIGILL, SIGSEGV, SIGBUS, SIGFPE, SIGABRT};
static char obs_dir[1024];
typedef struct {
    u32 sig;
    int si_code;
    u64 fallo, pc, sp, lr, fp, flags; /* `si_addr` es una macro en glibc */
    u64 gpr[16];
    int n_gpr;
    const char *arch;
} crash_regs_t;
static crash_regs_t crash_regs;

static void on_crash(int sig, siginfo_t *info, void *context) {
    int expected = 0;
    signal(sig, SIG_DFL);
    if (getpid() == owner && atomic_compare_exchange_strong(&crash_ready, &expected, 1)) {
        snap_t *s = &crash_snap;
        memset(&crash_regs, 0, sizeof crash_regs);
        crash_regs.sig = (u32)sig;
        crash_regs.si_code = info ? info->si_code : 0;
        crash_regs.fallo = info ? (u64)(uintptr_t)info->si_addr : 0;
#if defined(__APPLE__)
        ucontext_t *u = context;
#if defined(__aarch64__)
        s->pc = ADDRESS(arm_thread_state64_get_pc(u->uc_mcontext->__ss));
        s->lr = ADDRESS(arm_thread_state64_get_lr(u->uc_mcontext->__ss));
        s->sp = ADDRESS(arm_thread_state64_get_sp(u->uc_mcontext->__ss));
        s->fp = ADDRESS(arm_thread_state64_get_fp(u->uc_mcontext->__ss));
        crash_regs.arch = "arm64";
        crash_regs.flags = (u64)u->uc_mcontext->__ss.__cpsr;
        crash_regs.n_gpr = 16;
        for (int k = 0; k < 16; ++k) crash_regs.gpr[k] = u->uc_mcontext->__ss.__x[k];
#else
        s->pc = u->uc_mcontext->__ss.__rip, s->sp = u->uc_mcontext->__ss.__rsp;
        s->fp = u->uc_mcontext->__ss.__rbp;
        crash_regs.arch = "x86_64";
        crash_regs.flags = u->uc_mcontext->__ss.__rflags;
        crash_regs.n_gpr = 10;
        crash_regs.gpr[0] = u->uc_mcontext->__ss.__rax;
        crash_regs.gpr[1] = u->uc_mcontext->__ss.__rbx;
        crash_regs.gpr[2] = u->uc_mcontext->__ss.__rcx;
        crash_regs.gpr[3] = u->uc_mcontext->__ss.__rdx;
        crash_regs.gpr[4] = u->uc_mcontext->__ss.__rsi;
        crash_regs.gpr[5] = u->uc_mcontext->__ss.__rdi;
        crash_regs.gpr[6] = u->uc_mcontext->__ss.__r8;
        crash_regs.gpr[7] = u->uc_mcontext->__ss.__r9;
        crash_regs.gpr[8] = u->uc_mcontext->__ss.__r10;
        crash_regs.gpr[9] = u->uc_mcontext->__ss.__r11;
#endif
#else
        registers_of(context, s);
        ucontext_t *u = context;
#if defined(__aarch64__)
        crash_regs.arch = "arm64";
        crash_regs.flags = (u64)u->uc_mcontext.pstate;
        crash_regs.n_gpr = 16;
        for (int k = 0; k < 16; ++k) crash_regs.gpr[k] = (u64)u->uc_mcontext.regs[k];
#elif defined(__x86_64__)
        crash_regs.arch = "x86_64";
        crash_regs.flags = (u64)u->uc_mcontext.gregs[REG_EFL];
        crash_regs.n_gpr = 10;
        crash_regs.gpr[0] = (u64)u->uc_mcontext.gregs[REG_RAX];
        crash_regs.gpr[1] = (u64)u->uc_mcontext.gregs[REG_RBX];
        crash_regs.gpr[2] = (u64)u->uc_mcontext.gregs[REG_RCX];
        crash_regs.gpr[3] = (u64)u->uc_mcontext.gregs[REG_RDX];
        crash_regs.gpr[4] = (u64)u->uc_mcontext.gregs[REG_RSI];
        crash_regs.gpr[5] = (u64)u->uc_mcontext.gregs[REG_RDI];
        crash_regs.gpr[6] = (u64)u->uc_mcontext.gregs[REG_R8];
        crash_regs.gpr[7] = (u64)u->uc_mcontext.gregs[REG_R9];
        crash_regs.gpr[8] = (u64)u->uc_mcontext.gregs[REG_R10];
        crash_regs.gpr[9] = (u64)u->uc_mcontext.gregs[REG_R11];
#endif
#endif
        crash_regs.pc = s->pc;
        crash_regs.sp = s->sp;
        crash_regs.lr = s->lr;
        crash_regs.fp = s->fp;
        u64 id = current_tid(), end = 0, python = 0;
        for (u32 i = 0; i < F->h.n_threads; ++i)
            if (F->threads[i].alive && L[i].id == id) end = L[i].stack_end, python = L[i].python;
        if (s->sp < end) chain(s, end), copy_stack(s, end);
        python_chain(s, python, id);
        F->h.signal = (u32)sig;
        F->h.crash_address = (u64)(uintptr_t)info->si_addr;
        atomic_store(&crash_tid, id);
        atomic_store(&crash_ready, 2);
        /* Lo guarda el hilo observador. */
        for (int i = 0; i < 400 && atomic_load(&crash_ready) == 2; ++i) nanosleep(&(struct timespec){0, 500000}, 0);
    }
    /* Al volver, la misma instrucción falla otra vez y el programa muere como sin observador. */
    if (info->si_code <= 0 || sig == SIGABRT) raise(sig);
}

static void crash_store(void) {
    if (atomic_load(&crash_ready) != 2) return;
    images_update();
    F->h.crash_thread = thread_slot(atomic_load(&crash_tid));
    F->h.crash_stack = store(&crash_snap);
    F->h.state = 3;
    F->h.now_ns = now_rel();
    if (obs_dir[0]) {
        char cpath[1100];
        int n = snprintf(cpath, sizeof cpath, "%s/%d.crash", obs_dir, (int)owner);
        if (n > 0 && (size_t)n < sizeof cpath) {
            int fd = open(cpath, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            if (fd >= 0) {
                dprintf(fd, "arch=%s\nsig=%u\nsi_code=%d\nsi_addr=%llx\npc=%llx\nsp=%llx\nlr=%llx\nfp=%llx\nflags=%llx\n",
                        crash_regs.arch ? crash_regs.arch : "desconocida",
                        crash_regs.sig, crash_regs.si_code,
                        (unsigned long long)crash_regs.fallo, (unsigned long long)crash_regs.pc,
                        (unsigned long long)crash_regs.sp, (unsigned long long)crash_regs.lr,
                        (unsigned long long)crash_regs.fp, (unsigned long long)crash_regs.flags);
                static const char *const x86_names[10] = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"};
                for (int k = 0; k < crash_regs.n_gpr; ++k) {
                    if (crash_regs.arch && strcmp(crash_regs.arch, "x86_64") == 0 && k < 10)
                        dprintf(fd, "reg=%s:%llx\n", x86_names[k], (unsigned long long)crash_regs.gpr[k]);
                    else
                        dprintf(fd, "reg=x%d:%llx\n", k, (unsigned long long)crash_regs.gpr[k]);
                }
                close(fd);
            }
        }
    }
    atomic_store(&crash_ready, 3);
}

/* ---- El hilo observador ---- */

/* Cuántos hilos hay, sin listarlos: se pregunta en cada vuelta para ver enseguida a los nuevos. */
static u32 thread_count(void) {
#if defined(__APPLE__)
    struct proc_taskinfo i;
    return proc_pidinfo(owner, PROC_PIDTASKINFO, 0, &i, sizeof i) == (int)sizeof i ? (u32)i.pti_threadnum : 0;
#else
    struct stat st;
    return stat("/proc/self/task", &st) ? 0 : (u32)st.st_nlink;
#endif
}

static void tick(void) {
    for (u32 i = 0; i < F->h.n_threads; ++i)
        if (F->threads[i].alive) thread_counters(i);
    u64 at = F->h.tick_head;
    tick_t *k = &F->ticks[at % N_TICKS];
    memset(k, 0, sizeof *k);
    process_counters(k);
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    k->minor_faults = (u64)r.ru_minflt, k->major_faults = (u64)r.ru_majflt;
    k->voluntary = (u64)r.ru_nvcsw, k->involuntary = (u64)r.ru_nivcsw;
    k->t_ns = now_rel();
    atomic_thread_fence(memory_order_release);
    F->h.tick_head = at + 1;
}

/* Quién mira, para que `osir_mem_obs.c` no cuente lo que reserva al leer /proc. */
__attribute__((visibility("default"))) _Atomic(pthread_t) osir_observa_hilo;

static void *observe(void *unused) {
    osir_observa_hilo = pthread_self();
    (void)unused;
#if defined(__APPLE__)
    pthread_setname_np("osirc observe");
    /* Con el equipo cargado también tiene que mirar a tiempo. Lo que gasta ya está limitado. */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    pthread_setname_np(pthread_self(), "osirc observe");
#endif
    u64 last = now_rel(), next_threads = 0, next_tick = 0, tick_cpu = agent_cpu(), tick_stopped = 0, tick_stops = 0, tick_at = last, turns = 0;
    u32 random = 2463534242u, threads = 0;
    F->h.period_ns = base_period;
    while (!atomic_load(&stopping)) {
        u64 t = now_rel();
        crash_store();
        u32 count = thread_count();
        if (t >= next_threads) {
            images_update();
            python_find();
            next_threads = t + 10 * F->h.period_ns;
            threads = 0;
        }
        /* Un hilo de Python tarda un poco en apuntarse en su lista: se vuelve a mirar en las vueltas siguientes. */
        static u32 again;
        if (count != threads || !count) threads_update(), again = 4;
        if (again) --again, python_threads();
        threads = count;
        for (u32 i = 0; i < F->h.n_threads; ++i) {
            /* Uno recién visto puede haber empezado después de `t`. */
            L[i].from = last > F->threads[i].last_ns ? last : F->threads[i].last_ns;
            L[i].todo = F->threads[i].alive && L[i].from < t;
        }
        sample_all(t);
        last = t;
        if (t >= next_tick) {
            tick();
            next_tick = t + 100000000;
            u64 cpu = agent_cpu();
            F->h.agent_cpu_ns = cpu;
            /* Mirar no puede costar más que un 1 % de un núcleo, ni tener parados los hilos más de
             * un 1 % del suyo: si se pasa, se mira menos. */
            if (t - tick_at > 50000000) {
                u64 share = (cpu - tick_cpu) * 1000 / (t - tick_at);
                /* De media, cuántos hilos se paran en cada vuelta. */
                u64 each = turns && n_stops - tick_stops > turns ? (n_stops - tick_stops) / turns : 1;
                u64 stopped_share = (F->h.stopped_ns - tick_stopped) * 1000 / (t - tick_at) / each;
                if (stopped_share > share) share = stopped_share;
                if (share > 10 && F->h.period_ns < 20000000) F->h.period_ns += F->h.period_ns / (share > 20 ? 1 : 4);
                else if (share < 7 && F->h.period_ns > base_period) F->h.period_ns -= F->h.period_ns / 8;
                if (F->h.period_ns < base_period) F->h.period_ns = base_period;
                tick_cpu = cpu, tick_stopped = F->h.stopped_ns, tick_stops = n_stops, tick_at = t, turns = 0;
            }
        }
        F->h.now_ns = t;
        ++turns;
        /* Con un poco de azar: si no, un bucle del mismo periodo saldría siempre en el mismo sitio. */
        random ^= random << 13, random ^= random >> 17, random ^= random << 5;
        nap(F->h.period_ns * 3 / 4 + (u64)random % (F->h.period_ns / 2));
    }
    crash_store();
    for (u32 i = 0; i < F->h.n_threads; ++i)
        if (F->threads[i].alive) last_look(i);
    atomic_store(&stopped, 1);
    return 0;
}

static void in_child(void) { atomic_store(&stopping, 1); }

__attribute__((constructor)) static void begin(void) {
    const char *dir = getenv("OSIR_OBSERVA");
    if (!dir || !*dir) return;
    snprintf(obs_dir, sizeof obs_dir, "%s", dir);
    const char *us = getenv("OSIR_OBSERVA_PERIODO");
    if (us && atoll(us) >= 100) base_period = (u64)atoll(us) * 1000;
    owner = getpid();
    struct timespec spent;
    if (!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &spent)) main_spent = (u64)spent.tv_sec * 1000000000ull + (u64)spent.tv_nsec;
    main_id = current_tid();
    char path[1024];
    snprintf(path, sizeof path, "%s/%d.obs", dir, (int)owner);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(file_t))) {
        close(fd);
        return;
    }
    file_t *f = mmap(0, sizeof(file_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (f == MAP_FAILED) return;
    F = f;
    start_abs = now_abs();
    struct timespec w;
    clock_gettime(CLOCK_REALTIME, &w);
    F->h.wall_ns = (u64)w.tv_sec * 1000000000ull + (u64)w.tv_nsec;
    F->h.pid = (u32)owner;
    F->h.version = 1;
    F->h.n_text = 1; /* el 0 es «sin nombre» */
    F->h.state = 1;
    F->h.crash_stack = UINT32_MAX;
    platform_start();
    pthread_atfork(0, 0, in_child);
    struct sigaction s = {.sa_sigaction = on_crash, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    sigemptyset(&s.sa_mask);
    for (u32 i = 0; i < sizeof fatal / sizeof *fatal; ++i) sigaction(fatal[i], &s, 0);
    /* Las señales del programa no las atiende este hilo. */
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    int e = pthread_create(&agent, 0, observe, 0);
    pthread_sigmask(SIG_SETMASK, &old, 0);
    if (e) F->h.state = 0;
    atomic_thread_fence(memory_order_release);
    memcpy(F->h.magic, "OSIROBS1", 8);
}

__attribute__((destructor)) static void end(void) {
    if (!F || getpid() != owner || atomic_exchange(&stopping, 1)) return;
    for (int i = 0; i < 100 && !atomic_load(&stopped); ++i) nanosleep(&(struct timespec){0, 500000}, 0);
    if (atomic_load(&stopped)) tick();
    F->h.now_ns = now_rel();
    if (F->h.state == 1) F->h.state = 2;
}
