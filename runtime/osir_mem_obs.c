/* Reservas de memoria por sitio, para `osirc observe --memory`: se precarga junto al observador y solo si se pide.
 *
 * La cuenta vive en un fichero proyectado, `$OSIR_OBSERVA/<pid>.mem`: vale mientras el programa corre y aunque acabe sin pasar por el
 * final (`_exit`, una señal). Solo cuenta lo que pide el programa después de cargarse esto; lo que se libera sin haberlo visto reservar
 * va aparte. Dentro no se llama a `malloc` ni a `stdio`.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <dlfcn.h>
#if !defined(__APPLE__)
#include <malloc.h>
#endif

#define SITIOS 4096u

/* Lo lee `leer_memoria_dinamica` (crates/osirc/src/observa/sesion.rs): si cambia, cambia también la versión. */
typedef struct {
    uint64_t pc, reservas, liberadas, total, vivos, pico;
} sitio_t;
typedef struct {
    char version[8];
    uint64_t reservas, liberadas, total, vivos, pico, ajenas, sin_apuntar;
    sitio_t sitios[SITIOS];
} cuenta_t;

/* Los punteros vivos. `p`: 0 si nunca se ha usado, 1 si se quitó. */
typedef struct {
    uintptr_t p;
    uint64_t n;
    uint32_t sitio;
} vivo_t;

static cuenta_t *cuenta;
static vivo_t *vivos;
static size_t hueco, ocupados;
static atomic_flag cerrojo = ATOMIC_FLAG_INIT;
static _Thread_local int dentro;
/* El hilo del observador, que está en otra biblioteca. */
static _Atomic(pthread_t) *quien_mira;

static void entra(void) { while (atomic_flag_test_and_set_explicit(&cerrojo, memory_order_acquire)) {} }
static void sale(void) { atomic_flag_clear_explicit(&cerrojo, memory_order_release); }

static size_t mezcla(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (size_t)(z ^ (z >> 31));
}

static void coloca(vivo_t *t, size_t n, vivo_t v) {
    size_t i = mezcla(v.p) & (n - 1);
    while (t[i].p > 1) i = (i + 1) & (n - 1);
    t[i] = v;
}

/* Se dobla al pasar de la mitad, contando los quitados, que al rehacerla desaparecen. */
static int cabe(void) {
    if (vivos && ocupados * 2 < hueco) return 1;
    size_t buenos = 0;
    for (size_t i = 0; i < hueco; ++i) buenos += vivos[i].p > 1;
    size_t n = hueco ? hueco : 65536;
    while (buenos * 4 >= n) n *= 2;
    vivo_t *t = mmap(NULL, n * sizeof *t, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (t == MAP_FAILED) return vivos && ocupados + 1 < hueco;
    for (size_t i = 0; i < hueco; ++i) if (vivos[i].p > 1) coloca(t, n, vivos[i]);
    if (vivos) munmap(vivos, hueco * sizeof *vivos);
    vivos = t;
    hueco = n;
    ocupados = buenos;
    return 1;
}

/* El último sitio reúne los que no caben. */
static uint32_t sitio_de(uint64_t pc) {
    size_t i = mezcla(pc) % (SITIOS - 1);
    for (uint32_t k = 0; k < SITIOS - 1; ++k, i = (i + 1) % (SITIOS - 1)) {
        if (cuenta->sitios[i].pc == pc) return (uint32_t)i;
        if (!cuenta->sitios[i].pc) {
            cuenta->sitios[i].pc = pc;
            return (uint32_t)i;
        }
    }
    return SITIOS - 1;
}

static int mira(void) {
    return quien_mira && *quien_mira && pthread_equal(*quien_mira, pthread_self());
}

static void apunta(void *p, size_t n, const void *pc) {
    if (!p || !cuenta || mira()) return;
    entra();
    sitio_t *s = &cuenta->sitios[sitio_de((uintptr_t)pc)];
    cuenta->reservas++, s->reservas++;
    cuenta->total += n, s->total += n;
    if (cabe()) {
        coloca(vivos, hueco, (vivo_t){(uintptr_t)p, n, (uint32_t)(s - cuenta->sitios)});
        ocupados++;
        cuenta->vivos += n, s->vivos += n;
        if (cuenta->vivos > cuenta->pico) cuenta->pico = cuenta->vivos;
        if (s->vivos > s->pico) s->pico = s->vivos;
    } else {
        cuenta->sin_apuntar++;
    }
    sale();
}

/* Se quita antes de liberar: en cuanto se libera, otro hilo puede recibir la misma dirección. */
static vivo_t quita(void *p) {
    vivo_t v = {0, 0, 0};
    if (!p || !cuenta || mira()) return v;
    entra();
    size_t i = mezcla((uintptr_t)p) & (hueco - 1);
    if (vivos) while (vivos[i].p && vivos[i].p != (uintptr_t)p) i = (i + 1) & (hueco - 1);
    if (vivos && vivos[i].p) {
        v = vivos[i];
        vivos[i].p = 1;
        sitio_t *s = &cuenta->sitios[v.sitio];
        cuenta->liberadas++, s->liberadas++;
        cuenta->vivos -= v.n, s->vivos -= v.n;
    } else {
        cuenta->ajenas++;
    }
    sale();
    return v;
}

/* `realloc` no ha podido: lo de antes sigue vivo. */
static void devuelve(vivo_t v) {
    if (!v.p) return;
    entra();
    sitio_t *s = &cuenta->sitios[v.sitio];
    if (cabe()) coloca(vivos, hueco, v), ocupados++;
    cuenta->liberadas--, s->liberadas--;
    cuenta->vivos += v.n, s->vivos += v.n;
    sale();
}

#define QUIEN __builtin_extract_return_addr(__builtin_return_address(0))

#if defined(__APPLE__)
#define REAL(f) f
#define NUESTRA(f) static __attribute__((noinline)) f
#define NOMBRE(f) osir_##f
#define LISTO(f)
#else
#define REAL(f) real_##f
#define NUESTRA(f) f
#define NOMBRE(f) f
/* `dlsym` puede reservar: mientras busca, se le da de una reserva fija. */
static char inicio[65536];
static _Atomic size_t gastado;
static void *(*real_malloc)(size_t), *(*real_calloc)(size_t, size_t), *(*real_realloc)(void *, size_t), *(*real_aligned_alloc)(size_t, size_t);
static void *(*real_memalign)(size_t, size_t), *(*real_valloc)(size_t);
static int (*real_posix_memalign)(void **, size_t, size_t);
static void (*real_free)(void *);
static int buscando;
static void busca(void) {
    if (real_free || buscando) return;
    buscando = 1;
#define UNA(f) *(void **)&real_##f = dlsym(RTLD_NEXT, #f)
    UNA(malloc); UNA(calloc); UNA(realloc); UNA(aligned_alloc); UNA(memalign); UNA(valloc); UNA(posix_memalign); UNA(free);
    buscando = 0;
}
static void *fija(size_t n) {
    size_t o = atomic_fetch_add(&gastado, (n + 31) & ~(size_t)15) + 16;
    if (o + n > sizeof inicio) return NULL;
    memcpy(inicio + o - 16, &n, sizeof n);
    return inicio + o;
}
static int es_fija(const void *p) { return (const char *)p >= inicio && (const char *)p < inicio + sizeof inicio; }
#define LISTO(f) busca()
#endif

NUESTRA(void *NOMBRE(malloc)(size_t n)) {
    LISTO();
#if !defined(__APPLE__)
    if (!real_malloc) return fija(n);
#endif
    if (dentro) return REAL(malloc)(n);
    dentro = 1;
    void *p = REAL(malloc)(n);
    int e = errno;
    apunta(p, n, QUIEN);
    errno = e;
    dentro = 0;
    return p;
}
NUESTRA(void *NOMBRE(calloc)(size_t k, size_t n)) {
    LISTO();
#if !defined(__APPLE__)
    if (!real_calloc) return fija(k * n);
#endif
    if (dentro) return REAL(calloc)(k, n);
    dentro = 1;
    void *p = REAL(calloc)(k, n);
    int e = errno;
    apunta(p, k * n, QUIEN);
    errno = e;
    dentro = 0;
    return p;
}
NUESTRA(void *NOMBRE(realloc)(void *a, size_t n)) {
    LISTO();
#if !defined(__APPLE__)
    if (es_fija(a)) {
        void *p = malloc(n);
        size_t antes;
        memcpy(&antes, (char *)a - 16, sizeof antes);
        if (p) memcpy(p, a, antes < n ? antes : n);
        return p;
    }
    if (!real_realloc) return NULL;
#endif
    if (dentro) return REAL(realloc)(a, n);
    dentro = 1;
    vivo_t v = quita(a);
    void *p = REAL(realloc)(a, n);
    int e = errno;
    if (p) apunta(p, n, QUIEN);
    else if (n) devuelve(v);
    errno = e;
    dentro = 0;
    return p;
}
NUESTRA(void NOMBRE(free)(void *p)) {
    if (!p) return;
#if !defined(__APPLE__)
    if (es_fija(p)) return;
    busca();
    if (!real_free) return;
#endif
    if (!dentro) {
        dentro = 1;
        int e = errno;
        quita(p);
        errno = e;
        dentro = 0;
    }
    REAL(free)(p);
}
NUESTRA(int NOMBRE(posix_memalign)(void **p, size_t a, size_t n)) {
    LISTO();
    if (dentro) return REAL(posix_memalign)(p, a, n);
    dentro = 1;
    int r = REAL(posix_memalign)(p, a, n), e = errno;
    if (!r) apunta(*p, n, QUIEN);
    errno = e;
    dentro = 0;
    return r;
}
#define ALINEADA(f)                                    \
    NUESTRA(void *NOMBRE(f)(size_t a, size_t n)) {     \
        LISTO();                                       \
        if (dentro) return REAL(f)(a, n);              \
        dentro = 1;                                    \
        void *p = REAL(f)(a, n);                       \
        int e = errno;                                 \
        apunta(p, n, QUIEN);                           \
        errno = e;                                     \
        dentro = 0;                                    \
        return p;                                      \
    }
ALINEADA(aligned_alloc)
#if !defined(__APPLE__)
ALINEADA(memalign)
#endif
NUESTRA(void *NOMBRE(valloc)(size_t n)) {
    LISTO();
    if (dentro) return REAL(valloc)(n);
    dentro = 1;
    void *p = REAL(valloc)(n);
    int e = errno;
    apunta(p, n, QUIEN);
    errno = e;
    dentro = 0;
    return p;
}

#if defined(__APPLE__)
#define CAMBIA(f)                                                                                                    \
    __attribute__((used, section("__DATA,__interpose"))) static const struct { const void *por, *de; } cambia_##f = { \
        (const void *)(uintptr_t)&osir_##f, (const void *)(uintptr_t)&f};
CAMBIA(malloc) CAMBIA(calloc) CAMBIA(realloc) CAMBIA(free) CAMBIA(posix_memalign) CAMBIA(aligned_alloc) CAMBIA(valloc)
#endif

/* Un hijo sin `exec` no cuenta en el fichero del padre. */
static void en_el_hijo(void) {
    cuenta = NULL;
    atomic_flag_clear(&cerrojo);
}

__attribute__((constructor)) static void empieza(void) {
    dentro = 1;
    const char *d = getenv("OSIR_OBSERVA");
    char ruta[1024];
    if (d && *d && (size_t)snprintf(ruta, sizeof ruta, "%s/%d.mem", d, (int)getpid()) < sizeof ruta) {
        int f = open(ruta, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (f >= 0 && !ftruncate(f, sizeof(cuenta_t))) {
            cuenta_t *c = mmap(NULL, sizeof *c, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
            if (c != MAP_FAILED) {
                memcpy(c->version, "OSIRMEM2", 8);
                pthread_atfork(NULL, NULL, en_el_hijo);
                quien_mira = dlsym(RTLD_DEFAULT, "osir_observa_hilo");
                cuenta = c;
            }
        }
        if (f >= 0) close(f);
    }
    dentro = 0;
}
