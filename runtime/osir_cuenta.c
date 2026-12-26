/* Cuentas de `osirc observe --count` (spec/observe.md): cuántas veces pasa el programa por cada
 * línea elegida y con qué valores.
 *
 * Solo se enlaza en los programas compilados con --count. Escribe en $OSIR_OBSERVA/PID.CUAL.cuentas,
 * que está en memoria compartida: se puede leer con el programa en marcha, y lo contado hasta ahí
 * queda aunque se rompa. Cada hilo tiene su bloque, así que no se estorban.
 *
 * En un proceso puede haber varios: el programa y las bibliotecas que cuenten. Cada uno lleva su CUAL, que también está en su
 * `.counts`, y sus funciones no se ven desde fuera.
 *
 * El fichero: una página con CABECERA y, detrás, los bloques. Un bloque lleva las cuentas de paso
 * y luego los valores. Todo son números de 64 bits; lo lee crates/osirc/src/observa/cuentas.rs. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef OSIR_PASOS
#define OSIR_PASOS 1
#define OSIR_VALORES 1
#endif
#ifndef OSIR_CUAL
#define OSIR_CUAL 0
#endif
#define TEXTO2(x) #x
#define TEXTO(x) TEXTO2(x)
#ifndef OSIR_PARES
#define OSIR_PARES 0
#endif

#pragma GCC visibility push(hidden)

enum { PAGINA = 1 << 16, CUBOS = 131, FRECUENTES = 16, NEGATIVOS = 65, NO_ES_NUMERO = 129, INFINITO = 130, PAR_LADO = 32 };
enum clase { NATURAL = 1, SIGNO, REAL, BOOL, LARGO };

struct valor {
    uint64_t n, clase, menor, mayor;
    uint64_t suma[2]; /* entera de 128 bits o, en los reales, un double */
    uint64_t sitio, menos; /* de `frecuentes`: por dónde se busca al menos visto, y su cuenta */
    uint64_t cubo[CUBOS];
    double suma_cubo[CUBOS];
    struct { uint64_t valor[FRECUENTES], veces[FRECUENTES], error[FRECUENTES]; } frecuentes;
};

struct bloque {
    uint64_t paso[OSIR_PASOS];
    struct valor valor[OSIR_VALORES];
#if OSIR_PARES > 0
    uint64_t par[OSIR_PARES][PAR_LADO][PAR_LADO];
#endif
};

enum { TAMANO = (sizeof(struct bloque) + PAGINA - 1) / PAGINA * PAGINA };

struct cabecera {
    uint64_t marca, version, pasos, valores, bloque, bloques, perdidos, pares;
    char programa[4096]; /* el programa o la biblioteca: al lado está su `.counts` */
};

struct libre {
    struct bloque *b;
    struct libre *otro;
};

static pthread_mutex_t cerrojo = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t una_vez = PTHREAD_ONCE_INIT;
static pthread_key_t al_acabar;
static int fichero = -1;
static struct cabecera *cabecera;
static struct libre *libres;
static _Thread_local struct bloque *mio;

/* El bloque de un hilo que acaba lo sigue usando el siguiente que nazca. */
static void suelta(void *b) {
    struct libre *l = malloc(sizeof *l);
    mio = NULL;
    if (!l) return;
    l->b = b;
    pthread_mutex_lock(&cerrojo);
    l->otro = libres;
    libres = l;
    pthread_mutex_unlock(&cerrojo);
}

static void abre(void) {
    const char *dir = getenv("OSIR_OBSERVA");
    char ruta[4096];
    cabecera = NULL;
    fichero = -1;
    libres = NULL;
    if (!dir || (size_t)snprintf(ruta, sizeof ruta, "%s/%ld.%s.cuentas", dir, (long)getpid(), TEXTO(OSIR_CUAL)) >= sizeof ruta) return;
    fichero = open(ruta, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fichero < 0 || ftruncate(fichero, PAGINA)) return;
    void *p = mmap(NULL, PAGINA, PROT_READ | PROT_WRITE, MAP_SHARED, fichero, 0);
    if (p == MAP_FAILED) return;
    struct cabecera *c = p;
    c->version = OSIR_PARES > 0 ? 3 : 1;
    c->pasos = OSIR_PASOS;
    c->valores = OSIR_VALORES;
    c->bloque = TAMANO;
    c->pares = OSIR_PARES;
    Dl_info yo;
    char entera[PATH_MAX];
    if (dladdr((void *)(uintptr_t)abre, &yo) && yo.dli_fname && realpath(yo.dli_fname, entera)) snprintf(c->programa, sizeof c->programa, "%s", entera);
    __atomic_store_n(&c->marca, 0x736174 /* "tas" */, __ATOMIC_RELEASE);
    cabecera = c;
}

/* El hijo de un `fork` cuenta en su propio fichero. */
static void hijo(void) {
    pthread_mutex_t nuevo = PTHREAD_MUTEX_INITIALIZER;
    cerrojo = nuevo;
    mio = NULL;
    abre();
}

static void empieza(void) {
    pthread_key_create(&al_acabar, suelta);
    pthread_atfork(NULL, NULL, hijo);
    abre();
}

__attribute__((noinline, cold)) static struct bloque *pide(void) {
    pthread_once(&una_vez, empieza);
    struct bloque *b = NULL;
    pthread_mutex_lock(&cerrojo);
    if (libres) {
        struct libre *l = libres;
        b = l->b;
        libres = l->otro;
        free(l);
    } else if (cabecera) {
        off_t donde = PAGINA + (off_t)cabecera->bloques * TAMANO;
        if (!ftruncate(fichero, donde + TAMANO)) {
            void *p = mmap(NULL, TAMANO, PROT_READ | PROT_WRITE, MAP_SHARED, fichero, donde);
            if (p != MAP_FAILED) {
                b = p;
                __atomic_store_n(&cabecera->bloques, cabecera->bloques + 1, __ATOMIC_RELEASE);
            }
        }
        if (!b) cabecera->perdidos++;
    }
    pthread_mutex_unlock(&cerrojo);
    if (!b) {
        /* Sin sitio donde apuntar, el programa sigue igual. */
        void *p = mmap(NULL, TAMANO, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) abort();
        b = p;
    }
    pthread_setspecific(al_acabar, b);
    return mio = b;
}

static inline struct bloque *bloque(void) {
    struct bloque *b = mio;
    return __builtin_expect(b != NULL, 1) ? b : pide();
}

/* Quien mira lee mientras se escribe: que cada cuenta llegue a la memoria. */
static inline void suma_uno(uint64_t *n) {
    __atomic_store_n(n, *n + 1, __ATOMIC_RELAXED);
}

/* Los valores más repetidos con memoria fija (space-saving, Metwally y otros, 2005): si no hay
 * sitio, el nuevo ocupa el del menos visto y hereda su cuenta, que queda apuntada como error.
 *
 * Las cuentas solo suben, así que para encontrar al menos visto basta con seguir desde el último:
 * mirarlas todas cada vez era el 65 % de lo que costaba contar. */
static inline void frecuente(struct valor *s, uint64_t v) {
    uint64_t *valor = s->frecuentes.valor, *veces = s->frecuentes.veces;
    unsigned iguales = 0;
    for (int i = 0; i < FRECUENTES; i++) iguales |= (unsigned)(valor[i] == v) << i;
    /* Un sitio sin estrenar vale 0: solo cuenta como igual si ya se ha usado. */
    while (__builtin_expect(iguales != 0, 1)) {
        int i = __builtin_ctz(iguales);
        if (veces[i]) {
            suma_uno(&veces[i]);
            return;
        }
        iguales &= iguales - 1;
    }
    unsigned i = (unsigned)s->sitio;
    for (int vistos = 0; veces[i] > s->menos;) {
        i = (i + 1) % FRECUENTES;
        if (++vistos == FRECUENTES) {
            uint64_t m = veces[0];
            for (int k = 1; k < FRECUENTES; k++) m = veces[k] < m ? veces[k] : m;
            s->menos = m;
            vistos = 0;
        }
    }
    s->sitio = i;
    s->frecuentes.error[i] = veces[i];
    valor[i] = v;
    suma_uno(&veces[i]);
}

static inline int bits(uint64_t v) {
    return v ? 64 - __builtin_clzll(v) : 0;
}

static inline void entero(uint64_t id, uint64_t v, enum clase clase) {
    struct valor *s = &bloque()->valor[id];
    int negativo = clase == SIGNO && (int64_t)v < 0;
    if (!s->n) {
        s->clase = clase;
        s->menor = s->mayor = v;
    } else if (clase == SIGNO) {
        if ((int64_t)v < (int64_t)s->menor) s->menor = v;
        if ((int64_t)v > (int64_t)s->mayor) s->mayor = v;
    } else {
        if (v < s->menor) s->menor = v;
        if (v > s->mayor) s->mayor = v;
    }
    suma_uno(&s->n);
    unsigned __int128 t = (unsigned __int128)s->suma[1] << 64 | s->suma[0];
    t += clase == SIGNO ? (unsigned __int128)(__int128)(int64_t)v : v;
    s->suma[0] = (uint64_t)t;
    s->suma[1] = (uint64_t)(t >> 64);
    int c = negativo ? NEGATIVOS - 1 + bits(-v) : bits(v);
    s->cubo[c]++;
    s->suma_cubo[c] += negativo ? (double)(int64_t)v : (double)v;
    frecuente(s, v);
}

void osir_cuenta_paso(uint64_t id) {
    suma_uno(&bloque()->paso[id]);
}

void osir_cuenta_natural(uint64_t id, uint64_t v) {
    entero(id, v, NATURAL);
}

void osir_cuenta_signo(uint64_t id, int64_t v) {
    entero(id, (uint64_t)v, SIGNO);
}

void osir_cuenta_largo(uint64_t id, uint64_t v) {
    entero(id, v, LARGO);
}

void osir_cuenta_bool(uint64_t id, uint64_t v) {
    struct valor *s = &bloque()->valor[id];
    s->clase = BOOL;
    s->cubo[v & 1]++;
    suma_uno(&s->n);
}

/* `menor` y `mayor` son de los finitos: los demás se cuentan aparte. */
void osir_cuenta_real(uint64_t id, double v) {
    struct valor *s = &bloque()->valor[id];
    uint64_t b;
    memcpy(&b, &v, 8);
    s->clase = REAL;
    suma_uno(&s->n);
    frecuente(s, b);
    if (v != v || v - v != 0) {
        s->cubo[v != v ? NO_ES_NUMERO : INFINITO]++;
        return;
    }
    double menor, mayor, suma;
    memcpy(&menor, &s->menor, 8);
    memcpy(&mayor, &s->mayor, 8);
    memcpy(&suma, &s->suma[0], 8);
    if (s->n == 1 + s->cubo[NO_ES_NUMERO] + s->cubo[INFINITO]) menor = mayor = v;
    if (v < menor) menor = v;
    if (v > mayor) mayor = v;
    suma += v;
    memcpy(&s->menor, &menor, 8);
    memcpy(&s->mayor, &mayor, 8);
    memcpy(&s->suma[0], &suma, 8);
    /* 0 es el cero; los demás, por potencias de dos de su tamaño. */
    int e = 0;
    if (v != 0) {
        int x = (int)(b >> 52 & 0x7ff) - 1023;
        e = (x < -64 ? -64 : x > 63 ? 63 : x) + 65;
    }
    s->cubo[e]++;
    s->suma_cubo[e] += v < 0 ? -v : v;
}

/* `si`: si se cumple lo que se pide (`--count=f:%x si %i < 100`). */
void osir_cuenta_si(uint64_t id, uint64_t clase, uint64_t v, uint64_t si) {
    if (!si) return;
    if (clase == BOOL) osir_cuenta_bool(id, v);
    else entero(id, v, (enum clase)clase);
}

void osir_cuenta_si_real(uint64_t id, double v, uint64_t si) {
    if (si) osir_cuenta_real(id, v);
}

/* `signos`: cuáles de los dos llevan signo. Los negativos van en la otra mitad. */
void osir_cuenta_par(uint64_t id, uint64_t a, uint64_t b, uint64_t signos) {
#if OSIR_PARES > 0
    const int na = (signos & 1) && (int64_t)a < 0, nb = (signos & 2) && (int64_t)b < 0, tope = PAR_LADO / 2 - 1;
    const int ba = bits(na ? -a : a), bb = bits(nb ? -b : b);
    suma_uno(&bloque()->par[id][na * PAR_LADO / 2 + (ba < tope ? ba : tope)][nb * PAR_LADO / 2 + (bb < tope ? bb : tope)]);
#else
    (void)id; (void)a; (void)b; (void)signos;
#endif
}

/* Lo que ha contado un kernel de la GPU. Lleva seguidos los pasos, los valores y los pares, en 32 bits. De cada valor, el menor, el
 * mayor, la mitad alta de los dos y por cubo las veces y las dos mitades de la suma: `POR_VALOR` y `CUENTA` en osir-llvm/src/metal.rs. */
enum { GPU_VALOR = 4 + 3 * CUBOS, GPU_PAR = PAR_LADO * PAR_LADO };

void osir_cuenta_gpu_inicia(uint32_t *buf, uint64_t pasos, uint64_t valores, uint64_t pares) {
    memset(buf, 0, (pasos + valores * GPU_VALOR + pares * GPU_PAR) * sizeof *buf);
    for (uint64_t v = 0; v < valores; ++v) buf[pasos + v * GPU_VALOR] = buf[pasos + v * GPU_VALOR + 2] = 0xffffffffu;
}

static float real32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static void gpu_reales(struct valor *s, const uint32_t *g) {
    const uint32_t *veces = g + 4, *sumas = veces + CUBOS;
    double menor, mayor, suma;
    memcpy(&menor, &s->menor, 8);
    memcpy(&mayor, &s->mayor, 8);
    memcpy(&suma, &s->suma[0], 8);
    uint64_t n = 0, finitos = 0;
    const int nada = s->n == s->cubo[NO_ES_NUMERO] + s->cubo[INFINITO];
    for (int c = 0; c < CUBOS; c++) {
        s->cubo[c] += veces[c];
        suma += real32(sumas[c]);
        n += veces[c];
        if (c < NO_ES_NUMERO) finitos += veces[c];
    }
    if (finitos) {
        const double a = real32(g[0] >> 31 ? g[0] ^ 0x80000000u : ~g[0]), b = real32(g[1] >> 31 ? g[1] ^ 0x80000000u : ~g[1]);
        if (nada || a < menor) menor = a;
        if (nada || b > mayor) mayor = b;
    }
    memcpy(&s->menor, &menor, 8);
    memcpy(&s->mayor, &mayor, 8);
    memcpy(&s->suma[0], &suma, 8);
    s->clase = REAL;
    __atomic_store_n(&s->n, s->n + n, __ATOMIC_RELAXED);
}

/* Un extremo. Si no cabía en 32 bits, sale de su mitad alta, con un error menor que 2^32. */
static uint64_t gpu_extremo(uint32_t orden, uint32_t alta, enum clase clase) {
    if (clase != SIGNO) {
        const uint64_t v = (uint64_t)alta << 32;
        return orden < 0xffffffffu ? orden : v > orden ? v : orden;
    }
    const int64_t v = (int64_t)((uint64_t)(alta ^ 0x80000000u) << 32), bajo = INT32_MIN, alto = INT32_MAX;
    if (orden && orden < 0xffffffffu) return (uint64_t)(int64_t)(int32_t)(orden ^ 0x80000000u);
    if (!orden) return (uint64_t)(v + 0xffffffffll < bajo ? v + 0xffffffffll : bajo);
    return (uint64_t)(v > alto ? v : alto);
}

static void gpu_enteros(struct valor *s, const uint32_t *g, enum clase clase) {
    const uint32_t *veces = g + 4, *bajos = veces + CUBOS, *altos = bajos + CUBOS;
    unsigned __int128 t = (unsigned __int128)s->suma[1] << 64 | s->suma[0];
    uint64_t n = 0;
    for (int c = 0; c < NO_ES_NUMERO; c++) {
        if (!veces[c]) continue;
        const int negativo = c >= NEGATIVOS, b = negativo ? c - (NEGATIVOS - 1) : c;
        const uint64_t w = (uint64_t)altos[c] << 32 | bajos[c];
        double suma = negativo ? (double)(int64_t)w : (double)w;
        /* Si la suma ha podido pasar de 64 bits, el centro del cubo por las veces. */
        if (b + bits(veces[c]) > 63) suma = (negativo ? -1.5 : 1.5) * veces[c] * (double)(1ull << (b - 1)), t += (unsigned __int128)(__int128)suma;
        else t += negativo ? (unsigned __int128)(__int128)(int64_t)w : w;
        s->cubo[c] += veces[c];
        s->suma_cubo[c] += suma;
        n += veces[c];
    }
    if (!n) return;
    const uint64_t menor = gpu_extremo(g[0], g[2], clase), mayor = gpu_extremo(g[1], g[3], clase);
    if (!s->n || (clase == SIGNO ? (int64_t)menor < (int64_t)s->menor : menor < s->menor)) s->menor = menor;
    if (!s->n || (clase == SIGNO ? (int64_t)mayor > (int64_t)s->mayor : mayor > s->mayor)) s->mayor = mayor;
    s->suma[0] = (uint64_t)t;
    s->suma[1] = (uint64_t)(t >> 64);
    s->clase = clase;
    __atomic_store_n(&s->n, s->n + n, __ATOMIC_RELAXED);
}

/* Lo suma a lo de este hilo, que es quien ha lanzado el kernel. Los más repetidos no se saben: en la GPU no se apuntan. */
void osir_cuenta_gpu_vuelca(const uint32_t *buf, const uint32_t *cual_paso, uint64_t pasos, const uint32_t *cual_valor, const uint8_t *clases, uint64_t valores, const uint32_t *cual_par, uint64_t pares) {
    struct bloque *b = bloque();
    for (uint64_t i = 0; i < pasos; ++i) {
        uint64_t *p = &b->paso[cual_paso[i]];
        __atomic_store_n(p, *p + buf[i], __ATOMIC_RELAXED);
    }
    for (uint64_t v = 0; v < valores; ++v) {
        const uint32_t *g = buf + pasos + v * GPU_VALOR;
        struct valor *s = &b->valor[cual_valor[v]];
        if (clases[v] == REAL) gpu_reales(s, g);
        else if (clases[v] != BOOL) gpu_enteros(s, g, (enum clase)clases[v]);
        else {
            s->clase = BOOL;
            s->cubo[0] += g[4];
            s->cubo[1] += g[5];
            __atomic_store_n(&s->n, s->n + g[4] + g[5], __ATOMIC_RELAXED);
        }
    }
#if OSIR_PARES > 0
    for (uint64_t p = 0; p < pares; ++p) {
        const uint32_t *g = buf + pasos + valores * GPU_VALOR + p * GPU_PAR;
        uint64_t *par = b->par[cual_par[p]][0];
        for (int i = 0; i < GPU_PAR; i++) __atomic_store_n(&par[i], par[i] + g[i], __ATOMIC_RELAXED);
    }
#else
    (void)cual_par; (void)pares;
#endif
}

#pragma GCC visibility pop
