// Observa un programa OSIR entero mientras corre su carga: qué funciones se llevan el tiempo, con
// qué tamaños, cuánto reservan, cuánto reparten, quién llama a quién y qué llamadas repiten una
// entrada ya vista. Lo enlaza `osirc build-exe|build-lib --observe`; un programa normal no lleva nada.
//
// Las llamadas a estas funciones las pone osirc en el LLVM (optimizar/observar.rs). Al salir se escribe
// OSIR_OBSERVE.<pid>. Con OSIR_OBSERVE_REPEAT=1 se mira además si las entradas se repiten.
//
// El runtime de dispositivos (runtime/osir_dot.c, OBS) dice además lo que se copia a la GPU y lo que tarda.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { FORMAS = 24, TALLAS = 8, FONDO = 256, HUELLAS = 64, ARISTAS = 2048, NOMBRE = 128, VALORES = 64, MIRADAS = 20000 };
// Lo más que se lee de las entradas de una función para saber si se repiten.
enum { LEIDOS = 256 << 20 };

typedef struct { uint64_t talla[TALLAS], llamadas, ns; } forma;
typedef struct {
    uint64_t llamadas, propio, total, reservas, bytes, repartos, otras;
    uint32_t activa, formas;
    // Solo en la pasada de prefijos, una instantánea privada por hilo.
    uint32_t *anterior;
    uint64_t largos[TALLAS], prefijos, filas, capacidad, mirados;
    forma forma[FORMAS];
} funcion;
typedef struct { uint64_t clave, llamadas; } arista;
typedef struct { uint64_t inicio, hijos; int32_t id, forma; uint32_t repite; } marco;
typedef struct hilo {
    struct hilo *sig;
    uint64_t hondo, raiz; // raiz: lo que ha pasado dentro del programa, llame a quien llame
    marco pila[FONDO];
    arista arista[ARISTAS];
    funcion f[];
} hilo;
// Lo que dice el descriptor: `nombre +|- tipo...`, con L<bytes> (slice que se lee), E (slice que
// solo se escribe) y S (escalar). Un slice ocupa dos valores: puntero y longitud.
typedef struct {
    char nombre[NOMBRE], tipo[VALORES];
    uint8_t bytes[VALORES];
    int tipos, pura;
    uint64_t ancho;
    pthread_mutex_t mu;
    uint64_t huella[HUELLAS];
    uint64_t leidos, miradas, repetidas, repetido_ns;
} ficha;

static ficha *fichas;
static int nf, repite;
static uint64_t dentro, fuera; // lo que cuestan los propios avisos, por llamada
static _Atomic(hilo *) hilos;
static _Thread_local hilo *yo;
static pthread_once_t una = PTHREAD_ONCE_INIT;
static const char *descriptor;

// Lo de la GPU, por función. En el orden de OBS_* en runtime/osir_dot.c. La última fila es la de quien no cabe.
static const char *const GPU_QUE[] = {"calcula", "espera", "compila", "sube_zona", "sube_cambio", "sube_suelto", "sube_paso",
                                      "baja_salida", "baja_pide", "baja_cpu", "baja_trampa", "dentro"};
enum { QUES = sizeof GPU_QUE / sizeof *GPU_QUE, NUCLEOS = 1024 };
static struct { char nombre[NOMBRE]; uint64_t veces[QUES], bytes[QUES], ns[QUES]; } nucleos[NUCLEOS];
static int nn;
static pthread_mutex_t gpu_mu = PTHREAD_MUTEX_INITIALIZER;

int osir_obs_gpu_mira(void) {
    static int mira = -1;
    int m = __atomic_load_n(&mira, __ATOMIC_RELAXED);
    if (m < 0) {
        const char *e = getenv("OSIR_OBSERVE");
        __atomic_store_n(&mira, m = e && *e, __ATOMIC_RELAXED);
    }
    return m;
}

// `nombre`, de `n` letras: la función del kernel. Vacío: de ninguna, como lo que se espera al acabar un lote.
void osir_obs_gpu(const char *nombre, int n, int que, uint64_t veces, uint64_t bytes, uint64_t ns) {
    char de[NOMBRE] = "-";
    for (int k = 0; k < n && k < NOMBRE - 1; ++k) de[k] = nombre[k] == ' ' ? '_' : nombre[k];
    pthread_mutex_lock(&gpu_mu);
    int i = 0;
    while (i < nn && strcmp(nucleos[i].nombre, de)) ++i;
    if (i == NUCLEOS) i = NUCLEOS - 1;
    else if (i == nn) snprintf(nucleos[nn++].nombre, NOMBRE, "%s", i < NUCLEOS - 1 ? de : "-");
    nucleos[i].veces[que] += veces;
    nucleos[i].bytes[que] += bytes;
    nucleos[i].ns[que] += ns;
    pthread_mutex_unlock(&gpu_mu);
}

// La función en marcha en este hilo, para el runtime. Devuelve su largo, o 0 si no hay ninguna.
int osir_obs_funcion(char *en, int cabe) {
    if (!yo || !yo->hondo) return 0;
    const uint64_t k = (yo->hondo < FONDO ? yo->hondo : FONDO) - 1;
    const int n = snprintf(en, (size_t)cabe, "%s", fichas[yo->pila[k].id].nombre);
    return n < cabe ? n : cabe - 1;
}

static uint64_t ahora(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
#endif
}

static hilo *nuevo(void) {
    hilo *h = calloc(1, sizeof *h + (size_t)nf * sizeof(funcion));
    if (!h) abort();
    return h;
}

static void entra(hilo *h, int32_t id, const uint64_t *v);
static void sale(hilo *h, int32_t id);

static void prepara(void) {
    for (const char *p = descriptor; *p; ++p) nf += *p == '\n';
    fichas = calloc((size_t)nf, sizeof *fichas);
    if (!fichas) abort();
    const char *p = descriptor;
    for (int i = 0; i < nf; ++i) {
        ficha *f = &fichas[i];
        pthread_mutex_init(&f->mu, NULL);
        size_t n = strcspn(p, " \n");
        memcpy(f->nombre, p, n < NOMBRE ? n : NOMBRE - 1);
        for (p += n; *p == ' ';) {
            ++p;
            if (*p == '+' || *p == '-') f->pura = *p++ == '+';
            else if (*p == 'P') { ++p; f->ancho = strtoul(p, (char **)&p, 10); }
            else if (f->tipos < VALORES) {
                f->tipo[f->tipos] = *p++;
                f->bytes[f->tipos++] = (uint8_t)strtoul(p, (char **)&p, 10);
            } else p += strcspn(p, " \n");
        }
        if (*p) ++p;
    }
    // Sin tallas ni huellas: solo el reloj y las cuentas.
    static const uint64_t nada[2 * VALORES];
    hilo *h = nuevo();
    uint64_t t = ahora();
    for (int i = 0; i < 4096; ++i) { entra(h, 0, nada); sale(h, 0); }
    t = ahora() - t;
    dentro = h->f[0].propio / 4096;
    fuera = t / 4096 > dentro ? t / 4096 - dentro : 0;
    free(h);
    const char *e = getenv("OSIR_OBSERVE_REPEAT");
    repite = e && *e == '2' ? 2 : e && *e == '1';
}

static hilo *mio(const char *desc) {
    if (__builtin_expect(!yo, 0)) {
        // La primera llamada, de quien sea, trae el descriptor. Es el mismo para todas.
        static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&mu);
        descriptor = desc;
        pthread_mutex_unlock(&mu);
        pthread_once(&una, prepara);
        hilo *h = nuevo();
        h->sig = atomic_load(&hilos);
        while (!atomic_compare_exchange_weak(&hilos, &h->sig, h)) {}
        yo = h;
    }
    return yo;
}

static uint64_t mezcla(const void *p, uint64_t n, uint64_t h) {
    const uint8_t *b = p;
    for (; n >= 8; b += 8, n -= 8) {
        uint64_t w;
        memcpy(&w, b, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15u;
        h ^= h >> 32;
    }
    uint64_t w = n;
    memcpy(&w, b, n);
    h = (h ^ w ^ (n << 56)) * 0x9E3779B97F4A7C15u;
    return h ^ h >> 29;
}

// El descriptor P solo se emite para filas independientes, parámetros f32
// y salida de escritura. Nunca se conserva un puntero del cliente.
static void prefijo(funcion *f, const ficha *d, const uint64_t *v) {
    const uint64_t ancho = d->ancho;
    if (!ancho || d->tipos < 2 || d->tipos > TALLAS || f->llamadas > MIRADAS) return;
    const int fin = d->tipos - 1;
    const uint64_t n = v[1];
    if (!n || n > 65536 || n % ancho || n != v[2*fin+1]) return;
    uint64_t params = 0;
    for (int i = 1; i < fin; ++i) {
        uint64_t len = v[2*i+1];
        if (!len || len > 65536 - params) return;
        params += len;
    }
    if (f->mirados + 4*(n + params) > LEIDOS) return;
    f->mirados += 4*(n + params);
    int mismos = f->anterior != NULL;
    uint64_t off = 0;
    for (int i = 1; i < fin && mismos; ++i) {
        uint64_t len = v[2*i+1];
        mismos = len == f->largos[i] && !memcmp(f->anterior + off, (const void *)(uintptr_t)v[2*i], 4*len);
        off += len;
    }
    const uint32_t *x = (const uint32_t *)(uintptr_t)v[0];
    if (mismos) {
        uint64_t comun = n < f->largos[0] ? n : f->largos[0];
        uint64_t k = 0;
        while (k < comun && !memcmp(f->anterior + params + k, x + k, 4*ancho)) k += ancho;
        if (k) {
            ++f->prefijos;
            f->filas += k / ancho;
        }
    }
    uint32_t *p = realloc(f->anterior, 4*(n + params));
    if (!p) { free(f->anterior); f->anterior = NULL; return; }
    f->anterior = p;
    off = 0;
    for (int i = 1; i < fin; ++i) {
        uint64_t len = f->largos[i] = v[2*i+1];
        memcpy(p + off, (const void *)(uintptr_t)v[2*i], 4*len);
        off += len;
    }
    memcpy(p + params, x, 4*n);
    f->largos[0] = n;
    if (f->capacidad < n) f->capacidad = n;
}

// Si esta entrada es una de las últimas de la función. Lee todo lo que la función puede leer.
static uint32_t repetida(ficha *f, const uint64_t *v) {
    if (!f->pura || __atomic_load_n(&f->miradas, __ATOMIC_RELAXED) >= MIRADAS || __atomic_load_n(&f->leidos, __ATOMIC_RELAXED) > LEIDOS) return 0;
    uint64_t h = 1, leido = 0;
    const uint64_t *w = v;
    for (int i = 0; i < f->tipos; ++i) {
        if (f->tipo[i] == 'L') leido += w[1] * f->bytes[i];
        w += f->tipo[i] == 'S' ? 1 : 2;
    }
    if (leido > LEIDOS - __atomic_load_n(&f->leidos, __ATOMIC_RELAXED)) return 0;
    for (int i = 0; i < f->tipos; ++i) {
        if (f->tipo[i] == 'S') { h = mezcla(v++, 8, h); continue; }
        h = mezcla(v + 1, 8, h);
        if (f->tipo[i] == 'L') h = mezcla((const void *)(uintptr_t)v[0], v[1] * f->bytes[i], h);
        v += 2;
    }
    h |= 1; // cero es «vacío»
    __atomic_fetch_add(&f->leidos, leido, __ATOMIC_RELAXED);
    pthread_mutex_lock(&f->mu);
    uint32_t si = 0;
    for (int i = 0; i < HUELLAS && !si; ++i) si = f->huella[i] == h;
    if (!si) f->huella[f->miradas % HUELLAS] = h;
    f->repetidas += si;
    __atomic_store_n(&f->miradas, f->miradas + 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&f->mu);
    return si;
}

static void entra(hilo *h, int32_t id, const uint64_t *v) {
    uint64_t antes = repite ? ahora() : 0;
    funcion *f = &h->f[id];
    ficha *d = &fichas[id];
    int32_t cual = -1;
    if (h->hondo < FONDO) {
        uint64_t t[TALLAS] = {0};
        const uint64_t *w = v;
        for (int i = 0, k = 0; i < d->tipos; ++i) {
            if (d->tipo[i] == 'S') { ++w; continue; }
            if (k < TALLAS) t[k++] = w[1];
            w += 2;
        }
        for (uint32_t i = 0; i < f->formas && cual < 0; ++i)
            if (!memcmp(f->forma[i].talla, t, sizeof t)) cual = (int32_t)i;
        if (cual < 0 && f->formas < FORMAS) {
            cual = (int32_t)f->formas++;
            memcpy(f->forma[cual].talla, t, sizeof t);
        }
        int32_t padre = h->hondo ? h->pila[h->hondo - 1].id : -1;
        uint64_t clave = ((uint64_t)(uint32_t)(padre + 1) << 32 | (uint32_t)id) + 1;
        for (uint32_t i = (uint32_t)(clave * 0x9E3779B97F4A7C15u >> 53), n = 0; n < ARISTAS; ++n, i = (i + 1) % ARISTAS) {
            arista *a = &h->arista[i];
            if (a->clave && a->clave != clave) continue;
            a->clave = clave;
            a->llamadas++;
            break;
        }
    }
    f->llamadas++;
    f->activa++;
    if (repite == 2) prefijo(f, d, v);
    uint32_t si = repite ? repetida(d, v) : 0;
    uint64_t t = ahora();
    if (h->hondo < FONDO) {
        // Mirar las entradas no es tiempo del programa.
        if (repite && h->hondo) h->pila[h->hondo - 1].hijos += t - antes;
        h->pila[h->hondo] = (marco){t, 0, id, cual, si};
    }
    h->hondo++;
}

static void sale(hilo *h, int32_t id) {
    uint64_t t = ahora();
    funcion *f = &h->f[id];
    f->activa--;
    if (--h->hondo >= FONDO) return; // recursión honda: solo se cuentan las llamadas
    marco *m = &h->pila[h->hondo];
    uint64_t d = t - m->inicio;
    d = d > dentro ? d - dentro : 0;
    uint64_t propio = d > m->hijos ? d - m->hijos : 0;
    f->propio += propio;
    if (!f->activa) f->total += d; // en una recursión, solo la de fuera
    if (m->forma >= 0) {
        f->forma[m->forma].llamadas++;
        f->forma[m->forma].ns += d;
    } else f->otras++;
    if (m->repite) __atomic_fetch_add(&fichas[id].repetido_ns, d, __ATOMIC_RELAXED);
    if (h->hondo) h->pila[h->hondo - 1].hijos += d + dentro + fuera;
    else h->raiz += d;
}

void osir_obs_entra(const char *desc, int32_t id, const uint64_t *v) { entra(mio(desc), id, v); }
void osir_obs_sale(int32_t id) { sale(yo, id); }
void osir_obs_reparte(int32_t id) { yo->f[id].repartos++; }
void osir_obs_reserva(int32_t id, uint64_t n, uint64_t bytes) {
    yo->f[id].reservas++;
    yo->f[id].bytes += n * bytes;
}

__attribute__((destructor)) static void escribe(void) {
    const char *ruta = getenv("OSIR_OBSERVE");
    if (!ruta || !*ruta || (!nf && !nn)) return;
    char nombre[4096];
    if (snprintf(nombre, sizeof nombre, "%s.%ld", ruta, (long)getpid()) >= (int)sizeof nombre) return;
    FILE *s = fopen(nombre, "w");
    if (!s) return;
    fprintf(s, "osir-observe-v1\n");
    // Lo que ha durado: el hilo que más rato ha estado dentro. Los demás trabajan a la vez que él.
    uint64_t dura = 0;
    for (hilo *h = atomic_load(&hilos); h; h = h->sig)
        if (h->raiz > dura) dura = h->raiz;
    fprintf(s, "d - %llu\n", (unsigned long long)dura);
    for (hilo *h = atomic_load(&hilos); h; h = h->sig) {
        for (int i = 0; i < nf; ++i) {
            funcion *f = &h->f[i];
            if (!f->llamadas) continue;
            fprintf(s, "f %s %llu %llu %llu %llu %llu %llu\n", fichas[i].nombre, (unsigned long long)f->llamadas,
                    (unsigned long long)f->propio, (unsigned long long)f->total, (unsigned long long)f->reservas,
                    (unsigned long long)f->bytes, (unsigned long long)f->repartos);
            int tallas = 0;
            for (int k = 0; k < fichas[i].tipos; ++k) tallas += fichas[i].tipo[k] != 'S';
            if (tallas > TALLAS) tallas = TALLAS;
            for (uint32_t k = 0; k < f->formas && tallas; ++k) {
                fprintf(s, "t %s %llu %llu", fichas[i].nombre, (unsigned long long)f->forma[k].llamadas, (unsigned long long)f->forma[k].ns);
                for (int j = 0; j < tallas; ++j) fprintf(s, " %llu", (unsigned long long)f->forma[k].talla[j]);
                fputc('\n', s);
            }
            if (f->prefijos) fprintf(s, "p %s %llu %llu %llu\n", fichas[i].nombre,
                (unsigned long long)f->prefijos, (unsigned long long)f->filas, (unsigned long long)f->capacidad);
            if (f->otras) fprintf(s, "o %s %llu\n", fichas[i].nombre, (unsigned long long)f->otras);
        }
        for (int i = 0; i < ARISTAS; ++i) {
            if (!h->arista[i].clave) continue;
            uint64_t c = h->arista[i].clave - 1;
            uint32_t padre = (uint32_t)(c >> 32);
            fprintf(s, "a %s %s %llu\n", padre ? fichas[padre - 1].nombre : "-", fichas[(uint32_t)c].nombre, (unsigned long long)h->arista[i].llamadas);
        }
    }
    for (int i = 0; i < nf; ++i)
        if (fichas[i].miradas)
            fprintf(s, "r %s %llu %llu %llu\n", fichas[i].nombre, (unsigned long long)fichas[i].miradas,
                    (unsigned long long)fichas[i].repetidas, (unsigned long long)fichas[i].repetido_ns);
    pthread_mutex_lock(&gpu_mu);
    for (int i = 0; i < nn; ++i)
        for (int k = 0; k < QUES; ++k)
            if (nucleos[i].veces[k] || nucleos[i].bytes[k] || nucleos[i].ns[k])
                fprintf(s, "g %s %s %llu %llu %llu\n", nucleos[i].nombre, GPU_QUE[k], (unsigned long long)nucleos[i].veces[k],
                        (unsigned long long)nucleos[i].bytes[k], (unsigned long long)nucleos[i].ns[k]);
    pthread_mutex_unlock(&gpu_mu);
    fprintf(s, "fin\n");
    fclose(s);
}
