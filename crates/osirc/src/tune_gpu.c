// Banco de `osirc tune-gpu`. Uso: bench VUELTAS BIBLIOTECA... (la primera, sin núcleos tensor: la referencia).
// Con `variants.h`: FN, el nombre de la función; ARGS, sus argumentos; y las listas de slices y números. Por cada biblioteca escribe
// «mediana p95 desviación» con los ns por llamada, o «x» si la GPU no la hizo. Todas las filas van a la GPU, como en un motor.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "variants.h"

typedef struct {
    Kernel *fn;
    int (*residente)(const void *, uint64_t), (*sube)(const void *), (*inicio)(void), (*fin)(void);
    void (*trae)(const void *, uint64_t), (*cambia)(const void *, uint64_t);
    unsigned siguiente;
    int mal;
    double dif, *ns;
} lib;

static uint32_t azar = 0x9e3779b9u;
static uint32_t dado(void) {
    azar ^= azar << 13, azar ^= azar >> 17, azar ^= azar << 5;
    return azar;
}
static double ahora(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
static int menor(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
// Reales entre -1 y 1; de los enteros, cualquier bit.
static void llena(void *p, uint64_t n, char tipo, int bytes) {
    for (uint64_t i = 0; i < n; ++i) {
        const float v = (float)(int32_t)dado() * 0x1p-31f;
        if (tipo == 'f' && bytes == 4) ((float *)p)[i] = v;
        else if (tipo == 'f' && bytes == 2) ((_Float16 *)p)[i] = (_Float16)v;
        else if (tipo == 'f') ((double *)p)[i] = v;
        else {
            const uint32_t d = dado();
            memcpy((char *)p + i * bytes, &d, bytes < 4 ? bytes : 4);
            if (bytes == 8) memset((char *)p + i * 8 + 4, 0, 4);
        }
    }
}
static double real(const void *p, uint64_t i) {
    return salida.tipo == 'f' ? (salida.bytes == 4 ? ((const float *)p)[i] : (double)((const _Float16 *)p)[i]) : 0;
}
static void *entradas[COPIAS][SLICES];
static int corre(lib *l, int veces) {
    if (l->inicio()) return -1;
    for (int i = 0; i < veces; ++i) {
#if COPIAS > 1
        memcpy(p, entradas[l->siguiente], sizeof p);
        l->siguiente = (l->siguiente + 1) % COPIAS;
#endif
        l->fn(ARGS);
    }
    return l->fin();
}

int main(int argc, char **argv) {
    const int vueltas = atoi(argv[1]), n = argc - 2;
    uint64_t libre, total;
    lib *l = calloc(n, sizeof *l);
    for (int i = 0; i < SLICES; ++i) {
        if (slices[i].n > (SIZE_MAX - 4095) / slices[i].bytes) return 2;
        const uint64_t len = slices[i].n * slices[i].bytes;
        const uint64_t bytes = (len + 4095) / 4096 * 4096;
        if (posix_memalign(&p[i], 4096, bytes ? bytes : 4096)) return 2;
        llena(p[i], slices[i].n, slices[i].tipo, slices[i].bytes);
        entradas[0][i] = p[i];
        for (int c = 1; c < COPIAS; ++c) {
            entradas[c][i] = p[i];
            if (i == SALIDA) continue;
            if (posix_memalign(&entradas[c][i], 4096, bytes ? bytes : 4096)) return 2;
            memcpy(entradas[c][i], p[i], len);
        }
    }
    const uint64_t largo = salida.n * salida.bytes;
    void *y = p[SALIDA], *bien = malloc(largo);
    if (!bien || !l) return 2;
    memset(y, 0, largo);
    for (int k = 0; k < n; ++k) {
        void *h = dlopen(argv[k + 2], RTLD_NOW | RTLD_LOCAL);
        if (!h) return fprintf(stderr, "%s\n", dlerror()), 2;
        int (*gpu)(char *, uint64_t, uint64_t *, uint64_t *) = dlsym(h, "osir_rt_gpu");
        if (!gpu || gpu(NULL, 0, &libre, &total)) return fprintf(stderr, "no hay una GPU de NVIDIA que usar\n"), 3;
        l[k].fn = (Kernel *)dlsym(h, FN);
        l[k].residente = dlsym(h, "osir_rt_residente"), l[k].sube = dlsym(h, "osir_rt_residente_sube");
        l[k].trae = dlsym(h, "osir_rt_residente_trae"), l[k].cambia = dlsym(h, "osir_rt_residente_cambia");
        l[k].inicio = dlsym(h, "osir_rt_lote_inicio"), l[k].fin = dlsym(h, "osir_rt_lote_fin");
        if (!l[k].fn || !l[k].inicio || !l[k].fin) return fprintf(stderr, "falta %s o el modo por lotes\n", FN), 2;
        l[k].ns = calloc(vueltas, sizeof(double));
        if (!l[k].ns || !l[k].residente || !l[k].sube || !l[k].trae || !l[k].cambia) return 2;
        for (int i = 0; i < SLICES; ++i)
            for (int c = 0; c < (i == SALIDA ? 1 : COPIAS); ++c) {
                void *ptr = entradas[c][i];
                if (l[k].residente(ptr, slices[i].n * slices[i].bytes) || l[k].sube(ptr)) {
                    if (COPIAS > 1) return fprintf(stderr, "no caben las copias residentes de las entradas\n"), 3;
                    l[k].mal = 1;
                }
            }
    }
    // Una llamada de cada una: carga su núcleo, y lo que da se compara con la referencia.
    double mayor = 0;
    for (int k = 0; k < n; ++k) {
        memset(y, 0, largo);
        l[k].cambia(y, largo);
        l[k].mal |= corre(l + k, 1) != 0;
        if (l[k].mal) {
            if (!k) return fprintf(stderr, "la referencia no corre en la GPU\n"), 3;
            continue;
        }
        l[k].trae(y, largo);
        if (!k) {
            memcpy(bien, y, largo);
            for (uint64_t i = 0; i < salida.n; ++i) mayor = fmax(mayor, fabs(real(bien, i)));
        } else if (memcmp(bien, y, largo)) {
            // Un NaN o un infinito que no toca cuenta como la mayor desviación.
            for (uint64_t i = 0; i < salida.n; ++i) {
                const double d = fabs(real(y, i) - real(bien, i));
                l[k].dif = d >= 0 ? fmax(l[k].dif, d) : INFINITY;
            }
            l[k].dif = salida.tipo == 'f' && mayor > 0 && l[k].dif > 0 ? l[k].dif / mayor : INFINITY;
        }
    }
    // Las veces por medida, para que dure 2 ms; con la última que vaya, que la referencia es mucho más lenta.
    int veces = 1, cual = 0;
    for (int k = 1; k < n; ++k)
        if (!l[k].mal) cual = k;
    for (; veces < 256; veces *= 2) {
        const double t = ahora();
        if (corre(l + cual, veces)) return 3;
        l[cual].trae(y, salida.bytes);
        if (ahora() - t > 2e6) break;
    }
    // En sostenido se calienta cada forma por separado y se toman todas sus
    // muestras seguidas. En ráfagas se mantiene la alternancia anterior.
    for (int paso = 0; paso < vueltas * n; ++paso) {
        const int v = SOSTENIDO_MS ? paso % vueltas : paso / n;
        const int k = SOSTENIDO_MS ? paso / vueltas : (paso + v) % n;
        // La referencia, tres vueltas: basta para saber cuánto se gana.
        if (l[k].mal || (!k && v >= 3)) continue;
        const int m = k ? veces : 1;
        if (SOSTENIDO_MS && !v) {
            const double fin = ahora() + SOSTENIDO_MS * 1e6;
            do {
                if (corre(l + k, m)) return 3;
                l[k].trae(y, salida.bytes);
            } while (ahora() < fin);
        }
        const double t = ahora();
        if (corre(l + k, m)) l[k].mal = 1;
        l[k].trae(y, salida.bytes); // Espera a que acabe, y trae un elemento.
        l[k].ns[v] = (ahora() - t) / m;
    }
    for (int k = 0; k < n; ++k) {
        const int m = k || vueltas < 3 ? vueltas : 3;
        qsort(l[k].ns, m, sizeof(double), menor);
        if (l[k].mal) puts("x");
        else printf("%.0f %.0f %.3g\n", l[k].ns[m / 2], l[k].ns[(m * 95 + 99) / 100 - 1], l[k].dif);
    }
    return 0;
}
