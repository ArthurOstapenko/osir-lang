/* osirc: si los gathers que LLVM elige para -march=native ganan en esta CPU
 * (tune::native_gather). Es el acceso de la atención relativa de DeBERTa:
 * s[i][j] += c2p[i][idx[j - i + L - 1]], con cubos logarítmicos de 512 posiciones.
 * Imprime los ns de la mejor de 15 pasadas. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { L = 723, B = 512, MID = 128 };

__attribute__((noinline)) static void kernel(float *restrict s, const float *restrict c2p, const uint32_t *restrict idx) {
    for (int i = 0; i < L; i++) {
        const uint32_t *ix = idx + (L - 1 - i);
        for (int j = 0; j < L; j++)
            s[(size_t)i * L + j] += c2p[(size_t)i * B + ix[j]];
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

int main(void) {
    float *s = calloc((size_t)L * L, sizeof *s), *c2p = malloc((size_t)L * B * sizeof *c2p);
    uint32_t *idx = malloc(2 * L * sizeof *idx);
    if (!s || !c2p || !idx)
        return 1;
    for (size_t k = 0; k < (size_t)L * B; k++)
        c2p[k] = (float)(k % 97) * 0.01f;
    /* Cubo de la distancia d = k - (L - 1): lineal hasta MID y logarítmico después. */
    for (int k = 0; k < 2 * L; k++) {
        int d = k - (L - 1), a = d < 0 ? -d : d, b = a;
        if (a > MID)
            b = MID + (31 - __builtin_clz((unsigned)(a / MID))) * (MID - 1) / 2;
        b = d < 0 ? -b : b;
        b += B / 2;
        idx[k] = (uint32_t)(b < 0 ? 0 : b >= B ? B - 1 : b);
    }
    kernel(s, c2p, idx);
    double best = 1e30;
    for (int r = 0; r < 15; r++) {
        double t0 = now();
        kernel(s, c2p, idx);
        double t = now() - t0;
        best = t < best ? t : best;
    }
    printf("%.0f\n", best);
    fprintf(stderr, "%g\n", (double)s[(size_t)L * L / 2]);
    return 0;
}
