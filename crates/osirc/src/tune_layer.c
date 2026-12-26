// Inputs are bounded dyadic fractions. Both kernels must match the reference
// exactly before any timing is accepted.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef void layer(const float*, int64_t, const float*, int64_t, float*, int64_t);
extern layer separate, fused;

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

static int compare(const void *a, const void *b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static float sample(void) {
    static uint32_t seed = 123;
    seed = seed * 1664525u + 1013904223u;
    return ((int)((seed >> 16) % 7) - 3) / 8.f;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int64_t d = atoi(argv[1]), n = atoi(argv[2]);
    if (d <= 0 || n <= 0 || d > 1048576 || n > 1048576 || d*n > 33554432) return 2;
    float *x = malloc(d*sizeof(float)), *w = malloc(d*n*sizeof(float));
    float *out = malloc(n*sizeof(float));
    if (!x || !w || !out) return 3;
    for (int64_t j=0; j<d; ++j) x[j] = sample();
    for (int64_t j=0; j<d*n; ++j) w[j] = sample();
    layer *variants[] = {separate, fused};
    for (int k=0; k<2; ++k) {
        for (int64_t i=0; i<n; ++i) out[i] = -1;
        variants[k](x,d,w,d*n,out,n);
        for (int64_t i=0; i<n; ++i) {
            double sum = 0;
            for (int64_t j=0; j<d; ++j) sum += (double)x[j]*w[i*d+j];
            if (out[i] != (sum < 0 ? 0 : sum)) return 4;
        }
    }
    int reps = 250000/(d*n);
    if (reps < 1) reps = 1;
    if (reps > 256) reps = 256;
    printf("%lld %lld", (long long)d, (long long)n);
    for (int round=0; round<3; ++round) {
        double ns[2][41];
        for (int i=0; i<44; ++i) {
            for (int t=0; t<2; ++t) {
                int k = (round+i+t)%2;
                double start = now_ns();
                for (int j=0; j<reps; ++j) variants[k](x,d,w,d*n,out,n);
                double elapsed = now_ns()-start;
                if (i>=3) ns[k][i-3] = elapsed/reps;
            }
        }
        for (int k=0; k<2; ++k) {
            qsort(ns[k], 41, sizeof(double), compare);
            printf(" %.3f %.3f", ns[k][20], ns[k][38]);
        }
    }
    puts("");
    free(x); free(w); free(out);
    return 0;
}
