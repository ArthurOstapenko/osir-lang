// Compara bibliotecas con la misma función de banco, `u64 f(void)`.
// Uso: bench RONDAS CPU FUNCION BASE [CANDIDATA...]
// Una línea por biblioteca: `resultado mínimo mediana p95`, o `x` si su primera llamada no acaba bien.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#include <pthread/qos.h>
#endif

typedef uint64_t Bench(void);

// Con un hilo cuenta la CPU y no el reloj, para que otros programas estorben menos. En macOS son
// ciclos: el mismo trabajo tarda más del doble en un núcleo lento que en uno rápido.
static double now(clockid_t clock) {
#ifdef __APPLE__
    struct rusage_info_v4 usage;
    if (clock == CLOCK_THREAD_CPUTIME_ID && proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage) == 0)
        return (double)usage.ri_cycles;
#endif
    struct timespec t;
    clock_gettime(clock, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    int rounds = atoi(argv[1]), count = argc - 4;
    clockid_t clock = atoi(argv[2]) ? CLOCK_THREAD_CPUTIME_ID : CLOCK_MONOTONIC;
    if (count < 1 || rounds < 1) return 2;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    Bench **f = calloc(count, sizeof *f);
    uint64_t *result = calloc(count, sizeof *result);
    double *times = calloc((size_t)count * rounds, sizeof *times);
    for (int i = 0; i < count; ++i) {
        void *lib = dlopen(argv[4 + i], RTLD_NOW | RTLD_LOCAL);
        Bench *g = lib ? (Bench *)dlsym(lib, argv[3]) : NULL;
        if (!g) return 3;
        // Una candidata que atrapa se descarta sin llevarse por delante a las demás.
        fflush(stdout);
        pid_t child = fork();
        if (child == 0) { g(); _exit(0); }
        int status = 0;
        if (child < 0 || waitpid(child, &status, 0) != child) return 4;
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) f[i] = g;
    }
    for (int i = 0; i < count; ++i) if (f[i]) result[i] = f[i]();
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < count; ++j) {
            int i = (j + r) % count;
            if (!f[i]) continue;
            double start = now(clock);
            uint64_t got = f[i]();
            times[(size_t)i * rounds + r] = now(clock) - start;
            // Un banco que no repite su resultado no sirve para comparar.
            if (got != result[i]) f[i] = NULL;
        }
    for (int i = 0; i < count; ++i) {
        if (!f[i]) { puts("x"); continue; }
        double *t = times + (size_t)i * rounds;
        qsort(t, rounds, sizeof *t, compare);
        printf("%llu %.0f %.0f %.0f\n", (unsigned long long)result[i], t[0], t[rounds / 2], t[(rounds * 95 - 1) / 100]);
    }
}
