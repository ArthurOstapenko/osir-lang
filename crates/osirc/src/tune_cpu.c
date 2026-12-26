// The compiler supplies the table of functions with identical ABI.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "variants.h"
#ifdef OSIR_RESOURCE
#include <sys/resource.h>
#endif

static double clock_ns(void) {
#ifdef __APPLE__
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
#endif
}

static int compare(const void *a, const void *b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

#ifdef OSIR_THROUGHPUT
// Every sample performs the same declared work. Minimize total time,
// including slow outliers, to maximize completed sequences per second.
static double mean_ns(const double *times, int count) {
    double sum = 0;
    for (int i=0; i<count; ++i) sum += times[i];
    return sum / count;
}
#endif

#ifndef OSIR_TRIALS
#define OSIR_TRIALS 31
#endif
static void report(const double *sorted) {
    printf(" %.3f %.3f", sorted[OSIR_TRIALS/2], sorted[(95*OSIR_TRIALS+99)/100-1]);
#ifdef OSIR_THROUGHPUT
    printf(" %.3f", mean_ns(sorted, OSIR_TRIALS));
#endif
}

static float sample(void) {
    static uint32_t seed = 123;
    seed = seed * 1664525u + 1013904223u;
    return ((int)((seed >> 16) % 7) - 3) / 8.f;
}

static int64_t d, n;
#ifdef OSIR_SCAN
typedef OSIR_SCAN element;
#elif defined(TYPED_I8I8)
typedef int32_t element;
#else
typedef float element;
#endif
#ifndef TYPED_K
typedef element input_type;
#endif
static input_type *x;
static element *w, *y;
static int reps;
#ifdef OSIR_ENV_AXIS
extern uint64_t osir_rt_env(int32_t);
extern void osir_rt_env_fijar(int32_t, uint64_t);
_Static_assert(sizeof(budgets)/sizeof(*budgets) == sizeof(samples)/sizeof(*samples), "budget count");
#endif

#ifdef OSIR_DEVICE
extern void osir_rt_device_trim(void);
extern int osir_rt_device_sample(void);
static int unavailable;
static const element *expected;
static size_t checked_bytes;
#endif

static double measure(int k) {
#ifdef OSIR_DEVICE
    osir_rt_device_trim();
    osir_rt_device_sample();
#endif
#ifdef OSIR_COLD_SEQUENCE
    // Reuse is allowed within the declared workload, never across trials.
    if (resets[k]) resets[k]();
#endif
    double start = clock_ns();
    for (int j=0; j<reps; ++j) {
#ifdef OSIR_GRAPH
        // Each declared call has its own output so validation covers all
        // shapes. Repeated sizes express their frequency in the workload.
        for (size_t s=0; s<sizeof(samples)/sizeof(*samples); ++s) {
            int64_t xi=samples[s].xi, nx=samples[s].nx, ri=samples[s].ri, nr=samples[s].nr;
            int64_t yi=samples[s].yi, ny=samples[s].ny;
#ifdef OSIR_ENV_AXIS
            osir_rt_env_fijar(OSIR_ENV_AXIS, budgets[s]);
#endif
            RUN_GRAPH(k);
        }
#else
        variants[k](x,d,w,d*n,y,n
#ifdef EXPLICIT_DIM
            ,d
#endif
        );
#endif
    }
    double elapsed = (clock_ns() - start) / reps;
#ifdef OSIR_DEVICE
    unavailable = shares[k] && !osir_rt_device_sample();
    if (expected && (unavailable || memcmp(y,expected,checked_bytes))) exit(9);
#endif
    return elapsed;
}

#ifdef QUALITY
static int load(const char *prefix, const char *part, void *out, size_t elements) {
    char path[4096];
    if (!elements) return 1;
    if (snprintf(path, sizeof(path), "%s.%s", prefix, part) >= (int)sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t got = fread(out, 4, elements, f);
    fclose(f);
    return got == elements;
}

// The order of `Metric::ALL`. A non-finite output never meets a limit.
static int quality(int k, const float *ref) {
    double worst=0, total=0, base=0, row=0;
    int64_t moved=0, rows=n/OUTPUT_WIDTH;
    int ok=1;
    for (int64_t r=0; r<rows; ++r) {
        const float *a=ref+r*OUTPUT_WIDTH, *b=y+r*OUTPUT_WIDTH;
        double diff=0, norm=0;
        int64_t ia=0, ib=0;
        for (int64_t j=0; j<OUTPUT_WIDTH; ++j) {
            if (!isfinite(b[j])) ok=0;
            double e=fabs((double)b[j]-a[j]);
            if (e>worst) worst=e;
            diff+=e*e; norm+=(double)a[j]*a[j];
            if (a[j]>a[ia]) ia=j;
            if (b[j]>b[ib]) ib=j;
        }
        moved += ia!=ib;
        double q = diff==0 ? 0 : norm==0 ? INFINITY : sqrt(diff/norm);
        if (q>row) row=q;
        total+=diff; base+=norm;
    }
    double got[] = { worst, total==0 ? 0 : base==0 ? INFINITY : sqrt(total/base), row, (double)moved/rows };
    for (int i=0; i<4; ++i) if (limits[i]>=0 && !(got[i]<=limits[i])) ok=0;
    printf("quality %d %.4g %.4g %.4g %.4g %s\n", k, got[0], got[1], got[2], got[3], ok ? "accepted" : "rejected");
    return ok;
}
#endif

static double timed_trial(int k) {
#ifdef OSIR_TUNE_AFFINITY
    // Reuse a single pool. Move its workers outside the timed interval, as
    // the final binary runs one policy repeatedly. measure resets cold state.
    int saved = reps;
    reps = 1;
    measure(k);
    reps = saved;
#endif
    return measure(k);
}

#ifdef OSIR_RESOURCE
static int energy_uj(double *out) {
    const char *path = getenv("OSIR_ENERGY_UJ");
    FILE *f = path ? fopen(path, "r") : NULL;
    if (!f) return 0;
    char extra;
    int ok = fscanf(f, "%lf %c", out, &extra) == 1 && isfinite(*out) && *out >= 0;
    fclose(f);
    return ok;
}

// One fresh process per route and sample. All processes build the same
// inputs. Reuse state is reset before each independent sequence.
static int resource_sample(int k, int energy) {
    measure(k);
    if (!energy) {
#ifdef __linux__
        FILE *status = fopen("/proc/self/status","r");
        char line[256];
        unsigned long kb=0;
        if (!status) return 8;
        while (fgets(line,sizeof(line),status))
            if (sscanf(line,"VmHWM: %lu kB",&kb)==1) break;
        fclose(status);
        if (!kb) return 8;
        double bytes = 1024.0 * kb;
#else
        struct rusage usage;
        if (getrusage(RUSAGE_SELF, &usage) || usage.ru_maxrss <= 0) return 8;
        double bytes = usage.ru_maxrss;
#ifndef __APPLE__
        bytes *= 1024.0;
#endif
#endif
        printf("%.0f\n", bytes);
    } else {
        double begin, end;
        if (!energy_uj(&begin)) return 8;
        double start = clock_ns();
        int calls = 0;
        do {
            measure(k);
            ++calls;
        } while (clock_ns() - start < 100000000 && calls < 1000000);
        if (!energy_uj(&end) || end <= begin) return 8;
        printf("%.12g\n", (end - begin) / calls);
    }
    return 0;
}
#endif

int main(int argc, char **argv) {
#ifdef QUALITY
    if (argc != 5) return 1;
#elif defined(OSIR_RESOURCE)
    if (argc < 4) return 1;
#else
    if (argc != 4) return 1;
#endif
#if defined(OSIR_ENV_AXIS) && OSIR_ENV_AXIS == 2
    // Do not override a smaller budget from the container or application.
    uint64_t limit = osir_rt_env(2);
    for (size_t s=0; s<sizeof(budgets)/sizeof(*budgets); ++s)
        if (limit && budgets[s] > limit) return 6;
#endif
    d = atoi(argv[1]); n = atoi(argv[2]);
    if (d <= 0 || n <= 0 || d*n > 33554432) return 2;
#ifdef OSIR_GRAPH
    x = malloc(INPUTS*sizeof(input_type));
#else
    x = malloc(d*sizeof(float));
    w = malloc(d*n*sizeof(float));
    if (!w) return 3;
#endif
    y = malloc(n*sizeof(element));
    element *ref = malloc(n*sizeof(element));
    if (!x || !y || !ref) return 3;
#ifdef OSIR_GRAPH
#ifdef QUALITY
    if (!load(argv[4], "x.f32", x, INPUTS) || !load(argv[4], "params.f32", weights, WEIGHTS)
        || !load(argv[4], "rows.u32", indices, INDICES)) return 6;
#elif defined(OSIR_SCAN)
    for (uint64_t j=0; j<INPUTS; ++j) x[j] = (element)(~j * UINT64_C(2654435761));
#elif defined(INPUT_LOW)
    uint32_t rng=123;
    for (int64_t j=0;j<INPUTS;j++) {
        rng = rng*1664525u+1013904223u;
        x[j]=INPUT_LOW+(INPUT_HIGH-INPUT_LOW)*((rng>>8)*0x1p-24f);
    }
#else
    for (int64_t j=0; j<INPUTS; ++j) x[j] = 0.5f + sample();
#endif
#if defined(REPEAT_RATE) && !defined(TYPED_K) && !defined(QUALITY)
    // Build the sequence before timing; the weights never participate.
    for (size_t s=1;s<sizeof(samples)/sizeof(*samples);s++) {
#ifdef INPUT_CYCLE
        if (s >= INPUT_CYCLE)
            memcpy(x+samples[s].xi, x+samples[s-INPUT_CYCLE].xi, samples[s].nx*sizeof(float));
#else
        int64_t rows=samples[s].rows, width=samples[s].nx/rows;
        int64_t common=rows<samples[s-1].rows?rows:samples[s-1].rows;
        int repeat=rows==samples[s-1].rows && (int)(s*REPEAT_RATE)>(int)((s-1)*REPEAT_RATE);
        if (repeat) {
            memcpy(x+samples[s].xi, x+samples[s-1].xi, samples[s].nx*sizeof(float));
            continue;
        }
        // The declared change rate applies to the remaining common rows.
        for(int64_t r=0;r<common-SUFFIX_ROWS;r++) {
            int64_t j = r - PREFIX_ROWS;
            if(j < 0 || (int)((j+1)*CHANGE_RATE)==(int)(j*CHANGE_RATE))
                memcpy(x+samples[s].xi+r*width,x+samples[s-1].xi+r*width,width*sizeof(float));
        }
        int64_t tail = SUFFIX_ROWS * width;
        if (tail) {
            memcpy(x+samples[s].xi+samples[s].nx-tail,
                   x+samples[s-1].xi+samples[s-1].nx-tail, tail*sizeof(float));
        }
#endif
    }
#endif
#ifdef TYPED_K
    typed_init(x);
#endif
#ifndef QUALITY
    for (int64_t j=0; j<WEIGHTS; ++j) weights[j] = sample();
#ifdef CSR_ROWS
    for (uint32_t j=0; j<CSR_ROWS; ++j)
        row_ptr[j+1] = row_ptr[j] + lengths[j % (sizeof(lengths) / sizeof(*lengths))];
    if (row_ptr[CSR_ROWS] != INDICES) return 7;
#endif
#ifdef RELATIVE_BUCKETS
    for (int64_t j=0; j<INDICES; ++j) {
        int64_t bucket = j - RELATIVE_CENTER + RELATIVE_BUCKETS/2;
        indices[j] = bucket < 0 ? 0 : bucket >= RELATIVE_BUCKETS ? RELATIVE_BUCKETS-1 : bucket;
    }
#elif defined(ELL_WIDTH)
    // Same sparsity pattern and weights across the declared sequence.
#ifdef ELL_STRIDE
    for (int64_t j=0; j<INDICES; ++j)
        indices[j] = (j * ELL_STRIDE) % ELL_WIDTH;
#else
    uint32_t col_seed = 123;
    for (int64_t j=0; j<INDICES; ++j) {
        col_seed = col_seed * 1664525u + 1013904223u;
        indices[j] = ((uint64_t)col_seed * ELL_WIDTH) >> 32;
    }
#endif
#else
    if (INDICES) {
        for (size_t s=0; s<sizeof(samples)/sizeof(*samples); ++s)
            for (int64_t j=0; j<samples[s].nr; ++j)
#ifdef CUSTOM_SELECTION
                indices[samples[s].ri+j] = samples[s].rows - 1 - j*samples[s].rows/samples[s].nr;
#else
                indices[samples[s].ri+j] = samples[s].rows - 1 - j*4;
#endif
    }
#endif
#endif
#else
    for (int64_t j=0; j<d; ++j) x[j] = sample();
    for (int64_t j=0; j<d*n; ++j) w[j] = sample();
#endif
    reps = 1;
    enum { count = sizeof(variants)/sizeof(*variants) };
#ifdef OSIR_RESOURCE
    if (argc == 5) {
        int route = atoi(argv[4]);
        if (route < 0 || route >= count) return 8;
        return resource_sample(route, !strcmp(argv[3], "energy"));
    }
    if (argc != 4 + count) return 8;
#endif
    if (strlen(argv[3]) != count || argv[3][0] != '1') return 5;
    int valid[count] = {0};
    // Warm up every variant and discard any mismatch with the untuned kernel.
    for (int k=0; k<count; ++k) {
        if (argv[3][k] != '1') continue;
#if defined(OSIR_SCAN) || defined(TYPED_I8I8)
        memset(y, k ? 0 : 255, n*sizeof(element));
#else
        for (int64_t i=0; i<n; ++i) y[i] = NAN;
#endif
        measure(k);
        valid[k] = 1;
#ifdef OSIR_DEVICE
        if (unavailable) {
            fprintf(stderr,"discarding %u%% GPU, device unavailable or CPU fallback\n",shares[k]);
            valid[k] = 0;
        }
#endif
#ifdef QUALITY
        if (k) { valid[k] = quality(k, ref); continue; }
#endif
        for (int64_t i=0; i<n; ++i) {
            if (k == 0) ref[i] = y[i];
#if defined(OSIR_SCAN) || defined(TYPED_I8I8)
            if (y[i] != ref[i])
#else
            if (!isfinite(y[i]) || y[i] != ref[i] || signbit(y[i]) != signbit(ref[i]))
#endif
                valid[k] = 0;
        }
    }
#ifdef OSIR_DEVICE
    for (int k=1; k<count; k++) {
        if (!valid[k]) fprintf(stderr, "incomplete device comparison for route %d\n", k);
    }
    expected = ref;
    checked_bytes = n*sizeof(element);
#endif
    if (!valid[0]) return 4;
#ifdef OSIR_GRAPH_PROFILE
    for (int k=1; k<count; ++k)
        if (!valid[k]) fprintf(stderr, "discarded graph kernel %d: output mismatch\n", k);
#endif
#ifdef OSIR_DISPATCH
    // Both fixed branches are controls, even for an unobserved partition.
    for (int k=1; k<count; ++k) if (!valid[k]) return 4;
#endif
#ifdef OSIR_GRAPH
    reps = 150000/WORK;
#else
    reps = 150000/(d*n);
#endif
    if (reps < 1) reps=1;
    if (reps > 128) reps=128;
#if defined(OSIR_COLD_SEQUENCE) || defined(OSIR_DEVICE)
    reps = 1;
#endif
    // A fixed rotation biases short, cache-resident layers.
    srand(123);
    int order[count];
    for (int i=0; i<count; ++i) order[i]=i;
#ifdef OSIR_P95
    // Time individual sequences: batching hides tail latency.
    reps = 1;
    enum { rounds = 31, rank = 29 };
#elif defined(OSIR_THROUGHPUT)
    enum { rounds = 31 };
#elif defined(OSIR_SCREEN_ROUNDS)
    enum { rounds = OSIR_SCREEN_ROUNDS, rank = rounds/2 };
#else
    enum { rounds = 9, rank = 4 };
#endif
#ifndef OSIR_RESOURCE
    double screen[count][rounds];
    for (int r=0; r<rounds; ++r) {
        for (int j=count-1; j>0; --j) {
            int k=rand()%(j+1), tmp=order[k];
            order[k]=order[j]; order[j]=tmp;
        }
        for (int j=0; j<count; ++j) {
            int k = order[j];
            if (valid[k]) screen[k][r] = timed_trial(k);
        }
    }
    int best=0;
#ifdef OSIR_CONTROL_COUNT
    int control=0;
#endif
    for (int k=0; k<count; ++k) {
        if (!valid[k]) continue;
#ifdef OSIR_THROUGHPUT
        if (mean_ns(screen[k], rounds) < mean_ns(screen[best], rounds)) best=k;
#else
        qsort(screen[k], rounds, sizeof(double), compare);
        if (screen[k][rank] < screen[best][rank]) best=k;
#endif
#ifdef OSIR_CONTROL_COUNT
        if (k < OSIR_CONTROL_COUNT) control=best;
#endif
    }
#ifdef OSIR_SERIAL_CONTROL
    // A brief slowdown can hide a competitive serial loop. Give it the
    // control slot if its lower quartile is close to the winning median.
    // Only the fresh median and p95 rounds below can accept either route.
    int single = -1;
    for (int k=0; k<OSIR_CONTROL_COUNT; ++k)
        if (valid[k] && workers[k]==1 && (single<0 || screen[k][rank] < screen[single][rank]))
            single=k;
    if (single>=0 && screen[single][rounds/4] <= 1.05 * screen[control][rank]) {
        control=single;
        // A warm pool masks dispatch cost against a competitive serial
        // loop. Time single calls in validation unless timer resolution
        // requires a batch. Keep the screen's batch for parallel splits.
        if (reps < 8) reps=1;
    }
#endif
#else
    int best = 0;
    for (int k=1; k<count; ++k)
        if (valid[k] && atof(argv[4+k]) < atof(argv[4+best])) best=k;
#endif
#ifdef OSIR_BALANCED_SPLITS
    // The top stage policy already has a validation slot. Even if it
    // wins the short screen, also measure the best distinct row split.
    int split = -1;
    for (int k=OSIR_CONTROL_COUNT; k<count; ++k) {
        if (!valid[k]) continue;
        if (split<0 || screen[k][rank] < screen[split][rank]) split=k;
    }
    if (split>=0) best=split;
    // Hot batches hide scheduler jitter on short calls. Prefer the
    // smallest competitive pool, always relative to the original winner.
    // A faster split with the same worker count wins the tie.
    const double fastest = screen[best][rank];
    for (int k=OSIR_CONTROL_COUNT; k<count; ++k) {
        if (!valid[k]) continue;
#ifdef OSIR_SMALL_SPLITS
        // Only a serial call eliminates dispatch. A smaller parallel
        // team still pays for it, so do not sacrifice 25% of throughput.
        if (screen[k][rank] > (workers[k] == 1 ? 1.25 : 1.05) * fastest) continue;
#else
        if (workers[k]!=1) continue;
        if (screen[k][rank] > 1.05 * fastest) continue;
#endif
        if (workers[k] < workers[best] ||
            (workers[k] == workers[best] && screen[k][rank] < screen[best][rank]))
            best=k;
    }
    // On mixed cores a whole quarter of a long job can be stranded on
    // one efficiency core. Allow the same body to compete in smaller
    // chunks, still subject to all three independent validation rounds.
    int peer = balanced[best];
#if defined(OSIR_MIXED_CORES) && !defined(OSIR_SMALL_SPLITS)
#define OSIR_PEER_LIMIT 1.25
#else
#define OSIR_PEER_LIMIT 1.05
#endif
    if (peer != best && valid[peer] && screen[peer][rank] <= screen[best][rank] * OSIR_PEER_LIMIT
#ifdef OSIR_SMALL_SPLITS
        && screen[peer][rank] <= 1.05 * fastest
#endif
    )
        best = peer;
#endif
    printf("%d",best);
    // New samples for validation. Never select by the screening times alone.
#if defined(OSIR_CONTROL_COUNT)
    // Keep the previous selector as a second control. Do not time a
    // repeated symbol twice or compare it against itself with noisy data.
    printf(" %d",control);
    int slots[] = {0, control!=0, 0};
    int trials = 1 + (control!=0);
    if (best==control) slots[2]=slots[1];
    else if (best!=0) slots[2]=trials++;
    int routes[]={0,control,best};
    if (!control) routes[1]=best;
#elif defined(OSIR_DISPATCH)
    // Interleave both fixed branches and the finalist on the same sequence.
    // If a fixed branch won the screen, measure it only once per trial.
    const int routes[] = {0, 1, best};
    int slots[] = {0,1,best>1 ? 2 : best};
    int trials = best > 1 ? 3 : 2;
#endif
#if defined(OSIR_CONTROL_COUNT) || defined(OSIR_DISPATCH)
#ifdef OSIR_MIXED_CORES
    // Distribute pairs over three disjoint samples so that a core
    // migration or frequency transition does not bias just one round.
    double samples[3][3][OSIR_TRIALS];
    for (int start=0; start<OSIR_TRIALS; start+=2) {
        for (int round=0; round<3; ++round) {
            double (*ns)[OSIR_TRIALS] = samples[round];
            int order3[] = {0, 1, 2};
            for (int i=start; i<start+2 && i<OSIR_TRIALS; ++i) {
#else
    for (int round=0; round<3; ++round) {
        double ns[3][OSIR_TRIALS];
        int order3[] = {0, 1, 2};
        for (int i=0; i<OSIR_TRIALS; ++i) {
#endif
#if defined(OSIR_SERIAL_CONTROL) || defined(OSIR_BALANCED_SPLITS)
            // After correctness checks each pair sees both orders. Rotate
            // destinations by route, not execution order, to avoid always
            // timing a short map on lines just written by another team.
            int reverse = i & 1;
#else
            int reverse = 0;
#endif
            if (!reverse) {
                for (int j=0; j<trials; ++j) order3[j]=j;
                for (int j=trials-1; j>0; --j) {
                    int k=rand()%(j+1), tmp=order3[k];
                    order3[k]=order3[j]; order3[j]=tmp;
                }
            }
            for (int j=0; j<trials; ++j) {
                int k=order3[reverse ? trials-1-j : j];
#if defined(OSIR_SERIAL_CONTROL) || defined(OSIR_BALANCED_SPLITS)
                element *dest = y;
                int pair = i/2 + round;
                if (reps < 8 && (((pair/2) % trials == k) ^ (pair & 1))) y = ref;
#endif
                ns[k][i] = timed_trial(routes[k]);
#if defined(OSIR_SERIAL_CONTROL) || defined(OSIR_BALANCED_SPLITS)
                y = dest;
#endif
            }
        }
#ifdef OSIR_MIXED_CORES
        }
    }
    for (int round=0; round<3; ++round) {
        double (*ns)[OSIR_TRIALS] = samples[round];
#endif
        for (int k=0; k<trials; ++k) qsort(ns[k], OSIR_TRIALS, sizeof(double), compare);
        for (int j=0; j<3; ++j) report(ns[slots[j]]);
    }
#else
    for (int round=0; round<3; ++round) {
        double ns[2][OSIR_TRIALS];
        for (int i=0; i<OSIR_TRIALS; ++i) {
            int first = rand()%2;
            for (int t=0; t<2; ++t) {
                int k = (first+t)%2;
                ns[k][i] = timed_trial(k ? best : 0);
            }
        }
        for (int k=0; k<2; ++k) {
            qsort(ns[k], OSIR_TRIALS, sizeof(double), compare);
            report(ns[k]);
        }
    }
#endif
    puts("");
    free(x); free(w); free(y); free(ref);
    return 0;
}
