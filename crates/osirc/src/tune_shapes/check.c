// Validation driver only. Each handle is a complete module with its own
// runtime. Resolve symbols once, outside the timed interval.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

enum { N = 101, MAX_INPUTS = 66, MAX_STEPS = 64 };
struct step {
    void *fn[4];
    void (*invoke)(struct step *, int, void *);
    uint64_t len[MAX_INPUTS+1];
    void *arg[MAX_INPUTS];
    unsigned count, rows, gather, chained;
    float *out, *expected;
};
#include "calls.h"

static double ns(void) {
#ifdef __APPLE__
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9*t.tv_sec + t.tv_nsec;
#endif
}
static int compare(const void *x,const void *y) {
    double a=*(const double*)x, b=*(const double*)y;
    return (a>b)-(a<b);
}
static uint32_t seed;
static float value(void) {
    seed=1664525u*seed+1013904223u;
    return ((int32_t)(seed>>8)-8388608)/8388608.f;
}
static void fill(struct step *s) {
    for(unsigned a=s->chained;a<s->count;a++)
        for(size_t j=0;j<s->len[a];j++) {
            if(s->gather && a==1)
                ((uint32_t*)s->arg[a])[j]=(j/2+seed)%s->rows;
            else ((float*)s->arg[a])[j]=value();
        }
}
static void run(int k, int pos) {
    for(int i=0;i<STEPS;i++){
        struct step *s=steps+i;
        if(s->chained)s->arg[0]=steps[i-1].out+pos*16;
        s->invoke(s,k,s->out+pos*16);
    }
}
int main(int argc, char **argv) {
    if(argc < 4 || argc>6) return 1;
    int count=argc-2;
    void *lib[4];
    for(int k=0;k<count;k++){
        lib[k]=dlopen(argv[k+2],RTLD_NOW|RTLD_LOCAL);
        if(!lib[k]){fprintf(stderr,"%s\n",dlerror());return 2;}
    }
    for(int i=0;i<STEPS;i++){
        struct step *s=steps+i;
        for(int k=0;k<count;k++){
            s->fn[k]=dlsym(lib[k],names[i][k]);
            if(!s->fn[k]) return 3;
        }
        for(unsigned j=s->chained;j<s->count;j++)
            if(!(s->arg[j]=calloc(s->len[j],4))) return 4;
        if(!(s->out=calloc(s->len[s->count]+64,4)) ||
           !(s->expected=calloc(s->len[s->count],4))) return 4;
    }
    seed=strtoul(argv[1],NULL,10);
    if(!seed){
        uint64_t (*stat)(int)=dlsym(lib[0],"osir_program_stat");
        if(!stat)return 9;
        seed=823;
        for(int i=0;i<STEPS;i++)fill(steps+i);
        run(0,0);
        uint64_t warm=stat(0);
        run(0,1);
        printf("pool_entries=%llu retained_bytes=%llu peak_idle_bytes=%llu",
          (unsigned long long)(stat(0)-warm),(unsigned long long)stat(1),(unsigned long long)stat(2));
        return 0;
    }
    for(int round=0;round<3;round++){
        for(int i=0;i<STEPS;i++){
            struct step *s=steps+i;
            fill(s);
            if(s->chained)s->arg[0]=steps[i-1].expected;
            s->invoke(s,0,s->expected);
            for(size_t j=0;j<s->len[s->count];j++)
                if(!isfinite(s->expected[j])) return 5;
        }
        double t[4][N];
        for(int q=0;q<N+8;q++){
            for(int j=0;j<count;j++){
                int k=(q%2 ? count-1-j : j);
                int pos=(q/2+k+round)%4;
                for(int i=0;i<STEPS;i++){
                    struct step *s=steps+i;
                    memset(s->out,255,4*(s->len[s->count]+64));
                }
                double start=ns();
                for(int r=0;r<REPS;r++) run(k,pos);
                if(q>=8)t[k][q-8]=(ns()-start)/REPS;
                for(int i=0;i<STEPS;i++){
                    struct step *s=steps+i;
                    size_t n=s->len[s->count];
                    if(memcmp(s->expected,s->out+16*pos,4*n))return 6;
                    uint32_t *p=(uint32_t*)s->out;
                    if((pos && p[16*pos-1]!=UINT32_MAX)||p[16*pos+n]!=UINT32_MAX)return 7;
                }
            }
        }
        for(int k=0;k<count;k++){
            qsort(t[k],N,sizeof(double),compare);
            printf("%.4f %.4f ",t[k][N/2],t[k][95]);
        }
    }
    struct rusage u;
    if(getrusage(RUSAGE_SELF,&u))return 8;
    printf("%ld\n",u.ru_maxrss);
}
