// Compara todas las filas, incluidos cambios de parámetros sin cambiar su dirección.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void kernel(const float *, int64_t, const float *, int64_t,
                    const float *, int64_t, const float *, int64_t,
                    const float *, int64_t, float *, int64_t);
extern kernel reference, prefix, edits;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e6*t.tv_sec + 1e-3*t.tv_nsec;
}
static int cmp(const void *a, const void *b) {
    return (*(const double*)a > *(const double*)b) - (*(const double*)a < *(const double*)b);
}
int main(void) {
    enum { M=1025, S=61 };
    static float x[M*4], w[17], bias[4], scale[4], shift[4], out[3][M*4];
    kernel *f[] = {reference,
#ifndef BASE
        prefix, edits,
#endif
    };
    int count = sizeof(f)/sizeof(*f);
    for (int i=0;i<4*M;i++) x[i]=(i%13-6)/8.f;
    for (int i=0;i<16;i++) w[i]=(i%7-3)/4.f;
    for (int i=0;i<4;i++) scale[i]=1;
    int rows[] = {0,1,7,128,1024,1025};
    for (int change=0;change<=1;change++) {
        for (size_t s=0;s<sizeof(rows)/sizeof(*rows);s++) {
            double times[3][S];
            int n=rows[s];
            for (int r=-5;r<S;r++) {
                if (n) x[n*4-1] += .125f;
                if (change) {
                    float *params[] = {w,bias,scale,shift};
                    params[(r+5)%4][(r+5)%3] += .0625f;
                }
                for (int i=0;i<count;i++) {
                    int j=(i+r+6)%count;
                    double start=now();
                    f[j](x,n*4,w,16,bias,4,scale,4,shift,4,out[j],n*4);
                    if (r>=0) times[j][r]=now()-start;
                }
                for (int j=1;j<count;j++) assert(!memcmp(out[0],out[j],n*4*sizeof(float)));
            }
            printf("%s %d",change ? "params" : "tail", n);
            for (int j=0;j<count;j++) {
                qsort(times[j],S,sizeof(double),cmp);
                printf(" %.2f/%.2f",times[j][30],times[j][57]);
            }
            puts("");
        }
    }
    for (int r=0;r<7;r++) {
        int n=(r%2?7:9)*4;
        if (r==1) w[0]=-0.f;
        if (r==2) w[0]=+0.f;
        if (r==3) shift[2]=INFINITY;
        if (r==4) shift[2]=NAN;
        if (r==5) shift[2]=0.f;
        for (int j=0;j<count;j++) {
            f[j](x,n,w,r==5?17:16,bias,4,scale,4,shift,4,out[j],n);
            assert(!memcmp(out[0],out[j],n*sizeof(float)));
        }
    }
}
