// Native validation and alternating measurements for examples/reuse_partial.osir.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void kernel(const float *, int64_t, float *, int64_t);
extern kernel plain, changed_rows, appended, repeated, edited;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e6*t.tv_sec + 1e-3*t.tv_nsec;
}
static int cmp(const void *a,const void *b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x>y)-(x<y);
}
int main(void) {
    enum { N=32768, MAX=65568, S=61, K=5 };
    static float x[MAX], y[K][MAX];
    kernel *run[K]={plain, changed_rows, appended, repeated, edited};
    for (int i=0;i<MAX;i++) x[i]=(i%17-8)/4.f;
    const int sizes[]={0,32,64,32,96,65536,65568,64,0};
    for (size_t s=0;s<sizeof(sizes)/sizeof(*sizes);s++) {
        int n=sizes[s];
        x[0]=s%2 ? -0.f : 0.f;
        x[1]=INFINITY; x[2]=-INFINITY; x[3]=NAN;
        for(int k=0;k<K;k++) {
            run[k](x,n,y[k],n);
            for (int j=0;j<n;j++)
                assert((isnan(y[0][j]) && isnan(y[k][j])) ||
                       !memcmp(y[0]+j,y[k]+j,sizeof(float)));
        }
    }
    for(int i=0;i<4;i++) x[i]=i;
    for (int mode=0;mode<5;mode++) {
        double times[K][S];
        for(int r=-5;r<S;r++) {
            int n=N;
            if (mode==4) {
                int pos=32*((r+5)/2%31);
                if ((r+5)%2==0) {
                    memmove(x+pos+32,x+pos,(N-pos)*sizeof(float));
                    x[pos]=(float)r;
                    n+=32;
                } else {
                    memmove(x+pos,x+pos+32,(N-pos)*sizeof(float));
                }
            }
            if (mode==0) x[N-1]=-x[N-1];
            if (mode==1) x[((r+5)*97%1024)*32]+=0.125f;
            if (mode==2) x[0]=(float)((r+5)%4);
            if (mode==3) for(int j=0;j<N;j+=32) x[j]+=0.125f;
            for(int j=0;j<K;j++) {
                int k=(r+5+j)%K;
                double start=now();
                run[k](x,n,y[k],n);
                double usec=now()-start;
                if(r>=0) times[k][r]=usec;
            }
            for(int k=1;k<K;k++) assert(!memcmp(y[0],y[k],n*sizeof(float)));
        }
        printf("%s:",(const char*[]){"last","scattered","cycle","all","edit"}[mode]);
        for(int k=0;k<K;k++) {
            qsort(times[k],S,sizeof(double),cmp);
            printf(" %.2f/%.2f",times[k][30],times[k][57]);
        }
        puts("");
    }
}
