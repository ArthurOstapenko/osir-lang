#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>

typedef void kernel(float*,int64_t,float*,int64_t);
extern kernel plain_prepare, cached_prepare;
#ifdef TILES
extern kernel tiled_prepare, tuned_prepare;
#endif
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
    enum { W=256*256, S=61 };
    kernel *run[]={plain_prepare,cached_prepare,
#ifdef TILES
        tiled_prepare,tuned_prepare,
#endif
    };
    enum { K=sizeof(run)/sizeof(*run) };
    static float w[2][W], y[K][W];
    for(int i=0;i<W;i++) w[0][i]=(i%31-15)/4.f;
    memcpy(w[1],w[0],sizeof(w[0]));
    for(int mode=0;mode<5;mode++) {
        double times[K][S];
        for(int r=-5;r<S;r++) {
            float *x=w[mode==1 && r%2!=0];
            if(mode==2) x[W-1]=(r%2==0)?0.f:-0.f;
            if(mode==3) x[(r+5)%16*4096 + (r+5)%256]+=.125f;
            if(mode==4) for(int j=0;j<W;j+=4096) x[j]+=.125f;
            memset(y,0xff,sizeof(y));
            for(int j=0;j<K;j++) {
                int k=(r+5+j)%K;
                double start=now();
                run[k](x,W,y[k],W);
                if(r>=0) times[k][r]=now()-start;
            }
            for(int j=1;j<K;j++) assert(!memcmp(y[0],y[j],sizeof(y[0])));
            for(int i=0;i<W;i++)
                assert(!memcmp(y[1]+i,x+((i/4096)*16+i%16)*256+(i/16)%256,sizeof(float)));
        }
        printf("%s:",(const char*[]){"same","copy","changed","rotate","all"}[mode]);
        for(int k=0;k<K;k++) {
            qsort(times[k],S,sizeof(double),cmp);
            printf(" %.2f/%.2f",times[k][30],times[k][57]);
        }
        puts("");
    }
    // Short output, complete panel, empty call and noncanonical NaN payload.
    uint32_t nan = 0x7fc00123;
    memcpy(w[0]+1,&nan,sizeof(nan));
    const int sizes[]={0,4096,4097,W,4095,W};
    for(size_t t=0;t<sizeof(sizes)/sizeof(*sizes);t++) {
        int n=sizes[t];
        memset(y,0xfe,sizeof(y));
        for(int j=0;j<K;j++) {
            run[j](w[0],n==4096 ? n : W,y[j],n);
            assert(!memcmp(y[0],y[j],sizeof(y[0])));
        }
    }
}
