// Fixed-shape bank. All lengths are elements, including packed byte arrays.
// The caller has capped all products and checked the Q4 group widths.
#define MATRIX (TYPED_K*TYPED_N)
#define SLICE(t) const t*,int64_t

#if defined(TYPED_I8I8) || defined(TYPED_Q4GA8)
typedef int8_t input_type;
#else
typedef float input_type;
#endif

#if defined(TYPED_Q4G) || defined(TYPED_Q4GA8)
static uint8_t qs[MATRIX/2], sc[MATRIX/32], mn[MATRIX/32];
static float xs[TYPED_X/32], delta[MATRIX/256], minimum[MATRIX/256];
#define PACKED_ARGS xs+xi/32,nx/32,qs,MATRIX/2,sc,MATRIX/32,mn,MATRIX/32,delta,MATRIX/256,minimum,MATRIX/256
#define PACKED_PARAMS SLICE(float),SLICE(uint8_t),SLICE(uint8_t),SLICE(uint8_t),SLICE(float),SLICE(float)
#ifdef TYPED_Q4GA8
static float sx[TYPED_X/32];
typedef void Kernel(SLICE(int8_t),SLICE(float),PACKED_PARAMS,float*,int64_t);
#define TYPED_ARGS x+xi,nx,sx+xi/32,nx/32,PACKED_ARGS
#else
typedef void Kernel(SLICE(float),PACKED_PARAMS,float*,int64_t);
#define TYPED_ARGS x+xi,nx,PACKED_ARGS
#endif
#elif defined(TYPED_I8)
static int8_t matrix[MATRIX];
static float scales[TYPED_N];
typedef void Kernel(SLICE(float),SLICE(int8_t),SLICE(float),float*,int64_t);
#define TYPED_ARGS x+xi,nx,matrix,MATRIX,scales,TYPED_N
#else
#ifdef TYPED_I8I8
static int8_t matrix[MATRIX];
typedef void Kernel(SLICE(int8_t),SLICE(int8_t),int32_t*,int64_t);
#elif defined(TYPED_HALF)
static _Float16 matrix[MATRIX];
typedef void Kernel(SLICE(float),SLICE(_Float16),float*,int64_t);
#else
static uint16_t matrix[MATRIX];
typedef void Kernel(SLICE(float),SLICE(uint16_t),float*,int64_t);
#endif
#define TYPED_ARGS x+xi,nx,matrix,MATRIX
#endif

static void typed_init(input_type *inputs) {
    uint32_t rng=37;
#define NEXT() (rng=rng*1664525u+1013904223u)
#if defined(TYPED_I8I8) || defined(TYPED_Q4GA8)
    for (int i=0;i<TYPED_X;i++) inputs[i]=(int)(NEXT()>>24)-128;
#endif
#if defined(TYPED_Q4G) || defined(TYPED_Q4GA8)
    for (int i=0;i<MATRIX/2;i++) qs[i]=NEXT()>>24;
    for (int i=0;i<MATRIX/32;i++) {
        sc[i]=NEXT()>>26;
        mn[i]=NEXT()>>26;
    }
    for (int i=0;i<MATRIX/256;i++) {
        delta[i]=((NEXT()>>24)+1)*0x1p-16f;
        minimum[i]=((NEXT()>>24)+1)*0x1p-16f;
    }
    for (int i=0;i<TYPED_X/32;i++) {
        float sum=0;
        for (int j=0;j<32;j++) sum+=inputs[32*i+j];
#ifdef TYPED_Q4GA8
        sx[i]=((NEXT()>>24)+1)*0x1p-13f;
        sum*=sx[i];
#endif
        xs[i]=sum;
    }
#else
    for (int i=0;i<MATRIX;i++) {
#if defined(TYPED_HALF)
        matrix[i]=((int)(NEXT()>>24)-128)*0x1p-8f;
#elif defined(TYPED_BFLOAT)
        matrix[i]=(NEXT()>>31)<<15;
        matrix[i]|=0x3c00 | (NEXT()>>23);
#else
        matrix[i]=(int)(NEXT()>>24)-128;
#endif
    }
#ifdef TYPED_I8
    for (int i=0;i<TYPED_N;i++) scales[i]=((NEXT()>>24)+1)*0x1p-15f;
#endif
#endif
#undef NEXT
}
