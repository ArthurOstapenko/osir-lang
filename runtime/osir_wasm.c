// Soporte mínimo de OSIR en WebAssembly (`osirc build-lib --target=wasm32`):
// pila de memoria (`reserva`/`marca`/`vuelve`, `malloc`/`calloc`/`free`), `__multi3` (128 bits) y `f16`.
extern unsigned char __heap_base;
typedef struct bloque {
	struct bloque *antes;
	unsigned long base;
	int libre;
} bloque;
static unsigned long fin_pila;
static bloque *cima;

static unsigned long pila(void) {
	if (!fin_pila) fin_pila = (unsigned long)&__heap_base;
	return fin_pila;
}
__attribute__((export_name("reserva"))) void *malloc(unsigned long long n) {
	unsigned long base = pila();
	unsigned long long p = ((unsigned long long)base + sizeof(bloque) + 63) & ~63ull;
	unsigned long long hay = (unsigned long long)__builtin_wasm_memory_size(0) << 16;
	if (n > 0xffff0000ull || p + n > 0xffff0000ull) return 0;
	if (p + n > hay && __builtin_wasm_memory_grow(0, (unsigned long)((p + n - hay + 65535) >> 16)) == ~0ul) return 0;
	bloque *b = (bloque *)(unsigned long)p - 1;
	*b = (bloque){cima, base, 0};
	cima = b;
	fin_pila = (unsigned long)(p + n);
	return (void *)(unsigned long)p;
}
void free(void *p) {
	if (!p) return;
	((bloque *)p - 1)->libre = 1;
	for (; cima && cima->libre; cima = cima->antes) fin_pila = cima->base;
}
void *calloc(unsigned long long n, unsigned long long t) {
	unsigned long long total;
	if (__builtin_mul_overflow(n, t, &total)) return 0;
	unsigned char *p = malloc(total);
	if (p) __builtin_memset(p, 0, (unsigned long)total);
	return p;
}
__attribute__((export_name("marca"))) unsigned long marca(void) { return pila(); }
__attribute__((export_name("vuelve"))) void vuelve(unsigned long m) {
	cima = 0;
	fin_pila = m;
}

typedef union {
	__int128 t;
	struct { unsigned long long lo, hi; } s;
} doble;
__int128 __multi3(__int128 a, __int128 b) {
	const unsigned long long m = 0xffffffffull;
	doble x = {.t = a}, y = {.t = b}, r;
	unsigned long long bb = (x.s.lo & m) * (y.s.lo & m);
	unsigned long long ab = (x.s.lo >> 32) * (y.s.lo & m);
	unsigned long long ba = (x.s.lo & m) * (y.s.lo >> 32);
	unsigned long long medio = (bb >> 32) + (ab & m) + (ba & m);
	r.s.lo = (medio << 32) | (bb & m);
	r.s.hi = (x.s.lo >> 32) * (y.s.lo >> 32) + (ab >> 32) + (ba >> 32) + (medio >> 32) + x.s.hi * y.s.lo + x.s.lo * y.s.hi;
	return r.t;
}

// WebAssembly no tiene `f16`: LLVM llama aquí para cada conversión. Exactas y, al estrechar, al par más cercano; un NaN sale silencioso.
typedef union {
	float f;
	unsigned u;
} simple;
float __extendhfsf2(unsigned short h) {
	unsigned s = (unsigned)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
	if (e == 31) return (simple){.u = s | 0x7f800000 | (m ? 0x400000 | m << 13 : 0)}.f;
	if (e) return (simple){.u = s | (e + 112) << 23 | m << 13}.f;
	return (simple){.u = s | (simple){.f = (float)m * 0x1p-24f}.u}.f;
}
unsigned short __truncsfhf2(float f) {
	unsigned u = (simple){.f = f}.u, s = (u >> 16) & 0x8000, a = u & 0x7fffffff;
	if (a > 0x7f800000) return s | 0x7e00 | ((a >> 13) & 1023);
	if (a >= 0x477ff000) return s | 0x7c00;
	// Por debajo de 2^-14 la suma deja el redondeo al par en los últimos bits de 0,5 + x: la unidad ahí es 2^-24.
	if (a < 0x38800000) return s | ((simple){.f = (simple){.u = a}.f + 0.5f}.u - 0x3f000000);
	unsigned r = a - 0x38000000, m = r & 0x1fff, h = r >> 13;
	return s | (h + (m > 0x1000 || (m == 0x1000 && (h & 1))));
}
