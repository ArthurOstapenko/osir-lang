// GEMM signed i8 x i8 -> i32 con acumulación modular. El llamador conserva
// el bucle OSIR para CPU sin AMX, bordes y cualquier fallo de preparación.
#include <stdint.h>
#if defined(__linux__) && defined(__x86_64__) && defined(__AMX_TILE__) && defined(__AMX_INT8__)
#include <immintrin.h>
#include <cpuid.h>
extern long syscall(long, ...);

static int osir_amx_permission(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) ||
        !(d & (1u << 24)) || !(d & (1u << 25))) return 0;
    // Linux x86_64: arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA).
    return syscall(158L, 0x1023UL, 18UL) == 0;
}

static void osir_amx_tiles(const int8_t *x, const int8_t *w, int32_t *y,
                           uint64_t m, uint64_t k, uint64_t n, int8_t *panel) {
    // Paleta 1. Las tres teselas tienen 16 filas de 64 bytes.
    static const unsigned char cfg[64] __attribute__((aligned(64))) = {
        [0]=1, [16]=64, [18]=64, [20]=64, [48]=16, [49]=16, [50]=16
    };
    _tile_loadconfig(cfg);
    for (uint64_t col = 0; col < n; col += 16) {
        // B transpuesta en grupos de cuatro bytes, reutilizada por todas las filas.
        for (uint64_t p = 0; p < k; p += 4)
            for (unsigned j = 0; j < 16; ++j)
                __builtin_memcpy(panel + p*16 + j*4, w + (col+j)*k + p, 4);
        for (uint64_t row = 0; row < m; row += 16) {
            _tile_zero(0);
            for (uint64_t p = 0; p < k; p += 64) {
                _tile_loadd(1, x + row*k + p, k);
                _tile_loadd(2, panel + p*16, 64);
                _tile_dpbssd(0, 1, 2);
            }
            _tile_stored(0, y + row*n + col, n*4);
        }
    }
    _tile_release();
}
#endif

int osir_rt_amx_i8(const int8_t *x, uint64_t nx, const int8_t *w, uint64_t nw,
                   int32_t *y, uint64_t ny, uint64_t k, uint64_t n) {
#if defined(__linux__) && defined(__x86_64__) && defined(__AMX_TILE__) && defined(__AMX_INT8__)
    if (!k || !n || !ny || k%64 || n%16 || ny%n || (ny/n)%16 ||
        k > UINT32_MAX || n > UINT32_MAX || ny/n > nx/k || n > nw/k ||
        !osir_amx_permission()) return 0;
    int8_t *panel = __builtin_malloc(16*k);
    if (!panel) return 0;
    osir_amx_tiles(x, w, y, ny/n, k, n, panel);
    __builtin_free(panel);
    return 1;
#else
    (void)x; (void)nx; (void)w; (void)nw; (void)y; (void)ny; (void)k; (void)n;
    return 0;
#endif
}
