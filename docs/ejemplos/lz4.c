// Comprime y descomprime con la biblioteca lz4 escrita en OSIR.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "liblz4osir.h"  // la escribe osirc build-lib

#include "../../lib/compress/lz4_parallel.h"

int main(void) {
    int64_t n = 1 << 20;
    uint8_t* src = malloc(n);
    for (int64_t i = 0; i < n; ++i) src[i] = (uint8_t)("osir compila "[i % 13] + (i / 4096) % 3);

    int64_t nb = n == 0 ? 1 : (n + 65535) / 65536;   // bloques de 64 KiB
    int64_t cap = n + n / 255 + 16 * nb;              // peor caso de LZ4
    uint64_t* starts = malloc(nb * sizeof *starts);
    uint8_t* data = malloc(cap);
    uint64_t m = lz4_encode_parallel(src, n, starts, nb, data, cap, 8);
    if (m == UINT64_MAX) { fprintf(stderr, "error de compresión\n"); return 1; }

    uint8_t* out = malloc(n);
    lz4_decode(starts, nb, data, (int64_t)m, out, n);
    printf("%lld bytes -> %llu bytes, %s\n", (long long)n, (unsigned long long)m,
           memcmp(src, out, n) == 0 ? "iguales" : "DISTINTOS");
    return 0;
}
