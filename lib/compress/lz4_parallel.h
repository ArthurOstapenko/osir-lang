#ifndef OSIR_LZ4_PARALLEL_H
#define OSIR_LZ4_PARALLEL_H

// Incluir después de la cabecera de lz4.osir generada con --threads=8.
// La biblioteca debe enlazar el runtime paralelo de OSIR.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
#include <atomic>
using osir_lz4_counter = std::atomic<int>;
extern "C" {
#else
#include <stdatomic.h>
typedef atomic_int osir_lz4_counter;
#endif

int64_t osir_rt_par_for_parts(int64_t, int64_t, int64_t,
    void (*)(int64_t, int64_t, int64_t, void*), void*);
void* osir_rt_scratch_alloc(int64_t bytes);
void osir_rt_scratch_free(void* p);
uint64_t lz4_compat_block(const uint8_t* src, int64_t src_len, uint16_t* tab, int64_t tab_len,
                          uint8_t* data, int64_t data_len);

enum {
    OSIR_LZ4_BLOCK = 65536,
    OSIR_LZ4_FAST_ENTRIES = 1024,
    OSIR_LZ4_ENTRIES = 4096,
    OSIR_LZ4_COMPAT_ENTRIES = 2048, /* 8192 posiciones de 16 bits en 2048 palabras de 64 */
    OSIR_LZ4_STRIDE = OSIR_LZ4_BLOCK + OSIR_LZ4_BLOCK / 255 + 16,
    OSIR_LZ4_BATCH = 64,
    OSIR_LZ4_LITERAL = OSIR_LZ4_BLOCK + 1 + (OSIR_LZ4_BLOCK + 240) / 255
};

typedef uint64_t (*osir_lz4_encoder)(const uint8_t*, int64_t, uint64_t*, int64_t, uint8_t*, int64_t);

struct osir_lz4_batch {
    const uint8_t* src;
    int64_t remaining;
    uint64_t* sizes;
    uint8_t* scratch;
    uint8_t* tables;
    size_t tab_stride;
    int count;
    int stride;
    int entries;
    osir_lz4_encoder encode;
    osir_lz4_counter* next;
};

struct osir_lz4_copy {
    const uint8_t* src;
    uint8_t* dst;
    const uint64_t* starts;
    const uint64_t* lens;
    int stride;
};

static inline void osir_lz4_copy_worker(int64_t first, int64_t end, int64_t part, void* context) {
    (void)part;
    struct osir_lz4_copy* cp = (struct osir_lz4_copy*)context;
    for (int64_t j = first; j < end; ++j) {
        memcpy(cp->dst + cp->starts[j], cp->src + j * cp->stride, (size_t)cp->lens[j]);
    }
}

static inline void osir_lz4_worker(int64_t first, int64_t end, int64_t part, void* context) {
    (void)first;
    (void)end;
    struct osir_lz4_batch* batch = (struct osir_lz4_batch*)context;
    int entries = batch->entries;
    uint64_t* tab = (uint64_t*)(batch->tables + (size_t)part * batch->tab_stride);
    // El contador solo reparte índices únicos; el pool sincroniza las salidas.
    for (;;) {
#ifdef __cplusplus
        int j = batch->next->fetch_add(1, std::memory_order_relaxed);
#else
        int j = atomic_fetch_add_explicit(batch->next, 1, memory_order_relaxed);
#endif
        if (j >= batch->count) break;
        int64_t offset = j * OSIR_LZ4_BLOCK;
        int64_t len = batch->remaining - offset;
        if (len > OSIR_LZ4_BLOCK) len = OSIR_LZ4_BLOCK;
        memset(tab, 0, (size_t)entries * sizeof(*tab));
        uint8_t* out = batch->scratch + j * batch->stride;
        batch->sizes[j] = batch->encode(batch->src + offset, len, tab, entries, out, batch->stride);
    }
}

// Mismos slices disjuntos y formato que lz4_encode. UINT64_MAX indica error;
// en ese caso se deben descartar ambas salidas, que pueden quedar parciales.
static inline uint64_t osir_lz4_encode_impl(const uint8_t* src, int64_t n, uint64_t* starts,
                                          int64_t nb, uint8_t* data, int64_t cap, int threads,
                                          osir_lz4_encoder encode, int entries) {
    const int fast = entries == OSIR_LZ4_FAST_ENTRIES;
    if (n < 0 || cap < 0 || threads < 1 || !starts || (!src && n) || (!data && cap) ||
        nb != (n ? 1 + (n - 1) / OSIR_LZ4_BLOCK : 1)) return UINT64_MAX;
    if (!n) return lz4_encode(src, n, starts, nb, data, cap);
    if (!cap) return UINT64_MAX;

    // Con un solo trabajador se conoce el inicio de cada bloque al terminar
    // el anterior. Escribir directamente si cabe incluso el peor caso.
    if (nb == 1 || threads == 1) {
        uint64_t* tab = (uint64_t*)osir_rt_scratch_alloc((int64_t)((size_t)entries * sizeof(*tab)));
        if (!tab) return UINT64_MAX;
        uint8_t* tmp = NULL;
        uint64_t total = 0;
        for (int64_t j = 0; j < nb; ++j) {
            int64_t offset = j * OSIR_LZ4_BLOCK;
            int64_t len = n - offset;
            if (len > OSIR_LZ4_BLOCK) len = OSIR_LZ4_BLOCK;
            int64_t bound = len + len / 255 + 16;
            int64_t room = cap - (int64_t)total;
            if (room < bound && !tmp) {
                tmp = (uint8_t*)osir_rt_scratch_alloc(OSIR_LZ4_STRIDE);
                if (!tmp) { total = UINT64_MAX; break; }
            }
            uint8_t* out = room < bound ? tmp : data + total;
            memset(tab, 0, (size_t)entries * sizeof(*tab));
            uint64_t size = encode(src + offset, len, tab, entries, out, bound);
            if (size > (uint64_t)room) {
                total = UINT64_MAX;
                break;
            }
            if (room < bound) memcpy(data + total, tmp, (size_t)size);
            starts[j] = total;
            total += size;
        }
        osir_rt_scratch_free(tmp);
        osir_rt_scratch_free(tab);
        if (!fast && total != UINT64_MAX && total < (uint64_t)cap)
            memset(data + total, 0, (size_t)(cap - total));
        return total;
    }

    // Reutilizar hasta 64 bloques y guardar las longitudes en starts hasta
    // que el pool termine. Cada trabajador escribe una zona distinta.
    int64_t slots = nb < OSIR_LZ4_BATCH ? nb : OSIR_LZ4_BATCH;
    int64_t max_workers = slots < threads ? slots : threads;
    size_t tab_bytes = (size_t)entries * sizeof(uint64_t);
    size_t tab_stride = (tab_bytes + 63) & ~(size_t)63;
    uint8_t* tables = (uint8_t*)osir_rt_scratch_alloc((int64_t)((size_t)max_workers * tab_stride));
    if (!tables) return UINT64_MAX;
    uint8_t* tmp = NULL;
    uint64_t total = 0;
    for (int64_t i = 0; i < nb; i += slots) {
        int64_t count = nb - i < slots ? nb - i : slots;
        int64_t offset = i * OSIR_LZ4_BLOCK;
        int64_t workers = count < threads ? count : threads;
#ifdef __cplusplus
        osir_lz4_counter next(0);
#else
        osir_lz4_counter next = 0;
#endif
        // Una coincidencia ahorra al menos un byte, suficiente para la
        // extensión extra al dividir los literales. Por ello, como máximo
        // se ocupa lo mismo que con una sola secuencia de literales.
        int direct = fast && (uint64_t)cap - total >= (uint64_t)count * OSIR_LZ4_LITERAL;
        if (!direct && !tmp) {
            tmp = (uint8_t*)osir_rt_scratch_alloc((int64_t)((size_t)slots * OSIR_LZ4_STRIDE));
            if (!tmp) {
                osir_rt_scratch_free(tables);
                return UINT64_MAX;
            }
        }
        uint8_t* scratch = direct ? data + total : tmp;
        int stride = direct ? OSIR_LZ4_LITERAL : OSIR_LZ4_STRIDE;
        struct osir_lz4_batch batch = {
            src + offset, n - offset, starts + i, scratch, tables, tab_stride, (int)count, stride, entries, encode, &next
        };
        osir_rt_par_for_parts(workers, threads, 1, osir_lz4_worker, &batch);
        if (next < count) {
            osir_rt_scratch_free(tmp);
            osir_rt_scratch_free(tables);
            return UINT64_MAX;
        }
        if (!direct) {
            uint64_t lens[OSIR_LZ4_BATCH];
            uint64_t batch_start = total;
            for (int64_t j = 0; j < count; ++j) {
                uint64_t size = starts[i + j];
                if (size > (uint64_t)stride || size > (uint64_t)cap - total) {
                    osir_rt_scratch_free(tmp);
                    osir_rt_scratch_free(tables);
                    return UINT64_MAX;
                }
                lens[j] = size;
                starts[i + j] = total;
                total += size;
            }
            uint64_t batch_bytes = total - batch_start;
            if (count >= 4 && threads > 1 && batch_bytes >= 65536) {
                struct osir_lz4_copy cp = { scratch, data, starts + i, lens, stride };
                osir_rt_par_for_parts(count, threads, 1, osir_lz4_copy_worker, &cp);
            } else {
                for (int64_t j = 0; j < count; ++j) {
                    memcpy(data + starts[i + j], scratch + j * stride, (size_t)lens[j]);
                }
            }
        } else {
            for (int64_t j = 0; j < count; ++j) {
                uint64_t size = starts[i + j];
                if (size > (uint64_t)stride || size > (uint64_t)cap - total) {
                    osir_rt_scratch_free(tmp);
                    osir_rt_scratch_free(tables);
                    return UINT64_MAX;
                }
                starts[i + j] = total;
                if (data + total != scratch + j * stride)
                    memmove(data + total, scratch + j * stride, (size_t)size);
                total += size;
            }
        }
    }
    osir_rt_scratch_free(tmp);
    osir_rt_scratch_free(tables);
    return total;
}

// Mismos bytes que lz4_encode y que LZ4_compress_default de liblz4 1.11.1 en cada bloque
// (lz4_compat_block, docs/07 §5.89-5.91).
static inline uint64_t lz4_encode_parallel(const uint8_t* src, int64_t n, uint64_t* starts,
                                          int64_t nb, uint8_t* data, int64_t cap, int threads);

// Selección anterior de coincidencias (lz4_encode_block: hash en cada posición, también dentro
// de las coincidencias). Mismo formato; los bytes son los de lz4_encode_phases.
static inline uint64_t lz4_encode_dense(const uint8_t* src, int64_t n, uint64_t* starts,
                                       int64_t nb, uint8_t* data, int64_t cap, int threads) {
    return osir_lz4_encode_impl(src, n, starts, nb, data, cap, threads, lz4_encode_block, OSIR_LZ4_ENTRIES);
}

// Prioriza velocidad. Puede producir más bytes que lz4_encode_parallel.
// Solo son válidos los bytes anteriores a la longitud devuelta.
static inline uint64_t lz4_encode_fast(const uint8_t* src, int64_t n, uint64_t* starts,
                                      int64_t nb, uint8_t* data, int64_t cap, int threads) {
    return osir_lz4_encode_impl(src, n, starts, nb, data, cap, threads, lz4_fast_block, OSIR_LZ4_FAST_ENTRIES);
}

// lz4_compat_block con la firma de osir_lz4_encoder: la tabla de 8192 posiciones de 16 bits
// ocupa OSIR_LZ4_COMPAT_ENTRIES palabras de 64.
static inline uint64_t osir_lz4_compat_adapter(const uint8_t* src, int64_t n, uint64_t* tab,
                                               int64_t entries, uint8_t* data, int64_t cap) {
    (void)entries;
    return lz4_compat_block(src, n, (uint16_t*)tab, 8192, data, cap);
}

static inline uint64_t lz4_encode_parallel(const uint8_t* src, int64_t n, uint64_t* starts,
                                          int64_t nb, uint8_t* data, int64_t cap, int threads) {
    return osir_lz4_encode_impl(src, n, starts, nb, data, cap, threads, osir_lz4_compat_adapter,
                                OSIR_LZ4_COMPAT_ENTRIES);
}

#ifdef __cplusplus
}
#endif
#endif
