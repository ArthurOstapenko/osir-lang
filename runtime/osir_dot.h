
#ifndef OSIR_RT_DOT_H
#define OSIR_RT_DOT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Return 0 after writing every row. On failure CPU recomputes the whole block.
// Input pointers are borrowed until return. No asynchronous access afterwards.
typedef int (*osir_dot_provider)(const float *query, const float *db, float *scores,
                                 uint64_t rows, uint64_t dim);
enum { OSIR_DOT_GPU = 1, OSIR_DOT_NPU = 2 };
// Returns -1 if busy or invalid. Pass NULL to disable a device.
int osir_rt_set_dot_device(int device, osir_dot_provider provider);
// Resident memory (--target=auto): the caller promises [ptr, ptr+bytes) stays unchanged
// except for ranges announced with osir_rt_residente_cambia. A GPU with its own memory
// copies it on first read and reuses it across calls. Call osir_rt_residente_suelta
// with the same ptr before freeing it. Returns -1 if empty or overlapping.
// osir_rt_residente_sube copies the region holding ptr right away: it returns -1 if it is not
// registered or does not fit in GPU memory. It would still work, but copied on every call.
// osir_rt_residente_ceros does the same for a new region the caller promises is all zeros: the
// GPU clears its copy and the host memory is neither read nor transferred.
// osir_rt_residentes_suben copies every registered region that is not on the GPU yet, and returns the
// bytes that did not fit. Call it with the weights registered and before allocating the rest of the memory.
int osir_rt_residente(const void *ptr, uint64_t bytes);
int osir_rt_residente_sube(const void *ptr);
int osir_rt_residente_ceros(const void *ptr);
uint64_t osir_rt_residentes_suben(void);
// Total registered payload per runtime, independent of GPU allocation overhead.
// Default UINT64_MAX. Reject a limit below current use without evicting data.
int osir_rt_residente_limite(uint64_t bytes);
// Releases the library-owned snapshot after synchronous device use.
void osir_rt_device_trim(void);
uint64_t osir_rt_residente_bytes(void);
void osir_rt_residente_cambia(const void *ptr, uint64_t bytes);
void osir_rt_residente_suelta(const void *ptr);
// Paged regions (CUDA with virtual memory): like osir_rt_residente, but the GPU copy is only an
// address range, and its memory comes in pages from a common pool. osir_rt_paginas grows the pool to
// `bytes` (or to what fits), stores the page size and how many pages are unused, and returns how
// many there are; 0 when unsupported. osir_rt_residente_ocupa must cover every byte before it is
// written, by the host or by the GPU: it adds the missing pages, with whatever they held, and gives the region its own copy of
// the shared ones; -1 when the pool is empty. osir_rt_residente_comparte makes the region at `a` see the pages of the one at `from`
// that lie whole within its first `bytes`, instead of its own, and returns how many bytes that is; the caller copies the rest.
// With `ring` (a multiple of the page size, at least half of `bytes`), bytes i and i + ring are the same on the GPU, and the
// caller has mapped them as the same in host memory too. osir_rt_residente_olvida drops what neither side has seen of the other's
// writes: nobody will read the old contents of the region at `ptr`.
uint64_t osir_rt_paginas(uint64_t bytes, uint64_t *page_bytes, uint64_t *unused);
int osir_rt_residente_paginas(const void *ptr, uint64_t bytes, uint64_t ring);
int osir_rt_residente_ocupa(const void *ptr, uint64_t bytes);
int64_t osir_rt_residente_comparte(const void *a, const void *from, uint64_t bytes);
void osir_rt_residente_olvida(const void *ptr);
// While set, parallel loops started by this thread stay on the CPU, so equal calls give equal bits:
// the automatic split between CPU and GPU follows the clock, and moves the order of `reassoc` sums.
// Work queued in a GPU batch is not affected. Returns the previous value.
int osir_rt_solo_cpu(int on);
// Between osir_rt_entorno(1) and osir_rt_entorno(0), which nest, parallel loops started by this thread read
// OSIR_GPU_PERCENT and the other settings of the split once instead of once per loop. The compiler emits the pair
// around the functions that start several loops, so a setting still takes effect on the next call.
void osir_rt_entorno(int on);
// The GPU used by parallel loops: name (truncated to cap, NUL-terminated) and free and total
// memory in bytes; 0 or empty when the driver does not report it. Returns -1 without a GPU.
int osir_rt_gpu(char *name, uint64_t cap, uint64_t *free_bytes, uint64_t *total_bytes);
#ifdef __cplusplus
}
#endif
#endif
