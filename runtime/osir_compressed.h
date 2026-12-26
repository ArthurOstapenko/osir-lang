#ifndef OSIR_COMPRESSED_H
#define OSIR_COMPRESSED_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Opaque IDs are scoped to this runtime. Consume once after encoding on
// the same thread. Zero means no entry was admitted.
uint64_t osir_rt_compressed_last(void);
// Copy one compressed block. UINT64_MAX on eviction, bad index or short
// destination. No retained pointer escapes, even during concurrent eviction.
uint64_t osir_rt_compressed_block(uint64_t id, uint64_t block, uint8_t *dst, uint64_t capacity);
// Shared limit for compressed-only entries. Zero disables admission.
// All sizes include entry metadata and block indices, excluding allocator overhead.
void osir_rt_compressed_limit(uint64_t bytes);
uint64_t osir_rt_compressed_bytes(void);
uint64_t osir_rt_compressed_entries(void);
void osir_rt_compressed_drop(uint64_t id);
// Clear shared entries and the calling thread's optional with_input snapshot.
void osir_rt_compressed_trim(void);
#ifdef __cplusplus
}
#endif
#endif
