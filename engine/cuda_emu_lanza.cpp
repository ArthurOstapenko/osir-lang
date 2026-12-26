// Rejilla de engine/cuda_emu.py: lanza en la CPU un kernel CUDA compilado con
// `-DOSIR_CUDA_EMU`. Los kernels de un hilo por elemento corren en un bucle. Los de un
// warp por fila usan `lanes` hilos del sistema que duran todo el lanzamiento, con una
// barrera de verdad para `shfl`; las filas van una detrás de otra, porque la memoria
// compartida del emulador es una sola.

#include <barrier>
#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

extern "C" void osir_emu_set(unsigned gid, unsigned lid, unsigned tgid);
extern "C" void osir_emu_set_barrier(void (*)());

static std::barrier<>* g_barrera = nullptr;
static void espera() { g_barrera->arrive_and_wait(); }

// Todos los argumentos de un kernel son punteros.
template <size_t... I>
static void llama_n(void* fn, void* const* a, std::index_sequence<I...>) {
    using F = void (*)(decltype((void)I, (void*)nullptr)...);
    reinterpret_cast<F>(fn)(a[I]...);
}

template <size_t N>
static void llama(void* fn, void* const* a, size_t n) {
    if (n == N) {
        llama_n(fn, a, std::make_index_sequence<N>{});
    } else if constexpr (N > 1) {
        llama<N - 1>(fn, a, n);
    }
}

constexpr size_t MAX_ARGS = 64;

// `filas` elementos con lanes = 1, o `filas` warps de `lanes` hilos. 0 si va bien, 1 si el
// número de argumentos no se admite.
extern "C" int osir_emu_lanza(void* fn, void* const* args, size_t n, unsigned filas, unsigned lanes) {
    if (n == 0 || n > MAX_ARGS) return 1;
    if (lanes == 1) {
        for (unsigned gid = 0; gid < filas; ++gid) {
            osir_emu_set(gid, gid % 256, gid / 256);
            llama<MAX_ARGS>(fn, args, n);
        }
        return 0;
    }
    std::barrier<> barrera(lanes);
    g_barrera = &barrera;
    osir_emu_set_barrier(espera);
    std::vector<std::thread> hilos;
    for (unsigned lane = 0; lane < lanes; ++lane) {
        hilos.emplace_back([&, lane] {
            for (unsigned fila = 0; fila < filas; ++fila) {
                const unsigned gid = fila * lanes + lane;
                osir_emu_set(gid, gid % 256, gid / 256);
                llama<MAX_ARGS>(fn, args, n);
                barrera.arrive_and_wait();  // ningún hilo empieza la fila siguiente antes
            }
        });
    }
    for (auto& h : hilos) h.join();
    g_barrera = nullptr;
    return 0;
}
