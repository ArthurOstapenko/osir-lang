// E/S de OSIR (spec/io.md): lo que llama el IR de `io.*`. Solo se enlaza en
// los módulos que usan `io.*`; los demás no cambian.
//
// Cada función da el código de error del sistema (`errno`) por `err` (0 si fue bien).

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/magic.h>
#include <sys/vfs.h>
#endif

#define OSIR_PATH_MAX 4096
#define OSIR_IO_SLOTS 64
#define OSIR_IO_MAX_WRITERS 8
#define OSIR_IO_DEFAULT_WRITERS 4
#define OSIR_IO_INLINE_NS 50000u

#define OSIR_IO_INLINE_BIT (1ULL << 63)
#define OSIR_IO_PWRITE_BIT (1ULL << 62)
#define OSIR_IO_HANDLE_MASK (~(OSIR_IO_INLINE_BIT | OSIR_IO_PWRITE_BIT))

#if defined(__aarch64__) && defined(__APPLE__)
#define OSIR_CACHELINE 128
#else
#define OSIR_CACHELINE 64
#endif

static size_t g_page_size;

static size_t osir_page_size(void) {
    size_t p = __atomic_load_n(&g_page_size, __ATOMIC_RELAXED);
    if (__builtin_expect(p == 0, 0)) {
        long s = sysconf(_SC_PAGESIZE);
        p = s > 0 ? (size_t)s : 4096u;
        __atomic_store_n(&g_page_size, p, __ATOMIC_RELAXED);
    }
    return p;
}

// Desde aquí, macOS da la memoria nueva alineada a página y a cero sin que se escriba.
#define OSIR_IO_LIMPIA (256u << 10)

// Memoria alineada a página y puesta a cero, para regiones que se pasan a `io.*`.
// Se libera con `free()`.
uint8_t *osir_io_alloc(int64_t bytes) {
    size_t n = bytes > 0 ? (size_t)bytes : 1u;
    void *p = NULL;
#if defined(__APPLE__)
    // Escribir los ceros tocaría todas las páginas, también las que no se vayan a usar.
    if (n >= OSIR_IO_LIMPIA) {
        p = calloc(1, n);
        if (p && ((uintptr_t)p & (osir_page_size() - 1)) == 0) return (uint8_t *)p;
        free(p);
        p = NULL;
    }
#endif
    if (posix_memalign(&p, osir_page_size(), n) != 0 || !p) return NULL;
    memset(p, 0, n);
    return (uint8_t *)p;
}

static int fd_file_size(int32_t fd, uint64_t *out, uint32_t *err) {
    struct stat st;
    if (fstat(fd, &st) == 0) {
        if (S_ISREG(st.st_mode)) {
            *out = st.st_size >= 0 ? (uint64_t)st.st_size : 0;
            *err = 0;
            return 0;
        }
    }
    off_t end = lseek(fd, 0, SEEK_END);
    if (end < 0) {
        *err = (uint32_t)errno;
        *out = 0;
        return -1;
    }
    *out = (uint64_t)end;
    *err = 0;
    return 0;
}

// Solo el productor (st<world>) consulta e invalida esta caché. Al alternar
// salidas, conservar varias entradas evita repetir fstat en cada bloque.
typedef struct {
    int32_t fd;
    int valid;
    int is_chr;
    int regular;
    int tty;
    // Qué hay detrás: dos descriptores del mismo terminal o fichero coinciden.
    dev_t dev;
    ino_t ino;
} fd_kind;

static fd_kind fd_cache[16];

static fd_kind *fd_entry(int32_t fd) {
    return &fd_cache[(uint32_t)fd % (sizeof fd_cache / sizeof fd_cache[0])];
}

static void forget_fd(int32_t fd) {
    fd_kind *entry = fd_entry(fd);
    if (entry->fd == fd) entry->valid = 0;
}

static fd_kind describe_fd(int32_t fd) {
    if (fd < 0) return (fd_kind){0};
    fd_kind *entry = fd_entry(fd);
    if (entry->valid && entry->fd == fd) return *entry;
    struct stat st;
    if (fstat(fd, &st) != 0) return (fd_kind){0};
    int chr = S_ISCHR(st.st_mode);
    *entry = (fd_kind){fd, 1, chr, S_ISREG(st.st_mode), chr && isatty(fd), st.st_dev, st.st_ino};
    return *entry;
}

// Ficheros abiertos para leer a los que falta decir al sistema que se leerán seguidos, por
// `fd % 16` y con uno de más. Se dice al leer: abrir y cerrar, o leer un fichero que cabe en
// una lectura corta, no lo necesita y se ahorra una llamada. Solo los toca el productor.
static int32_t unhinted[16];
// Lo que Linux adelanta sin pistas. A una lectura mayor ya le sirve la suya.
#define OSIR_IO_READAHEAD (128u << 10)

static int32_t *unhinted_entry(int32_t fd) {
    return &unhinted[(uint32_t)fd % (sizeof unhinted / sizeof unhinted[0])];
}

static void hint_sequential(int32_t fd) {
#if defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#elif defined(POSIX_FADV_SEQUENTIAL)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#else
    (void)fd;
#endif
}

// Da la pista que falte a `fd` si `now`.
static void hint_pending(int32_t fd, int now) {
    int32_t *entry = unhinted_entry(fd);
    if (__builtin_expect(fd >= 0 && *entry == fd + 1 && now, 0)) {
        *entry = 0;
        hint_sequential(fd);
    }
}

// Banderas de `io.open`:
//   0: lectura (con pista de lectura adelantada, que se da al leer)
//   1: escritura, crear o truncar
//   2: lectura/escritura, crear o truncar (para `io.map_out`)
//   3: escritura directa sin caché (F_NOCACHE en macOS, O_DIRECT en Linux con respaldo)
//   4: escritura exclusiva (O_EXCL, no sobrescribe)
//   5: escritura exclusiva sin caché (O_EXCL + F_NOCACHE/O_DIRECT)
//   6: lectura sin caché, para lo que no cabe en memoria: con ella estaría dos veces
int32_t osir_io_open(const uint8_t *path, int64_t len, uint32_t flags, uint32_t *err) {
    char buf[OSIR_PATH_MAX + 1];
    if (len < 0 || len > OSIR_PATH_MAX) {
        *err = ENAMETOOLONG;
        return -1;
    }
    memcpy(buf, path, (size_t)len);
    buf[len] = 0;
    if (memchr(buf, 0, (size_t)len)) {
        *err = EINVAL;
        return -1;
    }
    int of;
    switch (flags) {
    case 0: of = O_RDONLY | O_CLOEXEC; break;
    case 1: of = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC; break;
    case 2: of = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC; break;
    case 3:
        of = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC;
#ifdef O_DIRECT
        of |= O_DIRECT;
#endif
        break;
    case 4: of = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC; break;
    case 5:
        of = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC;
#ifdef O_DIRECT
        of |= O_DIRECT;
#endif
        break;
    case 6:
        of = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
        of |= O_DIRECT;
#endif
        break;
    default: *err = EINVAL; return -1;
    }
    int fd;
    do {
        fd = open(buf, of, 0644);
    } while (fd < 0 && errno == EINTR);
#ifdef O_DIRECT
    if (fd < 0 && (flags == 3 || flags >= 5) && errno == EINVAL) {
        of &= ~O_DIRECT;
        do {
            fd = open(buf, of, 0644);
        } while (fd < 0 && errno == EINTR);
    }
#endif
    if (fd < 0) {
        *err = (uint32_t)errno;
        return -1;
    }
    if (flags == 0) {
        int32_t *entry = unhinted_entry(fd);
        // El sitio era de otro fichero que aún no se ha leído: se queda con su pista.
        if (*entry && *entry != fd + 1) hint_sequential(*entry - 1);
        *entry = fd + 1;
    } else if (flags == 3 || flags >= 5) {
#if defined(F_NOCACHE)
        (void)fcntl(fd, F_NOCACHE, 1);
#endif
    }
    forget_fd(fd);
    *err = 0;
    return fd;
}

uint64_t osir_io_size(int32_t fd, uint32_t *err) {
    uint64_t n = 0;
    if (fd_file_size(fd, &n, err) < 0) return 0;
    return n;
}

uint32_t osir_io_preallocate(int32_t fd, uint64_t len) {
    if (len == 0) return 0;
    struct stat st;
    if (fstat(fd, &st) < 0) return (uint32_t)errno;
    if (!S_ISREG(st.st_mode)) return 0;
    uint64_t cur = st.st_size >= 0 ? (uint64_t)st.st_size : 0;
    if (cur >= len) return 0;
#ifdef F_PREALLOCATE
    uint64_t extra = len - cur;
    fstore_t store;
    memset(&store, 0, sizeof(store));
    store.fst_flags = F_ALLOCATECONTIG;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_offset = 0;
    store.fst_length = (off_t)extra;
    if (fcntl(fd, F_PREALLOCATE, &store) == -1) {
        store.fst_flags = F_ALLOCATEALL;
        if (fcntl(fd, F_PREALLOCATE, &store) == -1) {
            int e = errno;
            if (e == ENOTSUP || e == EINVAL || e == ENOTTY || e == EOPNOTSUPP) return 0;
            return (uint32_t)e;
        }
    }
    return 0;
#elif defined(__linux__)
    int r = fallocate(fd, FALLOC_FL_KEEP_SIZE, 0, (off_t)len);
    if (r < 0) {
        int e = errno;
        if (e == EOPNOTSUPP || e == ENOSYS || e == EINVAL) return 0;
        return (uint32_t)e;
    }
    return 0;
#else
    return 0;
#endif
}

// Bytes de solo lectura del fichero en [off, off + len). Si falla, un puntero válido y
// la longitud la deja en 0 el llamador. `len == 0` no proyecta nada.
static uint8_t osir_io_empty[1];

uint8_t *osir_io_map(int32_t fd, uint64_t off, uint64_t len, uint32_t *err) {
    *err = 0;
    if (len == 0) return osir_io_empty;
    uint64_t end = 0;
    if (fd_file_size(fd, &end, err) < 0) return osir_io_empty;
    if (off > end || len > end - off) {
        *err = EINVAL;
        return osir_io_empty;
    }
    hint_pending(fd, 1);
    size_t page = osir_page_size();
    uint64_t lead = off % (uint64_t)page;
    size_t map_len = (size_t)(len + lead);
    // Compartido, aunque solo se lea: con MAP_PRIVATE, macOS copia las páginas que se le dan a la GPU (los pesos de un modelo, dos veces en memoria).
    void *p = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, (off_t)(off - lead));
    if (p == MAP_FAILED) {
        *err = (uint32_t)errno;
        return osir_io_empty;
    }
#ifdef __linux__
    (void)madvise(p, map_len, MADV_SEQUENTIAL);
#ifdef MADV_HUGEPAGE
    if (map_len >= (2u << 20)) (void)madvise(p, map_len, MADV_HUGEPAGE);
#endif
#else
    // En macOS, MADV_WILLNEED bloquea ~36-40 ms en 600 MB dentro de madvise(); MADV_SEQUENTIAL evita ese stall.
    (void)madvise(p, map_len, MADV_SEQUENTIAL);
#endif
    return (uint8_t *)p + lead;
}

uint8_t *osir_io_map_out(int32_t fd, uint64_t off, uint64_t len, uint32_t *err) {
    *err = 0;
    if (len == 0) return osir_io_empty;
    if (off > UINT64_MAX - len) {
        *err = EINVAL;
        return osir_io_empty;
    }
    uint64_t need = off + len;
    struct stat st;
    if (fstat(fd, &st) < 0) {
        *err = (uint32_t)errno;
        return osir_io_empty;
    }
    uint64_t cur = st.st_size >= 0 ? (uint64_t)st.st_size : 0;
    if (cur < need) {
        int r;
        do {
            r = ftruncate(fd, (off_t)need);
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            *err = (uint32_t)errno;
            return osir_io_empty;
        }
    }
    size_t page = osir_page_size();
    uint64_t lead = off % (uint64_t)page;
    size_t map_len = (size_t)(len + lead);
    int flags = MAP_SHARED;
#ifdef __linux__
    // Un fichero en memoria que ya tiene todos sus bloques: apuntarlos de una vez ahorra un fallo
    // por página (2,2×). En los demás se reservaría lo que quizá no se escriba, y en un disco no
    // se gana.
    struct statfs fs;
    if ((uint64_t)st.st_blocks * 512 >= need && fstatfs(fd, &fs) == 0 && fs.f_type == TMPFS_MAGIC) flags |= MAP_POPULATE;
#endif
    void *p = mmap(NULL, map_len, PROT_READ | PROT_WRITE, flags, fd, (off_t)(off - lead));
    if (p == MAP_FAILED) {
        *err = (uint32_t)errno;
        return osir_io_empty;
    }
#ifdef MADV_HUGEPAGE
    if (map_len >= (2u << 20)) (void)madvise(p, map_len, MADV_HUGEPAGE);
#endif
    return (uint8_t *)p + lead;
}

void osir_io_unmap(uint8_t *p, uint64_t len) {
    if (len == 0 || p == osir_io_empty) return;
    size_t page = osir_page_size();
    uintptr_t lead = (uintptr_t)p % (uintptr_t)page;
    munmap(p - lead, (size_t)(len + lead));
}

// --- Operaciones de lectura y escritura de bajo nivel ---

// Tras un EAGAIN de un descriptor sin bloqueo (los de `io.accept`, o una consola que otro programa
// dejó así), espera a que se pueda seguir. Con otro error da 0.
static int wait_again(int32_t fd, short what) {
    if (errno != EAGAIN && errno != EWOULDBLOCK) return 0;
    struct pollfd p = {fd, what, 0};
    return poll(&p, 1, -1) >= 0 || errno == EINTR;
}

static uint64_t write_all(int32_t fd, const uint8_t *buf, uint64_t len, uint32_t *err) {
    uint64_t done = 0;
    while (done < len) {
        uint64_t chunk = len - done;
        if (chunk > (1u << 30)) chunk = 1u << 30;
        ssize_t n = write(fd, buf + done, (size_t)chunk);
        if (n < 0) {
            if (errno == EINTR || wait_again(fd, POLLOUT)) continue;
#ifdef O_DIRECT
            if (errno == EINVAL) {
                int fl = fcntl(fd, F_GETFL);
                if (fl >= 0 && (fl & O_DIRECT) && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
            }
#endif
            *err = (uint32_t)errno;
            return done;
        }
        done += (uint64_t)n;
    }
    *err = 0;
    return done;
}

static uint64_t pwrite_all(int32_t fd, const uint8_t *buf, uint64_t len, uint64_t off, uint32_t *err) {
    uint64_t done = 0;
    while (done < len) {
        uint64_t chunk = len - done;
        if (chunk > (1u << 30)) chunk = 1u << 30;
        ssize_t n = pwrite(fd, buf + done, (size_t)chunk, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
#ifdef O_DIRECT
            if (errno == EINVAL) {
                int fl = fcntl(fd, F_GETFL);
                if (fl >= 0 && (fl & O_DIRECT) && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
            }
#endif
            *err = (uint32_t)errno;
            return done;
        }
        done += (uint64_t)n;
    }
    *err = 0;
    return done;
}

static uint64_t pread_all(int32_t fd, uint8_t *buf, uint64_t len, uint64_t off, uint32_t *err) {
    uint64_t done = 0;
    int seq = 0;
    while (done < len) {
        uint64_t chunk = len - done;
        if (chunk > (1u << 30)) chunk = 1u << 30;
        ssize_t n = seq
            ? read(fd, buf + done, (size_t)chunk)
            : pread(fd, buf + done, (size_t)chunk, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            /* Un terminal da ESPIPE en Linux y ENXIO en macOS. */
            if (!seq && (errno == ESPIPE || (errno == ENXIO && isatty(fd)))) {
                seq = 1;
                continue;
            }
            if (seq && wait_again(fd, POLLIN)) continue;
#ifdef O_DIRECT
            if (errno == EINVAL) {
                int fl = fcntl(fd, F_GETFL);
                if (fl >= 0 && (fl & O_DIRECT) && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
            }
#endif
            *err = (uint32_t)errno;
            return done;
        }
        if (n == 0) break;
        done += (uint64_t)n;
    }
    *err = 0;
    return done;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// --- Estructuras de colas sin cerrojo en la ruta rápida (Dekker, como osir_rt.c) ---

typedef struct {
    _Alignas(OSIR_CACHELINE) uint64_t seq;            // encargo que ocupa el puesto (0: libre)
    int32_t fd;
    const uint8_t *buf;
    uint64_t off;
    uint64_t len;
    uint64_t done;
    uint32_t err;
    int finished;
    int regular;
} osir_io_slot;

// Puestos para escrituras inline (0 mutex, 0 broadcasts; mismo hilo productor/consumidor).
static osir_io_slot inline_slots[OSIR_IO_SLOTS];
static uint64_t inline_seq = 1;

// Cola SPSC para `io.write_start` (en orden).
static osir_io_slot wr_slots[OSIR_IO_SLOTS];

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_seq;
    int writer_started;
} wr_prod = { .next_seq = 1, .writer_started = 0 };

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_run;
    int writer_sleeping;
    // Inicializado al umbral para que el primer trozo de un fichero real vaya al hilo.
    uint64_t last_write_ns;
    int32_t last_write_fd;
} wr_cons = { .next_run = 1, .writer_sleeping = 0, .last_write_ns = OSIR_IO_INLINE_NS, .last_write_fd = -1 };

// Cola SPMC para `io.pwrite_start` (posicionales en paralelo).
static osir_io_slot pw_slots[OSIR_IO_SLOTS];

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_seq;
    int workers_started;
    int worker_count;
} pw_prod = { .next_seq = 1, .workers_started = 0, .worker_count = 0 };

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_run;
    int sleepers;
} pw_cons = { .next_run = 1, .sleepers = 0 };

// Estado compartido de espera para todas las escrituras pendientes (SPSC + pwrite).
_Alignas(OSIR_CACHELINE) static struct {
    uint64_t io_pending;
    int done_waiters;
    int slot_waiters;
} wr_sync;

static pthread_mutex_t wr_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wr_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pw_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t wr_done = PTHREAD_COND_INITIALIZER;

static uint64_t timed_write(int32_t fd, const uint8_t *buf, uint64_t len, uint32_t *err) {
    if (len < 65536u) return write_all(fd, buf, len, err);
    uint64_t t0 = now_ns();
    uint64_t done = write_all(fd, buf, len, err);
    uint64_t dt = now_ns() - t0;
    __atomic_store_n(&wr_cons.last_write_fd, fd, __ATOMIC_RELAXED);
    __atomic_store_n(&wr_cons.last_write_ns, dt ? dt : 1u, __ATOMIC_RELAXED);
    return done;
}

static uint64_t store_inline_write(const uint8_t *buf, uint64_t done, uint32_t err) {
    uint64_t seq = inline_seq++;
    uint64_t h = seq | OSIR_IO_INLINE_BIT;
    osir_io_slot *sl = &inline_slots[seq % OSIR_IO_SLOTS];
    sl->seq = h;
    sl->buf = buf;
    sl->done = done;
    sl->err = err;
    sl->finished = 1;
    return h;
}

static void finish_write_slot(osir_io_slot *sl, uint64_t done, uint32_t err) {
    sl->done = done;
    sl->err = err;
    __atomic_sub_fetch(&wr_sync.io_pending, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&sl->finished, 1, __ATOMIC_SEQ_CST);
    if (__builtin_expect(__atomic_load_n(&wr_sync.done_waiters, __ATOMIC_SEQ_CST) > 0, 0)) {
        pthread_mutex_lock(&wr_mu);
        pthread_cond_broadcast(&wr_done);
        pthread_mutex_unlock(&wr_mu);
    }
}

// Solo agrupar encargos ya publicados de un fichero regular. Una tubería
// puede necesitar que el primer wait termine para poder consumir el segundo.
static unsigned write_batch(uint64_t r, uint64_t available, int32_t fd) {
    struct iovec vec[16]; // mínimo POSIX para IOV_MAX
    unsigned count = 0;
    while (count < 16 && count < available) {
        osir_io_slot *sl = &wr_slots[(r + count) % OSIR_IO_SLOTS];
        if (sl->fd != fd || sl->len > 32768 || !sl->buf) break;
        vec[count++] = (struct iovec){(void *)sl->buf, (size_t)sl->len};
    }
    if (count < 2) return 0;
    ssize_t n;
    do {
        n = writev(fd, vec, (int)count);
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
#ifdef O_DIRECT
        // write_all gestiona EINVAL y el respaldo sin O_DIRECT.
        if (errno == EINVAL) return 0;
#endif
        finish_write_slot(&wr_slots[r % OSIR_IO_SLOTS], 0, (uint32_t)errno);
        return 1;
    }
    // Tras publicar finished, el productor puede reutilizar tanto el puesto
    // como su memoria. Solo se vuelve a consultar el vector local.
    unsigned i = 0;
    while (i < count && (size_t)n >= vec[i].iov_len) {
        n -= (ssize_t)vec[i].iov_len;
        finish_write_slot(&wr_slots[(r + i) % OSIR_IO_SLOTS], vec[i].iov_len, 0);
        ++i;
    }
    if (n > 0) {
        uint32_t err;
        uint64_t done = write_all(fd, (const uint8_t *)vec[i].iov_base + n,
                                  vec[i].iov_len - (size_t)n, &err);
        finish_write_slot(&wr_slots[(r + i) % OSIR_IO_SLOTS], (uint64_t)n + done, err);
        ++i;
    }
    return i;
}

// --- Escritura sin espera: `io.post` e `io.flush` ---
//
// El texto se copia a un anillo y lo escribe el hilo de `io.write_start`, en orden con sus
// encargos, en un puesto con `buf` nulo. Mientras el hilo no lo reclama, lo que llega detrás
// para el mismo descriptor alarga ese puesto en vez de ocupar otro: con el terminal parado,
// mil líneas ocupan un puesto y salen en una escritura.
#define OSIR_POST_CAP (1u << 20)
#define OSIR_POST_CHUNK (64u << 10)

_Alignas(OSIR_CACHELINE) static struct {
    uint8_t *ring;
    uint64_t head;      // bytes encargados desde el principio
    uint64_t last_seq;  // último puesto propio, para alargarlo
    int32_t last_fd;
    uint32_t errs;      // descriptores con un error sin recoger; casi siempre 0
    uint32_t errs_cap;
} post_prod;

_Alignas(OSIR_CACHELINE) static uint64_t post_tail;  // bytes ya escritos; los pone el hilo
static uint64_t post_state[OSIR_IO_SLOTS];           // dónde acaba en el anillo << 1 | reclamado
static uint64_t posts_pending;

// Los errores sin recoger, uno por descriptor. El hilo los apunta y el productor los recoge; el
// cerrojo solo se toma cuando hay alguno. Hace sitio el productor, antes de encargar, para que
// el hilo no pueda quedarse sin memoria con un error en la mano.
static struct { int32_t fd; uint32_t err; } *post_errs;
static pthread_mutex_t post_errs_mu = PTHREAD_MUTEX_INITIALIZER;

static uint32_t take_post_err(int32_t fd) {
    if (__builtin_expect(__atomic_load_n(&post_prod.errs, __ATOMIC_ACQUIRE) == 0, 1)) return 0;
    uint32_t err = 0;
    pthread_mutex_lock(&post_errs_mu);
    uint32_t n = post_prod.errs;
    for (uint32_t i = 0; i < n; i++) {
        if (post_errs[i].fd != fd) continue;
        err = post_errs[i].err;
        post_errs[i] = post_errs[n - 1];
        __atomic_store_n(&post_prod.errs, n - 1, __ATOMIC_RELEASE);
        break;
    }
    pthread_mutex_unlock(&post_errs_mu);
    return err;
}

static void put_post_err(int32_t fd, uint32_t err) {
    pthread_mutex_lock(&post_errs_mu);
    uint32_t i = 0, n = post_prod.errs;
    while (i < n && post_errs[i].fd != fd) i++;
    post_errs[i].fd = fd;
    post_errs[i].err = err;
    if (i == n) __atomic_store_n(&post_prod.errs, n + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&post_errs_mu);
}

// Cada puesto pendiente puede dejar un error más: con `errs + OSIR_IO_SLOTS` sitios caben todos.
static int room_for_errs(void) {
    if (__atomic_load_n(&post_prod.errs, __ATOMIC_RELAXED) + OSIR_IO_SLOTS <= post_prod.errs_cap) return 1;
    pthread_mutex_lock(&post_errs_mu);
    uint32_t cap = post_prod.errs_cap * 2 + 2 * OSIR_IO_SLOTS;
    void *p = realloc(post_errs, cap * sizeof *post_errs);
    if (p) {
        post_errs = p;
        post_prod.errs_cap = cap;
    }
    pthread_mutex_unlock(&post_errs_mu);
    return p != NULL;
}

static void write_post(osir_io_slot *sl, uint64_t r) {
    int32_t fd = sl->fd;
    uint64_t end = __atomic_fetch_or(&post_state[r % OSIR_IO_SLOTS], 1, __ATOMIC_ACQ_REL) >> 1;
    uint32_t err = 0;
    for (uint64_t at = post_tail; at < end;) {
        uint64_t i = at % OSIR_POST_CAP, n = end - at;
        if (n > OSIR_POST_CAP - i) n = OSIR_POST_CAP - i;
        if (n > OSIR_POST_CHUNK) n = OSIR_POST_CHUNK;
        // Tras un error, el resto del puesto se descarta.
        if (!err) write_all(fd, post_prod.ring + i, n, &err);
        at += n;
        __atomic_store_n(&post_tail, at, __ATOMIC_RELEASE);
    }
    if (err) put_post_err(fd, err);
    __atomic_store_n(&wr_cons.next_run, r + 1, __ATOMIC_RELEASE);
    __atomic_store_n(&sl->seq, 0, __ATOMIC_SEQ_CST);
    __atomic_sub_fetch(&posts_pending, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&wr_sync.done_waiters, __ATOMIC_SEQ_CST) > 0
        || __atomic_load_n(&wr_sync.slot_waiters, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&wr_mu);
        pthread_cond_broadcast(&wr_done);
        pthread_mutex_unlock(&wr_mu);
    }
}

static void *writer_thread(void *arg) {
    (void)arg;
    for (;;) {
        uint64_t r = wr_cons.next_run;
        uint64_t s = __atomic_load_n(&wr_prod.next_seq, __ATOMIC_ACQUIRE);
        if (r == s) {
            pthread_mutex_lock(&wr_mu);
            __atomic_store_n(&wr_cons.writer_sleeping, 1, __ATOMIC_SEQ_CST);
            s = __atomic_load_n(&wr_prod.next_seq, __ATOMIC_SEQ_CST);
            if (r == s) {
                pthread_cond_wait(&wr_work, &wr_mu);
            }
            __atomic_store_n(&wr_cons.writer_sleeping, 0, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&wr_mu);
            continue;
        }
        osir_io_slot *sl = &wr_slots[r % OSIR_IO_SLOTS];
        int32_t fd = sl->fd;
        const uint8_t *buf = sl->buf;
        uint64_t len = sl->len;
        uint32_t err;
        if (!buf) {
            write_post(sl, r);
            continue;
        }
        if (s - r > 1 && sl->regular && len <= 32768) {
            unsigned used = write_batch(r, s - r, fd);
            if (used) {
                __atomic_store_n(&wr_cons.next_run, r + used, __ATOMIC_RELEASE);
                continue;
            }
        }
        uint64_t done = timed_write(fd, buf, len, &err);
        __atomic_store_n(&wr_cons.next_run, r + 1, __ATOMIC_RELEASE);
        finish_write_slot(sl, done, err);
    }
    return NULL;
}

static void *pwriter_thread(void *arg) {
    (void)arg;
    for (;;) {
        uint64_t r = __atomic_load_n(&pw_cons.next_run, __ATOMIC_ACQUIRE);
        uint64_t s = __atomic_load_n(&pw_prod.next_seq, __ATOMIC_ACQUIRE);
        if (r >= s) {
            pthread_mutex_lock(&wr_mu);
            __atomic_add_fetch(&pw_cons.sleepers, 1, __ATOMIC_SEQ_CST);
            r = __atomic_load_n(&pw_cons.next_run, __ATOMIC_SEQ_CST);
            s = __atomic_load_n(&pw_prod.next_seq, __ATOMIC_SEQ_CST);
            if (r >= s) {
                pthread_cond_wait(&pw_work, &wr_mu);
            }
            __atomic_sub_fetch(&pw_cons.sleepers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&wr_mu);
            continue;
        }
        if (!__atomic_compare_exchange_n(&pw_cons.next_run, &r, r + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            continue;
        }
        osir_io_slot *sl = &pw_slots[r % OSIR_IO_SLOTS];
        int32_t fd = sl->fd;
        const uint8_t *buf = sl->buf;
        uint64_t off = sl->off;
        uint64_t len = sl->len;
        uint32_t err;
        uint64_t done = pwrite_all(fd, buf, len, off, &err);
        finish_write_slot(sl, done, err);
    }
    return NULL;
}

static int chosen_writer_count(void) {
    const char *env = getenv("OSIR_IO_WRITERS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v >= 1 && v <= OSIR_IO_MAX_WRITERS) return v;
    }
    return OSIR_IO_DEFAULT_WRITERS;
}

static void start_writer_if_needed(void) {
    if (__builtin_expect(!wr_prod.writer_started, 0)) {
        pthread_t t;
        if (pthread_create(&t, NULL, writer_thread, NULL) != 0) __builtin_trap();
        pthread_detach(t);
        wr_prod.writer_started = 1;
    }
}

static void start_pwriters_if_needed(void) {
    if (__builtin_expect(!pw_prod.workers_started, 0)) {
        int n = chosen_writer_count();
        for (int i = 0; i < n; i++) {
            pthread_t t;
            if (pthread_create(&t, NULL, pwriter_thread, NULL) != 0) __builtin_trap();
            pthread_detach(t);
        }
        pw_prod.worker_count = n;
        pw_prod.workers_started = 1;
    }
}

static void wake_writer(void) {
    if (__atomic_load_n(&wr_cons.writer_sleeping, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&wr_mu);
        pthread_cond_signal(&wr_work);
        pthread_mutex_unlock(&wr_mu);
    }
}

uint64_t osir_io_write_start(int32_t fd, const uint8_t *buf, uint64_t len) {
    if (len == 0) {
        return store_inline_write(buf, 0, 0);
    }
    int pending_zero = (__atomic_load_n(&wr_sync.io_pending, __ATOMIC_ACQUIRE) == 0)
        && __atomic_load_n(&posts_pending, __ATOMIC_ACQUIRE) == 0;
    fd_kind to = describe_fd(fd);
    // Un terminal también es un dispositivo de caracteres, pero puede estar parado: va al hilo.
    if (pending_zero && !to.tty) {
        int chr = to.is_chr;
        int tiny_cold = (len <= 32768u && !wr_prod.writer_started);
        int fast_fd = (__atomic_load_n(&wr_cons.last_write_fd, __ATOMIC_RELAXED) == fd
            && __atomic_load_n(&wr_cons.last_write_ns, __ATOMIC_RELAXED) < OSIR_IO_INLINE_NS);
        if (chr || tiny_cold || fast_fd) {
            uint32_t err;
            uint64_t done = chr ? write_all(fd, buf, len, &err) : timed_write(fd, buf, len, &err);
            return store_inline_write(buf, done, err);
        }
    }
    start_writer_if_needed();
    uint64_t seq = wr_prod.next_seq;
    osir_io_slot *sl = &wr_slots[seq % OSIR_IO_SLOTS];
    if (__builtin_expect(__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != 0, 0)) {
        pthread_mutex_lock(&wr_mu);
        __atomic_add_fetch(&wr_sync.slot_waiters, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&sl->seq, __ATOMIC_SEQ_CST) != 0) {
            pthread_cond_wait(&wr_done, &wr_mu);
        }
        __atomic_sub_fetch(&wr_sync.slot_waiters, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&wr_mu);
    }
    sl->fd = fd;
    sl->buf = buf;
    // El productor ya clasificó el descriptor al arrancar la cola.
    // Si hay una colisión de caché, evitar un fstat extra y escribir en serie.
    const fd_kind *kind = fd_entry(fd);
    sl->regular = kind->valid && kind->fd == fd && kind->regular;
    sl->off = 0;
    sl->len = len;
    sl->done = 0;
    sl->err = 0;
    sl->finished = 0;
    __atomic_store_n(&sl->seq, seq, __ATOMIC_RELEASE);
    __atomic_add_fetch(&wr_sync.io_pending, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&wr_prod.next_seq, seq + 1, __ATOMIC_SEQ_CST);
    wake_writer();
    return seq;
}

// Copia el mensaje y vuelve sin esperar a nadie: `len` si ha entrado y 0 si no cabe. Nunca entra
// a medias, para que una consola parada pierda líneas y no trozos. El error es el de un encargo
// anterior.
uint64_t osir_io_post(int32_t fd, const uint8_t *buf, uint64_t len, uint32_t *err) {
    *err = 0;
    // Sin errores pendientes, el sitio del principio basta para todos los puestos.
    if (__builtin_expect(__atomic_load_n(&post_prod.errs, __ATOMIC_ACQUIRE) != 0, 0)) {
        *err = take_post_err(fd);
        if (!*err && !room_for_errs()) *err = ENOMEM;
    }
    if (!*err && len > OSIR_POST_CAP) *err = EMSGSIZE;
    if (*err || len == 0) return 0;
    if (__builtin_expect(!post_prod.ring, 0)) {
        if (!room_for_errs() || !(post_prod.ring = malloc(OSIR_POST_CAP))) {
            *err = ENOMEM;
            return 0;
        }
        start_writer_if_needed();
    }
    uint64_t head = post_prod.head;
    uint64_t room = OSIR_POST_CAP - (head - __atomic_load_n(&post_tail, __ATOMIC_ACQUIRE));
    if (len > room) return 0;
    uint64_t seq = wr_prod.next_seq, last = post_prod.last_seq;
    int extend = last != 0 && last == seq - 1 && post_prod.last_fd == fd;
    osir_io_slot *sl = &wr_slots[seq % OSIR_IO_SLOTS];
    if (!extend && __atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != 0) return 0;
    uint64_t i = head % OSIR_POST_CAP, first = OSIR_POST_CAP - i;
    if (first > len) first = len;
    memcpy(post_prod.ring + i, buf, first);
    if (len > first) memcpy(post_prod.ring, buf + first, len - first);
    if (extend) {
        uint64_t old = head << 1;
        if (__atomic_compare_exchange_n(&post_state[last % OSIR_IO_SLOTS], &old, (head + len) << 1, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            post_prod.head = head + len;
            return len;
        }
        // El hilo ya lo tiene: hace falta otro puesto.
        if (__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != 0) return 0;
    }
    post_prod.head = head + len;
    post_prod.last_seq = seq;
    post_prod.last_fd = fd;
    sl->fd = fd;
    sl->buf = NULL;
    sl->regular = 0;
    sl->len = 0;
    __atomic_store_n(&post_state[seq % OSIR_IO_SLOTS], (head + len) << 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&posts_pending, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&sl->seq, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&wr_prod.next_seq, seq + 1, __ATOMIC_SEQ_CST);
    wake_writer();
    return len;
}

uint64_t osir_io_pwrite_start(int32_t fd, const uint8_t *buf, uint64_t off, uint64_t len) {
    if (len == 0) {
        return store_inline_write(buf, 0, 0);
    }
    if (describe_fd(fd).is_chr) {
        uint32_t err;
        uint64_t done = pwrite_all(fd, buf, len, off, &err);
        return store_inline_write(buf, done, err);
    }
    start_pwriters_if_needed();
    uint64_t seq = pw_prod.next_seq;
    uint64_t h = seq | OSIR_IO_PWRITE_BIT;
    osir_io_slot *sl = &pw_slots[seq % OSIR_IO_SLOTS];
    if (__builtin_expect(__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != 0, 0)) {
        pthread_mutex_lock(&wr_mu);
        __atomic_add_fetch(&wr_sync.slot_waiters, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&sl->seq, __ATOMIC_SEQ_CST) != 0) {
            pthread_cond_wait(&wr_done, &wr_mu);
        }
        __atomic_sub_fetch(&wr_sync.slot_waiters, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&wr_mu);
    }
    sl->fd = fd;
    sl->buf = buf;
    sl->off = off;
    sl->len = len;
    sl->done = 0;
    sl->err = 0;
    sl->finished = 0;
    __atomic_store_n(&sl->seq, h, __ATOMIC_RELEASE);
    __atomic_add_fetch(&wr_sync.io_pending, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&pw_prod.next_seq, seq + 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&pw_cons.sleepers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&wr_mu);
        pthread_cond_signal(&pw_work);
        pthread_mutex_unlock(&wr_mu);
    }
    return h;
}

uint64_t osir_io_write_wait(uint64_t h, const uint8_t *buf, uint32_t *err) {
    if (h == 0) __builtin_trap();
    if (h & OSIR_IO_INLINE_BIT) {
        uint64_t idx = (h & OSIR_IO_HANDLE_MASK) % OSIR_IO_SLOTS;
        osir_io_slot *sl = &inline_slots[idx];
        if (sl->seq != h || sl->buf != buf || !sl->finished) __builtin_trap();
        uint64_t done = sl->done;
        *err = sl->err;
        sl->seq = 0;
        sl->finished = 0;
        return done;
    }
    osir_io_slot *sl = (h & OSIR_IO_PWRITE_BIT)
        ? &pw_slots[(h & OSIR_IO_HANDLE_MASK) % OSIR_IO_SLOTS]
        : &wr_slots[h % OSIR_IO_SLOTS];
    if (__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != h || sl->buf != buf) __builtin_trap();
    if (!__atomic_load_n(&sl->finished, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&wr_mu);
        __atomic_add_fetch(&wr_sync.done_waiters, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(&sl->finished, __ATOMIC_SEQ_CST)) {
            pthread_cond_wait(&wr_done, &wr_mu);
        }
        __atomic_sub_fetch(&wr_sync.done_waiters, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&wr_mu);
    }
    uint64_t done = sl->done;
    *err = sl->err;
    __atomic_store_n(&sl->seq, 0, __ATOMIC_SEQ_CST);
    if (__builtin_expect(__atomic_load_n(&wr_sync.slot_waiters, __ATOMIC_SEQ_CST) > 0, 0)) {
        pthread_mutex_lock(&wr_mu);
        pthread_cond_broadcast(&wr_done);
        pthread_mutex_unlock(&wr_mu);
    }
    return done;
}

// Si queda algo de `io.post` para `fd`, o para otro descriptor de lo mismo (1 y 2 suelen ser
// el mismo terminal). Solo lo llama el productor, que es quien rellena los puestos.
static int posts_for(int32_t fd) {
    if (__builtin_expect(__atomic_load_n(&posts_pending, __ATOMIC_SEQ_CST) == 0, 1)) return 0;
    fd_kind k = describe_fd(fd);
    for (int i = 0; i < OSIR_IO_SLOTS; i++) {
        osir_io_slot *sl = &wr_slots[i];
        if (__atomic_load_n(&sl->seq, __ATOMIC_SEQ_CST) == 0 || sl->buf) continue;
        if (sl->fd == fd) return 1;
        fd_kind o = describe_fd(sl->fd);
        if (k.valid && o.valid && (k.dev || k.ino) && k.dev == o.dev && k.ino == o.ino) return 1;
    }
    return 0;
}

// Antes de una escritura o un cierre directos, espera a todas las escrituras pendientes y a lo
// de `io.post` que vaya al mismo sitio. Lo que vaya a otro no: una consola parada no detiene a
// quien escribe un fichero o cierra una conexión.
static void drain(int32_t fd) {
    if (__atomic_load_n(&wr_sync.io_pending, __ATOMIC_ACQUIRE) == 0 && !posts_for(fd)) return;
    pthread_mutex_lock(&wr_mu);
    __atomic_add_fetch(&wr_sync.done_waiters, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&wr_sync.io_pending, __ATOMIC_SEQ_CST) != 0 || posts_for(fd)) {
        pthread_cond_wait(&wr_done, &wr_mu);
    }
    __atomic_sub_fetch(&wr_sync.done_waiters, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&wr_mu);
}

uint32_t osir_io_flush(int32_t fd) {
    drain(fd);
    return take_post_err(fd);
}

uint64_t osir_io_write(int32_t fd, const uint8_t *buf, uint64_t len, uint32_t *err) {
    drain(fd);
    return write_all(fd, buf, len, err);
}

// --- Lectura síncrona y en segundo plano (io.read / io.read_start / io.read_wait) ---

typedef struct {
    _Alignas(OSIR_CACHELINE) uint64_t seq;
    int32_t fd;
    uint8_t *buf;
    uint64_t off;
    uint64_t len;
    uint64_t done;
    uint32_t err;
    int finished;
} osir_io_rslot;

static osir_io_rslot rd_inline_slots[OSIR_IO_SLOTS];
static uint64_t rd_inline_seq = 1;

static osir_io_rslot rd_slots[OSIR_IO_SLOTS];

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_seq;
    int reader_started;
} rd_prod = { .next_seq = 1, .reader_started = 0 };

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t next_run;
    int reader_sleeping;
} rd_cons = { .next_run = 1, .reader_sleeping = 0 };

_Alignas(OSIR_CACHELINE) static struct {
    uint64_t pending;
    int done_waiters;
    int slot_waiters;
} rd_sync;

static pthread_mutex_t rd_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rd_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t rd_done = PTHREAD_COND_INITIALIZER;

// Con una tanda de la GPU abierta, el búfer de una lectura puede ser el que lee un kernel que aún no ha
// corrido: se espera a lo encolado hasta ahora. Fuera de estos programas, nada.
#ifdef OSIR_IO_TANDA
#define TANDA(...) __VA_ARGS__
#else
#define TANDA(...)
#endif
TANDA(
int osir_rt_tanda(void);
void osir_rt_tanda_empuja(void);
void *osir_rt_tanda_marca(void);
void osir_rt_tanda_alcanza(void *);
int osir_rt_tanda_sale(uint8_t *, uint64_t, uint64_t, uint64_t, uint64_t, int, uint32_t *);
int osir_rt_tanda_entra(uint32_t, uint8_t *, uint64_t, uint64_t, uint64_t, uint64_t);
int osir_rt_tanda_espera(uint32_t);
void osir_rt_tanda_responde(uint32_t);
int osir_rt_tanda_tarde(void);
void osir_rt_tanda_vacia(const void *, uint64_t);
void osir_rt_residente_cambia(const void *, uint64_t);
)
TANDA(static void *rd_mark[OSIR_IO_SLOTS];)

static void *reader_thread(void *arg) {
    (void)arg;
    for (;;) {
        uint64_t r = rd_cons.next_run;
        uint64_t s = __atomic_load_n(&rd_prod.next_seq, __ATOMIC_ACQUIRE);
        if (r == s) {
            pthread_mutex_lock(&rd_mu);
            __atomic_store_n(&rd_cons.reader_sleeping, 1, __ATOMIC_SEQ_CST);
            s = __atomic_load_n(&rd_prod.next_seq, __ATOMIC_SEQ_CST);
            if (r == s) {
                pthread_cond_wait(&rd_work, &rd_mu);
            }
            __atomic_store_n(&rd_cons.reader_sleeping, 0, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&rd_mu);
            continue;
        }
        osir_io_rslot *sl = &rd_slots[r % OSIR_IO_SLOTS];
        int32_t fd = sl->fd;
        uint8_t *buf = sl->buf;
        uint64_t off = sl->off;
        uint64_t len = sl->len;
        uint32_t err;
        TANDA(if (rd_mark[r % OSIR_IO_SLOTS]) osir_rt_tanda_alcanza(rd_mark[r % OSIR_IO_SLOTS]);)
        uint64_t done = pread_all(fd, buf, len, off, &err);
        sl->done = done;
        sl->err = err;
        __atomic_store_n(&rd_cons.next_run, r + 1, __ATOMIC_RELEASE);
        __atomic_sub_fetch(&rd_sync.pending, 1, __ATOMIC_SEQ_CST);
        __atomic_store_n(&sl->finished, 1, __ATOMIC_SEQ_CST);
        if (__builtin_expect(__atomic_load_n(&rd_sync.done_waiters, __ATOMIC_SEQ_CST) > 0, 0)) {
            pthread_mutex_lock(&rd_mu);
            pthread_cond_broadcast(&rd_done);
            pthread_mutex_unlock(&rd_mu);
        }
    }
    return NULL;
}

static void drain_reads(void) {
    if (__atomic_load_n(&rd_sync.pending, __ATOMIC_ACQUIRE) == 0) return;
    pthread_mutex_lock(&rd_mu);
    __atomic_add_fetch(&rd_sync.done_waiters, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&rd_sync.pending, __ATOMIC_SEQ_CST) != 0) {
        pthread_cond_wait(&rd_done, &rd_mu);
    }
    __atomic_sub_fetch(&rd_sync.done_waiters, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&rd_mu);
}

uint64_t osir_io_read(int32_t fd, uint8_t *buf, uint64_t off, uint64_t len, uint32_t *err) {
    drain_reads();
    hint_pending(fd, len > OSIR_IO_READAHEAD);
    uint64_t done = pread_all(fd, buf, len, off, err);
    hint_pending(fd, len > 0 && done == len);
    return done;
}

// `io.read_at`: solo `pread`, sin tocar nada compartido, porque la llaman a la vez los
// trabajadores de `io.stream`.
uint64_t osir_io_read_at(int32_t fd, uint8_t *buf, uint64_t len, uint64_t off, uint32_t *err) {
    uint64_t done = 0;
    *err = 0;
    while (done < len) {
        uint64_t chunk = len - done;
        if (chunk > (1u << 30)) chunk = 1u << 30;
        ssize_t n = pread(fd, buf + done, (size_t)chunk, (off_t)(off + done));
        if (n == 0) break;
        if (n < 0) {
            if (errno == EINTR) continue;
            *err = (uint32_t)errno;
            break;
        }
        done += (uint64_t)n;
    }
    return done;
}

uint64_t osir_io_read_start(int32_t fd, uint8_t *buf, uint64_t off, uint64_t len) {
    if (len == 0) {
        uint64_t seq = rd_inline_seq++;
        uint64_t h = seq | OSIR_IO_INLINE_BIT;
        osir_io_rslot *sl = &rd_inline_slots[seq % OSIR_IO_SLOTS];
        sl->seq = h;
        sl->buf = buf;
        sl->done = 0;
        sl->err = 0;
        sl->finished = 1;
        return h;
    }
    if (__builtin_expect(!rd_prod.reader_started, 0)) {
        pthread_t t;
        if (pthread_create(&t, NULL, reader_thread, NULL) != 0) __builtin_trap();
        pthread_detach(t);
        rd_prod.reader_started = 1;
    }
    hint_pending(fd, 1);
    uint64_t seq = rd_prod.next_seq;
    osir_io_rslot *sl = &rd_slots[seq % OSIR_IO_SLOTS];
    if (__builtin_expect(__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != 0, 0)) {
        pthread_mutex_lock(&rd_mu);
        __atomic_add_fetch(&rd_sync.slot_waiters, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&sl->seq, __ATOMIC_SEQ_CST) != 0) {
            pthread_cond_wait(&rd_done, &rd_mu);
        }
        __atomic_sub_fetch(&rd_sync.slot_waiters, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&rd_mu);
    }
    sl->fd = fd;
    sl->buf = buf;
    sl->off = off;
    sl->len = len;
    sl->done = 0;
    sl->err = 0;
    sl->finished = 0;
    TANDA(rd_mark[seq % OSIR_IO_SLOTS] = osir_rt_tanda() ? osir_rt_tanda_marca() : NULL;)
    __atomic_store_n(&sl->seq, seq, __ATOMIC_RELEASE);
    __atomic_add_fetch(&rd_sync.pending, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&rd_prod.next_seq, seq + 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&rd_cons.reader_sleeping, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&rd_mu);
        pthread_cond_signal(&rd_work);
        pthread_mutex_unlock(&rd_mu);
    }
    return seq;
}

// Only speculate bytes already queued on a pipe with an exclusive reader.
// A writer may stay open indefinitely after the current block. Never wait
// for it while an earlier output failure could still cancel the pipeline.
uint64_t osir_io_read_ahead(int32_t fd, uint8_t *buf, uint64_t off, uint64_t len) {
    struct stat st;
    if (len && fstat(fd, &st) == 0) {
        if (S_ISREG(st.st_mode)) return osir_io_read_start(fd, buf, off, len);
        int ready = 0;
        if (S_ISFIFO(st.st_mode) && ioctl(fd, FIONREAD, &ready) == 0 && ready > 0) {
            if ((uint64_t)ready < len) len = (uint64_t)ready;
            return osir_io_read_start(fd, buf, off, len);
        }
    }
    return osir_io_read_start(fd, buf, off, 0);
}

uint64_t osir_io_read_wait(uint64_t h, uint8_t *buf, uint32_t *err) {
    if (h == 0) __builtin_trap();
    if (h & OSIR_IO_INLINE_BIT) {
        uint64_t idx = (h & OSIR_IO_HANDLE_MASK) % OSIR_IO_SLOTS;
        osir_io_rslot *sl = &rd_inline_slots[idx];
        if (sl->seq != h || sl->buf != buf || !sl->finished) __builtin_trap();
        uint64_t done = sl->done;
        *err = sl->err;
        sl->seq = 0;
        sl->finished = 0;
        return done;
    }
    osir_io_rslot *sl = &rd_slots[h % OSIR_IO_SLOTS];
    if (__atomic_load_n(&sl->seq, __ATOMIC_ACQUIRE) != h || sl->buf != buf) __builtin_trap();
    if (!__atomic_load_n(&sl->finished, __ATOMIC_ACQUIRE)) {
        TANDA(if (osir_rt_tanda()) osir_rt_tanda_empuja();) // La GPU no se queda parada mientras.
        pthread_mutex_lock(&rd_mu);
        __atomic_add_fetch(&rd_sync.done_waiters, 1, __ATOMIC_SEQ_CST);
        while (!__atomic_load_n(&sl->finished, __ATOMIC_SEQ_CST)) {
            pthread_cond_wait(&rd_done, &rd_mu);
        }
        __atomic_sub_fetch(&rd_sync.done_waiters, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&rd_mu);
    }
    uint64_t done = sl->done;
    *err = sl->err;
    TANDA(if (osir_rt_tanda()) osir_rt_residente_cambia(buf, done);)
    __atomic_store_n(&sl->seq, 0, __ATOMIC_SEQ_CST);
    if (__builtin_expect(__atomic_load_n(&rd_sync.slot_waiters, __ATOMIC_SEQ_CST) > 0, 0)) {
        pthread_mutex_lock(&rd_mu);
        pthread_cond_broadcast(&rd_done);
        pthread_mutex_unlock(&rd_mu);
    }
    return done;
}

// 0, 1 y 2 no se cierran: los cierra el sistema al salir.
uint32_t osir_io_close(int32_t fd) {
    drain(fd);
    drain_reads();
    (void)take_post_err(fd);
    forget_fd(fd);
    if (fd >= 0 && *unhinted_entry(fd) == fd + 1) *unhinted_entry(fd) = 0;
    if (__atomic_load_n(&wr_cons.last_write_fd, __ATOMIC_RELAXED) == fd) {
        __atomic_store_n(&wr_cons.last_write_fd, -1, __ATOMIC_RELAXED);
        __atomic_store_n(&wr_cons.last_write_ns, OSIR_IO_INLINE_NS, __ATOMIC_RELAXED);
    }
    if (fd >= 0 && fd <= 2) return 0;
    return close(fd) < 0 ? (uint32_t)errno : 0;
}

// --- Esperar a varios, sockets y reloj ---

// Lo que haya ahora, sin llenar el búfer: 0 es el final. Si no hay nada, espera; para no
// esperar se pregunta antes con `io.poll`.
uint64_t osir_io_read_some(int32_t fd, uint8_t *buf, uint64_t len, uint32_t *err) {
    drain_reads();
    *err = 0;
    if (len == 0) return 0;
    if (len > (1u << 30)) len = 1u << 30;
    for (;;) {
        ssize_t n = read(fd, buf, (size_t)len);
        if (n >= 0) return (uint64_t)n;
        if (errno == EINTR || wait_again(fd, POLLIN)) continue;
        *err = (uint32_t)errno;
        return 0;
    }
}

#ifdef MSG_NOSIGNAL
#define OSIR_SEND (MSG_DONTWAIT | MSG_NOSIGNAL)
#else
#define OSIR_SEND MSG_DONTWAIT
#endif

// Lo que quepa ahora, sin esperar nunca al que lee: puede ser 0, sin error.
uint64_t osir_io_write_some(int32_t fd, const uint8_t *buf, uint64_t len, uint32_t *err) {
    *err = 0;
    if (len == 0) return 0;
    // Lo encargado antes para el mismo sitio va primero.
    if (__atomic_load_n(&wr_sync.io_pending, __ATOMIC_ACQUIRE) != 0 || posts_for(fd)) return 0;
    if (len > (1u << 30)) len = 1u << 30;
    for (;;) {
        ssize_t n = send(fd, buf, (size_t)len, OSIR_SEND);
        if (n < 0 && errno == ENOTSOCK) {
            fd_kind k = describe_fd(fd);
            if (!k.regular && (k.tty || !k.is_chr)) {
                // En una tubería o un terminal, POLLOUT asegura sitio para PIPE_BUF bytes.
                struct pollfd p = {fd, POLLOUT, 0};
                if (poll(&p, 1, 0) == 0) return 0;
                if (len > PIPE_BUF) len = PIPE_BUF;
            }
            n = write(fd, buf, (size_t)len);
        }
        if (n >= 0) return (uint64_t)n;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) *err = (uint32_t)errno;
        return 0;
    }
}

// Cada entrada de la tabla es un `struct pollfd` en un u64: el descriptor en los 32 bits bajos,
// lo que se pregunta en los 16 siguientes y la respuesta en los 16 altos.
_Static_assert(sizeof(struct pollfd) == 8 && POLLIN == 1 && POLLOUT == 4 && POLLERR == 8 && POLLHUP == 16
                   && POLLNVAL == 32 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "io.poll supone esta forma de struct pollfd");

uint64_t osir_io_clock(void) {
#ifdef __APPLE__
    // CLOCK_MONOTONIC va de microsegundo en microsegundo en macOS.
    return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
#else
    return now_ns();
#endif
}

uint64_t osir_io_poll(uint64_t *table, uint64_t n, uint64_t wait_ns, uint32_t *err) {
    *err = 0;
    int forever = wait_ns == UINT64_MAX;
    uint64_t t0 = forever || wait_ns == 0 ? 0 : osir_io_clock();
    for (uint64_t left = wait_ns;;) {
        // En milisegundos hacia arriba: nunca vuelve antes de tiempo sin nada.
        uint64_t ms = left / 1000000u + (left % 1000000u != 0);
        int k = poll((struct pollfd *)(void *)table, (nfds_t)n, forever ? -1 : ms > 1000000000u ? 1000000000 : (int)ms);
        if (k > 0) return (uint64_t)k;
        if (k < 0 && errno != EINTR) {
            *err = (uint32_t)errno;
            return 0;
        }
        if (forever) continue;
        uint64_t gone = wait_ns ? osir_io_clock() - t0 : 0;
        if (gone >= wait_ns) return 0;
        left = wait_ns - gone;
    }
}

static int nonblocking(int fd) {
    int fl = fcntl(fd, F_GETFL);
    return fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
}

// Escucha en TCP sobre IPv4. Con el puerto 0 el sistema elige uno, que sale en `port`.
int32_t osir_io_listen(uint32_t addr, uint32_t port, uint32_t *got, uint32_t *err) {
    *got = 0;
    if (port > 65535) {
        *err = EINVAL;
        return -1;
    }
    // Escribir a quien se ha ido tiene que dar EPIPE, no cerrar el proceso.
    struct sigaction old;
    if (sigaction(SIGPIPE, NULL, &old) == 0 && old.sa_handler == SIG_DFL) signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        *err = (uint32_t)errno;
        return -1;
    }
    int one = 1;
    struct sockaddr_in at = {0};
    at.sin_family = AF_INET;
    at.sin_port = htons((uint16_t)port);
    at.sin_addr.s_addr = htonl(addr);
    socklen_t size = sizeof at;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) != 0 || !nonblocking(fd)
        || bind(fd, (struct sockaddr *)&at, sizeof at) != 0 || listen(fd, SOMAXCONN) != 0
        || getsockname(fd, (struct sockaddr *)&at, &size) != 0) {
        *err = (uint32_t)errno;
        close(fd);
        return -1;
    }
    forget_fd(fd);
    *got = ntohs(at.sin_port);
    *err = 0;
    return fd;
}

// La siguiente conexión, o -1 sin error si no hay ninguna esperando.
int32_t osir_io_accept(int32_t fd, uint32_t *err) {
    *err = 0;
    for (;;) {
        int c = accept(fd, NULL, NULL);
        if (c < 0) {
            // Quien se fue antes de que lo aceptaran no cuenta.
            if (errno == EINTR || errno == ECONNABORTED) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) *err = (uint32_t)errno;
            return -1;
        }
        int one = 1;
        // Sin esto, los trozos pequeños de una respuesta esperan al acuse del anterior.
        (void)setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        if (!nonblocking(c)) {
            *err = (uint32_t)errno;
            close(c);
            return -1;
        }
        forget_fd(c);
        return c;
    }
}

// --- Varios equipos: io.connect e io.allgather ---
//
// `osirc` define OSIR_IO_NODES solo si el programa las usa: a los demás no les llega ni el código ni
// los nombres del sistema que pide.
#ifdef OSIR_IO_NODES

// Como en `osir_io_listen`: escribir a quien se ha ido tiene que dar EPIPE.
static void no_sigpipe(void) {
    struct sigaction old;
    if (sigaction(SIGPIPE, NULL, &old) == 0 && old.sa_handler == SIG_DFL) signal(SIGPIPE, SIG_IGN);
}

// Espera a `n` descriptores hasta `until` (de `osir_io_clock`; UINT64_MAX, sin límite). 0 si ha
// pasado el plazo.
static int wait_until(struct pollfd *p, nfds_t n, uint64_t until) {
    for (;;) {
        int ms = -1;
        if (until != UINT64_MAX) {
            uint64_t now = osir_io_clock();
            uint64_t left = now < until ? (until - now + 999999u) / 1000000u : 0;
            ms = left > 1000000000u ? 1000000000 : (int)left;
        }
        int k = poll(p, n, ms);
        if (k > 0) return 1;
        if (k < 0 && errno != EINTR) return 1;
        if (until != UINT64_MAX && osir_io_clock() >= until) return 0;
    }
}

static uint64_t deadline(uint64_t wait_ns) {
    if (wait_ns == UINT64_MAX) return UINT64_MAX;
    uint64_t now = osir_io_clock();
    return wait_ns < UINT64_MAX - 1 - now ? now + wait_ns : UINT64_MAX - 1;
}

// Se conecta en TCP sobre IPv4 y espera, como mucho, `wait_ns`. No reintenta.
int32_t osir_io_connect(uint32_t addr, uint32_t port, uint64_t wait_ns, uint32_t *err) {
    if (port == 0 || port > 65535) {
        *err = EINVAL;
        return -1;
    }
    no_sigpipe();
    uint64_t until = deadline(wait_ns);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        *err = (uint32_t)errno;
        return -1;
    }
    int one = 1;
    struct sockaddr_in at = {0}, own = {0};
    at.sin_family = AF_INET;
    at.sin_port = htons((uint16_t)port);
    at.sin_addr.s_addr = htonl(addr);
    socklen_t size = sizeof own;
    int e = 0;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) != 0 || !nonblocking(fd)) {
        e = errno;
    } else if (connect(fd, (struct sockaddr *)&at, sizeof at) != 0) {
        e = errno;
        if (e == EINPROGRESS || e == EINTR) {
            struct pollfd p = {fd, POLLOUT, 0};
            socklen_t n = sizeof e;
            if (!wait_until(&p, 1, until)) e = ETIMEDOUT;
            else if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &n) != 0) e = errno;
        }
    }
    // Sin nadie escuchando en un puerto de los que reparte el sistema, un socket puede acabar
    // conectado consigo mismo.
    if (e == 0 && getsockname(fd, (struct sockaddr *)&own, &size) == 0 && own.sin_port == at.sin_port
        && own.sin_addr.s_addr == at.sin_addr.s_addr) {
        e = ECONNREFUSED;
    }
    *err = (uint32_t)e;
    if (e != 0) {
        close(fd);
        return -1;
    }
    forget_fd(fd);
    return fd;
}

#define OSIR_NODES 64
#define OSIR_GATHER_MARK 0x3172534fu
#define OSIR_GATHER_END 0x3272534fu
// Lo que se insiste antes de dormir: despertar a un hilo cuesta más que una reunión corta.
#define OSIR_GATHER_SPIN_NS 50000u

// Va delante de cada trozo. Si no es la que se espera, el otro lado no hace la misma llamada.
typedef struct {
    uint32_t mark, nodes;
    uint64_t from, bytes;
} gather_head;

static uint64_t gather_size(uint64_t bytes) { return bytes ? sizeof(gather_head) + bytes : 0; }

// Lo que falta de una cabecera y su trozo cuando ya han pasado `done` bytes.
static int gather_rest(struct iovec *v, gather_head *head, uint8_t *data, uint64_t n, uint64_t done) {
    int k = 0;
    if (done < sizeof *head) {
        v[k++] = (struct iovec){(uint8_t *)head + done, sizeof *head - done};
        done = sizeof *head;
    }
    done -= sizeof *head;
    uint64_t left = n - done;
    if (left) v[k++] = (struct iovec){data + done, left > (1u << 30) ? 1u << 30 : left};
    return k;
}

static void hang_up(const int32_t *peers, uint64_t nodes, uint64_t me) {
    for (uint64_t k = 0; k < nodes; k++) {
        if (k != me) shutdown(peers[k], SHUT_RDWR);
    }
}

static int bad_cuts(uint64_t nodes, uint64_t me, uint64_t len, const uint64_t *cuts, uint64_t ncuts) {
    if (nodes == 0 || me >= nodes || ncuts <= nodes || cuts[nodes] > len) return 1;
    for (uint64_t k = 0; k < nodes; k++) {
        if (cuts[k] > cuts[k + 1]) return 1;
    }
    return 0;
}

// Cada nodo pone buf[cuts[me]..cuts[me + 1]) y recibe los trozos de los demás en su sitio. Envía y
// recibe a la vez con todos, así que da igual el orden en que lleguen. Un trozo vacío no se manda ni
// se espera: quien no recibe nada acaba al enviar, sin un viaje de vuelta. Si algo falla corta las
// conexiones, para que los demás no se queden esperando.
static uint32_t gather(const int32_t *peers, uint64_t nodes, uint64_t me, uint8_t *buf, uint64_t size,
                       const uint64_t *cuts, uint64_t wait_ns, uint32_t mark) {
    int fds[OSIR_NODES];
    gather_head in[OSIR_NODES], want[OSIR_NODES];
    uint64_t sent[OSIR_NODES] = {0}, got[OSIR_NODES] = {0};
    for (uint64_t k = 0; k < nodes; k++) {
        want[k] = (gather_head){mark, (uint32_t)nodes, cuts[k] * size, (cuts[k + 1] - cuts[k]) * size};
        fds[k] = peers[k];
    }
    uint64_t until = deadline(wait_ns), idle = 0;
    uint64_t all = gather_size(want[me].bytes);
    int e = 0;
    for (;;) {
        int left = 0, moved = 0;
        struct pollfd p[OSIR_NODES];
        for (uint64_t k = 0; k < nodes; k++) {
            if (k == me) continue;
            struct iovec v[2];
            struct msghdr m = {0};
            m.msg_iov = v;
            if (sent[k] < all) {
                m.msg_iovlen = gather_rest(v, &want[me], buf + want[me].from, want[me].bytes, sent[k]);
                ssize_t n = sendmsg(fds[k], &m, OSIR_SEND);
                if (n > 0) sent[k] += (uint64_t)n, moved = 1;
                else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR && errno != ENOBUFS) {
                    // Que el otro se ha ido se ve al escribir o al leer: es el mismo error.
                    e = errno == EPIPE ? ECONNRESET : errno;
                    goto broken;
                }
            }
            uint64_t whole = gather_size(want[k].bytes);
            if (got[k] < whole) {
                m.msg_iovlen = gather_rest(v, &in[k], buf + want[k].from, want[k].bytes, got[k]);
                ssize_t n = recvmsg(fds[k], &m, MSG_DONTWAIT);
                if (n == 0) {
                    e = ECONNRESET;
                    goto broken;
                }
                if (n > 0) {
                    int had = got[k] >= sizeof(gather_head);
                    got[k] += (uint64_t)n, moved = 1;
                    if (!had && got[k] >= sizeof(gather_head) && memcmp(&in[k], &want[k], sizeof(gather_head)) != 0) {
                        e = EPROTO;
                        goto broken;
                    }
                } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    e = errno;
                    goto broken;
                }
            }
            short ask = (short)((sent[k] < all ? POLLOUT : 0) | (got[k] < whole ? POLLIN : 0));
            if (ask) p[left++] = (struct pollfd){fds[k], ask, 0};
        }
        if (left == 0) return 0;
        uint64_t now = osir_io_clock();
        if (now >= until) {
            e = ETIMEDOUT;
            goto broken;
        }
        if (moved) {
            idle = 0;
            continue;
        }
        if (idle == 0) idle = now;
        if (now - idle < OSIR_GATHER_SPIN_NS) continue;
        if (!wait_until(p, (nfds_t)left, until)) {
            e = ETIMEDOUT;
            goto broken;
        }
    }
broken:
    hang_up(peers, nodes, me);
    return (uint32_t)e;
}

// --- Reuniones en segundo plano (io.allgather_start / io.allgather_wait) ---
//
// Las hace un hilo, en el orden en que se encargan. Con una tanda de la GPU abierta (OSIR_IO_TANDA;
// osir_rt_lote_inicio), los datos no están en el búfer hasta que la GPU los calcula: ella avisa, este
// hilo reúne los trozos en ese mismo búfer y contesta, y la GPU sigue con ellos. Nadie más espera: el
// programa sigue encargando trabajo.

#define OSIR_GATHERS 256
enum { GATHER_FREE, GATHER_ASKED, GATHER_DONE, GATHER_LEFT }; // LEFT: ya no la espera nadie

typedef struct {
    uint32_t state, err;
    uint64_t handle, nodes, me, size, wait_ns;
    uint8_t *buf;
    uint32_t turn;  // su turno en la GPU; 0, si no pasa por ella
    uint32_t batch; // se pidió dentro de una tanda
    int32_t peers[OSIR_NODES];
    uint64_t cuts[OSIR_NODES + 1];
} gather_job;

static struct {
    gather_job *jobs;
    uint64_t asked, done;
    int sleeping, waiters;
    pthread_mutex_t mu;
    pthread_cond_t work, ready;
} gq = {.mu = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER, .ready = PTHREAD_COND_INITIALIZER};

#ifdef OSIR_IO_TANDA
// Con quién se ha reunido la tanda abierta (`nodes` 0: con nadie) y si alguna reunión ha fallado.
static struct {
    uint64_t nodes, me, wait_ns;
    uint32_t bad, host; // `host`: es la de un equipo sin GPU
    int32_t peers[OSIR_NODES];
} batch;
#endif

static uint32_t gather_job_run(gather_job *j) {
#ifdef OSIR_IO_TANDA
    if (j->turn && osir_rt_tanda_espera(j->turn)) {
        hang_up(j->peers, j->nodes, j->me);
        return ECANCELED;
    }
#endif
    return gather(j->peers, j->nodes, j->me, j->buf, j->size, j->cuts, j->wait_ns, OSIR_GATHER_MARK);
}

static void *gather_thread(void *arg) {
    (void)arg;
    for (uint64_t h = 1;; h++) {
        const uint64_t since = osir_io_clock();
        while (__atomic_load_n(&gq.asked, __ATOMIC_ACQUIRE) < h) {
            if (osir_io_clock() - since < OSIR_GATHER_SPIN_NS) continue;
            pthread_mutex_lock(&gq.mu);
            __atomic_store_n(&gq.sleeping, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&gq.asked, __ATOMIC_SEQ_CST) < h) pthread_cond_wait(&gq.work, &gq.mu);
            __atomic_store_n(&gq.sleeping, 0, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&gq.mu);
        }
        gather_job *j = &gq.jobs[h % OSIR_GATHERS];
        j->err = gather_job_run(j);
#ifdef OSIR_IO_TANDA
        if (j->batch && j->err) __atomic_store_n(&batch.bad, 1, __ATOMIC_RELEASE);
        if (j->turn) osir_rt_tanda_responde(j->turn);
#endif
        uint32_t was = GATHER_ASKED;
        if (!__atomic_compare_exchange_n(&j->state, &was, GATHER_DONE, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            __atomic_store_n(&j->state, GATHER_FREE, __ATOMIC_SEQ_CST);
        }
        __atomic_store_n(&gq.done, h, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&gq.waiters, __ATOMIC_SEQ_CST)) {
            pthread_mutex_lock(&gq.mu);
            pthread_cond_broadcast(&gq.ready);
            pthread_mutex_unlock(&gq.mu);
        }
    }
    return NULL;
}

// Espera a que acaben las `h` primeras. Lo que ha encargado la GPU tiene que haber salido ya.
static void gather_until(uint64_t h) {
    if (__atomic_load_n(&gq.done, __ATOMIC_ACQUIRE) >= h) return;
#ifdef OSIR_IO_TANDA
    if (osir_rt_tanda()) osir_rt_tanda_empuja();
#endif
    const uint64_t since = osir_io_clock();
    while (osir_io_clock() - since < OSIR_GATHER_SPIN_NS) {
        if (__atomic_load_n(&gq.done, __ATOMIC_ACQUIRE) >= h) return;
    }
    pthread_mutex_lock(&gq.mu);
    __atomic_add_fetch(&gq.waiters, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&gq.done, __ATOMIC_SEQ_CST) < h) pthread_cond_wait(&gq.ready, &gq.mu);
    __atomic_sub_fetch(&gq.waiters, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&gq.mu);
}

#ifdef OSIR_IO_TANDA
// Apunta con quién se reúne la tanda abierta: 0, o EINVAL si no son los de antes.
static uint32_t batch_with(const int32_t *peers, uint64_t nodes, uint64_t me, uint64_t wait_ns) {
    if (!batch.nodes) {
        batch.nodes = nodes, batch.me = me;
        memcpy(batch.peers, peers, nodes * sizeof *peers);
        __atomic_store_n(&batch.bad, 0, __ATOMIC_RELEASE);
    } else if (batch.nodes != nodes || batch.me != me || memcmp(batch.peers, peers, nodes * sizeof *peers) != 0) {
        return EINVAL; // Al cerrarla se ponen de acuerdo todos con todos: tienen que ser los mismos.
    }
    batch.wait_ns = wait_ns;
    return 0;
}

// Prepara `j` dentro de una tanda: 0, o el error con el que acaba.
static uint32_t gather_batch(gather_job *j) {
    const int first = !batch.nodes;
    const uint32_t e = batch_with(j->peers, j->nodes, j->me, j->wait_ns);
    if (e) return e;
    j->batch = 1;
    if (batch.host) return 0;
    const uint64_t lo = j->cuts[0] * j->size, hi = j->cuts[j->nodes] * j->size;
    const uint64_t from = j->cuts[j->me] * j->size, n = j->cuts[j->me + 1] * j->size - from;
    if (osir_rt_tanda_sale(j->buf, lo, hi, from, n, first, &j->turn)) osir_rt_tanda_vacia(j->buf + from, n);
    return 0;
}

// Al cerrar la tanda, con `bad` si la GPU de este nodo ha fallado. Si la de alguno falla, todos repiten:
// si no, uno estaría en una vuelta y los demás en la siguiente. La marca es otra, así que un nodo que no
// haga lo mismo da EPROTO.
int osir_io_tanda_fin(int bad) {
    batch.host = 0;
    if (!batch.nodes) return bad;
    gather_until(gq.asked);
    bad |= osir_rt_tanda_tarde();
    uint32_t say[OSIR_NODES] = {0};
    uint64_t cuts[OSIR_NODES + 1];
    for (uint64_t k = 0; k <= batch.nodes; k++) cuts[k] = k;
    say[batch.me] = bad || __atomic_load_n(&batch.bad, __ATOMIC_ACQUIRE);
    int all = gather(batch.peers, batch.nodes, batch.me, (uint8_t *)say, sizeof *say, cuts, batch.wait_ns, OSIR_GATHER_END) != 0;
    for (uint64_t k = 0; k < batch.nodes; k++) all |= say[k] != 0;
    batch.nodes = 0;
    return all ? -1 : 0;
}

// Abre la tanda de un equipo sin GPU: no encola nada y solo sirve para cerrarla con los demás.
void osir_io_tanda_sin_gpu(void) { batch.host = 1; }
#endif

// Da 0 si los cortes no valen; si no, el número con el que se espera.
uint64_t osir_io_allgather_start(const int32_t *peers, uint64_t nodes, uint64_t me, uint8_t *buf, uint64_t len, uint64_t size,
                                 const uint64_t *cuts, uint64_t ncuts, uint64_t wait_ns) {
    if (bad_cuts(nodes, me, len, cuts, ncuts)) return 0;
    if (!gq.jobs) {
        pthread_t t;
        gq.jobs = calloc(OSIR_GATHERS, sizeof *gq.jobs);
        if (!gq.jobs || pthread_create(&t, NULL, gather_thread, NULL) != 0) __builtin_trap();
        pthread_detach(t);
    }
    const uint64_t h = gq.asked + 1;
    gather_job *j = &gq.jobs[h % OSIR_GATHERS];
    if (h > OSIR_GATHERS) {
        gather_until(h - OSIR_GATHERS);
        // Hecha y sin esperar: no quedaría libre nunca.
        if (__atomic_load_n(&j->state, __ATOMIC_ACQUIRE) != GATHER_FREE) __builtin_trap();
    }
    j->handle = h, j->buf = buf;
    j->turn = j->batch = 0;
    uint32_t e = nodes > OSIR_NODES ? EINVAL : 0;
    j->nodes = e ? 1 : nodes, j->me = e ? 0 : me, j->size = size, j->wait_ns = wait_ns;
    memset(j->cuts, 0, 2 * sizeof *j->cuts);
    if (!e) {
        memcpy(j->peers, peers, nodes * sizeof *peers);
        memcpy(j->cuts, cuts, (nodes + 1) * sizeof *cuts);
        // Lo que se haya encargado antes con `io.post` va delante.
        for (uint64_t k = 0; k < nodes; k++) {
            if (k != me) drain(peers[k]);
        }
#ifdef OSIR_IO_TANDA
        if (nodes > 1 && (osir_rt_tanda() || batch.host)) e = gather_batch(j);
#endif
    }
    j->err = e;
    if (e) j->nodes = 1, j->me = 0; // No hay viaje: el hilo la da por hecha y el error se queda.
    __atomic_store_n(&j->state, GATHER_ASKED, __ATOMIC_RELEASE);
    __atomic_store_n(&gq.asked, h, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&gq.sleeping, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&gq.mu);
        pthread_cond_signal(&gq.work);
        pthread_mutex_unlock(&gq.mu);
    }
    return h;
}

uint32_t osir_io_allgather_wait(uint64_t h, uint8_t *buf) {
    if (h == 0 || h > gq.asked) __builtin_trap();
    gather_job *j = &gq.jobs[h % OSIR_GATHERS];
    if (j->handle != h || j->buf != buf) __builtin_trap();
    j->handle = 0;
#ifdef OSIR_IO_TANDA
    const uint64_t lo = j->cuts[0] * j->size, hi = j->cuts[j->nodes] * j->size;
    const uint64_t from = j->cuts[j->me] * j->size, to = j->cuts[j->me + 1] * j->size;
    if (j->turn && osir_rt_tanda() && osir_rt_tanda_entra(j->turn, buf, lo, hi, from, to - from) == 0) {
        // La GPU espera por el programa. Si falla, lo dice osir_rt_lote_fin.
        uint32_t was = GATHER_ASKED;
        if (!__atomic_compare_exchange_n(&j->state, &was, GATHER_LEFT, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            __atomic_store_n(&j->state, GATHER_FREE, __ATOMIC_RELEASE);
        }
        return 0;
    }
#endif
    gather_until(h);
    const uint32_t e = j->err;
#ifdef OSIR_IO_TANDA
    if (osir_rt_tanda()) osir_rt_residente_cambia(buf + lo, from - lo), osir_rt_residente_cambia(buf + to, hi - to);
#endif
    __atomic_store_n(&j->state, GATHER_FREE, __ATOMIC_RELEASE);
    return e;
}

// UINT32_MAX si los cortes no valen.
uint32_t osir_io_allgather(const int32_t *peers, uint64_t nodes, uint64_t me, uint8_t *buf, uint64_t len, uint64_t size,
                           const uint64_t *cuts, uint64_t ncuts, uint64_t wait_ns) {
    if (bad_cuts(nodes, me, len, cuts, ncuts)) return UINT32_MAX;
    if (nodes > OSIR_NODES) return EINVAL;
    if (nodes == 1) return 0;
#ifdef OSIR_IO_TANDA
    if (osir_rt_tanda()) return osir_io_allgather_wait(osir_io_allgather_start(peers, nodes, me, buf, len, size, cuts, ncuts, wait_ns), buf);
#endif
    // Lo encargado antes, con `io.allgather_start` o con `io.post`, va delante.
    gather_until(gq.asked);
    for (uint64_t k = 0; k < nodes; k++) {
        if (k != me) drain(peers[k]);
    }
#ifdef OSIR_IO_TANDA
    if (batch.host) {
        uint32_t e = batch_with(peers, nodes, me, wait_ns);
        if (!e) e = gather(peers, nodes, me, buf, size, cuts, wait_ns, OSIR_GATHER_MARK);
        if (e) __atomic_store_n(&batch.bad, 1, __ATOMIC_RELEASE);
        return e;
    }
#endif
    return gather(peers, nodes, me, buf, size, cuts, wait_ns, OSIR_GATHER_MARK);
}
#endif

#ifdef OSIR_IO_MAIN
// `osirc build-exe`: los argumentos, seguidos y sin el cero final, en `argv`, y en
// `argi` dónde empieza cada uno y dónde acaba el último (argc + 1 posiciones).
extern uint32_t osir_main(const uint8_t *argv, int64_t argv_len, const uint64_t *argi, int64_t argi_len);

int main(int argc, char **argv) {
    uint64_t *idx = malloc(sizeof(uint64_t) * (size_t)(argc + 1));
    size_t total = 0;
    for (int i = 0; i < argc; i++) total += strlen(argv[i]);
    uint8_t *flat = malloc(total ? total : 1);
    if (!idx || !flat) return 70;
    size_t at = 0;
    for (int i = 0; i < argc; i++) {
        size_t n = strlen(argv[i]);
        idx[i] = at;
        memcpy(flat + at, argv[i], n);
        at += n;
    }
    idx[argc] = at;
    uint32_t code = osir_main(flat, (int64_t)total, idx, (int64_t)argc + 1);
    // Lo de `io.post` que quede sale antes de acabar.
    if (__atomic_load_n(&posts_pending, __ATOMIC_ACQUIRE) != 0) {
        pthread_mutex_lock(&wr_mu);
        __atomic_add_fetch(&wr_sync.done_waiters, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&posts_pending, __ATOMIC_SEQ_CST) != 0) pthread_cond_wait(&wr_done, &wr_mu);
        pthread_mutex_unlock(&wr_mu);
    }
    return code > 255 ? 255 : (int)code;
}
#endif
