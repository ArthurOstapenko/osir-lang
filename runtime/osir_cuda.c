// Se concatena tras osir_dot.c en Linux. Lanza en una GPU NVIDIA los kernels PTX que
// incrusta `--target=auto` (osirc los compila con clang para la GPU de la máquina).
// Solo usa la API del driver (`libcuda`), cargada con dlopen: sin GPU ni driver, el
// planificador no ve el dispositivo y todo va a la CPU. El driver compila el PTX a
// SASS la primera vez y lo guarda en su caché.
//
// Mismo contrato que metal_loop: cada argumento del kernel es un puntero a memoria del
// dispositivo (los escalares también) y el último es `osir_base`, la primera fila.
// Cualquier fallo devuelve -1 y la CPU repite el intervalo; una trampa también (la CPU
// la reproduce en su sitio).
#include <dlfcn.h>

typedef int cu_result;
typedef unsigned long long cu_ptr;
typedef struct cu_ctx_s *cu_ctx;
typedef struct cu_mod_s *cu_mod;
typedef struct cu_fn_s *cu_fn;
// CUmemAllocationProp y CUmemAccessDesc.
typedef struct { int type, handles, where, id; void *win; unsigned char compress, rdma; unsigned short usage; unsigned char rest[4]; } cu_page_kind;
typedef struct { int where, id, flags; } cu_page_access;

static struct {
    cu_result (*init)(unsigned);
    cu_result (*device_get)(int *, int);
    cu_result (*primary_ctx)(cu_ctx *, int);
    cu_result (*set_ctx)(cu_ctx);
    cu_result (*load)(cu_mod *, const void *);
    cu_result (*unload)(cu_mod);
    cu_result (*function)(cu_fn *, cu_mod, const char *);
    cu_result (*alloc)(cu_ptr *, size_t);
    cu_result (*release)(cu_ptr);
    cu_result (*to_device)(cu_ptr, const void *, size_t);
    cu_result (*to_host)(void *, cu_ptr, size_t);
    cu_result (*launch)(cu_fn, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, void *, void **, void **);
    cu_result (*sync)(void);
    // Opcionales: qué GPU es y cuánta memoria le queda (osir_rt_gpu).
    cu_result (*device_name)(char *, int, int);
    cu_result (*mem_info)(size_t *, size_t *);
    cu_result (*fill)(cu_ptr, unsigned char, size_t); // opcional: osir_rt_residente_ceros
    // Opcionales (modo lote): memoria fijada en el host y copia asíncrona.
    cu_result (*alloc_host)(void **, size_t);
    cu_result (*free_host)(void *);
    cu_result (*to_device_async)(cu_ptr, const void *, size_t, void *);
    // Opcionales: fijar memoria que ya es del programa (cuda_fija).
    cu_result (*pin)(void *, size_t, unsigned);
    cu_result (*unpin)(void *);
    // Opcionales: memoria virtual (osir_rt_residente_paginas).
    cu_result (*va_reserve)(cu_ptr *, size_t, size_t, cu_ptr, unsigned long long);
    cu_result (*va_free)(cu_ptr, size_t);
    cu_result (*page_create)(unsigned long long *, size_t, const cu_page_kind *, unsigned long long);
    cu_result (*page_map)(cu_ptr, size_t, size_t, unsigned long long, unsigned long long);
    cu_result (*page_access)(cu_ptr, size_t, const cu_page_access *, size_t);
    cu_result (*page_unmap)(cu_ptr, size_t);
    cu_result (*page_grain)(size_t *, const cu_page_kind *, int);
    cu_result (*copy)(cu_ptr, cu_ptr, size_t);
    // Opcional: cargar con opciones del compilador del driver, para OSIR_CUDA_REGS.
    cu_result (*load_ex)(cu_mod *, const void *, unsigned, int *, void **);
    // Opcional: registros y memoria local de un kernel, para OSIR_TRACE_DEVICES.
    cu_result (*function_attribute)(int *, int, void *);
    // Opcional: cuántos procesadores tiene la tarjeta, para las formas de los núcleos tensor.
    cu_result (*device_attribute)(int *, int, int);
    // Opcionales: grafos (los tramos del modo lote) y eventos (tiempos de OSIR_TRACE_LOTE).
    cu_result (*graph_create)(void **, unsigned);
    cu_result (*graph_add_kernel)(void **, void *, void *const *, size_t, const void *);
    cu_result (*graph_instantiate)(void **, void *, unsigned long long);
    cu_result (*graph_exec_set)(void *, void *, const void *);
    cu_result (*graph_launch)(void *, void *);
    cu_result (*graph_exec_destroy)(void *);
    cu_result (*graph_destroy)(void *);
    cu_result (*event_create)(void **, unsigned);
    cu_result (*event_record)(void *, void *);
    cu_result (*event_elapsed)(float *, void *, void *);
    cu_ctx ctx;
    int ready;
} cu;
static int cuda_procesadores; // Los de la tarjeta, o 0 si no se sabe

static pthread_once_t cuda_once = PTHREAD_ONCE_INIT;

#ifdef OSIR_OBS
// Todo lo que copia, lanza o espera pasa por `cu`: al observar se ponen delante estas funciones, y así no se escapa nada.
// Los OBS del resto del fichero solo dicen quién lo pide (la función OSIR de un kernel, o NULL: el lote o el programa) y por
// qué. Todo, con `devices` tomado.
//
// Lo que tarda un kernel, o una copia con la GPU ocupada, lo dicen dos eventos, que se leen en la siguiente espera. El host
// llama a una copia y se queda esperando a lo que hubiera delante: eso cuenta como espera, no como copia.
static __typeof__(cu) obs_cu; // las del driver
static struct { const char *quien; int por; uint64_t aparte; } obs; // aparte: bytes de la próxima copia ya anotados
static uint64_t obs_viajan;   // los que van con el paso del tramo y son de una función
static int obs_vuela;         // hay trabajo lanzado que no se ha esperado
enum { OBS_PARES = 8192 };
static struct { void *antes, *despues; const char *quien; int que; uint64_t ns; } obs_pares[OBS_PARES];
static unsigned obs_n;

// El nombre de `fuente`, para después: el texto de un núcleo de osir_rt_lote_nucleo se suelta al salir del programa.
static const char *obs_guarda(const char *fuente) {
    static struct { const char *fuente; char nombre[80]; } vistos[1024];
    if (!fuente) return NULL;
    unsigned i = 0;
    while (i < 1024 && vistos[i].fuente && vistos[i].fuente != fuente) ++i;
    if (i == 1024) return NULL;
    if (!vistos[i].fuente) {
        const char *nombre;
        const int n = fuente_nombre(fuente, &nombre);
        vistos[i].fuente = fuente;
        snprintf(vistos[i].nombre, sizeof vistos[i].nombre, "in `%.*s`", n, nombre);
    }
    return vistos[i].nombre;
}

static void obs_vuelve(const char **antes) { obs.quien = *antes; }
// Hasta el final del bloque, lo que se copie, lance o espere es de `fuente`.
#define OBS_DE(fuente) __attribute__((cleanup(obs_vuelve))) const char *obs_antes = obs.quien; obs.quien = (fuente)

static cu_result obs_sync(void) {
    const uint64_t t0 = now_ns();
    const cu_result r = obs_cu.sync();
    obs_anota(obs.quien, OBS_ESPERA, 1, 0, now_ns() - t0);
    if (!r) obs_vuela = 0;
    float ms;
    for (unsigned i = 0; !r && i < obs_n; ++i) {
        if (obs_cu.event_elapsed(&ms, obs_pares[i].antes, obs_pares[i].despues) || !(ms > 0)) continue;
        const uint64_t ns = (uint64_t)((double)ms * 1e6 + 0.5);
        obs_anota(obs_pares[i].quien, obs_pares[i].que, 0, 0, ns);
        if (obs_pares[i].ns > ns) obs_anota(obs_pares[i].quien, OBS_ESPERA, 0, 0, obs_pares[i].ns - ns);
    }
    obs_n = 0;
    return r;
}

// Un par de eventos con el primero ya puesto; -1 si no se puede medir así.
static int obs_abre(void) {
    if (!obs_cu.event_create || !obs_cu.event_record || !obs_cu.event_elapsed) return -1;
    if (obs_n == OBS_PARES && obs_sync()) return -1;
    void **e[2] = {&obs_pares[obs_n].antes, &obs_pares[obs_n].despues};
    for (int i = 0; i < 2; ++i)
        if (!*e[i] && obs_cu.event_create(e[i], 0)) return -1;
    return obs_cu.event_record(*e[0], NULL) ? -1 : (int)obs_n;
}

// `ns`: lo que la llamada ha tenido parado al host, si es una copia.
static void obs_cierra(int par, int que, uint64_t ns) {
    if (par < 0 || obs_cu.event_record(obs_pares[par].despues, NULL)) return;
    obs_pares[par].quien = obs.quien;
    obs_pares[par].que = que;
    obs_pares[par].ns = ns;
    ++obs_n;
}

static cu_result obs_copiado(int par, int que, size_t n, uint64_t t0, cu_result r) {
    const uint64_t ns = now_ns() - t0;
    if (!r) {
        obs_cierra(par, que, ns);
        obs_anota(obs.quien, que, 1, n > obs.aparte ? n - obs.aparte : 0, par < 0 ? ns : 0);
    }
    obs.aparte = 0;
    return r;
}

static cu_result obs_to_device(cu_ptr d, const void *h, size_t n) {
    const int par = obs_vuela ? obs_abre() : -1;
    const uint64_t t0 = now_ns();
    return obs_copiado(par, obs.por, n, t0, obs_cu.to_device(d, h, n));
}

static cu_result obs_to_device_async(cu_ptr d, const void *h, size_t n, void *stream) {
    const int par = obs_abre();
    const uint64_t t0 = now_ns();
    obs_vuela = 1;
    return obs_copiado(par, obs.por, n, t0, obs_cu.to_device_async(d, h, n, stream));
}

static cu_result obs_to_host(void *h, cu_ptr d, size_t n) {
    const int par = obs_vuela ? obs_abre() : -1;
    const uint64_t t0 = now_ns();
    return obs_copiado(par, obs.por, n, t0, obs_cu.to_host(h, d, n));
}

static cu_result obs_copy(cu_ptr a, cu_ptr de, size_t n) {
    const int par = obs_abre();
    const uint64_t t0 = now_ns();
    obs_vuela = 1;
    return obs_copiado(par, OBS_DENTRO, n, t0, obs_cu.copy(a, de, n));
}

static cu_result obs_launch(cu_fn fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                            unsigned shared, void *stream, void **params, void **extra) {
    const int par = obs_abre();
    const cu_result r = obs_cu.launch(fn, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
    if (r) return r;
    obs_vuela = 1;
    obs_cierra(par, OBS_CALCULA, 0);
    obs_anota(obs.quien, OBS_CALCULA, 1, 0, 0);
    return 0;
}

static cu_result obs_load(cu_mod *mod, const void *source) {
    const uint64_t t0 = now_ns();
    const cu_result r = obs_cu.load(mod, source);
    obs_anota(obs.quien, OBS_COMPILA, 1, 0, now_ns() - t0);
    return r;
}

static cu_result obs_load_ex(cu_mod *mod, const void *source, unsigned n, int *options, void **values) {
    const uint64_t t0 = now_ns();
    const cu_result r = obs_cu.load_ex(mod, source, n, options, values);
    obs_anota(obs.quien, OBS_COMPILA, 1, 0, now_ns() - t0);
    return r;
}

static void obs_engancha(void) {
    if (!osir_obs_gpu_mira()) return;
    obs_cu = cu;
    cu.to_device = obs_to_device;
    cu.to_host = obs_to_host;
    cu.launch = obs_launch;
    cu.sync = obs_sync;
    cu.load = obs_load;
    if (cu.to_device_async) cu.to_device_async = obs_to_device_async;
    if (cu.copy) cu.copy = obs_copy;
    if (cu.load_ex) cu.load_ex = obs_load_ex;
    cu.graph_create = NULL; // de un grafo solo se sabe lo que tarda entero: los kernels van uno a uno
}
#endif

static void cuda_init(void) {
    // OSIR_CUDA_DRIVER: otra biblioteca con la API del driver (las pruebas usan una
    // que ejecuta los kernels en la CPU).
    const char *path = getenv("OSIR_CUDA_DRIVER");
    void *lib = dlopen(path && *path ? path : "libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return;
#define CU_SYM(field, name) if (!(*(void **)&cu.field = dlsym(lib, name))) return
    CU_SYM(init, "cuInit");
    CU_SYM(device_get, "cuDeviceGet");
    CU_SYM(primary_ctx, "cuDevicePrimaryCtxRetain");
    CU_SYM(set_ctx, "cuCtxSetCurrent");
    CU_SYM(load, "cuModuleLoadData");
    CU_SYM(unload, "cuModuleUnload");
    CU_SYM(function, "cuModuleGetFunction");
    CU_SYM(alloc, "cuMemAlloc_v2");
    CU_SYM(release, "cuMemFree_v2");
    CU_SYM(to_device, "cuMemcpyHtoD_v2");
    CU_SYM(to_host, "cuMemcpyDtoH_v2");
    CU_SYM(launch, "cuLaunchKernel");
    CU_SYM(sync, "cuCtxSynchronize");
#undef CU_SYM
    *(void **)&cu.device_name = dlsym(lib, "cuDeviceGetName");
    *(void **)&cu.mem_info = dlsym(lib, "cuMemGetInfo_v2");
    *(void **)&cu.fill = dlsym(lib, "cuMemsetD8_v2");
    *(void **)&cu.alloc_host = dlsym(lib, "cuMemAllocHost_v2");
    *(void **)&cu.pin = dlsym(lib, "cuMemHostRegister_v2");
    *(void **)&cu.unpin = dlsym(lib, "cuMemHostUnregister");
    *(void **)&cu.free_host = dlsym(lib, "cuMemFreeHost");
    *(void **)&cu.to_device_async = dlsym(lib, "cuMemcpyHtoDAsync_v2");
    *(void **)&cu.function_attribute = dlsym(lib, "cuFuncGetAttribute");
    *(void **)&cu.device_attribute = dlsym(lib, "cuDeviceGetAttribute");
    *(void **)&cu.load_ex = dlsym(lib, "cuModuleLoadDataEx");
    *(void **)&cu.va_reserve = dlsym(lib, "cuMemAddressReserve");
    *(void **)&cu.va_free = dlsym(lib, "cuMemAddressFree");
    *(void **)&cu.page_create = dlsym(lib, "cuMemCreate");
    *(void **)&cu.page_map = dlsym(lib, "cuMemMap");
    *(void **)&cu.page_access = dlsym(lib, "cuMemSetAccess");
    *(void **)&cu.page_unmap = dlsym(lib, "cuMemUnmap");
    *(void **)&cu.page_grain = dlsym(lib, "cuMemGetAllocationGranularity");
    *(void **)&cu.copy = dlsym(lib, "cuMemcpyDtoD_v2");
    // Los nodos de kernel con la estructura _v2 (la de v1 más dos campos al final, que se
    // dejan a cero): sirve también para los símbolos sin sufijo.
#define CU_OPT(field, name) (*(void **)&cu.field = dlsym(lib, name "_v2")) || (*(void **)&cu.field = dlsym(lib, name))
    CU_OPT(graph_add_kernel, "cuGraphAddKernelNode");
    CU_OPT(graph_exec_set, "cuGraphExecKernelNodeSetParams");
#undef CU_OPT
    *(void **)&cu.graph_create = dlsym(lib, "cuGraphCreate");
    *(void **)&cu.graph_instantiate = dlsym(lib, "cuGraphInstantiateWithFlags");
    *(void **)&cu.graph_launch = dlsym(lib, "cuGraphLaunch");
    *(void **)&cu.graph_exec_destroy = dlsym(lib, "cuGraphExecDestroy");
    *(void **)&cu.graph_destroy = dlsym(lib, "cuGraphDestroy");
    *(void **)&cu.event_create = dlsym(lib, "cuEventCreate");
    *(void **)&cu.event_record = dlsym(lib, "cuEventRecord");
    *(void **)&cu.event_elapsed = dlsym(lib, "cuEventElapsedTime");
    int dev;
    if (cu.init(0) || cu.device_get(&dev, 0) || cu.primary_ctx(&cu.ctx, dev)) return;
    if (!cu.device_attribute || cu.device_attribute(&cuda_procesadores, 16, dev)) cuda_procesadores = 0;
    // OSIR_CUDA_PROCESADORES=N: otros, para medir. Con 0, ninguna forma `once`.
    const char *procesadores = getenv("OSIR_CUDA_PROCESADORES");
    if (procesadores) cuda_procesadores = atoi(procesadores);
    OBS(obs_engancha();)
    cu.ready = 1;
}

static int cuda_ready(const char *source) {
    static const char mark[] = "// osir-ptx\n";
    if (!source || strncmp(source, mark, sizeof mark - 1)) return 0;
    pthread_once(&cuda_once, cuda_init);
    return cu.ready;
}

// El planificador serializa los lanzamientos: la caché de módulos y la memoria del
// dispositivo (que solo crece) no necesitan más cerrojo.
enum { CUDA_MODULES = 256 };
enum { CUDA_FORMAS = 8 };
// `fn`: la función del kernel o, si un producto con núcleos tensor trae varias formas, una por forma.
static struct { const char *source; cu_mod mod; cu_fn fn[CUDA_FORMAS]; int shared; unsigned caben; unsigned hilos[CUDA_FORMAS]; } cuda_modules[CUDA_MODULES];
static unsigned cuda_cargados;

// 32 si el kernel reparte un `fold` en un warp por fila (segunda línea del blob).
static unsigned cuda_lanes(const char *source) {
    static const char mark[] = "// osir-ptx\n// osir-lanes 32\n";
    return strncmp(source, mark, sizeof mark - 1) ? 1 : 32;
}
/* El número en `*p` + 1, o el del argumento `i` si es «@i». 0 si no lo hay. Deja `*p` detrás. */
static uint64_t cuda_dato(const task *t, char **p) {
    if ((*p)[1] != '@') return strtoull(*p + 1, p, 10);
    const uint64_t i = strtoull(*p + 2, p, 10);
    if (i >= t->count || t->args[i].kind != VALUE) return 0;
    const buffer a = t->args[i];
    return a.size == 8 ? *(const uint64_t *)a.ptr : a.size == 4 ? *(const uint32_t *)a.ptr : 0;
}
/* Warps de un kernel por teselas, según lo que sigue a «// osir-tile » en su tercera línea: «N», uno
   por cada N elementos; o «N UNA R T1,T2 n g…», los justos. Con `n` elementos por fila, una tesela
   lleva UNA de una sola fila, o R de T filas: el mayor T, si hay `g` que los divida a todos y a la primera.
   Con «R1,R2», cada T lleva sus R: van por bloques de la mayor, con las teselas de los pasos enteros
   y las del resto, que usa el menor T en que cabe.
   `n` y los `g` son números o «@i», el argumento i. El kernel lo calcula todo con cualquier número. */
static uint64_t cuda_tile_warps(const task *t, const char *mark, uint64_t rows, uint64_t start) {
    char *p;
    const uint64_t tile = strtoull(mark, &p, 10), todos = (rows + tile - 1) / tile;
    if (*p != ' ') return todos;
    const uint64_t una = strtoull(p, &p, 10);
    uint64_t rs[8], ts[8], paso = 1, n = 0, bloque = 0;
    int nr = 0, nt = 0, grupos = 0, cabe = 255;
    do rs[nr++] = strtoull(p + 1, &p, 10);
    while (*p == ',' && nr < 8);
    do ts[nt++] = strtoull(p + 1, &p, 10);
    while (*p == ',' && nt < 8);
    if (*p != ' ' || (nr > 1 && nr != nt)) return todos;
    for (int i = 0; i < nt; ++i) {
        if (i >= nr) rs[i] = rs[0];
        if (rs[i] > bloque) bloque = rs[i];
    }
    for (int primero = 1; *p == ' '; primero = 0) {
        const uint64_t v = cuda_dato(t, &p);
        if (!v) return todos;
        if (primero) {
            n = v;
            if (start / n == (start + rows - 1) / n) return (rows + una - 1) / una;
            if (start % n || rows % n) return todos;
            continue;
        }
        ++grupos;
        for (int i = 0; i < nt; ++i) if (v % ts[i]) cabe &= ~(1 << i);
    }
    if (!n) return todos;
    int entera = -1, resto = 0;
    for (int i = 0; i < nt; ++i)
        if (cabe >> i & 1 && ts[i] > paso && (!grupos || start / n % ts[i] == 0)) paso = ts[i], entera = i;
    const uint64_t filas = rows / n;
    if (entera < 0) return (n + una - 1) / una * filas;
    while (ts[resto] < filas % paso) ++resto;
    return (n + bloque - 1) / bloque * (filas / paso * (bloque / rs[entera]) + (filas % paso ? bloque / rs[resto] : 0));
}
/* Las formas de un producto con núcleos tensor: tras la línea de las teselas, «// osir-forma DESDE HILOS A B NOMBRE» por
   cada una. Desde DESDE filas de entrada se lanza la función NOMBRE, con un warp por cada A filas de pesos y B de entrada
   y bloques de HILOS. Con «uC» tras DESDE, solo si los bloques caben a la vez en la tarjeta, C por procesador, y ocupan al menos la mitad
   de los sitios: con pocos más, casi todos los procesadores esperan a los que llevan otro. Todas dan los mismos bits. Con B = 1 cada warp
   va por su cuenta (una fila de la salida, o varias), el bloque puede ser menor y DESDE cuenta warps. Devuelve cuántas hay. */
typedef struct {
    uint64_t desde, hilos, a, b, unica; // `unica`: cuántos bloques a la vez en cada procesador; 0 si vale siempre
    char nombre[24];
} cuda_forma;
static int cuda_formas(const char *source, cuda_forma *f) {
    static const char tile[] = "// osir-ptx\n// osir-lanes 32\n// osir-tile ", mark[] = "// osir-forma ";
    if (strncmp(source, tile, sizeof tile - 1)) return 0;
    int n = 0;
    for (const char *p = strchr(source + sizeof tile - 1, '\n'); p && n < CUDA_FORMAS && !strncmp(p + 1, mark, sizeof mark - 1); ++n) {
        char *q = (char *)p + sizeof mark;
        uint64_t v[4];
        v[0] = strtoull(q, &q, 10);
        const uint64_t unica = *q == 'u' ? strtoull(q + 1, &q, 10) : 0;
        for (int i = 1; i < 4; ++i) v[i] = strtoull(q, &q, 10);
        const size_t largo = strcspn(q + 1, "\n");
        // El bloque, de 32 en 32 hilos y hasta los 1024 de CUDA.
        if (*q != ' ' || !largo || largo >= sizeof f->nombre || !v[1] || v[1] > 1024 || v[1] % 32 || !v[2] || !v[3]) return 0;
        f[n] = (cuda_forma){.desde = v[0], .hilos = v[1], .a = v[2], .b = v[3], .unica = unica};
        memcpy(f[n].nombre, q + 1, largo);
        p = q + 1 + largo;
    }
    return n;
}
static uint64_t cuda_warps(const cuda_forma *f, uint64_t pesos, uint64_t filas, uint64_t lotes) {
    return (pesos + f->a - 1) / f->a * ((filas + f->b - 1) / f->b) * lotes;
}
/* La forma para `rows` elementos desde `start`, y sus warps en `*warps`: la última que empieza en las filas de entrada que
   hay, o antes, a la que le bastan las de pesos y que está en `caben`. La primera si es un tramo que irá elemento a elemento. */
static int cuda_elige(const task *t, const cuda_forma *f, int n, unsigned caben, uint64_t rows, uint64_t start, uint64_t *warps) {
    // Tras cuatro números, el de filas de pesos y, si cambian cada tantas filas de entrada, cuántas lleva cada lote.
    char *p = (char *)t->source + sizeof "// osir-ptx\n// osir-lanes 32\n// osir-tile" - 1;
    strtoull(p, &p, 10);
    if (*p == '\n') { // Un warp por cada A elementos, sin más: DESDE son warps.
        *warps = (rows + f[0].a - 1) / f[0].a;
        int i = n - 1;
        while (i && (f[i].desde > *warps || !(caben >> i & 1))) --i;
        return i;
    }
    for (int i = 1; i < 4; ++i) strtoull(p, &p, 10);
    uint64_t pesos = cuda_dato(t, &p), lotes = 1;
    const int por_lotes = *p == ' ';
    const uint64_t lote = por_lotes ? cuda_dato(t, &p) : 0;
    *warps = (rows + f[0].a - 1) / f[0].a;
    if (!pesos || (por_lotes && !lote)) return 0;
    // Con varias filas de entrada van todas las de pesos: el núcleo no escribe las que quedan antes o después del tramo. Con varios lotes,
    // igual con las filas de cada uno.
    const uint64_t primera = start / pesos, ultima = (start + rows - 1) / pesos;
    uint64_t filas = ultima - primera + 1;
    if (filas == 1) pesos = rows;
    if (lote && ultima / lote != primera / lote) lotes = ultima / lote - primera / lote + 1, filas = lote;
    int i = n - 1;
    for (; i; --i) {
        if (f[i].desde > filas || f[i].a > pesos || !(caben >> i & 1)) continue;
        if (!f[i].unica) break;
        const uint64_t bloque = f[i].hilos / 32, bloques = (cuda_warps(f + i, pesos, filas, lotes) + bloque - 1) / bloque, hay = f[i].unica * (uint64_t)cuda_procesadores;
        if (bloques <= hay && 2 * bloques >= hay) break;
    }
    if (f[i].a <= pesos) *warps = cuda_warps(f + i, pesos, filas, lotes);
    return i;
}
/* Hilos para `rows` elementos desde `start`: `lanes` por elemento o, si el kernel va por teselas
   (tercera línea, «// osir-tile …»), un warp por tesela. 0 si no caben en 32 bits. */
static uint64_t cuda_threads(const task *t, uint64_t rows, uint64_t start) {
    static const char mark[] = "// osir-ptx\n// osir-lanes 32\n// osir-tile ";
    if (!rows || rows > UINT32_MAX) return 0;
    const uint64_t threads = strncmp(t->source, mark, sizeof mark - 1)
        ? rows * cuda_lanes(t->source) : cuda_tile_warps(t, t->source + sizeof mark - 1, rows, start) * 32;
    return threads > UINT32_MAX ? 0 : threads;
}
static cu_ptr cuda_mem;
static size_t cuda_cap;

// OSIR_CUDA_REGS=N: tope de registros por hilo que se le pide al driver, para medir. Con menos caben
// más warps a la vez; lo que no quepa va a memoria local (OSIR_TRACE_DEVICES=1 dice cuánta).
// El código máquina que `osirc` ha dejado tras el texto de un kernel (osir_llvm::cuda::blob), o NULL. OSIR_CUDA_PTX=1 lo pasa por alto.
static const char *cuda_maquina(const char *source) {
    static const char mark[] = "// osir-cubin ";
    static int ptx = -1;
    if (ptx < 0) {
        const char *e = getenv("OSIR_CUDA_PTX");
        ptx = e && !strcmp(e, "1");
    }
    if (ptx) return NULL;
    const size_t n = strlen(source);
    const char *p = source + n;
    if (n < sizeof mark || p[-1] != '\n') return NULL;
    for (--p; p > source && p[-1] != '\n';) --p;
    return strncmp(p, mark, sizeof mark - 1) ? NULL : source + ((n + 1 + 15) & ~(size_t)15);
}

static cu_result cuda_load(cu_mod *mod, const char *source) {
    OBS(OBS_DE(source);)
    static int regs = -1;
    if (regs < 0) {
        const char *e = getenv("OSIR_CUDA_REGS");
        regs = e ? atoi(e) : 0;
        if (regs < 16 || regs > 255) regs = 0;
    }
    if (!regs) {
        // Ya compilado para esta GPU. Si es otra, o el driver no lo admite, el PTX: tarda más, y da lo mismo.
        const char *maquina = cuda_maquina(source);
        const cu_result r = maquina ? cu.load(mod, maquina) : 1;
        if (maquina && r && r != 2 && getenv("OSIR_TRACE_DEVICES")) fprintf(stderr, "osir: el código máquina de un kernel no vale para esta GPU (error %d); se compila su PTX\n", r);
        return r && r != 2 ? cu.load(mod, source) : r;
    }
    int option = 0; // CU_JIT_MAX_REGISTERS
    void *value = (void *)(uintptr_t)regs;
    return cu.load_ex ? cu.load_ex(mod, source, 1, &option, &value) : 1;
}

// El hueco de un kernel en cuda_modules: el suyo o, si aún no está cargado, donde iría.
static unsigned cuda_slot(const char *source) {
    // Direccionamiento abierto: con una entrada por hueco, dos kernels que se alternan en
    // el mismo hueco recargaban su módulo en cada llamada (~0,3 ms), y cuáles chocaban
    // dependía de dónde cargara el sistema la biblioteca: unas ejecuciones iban bien y
    // otras no. Solo se descarta un módulo con la tabla llena.
    const unsigned h = (unsigned)(((uintptr_t)source * UINT64_C(11400714819323198485)) >> 56);
    for (unsigned k = 0; k < CUDA_MODULES; ++k) {
        const unsigned s = (h + k) % CUDA_MODULES;
        if (cuda_modules[s].source == source || !cuda_modules[s].source) return s;
    }
    return h % CUDA_MODULES;
}

// Los que el driver no admite. Se dice una vez cada uno, y no se vuelve a compilar: la CPU da lo mismo, pero en un modelo tarda
// cien veces más, y sin decirlo solo se ve una tarjeta parada.
static const char *cuda_rechazados[CUDA_MODULES];
static cu_fn cuda_rechaza(const char *source, cu_result r) {
    unsigned i = 0;
    while (i < CUDA_MODULES - 1 && cuda_rechazados[i]) ++i;
    cuda_rechazados[i] = source;
    const char *name;
    const int n = fuente_nombre(source, &name);
    char log[512] = "";
    if (r && cu.load_ex) { // CU_JIT_ERROR_LOG_BUFFER y su tamaño
        int options[] = {5, 6};
        void *values[] = {log, (void *)(uintptr_t)(sizeof log - 1)};
        cu_mod mod;
        if (!cu.load_ex(&mod, source, 2, options, values)) cu.unload(mod);
        log[strcspn(log, "\n")] = 0;
    }
    fprintf(stderr, "osir: el driver de NVIDIA no admite el kernel %.*s (error %d%s%s); va a la CPU\n", n, name, r, *log ? ": " : "", log);
    return NULL;
}

// Los que no caben ni soltando los grafos. Se dice una vez cada uno. Puede haber sitio luego, pero compilarlo cada vez para nada cuesta
// más que calcularlo: se prueba como mucho una vez por segundo.
static int cuda_graphs_cede(void);
static struct { const char *source; uint64_t cuando; } cuda_sin_sitio[16];
static int cuda_espera_sitio(const char *source) {
    for (unsigned i = 0; i < 16; ++i)
        if (cuda_sin_sitio[i].source == source) return now_ns() - cuda_sin_sitio[i].cuando < 1000000000u;
    return 0;
}
static cu_fn cuda_no_cabe(const char *source) {
    unsigned i = 0, viejo = 0;
    for (; i < 16 && cuda_sin_sitio[i].source && cuda_sin_sitio[i].source != source; ++i)
        if (cuda_sin_sitio[i].cuando < cuda_sin_sitio[viejo].cuando) viejo = i;
    if (i == 16) i = viejo;
    if (cuda_sin_sitio[i].source != source) {
        const char *name;
        const int n = fuente_nombre(source, &name);
        fprintf(stderr, "osir: en la tarjeta no queda memoria para el kernel %.*s; va a la CPU mientras no la haya\n", n, name);
    }
    cuda_sin_sitio[i].source = source;
    cuda_sin_sitio[i].cuando = now_ns();
    return NULL;
}

static cu_fn cuda_function(const char *source) {
    const unsigned slot = cuda_slot(source);
    if (cuda_modules[slot].source == source) return cuda_modules[slot].fn[0];
    cu_mod mod;
    cu_fn fn[CUDA_FORMAS] = {0};
    for (unsigned i = 0; i < CUDA_MODULES && cuda_rechazados[i]; ++i)
        if (cuda_rechazados[i] == source) return NULL;
    if (cuda_espera_sitio(source)) return NULL;
    cuda_forma formas[CUDA_FORMAS];
    const int n = cuda_formas(source, formas);
    cu_result mal;
    // Sin memoria (2) no es culpa del kernel. Los grafos solo ahorran tiempo, así que le dejan su sitio. Desde CUDA 12.2 el controlador
    // deja la carga para cuando se pide la función, y es ahí donde lo dice.
    do {
        mal = cuda_load(&mod, source);
        for (int i = 0; !mal && (i < n || !i); ++i)
            if ((mal = cu.function(fn + i, mod, n ? formas[i].nombre : "osir_loop"))) cu.unload(mod);
    } while (mal == 2 && cuda_graphs_cede());
    if (mal) return mal == 2 ? cuda_no_cabe(source) : cuda_rechaza(source, mal);
    // Las formas cuyo bloque admite CUDA con los registros que ha dado el driver (atributo 0). Si no se sabe, todas.
    unsigned caben = 0;
    for (int i = 0, max; i < n; ++i) {
        unsigned hilos = (unsigned)formas[i].hilos;
        const int sabe = cu.function_attribute && !cu.function_attribute(&max, 0, fn[i]) && max > 0;
        while (sabe && formas[i].b == 1 && hilos > (unsigned)max && hilos > 32) hilos = hilos / 64 * 32;
        cuda_modules[slot].hilos[i] = hilos;
        if (!sabe || hilos <= (unsigned)max) caben |= 1u << i;
    }
    cuda_modules[slot].caben = caben;
    if (cuda_modules[slot].mod) cu.unload(cuda_modules[slot].mod);
    cuda_modules[slot].mod = mod;
    cuda_modules[slot].source = source;
    memcpy(cuda_modules[slot].fn, fn, sizeof fn);
    // ¿Reserva memoria compartida por bloque (atributo 1)? Si no se sabe, como si la reservara.
    if (!cu.function_attribute || cu.function_attribute(&cuda_modules[slot].shared, 1, fn[0])) cuda_modules[slot].shared = 1;
    ++cuda_cargados;
    return fn[0];
}

// La copia en la GPU de la zona residente que contiene [p, p+n), puesta al día; 0 si
// no hay zona o no cabe (entonces el buffer se copia como cualquier otro). La copia
// conserva la alineación del host módulo 256, así que los accesos alineados siguen
// alineados.
// La zona residente que contiene [p, p+n), o NULL.
static resident *cuda_zone(const char *p, uint64_t n) {
    // La única zona que puede contener p es la última que empieza en p o antes.
    size_t i = resident_upto(p);
    if (!i) return NULL;
    resident *r = &residents[i - 1];
    return p + n <= r->ptr + r->bytes ? r : NULL;
}

// La función de un kernel. Con OSIR_TRACE_DEVICES, al cargarlo dice sus registros por hilo (con más
// caben menos warps a la vez) y sus bytes de memoria local (distintos de 0: vuelca registros).
static cu_fn cuda_kernel(const char *source) {
    const unsigned antes = cuda_cargados;
    cu_fn fn = cuda_function(source);
    int regs, local;
    if (cuda_cargados != antes && cu.function_attribute && getenv("OSIR_TRACE_DEVICES")) {
        cuda_forma f[CUDA_FORMAS];
        const int formas = cuda_formas(source, f);
        const cu_fn *fns = cuda_modules[cuda_slot(source)].fn;
        const char *name;
        const int n = fuente_nombre(source, &name);
        for (int i = 0; i < formas || !i; ++i) {
            if (cu.function_attribute(&regs, 4, fns[i]) || cu.function_attribute(&local, 3, fns[i])) break;
            fprintf(stderr, "osir cuda kernel=%.*s", n, name);
            if (formas) fprintf(stderr, " forma=%dx%d filas>=%d%s", (int)f[i].a, (int)f[i].b, (int)f[i].desde,
                                cuda_modules[cuda_slot(source)].caben >> i & 1 ? "" : " no-cabe");
            fprintf(stderr, " regs=%d local=%d\n", regs, local);
        }
    }
    return fn;
}
// La función, los hilos y el bloque con los que se lanza un bucle. `block` es el de quien no trae el suyo. -1 si no se puede.
static int cuda_reparto(const task *t, uint64_t rows, uint64_t start, cu_fn *fn, uint64_t *threads, unsigned *block) {
    *fn = cuda_kernel(t->source);
    if (!*fn) return -1;
    cuda_forma f[CUDA_FORMAS];
    const int n = rows && rows <= UINT32_MAX ? cuda_formas(t->source, f) : 0;
    if (n) {
        const unsigned slot = cuda_slot(t->source), caben = cuda_modules[slot].caben;
        int i = cuda_elige(t, f, n, caben, rows, start, threads);
        // Si la que toca no se puede lanzar, la que sí: con menos filas de pesos que las suyas va elemento a elemento, y da lo mismo.
        if (!(caben >> i & 1)) {
            if (!caben) return -1;
            i = __builtin_ctz(caben);
            const cuda_forma sola = f[i];
            cuda_elige(t, &sola, 1, 1, rows, start, threads);
        }
        *threads = *threads > UINT32_MAX / 32 ? 0 : *threads * 32;
        *fn = cuda_modules[slot].fn[i];
        *block = cuda_modules[slot].hilos[i];
    } else *threads = cuda_threads(t, rows, start);
    return *threads ? 0 : -1;
}

// La memoria de las zonas residentes. El driver reserva de 2 en 2 MiB, así que una reserva por zona pierde
// de media 1 MiB en cada una, y un modelo con varias conversaciones tiene cientos. Van juntas en bloques:
// cada bloque nuevo es tan grande como lo ya reservado, entre 2 y 64 MiB, o lo justo para una zona que no
// quepa o si no queda memoria. Un bloque sin zonas se devuelve. Con `devices` tomado.
enum { CUDA_GRANO = 2 << 20, CUDA_BLOQUE_MAX = 64 << 20 };
typedef struct { uint64_t at, bytes; } cuda_trozo;
typedef struct { cu_ptr base; uint64_t bytes; cuda_trozo *v; size_t n, cap; } cuda_monton;
static cuda_monton *cuda_montones;
static size_t cuda_montones_n, cuda_montones_cap;
static uint64_t cuda_montones_bytes;

static int cuda_zone_alloc(cu_ptr *p, uint64_t bytes) {
    bytes = (bytes + 255) & ~UINT64_C(255);
    cuda_monton *b = NULL;
    size_t donde = 0;
    uint64_t at = 0, menor = UINT64_MAX;
    // El hueco más justo entre los de todos los bloques. Sus trozos van por orden.
    for (size_t i = 0; i < cuda_montones_n; ++i) {
        cuda_monton *m = &cuda_montones[i];
        uint64_t desde = 0;
        for (size_t k = 0; k <= m->n; ++k) {
            const uint64_t hueco = (k < m->n ? m->v[k].at : m->bytes) - desde;
            if (hueco >= bytes && hueco < menor) menor = hueco, b = m, donde = k, at = desde;
            if (k < m->n) desde = m->v[k].at + m->v[k].bytes;
        }
    }
    if (!b) {
        if (cuda_montones_n == cuda_montones_cap) {
            const size_t cap = cuda_montones_cap ? 2 * cuda_montones_cap : 16;
            cuda_monton *v = realloc(cuda_montones, cap * sizeof *v);
            if (!v) return -1;
            cuda_montones = v;
            cuda_montones_cap = cap;
        }
        const uint64_t justo = (bytes + CUDA_GRANO - 1) & ~(uint64_t)(CUDA_GRANO - 1);
        uint64_t pide = cuda_montones_bytes < CUDA_BLOQUE_MAX ? cuda_montones_bytes : CUDA_BLOQUE_MAX;
        if (pide < justo) pide = justo;
        cu_ptr base;
        if (cu.alloc(&base, pide) && (pide == justo || cu.alloc(&base, pide = justo))) return -1;
        b = &cuda_montones[cuda_montones_n++];
        *b = (cuda_monton){.base = base, .bytes = pide};
        cuda_montones_bytes += pide;
    }
    if (b->n == b->cap) {
        const size_t cap = b->cap ? 2 * b->cap : 8;
        cuda_trozo *v = realloc(b->v, cap * sizeof *v);
        if (!v) return -1; // Un bloque recién creado se queda vacío, para la siguiente.
        b->v = v;
        b->cap = cap;
    }
    memmove(b->v + donde + 1, b->v + donde, (b->n++ - donde) * sizeof *b->v);
    b->v[donde] = (cuda_trozo){at, bytes};
    *p = b->base + at;
    return 0;
}

static void cuda_zone_release(cu_ptr p) {
    for (size_t i = 0; i < cuda_montones_n; ++i) {
        cuda_monton *b = &cuda_montones[i];
        if (p < b->base || p - b->base >= b->bytes) continue;
        size_t k = 0;
        while (k < b->n && b->v[k].at != p - b->base) ++k;
        if (k == b->n) return;
        memmove(b->v + k, b->v + k + 1, (--b->n - k) * sizeof *b->v);
        if (b->n) return;
        cu.release(b->base);
        cuda_montones_bytes -= b->bytes;
        free(b->v);
        *b = cuda_montones[--cuda_montones_n];
        return;
    }
}

// Zonas por páginas (osir_rt_residente_paginas). Cada una reserva sus direcciones, que no ocupan, y ve en ellas páginas de
// la reserva común, que se piden todas de una vez al preparar el programa: así a mitad de una respuesta no puede
// faltar memoria que se contaba con tener, y poner una página cuesta unos 0,1 ms en vez de pedirla. Una página la pueden ver
// varias zonas; vuelve a la reserva cuando no la ve ninguna. Todo, con `devices` tomado.
typedef struct { unsigned long long h; uint32_t la_ven; } cuda_hoja;
typedef struct cuda_libro { uint32_t sitios, anillo, cual[]; } cuda_libro; // cual: la página de cada sitio, desde 1; 0, ninguna
static cuda_hoja *cuda_hojas;
static uint32_t *cuda_sueltas; // Las que no ve nadie: la última es la siguiente que se usa.
static uint32_t cuda_hojas_n, cuda_sueltas_n;
static uint64_t cuda_hoja_bytes;
static cu_ptr cuda_mesa; // Direcciones para una página, para copiar en ella antes de ponerla en su sitio.
static const cu_page_kind cuda_hoja_como = {.type = 1, .where = 1};
static int cuda_bind(void);
static void cuda_wait(void);

static uint64_t cuda_paginas(uint64_t bytes, uint64_t *grano, uint64_t *libres) {
    pthread_once(&cuda_once, cuda_init);
    if (!cu.ready || !cu.va_reserve || !cu.va_free || !cu.page_create || !cu.page_map || !cu.page_access || !cu.page_unmap ||
        !cu.page_grain || !cu.copy || cuda_bind())
        return 0;
    if (!cuda_hoja_bytes) {
        size_t g;
        if (cu.page_grain(&g, &cuda_hoja_como, 0) || !g || cu.va_reserve(&cuda_mesa, g, 0, 0, 0)) return 0;
        cuda_hoja_bytes = g;
    }
    const uint64_t quiere = bytes / cuda_hoja_bytes;
    if (quiere > cuda_hojas_n && quiere < UINT32_MAX) {
        cuda_hoja *h = realloc(cuda_hojas, quiere * sizeof *h);
        if (h) cuda_hojas = h;
        uint32_t *s = realloc(cuda_sueltas, quiere * sizeof *s);
        if (s) cuda_sueltas = s;
        while (h && s && cuda_hojas_n < quiere) {
            cuda_hoja nueva = {0};
            if (cu.page_create(&nueva.h, cuda_hoja_bytes, &cuda_hoja_como, 0)) break;
            cuda_hojas[cuda_hojas_n++] = nueva;
            cuda_sueltas[cuda_sueltas_n++] = cuda_hojas_n;
        }
    }
    *grano = cuda_hoja_bytes;
    *libres = cuda_sueltas_n;
    return cuda_hojas_n;
}

static int cuda_libro_abre(resident *r, uint64_t anillo) {
    const uint64_t g = cuda_hoja_bytes;
    if (!cuda_hojas_n || cuda_bind() || anillo % g || (anillo && r->bytes > 2 * anillo)) return -1;
    const uint64_t sitios = (r->bytes + g - 1) / g;
    if (sitios > UINT32_MAX) return -1;
    cuda_libro *b = calloc(1, sizeof *b + sitios * sizeof *b->cual);
    cu_ptr d;
    if (!b || cu.va_reserve(&d, sitios * g, 0, 0, 0)) {
        free(b);
        return -1;
    }
    b->sitios = (uint32_t)sitios;
    b->anillo = anillo / g < sitios ? (uint32_t)(anillo / g) : 0;
    r->libro = b;
    r->device = d;
    return 0;
}

// Los bytes de una vuelta del anillo, o 0.
static uint64_t cuda_vuelta(const resident *r) { return r->libro ? r->libro->anillo * cuda_hoja_bytes : 0; }

static uint32_t cuda_sitio(const cuda_libro *b, uint64_t s) { return (uint32_t)(b->anillo ? s % b->anillo : s); }

static void cuda_hoja_suelta(uint32_t hoja) {
    if (!--cuda_hojas[hoja - 1].la_ven) cuda_sueltas[cuda_sueltas_n++] = hoja;
}

static int cuda_hoja_pon(cu_ptr d, uint32_t hoja) {
    static const cu_page_access todo = {.where = 1, .flags = 3};
    if (cu.page_map(d, cuda_hoja_bytes, 0, cuda_hojas[hoja - 1].h, 0)) return -1;
    if (!cu.page_access(d, cuda_hoja_bytes, &todo, 1)) return 0;
    cu.page_unmap(d, cuda_hoja_bytes);
    return -1;
}

// Quita la página del sitio `i`, en todas sus vueltas. Con la GPU parada.
static void cuda_sitio_quita(resident *r, uint32_t i) {
    cuda_libro *b = r->libro;
    for (uint64_t s = i; s < b->sitios; s += b->anillo ? b->anillo : b->sitios)
        cu.page_unmap(r->device + s * cuda_hoja_bytes, cuda_hoja_bytes);
    cuda_hoja_suelta(b->cual[i]);
    b->cual[i] = 0;
}

static int cuda_sitio_pon(resident *r, uint32_t i, uint32_t hoja) {
    cuda_libro *b = r->libro;
    const uint64_t vuelta = b->anillo ? b->anillo : b->sitios;
    for (uint64_t s = i; s < b->sitios; s += vuelta) {
        if (!cuda_hoja_pon(r->device + s * cuda_hoja_bytes, hoja)) continue;
        while (s >= vuelta && s > i) cu.page_unmap(r->device + (s -= vuelta) * cuda_hoja_bytes, cuda_hoja_bytes);
        return -1;
    }
    ++cuda_hojas[hoja - 1].la_ven;
    b->cual[i] = hoja;
    return 0;
}

static int cuda_ocupa(resident *r, uint64_t lo, uint64_t bytes) {
    cuda_libro *b = r->libro;
    if (!bytes) return 0;
    if (cuda_bind()) return -1;
    for (uint64_t s = lo / cuda_hoja_bytes; s <= (lo + bytes - 1) / cuda_hoja_bytes; ++s) {
        const uint32_t i = cuda_sitio(b, s), vieja = b->cual[i];
        if (vieja && cuda_hojas[vieja - 1].la_ven == 1) continue;
        if (!cuda_sueltas_n) return -1;
        const uint32_t nueva = cuda_sueltas[cuda_sueltas_n - 1];
        if (vieja) { // La ven otras: se sigue en una copia.
            cuda_wait();
            if (cuda_hoja_pon(cuda_mesa, nueva)) return -1;
            const int falla = cu.copy(cuda_mesa, r->device + i * cuda_hoja_bytes, cuda_hoja_bytes) || cu.sync();
            if (cu.page_unmap(cuda_mesa, cuda_hoja_bytes) || falla) return -1;
            cuda_sitio_quita(r, i);
        }
        if (cuda_sitio_pon(r, i, nueva)) return -1;
        --cuda_sueltas_n;
    }
    return 0;
}

// ¿Están las páginas de [lo, lo+bytes)? Con `propias`, ¿y no las ve nadie más?
static int cuda_estan(const resident *r, uint64_t lo, uint64_t bytes, int propias) {
    for (uint64_t s = lo / cuda_hoja_bytes; bytes && s <= (lo + bytes - 1) / cuda_hoja_bytes; ++s) {
        const uint32_t h = r->libro->cual[cuda_sitio(r->libro, s)];
        if (!h || (propias && cuda_hojas[h - 1].la_ven != 1)) return 0;
    }
    return 1;
}

// Lo que se va a escribir, ¿no lo ve ninguna otra zona?
static int cuda_suya(const char *p, uint64_t bytes) {
    const resident *r = cuda_zone(p, bytes);
    return !r || !r->libro || cuda_estan(r, (uint64_t)(p - r->ptr), bytes, 1);
}

// Sitio para una zona entera. Si no lo hay, los grafos, que solo ahorran tiempo, le dejan el suyo: lo que no está en la tarjeta se calcula
// en la CPU, que tarda cien veces más. Se intenta de nuevo como mucho una vez por segundo, por si algo ha acabado.
static int cuda_graphs_dejan(uint64_t);
static int cuda_zona_sitio(resident *r, cu_ptr *d, uint64_t bytes) {
    static int dicho;
    if (r->failed && now_ns() - r->failed < 1000000000u) return -1;
    int mal = cuda_zone_alloc(d, bytes);
    if (mal && !r->failed && cuda_graphs_dejan(bytes)) {
        cuda_wait();
        while ((mal = cuda_zone_alloc(d, bytes)) && cuda_graphs_cede()) {}
    }
    r->failed = mal ? now_ns() : 0;
    if (mal && !dicho) {
        dicho = 1;
        fprintf(stderr, "osir: en la tarjeta no caben %.0f MiB de los datos del programa: lo que se calcula con ellos va a la CPU mientras no haya sitio\n", (double)bytes / (1 << 20));
    }
    return mal;
}

// `ceros`: el host asegura que la zona está a cero, y si aún no está en la GPU se pone allí sin copiarla.
static cu_ptr cuda_resident_o_ceros(const char *p, uint64_t n, int *cold, int ceros, job *stats) {
    resident *r = cuda_zone(p, n);
    if (!r) return 0;
    // Una página que falta sería un error de dirección en la GPU: aquí, un fallo que se puede contar.
    if (r->libro && (!cuda_estan(r, (uint64_t)(p - r->ptr), n, 0) || !cuda_estan(r, r->lo, r->hi - r->lo, 1))) return 0;
    {
        const uint64_t skew = (uintptr_t)r->ptr & 255;
        if (!r->device) {
            cu_ptr d;
            if (cuda_zona_sitio(r, &d, r->bytes + skew)) return 0;
            OBS(obs.por = OBS_ZONA;)
            if (ceros && cu.fill ? cu.fill(d + skew, 0, r->bytes) : cu.to_device(d + skew, r->ptr, r->bytes)) {
                cuda_zone_release(d);
                return 0;
            }
            if (stats) stats->upload += r->bytes;
            r->device = d;
            r->lo = r->hi = 0;
            *cold = 1;
        } else if (r->lo < r->hi) {
            OBS(obs.por = OBS_CAMBIO;)
            if (cu.to_device(r->device + skew + r->lo, r->ptr + r->lo, r->hi - r->lo)) return 0;
            if (stats) stats->upload += r->hi - r->lo;
            r->lo = r->hi = 0;
        }
        if (stats) stats->resident += n;
        return r->device + skew + (uint64_t)(p - r->ptr);
    }
}

static cu_ptr cuda_resident(const char *p, uint64_t n, int *cold, job *stats) {
    return cuda_resident_o_ceros(p, n, cold, 0, stats);
}

static int cuda_bring(resident *, uint64_t, uint64_t);
static void cuda_mark_dirty(resident *, uint64_t, uint64_t);
static int cuda_bad;

static int64_t cuda_comparte(resident *x, resident *y, uint64_t bytes) {
    cuda_libro *a = x->libro, *b = y->libro;
    int cold;
    if (a->anillo || b->anillo || cuda_bind()) return -1;
    cuda_wait();
    // Lo que el host haya escrito en `y` y aún no esté allí.
    if (bytes && !cuda_resident(y->ptr, bytes, &cold, NULL)) return -1;
    const uint32_t n = (uint32_t)(bytes / cuda_hoja_bytes);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t hoja = b->cual[i];
        if (a->cual[i] == hoja) continue;
        if (a->cual[i]) cuda_sitio_quita(x, i);
        if (cuda_sitio_pon(x, i, hoja)) return -1;
    }
    const uint64_t hay = n * cuda_hoja_bytes;
    if (x->lo < hay) x->lo = x->hi > hay ? hay : 0;
    if (!x->lo && x->hi <= hay) x->hi = 0;
    if (hay) cuda_mark_dirty(x, 0, hay); // El host no lo tiene.
    OBS(x->escribe = y->escribe;)
    return (int64_t)hay;
}

// osir_rt_residente_suelta: lo que el modo lote dejó en la GPU vuelve antes al host.
static void cuda_drop(resident *r) {
    if (cu.set_ctx(cu.ctx)) return;
    if (r->dlo != r->dhi) {
        cuda_wait();
        OBS(obs.por = OBS_CPU;)
        if (cuda_bring(r, r->dlo, r->dhi)) cuda_bad = 1;
        r->dlo = r->dhi = 0;
    }
    if (r->fijada == 2) cu.unpin((void *)r->ptr);
    r->fijada = 0;
    cuda_wait(); // Quitarle el sitio a lo que se está usando sería un error de dirección.
    if (!r->libro) {
        cuda_zone_release(r->device);
        return;
    }
    for (uint32_t i = 0; i < r->libro->sitios && (!r->libro->anillo || i < r->libro->anillo); ++i)
        if (r->libro->cual[i]) cuda_sitio_quita(r, i);
    cu.va_free(r->device, r->libro->sitios * cuda_hoja_bytes);
    free(r->libro);
    r->libro = NULL;
}

// par_compact: trae los valores y la máscara de las filas [start, start+rows) y escribe
// los que se quedan a partir del desplazamiento que la primera pasada (en la CPU) dio a
// su bloque; tienen que llenar justo hasta el del bloque siguiente al último.
static int cuda_compact(job *j, buffer out, cu_ptr values, cu_ptr mask) {
    task *t = j->t;
    char *host = malloc(j->rows * out.size + j->rows);
    if (!host) return -1;
    unsigned char *keep = (unsigned char *)host + j->rows * out.size;
    int status = -1;
    OBS(obs.por = OBS_SALIDA;)
    if (cu.to_host(host, values, j->rows * out.size) || cu.to_host(keep, mask, j->rows)) goto out;
    const uint64_t *offsets = t->parts;
    uint64_t pos = offsets[j->start / t->chunk];
    const uint64_t end = offsets[(t->rows + t->chunk - 1) / t->chunk];
    for (uint64_t r = 0; r < j->rows; ++r) {
        if (!keep[r]) continue;
        if (pos >= end) goto out;
        memcpy((char *)out.ptr + pos * out.size, host + r * out.size, out.size);
        ++pos;
    }
    status = pos == end ? 0 : -1;
out:
    free(host);
    return status;
}

// Copia en el host de los argumentos pequeños (hasta CUDA_STAGE_ARG bytes cada uno): se
// suben de una vez, porque cada copia al dispositivo cuesta unos 5 µs y un kernel lleva
// una docena de argumentos.
static char *cuda_stage;
static size_t cuda_stage_cap;
// Lo que vuelve de la GPU en una copia: la salida y, detrás, la trampa.
static char *cuda_back;
static size_t cuda_back_cap;
enum { CUDA_STAGE_ARG = 4096 };

static int cuda_loop(job *j) {
    uint64_t start = j->trace ? now_ns() : 0;
    task *t = j->t;
    OBS(OBS_DE(t->source);)
    // El contexto se fija una vez por hilo: cuCtxSetCurrent tarda cientos de µs en la L4
    // aunque el contexto ya sea el actual.
    static __thread int bound;
    if (t->count > 30) return -1;
    if (!bound) {
        if (cu.set_ctx(cu.ctx)) return -1;
        bound = 1;
    }
    cu_fn fn;
    uint64_t threads;
    unsigned block = 256;
    if (cuda_reparto(t, j->rows, j->start, &fn, &threads, &block)) return -1;
    const uint64_t groups = (threads + block - 1) / block;
    const uint32_t rows = (uint32_t)j->rows;
    // Una sola reserva: cada argumento en su tramo alineado a 256 bytes. Primero los
    // grandes; detrás, seguidos, los pequeños que llevan datos del host (escalares,
    // longitudes, la trampa, entradas de hasta 4 KiB) y `osir_base`: esos se suben con
    // una sola copia. Las lecturas de memoria residente usan su copia y no ocupan tramo.
    size_t offset[33], bytes[33], total = 0;
    cu_ptr fixed[32] = {0};
    const void *src[33] = {0};
    const uint32_t zero = 0;
    for (uint64_t i = 0; i < t->count; ++i) {
        buffer a = t->args[i];
        uint64_t n = a.kind == FULL || ES_CUENTA(a) ? a.len : a.kind == TRAP || a.kind == COUNT || a.kind == VALUE ? 1
                   : a.kind == PARTIAL ? groups : j->rows;
        bytes[i] = n * a.size;
        if ((a.kind == FULL || a.kind == INPUT) && bytes[i] && resident_count && !j->copy)
            fixed[i] = cuda_resident((const char *)a.ptr + (a.kind == INPUT ? j->start * a.size : 0), bytes[i], &j->cold, j->trace ? j : NULL);
        if (fixed[i]) continue;
        if (a.kind == COUNT) src[i] = &rows;
        else if (a.kind == TRAP) src[i] = &zero;
        else if (a.kind == VALUE || a.kind == FULL || ES_CUENTA(a)) src[i] = a.ptr;
        else if (a.kind == INPUT) src[i] = (const char *)a.ptr + j->start * a.size;
    }
    src[t->count] = &j->start;
    bytes[t->count] = 8;
#define CUDA_SMALL(i) (src[i] && bytes[i] && bytes[i] <= CUDA_STAGE_ARG)
    // Las salidas, las últimas de las grandes: así una salida sola y la trampa (en los
    // pequeños, justo detrás) vuelven al host con una sola copia.
    for (int pass = 0; pass < 2; ++pass)
        for (uint64_t i = 0; i < t->count; ++i) {
            if (fixed[i] || CUDA_SMALL(i) || (t->args[i].kind == OUTPUT) != pass) continue;
            offset[i] = total;
            total += (bytes[i] + 255) & ~(size_t)255;
        }
    const size_t stage_lo = total;
    for (uint64_t i = 0; i <= t->count; ++i) {
        if (!CUDA_SMALL(i)) continue;
        offset[i] = total;
        total += (bytes[i] + 255) & ~(size_t)255;
    }
    const size_t stage_hi = total;
    // par_compact (`chunk`): al final, la máscara de filas que se quedan.
    offset[t->count + 1] = total;
    bytes[t->count + 1] = j->rows;
    if (t->chunk) total += (j->rows + 255) & ~(size_t)255;
    if (total > cuda_cap) {
        if (cuda_mem) cu.release(cuda_mem);
        cuda_mem = 0;
        cuda_cap = 0;
        if (cu.alloc(&cuda_mem, total)) return -1;
        cuda_cap = total;
    }
    cu_ptr ptrs[33];
    void *params[34] = {0}; // terminada en NULL (el driver no lo necesita; el simulado sí)
    if (t->chunk) {
        ptrs[t->count + 1] = cuda_mem + offset[t->count + 1];
        params[t->count + 1] = &ptrs[t->count + 1];
    }
    if (stage_hi - stage_lo > cuda_stage_cap) {
        char *grown = realloc(cuda_stage, stage_hi - stage_lo);
        if (!grown) return -1;
        cuda_stage = grown;
        cuda_stage_cap = stage_hi - stage_lo;
    }
    for (uint64_t i = 0; i <= t->count; ++i) {
        ptrs[i] = i < t->count && fixed[i] ? fixed[i] : cuda_mem + offset[i];
        params[i] = &ptrs[i];
        if (CUDA_SMALL(i)) memcpy(cuda_stage + (offset[i] - stage_lo), src[i], bytes[i]);
        else if (src[i] && bytes[i]) {
            OBS(obs.por = OBS_SUELTO;)
            if (cu.to_device(ptrs[i], src[i], bytes[i])) return -1;
            if (j->trace) j->upload += bytes[i];
        }
    }
    OBS(obs.por = OBS_PASO;)
    if (stage_hi > stage_lo && cu.to_device(cuda_mem + stage_lo, cuda_stage, stage_hi - stage_lo)) return -1;
    if (j->trace) j->upload += stage_hi - stage_lo;
    replay_slot *check = NULL;
    if (env_value(ENV_REPLAY)) {
        for (uint64_t i = 0; i < t->count; ++i)
            if (replay_mutable(t->args[i])) replay_save(&check, i, ptrs[i], bytes[i], cu.to_host);
        if (t->chunk) replay_save(&check, t->count + 1, ptrs[t->count + 1], j->rows, cu.to_host);
    }
    uint64_t submit = j->trace ? now_ns() : 0, sent = submit;
    int failed = 0;
    for (int pass = 0; ; ++pass) {
        if (cu.launch(fn, (unsigned)groups, 1, 1, block, 1, 1, 0, NULL, params, NULL)) { failed = 1; break; }
        sent = j->trace ? now_ns() : 0;
        failed = cu.sync();
        if (!check || failed) break;
        replay_check(check, pass, cu.to_host, cu.to_device, t->source);
        if (pass == 2) break;
    }
    replay_free(check);
    if (j->trace) {
        j->prepare_ns = submit - start;
        j->launch_ns = sent - submit;
        j->barrier_ns = now_ns() - sent;
    }
    if (failed) return -1;
    // Una salida sola (sin par_compact) de hasta 1 MiB vuelve con la trampa en una copia:
    // cada copia a host cuesta ~10 µs, y un gemv de un token es de pocas decenas.
    int outs = 0, out_i = -1, trap_i = -1;
    for (uint64_t i = 0; i < t->count; ++i) {
        if (t->args[i].kind == OUTPUT) ++outs, out_i = (int)i;
        if (t->args[i].kind == TRAP) trap_i = (int)i;
    }
    int joined = 0;
    if (outs == 1 && trap_i >= 0 && !t->chunk && CUDA_SMALL(trap_i) && offset[trap_i] > offset[out_i] &&
        stage_hi - offset[out_i] <= ((size_t)1 << 20) + CUDA_STAGE_ARG * 32) {
        const size_t span = stage_hi - offset[out_i];
        if (span > cuda_back_cap) {
            char *grown = realloc(cuda_back, span);
            if (grown) {
                cuda_back = grown;
                cuda_back_cap = span;
            }
        }
        if (span <= cuda_back_cap) {
            OBS(obs.por = OBS_SALIDA;)
            if (cu.to_host(cuda_back, ptrs[out_i], span)) return -1;
            if (j->trace) j->download += span;
            uint32_t trap;
            memcpy(&trap, cuda_back + (offset[trap_i] - offset[out_i]), 4);
            if (trap) return -1;
            buffer a = t->args[out_i];
            memcpy((char *)a.ptr + j->start * a.size, cuda_back, bytes[out_i]);
            joined = 1;
        }
    }
    for (uint64_t i = 0; i < t->count && !joined; ++i) {
        buffer a = t->args[i];
        if (a.kind != TRAP) continue;
        uint32_t trap = 0;
        OBS(obs.por = OBS_TRAMPA;)
        if (cu.to_host(&trap, ptrs[i], 4)) return -1;
        if (j->trace) j->download += 4;
        if (trap) return -1;
    }
    for (uint64_t i = 0; i < t->count; ++i) {
        buffer a = t->args[i];
        if (a.kind == OUTPUT && joined) continue;
        OBS(obs.por = OBS_SALIDA;)
        if (a.kind == OUTPUT && t->chunk) {
            if (cuda_compact(j, a, ptrs[i], ptrs[t->count + 1])) return -1;
        } else if (a.kind == OUTPUT) {
            if (cu.to_host((char *)a.ptr + j->start * a.size, ptrs[i], bytes[i])) return -1;
            if (j->trace) j->download += bytes[i];
        } else if (ES_CUENTA(a) && bytes[i]) {
            if (cu.to_host(a.ptr, ptrs[i], bytes[i])) return -1;
            if (j->trace) j->download += bytes[i];
        } else if (a.kind == PARTIAL && t->merge) {
            void *host = malloc(bytes[i]);
            if (!host || cu.to_host(host, ptrs[i], bytes[i])) {
                free(host);
                return -1;
            }
            t->merge(host, groups, &j->partial);
            free(host);
        }
    }
    return 0;
}
#undef CUDA_SMALL

// Modo lote (osir_rt_lote_inicio / osir_rt_lote_fin; el contrato, en osir_dot.c). Cada
// bucle se encola sin esperar a la GPU:
// - Las salidas tienen que estar en zonas residentes, y se quedan en la GPU. La zona
//   apunta como «más nuevo en el dispositivo» el tramo [dlo, dhi) que escribieron.
// - Las entradas que no son residentes, de hasta LOTE_COPY bytes, se copian al encolar
//   (el llamador promete no cambiarlas). Si no, el bucle sigue por el camino normal.
// - Los escalares, las longitudes, `osir_base` y la trampa de cada kernel van a una zona
//   de paso: se suben de una vez por tramo de LOTE_CHUNK kernels, y entonces se lanza el
//   tramo. Con memoria fijada (cuMemAllocHost) la copia es asíncrona y el host sigue
//   encolando mientras la GPU trabaja.
// Solo se espera a la GPU al final (o antes de un bucle que no se puede encolar), y
// entonces se leen todas las trampas con una copia. El host trae lo que la GPU escribió
// en tres casos:
// - cuando lo pide (osir_rt_residente_trae, p. ej. los logits);
// - cuando anuncia un cambio en esa zona (trae el resto del tramo);
// - antes de cualquier bucle fuera del lote, que puede leerlo en la CPU.
// Lo que un bucle fuera del lote escribe en una zona residente cuenta como un cambio
// anunciado: la próxima lectura en la GPU lo sube.
enum { LOTE_CHUNK = 48, LOTE_TRAPS = 16384, LOTE_COPY = 1 << 20 };
// Dos ajustes que se leen al abrir cada lote (cuda_knobs): así un solo proceso compara varios valores
// sin volver a subir los pesos. Lo medido en la L4, en docs/07 §5.108–5.110.
// - OSIR_LOTE_TOPES=trampas,grafos: cuántas trampas (una por kernel) y grafos caben hasta la siguiente
//   espera. Con más kernels se espera a la GPU a mitad del lote, y los tramos de detrás vuelven a los
//   primeros grafos, que se graban otra vez en cada lote.
// - OSIR_CUDA_BLOQUE=32, 64, 128 o 256: hilos por bloque, en vez de los que pida el programa con
//   osir_rt_lote_bloque o, si no pide nada, 256. Un bloque no deja sitio al siguiente hasta que acaba su
//   warp más lento, pero los pequeños no siempre ganan. Son siempre 256 en los kernels con memoria
//   compartida, que se reserva por bloque, y fuera del lote, donde las reducciones escriben un parcial
//   por bloque.
enum { LOTE_GRAPHS = 384 };
static uint64_t cuda_max_traps = LOTE_TRAPS;
static unsigned cuda_max_graphs = LOTE_GRAPHS, cuda_block = 256, cuda_block_asked = 256;
static int cuda_block_ok(uint32_t n) { return n == 32 || n == 64 || n == 128 || n == 256; }
static void cuda_ask_block(uint32_t n) { cuda_block_asked = cuda_block_ok(n) ? n : 256; }
typedef struct {
    cu_fn fn;
    unsigned groups, block, count;
    cu_ptr ptrs[33];
    cu_ptr fin[33];   // dónde acaba cada argumento en memoria residente; 0, los que van en el paso
    uint64_t escribe; // un bit por argumento: es una salida
    const char *source; // para OSIR_LOTE_TIEMPOS (los grafos no lo miran)
    uint64_t rows;
} cuda_queued;
static cuda_queued cuda_queue[LOTE_CHUNK];
static unsigned cuda_queued_n;
// Trampas en uso desde la última espera: la i-ésima está en los bytes [4i, 4i+4) del paso.
static uint64_t cuda_traps;
static const char *cuda_trap_source[LOTE_TRAPS];
static uint32_t cuda_trap_bits[LOTE_TRAPS];
static char *cuda_stage_host;
static cu_ptr cuda_stage_dev;
static size_t cuda_stage_used, cuda_stage_sent, cuda_stage_size;
static int cuda_stage_pinned;
// cuda_bad (declarada arriba): algo falló desde la última vez que se preguntó.
static size_t cuda_dirty;     // zonas con [dlo, dhi) sin traer (cota: suelta no la baja)
static char cuda_motivo[96];  // por qué falla el lote, para el aviso; vacío, el controlador
static uint64_t cuda_batch_kernels, cuda_batch_cpu, cuda_batch_chunks, cuda_batch_waits, cuda_batch_t0;
static int cuda_batch_trace;
// Con OSIR_TRACE_LOTE: ns en encolar (sin lanzar), en lanzar (copia del paso incluida) y en
// esperar; y, con eventos, ms de GPU de los tramos y del primero al último.
static uint64_t cuda_t_enqueue, cuda_t_send, cuda_t_wait;
static double cuda_gpu_busy, cuda_gpu_span;
enum { LOTE_EVENTS = 512 };
static void *cuda_events[2 * LOTE_EVENTS];
static unsigned cuda_events_made, cuda_events_used;
// El final de lo último que se midió, y los ms que la GPU pasó parada desde ahí hasta el primer kernel
// de cada espera: entre dos lotes, lo que tarda el host en pedir el siguiente.
static void *cuda_last_end;
static double cuda_gpu_idle;

// Grafos (por defecto; OSIR_CUDA_GRAFOS=0 los quita): el i-ésimo tramo desde la última espera se graba
// en un grafo: lineal o, con OSIR_CUDA_GRAFOS=ramas, con las dependencias de verdad, y la GPU hace a
// la vez los kernels que no se tocan. En el lote siguiente, si el tramo i tiene los mismos kernels, solo se cambian los
// nodos con otra rejilla u otros argumentos y se lanza el grafo: un lanzamiento por tramo
// en vez de uno por kernel. De cada tramo se guardan hasta LOTE_VARIANTES grafos: un programa puede
// alternar lotes distintos (el modelo, su borrador, una vuelta con un prompt) sin grabarlos cada vez,
// que en la L4 cuesta unos 5 ms por grafo. Por eso un tramo que no se ha visto antes no se graba: sus kernels
// se lanzan sueltos, a unos 3 µs cada uno: grabarlo solo se amortiza si sirve después LOTE_AMORTIZA veces. Por eso, cuando
// no queda sitio, no se echa a uno que se sigue usando: si no caben todos los de un programa que repite lo mismo, unos quedan
// grabados y otros van sueltos siempre, en vez de grabarse todos en cada vuelta. En la L4 ocupan de media 1,8 MiB cada uno: a partir de LOTE_SIEMPRE tienen que quedar LOTE_DEJA bytes libres, para las conversaciones,
// o un octavo si las suyas ya están reservadas (osir_rt_paginas).
enum { LOTE_VARIANTES = 8, LOTE_GRABADOS = 1024, LOTE_VISTOS = 32, LOTE_VECES = 64, LOTE_CADUCA = 512, LOTE_AMORTIZA = 32,
       LOTE_SIEMPRE = 96, LOTE_DEJA = 512 << 20 };
typedef struct {
    void *graph, *exec;
    uint64_t usado; // el lote en que se lanzó por última vez
    unsigned n;
    void *nodes[LOTE_CHUNK];
    cuda_queued k[LOTE_CHUNK];
    // Un bit por kernel anterior: los que tocan lo mismo que el i-ésimo y, en `antes`, todos los que
    // acaban antes de que empiece.
    uint64_t tocan[LOTE_CHUNK], antes[LOTE_CHUNK];
} cuda_graph;
static cuda_graph *cuda_graphs[LOTE_GRAPHS][LOTE_VARIANTES];
// Lo que ha pasado por cada tramo sin un grafo que le valga: sus kernels y sus dependencias, resumidos. `veces`, desde el lote `desde`.
typedef struct { uint64_t clave, usado, desde; unsigned veces; } cuda_visto;
static cuda_visto cuda_vistos[LOTE_GRAPHS][LOTE_VISTOS];
static unsigned cuda_chunk_index, cuda_graphs_alive;
// Cuántos caben de verdad, cuando uno ya no ha cabido, y el lote en que pasó: se vuelve a probar LOTE_CADUCA lotes después.
static unsigned cuda_graphs_tope = LOTE_GRABADOS;
static uint64_t cuda_graphs_topado;
static uint64_t cuda_batch_id;
static int cuda_use_graphs, cuda_ramas;
static uint64_t cuda_graph_builds, cuda_graph_sets, cuda_graph_loose;

// Lo que espera cuGraphAddKernelNode_v2 (CUDA_KERNEL_NODE_PARAMS_v2).
typedef struct {
    cu_fn func;
    unsigned grid_x, grid_y, grid_z, block_x, block_y, block_z, shared;
    void **params, **extra;
    void *kern, *ctx;
} cuda_node;

static void cuda_node_of(const cuda_queued *q, cuda_node *n, void **params) {
    for (unsigned i = 0; i < q->count; ++i) params[i] = (void *)&q->ptrs[i];
    params[q->count] = NULL;
    *n = (cuda_node){.func = q->fn, .grid_x = q->groups, .grid_y = 1, .grid_z = 1,
                     .block_x = q->block, .block_y = 1, .block_z = 1, .params = params};
}

static void cuda_graph_drop(cuda_graph *g) {
    if (g->exec) cu.graph_exec_destroy(g->exec);
    if (g->graph) cu.graph_destroy(g->graph);
    cuda_graphs_alive -= g->graph != NULL;
    g->exec = g->graph = NULL;
    g->n = 0;
}

// tocan[i]: los kernels encolados antes que el i-ésimo que escriben lo que lee o escribe, o que leen lo
// que escribe. Lo del paso es de cada uno. Sin ramas, el anterior.
static void cuda_dependencias(uint64_t *tocan) {
    typedef struct { cu_ptr lo, hi; uint64_t quien; } acceso;
    static acceso leido[32 * LOTE_CHUNK], escrito[32 * LOTE_CHUNK];
    unsigned nl = 0, ne = 0;
    for (unsigned i = 0; i < cuda_queued_n; ++i) {
        const cuda_queued *q = &cuda_queue[i];
        tocan[i] = i && !cuda_ramas ? UINT64_C(1) << (i - 1) : 0;
        for (unsigned a = 0; a < q->count && cuda_ramas; ++a) {
            if (!q->fin[a]) continue;
            for (unsigned k = 0; k < ne; ++k)
                if (q->ptrs[a] < escrito[k].hi && escrito[k].lo < q->fin[a]) tocan[i] |= escrito[k].quien;
            for (unsigned k = 0; k < nl && q->escribe >> a & 1; ++k)
                if (q->ptrs[a] < leido[k].hi && leido[k].lo < q->fin[a]) tocan[i] |= leido[k].quien;
        }
        for (unsigned a = 0; a < q->count && cuda_ramas; ++a) {
            if (!q->fin[a]) continue;
            const int sale = q->escribe >> a & 1;
            acceso *v = sale ? escrito : leido;
            unsigned *n = sale ? &ne : &nl, k = 0;
            while (k < *n && (v[k].lo != q->ptrs[a] || v[k].hi != q->fin[a])) ++k;
            if (k == *n) v[(*n)++] = (acceso){q->ptrs[a], q->fin[a], 0};
            v[k].quien |= UINT64_C(1) << i;
        }
        tocan[i] &= ~(UINT64_C(1) << i);
    }
}

// Las veces que se ha visto la cola en este tramo sin un grafo que le valga, contando esta. Dos tramos distintos con
// el mismo resumen solo harían que uno se grabase antes.
static const cuda_visto *cuda_graph_seen(const uint64_t *tocan) {
    uint64_t clave = cuda_queued_n;
    for (unsigned i = 0; i < cuda_queued_n; ++i) {
        clave = (clave ^ (uint64_t)(uintptr_t)cuda_queue[i].fn) * UINT64_C(0x9E3779B97F4A7C15);
        clave = ((clave ^ clave >> 29) + tocan[i]) * UINT64_C(0xBF58476D1CE4E5B9);
        clave ^= clave >> 32;
    }
    cuda_visto *v = cuda_vistos[cuda_chunk_index], *este = v;
    for (unsigned i = 0; i < LOTE_VISTOS; ++i) {
        if (v[i].veces && v[i].clave == clave) {
            este = &v[i];
            break;
        }
        if (v[i].usado < este->usado) este = &v[i];
    }
    if (este->clave != clave || !este->veces) *este = (cuda_visto){.clave = clave, .desde = cuda_batch_id};
    este->usado = cuda_batch_id;
    // Con muchas, la mitad en la mitad de tiempo: cuenta lo de ahora.
    if (++este->veces > LOTE_VECES) este->veces /= 2, este->desde += (cuda_batch_id - este->desde) / 2;
    return este;
}

// ¿Compensa echar a `viejo` para grabar lo que se ha visto `v`? Si se habría usado LOTE_AMORTIZA veces, al ritmo que lleva, desde la
// última que sirvió `viejo`.
static int cuda_graph_echa(const cuda_graph *viejo, const cuda_visto *v) {
    const uint64_t parado = cuda_batch_id - viejo->usado;
    return parado >= LOTE_CADUCA || parado * v->veces >= LOTE_AMORTIZA * (cuda_batch_id - v->desde + 1);
}

// Suelta los `n` grafos que hace más que no se usan: la memoria hace falta para otra cosa, y sin ellos todo sigue igual.
static void cuda_graphs_suelta(unsigned n) {
    while (n--) {
        cuda_graph *viejo = NULL;
        for (unsigned i = 0; i < LOTE_GRAPHS * LOTE_VARIANTES; ++i) {
            cuda_graph *g = cuda_graphs[i / LOTE_VARIANTES][i % LOTE_VARIANTES];
            if (g && g->graph && (!viejo || g->usado < viejo->usado)) viejo = g;
        }
        if (!viejo) return;
        cuda_graph_drop(viejo);
    }
}

// La mitad, para otra cosa, y no vuelven a ocupar ese sitio en un rato. 0 si no hay ninguno.
static int cuda_graphs_cede(void) {
    if (!cuda_graphs_alive) return 0;
    cuda_graphs_suelta(cuda_graphs_alive / 2 + 1);
    cuda_graphs_tope = cuda_graphs_alive ? cuda_graphs_alive : 1;
    cuda_graphs_topado = cuda_batch_id;
    return 1;
}

// ¿Bastaría con el sitio de los grafos para otros `bytes`? Se cuentan 2 MiB por cada uno, que es de media lo que ocupan en la L4.
static int cuda_graphs_dejan(uint64_t bytes) {
    size_t libre, total;
    return cuda_graphs_alive && (!cu.mem_info || cu.mem_info(&libre, &total) || libre + ((uint64_t)cuda_graphs_alive << 21) >= bytes);
}

// Uno no ha cabido. Se dejan 16 menos de los que hay, para lo que la tarjeta pida después, y no se intenta con más en un rato.
static void cuda_graphs_no_cabe(void) {
    static int dicho;
    cuda_graphs_suelta(16);
    cuda_graphs_tope = cuda_graphs_alive ? cuda_graphs_alive : 1;
    cuda_graphs_topado = cuda_batch_id;
    if (!dicho) fprintf(stderr, "osir: en la tarjeta no caben más de %u grafos de CUDA: lo demás se lanza suelto, algo más despacio y con el mismo resultado\n", cuda_graphs_tope);
    dicho = 1;
}

// ¿Ya no caben más grafos? La memoria libre se mira en cada lote y cada 16 grafos nuevos.
static int cuda_graphs_full(void) {
    static uint64_t visto;
    static unsigned habia;
    static int justa;
    if (cuda_graphs_tope < LOTE_GRABADOS && cuda_batch_id - cuda_graphs_topado >= LOTE_CADUCA) cuda_graphs_tope = LOTE_GRABADOS;
    if (cuda_graphs_alive >= cuda_graphs_tope) return 1;
    if (cuda_graphs_alive < LOTE_SIEMPRE) return 0;
    if (cuda_graphs_alive >= LOTE_GRABADOS) return 1;
    size_t libre, total;
    if (visto != cuda_batch_id || cuda_graphs_alive >= habia + 16) {
        visto = cuda_batch_id;
        habia = cuda_graphs_alive;
        justa = cu.mem_info && !cu.mem_info(&libre, &total) && total && libre < (cuda_hojas_n ? LOTE_DEJA / 8 : LOTE_DEJA);
    }
    return justa;
}

// El grafo de la cola en su tramo: el que ya tiene esos kernels y esas dependencias. Si no hay, la primera vez vale
// uno con los mismos kernels y dependencias de más, y sin él se lanza sin grafo (NULL). Desde la segunda se graba, si queda
// sitio. Si no queda, vale el de los mismos kernels que tenga menos de más, con las dependencias que le falten añadidas a
// `tocan`: así, unas que cambian de un lote a otro no se graban siempre. Y sin ninguno, ocupa el sitio del que lleve más
// sin usarse, si compensa (cuda_graph_echa); si no, va suelto. NULL también sin memoria.
static cuda_graph *cuda_graph_find(uint64_t *tocan, int *same) {
    cuda_graph **v = cuda_graphs[cuda_chunk_index], **sitio = NULL, *vale = NULL;
    unsigned menos = ~0u;
    *same = 0;
    for (unsigned w = 0; w < LOTE_VARIANTES; ++w) {
        cuda_graph *g = v[w];
        if (g && g->exec && g->n == cuda_queued_n) {
            unsigned i = 0, otras = 0, faltan = 0, sobran = 0;
            for (; i < cuda_queued_n && g->k[i].fn == cuda_queue[i].fn && g->k[i].count == cuda_queue[i].count; ++i) {
                otras |= g->tocan[i] != tocan[i];
                faltan |= (tocan[i] & ~g->antes[i]) != 0;
                sobran += (unsigned)__builtin_popcountll(g->antes[i]);
            }
            if (i == cuda_queued_n && !otras) {
                *same = 1;
                return g;
            }
            if (i == cuda_queued_n && (faltan << 16) + sobran < menos) menos = (faltan << 16) + sobran, vale = g;
        }
        if (!sitio || (*sitio && (*sitio)->exec && (!g || !g->exec || g->usado < (*sitio)->usado))) sitio = &v[w];
    }
    const cuda_visto *visto = cuda_graph_seen(tocan);
    const unsigned veces = visto->veces;
    const int caben = veces < 2 || !cuda_graphs_full(), lleno = !caben || (*sitio && (*sitio)->exec);
    if (vale && (lleno || (veces < 2 && !(menos >> 16)))) {
        if (menos >> 16 && veces < 2) return NULL;
        *same = !(menos >> 16);
        for (unsigned i = 0; i < cuda_queued_n; ++i) tocan[i] |= vale->tocan[i];
        return vale;
    }
    if (veces < 2) return NULL;
    // El que tiene que dejarle el sitio: el de este tramo o, si lo que falta es memoria, el más antiguo de todos.
    cuda_graph *viejo = *sitio && (*sitio)->exec ? *sitio : NULL;
    for (unsigned i = 0; !caben && !(*sitio && (*sitio)->exec) && i < LOTE_GRAPHS * LOTE_VARIANTES; ++i) {
        cuda_graph *g = cuda_graphs[i / LOTE_VARIANTES][i % LOTE_VARIANTES];
        if (g && g->exec && (!viejo || g->usado < viejo->usado)) viejo = g;
    }
    if (viejo && !cuda_graph_echa(viejo, visto)) return NULL;
    if (!*sitio) *sitio = calloc(1, sizeof **sitio);
    if (viejo && viejo != *sitio) cuda_graph_drop(viejo);
    return *sitio;
}

// Lanza la cola como el grafo del tramo cuda_chunk_index. -1 si no lo hay o no se pudo (sin lanzar nada).
static int cuda_graph_send(void **exec) {
    if (cuda_chunk_index >= cuda_max_graphs) return -1;
    uint64_t tocan[LOTE_CHUNK];
    cuda_dependencias(tocan);
    int same;
    cuda_graph *g = cuda_graph_find(tocan, &same);
    if (!g) {
        ++cuda_chunk_index, ++cuda_graph_loose;
        return -1;
    }
    g->usado = cuda_batch_id;
    void *params[34];
    cuda_node node;
    if (same) {
        for (unsigned i = 0; i < cuda_queued_n; ++i) {
            cuda_queued *q = &cuda_queue[i];
            if (g->k[i].groups == q->groups && g->k[i].block == q->block && !memcmp(g->k[i].ptrs, q->ptrs, q->count * sizeof *q->ptrs)) continue;
            g->k[i] = *q;
            cuda_node_of(&g->k[i], &node, params);
            if (cu.graph_exec_set(g->exec, g->nodes[i], &node)) {
                cuda_graph_drop(g);
                same = 0;
                break;
            }
            ++cuda_graph_sets;
        }
    }
    if (!same) {
        cuda_graph_drop(g);
        // Si no se puede, este tramo va suelto. El siguiente es el siguiente: buscar su grafo en el sitio de este los descolocaría todos.
        if (cu.graph_create(&g->graph, 0)) return cuda_graphs_no_cabe(), ++cuda_chunk_index, ++cuda_graph_loose, -1;
        ++cuda_graphs_alive;
        for (unsigned i = 0; i < cuda_queued_n; ++i) {
            g->k[i] = cuda_queue[i];
            cuda_node_of(&g->k[i], &node, params);
            // De los que tocan lo mismo, los que no van ya antes que otro de ellos.
            void *tras[LOTE_CHUNK];
            size_t n = 0;
            g->tocan[i] = tocan[i];
            g->antes[i] = 0;
            for (unsigned j = i; j-- > 0;) {
                if (!((tocan[i] & ~g->antes[i]) >> j & 1)) continue;
                tras[n++] = g->nodes[j];
                g->antes[i] |= g->antes[j] | UINT64_C(1) << j;
            }
            if (cu.graph_add_kernel(&g->nodes[i], g->graph, n ? tras : NULL, n, &node)) {
                cuda_graph_drop(g);
                return cuda_graphs_no_cabe(), ++cuda_chunk_index, ++cuda_graph_loose, -1;
            }
        }
        if (cu.graph_instantiate(&g->exec, g->graph, 0)) {
            cuda_graph_drop(g);
            return cuda_graphs_no_cabe(), ++cuda_chunk_index, ++cuda_graph_loose, -1;
        }
        g->n = cuda_queued_n;
        ++cuda_graph_builds;
    }
    ++cuda_chunk_index;
    *exec = g->exec;
    return cu.graph_launch(g->exec, NULL) ? -2 : 0;
}

// El contexto, una vez por hilo (cuCtxSetCurrent cuesta cientos de µs en la L4).
static int cuda_bind(void) {
    static __thread int bound;
    if (!bound) {
        if (cu.set_ctx(cu.ctx)) return -1;
        bound = 1;
    }
    return 0;
}

// Con la GPU parada: las trampas a cero y el paso vacío.
static void cuda_stage_reset(void) {
    if (!cuda_stage_host) return; // un lote solo de osir_rt_lote_nucleo no lo usa
    memset(cuda_stage_host, 0, cuda_max_traps * 4);
    cuda_stage_used = cuda_max_traps * 4;
    cuda_stage_sent = 0;
}

static int cuda_stage_grow(size_t need) {
    if (need <= cuda_stage_size) return 0;
    if (cuda_stage_dev) cu.release(cuda_stage_dev);
    if (cuda_stage_host) {
        if (cuda_stage_pinned) cu.free_host(cuda_stage_host);
        else free(cuda_stage_host);
    }
    cuda_stage_dev = 0;
    cuda_stage_host = NULL;
    cuda_stage_size = 0;
    size_t size = (size_t)4 << 20;
    while (size < need) size *= 2;
    if (cu.alloc(&cuda_stage_dev, size)) return -1;
    void *host = NULL;
    cuda_stage_pinned = cu.alloc_host && cu.free_host && cu.to_device_async && !cu.alloc_host(&host, size);
    if (!cuda_stage_pinned) host = malloc(size);
    if (!host) {
        cu.release(cuda_stage_dev);
        cuda_stage_dev = 0;
        return -1;
    }
    cuda_stage_host = host;
    cuda_stage_size = size;
    cuda_stage_reset();
    return 0;
}

// OSIR_LOTE_TIEMPOS=1: un evento antes y otro después de cada kernel (sin grafos). Al
// salir del programa, el tiempo de GPU por función y número de filas, de mayor a menor.
// Con 2, tras cada lote el suyo: en un servidor, leer, proponer y comprobar son lotes distintos.
enum { LOTE_KERNEL_EVENTS = LOTE_TRAPS, LOTE_KERNEL_ROWS = 1024 };
static int cuda_ktimes = -1;
static void *cuda_kev[2 * LOTE_KERNEL_EVENTS];
static struct { const char *source; uint64_t rows; } cuda_kinfo[LOTE_KERNEL_EVENTS];
static unsigned cuda_kev_made, cuda_kev_used;
// El nombre se copia: al salir, quien pasó el texto de un núcleo (engine/mma_gpu.py) ya lo ha soltado.
static struct { const char *source; uint64_t rows, calls; double ms; char name[64]; } cuda_ktable[LOTE_KERNEL_ROWS];
static unsigned cuda_ktable_n;
static uint64_t cuda_ktimes_batches;

static void cuda_ktimes_report(void) {
    double total = 0;
    for (unsigned i = 0; i < cuda_ktable_n; ++i) total += cuda_ktable[i].ms;
    if (!cuda_ktable_n || !cuda_ktimes_batches) return;
    // Orden por tiempo (inserción: son pocas filas).
    for (unsigned i = 1; i < cuda_ktable_n; ++i)
        for (unsigned j = i; j > 0 && cuda_ktable[j].ms > cuda_ktable[j - 1].ms; --j) {
            __typeof__(cuda_ktable[0]) t = cuda_ktable[j];
            cuda_ktable[j] = cuda_ktable[j - 1];
            cuda_ktable[j - 1] = t;
        }
    const double b = (double)cuda_ktimes_batches;
    fprintf(stderr, "osir tiempos de GPU por kernel: %llu lotes, %.3f ms de GPU por lote\n",
            (unsigned long long)cuda_ktimes_batches, total / b);
    fprintf(stderr, "osir tiempos: %-34s %10s %9s %10s %9s %6s\n", "kernel", "filas", "por lote", "ms/lote", "us/kernel", "%");
    for (unsigned i = 0; i < cuda_ktable_n; ++i) {
        fprintf(stderr, "osir tiempos: %-34s %10llu %9.1f %10.4f %9.2f %6.2f\n", cuda_ktable[i].name,
                (unsigned long long)cuda_ktable[i].rows, cuda_ktable[i].calls / b, cuda_ktable[i].ms / b,
                1e3 * cuda_ktable[i].ms / cuda_ktable[i].calls, 100 * cuda_ktable[i].ms / total);
    }
}

// Tras esperar: suma el tiempo de cada kernel a su fila de la tabla.
static void cuda_ktimes_collect(void) {
    float ms;
    for (unsigned k = 0; k < cuda_kev_used; ++k) {
        if (cu.event_elapsed(&ms, cuda_kev[2 * k], cuda_kev[2 * k + 1])) continue;
        unsigned i = 0;
        while (i < cuda_ktable_n && (cuda_ktable[i].source != cuda_kinfo[k].source || cuda_ktable[i].rows != cuda_kinfo[k].rows)) ++i;
        if (i == cuda_ktable_n) {
            if (cuda_ktable_n == LOTE_KERNEL_ROWS) continue;
            const char *name;
            const int n = fuente_nombre(cuda_kinfo[k].source, &name);
            cuda_ktable[cuda_ktable_n] = (__typeof__(cuda_ktable[0])){cuda_kinfo[k].source, cuda_kinfo[k].rows, 0, 0, {0}};
            memcpy(cuda_ktable[cuda_ktable_n++].name, name, n);
        }
        ++cuda_ktable[i].calls;
        cuda_ktable[i].ms += ms;
    }
    cuda_kev_used = 0;
}

static int cuda_suelto; // el último lote acabó sin esperar: lo que salga mal lo dice el siguiente
static int cuda_volando; // hay un tramo lanzado que no se ha esperado: puede no tener trampas

// En una repetición se reutiliza el ejecutable exacto del primer envío,
// sin avanzar el índice de grafos ni volver a decidir sus dependencias.
static int cuda_dispatch(void **exec, int pass) {
    if (*exec) return cu.graph_launch(*exec, NULL) ? -1 : 0;
    if (!pass && cuda_use_graphs && cuda_queued_n) {
        int g = cuda_graph_send(exec);
        if (g != -1) return g;
    }
    int status = 0;
    for (unsigned k = 0; k < cuda_queued_n && !status; ++k) {
        cuda_queued *q = &cuda_queue[k];
        void *params[34] = {0};
        for (unsigned i = 0; i < q->count; ++i) params[i] = &q->ptrs[i];
        OBS(OBS_DE(q->source);)
        void **kev = NULL;
        if (!pass && cuda_ktimes && cuda_kev_used < LOTE_KERNEL_EVENTS) {
            kev = &cuda_kev[2 * cuda_kev_used];
            while (cuda_kev_made < 2 * (cuda_kev_used + 1) && !cu.event_create(&cuda_kev[cuda_kev_made], 0))
                ++cuda_kev_made;
            if (cuda_kev_made < 2 * (cuda_kev_used + 1) || cu.event_record(kev[0], NULL)) kev = NULL;
        }
        if (cu.launch(q->fn, q->groups, 1, 1, q->block, 1, 1, 0, NULL, params, NULL)) status = -1;
        if (kev && !cu.event_record(kev[1], NULL)) {
            cuda_kinfo[cuda_kev_used].source = q->source;
            cuda_kinfo[cuda_kev_used].rows = q->rows;
            ++cuda_kev_used;
        }
    }
    return status;
}

// Sube lo nuevo del paso y lanza los kernels encolados.
static int cuda_send(void) {
    int status = 0;
    const uint64_t t0 = cuda_batch_trace ? now_ns() : 0;
    if (cuda_stage_used > cuda_stage_sent) {
        const size_t n = cuda_stage_used - cuda_stage_sent;
        cu_ptr d = cuda_stage_dev + cuda_stage_sent;
        const char *h = cuda_stage_host + cuda_stage_sent;
        OBS(OBS_DE(NULL); obs.por = OBS_PASO; obs.aparte = obs_viajan; obs_viajan = 0;)
        if (cuda_stage_pinned ? cu.to_device_async(d, h, n, NULL) : cu.to_device(d, h, n)) status = -1;
        else cuda_stage_sent = cuda_stage_used;
    }
    void **ev = NULL;
    if (cuda_batch_trace && cuda_queued_n && cu.event_create && cu.event_record && cu.event_elapsed &&
        cuda_events_used < LOTE_EVENTS) {
        ev = &cuda_events[2 * cuda_events_used];
        while (cuda_events_made < 2 * (cuda_events_used + 1) && !cu.event_create(&cuda_events[cuda_events_made], 0))
            ++cuda_events_made;
        if (cuda_events_made < 2 * (cuda_events_used + 1) || cu.event_record(ev[0], NULL)) ev = NULL;
    }
    if (cuda_ktimes < 0) {
        const char *e = getenv("OSIR_LOTE_TIEMPOS");
        cuda_ktimes = e && (*e == '1' || *e == '2') && cu.event_create && cu.event_record && cu.event_elapsed ? *e - '0' : 0;
        if (cuda_ktimes) cuda_use_graphs = 0;
        if (cuda_ktimes == 1) atexit(cuda_ktimes_report);
    }
    // Los argumentos residentes se solapan y pueden ser entradas de otro
    // nodo. Se toma una imagen del tramo entero antes de tocarlo. Los escalares
    // del paso son constantes y las trampas están juntas al principio.
    replay_slot *check = NULL;
    if (!status && cuda_queued_n && env_value(ENV_REPLAY)) {
        if (cu.sync()) replay_error();
        for (unsigned k = 0; k < cuda_queued_n; ++k) {
            const cuda_queued *q = &cuda_queue[k];
            for (unsigned i = 0; i < q->count; ++i)
                if ((q->escribe >> i & 1) && q->fin[i])
                    replay_save(&check, i, q->ptrs[i], q->fin[i] - q->ptrs[i], cu.to_host);
        }
        if (cuda_traps) replay_save(&check, 33, cuda_stage_dev, 4 * cuda_traps, cu.to_host);
    }
    void *exec = NULL;
    for (int pass = 0; !status; ++pass) {
        status = cuda_dispatch(&exec, pass);
        if (!check || status) break;
        if (cu.sync()) replay_error();
        replay_check(check, pass, cu.to_host, cu.to_device, "in `tramo CUDA`");
        if (pass == 2) break;
    }
    replay_free(check);
    if (ev && !cu.event_record(ev[1], NULL)) ++cuda_events_used;
    if (cuda_queued_n) ++cuda_batch_chunks, cuda_volando = 1;
    cuda_queued_n = 0;
    if (cuda_batch_trace) cuda_t_send += now_ns() - t0;
    return status;
}

// Lanza lo que quede, espera a la GPU y lee las trampas. Con `devices` tomado.
static void cuda_wait(void) {
    if (!cuda_traps && !cuda_queued_n && !cuda_volando) return;
    OBS(OBS_DE(NULL);)
    ++cuda_batch_waits;
    int failed = cuda_bind() || cuda_send();
    OBS(obs.por = OBS_TRAMPA;)
    const uint64_t t0 = cuda_batch_trace ? now_ns() : 0;
    failed = failed || cu.sync() || (cuda_traps && cu.to_host(cuda_trap_bits, cuda_stage_dev, cuda_traps * 4));
    if (cuda_batch_trace) {
        cuda_t_wait += now_ns() - t0;
        float ms;
        for (unsigned i = 0; !failed && i < cuda_events_used; ++i)
            if (!cu.event_elapsed(&ms, cuda_events[2 * i], cuda_events[2 * i + 1])) cuda_gpu_busy += ms;
        if (!failed && cuda_events_used &&
            !cu.event_elapsed(&ms, cuda_events[0], cuda_events[2 * cuda_events_used - 1]))
            cuda_gpu_span += ms;
        if (!failed && cuda_events_used) {
            if (cuda_last_end && !cu.event_elapsed(&ms, cuda_last_end, cuda_events[0])) cuda_gpu_idle += ms;
            // El último evento se guarda para la próxima vez; en su sitio queda el que se guardaba.
            void *spare = cuda_last_end;
            if (spare || !cu.event_create(&spare, 0)) {
                cuda_last_end = cuda_events[2 * cuda_events_used - 1];
                cuda_events[2 * cuda_events_used - 1] = spare;
            }
        }
    }
    if (!failed && cuda_ktimes > 0) cuda_ktimes_collect();
    cuda_kev_used = 0;
    cuda_events_used = 0;
    cuda_chunk_index = 0;
    if (failed) {
        cuda_bad = 1;
    } else {
        for (uint64_t k = 0; k < cuda_traps; ++k) {
            if (!cuda_trap_bits[k]) continue;
            if (!cuda_bad) {
                const char *name;
                int n = fuente_nombre(cuda_trap_source[k], &name);
                if (!*cuda_motivo) snprintf(cuda_motivo, sizeof cuda_motivo, "%.*s da con una trampa", n, name);
                if (cuda_batch_trace) fprintf(stderr, "osir lote: falla el kernel %.*s con trampa %#x\n", n, name, cuda_trap_bits[k]);
            }
            cuda_bad = 1;
        }
    }
    cuda_traps = 0;
    cuda_queued_n = 0;
    cuda_volando = 0;
    cuda_stage_reset();
}

// Espera y dice si algo falló desde la última llamada.
static int cuda_flush(void) {
    cuda_wait();
    int bad = cuda_bad;
    cuda_bad = 0;
    return bad ? -1 : 0;
}

static void cuda_mark_dirty(resident *r, uint64_t lo, uint64_t hi) {
    OBS(r->escribe = obs_guarda(obs.quien);)
    if (cuda_vuelta(r)) lo = 0, hi = cuda_vuelta(r); // Lo escrito se ve desde dos sitios: entero.
    if (r->dlo == r->dhi) {
        r->dlo = lo;
        r->dhi = hi;
        ++cuda_dirty;
    } else {
        if (lo < r->dlo) r->dlo = lo;
        if (hi > r->dhi) r->dhi = hi;
    }
}

// Una zona de la que ya ha vuelto 1 MiB o más y va a volver otra vez, como los logits de un modelo en cada vuelta: se fija su memoria en el
// host. La tarjeta escribe entonces en ella directamente; si no, el driver pasa los datos por trozos por una memoria suya. Una vez no
// compensa, porque fijarla cuesta. OSIR_CUDA_FIJA=0 lo quita.
static void cuda_fija(resident *r, uint64_t bytes) {
    static int quiere = -1;
    if (bytes < (1u << 20) || r->fijada > 1 || r->fijada++ == 0) return;
    if (quiere < 0) {
        const char *e = getenv("OSIR_CUDA_FIJA");
        quiere = cu.pin && cu.unpin && !(e && !strcmp(e, "0"));
    }
    if (!quiere || r->bytes > (UINT64_C(1) << 30) || cu.pin((void *)r->ptr, r->bytes, 0)) r->fijada = 3;
}

// Trae al host [lo, hi) ∩ [dlo, dhi) de la zona. En un anillo, [lo, hi) si la GPU ha escrito algo en él.
static uint64_t cuda_traido; // bytes que han vuelto al host, para OSIR_TRACE_LOTE
static int cuda_bring(resident *r, uint64_t lo, uint64_t hi) {
    if (r->dlo == r->dhi) return 0;
    OBS(OBS_DE(r->escribe);)
    if (!cuda_vuelta(r)) {
        if (lo < r->dlo) lo = r->dlo;
        if (hi > r->dhi) hi = r->dhi;
    }
    if (lo >= hi) return 0;
    const uint64_t skew = (uintptr_t)r->ptr & 255;
    if (r->libro) { // Las páginas que falten no las ha escrito nadie.
        for (uint64_t fin; lo < hi; lo = fin) {
            const int esta = cuda_estan(r, lo, 1, 0);
            for (fin = lo; fin < hi && cuda_estan(r, fin, 1, 0) == esta;) fin = (fin / cuda_hoja_bytes + 1) * cuda_hoja_bytes;
            if (fin > hi) fin = hi;
            if (esta && cu.to_host((char *)r->ptr + lo, r->device + lo, fin - lo)) return -1;
            if (esta) cuda_traido += fin - lo;
        }
        return 0;
    }
    cuda_traido += hi - lo;
    cuda_fija(r, hi - lo);
    return cu.to_host((char *)r->ptr + lo, r->device + skew + lo, hi - lo) ? -1 : 0;
}

// Todo lo que la GPU escribió, al host. Con `devices` tomado.
static void cuda_bring_all(void) {
    if (!cuda_dirty) return;
    cuda_wait();
    if (cuda_bind()) {
        cuda_bad = 1;
        return;
    }
    for (size_t i = 0; i < resident_count; ++i) {
        resident *r = &residents[i];
        if (r->dlo == r->dhi) continue;
        OBS(obs.por = OBS_CPU;)
        if (cuda_bring(r, r->dlo, r->dhi)) cuda_bad = 1;
        r->dlo = r->dhi = 0;
    }
    cuda_dirty = 0;
}

// osir_rt_residente_cambia: el host escribió [lo, hi) de la zona. Si la GPU tiene un
// tramo más nuevo, el resto de ese tramo se trae antes (después, la zona del host vuelve a
// ser la buena y solo hay que subir lo anunciado).
static void cuda_announce(resident *r, uint64_t lo, uint64_t hi) {
    if (r->dlo == r->dhi) return;
    cuda_wait();
    const uint64_t vuelta = cuda_vuelta(r), antes = vuelta ? lo / vuelta * vuelta : 0;
    OBS(obs.por = OBS_CPU;)
    // En un anillo, el resto es lo que va desde donde acabó hasta donde empezó, en la vuelta siguiente.
    if (cuda_bind() || (vuelta ? cuda_bring(r, hi - antes, lo - antes + vuelta)
                               : cuda_bring(r, r->dlo, lo) || cuda_bring(r, hi, r->dhi))) cuda_bad = 1;
    r->dlo = r->dhi = 0;
}

// osir_rt_residente_trae.
static void cuda_fetch(const char *p, uint64_t bytes) {
    for (size_t i = resident_upto(p + bytes); i-- > 0;) {
        resident *r = &residents[i];
        if (r->ptr + r->bytes <= p) break;
        if (r->dlo == r->dhi) continue;
        const uint64_t lo = p > r->ptr ? (uint64_t)(p - r->ptr) : 0;
        const uint64_t hi = p + bytes < r->ptr + r->bytes ? (uint64_t)(p + bytes - r->ptr) : r->bytes;
        cuda_wait();
        OBS(obs.por = OBS_PIDE;)
        if (cuda_bind() || cuda_bring(r, lo, hi)) cuda_bad = 1;
        if (lo <= r->dlo && hi >= r->dhi) r->dlo = r->dhi = 0;
    }
}

// Sitio en el paso; (size_t)-1 si no cabe.
static size_t cuda_stage_take(size_t bytes) {
    const size_t align = bytes <= 16 ? 16 : 256;
    const size_t at = (cuda_stage_used + align - 1) & ~(align - 1);
    if (at + bytes > cuda_stage_size) return (size_t)-1;
    cuda_stage_used = at + bytes;
    return at;
}

static int cuda_enqueue_body(task *, uint64_t);

// Encola el bucle entero en la GPU (y lanza el tramo si se llenó). -1 (sin haber encolado
// nada) si no se puede.
static int cuda_enqueue(task *t, uint64_t rows) {
    if (!cuda_batch_trace) return cuda_enqueue_body(t, rows);
    const uint64_t t0 = now_ns(), s0 = cuda_t_send;
    int status = cuda_enqueue_body(t, rows);
    cuda_t_enqueue += now_ns() - t0 - (cuda_t_send - s0);
    return status;
}

static int cuda_enqueue_body(task *t, uint64_t rows) {
    OBS(obs_porque = "la tarjeta no admite su núcleo o no le queda memoria para él: lo dice un aviso anterior";)
    if (t->count > 30 || !cuda_ready(t->source) || cuda_bind()) return -1;
    OBS(OBS_DE(t->source);)
    cu_fn fn;
    uint64_t threads;
    unsigned block = cuda_block;
    if (cuda_reparto(t, rows, 0, &fn, &threads, &block)) return -1;
    // La memoria compartida se reserva por bloque, y el código puede contar con 256 hilos. Una forma ya trae el suyo.
    cuda_forma suyas[CUDA_FORMAS];
    if (cuda_modules[cuda_slot(t->source)].shared && !(rows && rows <= UINT32_MAX && cuda_formas(t->source, suyas))) block = 256;
    const uint64_t groups = (threads + block - 1) / block;
    // Primero, dónde va cada argumento y cuánto paso hace falta.
    cu_ptr fixed[32] = {0};
    resident *zone[32] = {0};
    size_t need = 16 + 256, traps = 0;
    for (uint64_t i = 0; i < t->count; ++i) {
        buffer a = t->args[i];
        if (a.kind == TRAP) {
            ++traps;
            continue;
        }
        if (a.kind == COUNT || a.kind == VALUE) {
            need += a.size + 256;
            continue;
        }
        if (a.kind != FULL && a.kind != INPUT && a.kind != OUTPUT) return -1;
        const uint64_t bytes = (a.kind == FULL ? a.len : rows) * a.size;
        int cold = 0;
        zone[i] = bytes ? cuda_zone(a.ptr, bytes) : NULL;
        if (zone[i]) fixed[i] = cuda_resident(a.ptr, bytes, &cold, NULL);
        OBS(obs_porque = "escribe en memoria que comparten dos zonas residentes";)
        if (a.kind == OUTPUT && fixed[i] && !cuda_suya(a.ptr, bytes)) return -1;
        if (fixed[i]) continue;
        OBS(obs_porque = zone[i] ? "no queda memoria en la tarjeta para los datos que usa" : a.kind == OUTPUT ? "escribe en memoria que no es residente en la tarjeta" : "lee mucha memoria que no es residente en la tarjeta";)
        if (a.kind == OUTPUT && bytes) return -1;
        if (bytes > LOTE_COPY) return -1;
        need += bytes + 256;
    }
    OBS(obs_porque = "tiene demasiadas comprobaciones para un lote";)
    if (traps > cuda_max_traps) return -1;
    // Sitio: si no cabe, se espera a lo encolado (el paso y las trampas vuelven a empezar).
    if (cuda_traps + traps > cuda_max_traps || !cuda_stage_size || cuda_stage_used + need > cuda_stage_size) {
        cuda_wait();
        if (cuda_stage_grow(cuda_max_traps * 4 + need)) return -1;
    }
    cuda_queued *q = &cuda_queue[cuda_queued_n];
    q->fn = fn;
    q->source = t->source;
    q->rows = rows;
    q->groups = (unsigned)groups;
    q->block = block;
    q->count = (unsigned)t->count + 1;
    q->escribe = 0;
    const uint32_t rows32 = (uint32_t)rows;
    const uint64_t base = 0;
    for (uint64_t i = 0; i <= t->count; ++i) {
        buffer a = i < t->count ? t->args[i] : (buffer){0};
        const void *src;
        size_t bytes;
        q->fin[i] = 0;
        if (i == t->count) src = &base, bytes = 8;
        else if (fixed[i]) {
            q->ptrs[i] = fixed[i];
            q->fin[i] = fixed[i] + (a.kind == FULL ? a.len : rows) * a.size;
            q->escribe |= (uint64_t)(a.kind == OUTPUT) << i;
            continue;
        } else if (a.kind == TRAP) {
            cuda_trap_source[cuda_traps] = t->source;
            q->ptrs[i] = cuda_stage_dev + 4 * cuda_traps++;
            continue;
        } else if (a.kind == COUNT) src = &rows32, bytes = 4;
        else if (a.kind == VALUE) src = a.ptr, bytes = a.size;
        else src = a.ptr, bytes = (a.kind == FULL ? a.len : rows) * a.size;
        const size_t at = cuda_stage_take(bytes);
        memcpy(cuda_stage_host + at, src, bytes);
        // Viaja con el paso del tramo, en una copia que no es de nadie.
        OBS(if (i < t->count && a.kind != COUNT && a.kind != VALUE) obs_anota(t->source, OBS_SUELTO, 0, bytes, 0), obs_viajan += bytes;)
        q->ptrs[i] = cuda_stage_dev + at;
    }
    for (uint64_t i = 0; i < t->count; ++i) {
        if (t->args[i].kind != OUTPUT || !zone[i]) continue;
        const uint64_t lo = (uint64_t)((const char *)t->args[i].ptr - zone[i]->ptr);
        cuda_mark_dirty(zone[i], lo, lo + rows * t->args[i].size);
    }
    if (++cuda_queued_n == LOTE_CHUNK && cuda_send()) cuda_bad = 1;
    return 0;
}

// osir_rt_lote_nucleo. Con `devices` tomado. -1, sin haber encolado nada, si no se puede.
static int cuda_enqueue_nucleo(const char *source, uint32_t hilos, uint32_t bloque, const uint64_t *args,
                               const uint64_t *bytes, uint32_t n, uint32_t escribe) {
    if (hilos && (!cuda_block_ok(bloque) || n > 31)) return -1;
    if (!cuda_ready(source) || cuda_bind()) return -1;
    OBS(OBS_DE(source);)
    cu_fn fn = cuda_kernel(source);
    if (!fn) return -1;
    if (!hilos) return 0;
    cuda_queued q = {.fn = fn, .groups = (hilos - 1) / bloque + 1, .block = bloque, .count = n,
                     .escribe = escribe, .source = source, .rows = hilos};
    for (uint32_t i = 0; i < n; ++i) {
        q.ptrs[i] = args[i];
        if (!bytes[i]) continue;
        int cold = 0;
        q.ptrs[i] = cuda_resident((const char *)(uintptr_t)args[i], bytes[i], &cold, NULL);
        // Estos núcleos leen de 16 en 16 bytes: un puntero sin alinear sería un error de dirección en la GPU.
        if (!q.ptrs[i] || q.ptrs[i] & 15) return -1;
        if (escribe >> i & 1 && !cuda_suya((const char *)(uintptr_t)args[i], bytes[i])) return -1;
        q.fin[i] = q.ptrs[i] + bytes[i];
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (!(escribe >> i & 1) || !bytes[i]) continue;
        const char *p = (const char *)(uintptr_t)args[i];
        resident *r = cuda_zone(p, bytes[i]);
        cuda_mark_dirty(r, (uint64_t)(p - r->ptr), (uint64_t)(p - r->ptr) + bytes[i]);
    }
    cuda_queue[cuda_queued_n] = q;
    ++cuda_batch_kernels;
    if (++cuda_queued_n == LOTE_CHUNK && cuda_send()) cuda_bad = 1;
    return 0;
}

// Un bucle paralelo en la CPU dentro del lote (osir_rt_auto_parts / par_for_parts): el
// runtime no sabe qué escribe, así que la GPU podría leer después datos viejos. Se trae
// todo para que la CPU lea lo bueno, y el lote falla: el llamador lo repite sin lote.
static void cuda_cpu_in_batch(void) {
    OBS(obs_a_la_cpu(NULL, "el bucle no tiene código de GPU, y con él se repite el lote entero");)
    lote_vaciar();
    pthread_mutex_lock(&devices);
    cuda_bring_all();
    pthread_mutex_unlock(&devices);
    lote_fallo = 1;
    if (!*cuda_motivo) snprintf(cuda_motivo, sizeof cuda_motivo, "hay un bucle que solo va en la CPU");
    ++cuda_batch_cpu;
}

// Con OSIR_TRACE_LOTE, lo que ha vuelto al host por un bucle de la CPU.
static void cuda_trace_bring(uint64_t bytes, uint64_t t0, const char *source) {
    if (!cuda_batch_trace || bytes == cuda_traido) return;
    const char *name;
    const int n = fuente_nombre(source, &name);
    fprintf(stderr, "osir lote: %.3f MiB vuelven al host antes de un bucle en la CPU%s%.*s, %.3f ms\n", (double)(cuda_traido - bytes) / 1048576,
            n ? " de " : "", n, name, (double)(now_ns() - t0) * 1e-6);
}

// Fuera del lote, antes del primer bucle paralelo en la CPU del que no se sabe qué lee: trae todo lo que la GPU escribió.
static void cuda_cpu_after_batch(void) {
    if (cuda_traidos) return;
    pthread_mutex_lock(&devices);
    const uint64_t bytes = cuda_traido, t0 = now_ns();
    cuda_bring_all();
    cuda_trace_bring(bytes, t0, NULL);
    pthread_mutex_unlock(&devices);
    osir_rt_antes_cpu = NULL;
}

// Lo mismo, antes de un bucle del que se saben los argumentos: trae solo las zonas que lee o escribe, y las demás se quedan allí.
// Un modelo hace unas cuentas con los logits entre lote y lote, y las cachés de sus conversaciones ocupan gigas.
static void cuda_bring_args(const task *t) {
    if (!cuda_dirty) return;
    const uint64_t bytes = cuda_traido, t0 = now_ns();
    if (!t->source) cuda_bring_all();
    for (uint64_t k = 0; k < t->count; ++k) {
        const buffer a = t->args[k];
        if (a.kind > OUTPUT || !a.len) continue;
        const char *p = a.ptr;
        if (a.len > SIZE_MAX / a.size || a.len * a.size > UINTPTR_MAX - (uintptr_t)p) {
            cuda_bring_all();
            break;
        }
        const char *fin = p + a.len * a.size;
        for (size_t i = resident_upto(fin); i-- > 0;) {
            resident *r = &residents[i];
            if (r->ptr + r->bytes <= p) break;
            if (r->ptr == fin || r->dlo == r->dhi) continue;
            // La zona entera: lo que el bucle escriba en ella puede subir con lo de alrededor.
            cuda_wait();
            OBS(obs.por = OBS_CPU;)
            if (cuda_bind() || cuda_bring(r, r->dlo, r->dhi)) cuda_bad = 1;
            r->dlo = r->dhi = 0;
        }
    }
    cuda_trace_bring(bytes, t0, t->source);
}

// osir_rt_residente_sube y osir_rt_residente_ceros. Con `devices` tomado.
static int cuda_upload(const char *p, int ceros) {
    int cold;
    pthread_once(&cuda_once, cuda_init);
    return cu.ready && !cuda_bind() && cuda_resident_o_ceros(p, 1, &cold, ceros, NULL) ? 0 : -1;
}

// osir_rt_gpu. Con `devices` tomado.
static int cuda_gpu(char *nombre, uint64_t cap, uint64_t *libre, uint64_t *total) {
    pthread_once(&cuda_once, cuda_init);
    if (!cu.ready || cuda_bind()) return -1;
    if (cap && cu.device_name) {
        if (cu.device_name(nombre, cap < 256 ? (int)cap : 256, 0)) *nombre = 0;
        nombre[cap - 1] = 0;
    }
    size_t l, t;
    if (cu.mem_info && !cu.mem_info(&l, &t)) {
        *libre = l;
        *total = t;
    }
    return 0;
}

// Al abrir el lote, con la GPU parada: los grafos y los dos ajustes (véase cuda_max_traps).
static void cuda_knobs(void) {
    const char *how = getenv("OSIR_CUDA_GRAFOS");
    cuda_use_graphs = !(how && *how == '0') && cuda_ktimes < 1 && cu.graph_create && cu.graph_add_kernel && cu.graph_instantiate &&
                      cu.graph_exec_set && cu.graph_launch && cu.graph_exec_destroy && cu.graph_destroy;
    const int ramas = how && !strcmp(how, "ramas");
    unsigned traps = LOTE_TRAPS, graphs = LOTE_GRAPHS, t, g;
    const char *e = getenv("OSIR_LOTE_TOPES");
    if (e && sscanf(e, "%u,%u", &t, &g) == 2 && t && t <= LOTE_TRAPS && g <= LOTE_GRAPHS) traps = t, graphs = g;
    e = getenv("OSIR_CUDA_BLOQUE");
    const uint32_t n = e ? (uint32_t)atoi(e) : 0;
    const unsigned block = cuda_block_ok(n) ? n : cuda_block_asked;
    if (traps == cuda_max_traps && graphs == cuda_max_graphs && block == cuda_block && ramas == cuda_ramas) return;
    pthread_mutex_lock(&devices);
    cuda_wait(); // Puede quedar lo de un lote que no se esperó (cuda_batch_loose).
    if (!cuda_bind()) {
        // Los que ya no caben; y si cambian las dependencias, todos: uno lineal también valdría con ramas.
        for (unsigned i = (ramas == cuda_ramas ? graphs : 0) * LOTE_VARIANTES; i < cuda_max_graphs * LOTE_VARIANTES; ++i)
            if (cuda_graphs[i / LOTE_VARIANTES][i % LOTE_VARIANTES]) cuda_graph_drop(cuda_graphs[i / LOTE_VARIANTES][i % LOTE_VARIANTES]);
        cuda_ramas = ramas;
        cuda_max_traps = traps;
        cuda_max_graphs = graphs;
        cuda_block = block;
        if (cuda_stage_host) cuda_stage_reset(); // las trampas van al principio del paso
    }
    pthread_mutex_unlock(&devices);
}

static int cuda_batch_begin(void) {
    if (lote) return 0;
    pthread_once(&cuda_once, cuda_init);
    if (!cu.ready) return -1;
    cuda_knobs();
    lote = 1;
    lote_fallo = 0;
    ++cuda_batch_id;
    osir_rt_antes_cpu = cuda_cpu_in_batch;
    if (cuda_suelto) return cuda_suelto = 0; // Sigue el anterior: las cuentas son de los dos.
    *cuda_motivo = 0;
    cuda_batch_kernels = cuda_batch_cpu = cuda_batch_chunks = cuda_batch_waits = 0;
    cuda_t_enqueue = cuda_t_send = cuda_t_wait = 0;
    cuda_gpu_busy = cuda_gpu_span = cuda_gpu_idle = 0;
    cuda_graph_builds = cuda_graph_sets = cuda_graph_loose = 0;
    cuda_batch_trace = getenv("OSIR_TRACE_LOTE") != NULL;
    cuda_batch_t0 = now_ns();
    return 0;
}

// osir_rt_lote_suelta: lanza lo que quede y sale del lote sin esperar. Fuera de él, lo que lee algo que la GPU aún está escribiendo
// ya la espera (cuda_wait), y lo que suba va detrás en la misma cola.
static int cuda_batch_loose(void) {
    if (lote_fallo) return cuda_batch_end();
    if (lote_pendiente) {
        pthread_mutex_lock(&devices);
        if (cuda_send()) cuda_bad = 1;
        pthread_mutex_unlock(&devices);
        cuda_suelto = 1;
    }
    lote = 0;
    osir_rt_antes_cpu = cuda_dirty ? cuda_cpu_after_batch : NULL;
    return 0;
}

static int cuda_batch_end(void) {
    lote_vaciar();
    if (cuda_ktimes > 0 && !lote_fallo) ++cuda_ktimes_batches;
    if (cuda_ktimes == 2) cuda_ktimes_report(), cuda_ktable_n = 0, cuda_ktimes_batches = 0;
    lote = 0;
    if (lote_fallo) { // Quien lo pidió lo va a repetir sin lote: que lo encuentre todo en el host.
        pthread_mutex_lock(&devices);
        cuda_bring_all();
        pthread_mutex_unlock(&devices);
        // En un modelo la CPU tarda muchas veces más: sin decirlo, solo se vería una tarjeta parada.
        static int avisado;
        if (!avisado++)
            fprintf(stderr, "osir: la GPU no ha podido con un lote y se repite en la CPU: %s. OSIR_TRACE_LOTE=1 dice cuáles\n",
                    *cuda_motivo ? cuda_motivo : "algo falla en el controlador");
    }
    osir_rt_antes_cpu = cuda_dirty ? cuda_cpu_after_batch : NULL;
    if (cuda_batch_trace)
        fprintf(stderr, "osir lote: %llu kernels en la GPU (%llu tramos, %llu esperas), %llu en la CPU, %.3f ms%s"
                " (encolar %.3f, lanzar %.3f, esperar %.3f; GPU %.3f en tramos, %.3f de punta a punta, %.3f parada antes;"
                " grafos: %llu grabados, %llu nodos cambiados, %llu tramos sueltos)\n",
                (unsigned long long)cuda_batch_kernels, (unsigned long long)cuda_batch_chunks,
                (unsigned long long)cuda_batch_waits, (unsigned long long)cuda_batch_cpu,
                (double)(now_ns() - cuda_batch_t0) * 1e-6, lote_fallo ? ", FALLO" : "",
                cuda_t_enqueue * 1e-6, cuda_t_send * 1e-6, cuda_t_wait * 1e-6, cuda_gpu_busy, cuda_gpu_span, cuda_gpu_idle,
                (unsigned long long)cuda_graph_builds, (unsigned long long)cuda_graph_sets, (unsigned long long)cuda_graph_loose);
    return lote_fallo ? -1 : 0;
}

// Desde osir_rt_loop. 1 si ya lo ejecutó: encolado, o (en el lote, si no se puede
// encolar) por el camino normal con el lote suspendido; su resultado, en *done. 0 si hay
// que seguir por el camino normal. Antes de este, el host recibe lo que la GPU escribió en las zonas
// que toca el bucle, y lo que escriba en una de ellas se subirá en la próxima lectura de la GPU.
static int cuda_batch_loop(task *t, int64_t rows, int64_t threshold, int64_t *done) {
    if (lote) {
        *done = 0;
        if (rows <= 0) return 1;
        int ok = !t->parts && !t->merge && t->bytes != 3 && t->source && rows <= UINT32_MAX - 255;
        for (uint64_t i = 0; ok && i < t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind <= OUTPUT && (a.len > SIZE_MAX / a.size || (a.kind != FULL && a.len < (uint64_t)rows))) ok = 0;
        }
        if (ok) {
            pthread_mutex_lock(&devices);
            OBS(obs_porque = NULL;)
            ok = !cuda_enqueue(t, (uint64_t)rows);
            pthread_mutex_unlock(&devices);
        }
        if (ok) {
            lote_pendiente = 1;
            ++cuda_batch_kernels;
            static int debug = -1;
            if (debug < 0) debug = getenv("OSIR_LOTE_DEPURA") != NULL;
            if (debug) lote_vaciar(); // espera cada kernel: la traza dice cuál falla
            return 1;
        }
        // El camino normal reparte el bucle con osir_rt_auto_parts o par_for_parts, que en
        // el lote harían fallar el lote entero (cuda_cpu_in_batch): aquí se sabe qué escribe.
        OBS(obs_a_la_cpu(t->source, obs_motivo(t, rows));)
        lote_vaciar();
        ++cuda_batch_cpu;
        void (*hook)(void) = osir_rt_antes_cpu;
        lote = 0;
        osir_rt_antes_cpu = NULL;
        *done = osir_rt_loop(rows, t->threads, t->grain, t->worker, t->ctx, t->args, t->count, t->source,
                             t->parts, t->merge, t->model, t->bytes, threshold, t->dim);
        lote = 1;
        osir_rt_antes_cpu = hook;
        return 1;
    }
    if (!resident_count || rows <= 0 || cuda_traidos) return 0;
    pthread_mutex_lock(&devices);
    cuda_bring_args(t);
    for (uint64_t i = 0; i < t->count; ++i) {
        buffer a = t->args[i];
        if (a.kind != OUTPUT || a.len < (uint64_t)rows) continue;
        resident *r = cuda_zone(a.ptr, (uint64_t)rows * a.size);
        if (!r || !r->device) continue;
        const uint64_t lo = (uint64_t)((const char *)a.ptr - r->ptr), hi = lo + (uint64_t)rows * a.size;
        resident_wrote(r, lo, hi);
    }
    pthread_mutex_unlock(&devices);
    return 0;
}
