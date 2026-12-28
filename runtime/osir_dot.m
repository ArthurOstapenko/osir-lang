// Se concatena tras osir_dot.c y el MSL emitido por osir-llvm.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Con --observe (OBS en osir_dot.c). Dos kernels sin nada en común pueden ir a la vez en la GPU: de cada uno cuenta lo que
// alarga lo anterior, y así la suma es lo que la GPU ha estado ocupada. `hasta`: dónde acababa lo anterior.
OBS(
static void obs_kernel(const char *fuente, id<MTLCommandBuffer> cb, double *hasta) {
    const double desde = MAX(cb.GPUStartTime, *hasta), fin = cb.GPUEndTime;
    obs_anota(fuente, OBS_CALCULA, 1, 0, fin > desde ? (uint64_t)((fin - desde) * 1e9) : 0);
    if (fin > *hasta) *hasta = fin;
}
)

static int metal_dot(const float *q, const float *db, float *out, uint64_t m, uint64_t d) {
    OBS(static const char fuente[] = "in `osir.batch_dot_f32`";)
    static id<MTLDevice> dev;
    static id<MTLCommandQueue> queue;
    static id<MTLComputePipelineState> pipeline;
    @autoreleasepool {
        if (m > UINT32_MAX - 255 || d > UINT32_MAX - 4) return -1;
        if (!pipeline) {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) return -1;
            queue = [dev newCommandQueue];
            MTLCompileOptions *opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
            opts.mathMode = MTLMathModeSafe;
#elif __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeSafe;
            else opts.fastMathEnabled = NO;
#else
            opts.fastMathEnabled = NO;
#endif
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                  options:opts error:NULL];
            id<MTLFunction> fn = [lib newFunctionWithName:@"osir_dot"];
            if (!queue || !fn) return -1;
            pipeline = [dev newComputePipelineStateWithFunction:fn error:NULL];
        }
        if (pipeline.maxTotalThreadsPerThreadgroup < 256 || m*d*4 > dev.maxBufferLength) return -1;
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        OBS(uint64_t obs_t = now_ns();)
        id<MTLBuffer> query = [dev newBufferWithBytes:q length:d*4 options:shared];
        id<MTLBuffer> matrix = [dev newBufferWithBytes:db length:m*d*4 options:shared];
        OBS(if (query && matrix) obs_anota(fuente, OBS_SUELTO, 2, (m + 1) * d * 4, now_ns() - obs_t);)
        id<MTLBuffer> result = [dev newBufferWithLength:m*4 options:shared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!query || !matrix || !result || !cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;
        uint32_t rows = m, dim = d;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:query offset:0 atIndex:0];
        [enc setBuffer:matrix offset:0 atIndex:1];
        [enc setBuffer:result offset:0 atIndex:2];
        [enc setBytes:&rows length:4 atIndex:3];
        [enc setBytes:&dim length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cb commit];
        OBS(obs_t = now_ns();)
        [cb waitUntilCompleted];
        OBS(obs_anota(fuente, OBS_ESPERA, 1, 0, now_ns() - obs_t); double hasta = 0; obs_kernel(fuente, cb, &hasta); obs_t = now_ns();)
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, result.contents, m*4);
        OBS(obs_anota(fuente, OBS_SALIDA, 1, m * 4, now_ns() - obs_t);)
        return 0;
    }
}

// El planificador serializa la caché. El código y los modelos viven en
// constantes de la biblioteca durante toda la vida de las entradas.
// Memoria unificada: un buffer de Metal que envuelve la memoria del host, sin copiarla.
// Metal pide páginas enteras: se envuelven las que contienen [p, p+n) y `off` es dónde
// empieza p dentro. Las páginas de los extremos pueden tener otros datos del proceso;
// el kernel solo toca su tramo. Los de las zonas residentes se guardan (los pesos de un
// modelo no se mueven); el resto se envuelve en cada llamada (~µs, frente a copiar).
static void metal_drop_resident(void *p) {
    if (p) CFRelease(p);
}

static void *metal_wrap_at(id<MTLDevice> dev, const void *p, size_t n, size_t *off, int *nonres, size_t i) {
    static size_t page;
    if (!page) page = (size_t)getpagesize();
    resident *r = i ? &residents[i - 1] : NULL;
    if (r && (const char *)p + n <= r->ptr + r->bytes) {
        *nonres = 0;
        if (!r->metal_buf) {
            const uintptr_t rlo = (uintptr_t)r->ptr & ~(uintptr_t)(page - 1);
            const uintptr_t rhi = ((uintptr_t)r->ptr + r->bytes + page - 1) & ~(uintptr_t)(page - 1);
            @autoreleasepool {
                id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)rlo length:rhi - rlo options:MTLResourceStorageModeShared deallocator:nil];
                if (!b) return NULL;
                r->metal_buf = (void *)CFBridgingRetain(b);
                r->metal_lo = rlo;
            }
        }
        *off = (uintptr_t)p - r->metal_lo;
        return r->metal_buf;
    }
    *nonres = 1;
    const uintptr_t lo = (uintptr_t)p & ~(uintptr_t)(page - 1);
    const uintptr_t hi = ((uintptr_t)p + (n ? n : 1) + page - 1) & ~(uintptr_t)(page - 1);
    *off = (uintptr_t)p - lo;
    @autoreleasepool {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)lo length:hi - lo options:MTLResourceStorageModeShared deallocator:nil];
        return b ? (void *)CFBridgingRetain(b) : NULL;
    }
}

static id<MTLBuffer> metal_wrap(id<MTLDevice> dev, const void *p, size_t n, size_t *off, job *j) {
    int nonres = 0;
    void *buf = metal_wrap_at(dev, p, n, off, &nonres, resident_upto(p));
    if (!buf) return nil;
    if (j->trace) {
        j->shared += n;
        if (!nonres) j->resident += n;
    }
    return nonres ? CFBridgingRelease(buf) : (__bridge id<MTLBuffer>)buf;
}

static id<MTLDevice> mdev;
static id<MTLCommandQueue> mqueue;
static NSUInteger mmax;

static int metal_setup(void) {
    if (mdev && mqueue) return 0;
    @autoreleasepool {
        if (!mdev) mdev = MTLCreateSystemDefaultDevice();
        if (!mdev) return -1;
        if (!mqueue) mqueue = [mdev newCommandQueue];
        if (!mqueue) return -1;
        mmax = mdev.maxBufferLength;
        return 0;
    }
}

static int metal_unified(void) {
    return mdev.hasUnifiedMemory;
}

// osir_rt_gpu: con memoria unificada, lo que el sistema aconseja usar desde la GPU menos lo que
// este proceso ya tiene en ella.
static int metal_gpu(char *nombre, uint64_t cap, uint64_t *libre, uint64_t *total) {
    if (metal_setup()) return -1;
    @autoreleasepool {
        if (cap) snprintf(nombre, cap, "%s", mdev.name.UTF8String);
        const uint64_t uso = mdev.currentAllocatedSize;
        *total = mdev.recommendedMaxWorkingSetSize;
        *libre = *total > uso ? *total - uso : 0;
    }
    return 0;
}

typedef struct {
    const char *source;
    void *pipeline;
    uint64_t lanes;
    uint64_t tile; // Elementos por cada `lanes` hilos: más de uno si el kernel va por teselas.
    // Con la marca `osir-grupo`: hilos de cada grupo y sus filas de pesos y de entrada. `n`, los elementos de
    // una fila de la salida, es un número o el argumento `n_arg`.
    uint64_t hilos, pesos, entrada, n;
    int64_t n_arg;
} pipe_entry;
enum { PIPE_CACHE = 256 };
static pipe_entry pipe_cache[PIPE_CACHE];

// Grupos de hilos para `rows` elementos; 0 si no caben en 32 bits.
static uint64_t metal_groups(uint64_t rows, uint64_t lanes, uint64_t tile, uint64_t width) {
    const uint64_t threads = (rows + tile - 1) / tile * lanes;
    return rows > UINT32_MAX || threads > UINT32_MAX ? 0 : (threads + width - 1) / width;
}

// Los grupos de un kernel con la marca `osir-grupo`. Basta con que haya alguno: entre todos recorren las teselas.
static uint64_t metal_grupos_de_teselas(const pipe_entry *e, const task *t, uint64_t rows) {
    uint64_t n = e->n;
    if (e->n_arg >= 0 && (uint64_t)e->n_arg < t->count) {
        const buffer a = t->args[e->n_arg];
        if (a.kind == VALUE && a.size == 8) n = *(const uint64_t *)a.ptr;
        else if (a.kind == VALUE && a.size == 4) n = *(const uint32_t *)a.ptr;
    }
    if (rows > UINT32_MAX) return 0;
    if (!n || rows <= n) n = MAX(rows, 1);
    const uint64_t grupos = ((n + e->pesos - 1) / e->pesos) * ((rows / n + e->entrada - 1) / e->entrada);
    const uint64_t tope = MIN(e->hilos >= 256 ? UINT64_C(640) : UINT64_C(1024), UINT32_MAX / e->hilos);
    return MIN(MAX(grupos, 1), tope);
}

static const pipe_entry *metal_pipeline_lookup(const char *source) {
    if (!source) return NULL;
    const unsigned home = (unsigned)(((uint64_t)(uintptr_t)source * UINT64_C(11400714819323198485)) >> 56);
    pipe_entry *slot = NULL;
    for (unsigned k = 0; k < PIPE_CACHE; ++k) {
        pipe_entry *c = &pipe_cache[(home + k) & (PIPE_CACHE - 1)];
        if (c->source == source) return c;
        if (!c->source) {
            slot = c;
            break;
        }
    }
    pipe_entry e = {.source = source, .lanes = 1, .tile = 1, .n_arg = -1};
    const char *grupo = strstr(source, "osir-grupo ");
    if (grupo) {
        char *fin;
        e.hilos = strtoull(grupo + 11, &fin, 10);
        e.pesos = strtoull(fin, &fin, 10);
        e.entrada = strtoull(fin, &fin, 10);
        if (fin[0] == ' ' && fin[1] == '@') e.n_arg = strtoll(fin + 2, NULL, 10);
        else e.n = strtoull(fin, NULL, 10);
        if (!e.hilos || !e.pesos || !e.entrada) return NULL;
    }
    OBS(const uint64_t obs_t = now_ns();)
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> lib = [mdev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                              options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"osir_loop"];
        id<MTLComputePipelineState> pipeline = fn ? [mdev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < (e.hilos ? e.hilos : 256)) {
            if (error && getenv("OSIR_TRACE_DEVICES")) fprintf(stderr,"%s\n", error.localizedDescription.UTF8String);
            OBS(obs_porque = pipeline ? "el núcleo gasta demasiados registros: no le caben los hilos de cada grupo" : "Metal no admite el núcleo: OSIR_TRACE_DEVICES=1 enseña su error";)
            return NULL;
        }
        e.lanes = strstr(source, "osir-lanes 256") ? 256 : strstr(source, "osir-lanes 32") ? 32 : 1;
        if (e.lanes > 1 && pipeline.threadExecutionWidth != 32) return NULL;
        const char *marca = strstr(source, "osir-tile ");
        if (marca) e.tile = MAX(strtoull(marca + 10, NULL, 10), 1);
        if (!slot) {
            slot = &pipe_cache[home];
            if (slot->pipeline) CFRelease(slot->pipeline);
        }
        e.pipeline = (void *)CFBridgingRetain(pipeline);
        *slot = e;
    }
    OBS(obs_anota(source, OBS_COMPILA, 1, 0, now_ns() - obs_t);)
    return slot;
}

static int replay_metal_read(void *dst, replay_ptr src, size_t len) {
    memcpy(dst, (const void *)(uintptr_t)src, len);
    return 0;
}
static int replay_metal_write(replay_ptr dst, const void *src, size_t len) {
    memcpy((void *)(uintptr_t)dst, src, len);
    return 0;
}

static int metal_loop(job *j) {
    @autoreleasepool {
        uint64_t start = j->trace ? now_ns() : 0;
        task *t = j->t;
        if (metal_setup()) return -1;
        const pipe_entry *nucleo = metal_pipeline_lookup(t->source);
        if (!nucleo) return -1;
        const uint64_t hilos = nucleo->hilos ? nucleo->hilos : 256;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)nucleo->pipeline;
        id<MTLCommandBuffer> cb = [mqueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;
        [enc setComputePipelineState:pipeline];
        id<MTLBuffer> trap = nil, output = nil, partial = nil;
        CUENTA(id<MTLBuffer> gcnt = nil; void *gcnt_dst = NULL; size_t gcnt_bytes = 0;)
        id<MTLBuffer> mask = nil;
        void *dst = NULL;
        size_t width = 0;
        uint32_t rows = j->rows;
        uint64_t groups = nucleo->hilos ? metal_grupos_de_teselas(nucleo, t, j->rows) : metal_groups(j->rows, nucleo->lanes, nucleo->tile, 256);
        if (!groups) { [enc endEncoding]; return -1; }
        NSMutableDictionary<NSNumber *,id<MTLBuffer>> *saved = env_value(ENV_REPLAY) ? [NSMutableDictionary dictionary] : nil;
        NSMutableDictionary<NSNumber *,NSNumber *> *offsets = saved ? [NSMutableDictionary dictionary] : nil;
        for (uint64_t i=0; i<t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind == COUNT || a.kind == VALUE) {
                [enc setBytes:a.kind == COUNT ? &rows : a.ptr length:a.size atIndex:i];
                continue;
            }
            uint64_t n = a.kind == FULL || ES_CUENTA(a) ? a.len : a.kind == TRAP ? 1 : a.kind == PARTIAL ? groups : j->rows;
            size_t bytes = n*a.size;
            if (bytes > mmax) { [enc endEncoding]; return -1; }
            id<MTLBuffer> buf;
            size_t off = 0;
            // Entradas y salidas, sin copiar: el kernel lee y escribe la memoria del host.
            // La salida de par_compact sigue en un buffer aparte (se compacta al volver).
            CUENTA(if (ES_CUENTA(a)) {
                buf = gcnt = [mdev newBufferWithBytes:a.ptr length:MAX(bytes,4) options:MTLResourceStorageModeShared];
                gcnt_dst = a.ptr, gcnt_bytes = bytes;
            } else)
            if ((a.kind == FULL || a.kind == INPUT || (a.kind == OUTPUT && !t->chunk)) && bytes) {
                const char *p = (const char *)a.ptr + (a.kind == FULL ? 0 : j->start*a.size);
                buf = j->copy ? nil : metal_wrap(mdev, p, bytes, &off, j);
                // Staging is also the fallback when the host allocation
                // cannot be mapped as complete Metal pages.
                if (!buf) {
                    off = 0;
                    if (a.kind == OUTPUT) {
                        output = buf = [mdev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                        dst = (char *)a.ptr + j->start*a.size;
                        width = a.size;
                    } else {
                        OBS(const uint64_t obs_t = now_ns();)
                        buf = [mdev newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared];
                        if (j->trace && buf) j->upload += bytes;
                        OBS(if (buf) obs_anota(t->source, OBS_SUELTO, 1, bytes, now_ns() - obs_t);)
                    }
                }
            } else {
                buf = [mdev newBufferWithLength:MAX(bytes,4) options:MTLResourceStorageModeShared];
            }
            if (!buf) { [enc endEncoding]; return -1; }
            if (a.kind == OUTPUT && t->chunk) {
                output = buf;
                width = a.size;
                dst = a.ptr;
            } else if (a.kind == PARTIAL) partial = buf;
            else if (a.kind == TRAP) {trap = buf; memset(trap.contents,0,4);}
            if (saved) {
                saved[@(i)] = buf;
                offsets[@(i)] = @(off);
            }
            [enc setBuffer:buf offset:off atIndex:i];
        }
        if (t->chunk) {
            mask = [mdev newBufferWithLength:rows options:MTLResourceStorageModeShared];
            if (!mask) { [enc endEncoding]; return -1; }
            [enc setBuffer:mask offset:0 atIndex:t->count+1];
        }
        replay_slot *check = NULL;
        if (saved) {
            for (uint64_t i = 0; i < t->count; ++i) {
                buffer a = t->args[i];
                if (!replay_mutable(a)) continue;
                size_t n = a.kind == TRAP ? 1 : a.kind == PARTIAL ? groups : ES_CUENTA(a) ? a.len : rows;
                char *p = saved[@(i)].contents;
                replay_save(&check, i, (uintptr_t)(p + offsets[@(i)].unsignedLongLongValue), n * a.size, replay_metal_read);
            }
            if (mask) replay_save(&check, t->count + 1, (uintptr_t)mask.contents, rows, replay_metal_read);
        }
        uint64_t submit = 0, sent = 0;
        OBS(uint64_t obs_t = 0; double hasta = 0;)
        for (int pass = 0; ; ++pass) {
            if (pass) {
                cb = [mqueue commandBuffer];
                enc = [cb computeCommandEncoder];
                if (!enc) replay_error();
                [enc setComputePipelineState:pipeline];
                for (uint64_t i = 0; i < t->count; ++i) {
                    buffer a = t->args[i];
                    if (a.kind == COUNT || a.kind == VALUE)
                        [enc setBytes:a.kind == COUNT ? &rows : a.ptr length:a.size atIndex:i];
                    else [enc setBuffer:saved[@(i)] offset:offsets[@(i)].unsignedLongLongValue atIndex:i];
                }
                if (mask) [enc setBuffer:mask offset:0 atIndex:t->count+1];
            }
            [enc setBytes:&j->start length:8 atIndex:t->count];
            [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(hilos,1,1)];
            [enc endEncoding];
            submit = j->trace ? now_ns() : 0;
            [cb commit];
            sent = j->trace ? now_ns() : 0;
            OBS(obs_t = now_ns();)
            [cb waitUntilCompleted];
            OBS(obs_anota(t->source, OBS_ESPERA, 1, 0, now_ns() - obs_t); obs_kernel(t->source, cb, &hasta); obs_t = now_ns();)
            if (!check || cb.status != MTLCommandBufferStatusCompleted) break;
            replay_check(check, pass, replay_metal_read, replay_metal_write, t->source);
            if (pass == 2) break;
        }
        replay_free(check);
        if (j->trace) {
            j->prepare_ns = submit - start;
            j->launch_ns = sent - submit;
            j->barrier_ns = now_ns() - sent;
            if (cb.GPUEndTime >= cb.GPUStartTime)
                j->gpu_ns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        }
        if (cb.status != MTLCommandBufferStatusCompleted || (trap && *(uint32_t *)trap.contents)) return -1;
        CUENTA(if (gcnt) memcpy(gcnt_dst, gcnt.contents, gcnt_bytes);)
        if (output && !t->chunk) {
            memcpy(dst, output.contents, width * rows);
            if (j->trace) j->download += width * rows;
            OBS(obs_anota(t->source, OBS_SALIDA, 1, width * rows, now_ns() - obs_t);)
        }
        if (t->merge) t->merge(partial.contents,groups,&j->partial);
        if (mask) {
            const uint8_t *keep = mask.contents;
            const char *values = output.contents;
            const uint64_t *offsets = t->parts;
            uint64_t pos = offsets[j->start/t->chunk];
            uint64_t end = offsets[(t->rows+t->chunk-1)/t->chunk];
            OBS(const uint64_t obs_pos = pos;)
            for (size_t r=0; r<rows; ++r) {
                if (!keep[r]) continue;
                if (pos >= end) return -1;
                memcpy((char *)dst+pos*width, values+r*width, width);
                ++pos;
            }
            if (pos != end) return -1;
            OBS(obs_anota(t->source, OBS_SALIDA, 1, (end - obs_pos) * width, now_ns() - obs_t);)
        }
        return 0;
    }
}

// Modo lote (osir_rt_lote_inicio): los bucles se encolan, todos enteros en la GPU, en un
// solo command buffer con una sola palabra de trampas para todos. Nada se espera hasta lote_vaciar.
static id<MTLCommandBuffer> lote_cb;
static id<MTLComputeCommandEncoder> lote_enc;
static void *lote_pipe;
// La GPU puede ejecutar a la vez los kernels del lote que no dependen unos de otros. Cada argumento trae dónde empieza y cuánto
// mide, y el kernel no se sale de ahí: antes de uno que lee lo que otro ha escrito desde la última barrera, o que escribe lo que
// otro lee o escribe, va una barrera. Entre dos codificadores ya espera Metal, que sigue cada búfer.
enum { LOTE_ACCESOS = 256 };
static struct { uintptr_t de, hasta; int escribe; } lote_accesos[LOTE_ACCESOS];
static unsigned lote_accesos_n;
static int lote_tope; // lo próximo va detrás de una barrera, toque lo que toque

static id<MTLComputeCommandEncoder> lote_codificador(id<MTLCommandBuffer> cb) {
    static int serie = -1;
    if (serie < 0) serie = getenv("OSIR_LOTE_SERIE") != NULL; // Para comparar: de uno en uno.
    lote_accesos_n = 0;
    lote_tope = 0;
    lote_pipe = NULL;
    return [cb computeCommandEncoderWithDispatchType:serie ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
}

// Apunta lo que toca `t`. 1 si antes hace falta una barrera.
static int lote_depende(const task *t, uint64_t rows) {
    int espera = lote_tope;
    for (int vuelta = 0;; vuelta = 1) {
        const unsigned antes = lote_accesos_n;
        unsigned n = antes;
        for (uint64_t i = 0; i < t->count && !espera; ++i) {
            const buffer a = t->args[i];
            if (a.kind > OUTPUT) continue;
            const uintptr_t de = (uintptr_t)a.ptr, hasta = de + (a.kind == FULL ? a.len : rows) * a.size;
            if (de == hasta) continue;
            const int escribe = a.kind == OUTPUT;
            for (unsigned k = 0; k < antes && !espera; ++k)
                espera = (escribe || lote_accesos[k].escribe) && de < lote_accesos[k].hasta && lote_accesos[k].de < hasta;
            if (n == LOTE_ACCESOS) espera = 1;
            else if (!espera) lote_accesos[n].de = de, lote_accesos[n].hasta = hasta, lote_accesos[n++].escribe = escribe;
        }
        if (!espera || vuelta) {
            // Con más argumentos de los que caben, lo siguiente espera.
            lote_tope = espera;
            lote_accesos_n = n;
            return vuelta;
        }
        lote_accesos_n = 0;
        espera = 0;
    }
}

static id<MTLBuffer> lote_trap;
// Cada trozo kernels (OSIR_LOTE_TROZO, por defecto 48) se envía lo codificado y se
// sigue en otro command buffer de la misma cola: la GPU trabaja mientras el host codifica.
static NSMutableArray<id<MTLCommandBuffer>> *lote_enviados;
static unsigned lote_en_trozo;
static int lote_nonres_dirty;
// Una misma activación sin registrar debe usar el mismo MTLBuffer en
// todo el lote. Metal no rastrea dependencias entre dos envoltorios de
// la misma página. Acotar la caché y serializar los solapes parciales.
enum { LOTE_BUFFERS = 64 };
typedef struct {
    uintptr_t begin, end;
    size_t off;
    void *buffer;
    uint8_t written;
} lote_buffer;
static lote_buffer lote_buffers[LOTE_BUFFERS];
static unsigned lote_count;

static void lote_clear_buffers(void) {
    while (lote_count) CFRelease(lote_buffers[--lote_count].buffer);
}

// Pequeños búferes de solo lectura fuera de residentes y sin escrituras previas en este lote:
// `setBytes` los copia en el command buffer sin crear un MTLBuffer ni forzar esperas.
static int lote_can_inline_at(const void *p, size_t n, size_t at) {
    if (!p || !n || n > 4096) return 0;
    uintptr_t start = (uintptr_t)p;
    if (n > UINTPTR_MAX - start) return 0;
    uintptr_t end = start + n;
    if ((at && start < (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        || (at < resident_count && end > (uintptr_t)residents[at].ptr))
        return 0;
    for (unsigned i = 0; i < lote_count; ++i)
        if (lote_buffers[i].written && start < lote_buffers[i].end && end > lote_buffers[i].begin)
            return 0;
    return 1;
}

static void *lote_wrap_at(const void *p, size_t n, size_t *off, int *nonres, int *sync, int write, size_t at) {
    uintptr_t start = (uintptr_t)p;
    if (n > UINTPTR_MAX - start) return NULL;
    uintptr_t end = start + n;
    if (at && end <= (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        return metal_wrap_at(mdev, p, n, off, nonres, at);

    int overlap = (at && start < (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        || (at < resident_count && end > (uintptr_t)residents[at].ptr);
    for (unsigned i = 0; i < lote_count; ++i) {
        if (start >= lote_buffers[i].begin && end <= lote_buffers[i].end && !overlap) {
            lote_buffers[i].written |= (uint8_t)write;
            *off = lote_buffers[i].off + (start - lote_buffers[i].begin);
            *nonres = 0; // prestado por la caché hasta metal_flush
            return lote_buffers[i].buffer;
        }
        overlap |= start < lote_buffers[i].end && end > lote_buffers[i].begin;
    }
    void *buf = metal_wrap_at(mdev, p, n, off, nonres, at);
    if (!buf) return NULL;
    if (overlap || lote_count == LOTE_BUFFERS) {
        *sync = 1;
    } else {
        lote_buffers[lote_count++] = (lote_buffer){start, end, *off, buf, (uint8_t)write};
        *nonres = 0; // la caché adquiere la referencia de metal_wrap_at
    }
    return buf;
}

static double lote_gpu_s;
OBS(
// De qué función es cada command buffer de lote_enviados: al observar llevan un kernel cada uno.
static const char **obs_lote;
static size_t obs_lote_n, obs_lote_cap;
)

static int metal_lote_trozo(void) {
    OBS(if (osir_obs_gpu_mira()) return 1;)
    static int trozo;
    if (!trozo) {
        const char *s = getenv("OSIR_LOTE_TROZO");
        int v = 0;
        if (s && *s) {
            char *end = NULL;
            long parsed = strtol(s, &end, 10);
            if (end != s && *end == '\0' && parsed > 0)
                v = parsed > 4096 ? 4096 : (int)parsed;
        }
        trozo = v ? v : 48;
    }
    return trozo;
}

// Dos marcas por encoder, resueltas juntas después de la espera normal del lote.
// Si faltan los contadores, OSIR_LOTE_DEPURA conserva la vía de un envío por núcleo.
static id<MTLCounterSampleBuffer> marcas;
static struct { const char *fuente; uint64_t filas; } medida[MAX_MUESTRAS_METAL];
static MTLTimestamp cpu_inicio, gpu_inicio;

static void prepara_marcas(void) {
    static int listo;
    if (listo) return;
    listo = 1;
    if (!getenv("OSIR_LOTE_ENCODERS") || !getenv("OSIR_LOTE_TIEMPOS")) return;
    if (@available(macOS 11.0, *)) {
        if (![mdev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for (id<MTLCounterSet> set in mdev.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 2 * MAX_MUESTRAS_METAL;
            marcas = [mdev newCounterSampleBufferWithDescriptor:d error:NULL];
            break;
        }
    }
}

static void lee_marcas(void) {
    if (!lote_muestras) return;
    const int n = lote_muestras;
    lote_muestras = 0;
    if (@available(macOS 11.0, *)) {
        MTLTimestamp cpu_fin, gpu_fin;
        [mdev sampleTimestamps:&cpu_fin gpuTimestamp:&gpu_fin];
        NSData *datos = [marcas resolveCounterRange:NSMakeRange(0, 2 * n)];
        if (datos.length != 2 * n * sizeof(MTLCounterResultTimestamp) ||
            gpu_fin <= gpu_inicio || cpu_fin <= cpu_inicio) return;
        // Metal devuelve el reloj de CPU en nanosegundos, incluso en Apple Silicon.
        const double ms = (double)(cpu_fin - cpu_inicio) / (gpu_fin - gpu_inicio)
                          * 1e-6;
        const MTLCounterResultTimestamp *v = datos.bytes;
        for (int i = 0; i < n; ++i) {
            const uint64_t a = v[2*i].timestamp, b = v[2*i+1].timestamp;
            if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
            const char *nom;
            int len = fuente_nombre(medida[i].fuente, &nom);
            fprintf(stderr, "osir kernel %.*s %llu %.6f\n", len, nom,
                    (unsigned long long)medida[i].filas, (b - a) * ms);
        }
    }
}

// En modo de prueba se codifican también dos copias del tramo. Metal
// retiene los buffers y copia los escalares en setBytes al codificar.
static id<MTLCommandBuffer> repetido_cb[2];
static id<MTLComputeCommandEncoder> repetido_enc[2];
static replay_slot *imagen_metal;

static void metal_envia_tramo(void) {
    [lote_enc endEncoding];
    lote_pipe = NULL;
    [lote_cb commit];
    if (!imagen_metal) return;
    id<MTLCommandBuffer> actual = lote_cb;
    for (int pass = 0; ; ++pass) {
        [actual waitUntilCompleted];
        if (actual.status != MTLCommandBufferStatusCompleted) replay_error();
        replay_check(imagen_metal, pass, replay_metal_read, replay_metal_write, "in `tramo Metal`");
        if (pass == 2) break;
        [repetido_enc[pass] endEncoding];
        actual = repetido_cb[pass];
        [actual commit];
        repetido_enc[pass] = nil;
        repetido_cb[pass] = nil;
    }
    if (lote_trace) fprintf(stderr, "osir replay Metal: %u núcleos, 3 ejecuciones iguales\n", lote_en_trozo);
    replay_free(imagen_metal);
    imagen_metal = NULL;
}

static int metal_encode(task *t, uint64_t rows) {
    if (metal_setup()) {
        OBS(obs_porque = "no hay una GPU de Metal";)
        return -1;
    }
    const pipe_entry *nucleo = metal_pipeline_lookup(t->source);
    if (!nucleo) return -1;
    void *pipeline = nucleo->pipeline;
    uint32_t rows32 = (uint32_t)rows;
    // Si hay pocos grupos SIMD independientes, repartirlos entre más núcleos.
    // Solo los bucles de 32 carriles por salida o por tesela de cuatro salidas.
    const int pocos = (nucleo->tile == 1 && rows <= 128) || (nucleo->tile == 4 && rows <= 8192);
    const uint64_t width = nucleo->hilos ? nucleo->hilos : nucleo->lanes == 32 && pocos ? 32 : 256;
    uint64_t groups = nucleo->hilos ? metal_grupos_de_teselas(nucleo, t, rows) : metal_groups(rows, nucleo->lanes, nucleo->tile, width), start = 0;
    if (!groups) return -1;
    // Primero se comprueba y envuelve todo; nada se codifica si algo falla.
    const size_t nbuf = t->count ? (size_t)t->count : 1;
    void *bufs[nbuf];
    uint8_t nonres[nbuf];
    uint8_t inlined[nbuf];
    size_t offs[nbuf];
    size_t ilens[nbuf];
    uint64_t wrapped = 0;
    int ambiguous = 0;
    for (uint64_t i=0; i<t->count; ++i) {
        buffer a = t->args[i];
        bufs[i] = NULL;
        nonres[i] = 0;
        inlined[i] = 0;
        offs[i] = 0;
        ilens[i] = 0;
        if (a.kind == COUNT || a.kind == VALUE || a.kind == TRAP) { wrapped = i + 1; continue; }
        if (a.kind == PARTIAL || ES_CUENTA(a)) goto fail;
        uint64_t n = a.kind == FULL ? a.len : rows;
        size_t bytes = n*a.size;
        const size_t at = resident_upto(a.ptr);
        if (a.kind != OUTPUT && bytes && bytes <= 4096 && lote_can_inline_at(a.ptr, bytes, at)) {
            inlined[i] = 1;
            ilens[i] = bytes;
            wrapped = i + 1;
            continue;
        }
        if (!bytes) bytes = 1;
        OBS(obs_porque = bytes > mmax ? "un argumento es mayor de lo que admite la GPU" : "la GPU no puede leer la memoria de un argumento";)
        if (bytes > mmax) goto fail;
        int nr = 0;
        bufs[i] = lote_wrap_at(a.ptr, bytes, &offs[i], &nr, &ambiguous, a.kind == OUTPUT, at);
        nonres[i] = (uint8_t)nr;
        if (!bufs[i]) goto fail;
        wrapped = i + 1;
    }
    const unsigned trozo = (unsigned)metal_lote_trozo();
    // La barrera cubre ambos lados de un acceso sin identidad estable.
    const int sync_nonres = ambiguous || lote_nonres_dirty;
    if (lote_cb && (lote_en_trozo >= trozo || sync_nonres)) {
        @autoreleasepool {
            metal_envia_tramo();
            OBS(const uint64_t obs_t = now_ns();)
            if (sync_nonres) [lote_cb waitUntilCompleted];
            OBS(if (sync_nonres) obs_anota(NULL, OBS_ESPERA, 1, 0, now_ns() - obs_t);)
            [lote_enviados addObject:lote_cb];
            lote_cb = nil;
            lote_enc = nil;
            lote_nonres_dirty = 0;
        }
    }
    if (!lote_trap) {
        @autoreleasepool {
            lote_trap = [mdev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            if (!lote_trap) goto fail;
            memset(lote_trap.contents, 0, 4);
            lote_enviados = [NSMutableArray array];
        }
    }
    if (!lote_cb || marcas) {
        @autoreleasepool {
            prepara_marcas();
            if (!lote_cb) {
                lote_cb = [mqueue commandBuffer];
                lote_en_trozo = 0;
                lote_nonres_dirty = 0;
            } else {
                [lote_enc endEncoding];
                lote_enc = nil;
                lote_pipe = NULL;
            }
            if (marcas) {
                if (@available(macOS 11.0, *)) {
                    if (!lote_muestras) [mdev sampleTimestamps:&cpu_inicio gpuTimestamp:&gpu_inicio];
                    MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
                    MTLComputePassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
                    a.sampleBuffer = marcas;
                    a.startOfEncoderSampleIndex = 2 * lote_muestras;
                    a.endOfEncoderSampleIndex = 2 * lote_muestras + 1;
                    lote_enc = [lote_cb computeCommandEncoderWithDescriptor:d];
                    lote_pipe = NULL;
                }
                if (!lote_enc) goto fail;
                medida[lote_muestras].fuente = t->source;
                medida[lote_muestras++].filas = rows;
            } else {
                lote_enc = lote_codificador(lote_cb);
                if (!lote_enc) { lote_cb = nil; goto fail; }
            }
        }
    }
    lote_nonres_dirty = ambiguous;
    ++lote_en_trozo;
    OBS(
    if (obs_lote_n == obs_lote_cap) {
        obs_lote_cap = obs_lote_cap ? 2 * obs_lote_cap : 1024;
        if (!(obs_lote = realloc(obs_lote, obs_lote_cap * sizeof *obs_lote))) abort();
    }
    obs_lote[obs_lote_n++] = t->source;
    )
    if (!imagen_metal && lote_en_trozo == 1 && env_value(ENV_REPLAY)) {
        replay_save(&imagen_metal, 33, (uintptr_t)lote_trap.contents, 4, replay_metal_read);
        for (int pass = 0; pass < 2; ++pass) {
            repetido_cb[pass] = [mqueue commandBuffer];
            if (!repetido_cb[pass]) replay_error();
        }
    }
    if (imagen_metal) {
        for (uint64_t i = 0; i < t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind == OUTPUT)
                replay_save(&imagen_metal, i, (uintptr_t)a.ptr, rows * a.size, replay_metal_read);
        }
    }
    const int barrera = lote_depende(t, rows);
    lote_barreras += barrera;
    for (int pass = 0; pass < (imagen_metal ? 3 : 1); ++pass) {
        id<MTLComputeCommandEncoder> enc = lote_enc;
        if (pass) {
            if (marcas) {
                [repetido_enc[pass-1] endEncoding];
                repetido_enc[pass-1] = nil;
            }
            if (!repetido_enc[pass-1])
                repetido_enc[pass-1] = [repetido_cb[pass-1] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            enc = repetido_enc[pass-1];
            if (!enc) replay_error();
        }
        if (barrera) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (pass || pipeline != lote_pipe) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
            if (!pass) lote_pipe = pipeline;
        }
        for (uint64_t i = 0; i < t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind == COUNT || a.kind == VALUE) [enc setBytes:a.kind == COUNT ? &rows32 : a.ptr length:a.size atIndex:i];
            else if (a.kind == TRAP) [enc setBuffer:lote_trap offset:0 atIndex:i];
            else if (inlined[i]) [enc setBytes:a.ptr length:ilens[i] atIndex:i];
            else [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:offs[i] atIndex:i];
        }
        [enc setBytes:&start length:8 atIndex:t->count];
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    }
    for (uint64_t i = 0; i < t->count; ++i)
        if (nonres[i]) CFRelease(bufs[i]);
    return 0;
fail:
    if (!lote_cb && !lote_enviados.count) {
        lote_clear_buffers();
        lote_trap = nil;
        lote_enviados = nil;
    }
    for (uint64_t k=0; k<wrapped; ++k) {
        if (nonres[k] && bufs[k]) CFRelease(bufs[k]);
    }
    return -1;
}

// Espera lo encolado. 0 si todo terminó sin trampas (ni subnormales); -1 si no.
static uint32_t lote_trap_bits;
static int metal_flush(void) {
    if (!lote_trap) { lote_clear_buffers(); return 0; }
    int bad = 0;
    @autoreleasepool {
        if (lote_cb) {
            metal_envia_tramo();
            [lote_enviados addObject:lote_cb];
        }
        OBS(const uint64_t obs_t = now_ns();)
        [lote_enviados.lastObject waitUntilCompleted];
        OBS(obs_anota(NULL, OBS_ESPERA, 1, 0, now_ns() - obs_t); double hasta = 0; size_t k = 0;)
        lote_gpu_s = 0;
        for (id<MTLCommandBuffer> cb in lote_enviados) {
            [cb waitUntilCompleted];
            bad |= cb.status != MTLCommandBufferStatusCompleted;
            lote_gpu_s += cb.GPUEndTime - cb.GPUStartTime;
            OBS(if (osir_obs_gpu_mira() && k < obs_lote_n) obs_kernel(obs_lote[k++], cb, &hasta);)
        }
        lee_marcas();
        OBS(obs_lote_n = 0;)
        lote_trap_bits = *(uint32_t *)lote_trap.contents;
        bad |= lote_trap_bits != 0;
        lote_cb = nil;
        lote_enc = nil;
        lote_en_trozo = 0;
        lote_nonres_dirty = 0;
        lote_trap = nil;
        lote_clear_buffers();
        lote_enviados = nil;
    }
    return bad ? -1 : 0;
}

// Envía lo codificado y deja que se siga en otro command buffer. Con `devices` tomado.
static void metal_corta(void) {
    if (!lote_cb) return;
    @autoreleasepool {
        metal_envia_tramo();
        // El siguiente kernel ya no sabría que hay que esperar a este.
        if (lote_nonres_dirty) [lote_cb waitUntilCompleted];
        [lote_enviados addObject:lote_cb];
        lote_cb = nil;
        lote_enc = nil;
        lote_en_trozo = 0;
        lote_nonres_dirty = 0;
    }
}

// Si la GPU ha terminado con todo lo enviado. No espera.
static int metal_acabado(void) {
    id<MTLCommandBuffer> cb = lote_enviados.lastObject;
    return !cb || cb.status >= MTLCommandBufferStatusCompleted;
}

#ifdef OSIR_IO_TANDA
// La red y el disco dentro de un lote (el contrato, en osir_dot.c). La memoria es la misma para la CPU y la GPU, así
// que no se copia nada; lo que hay que resolver es cuándo ve cada una lo que ha escrito la otra. Hay dos formas:
//
// - Un kernel que avisa y otro que mira la memoria hasta que la CPU contesta. Parar cuesta unos 12 us, pero lo que ha
//   escrito un kernel normal se queda en la caché de la GPU y lo que ha escrito la CPU no llega a ella: `asoma` repasa
//   esos bytes con accesos coherentes, a unos 40 us por MB (sin eso, los datos salen mal siempre).
// - Un MTLSharedEvent entre dos command buffers: unos 80 us, sin repaso, y mientras espera la GPU está libre.
//
// Van por evento la primera de cada lote, porque los equipos llegan a ella cada uno a su hora, las de muchos bytes y
// todas si no hay MSL 3.2. En las demás el kernel mira medio segundo como mucho, para no dejar la pantalla sin GPU. Si
// se pasa, lo de detrás se calcula con datos a medias y el lote se da por malo (osir_rt_tanda_tarde).
static NSString *const tanda_fuente =
    @"#include <metal_stdlib>\n"
     "#pragma METAL internals : enable\n"
     "using namespace metal;\n"
     "#define VALLA atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3))\n"
     "typedef volatile coherent(system) device uint *zona;\n"
     "kernel void asoma(zona x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i]; }\n"
     "kernel void avisa(zona m [[buffer(0)]], constant uint &v [[buffer(1)]]) { VALLA; m[0] = v; VALLA; }\n"
     "kernel void espera(zona m [[buffer(0)]], constant uint &v [[buffer(1)]]) {\n"
     "    for (uint k = 0; k < 2000000u && !m[48]; k++) { VALLA; if (int(m[32] - v) >= 0) return; }\n"
     "    m[48] = 1u;\n"
     "}\n";
enum { TANDA_LARGA = 4 << 20, TANDA_TURNOS = 256 };
static struct {
    int lista; // 1, con kernels; 2, solo eventos; -1, no se puede
    uint32_t turno;
    id<MTLComputePipelineState> asoma, avisa, espera;
    id<MTLBuffer> marca;             // [0], el último turno de la GPU; [32], el último contestado; [48], si alguno llegó tarde
    id<MTLSharedEvent> llega, sigue; // lo mismo, con eventos
    id<MTLCommandBuffer> de[TANDA_TURNOS]; // dónde va el aviso de cada turno
    uint8_t evento[TANDA_TURNOS];
} tanda;

// Que haya un command buffer con su codificador, como en metal_encode.
static int tanda_abre(void) {
    @autoreleasepool {
        if (!lote_trap) {
            lote_trap = [mdev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            if (!lote_trap) return -1;
            memset(lote_trap.contents, 0, 4);
            lote_enviados = [NSMutableArray array];
        }
        if (!lote_cb) {
            lote_cb = [mqueue commandBuffer];
            lote_en_trozo = 0;
            lote_nonres_dirty = 0;
        }
        if (lote_cb && !lote_enc) lote_enc = lote_codificador(lote_cb);
        if (lote_enc) return 0;
        lote_cb = nil;
        return -1;
    }
}

static id<MTLComputePipelineState> tanda_kernel(id<MTLLibrary> lib, NSString *nombre) {
    id<MTLFunction> f = [lib newFunctionWithName:nombre];
    return f ? [mdev newComputePipelineStateWithFunction:f error:NULL] : nil;
}

static int tanda_lista(void) {
    if (tanda.lista) return tanda.lista > 0 ? 0 : -1;
    if (metal_setup()) return -1;
    @autoreleasepool {
        tanda.llega = [mdev newSharedEvent];
        tanda.sigue = [mdev newSharedEvent];
        tanda.lista = tanda.llega && tanda.sigue ? 2 : -1;
        // Para las pruebas: con «evento» no se usan los kernels.
        const char *como = getenv("OSIR_GPU_ESPERA");
        if (tanda.lista < 0 || (como && !strcmp(como, "evento"))) return tanda.lista > 0 ? 0 : -1;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            MTLCompileOptions *op = [MTLCompileOptions new];
            op.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> lib = [mdev newLibraryWithSource:tanda_fuente options:op error:NULL];
            tanda.asoma = tanda_kernel(lib, @"asoma");
            tanda.avisa = tanda_kernel(lib, @"avisa");
            tanda.espera = tanda_kernel(lib, @"espera");
            tanda.marca = [mdev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            if (tanda.asoma && tanda.avisa && tanda.espera && tanda.marca) tanda.lista = 1;
        }
#endif
    }
    return 0;
}

static void tanda_uno(id<MTLComputePipelineState> k, uint32_t turno) {
    [lote_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    lote_tope = 1;
    lote_pipe = NULL;
    [lote_enc setComputePipelineState:k];
    [lote_enc setBuffer:tanda.marca offset:0 atIndex:0];
    [lote_enc setBytes:&turno length:4 atIndex:1];
    [lote_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

// Repasa los `n` bytes que empiezan en `off` de `b`.
static void tanda_asoma(id<MTLBuffer> b, size_t off, uint64_t n) {
    if (!n) return;
    [lote_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    lote_tope = 1;
    lote_pipe = NULL;
    [lote_enc setComputePipelineState:tanda.asoma];
    [lote_enc setBuffer:b offset:off atIndex:0];
    [lote_enc dispatchThreads:MTLSizeMake(n / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n / 4, 256u), 1, 1)];
}

// El búfer de Metal de [p, p+n) para el lote en curso, con un command buffer abierto. NULL si no se puede.
static void *tanda_envuelve(uint8_t *p, uint64_t n, size_t *off, int *suelto) {
    if (!n || n > mmax || ((uintptr_t)p | n) % 4) return NULL;
    int solapa = 0;
    void *b = lote_wrap_at(p, n, off, suelto, &solapa, 1, resident_upto(p));
    if (b && (solapa || lote_nonres_dirty)) { // Lo mismo que en metal_encode: sin identidad estable, todo en serie.
        metal_corta();
        for (id<MTLCommandBuffer> cb in lote_enviados) [cb waitUntilCompleted];
    }
    if (!b || tanda_abre()) {
        if (b && *suelto) CFRelease(b);
        return NULL;
    }
    lote_nonres_dirty = solapa;
    return b;
}

// La GPU avisa cuando p[de, de+n), lo que pone este equipo, está en memoria. p[lo, hi) es el búfer entero.
int osir_rt_tanda_sale(uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n, int primera, uint32_t *turno) {
    if (env_value(ENV_REPLAY)) return -1; // No repetir señales de red o de disco.
    OBS(if (osir_obs_gpu_mira()) return -1;) // Al medir por kernel, cada command buffer lleva uno: se espera a la GPU.
    int mal = -1;
    pthread_mutex_lock(&devices);
    @autoreleasepool {
        if (tanda_lista() || tanda_abre()) goto fin;
        size_t off = 0;
        int suelto = 0;
        void *b = NULL;
        if (tanda.lista == 1 && !primera && hi - lo < TANDA_LARGA) b = tanda_envuelve(p + lo, hi - lo, &off, &suelto);
        if (tanda_abre()) goto fin;
        if (++tanda.turno == 0) ++tanda.turno;
        const uint32_t v = tanda.turno;
        if (b) {
            // El búfer entero, no solo lo propio: si algún kernel ha escrito en lo de los demás, esas líneas siguen en la
            // caché de la GPU y taparían lo que va a llegar.
            tanda_asoma((__bridge id<MTLBuffer>)b, off, hi - lo);
            tanda_uno(tanda.avisa, v);
            if (suelto) CFRelease(b);
        }
        tanda.de[v % TANDA_TURNOS] = lote_cb;
        tanda.evento[v % TANDA_TURNOS] = !b;
        if (!b) {
            [lote_enc endEncoding];
            [lote_cb encodeSignalEvent:tanda.llega value:v];
            lote_enc = lote_codificador(lote_cb);
        }
        metal_corta(); // Cuanto antes llegue, antes salen los datos.
        *turno = v;
        lote_pendiente = 1;
        mal = 0;
    }
fin:
    pthread_mutex_unlock(&devices);
    return mal;
}

// La GPU no pasa de aquí hasta que se conteste el turno, y desde aquí ve lo que han puesto los demás.
int osir_rt_tanda_entra(uint32_t turno, uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n) {
    int mal = -1;
    pthread_mutex_lock(&devices);
    @autoreleasepool {
        if (tanda.evento[turno % TANDA_TURNOS]) {
            metal_corta();
            lote_cb = [mqueue commandBuffer];
            if (!lote_cb) goto fin;
            [lote_cb encodeWaitForEvent:tanda.sigue value:turno];
            if (tanda_abre()) goto fin;
        } else {
            size_t off = 0;
            int suelto = 0;
            void *b = tanda_envuelve(p + lo, hi - lo, &off, &suelto);
            if (!b) {
                metal_corta(); // Lo siguiente se enviará con los datos ya puestos, y entonces la GPU los ve.
                goto fin;
            }
            tanda_uno(tanda.espera, turno);
            tanda_asoma((__bridge id<MTLBuffer>)b, off, de - lo);
            tanda_asoma((__bridge id<MTLBuffer>)b, off + (de + n - lo), hi - (de + n));
            if (suelto) CFRelease(b);
        }
        lote_pendiente = 1;
        mal = 0;
    }
fin:
    pthread_mutex_unlock(&devices);
    return mal;
}

// En el hilo que se reúne: espera a que la GPU llegue al turno. -1 si no va a llegar.
int osir_rt_tanda_espera(uint32_t turno) {
    const unsigned i = turno % TANDA_TURNOS;
    volatile uint32_t *marca = tanda.evento[i] ? NULL : tanda.marca.contents;
    const uint64_t desde = now_ns();
    for (;;) {
        // Primero el estado: si acaba entre medias, el aviso ya está.
        const MTLCommandBufferStatus como = now_ns() - desde > 1000000 ? tanda.de[i].status : MTLCommandBufferStatusCommitted;
        if (marca ? (int32_t)(__atomic_load_n(marca, __ATOMIC_ACQUIRE) - turno) >= 0 : tanda.llega.signaledValue >= turno) return 0;
        if (como == MTLCommandBufferStatusCompleted || como == MTLCommandBufferStatusError) return -1;
        // Las reuniones de una pasada van seguidas: se insiste un rato antes de dormir.
        if (now_ns() - desde > 5000000) usleep(20);
    }
}

// Lo recibido está en su sitio (o ha fallado, y entonces lo dice el final del lote): la GPU sigue.
void osir_rt_tanda_responde(uint32_t turno) {
    @autoreleasepool {
        if (tanda.evento[turno % TANDA_TURNOS]) tanda.sigue.signaledValue = turno;
        else __atomic_store_n((uint32_t *)tanda.marca.contents + 32, turno, __ATOMIC_SEQ_CST);
    }
}

// Con la GPU parada: si algún kernel se cansó de esperar desde la última vez que se preguntó.
int osir_rt_tanda_tarde(void) {
    uint32_t *m = tanda.lista == 1 ? tanda.marca.contents : NULL;
    if (!m || !m[48]) return 0;
    m[48] = 0;
    return 1;
}

// Lo que la GPU tiene encolado ahora, para quien vaya a escribir en un búfer que quizá lea. NULL si no hay nada.
void *osir_rt_tanda_marca(void) {
    void *m = NULL;
    pthread_mutex_lock(&devices);
    metal_corta();
    if (lote_enviados.count && lote_enviados.lastObject.status != MTLCommandBufferStatusCompleted) m = (__bridge_retained void *)[lote_enviados copy];
    pthread_mutex_unlock(&devices);
    return m;
}

void osir_rt_tanda_alcanza(void *m) {
    @autoreleasepool {
        NSArray<id<MTLCommandBuffer>> *v = (__bridge_transfer NSArray *)m;
        for (id<MTLCommandBuffer> cb in v) [cb waitUntilCompleted];
    }
}
#endif
