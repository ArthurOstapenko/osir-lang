// Un modelo en el Neural Engine, con sus pesos dentro y partido en bloques (docs/50). Solo entra en el programa que declare estas funciones (lib/llm/servidor_neural.osir).
// El programa escribe los paquetes (lib/llm/coreml.osir); aquí se preparan para este equipo, se cargan y se llaman. Las matrices van por filas en f16 y en memoria que comparten
// el programa y la NPU. Las funciones devuelven 0, o -1 si no se puede; por qué, por la salida de errores.
#ifndef __APPLE__
#include <stdint.h>
#include <stdio.h>
int32_t osir_rt_npu_en(const uint8_t *r, int64_t n, uint64_t filas) { (void)r; (void)n; (void)filas; return 0; }
int32_t osir_rt_npu_filas(void) { return 0; }
int32_t osir_rt_npu_estan(uint64_t clave, uint64_t n) { (void)clave; (void)n; return -1; }
int32_t osir_rt_npu_valen(uint64_t clave, uint64_t n) { (void)clave; (void)n; return -1; }
int32_t osir_rt_npu_vacia(uint64_t bytes) { (void)bytes; fprintf(stderr, "[osir-llm] el Neural Engine es de los Mac\n"); return -1; }
int32_t osir_rt_npu_crea(uint64_t k, uint64_t cual) { (void)k; (void)cual; return -1; }
int32_t osir_rt_npu_prepara(uint64_t k) { (void)k; return -1; }
int32_t osir_rt_npu_carga(uint64_t n) { (void)n; return -1; }
int32_t osir_rt_npu_hay(void) { return 0; }
int32_t osir_rt_npu_deja(void) { return 0; }
int32_t osir_rt_npu_hueco(const float *x, int64_t n) { (void)x; (void)n; return 0; }
int32_t osir_rt_npu_mesa(void *x, int64_t n, uint64_t t) { (void)x; (void)n; (void)t; return -1; }
int32_t osir_rt_npu_pasa(uint64_t k, void *h0, int64_t n0, void *h1, int64_t n1, void *o, int64_t no, void *rd, int64_t nd, void *ra, int64_t na, uint64_t par, uint64_t sigue) {
    (void)k; (void)h0; (void)n0; (void)h1; (void)n1; (void)o; (void)no; (void)rd; (void)nd; (void)ra; (void)na; (void)par; (void)sigue;
    return -1;
}
int32_t osir_rt_npu_lanza(uint64_t k, void *h0, int64_t n0, void *h1, int64_t n1, void *o, int64_t no, void *rd, int64_t nd, void *ra, int64_t na, uint64_t par, uint64_t sigue) {
    (void)k; (void)h0; (void)n0; (void)h1; (void)n1; (void)o; (void)no; (void)rd; (void)nd; (void)ra; (void)na; (void)par; (void)sigue;
    return -1;
}
int32_t osir_rt_npu_espera(void) { return 0; }
#else
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <mach/mach.h>
#import <mach/mach_vm.h>

enum { NPU_MESAS = 16, NPU_PASOS = 32 };
static NSURL *npu_base;
static uint64_t npu_pide;
static NSArray<MLModel *> *npu_modelos;
static struct { _Float16 *x; __strong MLMultiArray *m; } npu_mesas[NPU_MESAS];
static struct {
    const _Float16 *pa, *pb, *pc, *pd;
    __strong MLDictionaryFeatureProvider *f;
    __strong MLPredictionOptions *op;
} npu_pasos[NPU_PASOS];
static int npu_npasos;
static dispatch_queue_t npu_cola;
static dispatch_semaphore_t npu_sem;
static int npu_vuelo;
static int32_t npu_res;

static int32_t npu_mal(NSError *e) {
    fprintf(stderr, "[osir-llm] Neural Engine: %s\n", e ? e.localizedDescription.UTF8String : "no se puede");
    return -1;
}

static NSURL *npu_bloque(uint64_t k, NSString *que) {
    return [npu_base URLByAppendingPathComponent:[NSString stringWithFormat:@"b%llu.%@", k, que]];
}

// Dónde van los bloques del modelo `r`: en su carpeta `neural` o, si es un fichero, en FICHERO.neural. `filas`: cuántas iban en una vuelta antes de poner más, o 0 si las ha dicho quien lo lanza.
int32_t osir_rt_npu_en(const uint8_t *r, int64_t n, uint64_t filas) {
    npu_pide = filas;
    @autoreleasepool {
        NSString *s = [[NSString alloc] initWithBytes:r length:(NSUInteger)n encoding:NSUTF8StringEncoding];
        BOOL es = NO;
        if (!s || ![NSFileManager.defaultManager fileExistsAtPath:s isDirectory:&es]) return -1;
        npu_base = [NSURL fileURLWithPath:es ? [s stringByAppendingPathComponent:@"neural"] : [s stringByAppendingString:@".neural"]];
        return 0;
    }
}

// Las que dijo `osir_rt_npu_en`.
int32_t osir_rt_npu_filas(void) { return (int32_t)npu_pide; }

// ¿Están ya los `n` bloques de los pesos con esa clave?
int32_t osir_rt_npu_estan(uint64_t clave, uint64_t n) {
    @autoreleasepool {
        if (!npu_base) return -1;
        NSData *d = [NSData dataWithContentsOfURL:[npu_base URLByAppendingPathComponent:@"clave"]];
        return d.length == 16 && !memcmp(d.bytes, (uint64_t[]){clave, n}, 16) ? 0 : -1;
    }
}

// Se han escrito y preparado los `n`: a partir de ahora valen.
int32_t osir_rt_npu_valen(uint64_t clave, uint64_t n) {
    @autoreleasepool {
        NSError *e = nil;
        NSData *d = [NSData dataWithBytes:(uint64_t[]){clave, n} length:16];
        return [d writeToURL:[npu_base URLByAppendingPathComponent:@"clave"] options:NSDataWritingAtomic error:&e] ? 0 : npu_mal(e);
    }
}

// Sitio para bloques nuevos, que ocuparán `bytes`: quita los de antes. Lo demás que haya en la carpeta no se toca.
int32_t osir_rt_npu_vacia(uint64_t bytes) {
    @autoreleasepool {
        NSFileManager *f = NSFileManager.defaultManager;
        NSError *e = nil;
        if (!npu_base || ![f createDirectoryAtURL:npu_base withIntermediateDirectories:YES attributes:nil error:&e]) return npu_mal(e);
        [f removeItemAtURL:[npu_base URLByAppendingPathComponent:@"clave"] error:nil];
        for (uint64_t k = 0; k < 1024; k++)
            for (NSString *q in @[@"mlpackage", @"mlmodelc"]) [f removeItemAtURL:npu_bloque(k, q) error:nil];
        uint64_t libres = [[f attributesOfFileSystemForPath:npu_base.path error:nil][NSFileSystemFreeSize] unsignedLongLongValue];
        if (libres > bytes + (1ull << 30)) return 0;
        fprintf(stderr, "[osir-llm] Neural Engine: sus pesos ocupan %llu MB y solo quedan %llu en el disco\n", bytes >> 20, libres >> 20);
        return -1;
    }
}

// Un fichero del paquete del bloque `k`, para escribirlo: 0 el modelo y 1 los pesos. Da su descriptor.
int32_t osir_rt_npu_crea(uint64_t k, uint64_t cual) {
    @autoreleasepool {
        NSFileManager *f = NSFileManager.defaultManager;
        NSURL *p = npu_bloque(k, @"mlpackage"), *d = [p URLByAppendingPathComponent:@"Data/com.apple.CoreML"];
        if (![f createDirectoryAtURL:[d URLByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil]) return -1;
        static NSString *const que = @"{\"fileFormatVersion\":\"1.0.0\",\"itemInfoEntries\":{"
            "\"6F5A0D3C-0C4E-4B39-9B1D-3E1C5A7B0001\":{\"author\":\"com.apple.CoreML\",\"description\":\"Model\",\"name\":\"model.mlmodel\",\"path\":\"com.apple.CoreML/model.mlmodel\"},"
            "\"6F5A0D3C-0C4E-4B39-9B1D-3E1C5A7B0002\":{\"author\":\"com.apple.CoreML\",\"description\":\"Weights\",\"name\":\"weights\",\"path\":\"com.apple.CoreML/weights\"}},"
            "\"rootModelIdentifier\":\"6F5A0D3C-0C4E-4B39-9B1D-3E1C5A7B0001\"}";
        if (![que writeToURL:[p URLByAppendingPathComponent:@"Manifest.json"] atomically:NO encoding:NSUTF8StringEncoding error:nil]) return -1;
        return open([d URLByAppendingPathComponent:cual ? @"weights/weight.bin" : @"model.mlmodel"].fileSystemRepresentation, O_RDWR | O_CREAT | O_TRUNC, 0644);
    }
}

// Prepara el paquete del bloque `k` para este sistema y lo quita.
int32_t osir_rt_npu_prepara(uint64_t k) {
    @autoreleasepool {
        NSError *e = nil;
        NSURL *p = npu_bloque(k, @"mlpackage");
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSURL *u = [MLModel compileModelAtURL:p error:&e];
        #pragma clang diagnostic pop
        [NSFileManager.defaultManager removeItemAtURL:p error:nil];
        return u && [NSFileManager.defaultManager moveItemAtURL:u toURL:npu_bloque(k, @"mlmodelc") error:&e] ? 0 : npu_mal(e);
    }
}

// Espera al bloque lanzado con `osir_rt_npu_lanza`. Si no había ninguno, 0.
int32_t osir_rt_npu_espera(void) {
    if (!npu_vuelo) return 0;
    dispatch_semaphore_wait(npu_sem, DISPATCH_TIME_FOREVER);
    npu_vuelo = 0;
    return npu_res;
}

// Carga los `n` bloques. La primera vez, el sistema los traduce para la NPU y tarda; después los tiene guardados.
int32_t osir_rt_npu_carga(uint64_t n) {
    osir_rt_npu_espera();
    @autoreleasepool {
        __strong MLModel **m = (__strong MLModel **)calloc(n, sizeof *m);
        __block NSError *mal = nil;
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            @autoreleasepool {
                NSError *e = nil;
                MLModelConfiguration *c = [MLModelConfiguration new];
                c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                m[k] = [MLModel modelWithContentsOfURL:npu_bloque(k, @"mlmodelc") configuration:c error:&e];
                if (!m[k]) @synchronized (npu_base) { mal = e; }
            }
        });
        if (!mal) npu_modelos = [NSArray arrayWithObjects:m count:n];
        for (uint64_t k = 0; k < n; k++) m[k] = nil;
        free(m);
        return mal ? npu_mal(mal) : 0;
    }
}

// Cuántos bloques hay cargados.
int32_t osir_rt_npu_hay(void) { return (int32_t)npu_modelos.count; }

// Ha fallado: no se usa más.
int32_t osir_rt_npu_deja(void) {
    osir_rt_npu_espera();
    npu_modelos = nil;
    for (int i = 0; i < npu_npasos; i++) {
        npu_pasos[i].pa = npu_pasos[i].pb = npu_pasos[i].pc = npu_pasos[i].pd = NULL;
        npu_pasos[i].f = nil;
        npu_pasos[i].op = nil;
    }
    npu_npasos = 0;
    return 0;
}

// Cuántos números hay de `x` al principio de la página siguiente; 0 si ya empieza en una.
int32_t osir_rt_npu_hueco(const float *x, int64_t n) {
    (void)n;
    return (int32_t)((-(uintptr_t)x & (uintptr_t)(getpagesize() - 1)) / sizeof *x);
}

// Hace de `x` una matriz de `t` filas que la NPU lee y escribe donde está: su memoria pasa a ser la de una superficie. Empieza en una página y acaba al final de otra. Lo que
// tuviera se pierde. Si ya lo es, no hace nada.
int32_t osir_rt_npu_mesa(_Float16 *x, int64_t n, uint64_t t) {
    int i = 0;
    while (i < NPU_MESAS && npu_mesas[i].m && npu_mesas[i].x != x) i++;
    if (i == NPU_MESAS) return -1;
    if (npu_mesas[i].m) return 0;
    @autoreleasepool {
        size_t bytes = (size_t)n * 2, pag = (size_t)getpagesize(), col = t ? (size_t)n / t : 0;
        CVPixelBufferRef p = NULL;
        if (!n || (uintptr_t)x % pag || bytes % pag || col * t != (size_t)n) return npu_mal(nil);
        if (CVPixelBufferCreate(NULL, col, t, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}}, &p)) return npu_mal(nil);
        CVPixelBufferLockBaseAddress(p, 0);
        mach_vm_address_t donde = (mach_vm_address_t)x, de = (mach_vm_address_t)CVPixelBufferGetBaseAddress(p);
        vm_prot_t ya, max;
        int mal = CVPixelBufferGetBytesPerRow(p) != col * 2 || de % pag || CVPixelBufferGetDataSize(p) < bytes
            || mach_vm_remap(mach_task_self(), &donde, bytes, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), de, 0, &ya, &max, VM_INHERIT_NONE)
            || donde != (mach_vm_address_t)x;
        CVPixelBufferUnlockBaseAddress(p, 0);
        if (!mal) npu_mesas[i].m = [[MLMultiArray alloc] initWithPixelBuffer:p shape:@[@1, @(t), @1, @(col)]];
        npu_mesas[i].x = x;
        CVPixelBufferRelease(p);
        return npu_mesas[i].m ? 0 : npu_mal(nil);
    }
}

static MLMultiArray *npu_mesa(const _Float16 *x) {
    for (int i = 0; i < NPU_MESAS; i++) if (npu_mesas[i].x == x) return npu_mesas[i].m;
    return nil;
}

static int32_t npu_prepara_paso(uint64_t k, const _Float16 *h0, const _Float16 *h1, const _Float16 *o, const _Float16 *rd, const _Float16 *ra, uint64_t par, uint64_t sigue,
                                MLModel * __strong *out_mod, MLDictionaryFeatureProvider * __strong *out_f, MLPredictionOptions * __strong *out_op) {
    if (k >= npu_modelos.count) return -1;
    const _Float16 *pa = par ? h1 : h0;
    const _Float16 *pb = k ? o : NULL;
    const _Float16 *pc = k ? (par ? h0 : h1) : NULL;
    const _Float16 *pd = sigue ? (sigue == 1 ? rd : ra) : NULL;
    for (int i = 0; i < npu_npasos; i++) {
        if (npu_pasos[i].pa == pa && npu_pasos[i].pb == pb && npu_pasos[i].pc == pc && npu_pasos[i].pd == pd) {
            *out_mod = npu_modelos[k];
            *out_f = npu_pasos[i].f;
            *out_op = npu_pasos[i].op;
            return 0;
        }
    }
    MLMultiArray *ma = npu_mesa(pa);
    MLMultiArray *mb = pb ? npu_mesa(pb) : nil;
    MLMultiArray *mc = pc ? npu_mesa(pc) : nil;
    MLMultiArray *md = pd ? npu_mesa(pd) : nil;
    if (!ma || (pb && !mb) || (pc && !mc) || (pd && !md)) return npu_mal(nil);
    NSError *e = nil;
    NSMutableDictionary *entra = [NSMutableDictionary dictionaryWithCapacity:2];
    NSMutableDictionary *sale = [NSMutableDictionary dictionaryWithCapacity:2];
    entra[@"vAA"] = ma;
    if (mb) entra[@"vAB"] = mb;
    if (mc) sale[@"vAC"] = mc;
    if (md) sale[@"vAD"] = md;
    MLPredictionOptions *op = [MLPredictionOptions new];
    op.outputBackings = sale;
    MLDictionaryFeatureProvider *f = [[MLDictionaryFeatureProvider alloc] initWithDictionary:entra error:&e];
    if (!f) return npu_mal(e);
    if (npu_npasos < NPU_PASOS) {
        npu_pasos[npu_npasos].pa = pa;
        npu_pasos[npu_npasos].pb = pb;
        npu_pasos[npu_npasos].pc = pc;
        npu_pasos[npu_npasos].pd = pd;
        npu_pasos[npu_npasos].f = f;
        npu_pasos[npu_npasos].op = op;
        npu_npasos++;
    }
    *out_mod = npu_modelos[k];
    *out_f = f;
    *out_op = op;
    return 0;
}

// Pasa el bloque `k`. El 0 lee el residual de `h0`; los demás, el de `h0` si `par` es 0 o el de `h1` si es 1, y `o`, y dejan el nuevo en la otra. `sigue`: lo que da la matriz de
// entrada de la capa siguiente va a `rd` si es 1, a `ra` si es 2 y no lo hay si es 0.
int32_t osir_rt_npu_pasa(uint64_t k, _Float16 *h0, int64_t n0, _Float16 *h1, int64_t n1, _Float16 *o, int64_t no, _Float16 *rd, int64_t nd, _Float16 *ra, int64_t na, uint64_t par, uint64_t sigue) {
    (void)n0; (void)n1; (void)no; (void)nd; (void)na;
    if (npu_vuelo && osir_rt_npu_espera() != 0) return -1;
    @autoreleasepool {
        MLModel *mod = nil;
        MLDictionaryFeatureProvider *f = nil;
        MLPredictionOptions *op = nil;
        if (npu_prepara_paso(k, h0, h1, o, rd, ra, par, sigue, &mod, &f, &op) != 0) return -1;
        NSError *e = nil;
        return [mod predictionFromFeatures:f options:op error:&e] ? 0 : npu_mal(e);
    }
}

// Como `osir_rt_npu_pasa`, pero en otra cola para que la CPU haga a la vez la capa del otro trozo; se recoge con `osir_rt_npu_espera`.
int32_t osir_rt_npu_lanza(uint64_t k, _Float16 *h0, int64_t n0, _Float16 *h1, int64_t n1, _Float16 *o, int64_t no, _Float16 *rd, int64_t nd, _Float16 *ra, int64_t na, uint64_t par, uint64_t sigue) {
    (void)n0; (void)n1; (void)no; (void)nd; (void)na;
    if (npu_vuelo && osir_rt_npu_espera() != 0) return -1;
    static dispatch_once_t una;
    dispatch_once(&una, ^{
        dispatch_queue_attr_t at = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
        npu_cola = dispatch_queue_create("osir.npu", at);
        npu_sem = dispatch_semaphore_create(0);
    });
    @autoreleasepool {
        MLModel *mod = nil;
        MLDictionaryFeatureProvider *f = nil;
        MLPredictionOptions *op = nil;
        if (npu_prepara_paso(k, h0, h1, o, rd, ra, par, sigue, &mod, &f, &op) != 0) return -1;
        npu_vuelo = 1;
        npu_res = -1;
        dispatch_async(npu_cola, ^{
            @autoreleasepool {
                NSError *e = nil;
                npu_res = [mod predictionFromFeatures:f options:op error:&e] ? 0 : npu_mal(e);
            }
            dispatch_semaphore_signal(npu_sem);
        });
        return 0;
    }
}
#endif
