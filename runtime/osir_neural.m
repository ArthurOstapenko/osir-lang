// Modelo sin pesos. Core ML decide la colocación final de cada predicción.
#import <CoreML/CoreML.h>
#include <math.h>

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140400
API_AVAILABLE(macos(14.4))
static MLModel *load_neural(const unsigned char *bytes, size_t length) {
    NSFileManager *fm = NSFileManager.defaultManager;
    NSURL *source = [fm.temporaryDirectory URLByAppendingPathComponent:
        [NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"mlmodel"]];
    NSData *data = [NSData dataWithBytes:bytes length:length];
    if (![data writeToURL:source options:NSDataWritingWithoutOverwriting error:NULL]) return nil;
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block MLModel *loaded = nil;
    [MLModel compileModelAtURL:source completionHandler:^(NSURL *url, NSError *error) {
        [fm removeItemAtURL:source error:NULL];
        if (!url) {
            if (getenv("OSIR_TRACE_DEVICES")) NSLog(@"OSIR Core ML %@",error);
            dispatch_semaphore_signal(ready);
            return;
        }
        [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan *plan, NSError *err) {
            NSArray *layers = plan.modelStructure.neuralNetwork.layers;
            BOOL neural = layers.count > 0;
            for (MLModelStructureNeuralNetworkLayer *layer in layers) {
                id device = [plan computeDeviceUsageForNeuralNetworkLayer:layer].preferredComputeDevice;
                if (![device isKindOfClass:MLNeuralEngineComputeDevice.class]) neural = NO;
            }
            if (!neural && getenv("OSIR_TRACE_DEVICES")) NSLog(@"OSIR Core ML prefers another device (%lu layers, %@)", (unsigned long)layers.count,err);
            if (neural) loaded = [MLModel modelWithContentsOfURL:url configuration:config error:NULL];
            if (loaded) atexit_b(^{ [fm removeItemAtURL:url error:NULL]; });
            else [fm removeItemAtURL:url error:NULL];
            dispatch_semaphore_signal(ready);
        }];
    }];
    dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);
    return loaded;
}

enum { ROWS = 2048, COLS = 128 };

API_AVAILABLE(macos(14.4))
static MLMultiArray *input_array(int rows) {
    return [[MLMultiArray alloc] initWithShape:@[@1,@1,@(rows),@(COLS)]
                                     dataType:MLMultiArrayDataTypeFloat32 error:NULL];
}

API_AVAILABLE(macos(14.4))
static int neural_tiles(MLModel *model, const float *q, const float *db, float *out, uint64_t m, uint64_t d) {
    MLMultiArray *query = input_array(1), *matrix = input_array(ROWS);
    if (!query || !matrix || matrix.strides[2].integerValue != COLS ||
        query.strides[3].integerValue != 1 || matrix.strides[3].integerValue != 1) return -1;
    MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"db":matrix, @"q":query} error:NULL];
    if (!in) return -1;
    for (uint64_t col = 0; col < d; col += COLS) {
        size_t width = MIN(d - col, COLS);
        float *x = query.dataPointer;
        memcpy(x, q + col, width * sizeof(float));
        memset(x + width, 0, (COLS - width) * sizeof(float));
        for (uint64_t row = 0; row < m; row += ROWS) @autoreleasepool {
            size_t count = MIN(m - row, ROWS);
            float *a = matrix.dataPointer;
            if (count != ROWS || width != COLS) memset(a, 0, ROWS * COLS * sizeof(float));
            for (size_t i = 0; i < count; ++i)
                memcpy(a + i*COLS, db + (row+i)*d + col, width * sizeof(float));
            id<MLFeatureProvider> pred = [model predictionFromFeatures:in error:NULL];
            MLMultiArray *res = [pred featureValueForName:@"scores"].multiArrayValue;
            if (res.count != ROWS || res.dataType != MLMultiArrayDataTypeFloat32) return -1;
            const float *y = res.dataPointer;
            size_t stride = res.strides[2].unsignedIntegerValue;
            for (size_t i = 0; i < count; ++i) {
                float sum = y[i*stride] + (col ? out[row+i] : 0);
                if (!isfinite(sum)) return -1;
                out[row+i] = sum;
            }
        }
    }
    return 0;
}
#endif

static int neural_dot(const float *q, const float *db, float *out, uint64_t m, uint64_t d) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140400
    if (@available(macOS 14.4, *)) {
        @autoreleasepool {
            static MLModel *model;
            if (!model) model = load_neural(model_bytes,sizeof(model_bytes));
            if (model) return neural_tiles(model, q, db, out, m, d);
        }
    }
#endif
    return -1;
}

// Las entradas bN corresponden a los mismos descriptores que el kernel Metal.
// Solo se emiten grafos de operaciones por elemento, sin efectos ni índices libres.
static int neural_loop(job *j) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140400
    if (@available(macOS 14.4, *)) {
        @autoreleasepool {
            static NSMutableDictionary *cache;
            if (!cache) cache = [NSMutableDictionary dictionary];
            task *t = j->t;
            if (t->bytes == 3)
                return neural_dot(t->q,t->db+j->start*t->dim,t->out+j->start,j->rows,t->dim);
            NSValue *key = [NSValue valueWithPointer:t->model];
            if (cache[key] == NSNull.null) return -1;
            MLModel *model = cache[key];
            if (!model) {
                model = load_neural(t->model,t->bytes);
                if (!model) {
                    cache[key] = NSNull.null;
                    return -1;
                }
                cache[key] = model;
            }
            enum { TILE = 256*256 };
            NSMutableDictionary *features = [NSMutableDictionary dictionary];
            MLMultiArray *inputs[30] = {nil};
            float *out = NULL;
            for (uint64_t i=0; i<t->count; ++i) {
                buffer a = t->args[i];
                if (a.kind == OUTPUT) out = (float *)a.ptr + j->start;
                NSString *name = [NSString stringWithFormat:@"b%llu",(unsigned long long)i];
                if (!model.modelDescription.inputDescriptionsByName[name]) continue;
                if (a.kind != VALUE && a.len < j->start+j->rows) return -1;
                MLMultiArray *x = [[MLMultiArray alloc] initWithShape:@[@1,@1,@256,@256]
                    dataType:MLMultiArrayDataTypeFloat32 error:NULL];
                if (!x || x.strides[2].integerValue != 256 || x.strides[3].integerValue != 1) return -1;
                inputs[i] = x;
                features[name] = x;
                if (a.kind == VALUE) {
                    float *buf = x.dataPointer;
                    for (size_t k=0;k<TILE;++k) buf[k] = *(float *)a.ptr;
                }
            }
            MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:NULL];
            if (!in || !out) return -1;
            for (uint64_t pos=0;pos<j->rows;pos+=TILE) @autoreleasepool {
                size_t n = MIN(TILE,j->rows-pos);
                for (uint64_t i=0;i<t->count;++i) {
                    buffer a = t->args[i];
                    if (!inputs[i] || a.kind==VALUE) continue;
                    float *buf = inputs[i].dataPointer;
                    memcpy(buf,(float *)a.ptr+j->start+pos,n*sizeof(float));
                    memset(buf+n,0,(TILE-n)*sizeof(float));
                }
                NSError *error = nil;
                id<MLFeatureProvider> pred = [model predictionFromFeatures:in error:&error];
                if (!pred && getenv("OSIR_TRACE_DEVICES")) NSLog(@"OSIR Core ML %@",error);
                MLMultiArray *y = [pred featureValueForName:@"scores"].multiArrayValue;
                if (y.count!=TILE || y.dataType!=MLMultiArrayDataTypeFloat32 ||
                    y.strides[2].integerValue!=256 || y.strides[3].integerValue!=1) return -1;
                const float *values = y.dataPointer;
                for (size_t k=0;k<n;++k) if (!isfinite(values[k])) return -1;
                memcpy(out+pos,values,n*sizeof(float));
            }
            if (t->merge) t->merge(out,j->rows,&j->partial);
            return 0;
        }
    }
#endif
    return -1;
}
