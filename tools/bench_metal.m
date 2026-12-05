/* Model-free synthetic Metal benchmark for Ministral 3 3B dimensions.
 * Exercises production weight-loading, decode, and prefill paths on synthetic
 * 3.83 GB compact buffers so unified-memory bandwidth is genuinely measured. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_internal.h"
#include "metal_mps.h"
#include "metal_weights.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void bench_pipelines(id<MTLDevice> device)
{
    LuneletteMetalOwner *owner = [LuneletteMetalOwner new];
    owner->device = device;
    char error[256];
    double t0 = now_ms();
    int rc = lunelette_metal_create_pipelines(owner, error, sizeof error);
    double t1 = now_ms();
    if (rc != 0) {
        fprintf(stderr, "pipeline create failed: %s\n", error);
        exit(1);
    }
    printf("[startup] shader compile + pipeline creation: %.2f ms\n", t1 - t0);
}

static void bench_loading(void)
{
    const char *path = "/tmp/lunelette_bench_load.safetensors";
    const size_t fp8_elems = 64 * 1024 * 1024;
    const size_t bf16_elems = 16 * 1024 * 1024;
    char header[512];
    int hlen = snprintf(header, sizeof header,
        "{\"embed\":{\"dtype\":\"BF16\",\"shape\":[%zu],\"data_offsets\":[0,%zu]},"
        "\"proj\":{\"dtype\":\"F8_E4M3\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}}",
        bf16_elems, bf16_elems * 2, fp8_elems, bf16_elems * 2, bf16_elems * 2 + fp8_elems);
    FILE *file = fopen(path, "wb");
    if (!file) {
        perror("fopen");
        exit(1);
    }
    uint64_t hl = (uint64_t)hlen;
    if (fwrite(&hl, 1, 8, file) != 8 || fwrite(header, 1, (size_t)hlen, file) != (size_t)hlen) {
        fprintf(stderr, "write header failed\n");
        fclose(file);
        remove(path);
        exit(1);
    }
    unsigned char *buf = malloc(fp8_elems);
    if (!buf) {
        fclose(file);
        remove(path);
        exit(1);
    }
    for (size_t i = 0; i < bf16_elems; i++) {
        buf[2 * i] = 0x80;
        buf[2 * i + 1] = 0x3f;
    }
    if (fwrite(buf, 1, bf16_elems * 2, file) != bf16_elems * 2) {
        fprintf(stderr, "write bf16 failed\n");
        free(buf);
        fclose(file);
        remove(path);
        exit(1);
    }
    memset(buf, 0x38, fp8_elems);
    if (fwrite(buf, 1, fp8_elems, file) != fp8_elems) {
        fprintf(stderr, "write fp8 failed\n");
        free(buf);
        fclose(file);
        remove(path);
        exit(1);
    }
    fclose(file);

    st_file sf;
    char error[256];
    if (st_open(&sf, path, error, sizeof error) != 0) {
        fprintf(stderr, "st_open failed: %s\n", error);
        free(buf);
        remove(path);
        exit(1);
    }
    lunelette_metal_weights weights;
    memset(&weights, 0, sizeof weights);
    weights.file = sf;
    weights.weights[0].tensor = st_find(&weights.file, "embed");
    weights.weights[0].elements = bf16_elems;
    weights.weights[0].scale = 1.0f;
    weights.weights[3].tensor = st_find(&weights.file, "proj");
    weights.weights[3].elements = fp8_elems;
    weights.weights[3].scale = 1.0f;

    unsigned char *dst = malloc(fp8_elems);
    if (!dst) {
        free(buf);
        st_close(&weights.file);
        remove(path);
        exit(1);
    }
    /* Warm OS page cache. */
    if (lunelette_metal_weights_load_bf16_raw(&weights, dst, bf16_elems, error, sizeof error) ||
        lunelette_metal_weights_load_raw(&weights, 3, dst, fp8_elems, error, sizeof error)) {
        fprintf(stderr, "warmup load failed: %s\n", error);
        exit(1);
    }

    double t0 = now_ms();
    int rc1 = lunelette_metal_weights_load_bf16_raw(&weights, dst, bf16_elems, error, sizeof error);
    double t1 = now_ms();
    int rc2 = lunelette_metal_weights_load_raw(&weights, 3, dst, fp8_elems, error, sizeof error);
    double t2 = now_ms();
    if (rc1 || rc2) {
        fprintf(stderr, "load failed: %s\n", error);
        exit(1);
    }
    double bf16_gbps = ((double)(bf16_elems * 2) / 1e9) / ((t1 - t0) / 1e3);
    double fp8_gbps = ((double)fp8_elems / 1e9) / ((t2 - t1) / 1e3);
    printf("[load 1-thread] BF16 raw (32 MiB): %.2f ms (%.2f GB/s)\n", t1 - t0, bf16_gbps);
    printf("[load 1-thread] FP8 raw  (64 MiB): %.2f ms (%.2f GB/s)\n", t2 - t1, fp8_gbps);

    free(dst);
    free(buf);
    st_close(&weights.file);
    remove(path);
}

static LuneletteMetalOwner *create_synthetic_model(id<MTLDevice> device,
    lunelette_metal_strategy strategy, lunelette_metal_prefill_mode prefill_mode)
{
    LuneletteMetalOwner *owner = [LuneletteMetalOwner new];
    owner->device = device;
    owner->limits = (lunelette_metal_limits){256, 256};
    owner->prefill_mode = prefill_mode;
    owner->memory.strategy = strategy;
    char error[256];
    if (lunelette_metal_create_pipelines(owner, error, sizeof error) != 0 ||
        lunelette_metal_allocate_buffers(owner, error, sizeof error) != 0) {
        fprintf(stderr, "setup failed: %s\n", error);
        exit(1);
    }
    owner->conversion_stage = [device newBufferWithLength:9216 * 3072 * sizeof(float)
        options:MTLResourceStorageModeShared];
    size_t embed_bytes = (size_t)LUNELETTE_MODEL_VOCAB * LUNELETTE_MODEL_HIDDEN * 2;
    owner->weights[0] = [device newBufferWithLength:embed_bytes
        options:MTLResourceStorageModeShared];
    memset(owner->weights[0].contents, 0x38, embed_bytes);
    owner->scales[0] = 1.0f;

    owner->weights[1] = [device newBufferWithLength:LUNELETTE_MODEL_HIDDEN * sizeof(float)
        options:MTLResourceStorageModeShared];
    float *fn = owner->weights[1].contents;
    for (size_t i = 0; i < LUNELETTE_MODEL_HIDDEN; i++) {
        fn[i] = 1.0f;
    }
    owner->scales[1] = 1.0f;

    for (size_t layer = 0; layer < LUNELETTE_MODEL_LAYERS; layer++) {
        for (size_t i = 0; i < LUNELETTE_MODEL_BLOCK_WEIGHTS; i++) {
            size_t idx = 2 + layer * LUNELETTE_MODEL_BLOCK_WEIGHTS + i;
            const lunelette_model_weight *fact = &lunelette_model_block_weights[i];
            if (fact->cols == 0) {
                owner->weights[idx] = [device newBufferWithLength:fact->rows * sizeof(float)
                    options:MTLResourceStorageModeShared];
                float *p = owner->weights[idx].contents;
                for (size_t k = 0; k < fact->rows; k++) {
                    p[k] = 1.0f;
                }
                owner->scales[idx] = 1.0f;
            } else {
                size_t bytes = (size_t)fact->rows * fact->cols;
                owner->weights[idx] = [device newBufferWithLength:bytes
                    options:MTLResourceStorageModeShared];
                memset(owner->weights[idx].contents, 0x30, bytes);
                owner->scales[idx] = 0.01f;
            }
        }
    }
    float *x = owner->buffers[METAL_X].contents;
    for (size_t i = 0; i < 256 * LUNELETTE_MODEL_HIDDEN; i++) {
        x[i] = 0.01f;
    }
    float *cosb = owner->buffers[METAL_COS].contents;
    float *sinb = owner->buffers[METAL_SIN].contents;
    uint32_t *pos = owner->buffers[METAL_POSITIONS].contents;
    for (size_t i = 0; i < 256; i++) {
        pos[i] = (uint32_t)i;
        lunelette_metal_yarn((uint32_t)i, cosb + i * 128, sinb + i * 128);
    }
    owner->valid = true;
    return owner;
}

static double run_forward_ms(LuneletteMetalOwner *owner, size_t prefix, size_t count, int iters)
{
    char error[256];
    if (count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS) {
        if (lunelette_metal_mps_prepare(owner, count, error, sizeof error) != 0) {
            fprintf(stderr, "mps_prepare: %s\n", error);
            exit(1);
        }
    }
    owner->length = prefix;
    for (int w = 0; w < 2; w++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [owner->queue commandBuffer];
            if (lunelette_metal_encode(owner, cmd, count, error, sizeof error) != 0) {
                fprintf(stderr, "encode: %s\n", error);
                exit(1);
            }
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    double total = 0.0;
    for (int it = 0; it < iters; it++) {
        @autoreleasepool {
            double t0 = now_ms();
            id<MTLCommandBuffer> cmd = [owner->queue commandBuffer];
            if (lunelette_metal_encode(owner, cmd, count, error, sizeof error) != 0) {
                fprintf(stderr, "encode: %s\n", error);
                exit(1);
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            total += now_ms() - t0;
        }
    }
    return total / iters;
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "SKIP bench_metal: no Metal device available\n");
            return 77;
        }
        printf("Device: %s\n", device.name.UTF8String);
        bench_pipelines(device);
        bench_loading();

        LuneletteMetalOwner *owner = create_synthetic_model(
            device, LUNELETTE_METAL_COMPACT_FP8_ARITHMETIC, LUNELETTE_METAL_PREFILL_MPS);

        double dec_16 = run_forward_ms(owner, 16, 1, 5);
        double dec_255 = run_forward_ms(owner, 255, 1, 5);
        double pref_64 = run_forward_ms(owner, 0, 64, 3);
        double pref_256 = run_forward_ms(owner, 0, 256, 3);

        printf("[decode  compact] prefix=16:  %6.2f ms (%5.1f tok/s)\n", dec_16, 1000.0 / dec_16);
        printf("[decode  compact] prefix=255: %6.2f ms (%5.1f tok/s)\n", dec_255, 1000.0 / dec_255);
        printf("[prefill MPS]     count=64:   %6.2f ms (%6.1f tok/s)\n", pref_64, 64000.0 / pref_64);
        printf("[prefill MPS]     count=256:  %6.2f ms (%6.1f tok/s)\n", pref_256, 256000.0 / pref_256);
    }
    return 0;
}
