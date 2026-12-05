#include "metal_internal.h"
#include "metal_options.h"
#include "metal_shader.h"
#include "metal_shader_fast.h"
#include <mach/mach.h>
#include <errno.h>
#include <time.h>
#include "metal_memory_guard.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

/* Saturating process-wide identity allocation: address reuse cannot revive handles.
 * init is used by production and synthetic owners alike. Zero means exhausted. */
static _Atomic uint64_t last_identity;

/* Only the test-specific runtime object overrides this allocation call. */
#ifndef LUNELETTE_METAL_CHECKPOINT_ALLOC
#define LUNELETTE_METAL_CHECKPOINT_ALLOC malloc
#else
extern void *LUNELETTE_METAL_CHECKPOINT_ALLOC(size_t);
#endif

struct lunelette_metal_checkpoint {
    void *owner; /* Borrowed; handles must be destroyed before the context. */
    uint64_t identity, epoch;
    size_t length;
    float logits[LUNELETTE_MODEL_VOCAB];
};

@implementation LuneletteMetalOwner
- (instancetype)init
{
    self = [super init];
    if (self) {
        limits = (lunelette_metal_limits){256, 256};
        uint64_t previous = atomic_load(&last_identity);
        while (previous != UINT64_MAX) {
            if (atomic_compare_exchange_weak(&last_identity, &previous, previous + 1)) {
                identity = previous + 1;
                return self;
            }
        }
        return nil;
    }
    return self;
}
@end

/* malloc owns only the wrapper. bridge_retained/bridge_transfer explicitly move
 * one ARC owner reference across the C API; no object pointers live in C arrays. */
static LuneletteMetalOwner *get_owner(lunelette_metal *context)
{
    return context ? (__bridge LuneletteMetalOwner *)context->owner : nil;
}

static int memory_available(void *context, uint64_t *available)
{
    (void)context;
    vm_statistics64_data_t statistics;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size;
    host_t host = mach_host_self();
    kern_return_t statistics_status = host_statistics64(host, HOST_VM_INFO64,
        (host_info64_t)&statistics, &count);
    kern_return_t page_status = host_page_size(host, &page_size);
    if (host != MACH_PORT_NULL) {
        mach_port_deallocate(mach_task_self(), host);
    }
    if (statistics_status != KERN_SUCCESS || page_status != KERN_SUCCESS) {
        return -1;
    }
    return metal_memory_available_bytes(statistics.free_count, statistics.inactive_count,
                                        page_size, available);
}

static int memory_now(void *context, uint64_t *now)
{
    (void)context;
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0 || time.tv_sec < 0 ||
        time.tv_nsec < 0 || time.tv_nsec >= 1000000000L ||
        (uint64_t)time.tv_sec > (UINT64_MAX - (uint64_t)time.tv_nsec) / 1000000000ULL) {
        return -1;
    }
    *now = (uint64_t)time.tv_sec * 1000000000ULL + (uint64_t)time.tv_nsec;
    return 0;
}

static int memory_sleep(void *context, uint64_t nanoseconds)
{
    (void)context;
    struct timespec delay = {0, (long)nanoseconds};
    /* EINTR returns to the policy to remeasure remaining time, never restarting
     * a full interval or resetting the deadline. */
    return nanosleep(&delay, NULL) == 0 || errno == EINTR ? 0 : -1;
}

static int memory_guard(uint64_t weights_bytes, char *error, size_t capacity)
{
    metal_memory_probe probe = {NULL, memory_available, memory_now, memory_sleep};
    return metal_memory_guard(weights_bytes, probe, error, capacity);
}

static id<MTLLibrary> compile_shader_library(id<MTLDevice> device,
    const unsigned char *bytes, size_t length, bool fast_math, char *error, size_t capacity)
{
    NSError *failure = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (!options) {
        snprintf(error, capacity, "Metal compile options allocation failed");
        return nil;
    }
    if (fast_math) {
        options.mathMode = MTLMathModeFast;
    } else {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    }
    options.languageVersion = MTLLanguageVersion3_2;
    NSString *source = [[NSString alloc] initWithBytes:bytes length:length
        encoding:NSUTF8StringEncoding];
    if (!source) {
        snprintf(error, capacity, "Metal embedded source allocation failed");
        return nil;
    }
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&failure];
    if (!library) {
        snprintf(error, capacity, "Metal shader compilation: %s",
            failure ? failure.localizedDescription.UTF8String : "no library");
        return nil;
    }
    return library;
}

int lunelette_metal_create_pipelines(LuneletteMetalOwner *owner, char *error, size_t capacity)
{
    NSError *failure = nil;
    id<MTLLibrary> ref_lib = compile_shader_library(owner->device, lunelette_metal_shader,
        sizeof lunelette_metal_shader - 1, false, error, capacity);
    if (!ref_lib) {
        return -1;
    }
    id<MTLLibrary> fast_lib = compile_shader_library(owner->device, lunelette_metal_shader_fast,
        sizeof lunelette_metal_shader_fast - 1, true, error, capacity);
    if (!fast_lib) {
        return -1;
    }
    NSArray<NSString *> *names = @[@"project", @"norm", @"element", @"rope", @"scores", @"attend",
        @"convert_fp8", @"project_fp8", @"project_fp8_lookup", @"project_bf16",
        @"element_fast", @"convert_fp8_f16", @"cast_f32_to_f16", @"scale_f32",
        @"project_fp8_fast", @"project_fp8_batch", @"project_bf16_fast",
        @"project_bf16_batch", @"attn_fused", @"rope_kv"];
    for (size_t i = 0; i < METAL_PIPELINE_COUNT; i++) {
        id<MTLLibrary> library = i < METAL_REF_PIPELINE_COUNT ? ref_lib : fast_lib;
        id<MTLFunction> function = [library newFunctionWithName:names[i]];
        if (function) {
            owner->pipelines[i] = [owner->device newComputePipelineStateWithFunction:function
                error:&failure];
        }
        if (!owner->pipelines[i] || owner->pipelines[i].threadExecutionWidth != 32) {
            snprintf(error, capacity, "Metal pipeline %s needs SIMD width 32: %s",
                names[i].UTF8String, failure ? failure.localizedDescription.UTF8String : "unavailable");
            return -1;
        }
    }
    owner->queue = [owner->device newCommandQueue];
    if (!owner->queue) {
        snprintf(error, capacity, "Metal command queue allocation failed");
        return -1;
    }
    return 0;
}

int lunelette_metal_allocate_buffers(LuneletteMetalOwner *owner, char *error, size_t capacity)
{
    metal_allocation_plan plan;
    _Static_assert(METAL_BUFFER_COUNT == METAL_PLAN_SLOTS && METAL_LOGITS == 18 &&
        METAL_SCORE == 22, "planner slot ABI");
    if (metal_plan_create(owner->limits, &plan)) {
        snprintf(error, capacity, "Metal invalid allocation profile");
        return -1;
    }
    if (metal_plan_fits(&plan, owner->device.maxBufferLength)) {
        snprintf(error, capacity, "Metal scratch/KV exceeds device maxBufferLength");
        return -1;
    }
    for (size_t i = 0; i < METAL_BUFFER_COUNT; i++) {
        owner->buffers[i] = [owner->device newBufferWithLength:plan.scratch[i]
            options:MTLResourceStorageModeShared];
        if (!owner->buffers[i]) {
            snprintf(error, capacity, "Metal scratch allocation failed at slot %zu", i);
            return -1;
        }
    }
    for (size_t i = 0; i < LUNELETTE_MODEL_LAYERS; i++) {
        size_t bytes = plan.kv_each;
        owner->keys[i] = [owner->device newBufferWithLength:bytes
            options:MTLResourceStorageModeShared];
        owner->values[i] = [owner->device newBufferWithLength:bytes
            options:MTLResourceStorageModeShared];
        if (!owner->keys[i] || !owner->values[i]) {
            snprintf(error, capacity, "Metal KV allocation failed at layer %zu", i);
            return -1;
        }
    }
    return 0;
}

lunelette_metal *lunelette_metal_create(const char *path,
    char *error, size_t capacity)
{
    return lunelette_metal_create_with_options(path, NULL, error, capacity);
}

lunelette_metal *lunelette_metal_create_with_options(const char *path,
    const lunelette_metal_options *options, char *error, size_t capacity)
{
    return lunelette_metal_create_configured(path, options, NULL, error, capacity);
}

lunelette_metal *lunelette_metal_create_configured(const char *path,
    const lunelette_metal_options *options, const lunelette_metal_limits *limits,
    char *error, size_t capacity)
{
    char fallback[512];
    if (!error || !capacity) {
        error = fallback;
        capacity = sizeof fallback;
    }
    lunelette_metal_limits resolved = limits ? *limits : (lunelette_metal_limits){256, 256};
    metal_allocation_plan plan;
    if (metal_plan_create(resolved, &plan)) {
        snprintf(error, capacity, "Metal unsupported context/block profile");
        return NULL;
    }
    lunelette_metal_options selected;
    if (metal_options_resolve(options, &selected, error, capacity)) {
        return NULL;
    }
    lunelette_metal_prefill_mode mode = selected.prefill;
    lunelette_metal_strategy strategy = selected.strategy;
    @autoreleasepool {
        lunelette_metal_weights staged;
        if (lunelette_metal_weights_open(&staged, path, error, capacity) != 0) {
            return NULL;
        }
        lunelette_metal *context = NULL;
        LuneletteMetalOwner *owner = [LuneletteMetalOwner new];
        if (!owner) {
            snprintf(error, capacity, "Metal owner allocation failed");
            lunelette_metal_weights_close(&staged);
            return NULL;
        }
        owner->prefill_mode = mode;
        owner->limits = resolved;
        owner->device = MTLCreateSystemDefaultDevice();
        if (!owner->device || ![owner->device supportsFamily:MTLGPUFamilyApple7]) {
            snprintf(error, capacity, "Metal requires a supported Apple Silicon GPU (Apple7+)");
            goto cleanup;
        }
        if (lunelette_metal_weights_account_configured(&staged, strategy, resolved, &owner->memory)) {
            snprintf(error, capacity, "Metal strategy allocation size preflight failed");
            goto cleanup;
        }
        /* Reject every requested length before the first Metal buffer allocation. */
        uint64_t maximum = owner->device.maxBufferLength;
        if (metal_plan_fits(&plan, maximum) ||
            owner->memory.conversion_stage_bytes > maximum) {
            snprintf(error, capacity, "Metal allocation exceeds device maxBufferLength");
            goto cleanup;
        }
        for (size_t i = 0; i < LUNELETTE_METAL_WEIGHT_COUNT; i++) {
            size_t element_bytes = metal_strategy_weight_elem_bytes(strategy, i,
                staged.weights[i].tensor->dtype == ST_F8_E4M3);
            size_t bytes;
            if (metal_plan_buffer_fits(staged.weights[i].elements,
                    element_bytes, maximum, &bytes)) {
                snprintf(error, capacity, "Metal weight exceeds device maxBufferLength: %s",
                    staged.weights[i].tensor->name);
                goto cleanup;
            }
        }
        /* Stage is explicitly charged in the base, not hidden in guard overhead. */
        uint64_t guard_base;
        if (metal_plan_guard_base(&plan, &owner->memory, &guard_base)) {
            snprintf(error, capacity, "Metal memory guard estimate overflow");
            goto cleanup;
        }
        if (memory_guard(guard_base, error, capacity) != 0 ||
            lunelette_metal_create_pipelines(owner, error, capacity) != 0) {
            goto cleanup;
        }
        if (owner->memory.conversion_stage_bytes) {
            owner->conversion_stage = [owner->device
                newBufferWithLength:owner->memory.conversion_stage_bytes
                options:MTLResourceStorageModeShared];
            if (!owner->conversion_stage) {
                snprintf(error, capacity, "Metal compact conversion stage allocation failed");
                goto cleanup;
            }
        }
        for (size_t i = 0; i < LUNELETTE_METAL_WEIGHT_COUNT; i++) {
            bool is_fp8 = staged.weights[i].tensor->dtype == ST_F8_E4M3;
            bool compact = metal_strategy_is_compact(strategy) && is_fp8;
            bool bf16_head = metal_strategy_is_compact(strategy) && i == 0;
            size_t element_bytes = metal_strategy_weight_elem_bytes(strategy, i, is_fp8);
            owner->scales[i] = staged.weights[i].scale;
            owner->weights[i] = [owner->device
                newBufferWithLength:staged.weights[i].elements * element_bytes
                options:MTLResourceStorageModeShared];
            if (!owner->weights[i]) {
                snprintf(error, capacity, "Metal weight allocation failed: %s",
                    staged.weights[i].tensor->name);
                goto cleanup;
            }
            if (bf16_head) {
                if (lunelette_metal_weights_load_bf16_raw(&staged, owner->weights[i].contents,
                        staged.weights[i].elements, error, capacity)) {
                    goto cleanup;
                }
            } else if (compact) {
                if (lunelette_metal_weights_load_raw(&staged, i, owner->weights[i].contents,
                        staged.weights[i].elements, error, capacity)) {
                    goto cleanup;
                }
            } else if (lunelette_metal_weights_load(&staged, i,
                    owner->weights[i].contents, staged.weights[i].elements) != 0) {
                snprintf(error, capacity, "Metal weight decode/read failed: %s",
                    staged.weights[i].tensor->name);
                goto cleanup;
            }
        }
        if (lunelette_metal_allocate_buffers(owner, error, capacity) != 0) {
            goto cleanup;
        }
        context = calloc(1, sizeof *context);
        if (!context) {
            snprintf(error, capacity, "Metal context allocation failed");
            goto cleanup;
        }
        owner->valid = true;
        context->owner = (__bridge_retained void *)owner;
cleanup:
        lunelette_metal_weights_close(&staged);
        return context;
    }
}

void lunelette_metal_destroy(lunelette_metal *context)
{
    if (context) {
        @autoreleasepool {
            LuneletteMetalOwner *owner = (__bridge_transfer LuneletteMetalOwner *)context->owner;
            (void)owner;
            free(context);
        }
    }
}

int lunelette_metal_reset(lunelette_metal *context, char *error, size_t capacity)
{
    LuneletteMetalOwner *owner = get_owner(context);
    if (!owner) {
        if (error && capacity) {
            snprintf(error, capacity, "Metal reset requires a context");
        }
        return -1;
    }
    owner->active_checkpoint = NULL;
    owner->endpoint_logits_valid = false;
    owner->length = 0;
    owner->valid = true;
    return 0;
}

static int execute(lunelette_metal *context, const int64_t *ids, size_t count,
    bool prefill, const float **logits, char *error, size_t capacity)
{
    char fallback[512];
    if (!error || !capacity) {
        error = fallback;
        capacity = sizeof fallback;
    }
    if (logits) {
        *logits = NULL;
    }
    LuneletteMetalOwner *owner = get_owner(context);
    if (!owner || !logits || !ids || !count ||
        count > owner->limits.block || count > owner->limits.context ||
        !owner->valid || owner->length > owner->limits.context - count ||
        (prefill ? owner->length != 0 : owner->length == 0)) {
        snprintf(error, capacity, "Metal sequence rejected: require reset/valid IDs and "
            "configured block/context capacity");
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (ids[i] < 0 || ids[i] >= LUNELETTE_MODEL_VOCAB) {
            snprintf(error, capacity, "Metal invalid token ID at position %zu", i);
            return -1;
        }
    }
    @autoreleasepool {
        /* No state publication until all encoders, completion and finite checks succeed. */
        /* Clear endpoint publication before any scratch/model work. A failed
         * execution must also invalidate the retained checkpoint, but a successful
         * suffix must preserve it. Save its borrowed identity until success. */
        lunelette_metal_checkpoint *checkpoint = owner->active_checkpoint;
        owner->active_checkpoint = NULL;
        owner->endpoint_logits_valid = false;
        owner->valid = false;

        /* Compact-mode transparent KV prefix reuse: if leading tokens match
         * intact cached KV rows from a prior turn/chunk, skip recomputing them
         * while always evaluating at least 1 suffix token for fresh logits. */
        size_t skip = 0;
        if (metal_strategy_is_compact(owner->memory.strategy) &&
            owner->cached_length > owner->length && count > 1) {
            size_t limit = owner->cached_length - owner->length;
            if (limit > count - 1) {
                limit = count - 1;
            }
            while (skip < limit && ids[skip] == owner->cached_ids[owner->length + skip]) {
                skip++;
            }
        }
        size_t exec_base = owner->length + skip;
        const int64_t *exec_ids = ids + skip;
        size_t exec_count = count - skip;
        owner->length = exec_base;

        if (exec_count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS &&
            lunelette_metal_mps_prepare(owner, exec_count, error, capacity) != 0) {
            owner->cached_length = 0;
            return -1;
        }
        float *input = owner->buffers[METAL_X].contents;
        const float *embedding = owner->weights[0].contents;
        uint32_t *positions = owner->buffers[METAL_POSITIONS].contents;
        for (size_t i = 0; i < exec_count; i++) {
            if (owner->memory.strategy == LUNELETTE_METAL_RESIDENT_FP32) {
                memcpy(input + i * LUNELETTE_MODEL_HIDDEN,
                    embedding + (size_t)exec_ids[i] * LUNELETTE_MODEL_HIDDEN,
                    LUNELETTE_MODEL_HIDDEN * sizeof(float));
            } else {
                const unsigned char *row = (const unsigned char *)embedding +
                    (size_t)exec_ids[i] * LUNELETTE_MODEL_HIDDEN * 2;
                for (size_t column = 0; column < LUNELETTE_MODEL_HIDDEN; column++) {
                    input[i * LUNELETTE_MODEL_HIDDEN + column] = st_bf16_to_f32(
                        (uint16_t)(row[2 * column] | (unsigned)row[2 * column + 1] << 8));
                }
            }
            positions[i] = (uint32_t)(exec_base + i);
            if (lunelette_metal_yarn(positions[i],
                    (float *)owner->buffers[METAL_COS].contents + i * LUNELETTE_MODEL_HEAD_DIM,
                    (float *)owner->buffers[METAL_SIN].contents + i * LUNELETTE_MODEL_HEAD_DIM)) {
                owner->cached_length = 0;
                snprintf(error, capacity, "Metal position out of range; reset required");
                return -1;
            }
        }
        id<MTLCommandBuffer> command = [owner->queue commandBuffer];
        if (!command) {
            owner->cached_length = 0;
            snprintf(error, capacity, "Metal command allocation failed; reset required");
            return -1;
        }
        if (lunelette_metal_encode(owner, command, exec_count, error, capacity) != 0) {
            owner->cached_length = 0;
            return -1;
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            owner->cached_length = 0;
            snprintf(error, capacity, "Metal execution failed; reset required: %s",
                command.error ? command.error.localizedDescription.UTF8String : "unknown command failure");
            return -1;
        }
        const float *output = owner->buffers[METAL_LOGITS].contents;
        for (size_t i = 0; i < LUNELETTE_MODEL_VOCAB; i++) {
            if (!isfinite(output[i])) {
                owner->cached_length = 0;
                snprintf(error, capacity, "Metal nonfinite logit %zu; reset required", i);
                return -1;
            }
        }
        owner->length = exec_base + exec_count;
        if (metal_strategy_is_compact(owner->memory.strategy)) {
            bool tail_matched = owner->length <= owner->cached_length &&
                memcmp(owner->cached_ids + exec_base, exec_ids,
                    exec_count * sizeof(int64_t)) == 0;
            if (!tail_matched) {
                memcpy(owner->cached_ids + exec_base, exec_ids,
                    exec_count * sizeof(int64_t));
                owner->cached_length = owner->length;
            }
        }
        owner->valid = true;
        owner->endpoint_logits_valid = true;
        owner->active_checkpoint = checkpoint;
        *logits = output;
        return 0;
    }
}

int lunelette_metal_prefill(lunelette_metal *context, const int64_t *ids, size_t count,
    const float **logits, char *error, size_t capacity)
{
    return execute(context, ids, count, true, logits, error, capacity);
}

int lunelette_metal_decode(lunelette_metal *context, int64_t token,
    const float **logits, char *error, size_t capacity)
{
    return execute(context, &token, 1, false, logits, error, capacity);
}

int lunelette_metal_verify_greedy(lunelette_metal *context, const int64_t *ids,
    size_t count, int64_t eos_token, int64_t *next_tokens, size_t *produced_out,
    char *error, size_t capacity)
{
    char fallback[512];
    if (!error || !capacity) {
        error = fallback;
        capacity = sizeof fallback;
    }
    if (produced_out) {
        *produced_out = 0;
    }
    LuneletteMetalOwner *owner = get_owner(context);
    if (!owner || !ids || !next_tokens || !produced_out || !count || count > 8 ||
        count > owner->limits.block || count > owner->limits.context ||
        !owner->valid || !owner->length || owner->length > owner->limits.context - count ||
        !metal_strategy_is_compact(owner->memory.strategy)) {
        snprintf(error, capacity, "Metal verify rejected: require compact strategy, nonempty "
            "prefix, and 1..8 valid IDs within context");
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (ids[i] < 0 || ids[i] >= LUNELETTE_MODEL_VOCAB) {
            snprintf(error, capacity, "Metal verify invalid token ID at position %zu", i);
            return -1;
        }
    }
    @autoreleasepool {
        lunelette_metal_checkpoint *checkpoint = owner->active_checkpoint;
        owner->active_checkpoint = NULL;
        owner->endpoint_logits_valid = false;
        owner->valid = false;

        float *input = owner->buffers[METAL_X].contents;
        const unsigned char *embedding = owner->weights[0].contents;
        uint32_t *positions = owner->buffers[METAL_POSITIONS].contents;
        for (size_t i = 0; i < count; i++) {
            const unsigned char *row = embedding + (size_t)ids[i] * LUNELETTE_MODEL_HIDDEN * 2;
            for (size_t col = 0; col < LUNELETTE_MODEL_HIDDEN; col++) {
                input[i * LUNELETTE_MODEL_HIDDEN + col] = st_bf16_to_f32(
                    (uint16_t)(row[2 * col] | (unsigned)row[2 * col + 1] << 8));
            }
            positions[i] = (uint32_t)(owner->length + i);
            if (lunelette_metal_yarn(positions[i],
                    (float *)owner->buffers[METAL_COS].contents + i * LUNELETTE_MODEL_HEAD_DIM,
                    (float *)owner->buffers[METAL_SIN].contents + i * LUNELETTE_MODEL_HEAD_DIM)) {
                snprintf(error, capacity, "Metal verify position out of range; reset required");
                return -1;
            }
        }
        id<MTLCommandBuffer> command = [owner->queue commandBuffer];
        if (!command) {
            snprintf(error, capacity, "Metal verify command allocation failed; reset required");
            return -1;
        }
        if (lunelette_metal_encode_verify(owner, command, count, error, capacity) != 0) {
            owner->cached_length = 0;
            return -1;
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            owner->cached_length = 0;
            snprintf(error, capacity, "Metal verify execution failed; reset required: %s",
                command.error ? command.error.localizedDescription.UTF8String : "unknown failure");
            return -1;
        }

        const float *batch_logits = owner->buffers[METAL_ACT_F16].contents;
        size_t produced = 0;
        for (size_t j = 0; j < count; j++) {
            const float *row = batch_logits + j * LUNELETTE_MODEL_VOCAB;
            int64_t best_id = 0;
            float best_val = row[0];
            if (!isfinite(best_val)) {
                snprintf(error, capacity, "Metal verify nonfinite logit at step %zu; reset required", j);
                return -1;
            }
            for (size_t v = 1; v < LUNELETTE_MODEL_VOCAB; v++) {
                float val = row[v];
                if (!isfinite(val)) {
                    snprintf(error, capacity, "Metal verify nonfinite logit %zu at step %zu; reset required",
                        v, j);
                    return -1;
                }
                if (val > best_val) {
                    best_val = val;
                    best_id = (int64_t)v;
                }
            }
            next_tokens[j] = best_id;
            produced = j + 1;
            if (best_id == eos_token || j + 1 == count || best_id != ids[j + 1]) {
                break;
            }
        }
        memcpy(owner->buffers[METAL_LOGITS].contents,
            batch_logits + (produced - 1) * LUNELETTE_MODEL_VOCAB,
            LUNELETTE_MODEL_VOCAB * sizeof(float));
        memcpy(owner->cached_ids + owner->length, ids, produced * sizeof(int64_t));
        owner->length += produced;
        owner->cached_length = owner->length;
        owner->valid = true;
        owner->endpoint_logits_valid = true;
        owner->active_checkpoint = checkpoint;
        *produced_out = produced;
        return 0;
    }
}

int lunelette_metal_get_memory(const lunelette_metal *context, lunelette_metal_memory *memory)
{
    if (!context || !context->owner || !memory) {
        return -1;
    }
    LuneletteMetalOwner *owner = (__bridge LuneletteMetalOwner *)context->owner;
    lunelette_metal_memory result = {0};
    result.strategy = owner->memory.strategy;
    result.conversion_stage_bytes = owner->conversion_stage.length;
    for (size_t i = 0; i < LUNELETTE_METAL_WEIGHT_COUNT; i++) {
        uint64_t bytes = owner->weights[i].length;
        if (result.weight_bytes > UINT64_MAX - bytes) {
            return -1;
        }
        result.weight_bytes += bytes;
    }
    for (size_t i = 0; i < METAL_BUFFER_COUNT; i++) {
        uint64_t bytes = owner->buffers[i].length;
        if (result.scratch_bytes > UINT64_MAX - bytes) {
            return -1;
        }
        result.scratch_bytes += bytes;
    }
    for (size_t i = 0; i < LUNELETTE_MODEL_LAYERS; i++) {
        uint64_t keys = owner->keys[i].length, values = owner->values[i].length;
        if (keys > UINT64_MAX - values || result.kv_bytes > UINT64_MAX - keys - values) {
            return -1;
        }
        result.kv_bytes += keys + values;
    }
    const uint64_t parts[] = {result.weight_bytes, result.conversion_stage_bytes,
        result.scratch_bytes, result.kv_bytes};
    for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) {
        if (result.total_bytes > UINT64_MAX - parts[i]) {
            return -1;
        }
        result.total_bytes += parts[i];
    }
    *memory = result;
    return 0;
}

int lunelette_metal_append(lunelette_metal *context, const int64_t *ids, size_t count,
    const float **logits, char *error, size_t capacity)
{
    return execute(context, ids, count, false, logits, error, capacity);
}

int lunelette_metal_checkpoint_create(lunelette_metal *context,
    lunelette_metal_checkpoint **checkpoint, char *error, size_t capacity)
{
    if (checkpoint) {
        *checkpoint = NULL;
    }
    LuneletteMetalOwner *owner = get_owner(context);
    if (!owner || !checkpoint || !owner->identity || !owner->valid ||
        !owner->endpoint_logits_valid || !owner->length ||
        owner->length > owner->limits.context || owner->checkpoint_epoch == UINT64_MAX ||
        owner->buffers[METAL_LOGITS].length < LUNELETTE_MODEL_VOCAB * sizeof(float)) {
        if (error && capacity) {
            snprintf(error, capacity, "Metal checkpoint requires valid endpoint/available epoch");
        }
        return -1;
    }
    const float *output = owner->buffers[METAL_LOGITS].contents;
    for (size_t i = 0; i < LUNELETTE_MODEL_VOCAB; i++) {
        if (!isfinite(output[i])) {
            if (error && capacity) {
                snprintf(error, capacity, "Metal checkpoint nonfinite logit %zu", i);
            }
            owner->valid = false;
            owner->endpoint_logits_valid = false;
            owner->active_checkpoint = NULL;
            return -1;
        }
    }
    lunelette_metal_checkpoint *saved = LUNELETTE_METAL_CHECKPOINT_ALLOC(sizeof *saved);
    if (!saved) {
        if (error && capacity) {
            snprintf(error, capacity, "Metal checkpoint allocation failed");
        }
        return -1;
    }
    saved->owner = (__bridge void *)owner;
    saved->identity = owner->identity;
    saved->epoch = owner->checkpoint_epoch + 1;
    saved->length = owner->length;
    memcpy(saved->logits, output, sizeof saved->logits);
    owner->checkpoint_epoch = saved->epoch;
    owner->active_checkpoint = saved;
    *checkpoint = saved;
    return 0;
}

int lunelette_metal_checkpoint_restore(lunelette_metal *context,
    const lunelette_metal_checkpoint *checkpoint, const float **logits,
    char *error, size_t capacity)
{
    if (logits) {
        *logits = NULL;
    }
    LuneletteMetalOwner *owner = get_owner(context);
    if (!owner || !logits || !checkpoint || owner->active_checkpoint != checkpoint ||
        checkpoint->identity != owner->identity || checkpoint->epoch != owner->checkpoint_epoch ||
        !owner->valid || owner->length > owner->limits.context ||
        !checkpoint->length || checkpoint->length > owner->limits.context ||
        checkpoint->length > owner->length ||
        owner->buffers[METAL_LOGITS].length < sizeof checkpoint->logits) {
        if (error && capacity) {
            snprintf(error, capacity, "Metal checkpoint stale, invalid or wrong context");
        }
        return -1;
    }
    memcpy(owner->buffers[METAL_LOGITS].contents, checkpoint->logits, sizeof checkpoint->logits);
    owner->length = checkpoint->length;
    owner->endpoint_logits_valid = true;
    *logits = owner->buffers[METAL_LOGITS].contents;
    return 0;
}

void lunelette_metal_checkpoint_destroy(lunelette_metal_checkpoint *checkpoint)
{
    if (checkpoint) {
        LuneletteMetalOwner *owner = (__bridge LuneletteMetalOwner *)checkpoint->owner;
        if (owner->active_checkpoint == checkpoint) {
            owner->active_checkpoint = NULL;
        }
        free(checkpoint);
    }
}

int lunelette_metal_get_limits(const lunelette_metal *context, lunelette_metal_limits *limits)
{
    if (!context || !context->owner || !limits) {
        return -1;
    }
    LuneletteMetalOwner *owner = (__bridge LuneletteMetalOwner *)context->owner;
    *limits = owner->limits;
    return 0;
}
