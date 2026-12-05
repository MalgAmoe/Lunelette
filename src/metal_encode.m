#include "metal_internal.h"
#include <stdio.h>

static void encode_compute_op(LuneletteMetalOwner *owner, id<MTLComputeCommandEncoder> encoder,
    int operation, id<MTLBuffer> first, id<MTLBuffer> second, id<MTLBuffer> output,
    uint32_t x, uint32_t y, uint32_t z, size_t count, size_t input_offset)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[operation];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:first offset:0 atIndex:0];
    if (second) {
        [encoder setBuffer:second offset:input_offset atIndex:1];
    }
    [encoder setBuffer:output offset:0 atIndex:2];
    uint32_t dimensions[4] = {x, y, z, (uint32_t)owner->length};
    [encoder setBytes:dimensions length:sizeof dimensions atIndex:3];
    if (operation == METAL_ROPE) {
        [encoder setBuffer:owner->buffers[METAL_SIN] offset:0 atIndex:4];
        [encoder setBuffer:owner->buffers[METAL_POSITIONS] offset:0 atIndex:5];
    }
    if (operation == METAL_PROJECT_BF16_FAST) {
        [encoder dispatchThreadgroups:MTLSizeMake(((NSUInteger)x + 7) / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    bool groups = operation == METAL_PROJECT || operation == METAL_PROJECT_BF16 ||
        operation == METAL_NORM || operation == METAL_SCORES;
    NSUInteger threads;
    if (operation == METAL_PROJECT || operation == METAL_PROJECT_BF16) {
        threads = (NSUInteger)x * z;
    } else if (operation == METAL_NORM) {
        threads = count;
    } else if (operation == METAL_SCORES) {
        threads = count * LUNELETTE_MODEL_QUERY_HEADS;
    } else if (operation == METAL_ROPE) {
        threads = (NSUInteger)x * y;
    } else if (operation == METAL_ATTEND) {
        threads = count * LUNELETTE_MODEL_QUERY;
    } else {
        threads = x;
    }
    if (groups) {
        [encoder dispatchThreadgroups:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    } else {
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup < 256 ?
                pipeline.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
    }
}

/* All operators encode into one command; no intermediate CPU reads or waits. */
int lunelette_metal_encode_operator(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    int operation, id<MTLBuffer> first, id<MTLBuffer> second, id<MTLBuffer> output,
    uint32_t x, uint32_t y, uint32_t z, size_t count, size_t input_offset)
{
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!encoder) {
        return -1;
    }
    encode_compute_op(owner, encoder, operation, first, second, output,
        x, y, z, count, input_offset);
    [encoder endEncoding];
    return 0;
}

static void encode_cast_f16(LuneletteMetalOwner *owner, id<MTLComputeCommandEncoder> encoder,
    int input, uint32_t total)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[METAL_CAST_F32_TO_F16];
    uint32_t dims[4] = {total, 0, 0, 0};
    NSUInteger threads = ((NSUInteger)total + 3) / 4;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:owner->buffers[input] offset:0 atIndex:0];
    [encoder setBuffer:owner->buffers[METAL_ACT_F16] offset:0 atIndex:2];
    [encoder setBytes:dims length:sizeof dims atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup < 256 ?
            pipeline.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
}

static void encode_convert_fp8_f16(LuneletteMetalOwner *owner, id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> source, uint32_t rows, uint32_t cols)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[METAL_CONVERT_FP8_F16];
    uint32_t dims[4] = {rows, cols, 0, 0};
    NSUInteger threads = ((NSUInteger)rows * cols + 3) / 4;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:source offset:0 atIndex:0];
    [encoder setBuffer:owner->conversion_stage offset:0 atIndex:2];
    [encoder setBytes:dims length:sizeof dims atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup < 256 ?
            pipeline.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
}

static void encode_scale_f32(LuneletteMetalOwner *owner, id<MTLComputeCommandEncoder> encoder,
    int output, float scale, uint32_t total)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[METAL_SCALE_F32];
    uint32_t dims[4] = {total, 0, 0, 0};
    NSUInteger threads = ((NSUInteger)total + 3) / 4;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:owner->buffers[output] offset:0 atIndex:0];
    [encoder setBytes:&scale length:sizeof scale atIndex:1];
    [encoder setBytes:dims length:sizeof dims atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup < 256 ?
            pipeline.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
}

static void encode_project_fp8_fast(LuneletteMetalOwner *owner, id<MTLComputeCommandEncoder> encoder,
    size_t weight, int input, int output, uint32_t rows, uint32_t cols, size_t count)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[METAL_PROJECT_FP8_FAST];
    uint32_t dims[4] = {rows, cols, (uint32_t)count, 0};
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:owner->weights[weight] offset:0 atIndex:0];
    [encoder setBuffer:owner->buffers[input] offset:0 atIndex:1];
    [encoder setBuffer:owner->buffers[output] offset:0 atIndex:2];
    [encoder setBytes:dims length:sizeof dims atIndex:3];
    [encoder setBytes:&owner->scales[weight] length:sizeof(float) atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + 7) / 8, count, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int lunelette_metal_project(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    size_t weight, int input, int output, uint32_t rows, uint32_t cols, size_t count)
{
    if (!owner || !command || weight < 2 || weight >= LUNELETTE_METAL_WEIGHT_COUNT ||
        !count || count > owner->limits.block || input < 0 || input >= METAL_BUFFER_COUNT ||
        output < 0 || output >= METAL_BUFFER_COUNT) {
        return -1;
    }
    id<MTLBuffer> source = owner->weights[weight];
    if (metal_strategy_is_compact(owner->memory.strategy)) {
        const lunelette_model_weight *fact =
            &lunelette_model_block_weights[(weight - 2) % LUNELETTE_MODEL_BLOCK_WEIGHTS];
        if (!fact->cols || rows != fact->rows || cols != fact->cols || !source ||
            source.length < (size_t)rows * cols ||
            owner->buffers[input].length < count * cols * sizeof(float) ||
            owner->buffers[output].length < count * rows * sizeof(float) ||
            (count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS &&
                (owner->conversion_stage.length < (size_t)rows * cols * 2 ||
                owner->buffers[METAL_ACT_F16].length < count * cols * 2))) {
            return -1;
        }
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            return -1;
        }
        if (count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS) {
            encode_cast_f16(owner, encoder, input, (uint32_t)(count * cols));
            encode_convert_fp8_f16(owner, encoder, source, rows, cols);
            [encoder endEncoding];
            if (lunelette_metal_mps_project(owner, command, weight) != 0) {
                return -1;
            }
            encoder = [command computeCommandEncoder];
            if (!encoder) {
                return -1;
            }
            encode_scale_f32(owner, encoder, output, owner->scales[weight],
                (uint32_t)(count * rows));
            [encoder endEncoding];
            return 0;
        }
        encode_project_fp8_fast(owner, encoder, weight, input, output, rows, cols, count);
        [encoder endEncoding];
        return 0;
    }
    if (count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS) {
        return lunelette_metal_mps_project(owner, command, weight);
    }
    return lunelette_metal_encode_operator(owner, command, METAL_PROJECT, source,
        owner->buffers[input], owner->buffers[output], rows, cols, (uint32_t)count,
        count, 0);
}

static int element(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    int first, int second, int output, uint32_t width, uint32_t mode, size_t count)
{
    return lunelette_metal_encode_operator(owner, command, METAL_ELEMENT, owner->buffers[first],
        owner->buffers[second], owner->buffers[output], (uint32_t)count * width,
        mode, 0, count, 0);
}

static int encode_layer(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    size_t layer, size_t count)
{
    size_t weight = 2 + layer * LUNELETTE_MODEL_BLOCK_WEIGHTS;
    id<MTLBuffer> __strong *b = owner->buffers;
    if (lunelette_metal_encode_operator(owner, command, METAL_NORM, owner->weights[weight],
            b[METAL_X], b[METAL_INPUT_NORM], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0) ||
        lunelette_metal_project(owner, command, weight + 1, METAL_INPUT_NORM, METAL_Q,
            LUNELETTE_MODEL_QUERY, LUNELETTE_MODEL_HIDDEN, count) ||
        lunelette_metal_project(owner, command, weight + 2, METAL_INPUT_NORM, METAL_K,
            LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count) ||
        lunelette_metal_project(owner, command, weight + 3, METAL_INPUT_NORM, METAL_V,
            LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count) ||
        lunelette_metal_encode_operator(owner, command, METAL_ROPE, b[METAL_Q], b[METAL_COS],
            b[METAL_ROTATED_Q], LUNELETTE_MODEL_QUERY, (uint32_t)count, 1, count, 0) ||
        lunelette_metal_encode_operator(owner, command, METAL_ROPE, b[METAL_K], b[METAL_COS],
            b[METAL_ROTATED_K], LUNELETTE_MODEL_KV, (uint32_t)count, 0, count, 0)) {
        return -1;
    }
    id<MTLBlitCommandEncoder> copy = [command blitCommandEncoder];
    if (!copy) {
        return -1;
    }
    size_t offset = owner->length * LUNELETTE_MODEL_KV * sizeof(float);
    size_t bytes = count * LUNELETTE_MODEL_KV * sizeof(float);
    [copy copyFromBuffer:b[METAL_ROTATED_K] sourceOffset:0 toBuffer:owner->keys[layer]
        destinationOffset:offset size:bytes];
    [copy copyFromBuffer:b[METAL_V] sourceOffset:0 toBuffer:owner->values[layer]
        destinationOffset:offset size:bytes];
    [copy endEncoding];
    if (lunelette_metal_encode_operator(owner, command, METAL_SCORES, b[METAL_ROTATED_Q],
            owner->keys[layer], b[METAL_SCORE], (uint32_t)count, 0, 0, count, 0) ||
        lunelette_metal_encode_operator(owner, command, METAL_ATTEND, b[METAL_SCORE],
            owner->values[layer], b[METAL_ATTENTION], (uint32_t)count, 0, 0, count, 0) ||
        lunelette_metal_project(owner, command, weight + 4, METAL_ATTENTION, METAL_O,
            LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_QUERY, count) ||
        element(owner, command, METAL_X, METAL_O, METAL_RESIDUAL,
            LUNELETTE_MODEL_HIDDEN, 0, count) ||
        lunelette_metal_encode_operator(owner, command, METAL_NORM, owner->weights[weight + 5],
            b[METAL_RESIDUAL], b[METAL_POST_NORM], LUNELETTE_MODEL_HIDDEN,
            0, 0, count, 0) ||
        lunelette_metal_project(owner, command, weight + 6, METAL_POST_NORM, METAL_GATE,
            LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count) ||
        lunelette_metal_project(owner, command, weight + 7, METAL_POST_NORM, METAL_UP,
            LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count) ||
        element(owner, command, METAL_GATE, METAL_GATE, METAL_SILU,
            LUNELETTE_MODEL_INNER, 1, count) ||
        element(owner, command, METAL_SILU, METAL_UP, METAL_GATED,
            LUNELETTE_MODEL_INNER, 2, count) ||
        lunelette_metal_project(owner, command, weight + 8, METAL_GATED, METAL_DOWN,
            LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_INNER, count) ||
        element(owner, command, METAL_RESIDUAL, METAL_DOWN, METAL_HIDDEN,
            LUNELETTE_MODEL_HIDDEN, 0, count)) {
        return -1;
    }
    copy = [command blitCommandEncoder];
    if (!copy) {
        return -1;
    }
    [copy copyFromBuffer:b[METAL_HIDDEN] sourceOffset:0 toBuffer:b[METAL_X]
        destinationOffset:0 size:count * LUNELETTE_MODEL_HIDDEN * sizeof(float)];
    [copy endEncoding];
    return 0;
}

static id<MTLComputeCommandEncoder> ensure_encoder(id<MTLCommandBuffer> command,
    id<MTLComputeCommandEncoder> __strong *slot)
{
    if (!*slot) {
        *slot = [command computeCommandEncoder];
    }
    return *slot;
}

static int encode_compact_projection(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    id<MTLComputeCommandEncoder> __strong *enc_slot, size_t weight, int input, int output,
    uint32_t rows, uint32_t cols, size_t count, bool cast_input)
{
    id<MTLComputeCommandEncoder> enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    if (count > 1 && owner->prefill_mode == LUNELETTE_METAL_PREFILL_MPS) {
        if (cast_input) {
            encode_cast_f16(owner, enc, input, (uint32_t)(count * cols));
        }
        encode_convert_fp8_f16(owner, enc, owner->weights[weight], rows, cols);
        [enc endEncoding];
        *enc_slot = nil;
        if (lunelette_metal_mps_project(owner, command, weight) != 0) {
            return -1;
        }
        enc = ensure_encoder(command, enc_slot);
        if (!enc) {
            return -1;
        }
        encode_scale_f32(owner, enc, output, owner->scales[weight], (uint32_t)(count * rows));
        return 0;
    }
    encode_project_fp8_fast(owner, enc, weight, input, output, rows, cols, count);
    return 0;
}

static int encode_layer_fast(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    id<MTLComputeCommandEncoder> __strong *enc_slot, size_t layer, size_t count)
{
    size_t weight = 2 + layer * LUNELETTE_MODEL_BLOCK_WEIGHTS;
    id<MTLBuffer> __strong *b = owner->buffers;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    encode_compute_op(owner, enc, METAL_NORM, owner->weights[weight],
        b[METAL_X], b[METAL_INPUT_NORM], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);

    if (encode_compact_projection(owner, command, enc_slot, weight + 1, METAL_INPUT_NORM,
            METAL_Q, LUNELETTE_MODEL_QUERY, LUNELETTE_MODEL_HIDDEN, count, true) ||
        encode_compact_projection(owner, command, enc_slot, weight + 2, METAL_INPUT_NORM,
            METAL_K, LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count, false) ||
        encode_compact_projection(owner, command, enc_slot, weight + 3, METAL_INPUT_NORM,
            METAL_V, LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count, false)) {
        return -1;
    }

    enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    encode_compute_op(owner, enc, METAL_ROPE, b[METAL_Q], b[METAL_COS],
        b[METAL_ROTATED_Q], LUNELETTE_MODEL_QUERY, (uint32_t)count, 1, count, 0);

    /* Fused K-RoPE + KV cache append (no blit encoder). */
    {
        id<MTLComputePipelineState> pipe = owner->pipelines[METAL_ROPE_KV];
        uint32_t dims[4] = {LUNELETTE_MODEL_KV, (uint32_t)count, 0, (uint32_t)owner->length};
        [enc setComputePipelineState:pipe];
        [enc setBuffer:b[METAL_K] offset:0 atIndex:0];
        [enc setBuffer:b[METAL_COS] offset:0 atIndex:1];
        [enc setBuffer:owner->keys[layer] offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof dims atIndex:3];
        [enc setBuffer:b[METAL_SIN] offset:0 atIndex:4];
        [enc setBuffer:b[METAL_V] offset:0 atIndex:5];
        [enc setBuffer:owner->values[layer] offset:0 atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)LUNELETTE_MODEL_KV * count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipe.maxTotalThreadsPerThreadgroup < 256 ?
                pipe.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
    }

    /* GQA-aware online-softmax FlashAttention (zero METAL_SCORE traffic). */
    {
        id<MTLComputePipelineState> pipe = owner->pipelines[METAL_ATTN_FUSED];
        uint32_t dims[4] = {(uint32_t)count, 0, 0, (uint32_t)owner->length};
        [enc setComputePipelineState:pipe];
        [enc setBuffer:b[METAL_ROTATED_Q] offset:0 atIndex:0];
        [enc setBuffer:owner->keys[layer] offset:0 atIndex:1];
        [enc setBuffer:b[METAL_ATTENTION] offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof dims atIndex:3];
        [enc setBuffer:owner->values[layer] offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(count * LUNELETTE_MODEL_KV_HEADS, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (encode_compact_projection(owner, command, enc_slot, weight + 4, METAL_ATTENTION,
            METAL_O, LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_QUERY, count, true)) {
        return -1;
    }

    enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_X], b[METAL_O], b[METAL_RESIDUAL],
        (uint32_t)(count * LUNELETTE_MODEL_HIDDEN), 0, 0, count, 0);
    encode_compute_op(owner, enc, METAL_NORM, owner->weights[weight + 5],
        b[METAL_RESIDUAL], b[METAL_POST_NORM], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);

    if (encode_compact_projection(owner, command, enc_slot, weight + 6, METAL_POST_NORM,
            METAL_GATE, LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count, true) ||
        encode_compact_projection(owner, command, enc_slot, weight + 7, METAL_POST_NORM,
            METAL_UP, LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count, false)) {
        return -1;
    }
    enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    /* Fused SiLU(gate) * up with fast math. */
    encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_GATE], b[METAL_UP], b[METAL_GATED],
        (uint32_t)(count * LUNELETTE_MODEL_INNER), 3, 0, count, 0);

    if (encode_compact_projection(owner, command, enc_slot, weight + 8, METAL_GATED,
            METAL_DOWN, LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_INNER, count, true)) {
        return -1;
    }

    enc = ensure_encoder(command, enc_slot);
    if (!enc) {
        return -1;
    }
    /* Residual 2 written directly into METAL_X (no blit encoder). */
    encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_RESIDUAL], b[METAL_DOWN], b[METAL_X],
        (uint32_t)(count * LUNELETTE_MODEL_HIDDEN), 0, 0, count, 0);
    return 0;
}

static void encode_project_fp8_batch(LuneletteMetalOwner *owner,
    id<MTLComputeCommandEncoder> encoder, size_t weight, int input, int output,
    uint32_t rows, uint32_t cols, size_t count)
{
    id<MTLComputePipelineState> pipeline = owner->pipelines[METAL_PROJECT_FP8_BATCH];
    uint32_t dims[4] = {rows, cols, (uint32_t)count, 0};
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:owner->weights[weight] offset:0 atIndex:0];
    [encoder setBuffer:owner->buffers[input] offset:0 atIndex:1];
    [encoder setBuffer:owner->buffers[output] offset:0 atIndex:2];
    [encoder setBytes:dims length:sizeof dims atIndex:3];
    [encoder setBytes:&owner->scales[weight] length:sizeof(float) atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + 3) / 4, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int lunelette_metal_encode_verify(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    size_t count, char *error, size_t capacity)
{
    if (!owner || !command || !count || count > 8 || count > owner->limits.block ||
        count > owner->limits.context || owner->length > owner->limits.context - count ||
        !metal_strategy_is_compact(owner->memory.strategy) ||
        owner->buffers[METAL_ACT_F16].length < count * LUNELETTE_MODEL_VOCAB * sizeof(float)) {
        snprintf(error, capacity, "Metal verify encode requires compact strategy and 1..8 tokens");
        return -1;
    }
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!enc) {
        snprintf(error, capacity, "Metal verify encoder creation failed; reset required");
        return -1;
    }
    id<MTLBuffer> __strong *b = owner->buffers;
    for (size_t layer = 0; layer < LUNELETTE_MODEL_LAYERS; layer++) {
        size_t weight = 2 + layer * LUNELETTE_MODEL_BLOCK_WEIGHTS;
        encode_compute_op(owner, enc, METAL_NORM, owner->weights[weight],
            b[METAL_X], b[METAL_INPUT_NORM], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);
        encode_project_fp8_batch(owner, enc, weight + 1, METAL_INPUT_NORM, METAL_Q,
            LUNELETTE_MODEL_QUERY, LUNELETTE_MODEL_HIDDEN, count);
        encode_project_fp8_batch(owner, enc, weight + 2, METAL_INPUT_NORM, METAL_K,
            LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count);
        encode_project_fp8_batch(owner, enc, weight + 3, METAL_INPUT_NORM, METAL_V,
            LUNELETTE_MODEL_KV, LUNELETTE_MODEL_HIDDEN, count);
        encode_compute_op(owner, enc, METAL_ROPE, b[METAL_Q], b[METAL_COS],
            b[METAL_ROTATED_Q], LUNELETTE_MODEL_QUERY, (uint32_t)count, 1, count, 0);
        {
            id<MTLComputePipelineState> pipe = owner->pipelines[METAL_ROPE_KV];
            uint32_t dims[4] = {LUNELETTE_MODEL_KV, (uint32_t)count, 0, (uint32_t)owner->length};
            [enc setComputePipelineState:pipe];
            [enc setBuffer:b[METAL_K] offset:0 atIndex:0];
            [enc setBuffer:b[METAL_COS] offset:0 atIndex:1];
            [enc setBuffer:owner->keys[layer] offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof dims atIndex:3];
            [enc setBuffer:b[METAL_SIN] offset:0 atIndex:4];
            [enc setBuffer:b[METAL_V] offset:0 atIndex:5];
            [enc setBuffer:owner->values[layer] offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)LUNELETTE_MODEL_KV * count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pipe.maxTotalThreadsPerThreadgroup < 256 ?
                    pipe.maxTotalThreadsPerThreadgroup : 256, 1, 1)];
        }
        {
            id<MTLComputePipelineState> pipe = owner->pipelines[METAL_ATTN_FUSED];
            uint32_t dims[4] = {(uint32_t)count, 0, 0, (uint32_t)owner->length};
            [enc setComputePipelineState:pipe];
            [enc setBuffer:b[METAL_ROTATED_Q] offset:0 atIndex:0];
            [enc setBuffer:owner->keys[layer] offset:0 atIndex:1];
            [enc setBuffer:b[METAL_ATTENTION] offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof dims atIndex:3];
            [enc setBuffer:owner->values[layer] offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(count * LUNELETTE_MODEL_KV_HEADS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        encode_project_fp8_batch(owner, enc, weight + 4, METAL_ATTENTION, METAL_O,
            LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_QUERY, count);
        encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_X], b[METAL_O], b[METAL_RESIDUAL],
            (uint32_t)(count * LUNELETTE_MODEL_HIDDEN), 0, 0, count, 0);
        encode_compute_op(owner, enc, METAL_NORM, owner->weights[weight + 5],
            b[METAL_RESIDUAL], b[METAL_POST_NORM], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);
        encode_project_fp8_batch(owner, enc, weight + 6, METAL_POST_NORM, METAL_GATE,
            LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count);
        encode_project_fp8_batch(owner, enc, weight + 7, METAL_POST_NORM, METAL_UP,
            LUNELETTE_MODEL_INNER, LUNELETTE_MODEL_HIDDEN, count);
        encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_GATE], b[METAL_UP], b[METAL_GATED],
            (uint32_t)(count * LUNELETTE_MODEL_INNER), 3, 0, count, 0);
        encode_project_fp8_batch(owner, enc, weight + 8, METAL_GATED, METAL_DOWN,
            LUNELETTE_MODEL_HIDDEN, LUNELETTE_MODEL_INNER, count);
        encode_compute_op(owner, enc, METAL_ELEMENT_FAST, b[METAL_RESIDUAL], b[METAL_DOWN], b[METAL_X],
            (uint32_t)(count * LUNELETTE_MODEL_HIDDEN), 0, 0, count, 0);
    }
    encode_compute_op(owner, enc, METAL_NORM, owner->weights[1],
        b[METAL_X], b[METAL_FINAL], LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);
    {
        id<MTLComputePipelineState> pipe = owner->pipelines[METAL_PROJECT_BF16_BATCH];
        uint32_t dims[4] = {LUNELETTE_MODEL_VOCAB, LUNELETTE_MODEL_HIDDEN, (uint32_t)count, 0};
        [enc setComputePipelineState:pipe];
        [enc setBuffer:owner->weights[0] offset:0 atIndex:0];
        [enc setBuffer:b[METAL_FINAL] offset:0 atIndex:1];
        [enc setBuffer:b[METAL_ACT_F16] offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof dims atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((LUNELETTE_MODEL_VOCAB + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    return 0;
}

int lunelette_metal_encode(LuneletteMetalOwner *owner, id<MTLCommandBuffer> command,
    size_t count, char *error, size_t capacity)
{
    if (!owner || !command || !count || count > owner->limits.block ||
        count > owner->limits.context || owner->length > owner->limits.context - count) {
        snprintf(error, capacity, "Metal encode exceeds configured block/context");
        return -1;
    }
    if (metal_strategy_is_compact(owner->memory.strategy)) {
        id<MTLComputeCommandEncoder> enc = nil;
        for (size_t layer = 0; layer < LUNELETTE_MODEL_LAYERS; layer++) {
            if (encode_layer_fast(owner, command, &enc, layer, count) != 0) {
                if (enc) {
                    [enc endEncoding];
                }
                snprintf(error, capacity, "Metal encoder creation failed in layer %zu; reset required",
                    layer);
                return -1;
            }
        }
        if (!enc) {
            enc = [command computeCommandEncoder];
            if (!enc) {
                snprintf(error, capacity, "Metal final encoder creation failed; reset required");
                return -1;
            }
        }
        encode_compute_op(owner, enc, METAL_NORM, owner->weights[1],
            owner->buffers[METAL_X], owner->buffers[METAL_FINAL],
            LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0);
        encode_compute_op(owner, enc, METAL_PROJECT_BF16_FAST, owner->weights[0],
            owner->buffers[METAL_FINAL], owner->buffers[METAL_LOGITS],
            LUNELETTE_MODEL_VOCAB, LUNELETTE_MODEL_HIDDEN, 1, 1,
            (count - 1) * LUNELETTE_MODEL_HIDDEN * sizeof(float));
        [enc endEncoding];
        return 0;
    }
    for (size_t layer = 0; layer < LUNELETTE_MODEL_LAYERS; layer++) {
        if (encode_layer(owner, command, layer, count) != 0) {
            snprintf(error, capacity, "Metal encoder creation failed in layer %zu; reset required",
                layer);
            return -1;
        }
    }
    if (lunelette_metal_encode_operator(owner, command, METAL_NORM, owner->weights[1],
            owner->buffers[METAL_X], owner->buffers[METAL_FINAL],
            LUNELETTE_MODEL_HIDDEN, 0, 0, count, 0) ||
        lunelette_metal_encode_operator(owner, command, METAL_PROJECT, owner->weights[0],
            owner->buffers[METAL_FINAL], owner->buffers[METAL_LOGITS],
            LUNELETTE_MODEL_VOCAB, LUNELETTE_MODEL_HIDDEN, 1, 1,
            (count - 1) * LUNELETTE_MODEL_HIDDEN * sizeof(float))) {
        snprintf(error, capacity, "Metal final encoder creation failed; reset required");
        return -1;
    }
    return 0;
}
