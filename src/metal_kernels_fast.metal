#include <metal_stdlib>
using namespace metal;

/* Fast-path compact inference kernels (compiled with MTLMathModeFast).
 * Frozen bitwise-pinned reference kernels remain in src/metal_kernels.metal. */

constant float fp8_values[256] = {
    0x0p+0f, 0x1p-9f, 0x1p-8f, 0x1.8p-8f, 0x1p-7f, 0x1.4p-7f, 0x1.8p-7f, 0x1.cp-7f,
    0x1p-6f, 0x1.2p-6f, 0x1.4p-6f, 0x1.6p-6f, 0x1.8p-6f, 0x1.ap-6f, 0x1.cp-6f, 0x1.ep-6f,
    0x1p-5f, 0x1.2p-5f, 0x1.4p-5f, 0x1.6p-5f, 0x1.8p-5f, 0x1.ap-5f, 0x1.cp-5f, 0x1.ep-5f,
    0x1p-4f, 0x1.2p-4f, 0x1.4p-4f, 0x1.6p-4f, 0x1.8p-4f, 0x1.ap-4f, 0x1.cp-4f, 0x1.ep-4f,
    0x1p-3f, 0x1.2p-3f, 0x1.4p-3f, 0x1.6p-3f, 0x1.8p-3f, 0x1.ap-3f, 0x1.cp-3f, 0x1.ep-3f,
    0x1p-2f, 0x1.2p-2f, 0x1.4p-2f, 0x1.6p-2f, 0x1.8p-2f, 0x1.ap-2f, 0x1.cp-2f, 0x1.ep-2f,
    0x1p-1f, 0x1.2p-1f, 0x1.4p-1f, 0x1.6p-1f, 0x1.8p-1f, 0x1.ap-1f, 0x1.cp-1f, 0x1.ep-1f,
    0x1p+0f, 0x1.2p+0f, 0x1.4p+0f, 0x1.6p+0f, 0x1.8p+0f, 0x1.ap+0f, 0x1.cp+0f, 0x1.ep+0f,
    0x1p+1f, 0x1.2p+1f, 0x1.4p+1f, 0x1.6p+1f, 0x1.8p+1f, 0x1.ap+1f, 0x1.cp+1f, 0x1.ep+1f,
    0x1p+2f, 0x1.2p+2f, 0x1.4p+2f, 0x1.6p+2f, 0x1.8p+2f, 0x1.ap+2f, 0x1.cp+2f, 0x1.ep+2f,
    0x1p+3f, 0x1.2p+3f, 0x1.4p+3f, 0x1.6p+3f, 0x1.8p+3f, 0x1.ap+3f, 0x1.cp+3f, 0x1.ep+3f,
    0x1p+4f, 0x1.2p+4f, 0x1.4p+4f, 0x1.6p+4f, 0x1.8p+4f, 0x1.ap+4f, 0x1.cp+4f, 0x1.ep+4f,
    0x1p+5f, 0x1.2p+5f, 0x1.4p+5f, 0x1.6p+5f, 0x1.8p+5f, 0x1.ap+5f, 0x1.cp+5f, 0x1.ep+5f,
    0x1p+6f, 0x1.2p+6f, 0x1.4p+6f, 0x1.6p+6f, 0x1.8p+6f, 0x1.ap+6f, 0x1.cp+6f, 0x1.ep+6f,
    0x1p+7f, 0x1.2p+7f, 0x1.4p+7f, 0x1.6p+7f, 0x1.8p+7f, 0x1.ap+7f, 0x1.cp+7f, 0x1.ep+7f,
    0x1p+8f, 0x1.2p+8f, 0x1.4p+8f, 0x1.6p+8f, 0x1.8p+8f, 0x1.ap+8f, 0x1.cp+8f, 0.0f,
    -0x0p+0f, -0x1p-9f, -0x1p-8f, -0x1.8p-8f, -0x1p-7f, -0x1.4p-7f, -0x1.8p-7f, -0x1.cp-7f,
    -0x1p-6f, -0x1.2p-6f, -0x1.4p-6f, -0x1.6p-6f, -0x1.8p-6f, -0x1.ap-6f, -0x1.cp-6f, -0x1.ep-6f,
    -0x1p-5f, -0x1.2p-5f, -0x1.4p-5f, -0x1.6p-5f, -0x1.8p-5f, -0x1.ap-5f, -0x1.cp-5f, -0x1.ep-5f,
    -0x1p-4f, -0x1.2p-4f, -0x1.4p-4f, -0x1.6p-4f, -0x1.8p-4f, -0x1.ap-4f, -0x1.cp-4f, -0x1.ep-4f,
    -0x1p-3f, -0x1.2p-3f, -0x1.4p-3f, -0x1.6p-3f, -0x1.8p-3f, -0x1.ap-3f, -0x1.cp-3f, -0x1.ep-3f,
    -0x1p-2f, -0x1.2p-2f, -0x1.4p-2f, -0x1.6p-2f, -0x1.8p-2f, -0x1.ap-2f, -0x1.cp-2f, -0x1.ep-2f,
    -0x1p-1f, -0x1.2p-1f, -0x1.4p-1f, -0x1.6p-1f, -0x1.8p-1f, -0x1.ap-1f, -0x1.cp-1f, -0x1.ep-1f,
    -0x1p+0f, -0x1.2p+0f, -0x1.4p+0f, -0x1.6p+0f, -0x1.8p+0f, -0x1.ap+0f, -0x1.cp+0f, -0x1.ep+0f,
    -0x1p+1f, -0x1.2p+1f, -0x1.4p+1f, -0x1.6p+1f, -0x1.8p+1f, -0x1.ap+1f, -0x1.cp+1f, -0x1.ep+1f,
    -0x1p+2f, -0x1.2p+2f, -0x1.4p+2f, -0x1.6p+2f, -0x1.8p+2f, -0x1.ap+2f, -0x1.cp+2f, -0x1.ep+2f,
    -0x1p+3f, -0x1.2p+3f, -0x1.4p+3f, -0x1.6p+3f, -0x1.8p+3f, -0x1.ap+3f, -0x1.cp+3f, -0x1.ep+3f,
    -0x1p+4f, -0x1.2p+4f, -0x1.4p+4f, -0x1.6p+4f, -0x1.8p+4f, -0x1.ap+4f, -0x1.cp+4f, -0x1.ep+4f,
    -0x1p+5f, -0x1.2p+5f, -0x1.4p+5f, -0x1.6p+5f, -0x1.8p+5f, -0x1.ap+5f, -0x1.cp+5f, -0x1.ep+5f,
    -0x1p+6f, -0x1.2p+6f, -0x1.4p+6f, -0x1.6p+6f, -0x1.8p+6f, -0x1.ap+6f, -0x1.cp+6f, -0x1.ep+6f,
    -0x1p+7f, -0x1.2p+7f, -0x1.4p+7f, -0x1.6p+7f, -0x1.8p+7f, -0x1.ap+7f, -0x1.cp+7f, -0x1.ep+7f,
    -0x1p+8f, -0x1.2p+8f, -0x1.4p+8f, -0x1.6p+8f, -0x1.8p+8f, -0x1.ap+8f, -0x1.cp+8f, 0.0f,
};

/* All 254 finite E4M3FN values (range [2^-9, 448], 3-bit mantissa) are exact in IEEE FP16. */
constant half fp8_values_half[256] = {
    0x0p+0h, 0x1p-9h, 0x1p-8h, 0x1.8p-8h, 0x1p-7h, 0x1.4p-7h, 0x1.8p-7h, 0x1.cp-7h,
    0x1p-6h, 0x1.2p-6h, 0x1.4p-6h, 0x1.6p-6h, 0x1.8p-6h, 0x1.ap-6h, 0x1.cp-6h, 0x1.ep-6h,
    0x1p-5h, 0x1.2p-5h, 0x1.4p-5h, 0x1.6p-5h, 0x1.8p-5h, 0x1.ap-5h, 0x1.cp-5h, 0x1.ep-5h,
    0x1p-4h, 0x1.2p-4h, 0x1.4p-4h, 0x1.6p-4h, 0x1.8p-4h, 0x1.ap-4h, 0x1.cp-4h, 0x1.ep-4h,
    0x1p-3h, 0x1.2p-3h, 0x1.4p-3h, 0x1.6p-3h, 0x1.8p-3h, 0x1.ap-3h, 0x1.cp-3h, 0x1.ep-3h,
    0x1p-2h, 0x1.2p-2h, 0x1.4p-2h, 0x1.6p-2h, 0x1.8p-2h, 0x1.ap-2h, 0x1.cp-2h, 0x1.ep-2h,
    0x1p-1h, 0x1.2p-1h, 0x1.4p-1h, 0x1.6p-1h, 0x1.8p-1h, 0x1.ap-1h, 0x1.cp-1h, 0x1.ep-1h,
    0x1p+0h, 0x1.2p+0h, 0x1.4p+0h, 0x1.6p+0h, 0x1.8p+0h, 0x1.ap+0h, 0x1.cp+0h, 0x1.ep+0h,
    0x1p+1h, 0x1.2p+1h, 0x1.4p+1h, 0x1.6p+1h, 0x1.8p+1h, 0x1.ap+1h, 0x1.cp+1h, 0x1.ep+1h,
    0x1p+2h, 0x1.2p+2h, 0x1.4p+2h, 0x1.6p+2h, 0x1.8p+2h, 0x1.ap+2h, 0x1.cp+2h, 0x1.ep+2h,
    0x1p+3h, 0x1.2p+3h, 0x1.4p+3h, 0x1.6p+3h, 0x1.8p+3h, 0x1.ap+3h, 0x1.cp+3h, 0x1.ep+3h,
    0x1p+4h, 0x1.2p+4h, 0x1.4p+4h, 0x1.6p+4h, 0x1.8p+4h, 0x1.ap+4h, 0x1.cp+4h, 0x1.ep+4h,
    0x1p+5h, 0x1.2p+5h, 0x1.4p+5h, 0x1.6p+5h, 0x1.8p+5h, 0x1.ap+5h, 0x1.cp+5h, 0x1.ep+5h,
    0x1p+6h, 0x1.2p+6h, 0x1.4p+6h, 0x1.6p+6h, 0x1.8p+6h, 0x1.ap+6h, 0x1.cp+6h, 0x1.ep+6h,
    0x1p+7h, 0x1.2p+7h, 0x1.4p+7h, 0x1.6p+7h, 0x1.8p+7h, 0x1.ap+7h, 0x1.cp+7h, 0x1.ep+7h,
    0x1p+8h, 0x1.2p+8h, 0x1.4p+8h, 0x1.6p+8h, 0x1.8p+8h, 0x1.ap+8h, 0x1.cp+8h, 0.0h,
    -0x0p+0h, -0x1p-9h, -0x1p-8h, -0x1.8p-8h, -0x1p-7h, -0x1.4p-7h, -0x1.8p-7h, -0x1.cp-7h,
    -0x1p-6h, -0x1.2p-6h, -0x1.4p-6h, -0x1.6p-6h, -0x1.8p-6h, -0x1.ap-6h, -0x1.cp-6h, -0x1.ep-6h,
    -0x1p-5h, -0x1.2p-5h, -0x1.4p-5h, -0x1.6p-5h, -0x1.8p-5h, -0x1.ap-5h, -0x1.cp-5h, -0x1.ep-5h,
    -0x1p-4h, -0x1.2p-4h, -0x1.4p-4h, -0x1.6p-4h, -0x1.8p-4h, -0x1.ap-4h, -0x1.cp-4h, -0x1.ep-4h,
    -0x1p-3h, -0x1.2p-3h, -0x1.4p-3h, -0x1.6p-3h, -0x1.8p-3h, -0x1.ap-3h, -0x1.cp-3h, -0x1.ep-3h,
    -0x1p-2h, -0x1.2p-2h, -0x1.4p-2h, -0x1.6p-2h, -0x1.8p-2h, -0x1.ap-2h, -0x1.cp-2h, -0x1.ep-2h,
    -0x1p-1h, -0x1.2p-1h, -0x1.4p-1h, -0x1.6p-1h, -0x1.8p-1h, -0x1.ap-1h, -0x1.cp-1h, -0x1.ep-1h,
    -0x1p+0h, -0x1.2p+0h, -0x1.4p+0h, -0x1.6p+0h, -0x1.8p+0h, -0x1.ap+0h, -0x1.cp+0h, -0x1.ep+0h,
    -0x1p+1h, -0x1.2p+1h, -0x1.4p+1h, -0x1.6p+1h, -0x1.8p+1h, -0x1.ap+1h, -0x1.cp+1h, -0x1.ep+1h,
    -0x1p+2h, -0x1.2p+2h, -0x1.4p+2h, -0x1.6p+2h, -0x1.8p+2h, -0x1.ap+2h, -0x1.cp+2h, -0x1.ep+2h,
    -0x1p+3h, -0x1.2p+3h, -0x1.4p+3h, -0x1.6p+3h, -0x1.8p+3h, -0x1.ap+3h, -0x1.cp+3h, -0x1.ep+3h,
    -0x1p+4h, -0x1.2p+4h, -0x1.4p+4h, -0x1.6p+4h, -0x1.8p+4h, -0x1.ap+4h, -0x1.cp+4h, -0x1.ep+4h,
    -0x1p+5h, -0x1.2p+5h, -0x1.4p+5h, -0x1.6p+5h, -0x1.8p+5h, -0x1.ap+5h, -0x1.cp+5h, -0x1.ep+5h,
    -0x1p+6h, -0x1.2p+6h, -0x1.4p+6h, -0x1.6p+6h, -0x1.8p+6h, -0x1.ap+6h, -0x1.cp+6h, -0x1.ep+6h,
    -0x1p+7h, -0x1.2p+7h, -0x1.4p+7h, -0x1.6p+7h, -0x1.8p+7h, -0x1.ap+7h, -0x1.cp+7h, -0x1.ep+7h,
    -0x1p+8h, -0x1.2p+8h, -0x1.4p+8h, -0x1.6p+8h, -0x1.8p+8h, -0x1.ap+8h, -0x1.cp+8h, 0.0h,
};

// modes: 0=residual add, 3=fused SiLU(first)*second.
kernel void element_fast(device const float *first [[buffer(0)]],
    device const float *second [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], uint index [[thread_position_in_grid]])
{
    if (index >= dims.x) {
        return;
    }
    float value = first[index];
    if (dims.y == 0) {
        output[index] = value + second[index];
    } else {
        output[index] = (value / (1.0f + exp(-value))) * second[index];
    }
}

// Vectorized unscaled FP8 -> exact FP16 staging for MPS Float16->Float32 matmul.
kernel void convert_fp8_f16(device const uchar *packed [[buffer(0)]],
    device half *stage [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    uint total = dims.x * dims.y;
    uint base = index * 4;
    if (base + 4 <= total) {
        uchar4 b = ((device const uchar4 *)packed)[index];
        ((device half4 *)stage)[index] = half4(
            fp8_values_half[b.x], fp8_values_half[b.y],
            fp8_values_half[b.z], fp8_values_half[b.w]);
    } else {
        for (uint i = base; i < total; i++) {
            stage[i] = fp8_values_half[packed[i]];
        }
    }
}

// Vectorized FP32 -> FP16 activation cast for MPS Float16->Float32 matmul.
kernel void cast_f32_to_f16(device const float *input [[buffer(0)]],
    device half *output [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    uint total = dims.x;
    uint base = index * 4;
    if (base + 4 <= total) {
        ((device half4 *)output)[index] = half4(((device const float4 *)input)[index]);
    } else {
        for (uint i = base; i < total; i++) {
            output[i] = half(input[i]);
        }
    }
}

// Vectorized in-place FP32 scalar multiply after shared alpha=1.0 MPS matmul.
kernel void scale_f32(device float *data [[buffer(0)]],
    constant float *scale [[buffer(1)]], constant uint4 &dims [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    uint total = dims.x;
    uint base = index * 4;
    float sc = scale[0];
    if (base + 4 <= total) {
        ((device float4 *)data)[index] *= sc;
    } else {
        for (uint i = base; i < total; i++) {
            data[i] *= sc;
        }
    }
}

// Vectorized FP8 GEMV: 4 SIMDgroups/TG, 2 rows/SIMDgroup, explicit FMA, factored scale.
kernel void project_fp8_fast(device const uchar *packed [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], constant float *scale [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rows = dims.x;
    uint cols = dims.y;
    uint token = tg_id.y;
    uint base_row = (tg_id.x * 4 + sg_id) * 2;
    if (base_row >= rows) {
        return;
    }
    bool has_row1 = (base_row + 1) < rows;
    device const uchar *r0 = packed + (size_t)base_row * cols;
    device const uchar *r1 = has_row1 ? packed + (size_t)(base_row + 1) * cols : r0;
    device const float *x = input + (size_t)token * cols;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if ((cols & 7u) == 0) {
        uint cols4 = cols >> 2;
        device const uchar4 *w0 = (device const uchar4 *)r0;
        device const uchar4 *w1 = (device const uchar4 *)r1;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < cols4; c += 64) {
            float4 xv0 = x4[c];
            uchar4 b0 = w0[c];
            acc0 = fma(float4(fp8_values[b0.x], fp8_values[b0.y],
                fp8_values[b0.z], fp8_values[b0.w]), xv0, acc0);
            if (has_row1) {
                uchar4 b1 = w1[c];
                acc1 = fma(float4(fp8_values[b1.x], fp8_values[b1.y],
                    fp8_values[b1.z], fp8_values[b1.w]), xv0, acc1);
            }
            uint c2 = c + 32;
            if (c2 < cols4) {
                float4 xv1 = x4[c2];
                uchar4 b0b = w0[c2];
                acc0 = fma(float4(fp8_values[b0b.x], fp8_values[b0b.y],
                    fp8_values[b0b.z], fp8_values[b0b.w]), xv1, acc0);
                if (has_row1) {
                    uchar4 b1b = w1[c2];
                    acc1 = fma(float4(fp8_values[b1b.x], fp8_values[b1b.y],
                        fp8_values[b1b.z], fp8_values[b1b.w]), xv1, acc1);
                }
            }
        }
    } else {
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint c = lane; c < cols; c += 32) {
            float xv = x[c];
            s0 = fma(fp8_values[r0[c]], xv, s0);
            if (has_row1) {
                s1 = fma(fp8_values[r1[c]], xv, s1);
            }
        }
        acc0.x = s0;
        acc1.x = s1;
    }
    float sc = scale[0];
    float sum0 = simd_sum((acc0.x + acc0.y) + (acc0.z + acc0.w)) * sc;
    if (lane == 0) {
        output[(size_t)token * rows + base_row] = sum0;
    }
    if (has_row1) {
        float sum1 = simd_sum((acc1.x + acc1.y) + (acc1.z + acc1.w)) * sc;
        if (lane == 0) {
            output[(size_t)token * rows + base_row + 1] = sum1;
        }
    }
}

// Batched FP8 GEMV for speculative verification (1 <= count <= 8): reads each weight
// matrix ONCE from DRAM and keeps all accumulators in registers (no dynamic array spill).
kernel void project_fp8_batch(device const uchar *packed [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], constant float *scale [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rows = dims.x;
    uint cols = dims.y;
    uint count = dims.z;
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) {
        return;
    }
    uint cols4 = cols >> 2;
    device const uchar4 *w4 = (device const uchar4 *)(packed + (size_t)row * cols);
    device const float4 *x4 = (device const float4 *)input;

    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint c = lane; c < cols4; c += 32) {
        uchar4 b = w4[c];
        float4 fw = float4(fp8_values[b.x], fp8_values[b.y],
            fp8_values[b.z], fp8_values[b.w]);
        a0 = fma(fw, x4[c], a0);
        if (count > 1) a1 = fma(fw, x4[(size_t)1 * cols4 + c], a1);
        if (count > 2) a2 = fma(fw, x4[(size_t)2 * cols4 + c], a2);
        if (count > 3) a3 = fma(fw, x4[(size_t)3 * cols4 + c], a3);
        if (count > 4) a4 = fma(fw, x4[(size_t)4 * cols4 + c], a4);
        if (count > 5) a5 = fma(fw, x4[(size_t)5 * cols4 + c], a5);
        if (count > 6) a6 = fma(fw, x4[(size_t)6 * cols4 + c], a6);
        if (count > 7) a7 = fma(fw, x4[(size_t)7 * cols4 + c], a7);
    }
    float sc = scale[0];
    float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w)) * sc;
    if (lane == 0) output[row] = s0;
    if (count > 1) { float s = simd_sum((a1.x + a1.y) + (a1.z + a1.w)) * sc; if (lane == 0) output[(size_t)1 * rows + row] = s; }
    if (count > 2) { float s = simd_sum((a2.x + a2.y) + (a2.z + a2.w)) * sc; if (lane == 0) output[(size_t)2 * rows + row] = s; }
    if (count > 3) { float s = simd_sum((a3.x + a3.y) + (a3.z + a3.w)) * sc; if (lane == 0) output[(size_t)3 * rows + row] = s; }
    if (count > 4) { float s = simd_sum((a4.x + a4.y) + (a4.z + a4.w)) * sc; if (lane == 0) output[(size_t)4 * rows + row] = s; }
    if (count > 5) { float s = simd_sum((a5.x + a5.y) + (a5.z + a5.w)) * sc; if (lane == 0) output[(size_t)5 * rows + row] = s; }
    if (count > 6) { float s = simd_sum((a6.x + a6.y) + (a6.z + a6.w)) * sc; if (lane == 0) output[(size_t)6 * rows + row] = s; }
    if (count > 7) { float s = simd_sum((a7.x + a7.y) + (a7.z + a7.w)) * sc; if (lane == 0) output[(size_t)7 * rows + row] = s; }
}

// Batched BF16 tied-head GEMV for speculative verification (1 <= count <= 8):
// reads the 805 MiB BF16 head ONCE with register-resident accumulators.
kernel void project_bf16_batch(device const ushort *weights [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rows = dims.x;
    uint cols = dims.y;
    uint count = dims.z;
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) {
        return;
    }
    uint cols4 = cols >> 2;
    device const ushort4 *w4 = (device const ushort4 *)(weights + (size_t)row * cols);
    device const float4 *x4 = (device const float4 *)input;

    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint c = lane; c < cols4; c += 32) {
        float4 fw = as_type<float4>(uint4(w4[c]) << 16);
        a0 = fma(fw, x4[c], a0);
        if (count > 1) a1 = fma(fw, x4[(size_t)1 * cols4 + c], a1);
        if (count > 2) a2 = fma(fw, x4[(size_t)2 * cols4 + c], a2);
        if (count > 3) a3 = fma(fw, x4[(size_t)3 * cols4 + c], a3);
        if (count > 4) a4 = fma(fw, x4[(size_t)4 * cols4 + c], a4);
        if (count > 5) a5 = fma(fw, x4[(size_t)5 * cols4 + c], a5);
        if (count > 6) a6 = fma(fw, x4[(size_t)6 * cols4 + c], a6);
        if (count > 7) a7 = fma(fw, x4[(size_t)7 * cols4 + c], a7);
    }
    float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
    if (lane == 0) output[row] = s0;
    if (count > 1) { float s = simd_sum((a1.x + a1.y) + (a1.z + a1.w)); if (lane == 0) output[(size_t)1 * rows + row] = s; }
    if (count > 2) { float s = simd_sum((a2.x + a2.y) + (a2.z + a2.w)); if (lane == 0) output[(size_t)2 * rows + row] = s; }
    if (count > 3) { float s = simd_sum((a3.x + a3.y) + (a3.z + a3.w)); if (lane == 0) output[(size_t)3 * rows + row] = s; }
    if (count > 4) { float s = simd_sum((a4.x + a4.y) + (a4.z + a4.w)); if (lane == 0) output[(size_t)4 * rows + row] = s; }
    if (count > 5) { float s = simd_sum((a5.x + a5.y) + (a5.z + a5.w)); if (lane == 0) output[(size_t)5 * rows + row] = s; }
    if (count > 6) { float s = simd_sum((a6.x + a6.y) + (a6.z + a6.w)); if (lane == 0) output[(size_t)6 * rows + row] = s; }
    if (count > 7) { float s = simd_sum((a7.x + a7.y) + (a7.z + a7.w)); if (lane == 0) output[(size_t)7 * rows + row] = s; }
}

// Vectorized BF16 GEMV for tied vocabulary head: 4 SIMDgroups/TG, 2 rows/SIMDgroup, FMA.
kernel void project_bf16_fast(device const ushort *weights [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint rows = dims.x;
    uint cols = dims.y;
    uint base_row = (tg_id * 4 + sg_id) * 2;
    if (base_row >= rows) {
        return;
    }
    bool has_row1 = (base_row + 1) < rows;
    device const ushort *r0 = weights + (size_t)base_row * cols;
    device const ushort *r1 = has_row1 ? weights + (size_t)(base_row + 1) * cols : r0;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if ((cols & 7u) == 0) {
        uint cols4 = cols >> 2;
        device const ushort4 *w0 = (device const ushort4 *)r0;
        device const ushort4 *w1 = (device const ushort4 *)r1;
        device const float4 *x4 = (device const float4 *)input;
        for (uint c = lane; c < cols4; c += 64) {
            float4 xv0 = x4[c];
            acc0 = fma(as_type<float4>(uint4(w0[c]) << 16), xv0, acc0);
            if (has_row1) {
                acc1 = fma(as_type<float4>(uint4(w1[c]) << 16), xv0, acc1);
            }
            uint c2 = c + 32;
            if (c2 < cols4) {
                float4 xv1 = x4[c2];
                acc0 = fma(as_type<float4>(uint4(w0[c2]) << 16), xv1, acc0);
                if (has_row1) {
                    acc1 = fma(as_type<float4>(uint4(w1[c2]) << 16), xv1, acc1);
                }
            }
        }
    } else {
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint c = lane; c < cols; c += 32) {
            float xv = input[c];
            s0 = fma(as_type<float>(uint(r0[c]) << 16), xv, s0);
            if (has_row1) {
                s1 = fma(as_type<float>(uint(r1[c]) << 16), xv, s1);
            }
        }
        acc0.x = s0;
        acc1.x = s1;
    }
    float sum0 = simd_sum((acc0.x + acc0.y) + (acc0.z + acc0.w));
    if (lane == 0) {
        output[base_row] = sum0;
    }
    if (has_row1) {
        float sum1 = simd_sum((acc1.x + acc1.y) + (acc1.z + acc1.w));
        if (lane == 0) {
            output[base_row + 1] = sum1;
        }
    }
}

// GQA-aware online-softmax FlashAttention reading FP16 KV cache (2x less KV bandwidth).
// Dot products, online softmax, and value accumulation remain in full FP32.
kernel void attn_fused(device const float *query [[buffer(0)]],
    device const half *keys [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], device const half *values [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint token = tg_id / 8;
    uint kv_head = tg_id % 8;
    uint head = kv_head * 4 + sg_id;
    uint max_pos = token + dims.w;

    float4 q = ((device const float4 *)(query + (size_t)token * 4096 + head * 128))[lane];
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    device const half4 *k_base = (device const half4 *)(keys + kv_head * 128);
    device const half4 *v_base = (device const half4 *)(values + kv_head * 128);

    for (uint pos = 0; pos <= max_pos; pos++) {
        float4 k = float4(k_base[(size_t)pos * 256 + lane]);
        float4 prod = q * k;
        float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w)) * 0.08838834764831845f;
        float m_new = max(m, dot);
        float alpha = exp(m - m_new);
        float p = exp(dot - m_new);
        l = fma(l, alpha, p);
        float4 v = float4(v_base[(size_t)pos * 256 + lane]);
        acc = fma(acc, float4(alpha), v * p);
        m = m_new;
    }
    ((device float4 *)(output + (size_t)token * 4096 + head * 128))[lane] = acc / l;
}

// Fused K-RoPE (FP32) + FP16 KV cache append: halves KV memory bandwidth for attention.
kernel void rope_kv(device const float *k_in [[buffer(0)]],
    device const float *cosine [[buffer(1)]], device half *keys_cache [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], device const float *sine [[buffer(4)]],
    device const float *v_in [[buffer(5)]], device half *values_cache [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    uint total = dims.x * dims.y;
    if (index >= total) {
        return;
    }
    uint token = index / 1024;
    uint column = index % 128;
    float rotated = column < 64 ? -k_in[index + 64] : k_in[index - 64];
    float k_rot = k_in[index] * cosine[token * 128 + column] +
        rotated * sine[token * 128 + column];
    size_t dst_index = (size_t)dims.w * 1024 + index;
    keys_cache[dst_index] = half(k_rot);
    values_cache[dst_index] = half(v_in[index]);
}
