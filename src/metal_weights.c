#include "metal_options.h"
#include "metal_plan.h"
#include "metal_weights.h"
#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

void lunelette_metal_weights_close(lunelette_metal_weights *weights)
{
    st_close(&weights->file);
    memset(weights, 0, sizeof *weights);
}

static int validate_weight(lunelette_metal_weights *weights, size_t index,
    const char *name, size_t rows, size_t cols, char *error, size_t capacity)
{
    const st_tensor *tensor = st_find(&weights->file, name);
    st_dtype dtype = cols && index != 0 ? ST_F8_E4M3 : ST_BF16;
    if (!tensor || tensor->dtype != dtype || tensor->rank != (cols ? 2u : 1u) ||
        tensor->shape[0] != rows || (cols && tensor->shape[1] != cols)) {
        if (cols) {
            snprintf(error, capacity, "Metal tensor %s: expected %s [%zu,%zu]", name,
                dtype == ST_BF16 ? "BF16" : "F8_E4M3", rows, cols);
        } else {
            snprintf(error, capacity, "Metal tensor %s: expected BF16 [%zu]", name, rows);
        }
        return -1;
    }
    if (dtype == ST_F8_E4M3) {
        const char *suffixes[] = {"weight_scale_inv", "activation_scale"};
        for (size_t i = 0; i < 2; i++) {
            char companion[ST_MAX_NAME];
            snprintf(companion, sizeof companion, "%.*s%s", (int)(strlen(name) - 6),
                name, suffixes[i]);
            const st_tensor *scale = st_find(&weights->file, companion);
            if (!scale || scale->dtype != ST_BF16 || scale->rank != 0 ||
                scale->end < scale->begin || scale->end - scale->begin != 2) {
                snprintf(error, capacity, "Metal scalar %s: expected BF16 rank0", companion);
                return -1;
            }
        }
    }
    size_t elements = rows * (cols ? cols : 1);
    weights->weights[index].scale = 1.0f;
    weights->weights[index].tensor = tensor;
    weights->weights[index].elements = elements;
    weights->bytes += elements * sizeof(float);
    return 0;
}

int lunelette_metal_weights_open(lunelette_metal_weights *weights,
    const char *path, char *error, size_t capacity)
{
    char fallback[512];
    if (!error || !capacity) {
        error = fallback;
        capacity = sizeof fallback;
    }
    memset(weights, 0, sizeof *weights);
    if (!path) {
        snprintf(error, capacity, "Metal requires one explicit FP8 safetensors path");
        return -1;
    }
    if (st_open(&weights->file, path, error, capacity) != 0) {
        goto failure;
    }
    if (lunelette_metal_weights_validate(weights, error, capacity) != 0 ||
        lunelette_metal_weights_read_scales(weights, error, capacity) != 0) {
        goto failure;
    }
    return 0;
failure:
    lunelette_metal_weights_close(weights);
    return -1;
}

/* Separate metadata preflight permits synthetic all-layer validation without
 * model-sized allocations or fabricating sparse checkpoint files. */
int lunelette_metal_weights_validate(lunelette_metal_weights *weights,
    char *error, size_t capacity)
{
    weights->bytes = 0;
    if (validate_weight(weights, 0, "language_model.model.embed_tokens.weight",
            LUNELETTE_MODEL_VOCAB, LUNELETTE_MODEL_HIDDEN, error, capacity) != 0 ||
        validate_weight(weights, 1, "language_model.model.norm.weight",
            LUNELETTE_MODEL_HIDDEN, 0, error, capacity) != 0) {
        return -1;
    }
    for (size_t layer = 0; layer < LUNELETTE_MODEL_LAYERS; layer++) {
        for (size_t i = 0; i < LUNELETTE_MODEL_BLOCK_WEIGHTS; i++) {
            char name[ST_MAX_NAME];
            const lunelette_model_weight *fact = &lunelette_model_block_weights[i];
            snprintf(name, sizeof name, "language_model.model.layers.%zu.%s", layer,
                fact->suffix);
            if (validate_weight(weights, 2 + layer * LUNELETTE_MODEL_BLOCK_WEIGHTS + i,
                    name, fact->rows, fact->cols, error, capacity) != 0) {
                return -1;
            }
        }
    }
    /* Only the known text contract is accepted. Non-text (vision/projector)
     * descriptors remain the generic parser's responsibility, not a vision validator. */
    for (size_t i = 0; i < weights->file.count; i++) {
        const char *name = weights->file.tensors[i].name;
        if (strncmp(name, "language_model.", 15) != 0) {
            continue;
        }
        int known = 0;
        for (size_t j = 0; j < LUNELETTE_METAL_WEIGHT_COUNT && !known; j++) {
            const st_tensor *tensor = weights->weights[j].tensor;
            known = strcmp(name, tensor->name) == 0;
            if (!known && tensor->dtype == ST_F8_E4M3) {
                const char *suffixes[] = {"weight_scale_inv", "activation_scale"};
                for (size_t k = 0; k < 2; k++) {
                    char companion[ST_MAX_NAME];
                    snprintf(companion, sizeof companion, "%.*s%s",
                        (int)(strlen(tensor->name) - 6), tensor->name, suffixes[k]);
                    known |= strcmp(name, companion) == 0;
                }
            }
        }
        if (!known) {
            snprintf(error, capacity, "Unexpected text tensor: %s", name);
            return -1;
        }
    }
    return 0;
}

int lunelette_metal_weights_read_scales(lunelette_metal_weights *weights,
    char *error, size_t capacity)
{
    for (size_t i = 0; i < LUNELETTE_METAL_WEIGHT_COUNT; i++) {
        const st_tensor *tensor = weights->weights[i].tensor;
        if (!tensor || tensor->dtype != ST_F8_E4M3) {
            continue;
        }
        const char *suffixes[] = {"weight_scale_inv", "activation_scale"};
        for (size_t j = 0; j < 2; j++) {
            char name[ST_MAX_NAME];
            snprintf(name, sizeof name, "%.*s%s", (int)(strlen(tensor->name) - 6),
                tensor->name, suffixes[j]);
            const st_tensor *scale = st_find(&weights->file, name);
            float value;
            if (st_load_bf16(&weights->file, scale, &value, 1) != 0 ||
                !isfinite(value) || value <= 0) {
                snprintf(error, capacity, "Metal scalar %s: expected positive finite BF16", name);
                return -1;
            }
            if (j == 0) {
                weights->weights[i].scale = value;
            }
            /* activation_scale is validated, not retained: this is weight
             * dequantization to FP32, not static W8A8 inference. */
        }
    }
    return 0;
}

int lunelette_metal_weights_load(lunelette_metal_weights *weights, size_t index,
    float *out, size_t count)
{
    if (!weights || index >= LUNELETTE_METAL_WEIGHT_COUNT ||
        count != weights->weights[index].elements) {
        return -1;
    }
    const st_tensor *tensor = weights->weights[index].tensor;
    if (tensor && tensor->dtype == ST_F8_E4M3) {
        return st_load_fp8(&weights->file, tensor, weights->weights[index].scale, out, count);
    }
    return st_load_bf16(&weights->file, tensor, out, count);
}

int lunelette_metal_weights_validate_fp8_buf(const lunelette_metal_weights *weights,
    size_t index, const unsigned char *buf, size_t count, char *error, size_t capacity)
{
    const st_tensor *tensor = NULL;
    const char *reason = "expected exact compact F8 element count and destination";
    if (!weights || !buf || !count || index >= LUNELETTE_METAL_WEIGHT_COUNT) {
        goto failure;
    }
    tensor = weights->weights[index].tensor;
    if (!tensor || tensor->dtype != ST_F8_E4M3 ||
        count != weights->weights[index].elements || tensor->end < tensor->begin ||
        tensor->end - tensor->begin != count) {
        goto failure;
    }
    float scale = weights->weights[index].scale;
    reason = "compact scale must be positive FP32-normal widened BF16";
    uint32_t bits;
    memcpy(&bits, &scale, sizeof bits);
    if (scale <= 0 || !isnormal(scale) || (bits & 65535u)) {
        goto failure;
    }
    unsigned char allowed[256];
    bool only_nan_rejected = true;
    for (unsigned code = 0; code < 256; code++) {
        float decoded = st_f8_e4m3_to_f32((unsigned char)code);
        float product = decoded * scale;
        allowed[code] = isfinite(product) && (decoded == 0 || isnormal(product));
        if ((code & 0x7fu) != 0x7fu && !allowed[code]) {
            only_nan_rejected = false;
        }
    }
    size_t i = 0;
    if (only_nan_rejected) {
        /* Fast SWAR scan: a byte b has (b & 0x7f) == 0x7f iff ((b & 0x7f) + 1) sets bit 7. */
        while (i + 8 <= count) {
            uint64_t word;
            memcpy(&word, buf + i, sizeof word);
            uint64_t masked = word & 0x7f7f7f7f7f7f7f7fULL;
            if (((masked + 0x0101010101010101ULL) & 0x8080808080808080ULL) != 0) {
                for (size_t j = 0; j < 8; j++) {
                    if (!allowed[buf[i + j]]) {
                        if (error && capacity) {
                            snprintf(error, capacity,
                                "Metal compact tensor %s byte %zu code 0x%02x: "
                                "NaN or non-normal/overflow reconstructed product (scale %.9g)",
                                tensor->name, i + j, buf[i + j], scale);
                        }
                        return -1;
                    }
                }
            }
            i += 8;
        }
    }
    for (; i < count; i++) {
        if (!allowed[buf[i]]) {
            if (error && capacity) {
                snprintf(error, capacity, "Metal compact tensor %s byte %zu code 0x%02x: "
                    "NaN or non-normal/overflow reconstructed product (scale %.9g)",
                    tensor->name, i, buf[i], scale);
            }
            return -1;
        }
    }
    return 0;
failure:
    if (error && capacity) {
        snprintf(error, capacity, "Metal compact tensor %s: %s",
            tensor ? tensor->name : "(invalid index)", reason);
    }
    return -1;
}

int lunelette_metal_weights_validate_bf16_buf(const unsigned char *buf, size_t count)
{
    if (!buf && count) {
        return -1;
    }
    size_t i = 0;
#if defined(__LITTLE_ENDIAN__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    /* Little-endian BF16 in uint64_t: each 16-bit lane has exponent bits at 0x7f80.
     * Adding 0x0080 to (lane & 0x7f80) sets bit 15 (0x8000) iff all 8 exponent bits are 1. */
    while (i + 4 <= count) {
        uint64_t word;
        memcpy(&word, buf + i * 2, sizeof word);
        uint64_t exp_bits = word & 0x7f807f807f807f80ULL;
        if (((exp_bits + 0x0080008000800080ULL) & 0x8000800080008000ULL) != 0) {
            return -1;
        }
        i += 4;
    }
#endif
    for (; i < count; i++) {
        unsigned bits = buf[2 * i] | (unsigned)buf[2 * i + 1] << 8;
        if ((bits & 0x7f80u) == 0x7f80u) {
            return -1;
        }
    }
    return 0;
}

int lunelette_metal_weights_load_raw(lunelette_metal_weights *weights, size_t index,
    unsigned char *out, size_t count, char *error, size_t capacity)
{
    const st_tensor *tensor = NULL;
    const char *reason = "expected exact compact F8 element count and destination";
    if (!weights || !out || !count || index >= LUNELETTE_METAL_WEIGHT_COUNT) {
        goto failure;
    }
    tensor = weights->weights[index].tensor;
    if (!tensor || tensor->dtype != ST_F8_E4M3 ||
        count != weights->weights[index].elements || tensor->end < tensor->begin ||
        tensor->end - tensor->begin != count) {
        goto failure;
    }
    float scale = weights->weights[index].scale;
    reason = "compact scale must be positive FP32-normal widened BF16";
    uint32_t bits;
    memcpy(&bits, &scale, sizeof bits);
    if (scale <= 0 || !isnormal(scale) || (bits & 65535u)) {
        goto failure;
    }
    reason = "compact bounded payload read failed";
    if (st_read(&weights->file, tensor, 0, out, count)) {
        goto failure;
    }
    return lunelette_metal_weights_validate_fp8_buf(weights, index, out, count, error, capacity);
failure:
    if (error && capacity) {
        snprintf(error, capacity, "Metal compact tensor %s: %s",
            tensor ? tensor->name : "(invalid index)", reason);
    }
    return -1;
}

int lunelette_metal_weights_load_bf16_raw(lunelette_metal_weights *weights,
    unsigned char *out, size_t count, char *error, size_t capacity)
{
    const st_tensor *tensor = weights ? weights->weights[0].tensor : NULL;
    const char *reason = "expected exact BF16 embedding count and destination";
    if (!tensor || !out || !count || tensor->dtype != ST_BF16 ||
        count != weights->weights[0].elements || count > SIZE_MAX / 2 ||
        tensor->end < tensor->begin || tensor->end - tensor->begin != count * 2) {
        goto failure;
    }
    reason = "bounded BF16 payload read failed";
    if (st_read(&weights->file, tensor, 0, out, count * 2)) {
        goto failure;
    }
    if (lunelette_metal_weights_validate_bf16_buf(out, count) != 0) {
        reason = "nonfinite BF16 embedding payload";
        goto failure;
    }
    return 0;
failure:
    if (error && capacity) {
        snprintf(error, capacity, "Metal BF16 tensor %s: %s",
            tensor ? tensor->name : "(invalid)", reason);
    }
    return -1;
}

int lunelette_metal_weights_account_configured(const lunelette_metal_weights *weights,
    lunelette_metal_strategy strategy, lunelette_metal_limits limits,
    lunelette_metal_memory *memory)
{
    metal_allocation_plan plan;
    if (metal_plan_create(limits, &plan) || !weights || !memory ||
        (strategy != LUNELETTE_METAL_RESIDENT_FP32 &&
            strategy != LUNELETTE_METAL_COMPACT_FP8_ARITHMETIC &&
            strategy != LUNELETTE_METAL_COMPACT_FP8_LOOKUP)) {
        return -1;
    }
    lunelette_metal_memory result = {0};
    result.strategy = strategy;
    for (size_t i = 0; i < LUNELETTE_METAL_WEIGHT_COUNT; i++) {
        const st_tensor *tensor = weights->weights[i].tensor;
        size_t count = weights->weights[i].elements;
        if (!tensor || !count || count > SIZE_MAX / sizeof(float) ||
            (tensor->dtype != ST_F8_E4M3 && tensor->dtype != ST_BF16)) {
            return -1;
        }
        bool is_fp8 = tensor->dtype == ST_F8_E4M3;
        bool compact = metal_strategy_is_compact(strategy) && is_fp8;
        bool bf16_head = metal_strategy_is_compact(strategy) && i == 0;
        if (bf16_head && tensor->dtype != ST_BF16) {
            return -1;
        }
        uint64_t bytes = count * metal_strategy_weight_elem_bytes(strategy, i, is_fp8);
        if (bytes > UINT64_MAX - result.weight_bytes) {
            return -1;
        }
        result.weight_bytes += bytes;
        if (compact && count * sizeof(float) > result.conversion_stage_bytes) {
            result.conversion_stage_bytes = count * sizeof(float);
        }
    }
    result.scratch_bytes = plan.scratch_bytes;
    result.kv_bytes = plan.kv_bytes;
    uint64_t extras = result.conversion_stage_bytes + result.scratch_bytes + result.kv_bytes;
    if (extras < result.conversion_stage_bytes || result.weight_bytes > UINT64_MAX - extras) {
        return -1;
    }
    result.total_bytes = result.weight_bytes + extras;
    *memory = result;
    return 0;
}
