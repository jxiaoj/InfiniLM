#pragma once
#include <cstdint>

namespace infinilm::models::gemma4_unified::kernels {

// Immutable model constants. Positions and both rotary transforms stay on device.
struct RotaryFrequencies {
    float values[256]{};
};

// Short eager attention uses a per-forward device buffer. A null buffer
// selects tiled attention without allocating a full score matrix.
struct AttentionWorkspace {
    void *kv;
    int total, columns, stored_heads;
};

enum class Pointwise { Scale,
                       Residual,
                       Gate,
                       Softcap };

void pointwise(void *stream, Pointwise operation, void *x, const void *other,
               const void *scalar, int count, float value);
void normalize(void *stream, const void *input, const void *weight, void *output,
               int rows, int width, float epsilon);
void layer_norm(void *stream, const void *input, const void *weight, const void *bias, void *output,
                int rows, int width);
void patch_dense(void *stream, const void *input, const void *weight, const void *bias, void *output,
                 int rows, int in_width, int out_width);
void add_position(void *stream, void *patches, const int64_t *xy, const void *table,
                  int rows, int width, int table_size);
void mask_span(void *stream, int64_t *ids, int64_t pad, int begin, int end, int32_t *visual_end);
void masked_softmax(void *stream, void *scores, const int32_t *visual_end, int tokens, int heads, int window, int total, int columns);
void attention(void *stream, const void *query, const void *key, const void *value,
               const int64_t *positions, void *cache, void *output,
               int tokens, int heads, int kv_heads, int width, int capacity,
               int window, int rotary_dim, const RotaryFrequencies &frequencies,
               const int32_t *visual_end = nullptr, AttentionWorkspace workspace = {});
} // namespace infinilm::models::gemma4_unified::kernels
