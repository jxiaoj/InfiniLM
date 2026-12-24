#pragma once
#include <cstdint>

namespace infinilm::models::gemma4_unified::kernels {

enum class Pointwise { Scale,
                       Residual,
                       Gate,
                       Softcap };

void pointwise(void *stream, Pointwise operation, void *x, const void *other,
               const void *scalar, int count, float value);
void normalize(void *stream, const void *input, const void *weight, void *output,
               int rows, int width, float epsilon);
void attention(void *stream, const void *query, const void *key, const void *value,
               const int64_t *positions, void *cache, void *output,
               int tokens, int heads, int kv_heads, int width, int capacity,
               int window, int rotary_dim, float theta);
} // namespace infinilm::models::gemma4_unified::kernels
