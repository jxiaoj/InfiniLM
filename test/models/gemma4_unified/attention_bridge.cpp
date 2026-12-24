#include "gemma4_unified_kernels.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(_gemma4_probe, module) {
    module.def("attention", [](uintptr_t stream, uintptr_t query, uintptr_t key, uintptr_t value,
                               uintptr_t positions, uintptr_t cache, uintptr_t output,
                               int tokens, int heads, int kv_heads, int width, int capacity,
                               int window, int rotary, float theta) {
        infinilm::models::gemma4_unified::kernels::attention(
            reinterpret_cast<void *>(stream), reinterpret_cast<const void *>(query),
            reinterpret_cast<const void *>(key), reinterpret_cast<const void *>(value),
            reinterpret_cast<const int64_t *>(positions), reinterpret_cast<void *>(cache),
            reinterpret_cast<void *>(output), tokens, heads, kv_heads, width,
            capacity, window, rotary, theta);
    });
}
