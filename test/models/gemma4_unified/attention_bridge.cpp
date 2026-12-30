#include "gemma4_unified_kernels.hpp"
#include <cmath>
#include <pybind11/pybind11.h>

namespace py = pybind11;

static void attention(uintptr_t stream, uintptr_t query, uintptr_t key, uintptr_t value,
                      uintptr_t positions, uintptr_t cache, uintptr_t output,
                      int tokens, int heads, int kv_heads, int width, int capacity,
                      int window, int rotary, float theta, uintptr_t visual_end) {
    infinilm::models::gemma4_unified::kernels::RotaryFrequencies frequencies;
    if (rotary > 512 || rotary > width || rotary < 0) {
        throw std::invalid_argument("Unsupported rotary dimension.");
    }
    for (int i = 0; i < rotary / 2; ++i) {
        frequencies.values[i] = 1.f / std::pow(theta, 2.f * i / width);
    }
    infinilm::models::gemma4_unified::kernels::attention(
        reinterpret_cast<void *>(stream), reinterpret_cast<const void *>(query),
        reinterpret_cast<const void *>(key), reinterpret_cast<const void *>(value),
        reinterpret_cast<const int64_t *>(positions), reinterpret_cast<void *>(cache),
        reinterpret_cast<void *>(output), tokens, heads, kv_heads, width,
        capacity, window, rotary, frequencies, reinterpret_cast<const int32_t *>(visual_end));
}

PYBIND11_MODULE(_gemma4_probe, module) {
    namespace kernels = infinilm::models::gemma4_unified::kernels;
    module.def("normalize", [](uintptr_t stream, uintptr_t x, uintptr_t w, uintptr_t y,
                               int rows, int width, float epsilon) {
        kernels::normalize(reinterpret_cast<void *>(stream), reinterpret_cast<const void *>(x),
                           reinterpret_cast<const void *>(w), reinterpret_cast<void *>(y), rows, width, epsilon);
    });
    module.def("patch_dense", [](uintptr_t stream, uintptr_t x, uintptr_t w, uintptr_t bias,
                                 uintptr_t y, int rows, int in_width, int out_width) {
        kernels::patch_dense(reinterpret_cast<void *>(stream), reinterpret_cast<const void *>(x),
                             reinterpret_cast<const void *>(w), reinterpret_cast<const void *>(bias),
                             reinterpret_cast<void *>(y), rows, in_width, out_width);
    });
    module.def("layer_norm", [](uintptr_t stream, uintptr_t x, uintptr_t w, uintptr_t bias,
                                uintptr_t y, int rows, int width) {
        kernels::layer_norm(reinterpret_cast<void *>(stream), reinterpret_cast<const void *>(x),
                            reinterpret_cast<const void *>(w), reinterpret_cast<const void *>(bias),
                            reinterpret_cast<void *>(y), rows, width);
    });
    module.def("attention", &attention,
               py::arg("stream"), py::arg("query"), py::arg("key"), py::arg("value"),
               py::arg("positions"), py::arg("cache"), py::arg("output"), py::arg("tokens"),
               py::arg("heads"), py::arg("kv_heads"), py::arg("width"), py::arg("capacity"),
               py::arg("window"), py::arg("rotary"), py::arg("theta"), py::arg("visual_end") = 0);
}
