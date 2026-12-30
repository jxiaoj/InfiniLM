"""Produce a test-only source copy for explicit, one-way device inspection."""

import sys
from pathlib import Path

PREAMBLE = r"""
#include <hcr/hc_runtime.h>
#include <fstream>
#include <cstdlib>
#include <vector>
"""

INSPECT = r"""
        const auto inspect = [&](const char *name, const Tensor &tensor) {
            if (tensor->device() != runtime.device() || tensor->dtype() != runtime::DataType::kBFloat16) {
                throw std::runtime_error("Unexpected Gemma trace placement.");
            }
            auto directory = std::getenv("GEMMA_TRACE");
            if (!directory || (index != 0 && index != 5 && index != 47)) {
                return;
            }
            std::vector<uint16_t> buffer(tensor->numel());
            if (hcStreamSynchronize(reinterpret_cast<hcStream_t>(stream)) != hcSuccess
                || hcMemcpy(buffer.data(), tensor->data(), buffer.size() * 2, hcMemcpyDeviceToHost) != hcSuccess) {
                throw std::runtime_error("Failed to inspect device tensor.");
            }
            std::ofstream file(std::string(directory) + "/" + std::to_string(index) + "-" + name,
                               std::ios::binary);
            file.write(reinterpret_cast<const char *>(buffer.data()), buffer.size() * 2);
            if (!file) {
                throw std::runtime_error("Failed to write diagnostic file.");
            }
        };
        inspect("input", x);
"""

CAPTURES = {
    "auto &cache = context.kv_cache_vec[index];": INSPECT,
    "auto normalized = norm(x, w.input_norm, hidden);": 'inspect("norm", normalized);',
    "w.v), {}, spec.head_dim);": 'inspect("q", q); inspect("k", k); inspect("v", v);',
    "auto projected = norm(linear(runtime, attended, w.o), w.post_attention_norm, hidden);": 'inspect("attention", attended);',
    "w.post_ffn_norm, hidden);": 'inspect("ffn", down);',
    "w.scalar->data(), x->numel(), 0);": 'inspect("output", x);',
}

if __name__ == "__main__":
    source = Path(sys.argv[1]).read_text()
    for pattern, code in CAPTURES.items():
        if source.count(pattern) != 1:
            raise RuntimeError(pattern)
        source = source.replace(pattern, pattern + "\n        " + code)
    Path(sys.argv[2]).write_text(PREAMBLE + source)
