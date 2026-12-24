// Test-only HPCC API logging. Load only for the candidate process, never the HF reference.
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <hcr/hc_runtime_api.h>

namespace {
void record(hcMemcpyKind kind, size_t bytes, hcStream_t stream) {
    if (const char *path = std::getenv("GEMMA_COPY_TRACE")) {
        auto *log = std::fopen(path, "a");
        if (!log) {
            std::abort();
        }
        std::fprintf(log, "%d %zu %p\n", static_cast<int>(kind), bytes, static_cast<void *>(stream));
        std::fclose(log);
    }
}
} // namespace

extern "C" hcError_t hcMemcpy(void *dst, const void *src, size_t bytes, hcMemcpyKind kind) {
    static auto next = reinterpret_cast<decltype(&hcMemcpy)>(dlsym(RTLD_NEXT, "hcMemcpy"));
    record(kind, bytes, nullptr);
    return next(dst, src, bytes, kind);
}

extern "C" hcError_t hcMemcpyAsync(void *dst, const void *src, size_t bytes, hcMemcpyKind kind, hcStream_t stream) {
    static auto next = reinterpret_cast<decltype(&hcMemcpyAsync)>(dlsym(RTLD_NEXT, "hcMemcpyAsync"));
    record(kind, bytes, stream);
    return next(dst, src, bytes, kind, stream);
}
