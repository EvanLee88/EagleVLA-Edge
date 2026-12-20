#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

int main() {
    if (ggml_backend_cuda_get_device_count() == 0) return 77;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cuda_init(0), ggml_backend_free);
    if (!backend) return 1;
    // 1024 is the fixed Idefics3 dispatch shape; 1023 verifies the generic path.
    for (int tokens : {1024, 1023}) {
        constexpr int channels = 64, heads = 12;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024*1024, nullptr, true}), ggml_free);
        if (!ctx) return 1;
        auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, heads, tokens);
        ggml_set_input(x);
        auto * v = ggml_cont(ctx.get(), ggml_permute(ctx.get(), x, 1, 2, 0, 3));
        ggml_set_output(v);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, v);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        if (!buffer) return 1;
        std::vector<uint32_t> src(size_t(tokens) * channels * heads), dst(src.size());
        std::mt19937 rng(870);
        for (int run = 0; run < 3; ++run) {
            for (auto & bits : src) bits = rng();
            src[0] = 0x80000000u; // signed zero
            src[1] = 0x7fcabcdeu; // preserve NaN payload as a bit copy
            src[2] = 0xff800000u;
            ggml_backend_tensor_set(x, src.data(), 0, src.size() * sizeof(uint32_t));
            if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(v, dst.data(), 0, dst.size() * sizeof(uint32_t));
            for (int h = 0; h < heads; ++h) for (int c = 0; c < channels; ++c) for (int t = 0; t < tokens; ++t) {
                if (dst[t + tokens * (c + channels*h)] != src[c + channels * (h + heads*t)]) {
                    std::fprintf(stderr, "V layout mismatch tokens=%d h=%d c=%d t=%d\n", tokens, h, c, t);
                    return 1;
                }
            }
        }
    }
    std::puts("PASS: CUDA V layout matches the bitwise indexing reference for both lengths");
}
