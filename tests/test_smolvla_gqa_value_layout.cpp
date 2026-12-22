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
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(ggml_backend_cuda_init(0), ggml_backend_free);
    if (!gpu) return 1;

    for (int tokens : {1, 31, 32, 33, 241, 291, 974, 1024}) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024*1024, nullptr, true}), ggml_free);
        if (!ctx) return 1;
        auto * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 64, 1, 5, tokens);
        ggml_set_input(x);
        auto * full = ggml_repeat_4d(ctx.get(), x, 64, 3, 5, tokens);
        auto * old_v = ggml_cont(ctx.get(), ggml_permute(ctx.get(), ggml_reshape_3d(ctx.get(), full, 64, 15, tokens), 1, 2, 0, 3));
        auto * new_v = ggml_reshape_3d(ctx.get(), ggml_repeat_4d(ctx.get(),
            ggml_permute(ctx.get(), x, 1, 2, 3, 0), tokens, 64, 3, 5), tokens, 64, 15);
        if (!ggml_are_same_shape(old_v, new_v) || old_v->type != new_v->type) return 1;
        for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) if (old_v->nb[dim] != new_v->nb[dim]) return 1;
        ggml_set_output(new_v); ggml_set_output(old_v);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, old_v);
        ggml_build_forward_expand(graph, new_v);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), gpu.get()), ggml_backend_buffer_free);
        if (!buffer) return 1;

        std::vector<uint32_t> input(size_t(tokens)*64*5), a(size_t(tokens)*64*15), b(a.size());
        std::mt19937 rng(8701100);
        for (int repeat = 0; repeat < 4; ++repeat) {
            for (auto & bits : input) bits = rng();
            input[0] = 0x80000000u;
            input[1] = 0x7fc54321u;
            input.back() = 0xff800000u;
            ggml_backend_tensor_set(x, input.data(), 0, input.size()*sizeof(uint32_t));
            if (ggml_backend_graph_compute(gpu.get(), graph) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(old_v, a.data(), 0, a.size()*sizeof(uint32_t));
            ggml_backend_tensor_get(new_v, b.data(), 0, b.size()*sizeof(uint32_t));
            if (a != b) { std::fprintf(stderr, "GQA layout differs for %d tokens, repeat %d\n", tokens, repeat); return 1; }
            for (int h = 0; h < 15; ++h) for (int d = 0; d < 64; ++d) for (int t = 0; t < tokens; ++t) {
                if (b[t + tokens*(d + 64*h)] != input[d + 64*(h/3 + 5*t)]) {
                    std::fprintf(stderr, "GQA head mapping differs for %d tokens at head %d\n", tokens, h); return 1;
                }
            }
        }
    }
    std::puts("PASS: CUDA GQA V pack matches the original layout and bits");
}
