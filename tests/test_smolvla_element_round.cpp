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
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({2*1024*1024, nullptr, true}), ggml_free);
    if (!gpu || !ctx) return 1;
    constexpr int width = 720, rows = 50;
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    auto * y = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    ggml_set_input(x); ggml_set_input(y);
    ggml_cgraph * graph[2];
    ggml_tensor * result[2][3];
    auto round = [&](ggml_tensor * t) {
        return ggml_cast(ctx.get(), ggml_cast(ctx.get(), t, GGML_TYPE_BF16), GGML_TYPE_F32);
    };
    for (int side = 0; side < 2; ++side) {
        graph[side] = ggml_new_graph(ctx.get());
        auto * left = round(x);
        auto * add = ggml_add(ctx.get(), left, y);
        auto * mul = ggml_mul(ctx.get(), x, y);
        auto * silu = ggml_silu(ctx.get(), x);
        if (side == 0) {
            // An observable intermediate rejects the elementwise fusion.
            ggml_set_output(left); ggml_set_output(add); ggml_set_output(mul); ggml_set_output(silu);
        }
        result[side][0] = round(add);
        result[side][1] = round(mul);
        result[side][2] = round(silu);
        for (auto * t : result[side]) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph[side], t);
        }
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), gpu.get()), ggml_backend_buffer_free);
    if (!buffer) return 1;
    std::vector<uint32_t> input(width*rows), scale(width), a(width*rows), b(width*rows);
    std::mt19937 random(870);
    const uint32_t special[] = {0u, 0x80000000u, 1u, 0x00800000u, 0x7f7fffffu, 0x7f800000u, 0xff800000u, 0x7fcabcdeu, 0xffc00000u};
    for (int iteration = 0; iteration < 5; ++iteration) {
        for (auto & bits : input) bits = random();
        for (auto & bits : scale) bits = random();
        for (size_t i = 0; i < sizeof(special)/sizeof(special[0]); ++i) {
            input[i] = special[i]; scale[i] = special[i];
        }
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(uint32_t));
        ggml_backend_tensor_set(y, scale.data(), 0, scale.size() * sizeof(uint32_t));
        if (ggml_backend_graph_compute(gpu.get(), graph[0]) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(gpu.get(), graph[1]) != GGML_STATUS_SUCCESS) return 1;
        for (int op = 0; op < 3; ++op) {
            ggml_backend_tensor_get(result[0][op], a.data(), 0, a.size() * sizeof(uint32_t));
            ggml_backend_tensor_get(result[1][op], b.data(), 0, b.size() * sizeof(uint32_t));
            if (a != b) { std::fprintf(stderr, "element/round bit mismatch op=%d input=%d\n", op, iteration); return 1; }
        }
    }
    std::puts("PASS: CUDA elementwise/BF16 results match the observable-intermediate oracle");
}
