#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

int main() {
    if (ggml_backend_cuda_get_device_count() == 0) return 77;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(ggml_backend_cuda_init(0), ggml_backend_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({2*1024*1024, nullptr, true}), ggml_free);
    if (!gpu || !ctx) return 1;
    constexpr int hidden = 768, inner = 3072, tokens = 1024;
    auto * wu = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, hidden, inner);
    auto * wd = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, inner, hidden);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, inner);
    auto * down_bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hidden);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hidden, tokens);
    ggml_set_input(x);
    ggml_cgraph * graphs[2];
    ggml_tensor * outputs[2];
    for (int i = 0; i < 2; ++i) {
        auto * up = ggml_mul_mat(ctx.get(), wu, x);
        // Give the original F32 intermediate external observability in the oracle.
        if (i == 0) ggml_set_output(up);
        auto * down = ggml_mul_mat(ctx.get(), wd, ggml_gelu(ctx.get(), ggml_add(ctx.get(), up, b)));
        if (i == 0) ggml_set_output(down);
        outputs[i] = ggml_add(ctx.get(), down, down_bias);
        ggml_set_output(outputs[i]);
        graphs[i] = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), gpu.get()), ggml_backend_buffer_free);
    if (!buffer) return 1;
    std::mt19937 random(870);
    auto sample = [&]() { return float(int(random() % 2049) - 1024) / 16384.0f; };
    std::vector<ggml_fp16_t> weights(hidden * inner);
    for (auto * w : {wu, wd}) {
        for (auto & v : weights) v = ggml_fp32_to_fp16(sample());
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * sizeof(weights[0]));
    }
    std::vector<float> bias(inner), input(hidden*tokens), expect(input.size()), got(input.size());
    for (auto & v : bias) v = sample();
    ggml_backend_tensor_set(b, bias.data(), 0, bias.size() * sizeof(float));
    std::vector<float> final_bias(hidden);
    for (auto & v : final_bias) v = sample();
    ggml_backend_tensor_set(down_bias, final_bias.data(), 0, final_bias.size() * sizeof(float));
    for (int replay = 0; replay < 5; ++replay) {
        for (auto & v : input) v = sample() * float(replay + 1);
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
        if (ggml_backend_graph_compute(gpu.get(), graphs[0]) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(gpu.get(), graphs[1]) != GGML_STATUS_SUCCESS) return 1;
        ggml_backend_tensor_get(outputs[0], expect.data(), 0, expect.size() * sizeof(float));
        ggml_backend_tensor_get(outputs[1], got.data(), 0, got.size() * sizeof(float));
        if (std::memcmp(expect.data(), got.data(), got.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FFN bits differ after input refresh %d\n", replay);
            return 1;
        }
    }
    std::puts("PASS: CUDA vision FFN bitwise against the externally retained intermediate on every replay");
}
