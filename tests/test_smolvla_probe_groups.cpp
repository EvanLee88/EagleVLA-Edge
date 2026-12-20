#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

int main() {
    if (ggml_backend_cuda_get_device_count() == 0) return 77;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(ggml_backend_cuda_init(0), ggml_backend_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({2*1024*1024, nullptr, true}), ggml_free);
    if (!gpu || !ctx) return 1;
    const int lengths[] = {77923, 35679, 9, 1};
    std::vector<ggml_tensor *> inputs;
    for (int n : lengths) {
        auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
        ggml_set_input(x);
        inputs.push_back(x);
    }
    ggml_cgraph * graphs[2];
    ggml_tensor * outputs[2] = {};
    for (int mode = 0; mode < 2; ++mode) {
        for (auto * x : inputs) {
            auto * scaled = ggml_scale(ctx.get(), x, 0.0f);
            auto * flag = ggml_sum(ctx.get(), scaled);
            // The untagged oracle must retain ordinary SCALE and SUM kernels.
            if (mode) {
                ggml_set_name(scaled, "smolvla.probe.scale");
                ggml_set_name(flag, "smolvla.probe.sum");
            }
            if (!outputs[mode]) {
                outputs[mode] = flag;
            } else {
                outputs[mode] = ggml_add(ctx.get(), outputs[mode], flag);
                if (mode) ggml_set_name(outputs[mode], "smolvla.probe.add");
            }
        }
        ggml_set_output(outputs[mode]);
        graphs[mode] = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graphs[mode], outputs[mode]);
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), gpu.get()), ggml_backend_buffer_free);
    if (!buffer) return 1;
    const uint32_t cases[] = {0u, 0x7fc12345u, 0u, 0x7f800000u, 0xff800000u, 0x7f800001u, 0u};
    for (int round = 0; round < 7; ++round) {
        for (int i = 0; i < 4; ++i) {
            std::vector<uint32_t> data(lengths[i]);
            for (size_t j = 0; j < data.size(); ++j) {
                const uint32_t finite[] = {0x80000000u, 0x00000001u, 0x7f7fffffu, 0xff7fffffu, 0x3f800000u};
                data[j] = finite[j % 5];
            }
            if (i == round % 4) data.back() = cases[round];
            ggml_backend_tensor_set(inputs[i], data.data(), 0, data.size() * sizeof(uint32_t));
        }
        float flags[2];
        for (int i = 0; i < 2; ++i) {
            if (ggml_backend_graph_compute(gpu.get(), graphs[i]) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(outputs[i], &flags[i], 0, sizeof(float));
        }
        const bool good = cases[round] == 0u;
        if ((good && (flags[0] != 0.0f || flags[1] != 0.0f)) ||
            (!good && (!std::isnan(flags[0]) || !std::isnan(flags[1])))) {
            std::fprintf(stderr, "probe qualification failed on step %d\n", round);
            return 1;
        }
    }
    std::puts("PASS: grouped probe has the SCALE+SUM verdict for finite, NaN, Inf and recovery cases");
}
