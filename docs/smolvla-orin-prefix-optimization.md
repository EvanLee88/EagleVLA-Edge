# Jetson AGX Orin：SmolVLA CUDA Prefix 层链

本轮以已合入[视觉优化](smolvla-orin-vision-optimization.md)的 `80a391c` 为基线，只优化 Prefix prefill，不改三路视觉、模型精度、十步 Expert 采样或 HTTP 接口。

## 设计

CUDA 默认将 16 层 Prefix 放入同一个已分配图，层间 hidden 不再读回主机。每次请求新上传输入 embedding、positions 和 mask，保持层 0 的 norm 舍入特例、GQA 头映射、原 BF16 转换和有限 `-FLT_MAX` mask。最后一层仍只生成 K/V；公共接口仍读回全部 16 层的 canonical K/V，未实现与 Expert 的设备侧 K/V 直连。旧单层路径和层链共用构图函数，保留旧有限值探针、输出张量及其 view root 的生命周期约束。

上传、提交图和读回使用同一严格 CUDA 后端流，在共享后端锁内排队并同步。结果仅在所有层的探针通过后返回；计算提交失败时先同步，再丢弃缓存；变长时重建。同长度请求也重新上传输入，不复用上次的 K/V。设置 `SMOLVLA_PREFIX_CHAIN=0` 可恢复旧单层 resident 路径，`SMOLVLA_PREFIX_RESIDENT=0` 优先选择完全 staged 路径，CPU 路径保持不变。

对于 241 tokens，按代码路径计数，Prefix 图提交从 16 次变为 1 次，逻辑张量拷贝从 110 次减到 51 次：省去 30 次 hidden 传入/读回与 29 次重复 positions/mask 上传，共 31,030,196 bytes。这不是实际 CUDA API 次数，也不是 Orin 的 DRAM 流量；pageable host 内存的异步拷贝仍可能阻塞。日志确认一个 CUDA split，1192 个 compute 节点全部在 CUDA0。该 241-token 层链的 CUDA scheduler buffer 为 158,175,232 bytes（约 150.85 MiB），不含模型权重、其他图或驱动分配，也不是与旧路径的峰值内存差值。

## 隔离候选实测（2026-12-20）

Jetson AGX Orin、SM 8.7、CUDA 13.2、MAXN、未锁频；Release、CUDA Graphs ON，同一对 SmolVLA F16 GGUF。只重编并重链接 SmolVLA 受影响的对象和隔离服务器实现库。基线→候选→候选→基线（ABBA）；每块独立服务器，85 次固定输入请求，剔除前 5 次，每版本 160 个热态样本，p95 为 nearest rank。三路 `tools/mtmd/test-1.jpeg`、六维零状态、固定指令和 `50×32` float32 噪声，四个 CPU 线程；HTTP 客户端计时仅包含 `/infer`。未使用 profiler 采样。

| 阶段（ms） | 基线均值 | 层链均值 | 基线 p50 | 层链 p50 | 基线 p95 | 层链 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 三路 ViT | 141.52 | 141.76 | 141.23 | 141.49 | 145.52 | 145.56 |
| Prefix prefill | 40.14 | 28.14 | 38.57 | 27.62 | 51.72 | 31.94 |
| Expert（十步） | 99.64 | 101.52 | 98.55 | 99.99 | 104.25 | 113.30 |
| **完整 policy** | **283.60** | **273.74** | **280.98** | **271.41** | **300.69** | **290.41** |
| HTTP `/infer` | 287.14 | 277.26 | 284.56 | 274.94 | 304.40 | 294.03 |

Prefix 均值下降 **29.89%**，完整 policy 均值下降 **3.48%**（9.86 ms）、p95 下降 **3.42%**（10.29 ms）。未改视觉和 Expert，候选 Expert p95 的波动不能算进局部加速；首轮包含图分配与捕获，不用于以上结论，也不承诺冷启动变快。

## 打入后重新构建实测

从主仓库源码重新构建 CUDA 服务器与模型测试后，保持同样的 ABBA 方法和每版本 160 个热态样本，直接对照保存的 `80a391c` 二进制。该轮结果独立于上表，未合并样本。

| 阶段（ms） | 基线均值 | 层链均值 | 基线 p50 | 层链 p50 | 基线 p95 | 层链 p95 |
|---|---:|---:|---:|---:|---:|---:|
| Prefix prefill | 41.07 | 28.43 | 39.05 | 27.73 | 52.56 | 32.59 |
| **完整 policy** | **286.14** | **275.76** | **282.54** | **272.10** | **307.55** | **294.26** |
| HTTP `/infer` | 289.62 | 279.30 | 286.09 | 275.63 | 311.15 | 297.76 |

完整 policy 均值减少 **10.38 ms（−3.63%）**，p95 减少 **13.28 ms（−4.32%）**。最终构建再次通过 CUDA/CPU Prefix 测试、CUDA Expert sample 与完整 policy reuse，以及六组 HTTP 动作逐位对照。

## 正确性与复现

模型级测试用同一句柄依次比较 staged、单层 resident 与层链全部 16 层 K/V，覆盖 1→241→241（内容、位置、mask 变化）→2→241、全 mask 行、非法 mask、NaN、有限大值以及失败后的恢复。CPU 和 CUDA 均通过。固定噪声的六组 HTTP 动作输出与基线逐位一致，额外样本覆盖不同图像尺寸、状态和指令；不是机器人任务成功率验证。

从仓库根目录构建与运行：

```bash
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-orin --target llama-server test-smolvla-prefix-reuse \
  test-smolvla-policy-reuse test-smolvla-sample-reuse -j 8
MODEL_DIR=/path/to/smolvla_gguf/f16
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-prefix-reuse "$MODEL_DIR/smolvla-main.gguf"
SMOLVLA_BACKEND=cpu ./build-orin/bin/test-smolvla-prefix-reuse "$MODEL_DIR/smolvla-main.gguf"
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-sample-reuse "$MODEL_DIR/smolvla-main.gguf"
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-policy-reuse \
  "$MODEL_DIR/smolvla-main.gguf" "$MODEL_DIR/mmproj-smolvla.gguf"
```

HTTP 复测见 [README 的 SmolVLA 示例](../README.md#smolvla-foreground-server-cpu--cuda)。可在同一构建中分别使用 `SMOLVLA_PREFIX_CHAIN=0` 与默认设置启动独立进程，保持模型、固定噪声、GPU、电源配置和线程数一致，比较 `timing_breakdown_ms` 和 `action_final`。
