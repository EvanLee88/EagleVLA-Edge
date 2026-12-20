# Jetson AGX Orin：SmolVLA 相机预处理流水线

以已合入[视觉优化](smolvla-orin-vision-optimization.md)和 [Prefix 层链](smolvla-orin-prefix-optimization.md)的 `d94fd2e` 为基线。串行实现逐路执行 CPU resize/padding/normalize、CUDA 编码和读回。本轮把后两路相机的 CPU 预处理移到一个请求内的 worker，与第一路相机的编码重叠。**GPU 仍串行按原相机顺序编码，使用同一 CLIP 句柄、CUDA stream 和缓存图**。不做 GPU batching，不改模型精度、分辨率、图算术和十步采样。

## 执行和失败语义

- CUDA policy 配置至少两个 host threads 时默认流水线；`SMOLVLA_VISION_PIPELINE=0` 恢复串行。CPU、单线程 policy 和公开的单图视觉接口仍串行，worker 启动失败也走串行。不改变 `SMOLVLA_VISION_REUSE` 的含义。
- 单一 worker 只读后两路原始图像，拥有自己的预处理缓冲区和错误记录，不接触 CUDA 和 CLIP。预处理结果在第一路编码完成后移到主线程；相机仍逐路交付结果和错误。即使第一路失败而没有取 future 的结果，析构也会等待 worker 完成，确保没有任务在请求结束后读取调用方的内存。
- 预先持有至多两份 `512×512×3` FP32 HWC 缓冲区（共 6 MiB 逻辑数据），实际分配量还受现有 staging 和 allocator 影响。报告的性能结果限于这台 Orin 和该组输入；线程开销、CPU/GPU 共享内存竞争及占用率可能随部署改变。

## 隔离候选实测（2026-12-20）

Jetson AGX Orin（SM 8.7，CUDA 13.2，MAXN，未锁频），Release、CUDA Graphs ON、同一对 SmolVLA F16 GGUF、四个 host threads。候选只重编和重链接视觉/策略对象到独立服务器实现库；其他二进制和依赖不变。基线→候选→候选→基线（ABBA），每块独立服务器 85 次固定输入请求，丢弃前 5 次，每版本 160 个热态样本。三路相机使用同一张 `tools/mtmd/test-1.jpeg`，六维零状态、固定噪声和指令 `pick up the object and place it into the tray`。p95 使用 nearest rank；客户端 HTTP 延迟只计 `/infer`，不包括之前的图像和状态上传。性能采样未开启 profiler。

| 阶段（ms） | 串行均值 | 流水线均值 | 串行 p50 | 流水线 p50 | 串行 p95 | 流水线 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 三路视觉 | 141.55 | 131.60 | 141.25 | 131.57 | 145.19 | 132.60 |
| Prefix prefill | 28.56 | 28.63 | 27.78 | 27.83 | 32.70 | 33.04 |
| Expert（十步） | 102.49 | 101.85 | 100.19 | 100.02 | 115.64 | 114.76 |
| **完整 policy** | **274.91** | **264.40** | **271.58** | **261.83** | **292.15** | **281.95** |
| HTTP `/infer` | 278.48 | 267.95 | 275.13 | 265.45 | 295.84 | 285.81 |

三路视觉均值减少 **9.95 ms（7.03%）**，完整 policy 均值和 p95 分别下降 **3.82%** 和 **3.49%**。这是减少 CPU 预处理暴露在关键路径上的时间，不是 CUDA 内核本身变快；未修改 Prefix 和 Expert。

## 打入后重新构建实测

将补丁打入主仓库并用同一 Release/CUDA 配置增量重建后，再与保存的 `d94fd2e` 二进制做一轮独立 ABBA，每版本 160 个热态样本，不合并上轮数据。

| 阶段（ms） | 串行均值 | 流水线均值 | 串行 p50 | 流水线 p50 | 串行 p95 | 流水线 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 三路视觉 | 141.63 | 132.05 | 141.26 | 131.93 | 145.36 | 133.29 |
| **完整 policy** | **272.79** | **266.71** | **270.83** | **262.36** | **285.34** | **281.13** |
| HTTP `/infer` | 276.32 | 270.21 | 274.35 | 265.79 | 288.81 | 284.84 |

完整 policy 均值减少 **6.08 ms（2.23%）**，p95 减少 **4.21 ms（1.47%）**。最终轮候选的 Prefix/Expert 延迟高于基线（Expert 均值 100.89→103.17 ms），所以完整请求的收益小于视觉阶段；两轮均显示视觉和完整 policy 的均值、p95 改善，不把未改阶段的变化归因于流水线加速。

## 正确性与复测

六组固定噪声的 HTTP `50×6` 动作与旧版逐位一致，验证组另含不同尺寸和内容的三路输入、状态和指令变化。模型级回归还在同一句柄比较串行与流水线输出，覆盖三路相机分别失败、同时有多路坏输入时的首个错误、失败清空动作和计时、随后的成功复用。CUDA 与 CPU 均通过。

```bash
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-orin --target llama-server test-smolvla-policy-reuse \
  test-smolvla-vision-reuse test-smolvla-preprocess test-smolvla-vision-softmax -j 8
ctest --test-dir build-orin -R '^test-smolvla-(preprocess|vision-softmax)$' --output-on-failure
MODEL_DIR=/path/to/smolvla_gguf/f16
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-policy-reuse \
  "$MODEL_DIR/smolvla-main.gguf" "$MODEL_DIR/mmproj-smolvla.gguf"
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-vision-reuse "$MODEL_DIR/mmproj-smolvla.gguf"
```

HTTP 性能复测可用同一构建分别以 `SMOLVLA_VISION_PIPELINE=0` 和默认配置启动独立服务器。按照 [README 的 SmolVLA 示例](../README.md#smolvla-foreground-server-cpu--cuda)提交相同图像、状态和指令，固定 `SMOLVLA_ACTION_NOISE_BIN`，对照 `timing_breakdown_ms` 和 `action_final`。保留轮间顺序和热身规则，不把本轮百分比与其他轮次相加。
