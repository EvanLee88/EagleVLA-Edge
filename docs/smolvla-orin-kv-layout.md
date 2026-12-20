# Jetson AGX Orin：SmolVLA K/V 布局优化与 200 ms 目标

目标是 **三路 ViT + VLM prefill + 十步 Action Expert（AE）逐请求合计的热态 p95 < 200 ms**，同时保持原 F16 GGUF、十步 Euler 及固定输入输出的逐位一致性。从上一版 `cb34000` 继续优化；没有减少相机、分辨率或采样步数，没有更改 GPU 频率、电源模式或默认精度。

## 已实现

- **AE 的静态 cross K/V 每请求整理一次。** 只用于原来默认的完整 CUDA velocity-step 图。八个奇数层的 16 个原 F32 投影合并到一个准备图；随后仍按原相邻三头映射 `h/3` 展开 K，V 保持原 `[tokens,64,15]` 连续布局。准备图通过同设备 D2D 将结果送到步图固定输入，不再把投影结果读回主机后重传，也不在每个 Euler 步重复展开和整理。没有改 GEMM 数学、原 BF16 舍入、Euler 或动态 Q/self K/V。主机检查 raw KV，设备检查投影后的 KV，再允许步图使用；所有跨图传输在使用前同步。每请求刷新数据，变长重建。CPU 和旧诊断路径不变，`SMOLVLA_EXPERT_PACK_CROSS=0` 恢复此前的完整步图（`SMOLVLA_EXPERT_STEP=0` 等旧对照继续优先）。Prefix→Expert 的 canonical K/V 仍经过主机，未做阶段间直连。
- **ViT V 分块转置。** SM 8.7 的 F32 `[1024,64,12,1]` 固定步幅、不重叠、目标连续路径使用分块 kernel；按 32 位原样复制，连续通道读、连续 token 写，不改 Attention 或 GEMM。尺寸、步幅、设备不符合的张量走旧实现。CUDA 单测对照 CPU 索引，覆盖匹配形状、不同长度、±0、Inf、NaN payload 及多次输入更新。

## 隔离候选基准（2026-12-20）

Jetson AGX Orin、SM 8.7、CUDA 13.2、MAXN（未锁频），Release/SM87/CUDA Graphs，同一对 F16 GGUF 和四个 host threads。隔离候选仅重编受影响的对象和库。每轮 `A→B→B→A` 四个服务器进程，每进程 85 次固定输入，剔除前 5 次，每版本 160 个热态样本。输入为三路 `tools/mtmd/test-1.jpeg`、零状态、固定指令与 `50×32` float32 噪声。对每条请求先求 `vit_ms + llm_prefill_ms + action_expert_ms`，再用 nearest-rank 计算 p95；不是相加三段 p95。完整 policy 另计，HTTP 端到端不作为目标口径。性能采样不运行 profiler。

| 阶段（ms） | 旧均值 | 新均值 | 旧 p50 | 新 p50 | 旧 p95 | 新 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 三路 ViT | 131.79 | 128.84 | 131.74 | 128.73 | 132.98 | 130.19 |
| VLM prefill | 28.35 | 28.23 | 27.69 | 27.61 | 32.69 | 32.50 |
| AE（十步） | 101.14 | 87.46 | 99.97 | 86.85 | 108.98 | 90.50 |
| **三段合计** | **261.28** | **244.52** | **259.55** | **243.44** | **272.18** | **251.49** |
| 完整 policy | 263.61 | 246.86 | 261.87 | 245.78 | 274.52 | 253.80 |

独立的 AE K/V 消融（每版本 80 个热态样本）是 AE 均值 **101.67 → 87.83 ms**、三段合计 p95 **273.40 → 258.11 ms**。组合试验的 p95 改善 **20.69 ms**，仍比目标高 **51.49 ms**。不相加跨轮数据或把隔离实验当成生产复测。

## 主仓库重新构建复测

从打入后的真实 CMake 产物对照保存的 `cb34000` 服务器，重复同一 ABBA 和每版本 160 个热态样本（不与隔离轮合并）：

| 阶段（ms） | 基线均值 | 优化均值 | 基线 p95 | 优化 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 131.56 | 128.56 | 132.84 | 130.27 |
| VLM prefill | 28.31 | 28.37 | 32.47 | 32.49 |
| AE（十步） | 101.30 | 87.38 | 113.58 | 92.03 |
| **三段合计** | **261.17** | **244.31** | **276.21** | **252.77** |
| 完整 policy | 263.48 | 246.64 | 278.55 | 255.08 |

实际构建的三段 p95 缩短 **23.44 ms（8.48%）**，**仍高出目标 52.77 ms**。CUDA layout/softmax、CPU/CUDA 十步 sample、CUDA Prefix/vision/policy reuse 与六组 HTTP 动作逐位对照均通过。

## 未采用的试验

- 仅视觉 Flash Attention（其他阶段仍十步）：三段合计均值 **263.47 → 252.61 ms**，p95 **271.51 → 271.47 ms**（每版本 32 个热态样本）；六组动作各有 300/300 个元素位型不同，最大绝对差约 0.02354（归一化动作单位）。不逐位等价且未达延迟目标，未合入。
- 仅启用 cuBLASLt autotune：第一个候选块未改善三段均值，第二个候选进程的固定输入动作产生差异，停止资格验证；不能据此宣称通过性能或数值门禁。
- `scale(0)+sum` 的有限值检测融合只做隔离试验，在包含视觉转置的组合中没有观察到可归因的 AE 均值改善，未合入。生产版本保留全部原检查；上文的静态 cross 检查是上移到每请求一次，而非删除。

另做基线的 CUDA-node/NVTX 归因，不用插桩的 wall time 作为延迟结果。末次捕获的一路视觉中，GEMM 输入/输出转换内核累计约 9.56 ms、软最大化约 6.30 ms；基线末次 AE 中 BF16 往返约 10.28 ms，scale 与 reduction 分别约 5.39 和 2.67 ms。它们是当前基线中类别内的 kernel duration 累计，不是独立可加的收益；尤其 AE 布局的一部分已被本轮移走。继续压缩差距需重新 trace 新基线，优先考虑不改变原舍入的视觉转换/算子合并，以及 AE 仍重复的动态诊断/BF16 边界和设备侧 Euler；不能承诺这些局部改动足以达到 200 ms。

## 正确性与复测

隔离候选与原版六组固定噪声 `50×6` 动作逐位一致。Sample 测试用同后端的手工十步 Euler 作 oracle，覆盖 241-token、同形不同内容、变长再恢复、全 mask、跨模式重复切换、NaN/Inf、有限值溢出、失败后恢复和输入输出 alias。

```bash
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-orin --target llama-server test-smolvla-vision-value-layout \
  test-smolvla-vision-softmax test-smolvla-sample-reuse test-smolvla-prefix-reuse \
  test-smolvla-vision-reuse test-smolvla-policy-reuse -j 8
ctest --test-dir build-orin -R '^test-smolvla-vision-(value-layout|softmax)$' --output-on-failure
MODEL_DIR=/path/to/smolvla_gguf/f16
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-sample-reuse "$MODEL_DIR/smolvla-main.gguf"
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-policy-reuse \
  "$MODEL_DIR/smolvla-main.gguf" "$MODEL_DIR/mmproj-smolvla.gguf"
```

按 [README 的 SmolVLA 示例](../README.md#smolvla-foreground-server-cpu--cuda)执行 ABBA，固定 `SMOLVLA_ACTION_NOISE_BIN`、模型与硬件设置，从 `timing_breakdown_ms` 计算逐请求的阶段之和并对比 `action_final`。本次只有离线输入和合成回归，没有连接机器人或验证任务成功率。
