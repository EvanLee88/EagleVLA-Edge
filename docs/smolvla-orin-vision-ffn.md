# Jetson AGX Orin：SmolVLA 视觉 FFN 和 Expert 同步优化

以 `35d069a` 的 [K/V 布局优化](smolvla-orin-kv-layout.md)为基线，继续追求三路 ViT + VLM prefill + 十步 AE **逐请求合计热态 p95 < 200 ms**。本轮保持原 SmolVLA F16 GGUF、十步 Euler、图像尺寸及逐位正确性，不采用混合精度或近似采样。

## 改动

- **视觉 FFN 精确融合。** 只匹配 SM 8.7 上 `768→3072→768`、1024 tokens、原 `F16 MUL_MAT→FP32 ADD(bias)→FP32 GELU→F16 MUL_MAT` 的连续私有子图。第一 GEMM 仍用原 FP16 累加配置和 FP16 输出舍入；CUDA 中间 kernel 从该 FP16 结果 widening，按原 FP32 bias 和 GELU 计算，再写下一个 GEMM 的 FP16 输入。第二 GEMM 及其输出转换保持原样。非匹配形状、外部消费者/输出、非默认 cuBLAS compute/输出配置、Lt 调优保留旧路径；`GGML_CUDA_ORIN_VISION_FFN=0` 可在服务器启动前恢复旧路径。不要把进程内修改环境变量当作 CUDA graph 重配接口。
- **Expert 边界。** 仅完整 CUDA velocity-step 图的 16 层，共用 self/cross 两套 mask 和 positions，原 32 个小输入上传减为 4 个（代码路径计数）。每个 velocity step 以同一后端流批量提交动作与时间输入、计算图、验证标量和 velocity 读回，持锁排队并同步后才将结果交给主机 Euler；失败仍先 drain，保留所有非有限检查。CPU、单层图和仅 layer-chain 旧诊断模式保留原执行方式。未改 Euler 公式，不做十步整图捕获。

独立 CUDA/NVTX 跟踪（非性能采样）中，三路视觉实际命中 36 次融合，kernel 启动数由 1257 降到 1149；GEMM kernel 名称及次数相同，固定噪声动作位型相同。控制组 FFN 单元测试把 up 输出标为 `OUTPUT`，强制使用原路径；比较同形多次数据刷新和 CUDA Graph replay。另测禁用 CUDA Graphs、强制 F32 compute、F16 GEMM 的 F32 输出，均与各自参考路径逐位一致。

## 隔离 A/B（2026-12-20）

Jetson AGX Orin，SM 8.7、CUDA 13.2、Release、CUDA Graphs，现有 MAXN 未锁频。三路相同 JPEG、零状态、固定指令、固定 `50×32` FP32 噪声、四个 CPU 线程。ABBA 顺序、85 次/进程剔除前 5 次、每版本 160 个热态样本。对每个请求求三阶段之和再取 nearest-rank p95，不相加阶段 p95。仪器跟踪不参与测量。

| 阶段（ms） | 基线均值 | 融合与 Expert 优化均值 | 基线 p95 | 优化 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 128.95 | 110.71 | 130.70 | 112.38 |
| VLM prefill | 28.04 | 28.28 | 32.37 | 32.43 |
| AE | 87.40 | 85.75 | 89.80 | 89.49 |
| **三段合计** | **244.40** | **224.74** | **250.53** | **232.50** |
| 完整 policy | 246.72 | 227.07 | 252.88 | 234.75 |

独立消融中，仅视觉融合令 ViT 均值 **129.14→110.85 ms**；在该候选上再加 Expert 改动，另一轮的三段均值 **228.84→226.08 ms**，p95 **240.11→234.19 ms**。不同实验的百分比、样本不合并。六组固定噪声动作均与原版逐位一致，样本包含变化的三路图像、状态和指令；不能替代机器人任务验收。

## 打入后重新构建实测

独立重跑同口径 ABBA，每版本 160 个热态样本；基线为保留的 `35d069a` 构建。

| 阶段（ms） | 基线均值 | 正式构建均值 | 基线 p95 | 正式构建 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 128.80 | 110.67 | 130.62 | 112.01 |
| VLM prefill | 28.83 | 28.35 | 33.02 | 32.66 |
| AE | 88.44 | 85.48 | 96.85 | 87.43 |
| **三段合计** | **246.08** | **224.50** | **258.02** | **229.69** |
| 完整 policy | 248.41 | 226.80 | 260.36 | 231.99 |

最终构建三段 p95 减少 **28.33 ms（10.98%）**，仍高于目标 **29.69 ms**。视觉 FFN/转置/softmax 单测、CUDA 十步 sample 和 vision/policy reuse、六组固定噪声 HTTP 动作逐位回归均通过。

## 复测

可参考 [K/V 布局文档中的 CMake CUDA 配置和模型回归](smolvla-orin-kv-layout.md#正确性与复测)，另构建 `test-smolvla-vision-ffn` 并运行 `ctest -R '^test-smolvla-vision-ffn$' --output-on-failure`。`GGML_CUDA_ORIN_VISION_FFN=0` 仅关掉 FFN 融合，需重启服务器做对照；测本次两项的组合应使用 `35d069a` 的原版构建。按 [SmolVLA HTTP 示例](../README.md#smolvla-foreground-server-cpu--cuda)逐请求比较输出和阶段数据。该结果尚未达到 200 ms；后续优先评估其他视觉 GEMM 输出高低精度转换与 bias 的融合、Expert 有限值扫描分组，不放宽逐位门禁。
