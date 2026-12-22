# SmolVLA CUDA：GQA V 布局融合

从 `2f1c0cb`（[Prefix→Expert GPU K/V 直连](smolvla-orin-device-kv.md)）继续优化。保持现有 F16 GGUF、三路 512×512 视觉输入、十步 Euler，以及固定噪声动作的逐位验收。只改变 CUDA resident Prefix/Expert 中 V 的值布局，不改变公开 host API。

## 实现与分派

原路径把 compact V `[64,5,T]` 先展开三个相邻头，再转置并物化连续 `[T,64,15]`。新路径先建立 `[T,64,1,5]` 的 view，再直接物化目标布局。限定的 CUDA tiled kernel 按 `uint32_t` 原样拷贝，输出头 `h` 仍从输入头 `h/3` 读：`dst[t + T*(d+64*h)] = src[d + 64*(h/3+5*t)]`。不改变 K、GEMM 形状或布局、浮点规约、BF16 舍入、mask 或诊断。匹配时检查 F32、精确步幅、token 上限、对齐和源/目标不重叠；未匹配的 REPEAT 仍走通用 CUDA 实现。

| 设备 | 默认 | 启动前设置 `SMOLVLA_GQA_PACK_VALUES=1` |
|---|---|---|
| Jetson Orin（SM87） | 启用 | 启用 |
| Jetson Thor（SM110） | 保留旧布局 | 实验性启用 |
| 其他架构、CPU 或旧 CUDA 后端 | 保留旧布局 | 保留旧布局 |

`SMOLVLA_GQA_PACK_VALUES=0` 在两台设备上都保留旧布局。后端通过设备能力查询控制构图；配置适用于整个进程，请用独立进程切换，避免把 CUDA 图重放误作新路径。Thor 的两份修改 CUDA 翻译单元已在 CUDA 13.2 下以 `sm_110` 编译通过；**没有在 Thor 实机运行，也没有 Thor 性能或位级验收结论**。

## Orin 隔离测量（2026-12-22）

Jetson AGX Orin、Release、CUDA 13.2、SM87、CUDA Graphs ON、MAXN 未锁频；两边保留同一套已发布视觉优化、设备 K/V 直连和 4 个主机线程，只在隔离候选重编实际改动的对象。相同 F16 GGUF、三路相同 JPEG、六维零状态、固定指令与 `50×32` FP32 噪声。独立进程 ABBA，每进程 85 次定时请求、弃前 5 次，两版本各 160 个热态样本；统计时先按请求求 `vit_ms + llm_prefill_ms + action_expert_ms`，再取 nearest-rank p95。无 profiler 参与性能采样，不相加三段 p95。

| 阶段（ms） | 旧均值 | 候选均值 | 旧 p95 | 候选 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 104.19 | 104.53 | 106.38 | 106.92 |
| VLM prefill | 19.48 | 19.00 | 19.74 | 19.31 |
| AE（十步） | 68.71 | 66.44 | 70.82 | 68.85 |
| **三段合计** | **192.38** | **189.98** | **195.99** | **194.10** |
| 完整 policy | 194.71 | 192.30 | 198.32 | 196.40 |

三段 p95 减少约 1.90 ms。这次两边的视觉实现和开关一致，未重复使用早期重链接改变了视觉路径的实验数据。未修改的 ViT 时间小幅波动，不归于 GQA。

## 正式构建复测

按同口径用保存的 `2f1c0cb` 构建与应用后重编的服务器做独立 ABBA，每进程 125 次定时请求、弃前 5 次，各 240 个热态样本，不与隔离轮合并。

| 阶段（ms） | 旧均值 | 发布均值 | 旧 p95 | 发布 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 103.75 | 103.61 | 106.04 | 105.83 |
| VLM prefill | 19.37 | 18.98 | 19.98 | 19.12 |
| AE（十步） | 68.25 | 66.01 | 70.08 | 67.36 |
| **三段合计** | **191.36** | **188.60** | **194.90** | **191.18** |
| 完整 policy | 193.66 | 190.93 | 197.20 | 193.48 |

三段 p95 缩短 **3.72 ms（1.91%）**。两个候选块的三段 p95 分别为 191.05、191.38 ms；未修改的阶段差异不全部归因于本改动。发布构建再次通过布局单测、CUDA Prefix/sample/policy reuse 和六组固定噪声 HTTP 逐位比较。独立真实模型 NVTX 跟踪的一个热态请求中，Prefix 有 15 次、Expert 有 88 次专用 CUDA kernel 启动；跟踪不参与性能统计。

## 复测与 Thor 资格验证

`test-smolvla-gqa-value-layout` 用原图和显式 CPU 索引做位级 oracle，覆盖 1/31/32/33/241/291/974/1024 tokens、尾块、符号零、NaN payload、Infinity 与多次图重放。Orin 分别测 `SMOLVLA_GQA_PACK_VALUES=0/1`；独立 Nsight 跟踪在单测中确认了专用 kernel 启动。模型验收比较全部 16 层 K/V、手工十步 Euler 和六组固定噪声 HTTP 动作，并覆盖变长、失败清空和恢复。

在同设备对比自身旧路径。从项目根用 `-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87`（Orin）或 `110`（Thor）和支持该架构的工具链构建 `llama-server`、`test-smolvla-gqa-value-layout`、`test-smolvla-prefix-reuse`、`test-smolvla-sample-reuse`、`test-smolvla-policy-reuse`。使用两个独立的进程以 `SMOLVLA_GQA_PACK_VALUES=0/1` 做 ABBA，按[设备 K/V 文档](smolvla-orin-device-kv.md#数值回退和复测)固定模型和输入。先确认逐位及 kernel 命中，后在 Thor 上比较分段与三段合计 p95，再决定是否改成默认。无需改 F16 输出精度、采样步数或开启 Flash Attention。
