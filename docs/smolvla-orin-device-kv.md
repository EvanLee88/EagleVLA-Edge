# Jetson AGX Orin：SmolVLA Prefix → Expert 设备 K/V 直连

验收目标为 **三路 ViT + VLM prefill + 十步 AE 的逐请求合计热态 p95 < 200 ms**。仅使用本机 Jetson AGX Orin、现有 SmolVLA F16 GGUF、三路 512×512 视觉输入和原十步采样；不启用 Flash Attention、权重量化或数值近似。基线 `1e5d198` 已包含[视觉 bias、分组诊断和 BF16 精确融合](smolvla-orin-element-probes.md)。

## 设备交接

- 默认 CUDA policy 采用 Prefix 层链和完整 Expert 步图、以及每请求 cross-K/V packing。此组合下，Prefix 完成后保留全部 16 层 canonical K/V 在原分配中，只读回诊断标量。设备 K/V 视图由私有同步 policy 请求临时持有，不在公共 API 返回，也不缓存跨请求内容。
- CUDA 设备一致才交接，不能把两个 scheduler 的 backend 对象指针当作物理设备标识。Prefix 流先同步，再在各 Expert 目标流排队 D2D；偶数层传入完整步图的固定 K/V 输入，奇数层传入已有 cross 准备图，再执行原 F32 projection 和原 packing。目标流在图使用前完成拷贝。原 K/V layout `64×5×tokens`、当前请求 mask、时间和 Euler 不变。
- 设备交接仅接收通过原 Prefix K、V 有限值诊断的输出。原本会在 Expert 对同一 canonical 值重复做的主机扫描，在私有设备路径上由已通过的 Prefix 检查覆盖；Expert 仍验证投影后的 cross K/V 和所有原动态检查点。公共 `forward()`/`sample()` 的主机 K/V 接口和 host 输入校验不变。无 CUDA 或使用任一对照图模式时仍走主机边界。显式 `SMOLVLA_DEVICE_KV=0` 可独立关闭该路径。
- 241 tokens 下，移除 32 份 canonical K/V 的 D2H 和后续 32 份 H2D（各 9,871,360 bytes 逻辑 payload），改为同设备 D2D；布局不被描述为零拷贝。实测的阶段差额包括 CPU 校验、分配、同步和设备执行时序变化，不能把它全归为传输带宽。

## 隔离验收（2026-12-20）

Jetson AGX Orin、CUDA 13.2、SM87、MAXN 未锁频、Release / CUDA Graphs、4 个 host threads。同一对 F16 模型、三路相同 JPEG、六维零状态、固定指令和固定 `50×32` float32 初始噪声。隔离候选只替换重编的 policy 和 action/Prefix 目标并重链接服务器，其他二进制和依赖与旧构建一致。四进程 ABBA，85 个定时请求/进程，剔除前 5 个，每版本 160 个热态样本。逐请求先求 `vit_ms + llm_prefill_ms + action_expert_ms`，再计算 nearest-rank p95。HTTP 推理另外报告，不计前置上传请求；不把单段 p95 相加。性能采样不运行 profiler。

| 阶段（ms） | 主机交接均值 | 设备交接均值 | 主机交接 p95 | 设备交接 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 104.58 | 103.98 | 105.89 | 106.47 |
| VLM prefill | 26.70 | 19.45 | 31.08 | 19.74 |
| AE（十步） | 76.53 | 68.22 | 80.00 | 70.64 |
| **三段合计** | **207.82** | **191.65** | **215.90** | **196.54** |
| 完整 policy | 210.16 | 193.95 | 218.34 | 198.89 |
| HTTP `/infer` | 213.66 | 197.40 | 221.68 | 202.35 |

两个候选块的三段 p95 分别 197.41、194.19 ms。单个样本仍可超过 200 ms（隔离候选最大 200.22 ms），这是 p95 目标，不是硬实时上限。RMSNorm、额外 GQA 和视觉输入转换组合另有隔离实测（p95 187.21 ms），但直连单独即可达到指标，因此本次没有合入额外实验；该数字不是发布构建结果。

## 正式构建：达到 200 ms 目标

打入设备直连自身的补丁、从主仓库源码重新构建后，再与 `1e5d198` 做一轮独立 ABBA，125 个定时请求/进程，丢弃前 5 个，两版本各 **240 个热态样本**。未混入隔离数据。

| 阶段（ms） | 基线均值 | 发布构建均值 | 基线 p95 | 发布构建 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 103.96 | 103.59 | 105.32 | 105.66 |
| VLM prefill | 26.12 | 19.45 | 30.40 | 19.59 |
| AE（十步） | 75.87 | 68.13 | 77.65 | 69.73 |
| **三段合计** | **205.95** | **191.17** | **211.19** | **193.98** |
| 完整 policy | 208.28 | 193.47 | 213.50 | 196.29 |
| HTTP `/infer` | 211.78 | 196.95 | 216.91 | 199.72 |

发布构建三段 p95 下降 **17.20 ms（8.15%）**，距 200 ms 有 **6.02 ms** 余量。候选两个进程块分别为 193.98、193.83 ms；本轮 240 个候选样本的三段最大值 196.32 ms。该结论只适用于这里的热态、模型、输入和设备，不保证冷启动、真实相机/机器人控制回路或未来运行始终小于 200 ms。三项 CUDA 单测及 CUDA Prefix/sample/policy 与 CPU policy 均通过；六组固定噪声 HTTP 动作逐位一致。

## 数值、回退和复测

六组固定噪声的 `50×6` 动作与主机路径逐位一致。模型级回归同句柄切换 `SMOLVLA_DEVICE_KV=0/1`，测试不同尺寸与内容、A→B→A、失败清空和恢复；公共 Prefix 测试仍对全部 16 层 K/V 逐位对照，AE 的十步 sample 仍对手工十步 Euler。没有验证真实机器人任务成功率。

按 [CUDA 编译与模型测试](smolvla-orin-kv-layout.md#正确性与复测)构建 `llama-server`、`test-smolvla-policy-reuse`、`test-smolvla-prefix-reuse`、`test-smolvla-sample-reuse`。使用 [SmolVLA HTTP 示例](../README.md#smolvla-foreground-server-cpu--cuda)固定噪声做 ABBA：可从同一构建分别设置 `SMOLVLA_DEVICE_KV=0` 和默认值启动独立进程；本报告则与保存的前一提交构建直接对照。记录 `timing_breakdown_ms` 并按上文口径计算。
