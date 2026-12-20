# Jetson AGX Orin：视觉 bias、有限值与 BF16 融合

基线为 `e713abc`（[视觉 FFN 和 Expert 同步优化](smolvla-orin-vision-ffn.md)）。目标仍是 **三路 ViT + VLM prefill + 十步 AE 的逐请求合计热态 p95 < 200 ms**。保留原 F16 模型、相机、十步 Euler、原诊断和动作逐位一致的门禁。

## 实现

- **视觉 GEMM 后的 bias。** 对 SM 8.7、1024 个 token 的固定 768 输出维度，保留原 cuBLAS 形状、FP16 输出舍入和原 FP32 bias 加法，将 FP16 输出扩展和后续 bias 合并为一个 kernel。包含独立视觉投影及上一轮已融合 FFN 的 down GEMM。检查形状、连续布局、真实消费者、bias/输出不重叠与精度开关；不匹配走原路径。`GGML_CUDA_ORIN_VISION_BIAS=0` 可恢复原路径。
- **分组诊断。** 只对显式标记且在 CUDA 图中闭合的 SmolVLA `scale(0)→sum→add` 诊断子图分组，保留全部原检查点、消费与输出依赖。不创建同输入大小的 `scale(0)` 临时值，而是读取 FP32 指数位，任一 NaN/Inf 生成诊断 NaN，有限输入生成零。该 NaN 不进入模型运算，payload 无接口意义；不修改普通 SUM/ADD。从本组输出在图中逆向验证可省节点，遇非连续、外部消费者或源/目标重叠就回退。`GGML_CUDA_SMOLVLA_GROUP_PROBES=0` 使用旧诊断。
- **精确 BF16 元素融合。** 结合现有 BF16 round-trip fuse，将部分 ADD、MUL、SiLU 和前后 cast 合并；原 FP32 运算顺序、BF16 转换函数、舍入位置保留。只用于 SM 8.7、相符 shape/stride、实际单消费者，显式防止部分重叠；其他布局走原路径。`GGML_CUDA_ORIN_ELEMENT_ROUND=0` 关闭这些加法/乘法/SiLU 融合。所有对照开关应在服务器启动前设置。

## 隔离实测（2026-12-20）

Jetson AGX Orin、SM 8.7、CUDA 13.2、MAXN 未锁频，Release、CUDA Graphs，同一对 SmolVLA F16 GGUF。基线和候选交错 ABBA，85 次/进程剔除前 5 次，每版本 160 个热态样本。三路相同 JPEG、零状态、固定指令/`50×32` FP32 噪声、四个 CPU 线程；每次请求先求三阶段之和，再取 nearest-rank p95。不使用插桩时间作对照。

| 阶段（ms） | 基线均值 | 候选均值 | 基线 p95 | 候选 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 110.43 | 104.08 | 112.01 | 105.48 |
| VLM prefill | 27.95 | 26.33 | 32.28 | 30.44 |
| AE（十步） | 85.35 | 76.13 | 87.22 | 78.19 |
| **三段合计** | **223.73** | **206.54** | **229.95** | **212.40** |
| 完整 policy | 226.04 | 208.87 | 232.27 | 214.76 |

独立消融中：（1）仅视觉 bias 时三路 ViT 均值 **111.10→104.26 ms**；（2）在已有视觉项上加分组诊断，AE 均值 **85.85→80.29 ms**；（3）再加元素/BF16 融合，AE 均值 **80.22→76.16 ms**。不累加不同实验的 p95 或百分比；三项联合隔离 p95 仍比目标高 **12.40 ms**。

## 正式构建复测

从主仓库源码重建后独立重复 ABBA（每版本 160 个热态样本），未与隔离轮混算：

| 阶段（ms） | 基线均值 | 正式构建均值 | 基线 p95 | 正式构建 p95 |
|---|---:|---:|---:|---:|
| 三路 ViT | 110.37 | 104.18 | 111.87 | 105.83 |
| VLM prefill | 28.40 | 26.39 | 32.55 | 30.66 |
| AE（十步） | 85.75 | 76.13 | 89.15 | 79.76 |
| **三段合计** | **224.52** | **206.69** | **232.08** | **214.95** |
| 完整 policy | 226.85 | 209.04 | 234.41 | 217.30 |

正式构建的三段 p95 下降 **17.13 ms**，仍比目标高 **14.95 ms**。三项 CUDA 单测及 CUDA sample/Prefix/policy、六组固定噪声的 HTTP 动作逐位对照全部再次通过。

## 数值与复测

CUDA 单测对照真实旧图：视觉 FFN 含下游 bias 与可观察中间输出；分组诊断覆盖最大有限值、负零、子正规、±Inf、quiet/signaling NaN 和失败后的下一组输入；BF16 元素融合覆盖随机原始位型和多次 CUDA Graph replay。实际 F16 模型的手工十步 Euler、全部 16 层 Prefix K/V 与六组固定噪声下的 `50×6` HTTP 动作均逐位一致。测试覆盖诊断拒绝、形状变化与恢复。不代表真实机器人任务验收。

从仓库根目录按 [CUDA 复测配置](smolvla-orin-kv-layout.md#正确性与复现)构建，额外目标 `test-smolvla-vision-ffn`、`test-smolvla-probe-groups`、`test-smolvla-element-round`；通过 `ctest -R '^test-smolvla-(vision-ffn|probe-groups|element-round)$' --output-on-failure` 执行。HTTP 复测从 `timing_breakdown_ms` 取 `vit_ms`、`llm_prefill_ms`、`action_expert_ms`，逐请求求和再统计。
