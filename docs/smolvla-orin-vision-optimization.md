# Jetson AGX Orin：SmolVLA F16 视觉延迟优化

在 Jetson AGX Orin（SM 8.7、CUDA 13.2.86、MAXN、未锁频）上，两个视觉优化叠加后，SmolVLA F16 完整 policy 的热态均值从 **357.86 ms 降至 282.94 ms（−20.94%）**，p95 从 **365.43 ms 降至 292.16 ms（−20.05%）**。六组固定噪声的 HTTP 验证输入与基线的 `50×6` FP32 动作逐位一致。未修改模型权重、输入分辨率或十步采样，Flash Attention 保持关闭。

## 优化范围

- **视觉 softmax**：只替换既有的 Orin 专用路径（SM 8.7、F32、`1024×1024×12×1`、无 mask、无 sinks、`max_bias=0`）。每行从 1024 个线程改为 256 个线程，每线程处理四列，但不在同一线程内提前合并四列。一级规约仍对每组连续 32 列使用原 warp XOR 树，二级规约按原顺序处理 32 个部分结果。最大值和求和使用不同的共享存储，避免覆盖仍可能被读取的最大值部分结果。其他形状、CUDA 设备及 CPU 路径不受该内核改动影响。
- **SmolVLA RGB 预处理和输入暂存**：用 256 项表保存 `(float) value / 255.0f` 的原舍入结果，保留横向再纵向的双线性插值、padding 和归一化表达式。校验预处理缓冲区的长度后，将其直接移入单图 batch，省去两次全量复制和一次缓冲区清零。仍执行 HWC→CHW、设备上传和完整视觉计算，不缓存图像内容。该改动对 SmolVLA 的 CPU 和 CUDA 路径均生效。

## Jetson 实测（2026-12-10）

基线为 `c89df03`，Release、`GGML_CUDA=ON`、`GGML_CUDA_GRAPHS=ON`、CUDA 架构 `87`。候选使用同一构建的对象和依赖，仅在隔离目录重编并重链接受影响的 CUDA 库和服务器实现库。各轮 A/B 独立进行，顺序 `A → B → B → A`。每块新启动一个持久服务器，65 次热身及定时请求，丢弃前 5 次，共 120 个热态样本/版本；p95 使用 nearest rank。单请求依序提交三路 `tools/mtmd/test-1.jpeg`、六个归一化的零状态分量及指令 `pick up the object and place it into the tray`。噪声固定，CPU 线程数为 4。HTTP 客户端数据仅计 `/infer`，不包含前置的 reset、图像及状态请求。

| 阶段（ms） | 基线均值 | 叠加均值 | 基线 p50 | 叠加 p50 | 基线 p95 | 叠加 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 三路 ViT | 217.04 | 141.74 | 215.79 | 141.32 | 223.75 | 145.57 |
| Prefix prepare | 1.93 | 1.94 | 1.93 | 1.93 | 1.97 | 2.00 |
| Prefix prefill | 39.41 | 39.39 | 39.16 | 38.88 | 41.53 | 41.55 |
| Expert（十步） | 99.10 | 99.48 | 98.95 | 98.94 | 100.73 | 102.26 |
| **完整 policy** | **357.86** | **282.94** | **356.69** | **281.97** | **365.43** | **292.16** |
| HTTP `/infer` | 361.46 | 286.49 | 360.27 | 285.50 | 368.96 | 295.81 |

两轮独立消融实验中，仅更换 softmax 将完整 policy 均值从 **357.77 ms 降至 301.04 ms**；在已启用 softmax 的对照中，再加入 RGB 优化将均值从 **300.28 ms 降至 283.24 ms**。总收益使用上面的直接对照，不相加不同实验的百分比。Expert 没有改动，阶段 p95 的小幅回升不应视为 Expert 加速。结果限于该设备、模型和输入配置。

## 数值验证与复测

- CUDA events 微基准覆盖有限值、正负零、`±FLT_MAX`、随机位型及无穷大；新旧 kernel 的 62,914,560 个 FP32 输出逐位一致，内核中位数为 **2.122 → 0.626 ms**。该计时不代表完整推理延迟。
- `test-smolvla-vision-softmax` 在实际 CUDA 图上通过；RGB 标量对照覆盖 1,402 组和全部 256 个字节值。三组 CUDA、单组 CPU 的视觉 embedding 分别与同后端基线逐位一致。模型级 CUDA vision/policy reuse 覆盖图像内容和尺寸变化、同句柄复用、失败清零及恢复。

在仓库根目录构建并运行回归，模型为一对匹配的 SmolVLA F16 GGUF：

```bash
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-orin --target llama-server test-smolvla-preprocess \
  test-smolvla-vision-softmax test-smolvla-vision-reuse test-smolvla-policy-reuse -j 8
ctest --test-dir build-orin -R '^test-smolvla-(preprocess|vision-softmax)$' --output-on-failure
MODEL_DIR=/path/to/smolvla_gguf/f16
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-vision-reuse "$MODEL_DIR/mmproj-smolvla.gguf"
SMOLVLA_BACKEND=cuda ./build-orin/bin/test-smolvla-policy-reuse \
  "$MODEL_DIR/smolvla-main.gguf" "$MODEL_DIR/mmproj-smolvla.gguf"
```

HTTP 复测见 [README 的 SmolVLA 启动及调用说明](../README.md#smolvla-foreground-server-cpu--cuda)。基线和当前版本分别构建，使用同一份模型、噪声文件（`SMOLVLA_ACTION_NOISE_BIN`，`50×32` 个 float32）、图像与指令；工作线程使用 `-t 4 -tb 4`，同设置下顺序交错运行。比较响应的 `timing_breakdown_ms` 与 `action_final`；普通性能采样不要开启 profiler。更早的优化及不同基线见 [CUDA 优化记录](smolvla-cuda-optimization-plan.md)。
