# 10. 推理优化

## 🎯 学习目标
- 理解 KV-Cache 的原理和优化
- 掌握常见的量化方法及其 trade-off
- 了解 Speculative Decoding 等加速策略
- 掌握推理服务的基本架构

---

## 10.1 自回归生成的瓶颈

### 生成过程的痛点

LLM 生成一个 token 的过程（以 Decoder-only 为例）：

```
Step 1: "我" → 计算 Attention → 输出 "喜欢"
Step 2: "我喜欢" → 计算 Attention → 输出 "你"
Step 3: "我喜欢你" → 计算 Attention → 输出 "。"
```

**关键问题**：Step 2 计算 "我喜欢" 的 Attention 时，从 Q₁ 到 Q₃ 全部重新算了一遍，**但实际上 "我"→"我" 和 "喜欢"→"我喜欢" 的计算在 Step 1 已经做过了。**

这就是推理优化的核心目标：**避免重复计算。**

---

## 10.2 KV-Cache

### 原理

KV-Cache 的核心思想：

> **把已经计算过的 Key 和 Value 缓存下来，每个新 token 只需要计算新位置的 Q、K、V，然后复用之前的 K、V。**

```
传统方法：
  每步重新计算所有位置的 Attention → O(n²)

KV-Cache 方法：
  Step 1: 计算 K₁, V₁ → 缓存
  Step 2: 计算 K₂, V₂ → 追加到缓存 → Attention 使用 [K₁,K₂], [V₁,V₂]
  Step 3: 计算 K₃, V₃ → 追加到缓存 → Attention 使用 [K₁,K₂,K₃], [V₁,V₂,V₃]
  ...
```

每步复杂度从 O(n²) 降到 O(n)（只算新 token 的 K、V，但要和全部缓存的 K、V 做 Attention）。

### 显存开销

KV-Cache 的显存消耗：

```
每个 token 需要存储: 2 (K + V) × n_layers × d_k × n_kv_heads × precision

例子: Llama-2-7B (32 layers, 8 KV heads, d_k=128, FP16)
  每个 token: 2 × 32 × 8 × 128 × 2 = 131,072 bytes ≈ 0.125 MB
  4096 tokens: 4096 × 0.125 MB ≈ 512 MB
  128K tokens: 128K × 0.125 MB ≈ 16 GB
```

| 模型 | KV Cache (4K 上下文) | KV Cache (128K 上下文) |
|------|---------------------|----------------------|
| Llama-2-7B (GQA×8) | ~0.5 GB | ~16 GB |
| Mistral 7B | ~1 GB | ~32 GB |
| Llama-2-70B (GQA×8) | ~2 GB | ~64 GB |

**KV-Cache 是长上下文推理的主要瓶颈。**

### KV-Cache 优化

| 方法 | 原理 | 效果 |
|------|------|------|
| **GQA / MQA** | 共享 KV 头 | 减少 KV 到 1/2 ~ 1/8 |
| **MLA** (DeepSeek) | 低秩分解 KV | 减少 ~75% |
| **PagedAttention** (vLLM) | 类虚拟内存管理 | 消除显存碎片 |
| **KVCache 量化** | 量化 KV 到 INT8/FP8 | 减半 |
| **KV 淘汰** | 丢弃不重要 token 的 KV | 自适应缩减 |
| **Window Attention** | 只保留窗口内 KV | 定长 KV |

---

## 10.3 量化 (Quantization)

### 核心思想

> **用更低精度的数据类型表示模型权重，减少显存占用并加速计算。**

### 量化层级

| 层级 | 精度 | 显存减少 | 质量损失 |
|------|------|---------|----------|
| FP32 | 32-bit | 基准 | 基准 |
| FP16 / BF16 | 16-bit | ~2x | 几乎无损失 |
| INT8 | 8-bit | ~4x | 轻微 |
| INT4 | 4-bit | ~8x | 较明显（但可接受） |
| NF4 (QLoRA) | 4-bit | ~8x | 更优的 4-bit 表示 |

### 常见方法

#### 训练后量化 (PTQ)

不需要额外训练，直接在推理时降精度：

| 方法 | 原理 | 特点 |
|------|------|------|
| **RTN** (Round-to-Nearest) | 直接四舍五入 | 简单，大模型效果尚可 |
| **GPTQ** | 逐层 Hessian 感知量化 | 效果好，需校准数据 |
| **AWQ** | 保留 salience channel 精度 | 比 GPTQ 更通用（流行） |
| **SmoothQuant** | 平滑激活值异常值 | 激活值 INT8 量化 |

#### 量化感知训练 (QAT)

在训练中模拟量化效果，让模型适应低精度。效果好但需要额外训练。

### 4-bit 量化比较

| 方法 | 背景 | 质量 | 流行度 |
|------|------|------|--------|
| NF4 (QLoRA) | 专为正态分布设计 | 好 | 高 |
| GPTQ 4-bit | 二阶近似 | 好 | 高 |
| AWQ 4-bit | 激活感知 | 很好 | ⭐ |
| GGUF (llama.cpp) | CPU 友好 | 好 | 高 |

---

## 10.4 推理加速技术

### Speculative Decoding

核心思想：**用小模型快速生成候选 tokens，大模型验证。**

```
1. 小模型（Draft Model）快速生成 k 个候选 tokens
2. 大模型（Target Model）并行验证这些 tokens
3. 接受符合条件的 tokens，拒绝的重新生成
```

**为什么有效？**
- 大模型的推理瓶颈在 memory bandwidth（逐 token 计算）
- 并行验证可以充分利用大模型的并行计算能力
- 如果小模型的接受率高（通常 70-90%），整体加速 2-3x

**关键点**：小模型和大模型的分布不能差太远。

### Flash Attention

> **通过分块 (tiling) 和重计算 (recomputation)，减少 HBM (高带宽内存) 的读写，加速 Attention 计算。**

Flash Attention 的贡献：
1. **不显式构建 S = QKᵀ 这个 N×N 矩阵**（显存从 O(N²) 降到 O(N)）
2. **分块计算**，将数据从 HBM 搬运到 SRAM 上处理
3. **检查点重计算**，在前向传播时不保存中间结果
4. IO-Aware 算法设计

### Continuous Batching

> **在推理服务中，不再等待一个请求完全结束后才开始下一个，而是动态地在 batch 中插入/移除序列。**

- 传统方法：静态 batch，等最慢的序列完成才返回
- Continuous Batching：每个请求的 prefill 和 decode 阶段动态调度

### 其他加速技术

| 技术 | 原理 | 加速比 |
|------|------|--------|
| **算子融合** | 合并多个 CUDA kernel | 1.2-1.5x |
| **vLLM / PagedAttention** | 高效显存管理 | 2-10x throughput |
| **Tensor Parallelism** | 多 GPU 分 tensor 计算 | 近似线性 |
| **Pipeline Parallelism** | 不同层在不同 GPU | 近似线性 |
| **INT8/FP8 计算** | 硬件加速低精度运算 | 2x |

---

## 10.5 推理服务架构

### 主流推理框架

| 框架 | 特色 | 适用场景 |
|------|------|----------|
| **vLLM** | PagedAttention、Continuous Batching | 通用推荐 |
| **TGI** (HuggingFace) | 成熟生态、支持多 LoRA | 集成 HF 生态 |
| **TensorRT-LLM** (NVIDIA) | 极致性能、算子融合 | 生产部署 |
| **llama.cpp** | CPU 友好、GGUF 格式 | 本地/边缘部署 |
| **SGLang** | Structured Generation | 复杂结构化输出 |

### Prefill vs Decode

| 阶段 | 说明 | 计算特性 | 优化重点 |
|------|------|----------|----------|
| **Prefill** | 处理完整 prompt | 计算密集型 | Flash Attention、并行 |
| **Decode** | 逐个生成 token | 内存带宽密集型 | KV-Cache、量化 |

---

## ✅ 自测问题

1. KV-Cache 的原理是什么？它如何降低推理的计算复杂度？
2. KV-Cache 是显存的主要消耗者，如何优化？
3. 量化为什么能加快推理速度？加速的主要来源是计算还是内存？
4. GPTQ 和 AWQ 量化方法的核心区别是什么？
5. Speculative Decoding 的工作原理是什么？加速的关键是什么？
6. Flash Attention 的核心优化思想是什么？
7. Prefill 阶段和 Decode 阶段的计算特征有什么不同？
8. Continuous Batching 为什么比 Static Batching 更好？

---

## 📚 扩展阅读

- [FlashAttention: Fast and Memory-Efficient Exact Attention (2022)](https://arxiv.org/abs/2205.14135)
- [Fast Inference from Transformers via Speculative Decoding (2022)](https://arxiv.org/abs/2211.17192)
- [GPTQ: Accurate Post-Training Quantization (2022)](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization (2023)](https://arxiv.org/abs/2306.00978)
- [vLLM: Efficient LLM Serving with PagedAttention (2023)](https://arxiv.org/abs/2309.06180)
- [Efficient Memory Management for LLMs (2023)](https://arxiv.org/abs/2309.06180)

---

**🔗 上一篇: [Prompt Engineering](./09-prompt-engineering.md)**
**🔗 下一篇: [RAG](./11-rag.md)** ➡️
