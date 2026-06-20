# 面试题：Transformer 篇

> 难度：⭐ ~ ⭐⭐⭐
> 相关主题：Transformer 架构、Attention、位置编码

---

## Q1: 🪜 写出 Scaled Dot-Product Attention 的公式。为什么需要 scaling？

⭐⭐ **进阶**

**公式**：
```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

**为什么需要除以 √d_k？**
- 假设 q, k 的每个分量独立同分布，均值为 0，方差为 1
- 则 q·k 的方差 = d_k，标准差 = √d_k
- 如果不 scaling，当 d_k 很大时，点积的方差很大
- softmax 在输入值很大时会进入饱和区 → 梯度非常小 → 梯度消失
- 除以 √d_k 将方差拉回到 1 → softmax 梯度合理

---

## Q2: 🪜 Multi-Head Attention 为什么比单头好？

⭐⭐ **进阶**

**一句话**：不同 head 可以学习输入中不同位置的**不同关系模式**。

**展开**：
- 每个 head 的 W_Q, W_K, W_V 将输入投影到不同的子空间
- 一个 head 可能学语法关系，另一个学语义关系
- 多个 head 的输出拼接后做线性变换 → 综合不同视角
- 计算量不变（每个 head 维度 d_k = d_model / h）

**常见追问**：
- 🤔 h 怎么选？（答：通常 8 或 16，太小不够多样，太大每个 head 表达能力不足）

---

## Q3: 🪜 什么是 Causal Attention / Masked Self-Attention？

⭐⭐ **基础**

Causal Attention 限制每个 token 只能看到**自己及之前**的 token，不能看到未来的 token。

**实现**：用上三角 mask 矩阵，未来位置设为 -inf，这样 softmax 后权重为 0。

```
mask = [
    [0,   -inf, -inf],
    [0,    0,   -inf],
    [0,    0,    0  ]
]
```

**为什么需要**：Decoder-only 模型自回归生成时，不能"偷看"未来的 token，否则训练时模型会走捷径（直接复制答案而不是学习推理）。

---

## Q4: 🪜 RoPE (Rotary Position Embedding) 的原理是什么？为什么好？

⭐⭐⭐ **深入**

**核心思想**：对 Q 和 K 的向量施加旋转，使得内积结果自然地包含相对位置信息。

**原理**：
- 对 Q 的第 m 个位置旋转 m·θ 角度，对 K 的第 n 个位置旋转 n·θ 角度
- Q_m · K_n 的内积结果包含 (m-n) 的相对位置信息

**优点**：
1. **相对位置编码** — 关注的是相对距离而非绝对位置
2. **可外推 (Extrapolation)** — 可以处理比训练时更长的序列
3. **无额外参数** — 不需要训练位置 embedding

**与 Sinusoidal PE 的对比**：
- Sinusoidal PE 是对输入 embedding 加位置信号
- RoPE 是直接改造 Attention 计算，在 Q 和 K 上施加旋转

---

## Q5: 🪜 Transformer 的计算复杂度为什么是 O(n²)？瓶颈在哪里？

⭐⭐ **进阶**

Self-Attention 的 Q·Kᵀ 计算需要 N×N 的矩阵乘：
```
Q (N×d) · Kᵀ (d×N) → S (N×N)
```
这是 O(N²·d) 的复杂度。后续 softmax 和 ·V 也是 O(N²)。

**瓶颈**：序列长度 N 增大时，计算量和显存都按 N² 增长。

**缓解方法**：
- 滑动窗口 Attention（Mistral 等）
- Flash Attention（不显式构建 N×N 矩阵）
- Sparse Attention（只计算部分位置）

---

## Q6: 🪜 为什么 FFN (Feed-Forward Network) 通常 d_ff = 4×d_model？

⭐⭐ **进阶**

FFN 的结构：
```
FFN(x) = W₂ · GELU(W₁ · x + b₁) + b₂
```

中间维度 d_ff = 4×d_model 是一个经验值。

**直觉**：FFN 每个位置独立做非线性变换，相当于**将信息投影到高维空间展开，再压缩回原维度**。类似"把信息展开仔细思考再压缩"。

**变体**：
- 原始 Transformer：2 层线性 + ReLU
- GPT-2 以后：GELU
- Llama 等：SwiGLU → 中间维度变为 8/3 × d_model（约 2.67 倍）

---

## Q7: 🪜 为什么 Transformer 需要 Residual Connection？

⭐⭐ **进阶**

**核心作用**：
1. **缓解梯度消失** — 梯度可以沿着"捷径"直接传到浅层
2. **信息保留** — 原始输入信息可以绕过非线性变换直达深层
3. **训练更稳定** — 减轻深层网络的学习负担

公式：output = Layer(x + Sublayer(x))

---

## Q8: 🪜 Grouped Query Attention (GQA) 的原理是什么？

⭐⭐⭐ **深入**

**痛点**：Multi-Head Attention (MHA) 中每个 head 都有独立的 K、V，KV-Cache 占用巨大。

**GQA 方案**：多条 Query 共享同一组 Key-Value Head。

```
MHA:   8 Query × 8 K × 8 V    →  8 KV heads
GQA-2: 8 Query × 4 K × 4 V    →  4 KV heads (2 queries 共享 1 KV)
MQA:   8 Query × 1 K × 1 V    →  1 KV head
```

**效果**：
- GQA 可以在几乎不损失质量的情况下，将 KV-Cache 减半
- Llama 2 / 3 都使用了 GQA
- 是推理加速的重要技术之一

---

## Q9: 🪜 Attention 的 Q、K、V 分别代表什么？为什么这样命名？

⭐⭐ **进阶**

| 符号 | 全称 | 比喻 | 作用 |
|------|------|------|------|
| Q | Query | 当前词的"查询" | 我要找什么 |
| K | Key | 所有位置的"键" | 我有什么 |
| V | Value | 所有位置的"值" | 找到后获取什么 |

**检索系统类比**：
```
你想在图书馆找书 (Q) → 查目录 (K) → 找到匹配的书 → 拿书 (V)
```

---

## Q10: 🪜 说说 Encoder-only、Decoder-only、Encoder-Decoder 的适用场景。

⭐⭐ **进阶**

| 架构 | 理解能力 | 生成能力 | 典型任务 |
|------|----------|----------|----------|
| Encoder-only (BERT) | 强 (双向) | 弱 | 分类、NER、情感分析 |
| Decoder-only (GPT) | 单向 | 强 | 对话、写作、代码生成 |
| Encoder-Decoder (T5) | 强 | 强 | 翻译、摘要、问答 |

**为什么 Decoder-only 成为主流？**
- 统一框架：所有任务都是"预测下一个 token"
- 训练-推理一致：CLM 训练和自回归生成完全一致
- In-Context Learning：可以在推理指令适应新任务
- 简洁：不需要 encoder，scaling 更容易

---

## 📌 进阶题

### Q11: Flash Attention 的核心优化思想是什么？

⭐⭐⭐ **深入**

1. **分块 (Tiling)**：不显式计算完整的 N×N 注意力矩阵，而是分块处理
2. **重计算 (Recomputation)**：前向不保存中间结果，反向重新计算
3. **IO-Aware**：最小化 HBM 和 SRAM 之间的数据搬运

**效果**：显存从 O(N²) 降到 O(N)，速度提升 2-4x。

### Q12: 什么是 "Lost in the Middle" 现象？

⭐⭐ **进阶**

当给 LLM 很长的上下文时，模型倾向于记住**开头和结尾**的信息，但**中间部分**的信息容易被"遗忘"。

**启示**：
- 在 prompt 中把最重要的信息放在开头或结尾
- RAG 中重排检索结果，把最相关的结果放在最前

### Q13: ALiBi (Attention with Linear Biases) 是什么？

⭐⭐⭐ **深入**

ALiBi 不对输入 embedding 加位置编码，而是在 Attention 分数上加一个**与距离成正比的线性偏置**。

```
Attention(Q, K, V) = softmax(Q·Kᵀ - m·|i-j|) · V
```

其中 m 是每个 head 特有的斜率。

**优点**：
- 可以外推到更长的序列
- 不需要位置 embedding 参数
- 实现简单

### Q14: 为什么 Llama 用 RMSNorm 而不是 LayerNorm？

⭐⭐⭐ **深入**

LayerNorm：
```
LN(x) = γ · (x - μ) / √(σ² + ε) + β
```

RMSNorm：
```
RMSNorm(x) = γ · x / √(mean(x²) + ε)
```

RMSNorm 去掉了均值中心化（减均值）和偏置 β。它假设数据本身已经是 zero mean。

**为什么有效**：Transformer 的中间表示通常已经是 zero mean（因为之前的 LayerNorm），所以 RMSNorm 等价但省去了计算均值的开销。

### Q15: SwiGLU 激活函数为什么好？

⭐⭐⭐ **深入**

```
SwiGLU(x) = Swish(W₁x) ⊗ (W₂x)     # 门控机制
Swish(x) = x · σ(βx)                # GELU 的近似
```

**为什么好**：
- **门控机制**：类似 LSTM 的门控，可以选择性传递信息
- **平滑性**：比 ReLU 的导数更平滑，训练更稳定
- **实证效果**：在多种任务上优于 ReLU/GELU

---

**🔗 [基础篇](./01-basics.md) | [← 返回索引](./README.md) | [训练与微调篇 →](./03-training.md)**
