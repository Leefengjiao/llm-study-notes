# 4. Transformer 架构

## 🎯 学习目标
- 掌握 Scaled Dot-Product Attention 的完整数学推导
- 理解 Multi-Head Attention 的设计动机
- 理解 Positional Encoding 的作用与原理
- 能够画出 Transformer Encoder-Decoder 的完整结构图

---

## 4.1 从 Attention 到 Transformer

### 为什么需要 Transformer？

RNN/LSTM 的根本问题：
1. **不可并行** — 必须按时间步顺序计算
2. **长距离遗忘** — 即使 LSTM 也很难捕获 >100 步的依赖
3. **梯度不稳定** — 时间方向上的梯度传递困难

Transformer 的解决方案（核心贡献）：
1. **Self-Attention** — 一次性看到所有位置 ✅ 并行、全局
2. **Multi-Head** — 从不同子空间学习不同的关系模式
3. **Positional Encoding** — 给模型注入位置信息（因为 Self-Attention 本身是置换不变的）

---

## 4.2 Scaled Dot-Product Attention（核心公式）

### 公式

这行公式是 **Transformer 中最重要的公式**：

```
Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V
```

### 逐行拆解

**Step 1: 计算注意力分数**
```
S = Q · Kᵀ      # shape: (seq_len_q, seq_len_k)
```
Q 中的每个位置和 K 中的每个位置算点积 → 相似度矩阵

**Step 2: 缩放**
```
S_scaled = S / √d_k    # d_k 是每个 head 的维度
```
🤔 **为什么需要缩放？**
- 当 d_k 很大时（比如 512），点积的方差随 d_k 线性增长
- 方差大 → softmax 的梯度趋于极端（接近 0 或 1）→ 梯度消失
- 除以 √d_k 保持方差为 1，让梯度更稳定

数学证明：假设 q, k ~ N(0, 1)，则 q·k 的方差 = d_k，标准差 = √d_k

**Step 3: Softmax 归一化**
```
A = softmax(S_scaled, dim=-1)
```
每行的权重和为 1 → "我关注每个位置多少"

**Step 4: 加权求和**
```
Output = A · V    # shape: (seq_len_q, d_v)
```
根据权重聚合 Value → "关注后的结果"

### 💡 一句话总结

> Self-Attention 就是**根据 Q 和 K 的相似度，从 V 中加权提取信息**。

### 三种 Attention

| 类型 | Q | K | V | 用途 |
|------|---|---|---|------|
| **Self-Attention** (Encoder) | X | X | X | 每个位置关注所有位置 |
| **Masked Self-Attention** (Decoder) | X | X | X | 每个位置只关注自己及之前 |
| **Cross-Attention** (Decoder) | X_dec | X_enc | X_enc | Decoder 关注 Encoder 输出 |

---

## 4.3 Multi-Head Attention

### 设计动机

**一个 attention 头只能学习一种关系模式**。比如一个头可能学到语法关系，另一个学到语义关系。

```
MultiHead(Q, K, V) = Concat(head₁, ..., head_h) · W_O

其中 head_i = Attention(Q · W_Qᶦ, K · W_Kᶦ, V · W_Vᶦ)
```

- h = 8 或 16（head 数量）
- d_k = d_model / h（每个 head 的维度）
- 总计算量 ≈ 单头注意力（因为每个 head 维度变小了）

### 直观理解

```
                      ┌─────────────┐
                      │   Concat     │
                      └──────┬──────┘
          ┌──────────────────┼──────────────────┐
         head₁            head₂    ...        head₈
          │                 │                   │
      ┌─────┐          ┌─────┐             ┌─────┐
      │Attn │          │Attn │     ...     │Attn │
      └──┬──┘          └──┬──┘             └──┬──┘
         │ Q₁ K₁ V₁       │ Q₂ K₂ V₂          │ Q₈ K₈ V₈
         │                │                   │
       W_Qᶦ             W_Q²                W_Q⁸
```

每个 head 看到的是**输入的不同投影**，所以可以关注不同方面。

---

## 4.4 Positional Encoding

### 为什么需要？

Self-Attention 是**置换等变 (Permutation Equivariant)** 的：
- "我打你" 和 "你打我" 在 Self-Attention 看来是一样的
- 如果不加位置信息，模型不知道词的顺序

### Sinusoidal Positional Encoding（原始 Transformer）

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**为什么这个设计好？**
1. **有界性**：sin/cos 值域 [-1, 1]，方便和 embedding 相加
2. **相对位置编码**：PE(pos+k) 可以表示为 PE(pos) 的线性变换 → 模型可以学到相对位置关系
3. **不需要训练参数**
4. **可外推**：可以处理比训练时更长的序列

### 现代方法

| 方法 | 说明 | 代表模型 |
|------|------|----------|
| **Sinusoidal** | 固定编码 | Transformer (原始) |
| **Learned PE** | 训练时学习位置 embedding | BERT |
| **RoPE (Rotary PE)** | 旋转矩阵编码相对位置 | **Llama**, GPT-NeoX |
| **ALiBi** | 线性偏置注意力 | MPT, Bloom |
| **NoPE** | 无位置编码 | 某些现代工作 |

### 💡 面试高频

> **RoPE** (Rotary Position Embedding) 是目前大模型（Llama、Mistral）的主流选择。
>
> 核心思想：**在 Q 和 K 上施加旋转矩阵**，使得点积结果自然地包含相对位置信息。
>
> 优势：相对位置、可外推、不需要额外参数。

---

## 4.5 Transformer 完整架构

### 结构图（文字版）

```
输出
 ↑
 │
 ┌──────────────────────┐
 │    Linear + Softmax   │  ← 输出投影
 ├──────────────────────┤
 │    Add & LayerNorm    │  ← 残差 + 归一化
 ├──────────────────────┤
 │   Feed-Forward (FFN)  │  ← MLP: 2层线性 + ReLU/GELU
 ├──────────────────────┤
 │    Add & LayerNorm    │  ← 残差 + 归一化
 ├──────────────────────┤
 │ Multi-Head Attention  │  ← Cross-Attention (Decoder 独有)
 ├──────────────────────┤
 │    Add & LayerNorm    │
 ├──────────────────────┤
 │  Masked Multi-Head    │  ← Masked Self-Attention (Decoder)
 │    Self-Attention     │
 ├──────────────────────┤
 │ Positional Encoding   │
 ├──────────────────────┤
 │  Input Embedding      │
 └──────────────────────┘
        ↑
    Decoder Input
```

### 每个模块的作用

| 模块 | 作用 | 关键点 |
|------|------|--------|
| **Embedding** | 将 token 映射为稠密向量 | 词向量 + 位置编码 |
| **Self-Attention** | 捕获序列内的依赖关系 | 每个位置看所有位置 |
| **Masked Self-Attention** | 防止看到未来信息 | 上三角 mask，对角线及以下可见 |
| **Cross-Attention** | Decoder 从 Encoder 获取信息 | Q 来自 Decoder，K/V 来自 Encoder |
| **FFN** | 每个位置独立的非线性变换 | 扩展再压缩维度 |
| **Add & LayerNorm** | 残差连接 + 归一化 | 解决深层网络训练问题 |

### Feed-Forward Network (FFN)

```
FFN(x) = W₂ · GELU(W₁ · x + b₁) + b₂
```

通常：d_ff = 4 × d_model（比如 d_model=768, d_ff=3072）

---

## 4.6 Encoder vs Decoder

| 特性 | Encoder (BERT) | Decoder (GPT) | Encoder-Decoder (T5) |
|------|----------------|---------------|---------------------|
| Attention | 双向 Self-Attention | 单向 Causal Attention | Encoder 双向 + Decoder 单向 |
| 适用任务 | 理解类（分类、NER、QA） | 生成类（文本生成、对话） | 序列到序列（翻译、摘要） |
| 代表模型 | BERT, RoBERTa, ALBERT | GPT-2/3/4, Llama, Mistral | T5, BART |

---

## 4.7 Transformer 为什么work？

1. **全局感受野**：一步看到所有位置（vs RNN 的逐步累积）
2. **并行计算**：可以同时计算所有位置的 attention（vs RNN 必须串行）
3. **长距离依赖**：任意两个位置之间只有 O(1) 条路径（vs RNN 的 O(n)）
4. **高度可扩展**：堆叠更多层、更大维度，效果持续提升

### 代价：O(n²) 的计算复杂度

这是 Transformer 的主要瓶颈：
- 序列长度 n 增加时，计算量按 n² 增长
- 处理长文本（如 100K tokens）需要特殊的优化方法

---

## ✅ 自测问题

1. 推导 Scaled Dot-Product Attention 的公式。为什么要除以 √d_k？
2. Multi-Head Attention 为什么比单头好？不同 head 可能会学到什么不同模式？
3. 为什么 Transformer 需要 Positional Encoding？Sinusoidal PE 有什么优点？
4. RoPE 和 Sinusoidal PE 相比有什么优势？
5. Encoder 的 Self-Attention 和 Decoder 的 Masked Self-Attention 有什么区别？
6. Transformer 的 FFN 是什么结构？为什么需要它？
7. Transformer 的计算复杂度是 O(n²)，这个 n² 的瓶颈在哪个模块？
8. 画出完整的 Transformer Decoder 结构图（含 Cross-Attention）。

---

## 📚 扩展阅读

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — **必读原论文**
- [The Annotated Transformer (Harvard)](http://nlp.seas.harvard.edu/2018/04/03/attention.html)
- [Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)
- [RoPE: Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)

---

**🔗 上一篇: [语言模型基础](./03-language-model-basics.md)**
**🔗 下一篇: [Pre-training 详解](./05-pretraining.md)** ➡️
