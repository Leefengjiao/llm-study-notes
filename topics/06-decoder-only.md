# 6. Decoder-only 架构

## 🎯 学习目标
- 理解 Decoder-only 架构的设计哲学
- 掌握 GPT 系列模型的演进脉络
- 理解 In-context Learning 的机制
- 了解 Llama、Mistral 等现代架构的改进

---

## 6.1 为什么是 Decoder-only？

### 架构演进

```
Encoder-Decoder (T5)  ── 为 Seq2Seq 任务设计
     │
Encoder-only (BERT)   ── 为理解任务设计
     │
Decoder-only (GPT)    ── 为通用生成任务设计 ← 🏆 当前主流
```

### Decoder-only 的优势

1. **统一框架**：所有任务（分类、生成、QA、翻译）都可以转化为文本生成
2. **训练-推理一致**：预训练（CLM）和推理（auto-regressive）完全一致
3. **In-Context Learning**：不需要微调，给示例就能适应新任务
4. **高度可扩展**：堆叠更多层就能持续提升能力
5. **简洁**：不需要 encoder，结构更简单

### 核心观察

> **预测下一个 token 这个简单的目标，居然能涌现出那么多高级能力。**
> — Ilya Sutskever

---

## 6.2 Causal Attention（因果注意力）

### Mask 机制

```
Q1: "我"     Q2: "喜欢"    Q3: "你"
   ↓            ↓            ↓
K1: "我"  →    ✓        ✓         ✓     = 能看到自己及之前的所有
K2: "喜欢" →   ✗        ✓         ✓
K3: "你"  →   ✗        ✗         ✓

下三角矩阵 = causal mask
```

实现上就是一个上三角 mask 矩阵，对角线及以下为 0，以上为 -inf：

```
mask = [
    [0, -inf, -inf],
    [0,   0,  -inf],
    [0,   0,    0 ],
]
```

这样 softmax 后，未来的位置注意力权重为 0。

### 为什么叫 Causal？

> 当前的 token 不能"看到"未来的 token——信息只能从过去流向未来，符合因果律。

---

## 6.3 GPT 系列演进

### GPT-1 (2018) — 开创

- 12 层 Transformer Decoder
- 117M 参数
- 在 BooksCorpus 上预训练
- 展示：预训练 + 微调 在多个 NLP 任务上 SOTA

### GPT-2 (2019) — 规模的力量

- 1.5B 参数（48 层）
- WebText（从 Reddit 爬取的 800 万网页）
- **Zero-shot 能力惊人**：没有任何微调，在多个任务上表现良好
- "Language Models are Unsupervised Multitask Learners"

### GPT-3 (2020) — 里程碑

- 175B 参数（96 层）
- 570GB 训练数据
- **In-Context Learning**：不用微调，给几个示例 + 指令就行
- 展示 Scaling Laws：效果随模型大小平滑提升

贡献：GPT-3 证明了大模型具有**涌现能力**（emergent abilities）。

### GPT-4 (2023)

- 未公开具体参数（据估计 ~1.7T, MoE）
- 多模态（文本 + 图像输入）
- 更强的推理能力
- RLHF 对齐显著提升可用性

| 代际 | 参数 | 特点 |
|------|------|------|
| GPT-1 | 117M | 证明预训练有效 |
| GPT-2 | 1.5B | 零样本能力 |
| GPT-3 | 175B | In-Context Learning, Scaling Laws |
| GPT-4 | ~1.7T (MoE) | 多模态, 强推理, 对齐 |

---

## 6.4 In-Context Learning（上下文学习）

### 什么是 ICL？

> **不给模型重新训练，只通过在 prompt 中提供示例，就能让模型完成新任务。**

```
分类任务示例（Zero-shot）：
  "将以下文本分类为正面或负面。\n这部电影很棒 → 正面"

分类任务示例（Few-shot）：
  "正面: 这部电影很精彩
   负面: 剧情很无聊
   正面: 演技非常出色
   负面: 画面太暗了
   → [输入]
   正面/负面?"
```

### ICL 与 Fine-tuning 的区别

| 维度 | In-Context Learning | Fine-tuning |
|------|--------------------|-------------|
| 是否需要额外训练 | ❌ 不需要 | ✅ 需要 |
| 数据需求 | 几个示例即可 | 需要高质量标注数据 |
| 适应性 | 可以随时切换任务 | 针对单一任务优化 |
| 推理成本 | 更长 prompt（含示例） | 推理更简短 |
| 适用场景 | 快速原型、多任务 | 生产部署、固定任务 |

### ICL 为什么 work？（几种假说）

1. **格式匹配**：模型在预训练中见过很多"示例→回答"的模式
2. **任务识别**：示例帮助模型识别当前任务类型
3. **元学习**：模型在训练时学会了"从上下文中学习"
4. **隐式梯度下降**：有工作（如 Dai et al. 2022）指出 attention 的计算过程和梯度下降有相似性

### 关键发现

- **示例质量比数量重要**：几个高质量的示例胜过几十个噪音示例
- **示例顺序有影响**：最新的示例往往影响最大（primacy + recency effect）
- **标签一致性重要**：label 和输入之间的对应关系比 label 本身重要

---

## 6.5 现代 Decoder-only 模型

### Llama (Meta)

| 版本 | 参数规模 | 上下文长度 | 关键改进 |
|------|----------|-----------|----------|
| Llama 1 | 7B/13B/33B/65B | 2K | LLaMA 证明了小模型 + 更多数据可以匹敌大模型 |
| Llama 2 | 7B/13B/70B | 4K | Grouped Query Attention |
| Llama 3 | 8B/70B/405B | 8K→128K | 高质量数据, 更强 tokenizer |
| Llama 3.1 | 8B/70B/405B | 128K | 扩展上下文, 改进后训练 |

Llama 的核心改进：
1. **Pre-normalization**：用 RMSNorm 替换 LayerNorm（简化版）
2. **SwiGLU**：用 SwiGLU 激活函数替换 ReLU/GELU
3. **Rotary Embedding (RoPE)**：替换 Sinusoidal PE
4. **Grouped Query Attention (GQA)**：共享 KV 头减少推理显存

### Mistral 系列

| 模型 | 参数 | 特色 |
|------|------|------|
| Mistral 7B | 7B | Global + Sliding Window Attention |
| Mixtral 8x7B | 46.7B (12.9B active) | MoE (Mixture of Experts) |
| Mixtral 8x22B | 141B (39B active) | 更大的 MoE |

### DeepSeek

| 模型 | 参数 | 特色 |
|------|------|------|
| DeepSeek-V2 | 236B (21B active) | MLA (Multi-head Latent Attention) 大幅降低 KV Cache |
| DeepSeek-R1 | 同上 | 推理能力极强, 展示了 RL 训练的价值 |

---

## 6.6 关键工程优化

### Grouped Query Attention (GQA)

> **多条 Query 共享同一组 Key-Value 头**，减少推理时的 KV Cache 大小。

```
标准 MHA:    8 Query × 8 Key × 8 Value    →  8 KV heads
GQA (2组):   8 Query × 4 Key × 4 Value    →  4 KV heads
MQA (极端):  8 Query × 1 Key × 1 Value    →  1 KV head
```

- **MHA** (Multi-Head Attention): 每个 Q 有自己独立的 K/V → 效果最好，KV Cache 最大
- **GQA** (Grouped Query Attention): 折衷 → 效果好，KV Cache 适中 ✅
- **MQA** (Multi-Query Attention): 所有 Q 共享 K/V → 效率最高，效果略降

### Sliding Window Attention

只在局部窗口内做 attention，全局通过层叠传递信息：

```
Window size = W: 每个 token 只看前 W 个 token
第 N 层每个 token 可以感知到 N×W 范围的信息（通过多层堆叠）
```

Mistral 使用一个超大 global 窗口 + 局部滑动窗口。

---

## ✅ 自测问题

1. Decoder-only 架构相比 Encoder-Decoder 有什么优势？
2. Causal Attention 的 mask 矩阵是如何工作的？为什么叫"因果"？
3. GPT-3 最核心的贡献是什么？In-Context Learning 和 Fine-tuning 有什么区别？
4. Llama 系列相比原始 Transformer 做了哪些改进？
5. Grouped Query Attention (GQA) 解决什么问题？MHA、GQA、MQA 有什么区别？
6. In-Context Learning 为什么可能 work？有几种主要假说？
7. MoE 架构（如 Mixtral）的原理是什么？为什么能提高效率？
8. 为什么 Llama 选择 RMSNorm 而不是 LayerNorm？SwiGLU 相比 ReLU 有什么优势？

---

## 📚 扩展阅读

- [GPT-1: Improving Language Understanding by Generative Pre-Training (2018)](https://s3-us-west-2.amazonaws.com/openai-assets/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [GPT-2: Language Models are Unsupervised Multitask Learners (2019)](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [GPT-3: Language Models are Few-Shot Learners (2020)](https://arxiv.org/abs/2005.14165)
- [Llama 2: Open Foundation and Fine-Tuned Chat Models (2023)](https://arxiv.org/abs/2307.09288)
- [Mistral 7B (2023)](https://arxiv.org/abs/2310.06825)
- [Rethinking Attention with Performers (2020)](https://arxiv.org/abs/2009.14794) — 关于 attention 效率

---

**🔗 上一篇: [Pre-training 详解](./05-pretraining.md)**
**🔗 下一篇: [监督微调 (SFT)](./07-sft.md)** ➡️
