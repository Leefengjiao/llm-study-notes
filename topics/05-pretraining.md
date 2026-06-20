# 5. Pre-training 详解

## 🎯 学习目标
- 理解自监督预训练的核心思想
- 掌握 MLM 和 CLM 两种训练目标
- 理解 Scaling Laws 的结论和意义
- 了解数据准备的关键考量

---

## 5.1 预训练的核心思想

### 为什么需要预训练？

传统 NLP：为每个任务训练一个模型 → 成本高、数据少、效果差

预训练范式的核心突破：

```
预训练阶段：    海量无标注数据 → 学习通用语言知识（语法、语义、世界知识）
      ↓
下游任务：      少量标注数据 → 微调适配具体任务
```

### 自监督学习 (Self-Supervised Learning)

> **数据本身提供监督信号，不需要人工标注。**

两种主流的自监督范式：

1. **自回归 (Auto-regressive / Causal LM)**: 预测下一个词
2. **去噪自编码 (Denoising Auto-encoding / Masked LM)**: 预测被掩码的词

---

## 5.2 MLM (Masked Language Model)

### BERT 的做法

```
输入: 我 [MASK] 学习大模型
目标: 预测 "喜欢"
```

**具体策略**（以 BERT 为例）：

对每个 token 以 15% 的概率选中：
- 80% 替换为 [MASK]
- 10% 替换为随机词
- 10% 保持不变

### 为什么这样做？

| 策略 | 占比 | 目的 |
|------|------|------|
| [MASK] | 80% | 让模型学习利用上下文预测 |
| 随机词 | 10% | 减轻 [MASK] 在微调阶段不出现的 mismatch |
| 不变 | 10% | 鼓励模型关注真实输入分布 |

### MLM 的优点和局限

**优点**：
- 双向上下文 → 对 token 的理解更充分
- 适合"理解型"下游任务（分类、NER、QA）

**局限**：
- 预训练和微调不一致（引入 [MASK] token）
- 不能直接用于生成（需要额外 decoder 或 masked decoding 策略）
- 每个 batch 只看 15% 的 token → 训练效率低于 CLM

---

## 5.3 CLM (Causal Language Model)

### GPT 的做法

```
输入: 我喜欢 ___
目标: 预测 "学习"
```

每一步只看前面的 token，不能看到后面。

### CLM 的优势

1. **一致性**：训练和推理一致（都是 auto-regressive）
2. **无需微调即可生成**：天然适合文本生成
3. **In-Context Learning**：可以在推理时通过 few-shot 示例适应新任务
4. **无需特殊 token**：没有 [MASK] 带来的 mismatch

### CLM 的局限

- 只用单向上下文 → 某些理解任务不如 MLM 充分
- 每个位置的预测效率低（只看前面的 token）

### 💡 面试要点

> **为什么 GPT 系列选择 CLM 而不是 MLM？**
>
> GPT 的核心目标不是作为"特征提取器"做分类，而是作为**通用生成器**完成各种任务。CLM 的训练-推理一致性让模型能够在推理时通过 in-context learning 灵活适应，而且可以零样本地生成文本。你可以在推理时给 GPT 各种指令和示例，它不需要重新训练。

---

## 5.4 训练数据

### 数据构成（以主流模型为例）

| 模型 | 数据量 | 数据来源 | 数据特点 |
|------|--------|----------|----------|
| GPT-3 | 570GB | CommonCrawl, WebText2, Books, Wikipedia | 多样化 |
| Llama | 1.4T tokens | CommonCrawl (67%), Wikipedia, Books | 高比例 CC |
| Llama 2 | 2T tokens | 同上 + 更多过滤 | 注重质量 |
| Llama 3 | 15T+ tokens | 更大规模、更高质量过滤 | 质量优先 |
| DeepSeek-V2 | 8.1T tokens | 中文 + 英文多源 | 中英双语 |

### 数据处理的关键步骤

```
原始数据 → 去重 → 质量过滤 → 毒性过滤 → 隐私过滤 → 分词 → 混合
```

1. **去重 (Deduplication)**：去除重复文本（非常重要，防止记忆和训练效率低）
2. **质量过滤 (Quality Filtering)**：用分类器或 heuristic 过滤低质量文本
3. **隐私过滤**：去除 PII（个人信息）
4. **数据混合 (Data Mixing)**：不同来源按比例混合

### 数据配比的影响

- 代码数据提升推理能力
- 数学数据有独特分布
- 多语言数据占比影响多语言能力
- **数据质量比数量更重要**（Llama 3 的核心发现）

---

## 5.5 Scaling Laws

### 核心发现

Kaplan et al. (2020) 和 Chinchilla (Hoffmann et al., 2022) 的关键结论：

> **模型性能与三个因素有关：参数数量、数据量、计算量。三者按特定比例增长才能最优地提升性能。**

### Kaplan Scaling Laws (OpenAI, 2020)

```
Loss ∝ N^(-0.076)    # N = 参数数量
Loss ∝ D^(-0.095)    # D = 数据量
```

结论：**当计算预算 C 时，最优分配是大部分给模型参数。** → 导致模型越做越大。

### Chinchilla Scaling Laws (DeepMind, 2022)

> **推翻**了 Kaplan 的结论！

- 重新评估后发现：**模型参数和数据量应该同比例缩放**
- 对于给定的计算预算，大多数模型是**参数过多、数据不足**
- 最优策略：每次增大模型参数，数据量也按比例增大

| 计算预算 | Kaplan 最优 | Chinchilla 最优 |
|----------|-------------|-----------------|
| 1e21 FLOPs | 2.8B 参数 / 100B tokens | **400M 参数 / 200B tokens** |
| 1e22 FLOPs | 8.0B 参数 / 200B tokens | **1.2B 参数 / 400B tokens** |
| 1e23 FLOPs | 24B 参数 / 400B tokens | **4.5B 参数 / 1.2T tokens** |

### 对训练实践的启示

1. **不要只增大模型，也要增大数据量**
2. **在固定计算预算下，小模型 + 更多数据可能比大模型 + 较少数据更好**
3. 训练 7B 模型至少需要 **~200B tokens**
4. 训练 70B 模型至少需要 **~2T tokens**

### 扩展的 Scaling Laws

| 维度 | 规律 |
|------|------|
| **模型参数** | 越大越好，但收益递减 |
| **数据量** | 越多越好，与参数同比例 |
| **计算量** | 三者需平衡 |
| **批次大小** | 临界批次大小后收益递减 |
| **学习率** | 随模型增大而降低 |

### 💡 面试高频

> **Overshooting (过度训练)**：用小模型训练超过 Chinchilla 最优的数据量，可以在推理时获得更好的性能/计算折衷。这就是为什么有些小模型（如 Llama-3.2-1B）训练了远多于 Chinchilla 最优的数据。

---

## 5.6 训练稳定性

### 常见问题

| 问题 | 现象 | 解决方案 |
|------|------|----------|
| Loss Spike | loss 突然跳跃 | 梯度裁剪、重启 |
| 训练崩溃 | loss 变为 NaN | 降低学习率、检查输入数据 |
| 梯度消失/爆炸 | 梯度范数异常 | LayerNorm、Residual Connections |
| 不收敛 | loss 不下降 | 调整 LR schedule、检查数据 |

### 关键实践

- **Warmup**：学习率先线性上升再 cosine 下降
- **Gradient Clipping**：限制最大梯度范数（通常 1.0）
- **Mixed Precision Training**：FP16/BF16 + FP32 主权重
- **Z Loss**：DeepSpeed 稳定训练技巧

---

## ✅ 自测问题

1. 自监督预训练的核心思想是什么？它和传统监督学习有什么不同？
2. MLM 和 CLM 两种预训练目标各有什么优缺点？
3. BERT 的 MLM 策略中，为什么只有 80% 的 masked token 被替换为 [MASK]？
4. Chinchilla Scaling Laws 和 Kaplan Scaling Laws 有什么不同？这对训练实践有什么影响？
5. 训练数据为什么要去重？数据质量为什么会比数量更重要？
6. 预训练过程中常见的训练不稳定有哪些？如何缓解？
7. 什么是 Overshooting？它在什么场景下有用？

---

## 📚 扩展阅读

- [Scaling Laws for Neural Language Models (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361)
- [Training Compute-Optimal Large Language Models (Chinchilla, 2022)](https://arxiv.org/abs/2203.15556)
- [BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805)
- [Language Models are Few-Shot Learners (GPT-3, 2020)](https://arxiv.org/abs/2005.14165)
- [Llama 3 Technical Report (2024)](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)

---

**🔗 上一篇: [Transformer 架构](./04-transformer-architecture.md)**
**🔗 下一篇: [Decoder-only 架构](./06-decoder-only.md)** ➡️
