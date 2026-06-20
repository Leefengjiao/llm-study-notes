# 3. 语言模型基础

## 🎯 学习目标
- 理解语言模型的定义和评估指标
- 掌握 N-gram 语言模型的原理与局限性
- 理解神经网络语言模型 (NNLM) 的改进
- 掌握 Perplexity 的计算和意义

---

## 3.1 什么是语言模型？

### 定义

> 语言模型 (Language Model, LM) 给一段文本序列分配一个概率：
> **P(w₁, w₂, ..., wₙ)** = 这段文本出现的概率

### 两种视角

**Auto-regressive LM（自回归，从左到右）**:
```
P(w₁, w₂, ..., wₙ) = P(w₁) · P(w₂|w₁) · P(w₃|w₁,w₂) · ... · P(wₙ|w₁,...,wₙ₋₁)
```
这就是「Chain Rule of Probability」，也是 GPT 系列使用的范式。

**Masked LM（掩码，双向上下文）**:
```
Predict [MASK] from left AND right context → ["I", "[MASK]", "you"] → "love"
```
这是 BERT 使用的范式。

### 核心能力

一个训练好的语言模型可以：
1. **打分**：比较 "I love you" 和 "I you love" 哪个更可能 → 评估文本流畅度
2. **生成**：采样预测下一个词 → 生成新文本
3. **表征**：从预训练中学到的隐层表示 → 迁移到下游任务

---

## 3.2 N-gram 语言模型

### 核心思想

N-gram 做了一个**强假设**：第 n 个词只与前 n-1 个词有关。

```
Bigram (2-gram): P(wₙ|w₁,...,wₙ₋₁) ≈ P(wₙ|wₙ₋₁)
Trigram (3-gram): P(wₙ|w₁,...,wₙ₋₁) ≈ P(wₙ|wₙ₋₂, wₙ₋₁)
```

### 概率计算

使用**极大似然估计 (MLE)**：
```
P(wₙ|wₙ₋₁) = count(wₙ₋₁, wₙ) / count(wₙ₋₁)
```

### 实际问题：稀疏性

即使 3-gram，也有很多组合在语料中从未出现过 → count = 0 → 整个序列概率为 0。

解决方案：**平滑 (Smoothing)**
- **Add-1 (Laplace) Smoothing**: 每个计数 +1
- **Kneser-Ney Smoothing**: 更智能的降权方法（效果最好）
- **Backoff**: 回退到低阶 n-gram

### N-gram 的痛点（面试高频）

| 问题 | 说明 |
|------|------|
| **稀疏性** | n 越大越严重，大部分 n-gram count = 0 |
| **缺乏泛化** | "猫在垫子上" 和 "狗在毯子上" 在 N-gram 眼中没有关联 |
| **固定上下文** | n 是固定的，不能动态调整 |
| **无法捕获长距离依赖** | n=3 时只能看前 2 个词 |

> 这些痛点正是 NNLM 和 Transformer 要解决的问题。

---

## 3.3 神经网络语言模型 (NNLM)

### NNLM (Bengio et al., 2003)

**突破**：用一个前馈神经网络替代 N-gram 的计数统计。

```
输入: w₁, w₂, ..., wₙ₋₁
→ Embedding 层: 每个词映射为稠密向量
→ 隐藏层: tanh(W · [e₁;...;eₙ₋₁] + b)
→ 输出层: Softmax(V · h + b) → P(wₙ|前文)
```

**深刻 insight**：词向量是在训练过程中**自动学到**的副产品。
- 相似的词在 embedding 空间中靠近
- 对于训练数据中没有的 n-gram，只要词相似就可以泛化

### 为什么 NNLM 比 N-gram 好？

| 方面 | N-gram | NNLM |
|------|--------|------|
| 泛化能力 | 无——需要精确匹配 | 强——语义相似的上下文可以泛化 |
| 处理未见过的组合 | 分配到 0 或极小概率 | embedding 相似度可提供合理概率 |
| 长上下文能力 | 受限于 n（通常 ≤ 5） | 理论上可以更长（受限于计算） |
| 参数数量 | 指数级增长 |

### RNN-LM

把 NNLM 的前馈网络换成 RNN，捕获更长上下文：

```
h_t = RNN(h_{t-1}, e_t)
P(w_{t+1}|w₁,...,w_t) = Softmax(W · h_t)
```

RNN-LM 可以**理论上无限长**的上下文——但实际受梯度消失限制。

---

## 3.4 评估：困惑度 (Perplexity)

### 定义

**Perplexity** 是评估语言模型最常用的指标。

```
PPL = 2^(-1/N · Σ log₂ P(wᵢ|w₁,...,wᵢ₋₁))
   = exp(-1/N · Σ log P(wᵢ|前文))
```

### 直观理解

> **Perplexity = 模型每次预测时的"平均困惑程度"**

- PPL = 1: 完美——模型 100% 确定
- PPL = 50: 模型平均在 50 个词里犹豫
- PPL = |V|: 和随机猜一样差（V 是词表大小）

### 举个例子

假设词表大小 V = 10000：
- 随机猜测的 PPL = 10000
- 好的 N-gram: PPL ≈ 200-500
- 好的 NNLM: PPL < 100
- GPT-3/4 在某些任务上 PPL < 20

### ⚠️ 注意事项

1. **PPL 只在相同词表下可比** — 不同分词方法会导致不同的 PPL
2. **PPL 低 ≠ 任务表现好** — 一个专门写"the the the"的模型 PPL 可能很低但对 NLP 任务毫无帮助
3. **PPL 偏向确定性** — 惩罚模型在不确定时的"犹豫"

---

## 3.5 从统计到神经：范式转变

```
N-gram (统计)             NNLM (神经)              Transformer (现代)
─────────────           ─────────────             ─────────────
稀疏计数                  稠密向量                双向/自回归上下文
无泛化                    有泛化                  深度分层表示
固定 n                    可调窗口                 全局注意力
指数级参数增长            参数共享                 参数高效
```

这个演进路径，每一步都在解决上一步的问题：
1. N-gram → NNLM：从计数到学习，**解决稀疏性**
2. NNLM → RNN-LM：**变长上下文**
3. RNN → Transformer：**并行计算 + 长距离依赖**

---

## ✅ 自测问题

1. 用自己的话解释什么是语言模型，它有哪些核心能力？
2. N-gram 语言模型的最大缺点是什么？NNLM 如何克服它？
3. Perplexity 的数学定义是什么？PPL=100 意味着什么？
4. 为什么不能直接用交叉验证集上的 PPL 来比较两个不同 tokenization 的模型？
5. "猫在垫子上" 和 "狗在毯子上" — N-gram 认为它们非常不同，但 NNLM 能理解相似性，为什么？
6. 自回归语言模型和掩码语言模型的区别是什么？各有什么优缺点？

---

## 📚 扩展阅读

- [Bengio et al. (2003): A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- [Speech and Language Processing (Ch. 3, Jurafsky & Martin)](https://web.stanford.edu/~jurafsky/slp3/)
- [The Unreasonable Effectiveness of Recurrent Neural Networks (Karpathy)](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)

---

**🔗 上一篇: [NLP 基础概念](./02-nlp-basics.md)**
**🔗 下一篇: [Transformer 架构](./04-transformer-architecture.md)** ➡️
