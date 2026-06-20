# 2. NLP 基础概念

## 🎯 学习目标
- 理解 Tokenization 的多种方法及区别
- 掌握词向量的核心思想（Distributed Representation）
- 理解 RNN/LSTM 的原理和局限性
- 理解 Seq2Seq 与 Attention 机制

---

## 2.1 Tokenization（分词）

### 三种主要方法

#### 1. Word-Level（词级分词）
```
"我喜欢学习大模型" → ["我", "喜欢", "学习", "大模型"]
```
- ✅ 语义完整
- ❌ OOV (Out-of-Vocabulary) 问题
- ❌ 词表巨大

#### 2. Character-Level（字符级分词）
```
"hello" → ["h", "e", "l", "l", "o"]
```
- ✅ 无 OOV
- ❌ 序列太长，语义信息稀疏
- ❌ 难以捕捉词级模式

#### 3. Subword-Level（子词分词）⭐ **主流方案**
```
"unbelievable" → ["un", "believ", "able"]
```
- ✅ 平衡词表大小和语义完整性
- ✅ 可处理未见过的词
- ✅ LLM 标配

### BPE (Byte-Pair Encoding)

**核心算法**（这也是 GPT 使用的分词方法）：
1. 将每个词拆成字符序列
2. 统计最频繁的字符对，合并为一个 token
3. 重复直到达到目标词表大小

```
初始: "l o w e r " → {"l","o","w","e","r","_"}
合并 r+_ → {"l","o","w","e","r_"}
合并 l+o → {"lo","w","e","r_"}
合并 lo+w → {"low","e","r_"}
...
最终: "low", "er_"
```

### 其他 Subword 方法

| 方法 | 特点 | 代表模型 |
|------|------|----------|
| BPE | 基于频率合并 | GPT, BART |
| WordPiece | 基于互信息合并 | BERT |
| SentencePiece | 不依赖预分词，直接处理 raw text | T5, Llama |
| Unigram LM | 基于概率的语言模型剪枝 | XLNet, ALBERT |

### 💡 面试要点

> **BPE vs WordPiece 的核心区别**：
> BPE 选最频繁的 pair 合并，WordPiece 选使整体似然最大的 pair（基于互信息）。

---

## 2.2 词向量（Word Embedding）

### 核心思想：Distributional Hypothesis

> "You shall know a word by the company it keeps." — Firth, 1957
> 意思相近的词，出现在相似的上下文中。

### One-hot → Distributed Representation

**One-hot 编码**的痛：每个词是 V 维稀疏向量（|V| 可达数万），且任意两个词正交，不包含语义信息。

**Distributed Representation**（分布式表示）：
- 每个词映射到低维稠密向量（如 768 维）
- 语义相近的词在向量空间中也相近
- king - man + woman ≈ queen

### NNLM → Word2Vec → GloVe → FastText

| 模型 | 核心思想 | 特点 |
|------|----------|------|
| NNLM (2003) | 神经网络语言模型，顺便学词向量 | 开创性但训练慢 |
| **Word2Vec (2013)** | CBOW / Skip-gram | 高效、广泛使用 |
| GloVe (2014) | 全局词共现矩阵分解 | 结合全局统计 |
| FastText (2016) | 子词信息（n-gram）+ Word2Vec | 处理 OOV、形态丰富语言 |

### Word2Vec 的两种模式

**CBOW**：用上下文词预测中心词
```
"The cat ___ over the mat" → 预测 "jumped"
```

**Skip-gram**：用中心词预测上下文词
```
"jumped" → 预测 "The", "cat", "over", "the", "mat"
```

> Skip-gram 对低频词更好，CBOW 训练更快。

### 🔑 关键知识

- Word2Vec 本质是一个浅层神经网络，训练完后扔掉隐藏层，只取权重矩阵作为词向量
- 负采样 (Negative Sampling) 让训练变得可行——把多分类变成二分类，每次只更新少量样本
- 上下文窗口大小影响语义粒度（小窗口 → 语法相似，大窗口 → 主题相似）

---

## 2.3 RNN 与 LSTM

### RNN（循环神经网络）

核心思路：引入**隐状态 (hidden state)**，让网络有"记忆"。

```
h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b_h)
y_t = Softmax(W_hy · h_t + b_y)
```

### RNN 的根本问题

1. **梯度消失/爆炸**：时间步太长时，梯度连乘导致极端值
2. **长期依赖难以捕获**：序列长度 > 10-20 就很难记住
3. **不可并行**：必须按时间步顺序计算

### LSTM（长短期记忆网络）

引入了"门控"机制和"细胞状态"，让信息有选择地流动：

```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)    # 遗忘门
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)    # 输入门
C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C) # 候选状态
C_t = f_t · C_{t-1} + i_t · C̃_t        # 细胞状态更新
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)    # 输出门
h_t = o_t · tanh(C_t)                    # 隐状态
```

### 🤔 LSTM 为什么比 RNN 好？

- 遗忘门控制历史信息的保留程度
- 加性更新 (C_t = f_t·C_{t-1} + i_t·C̃_t) 而非连乘
- 梯度可以沿着细胞状态直接传播（梯度高速公路）

### GRU（门控循环单元）

LSTM 的简化版：
- 合并遗忘门和输入门 → 更新门
- 合并细胞状态和隐状态
- 参数更少，计算更快

---

## 2.4 Seq2Seq 与 Attention

### Seq2Seq（序列到序列）

经典结构：**Encoder → Decoder**

```
Encoder: "I love you" → [h₁, h₂, h₃] → context vector (c) = h₃
Decoder: c → "我" → "爱" → "你"
```

### 瓶颈问题

Encoder 必须把所有信息压缩到一个固定长度的 context vector 中 → **信息瓶颈**。
长句子时，前面的信息会被"冲淡"。

### 解决方案：Attention

Attention 的核心思想：**Decoder 每一步不再只看一个固定的 context vector，而是回头看 Encoder 的所有输出，然后"关注"最相关的部分。**

```
score_t = h_decoder(t) · h_encoder(1..n)   # 计算相似度
alpha_t = Softmax(score_t)                   # 得到注意力权重
context_t = Σ alpha_t_i · h_encoder(i)       # 加权求和得到上下文
```

### Attention 的数学

```
Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V
```

这行公式是**一切 Attention 的起点**，也是 Transformer 的核心。

---

## ✅ 自测问题

1. BPE 分词是如何工作的？它会如何处理未登录词？
2. Word2Vec 的 CBOW 和 Skip-gram 有什么区别？各有什么优缺点？
3. 为什么 RNN 难以处理长序列？LSTM 如何缓解这个问题？
4. Attention 机制是如何解决 Seq2Seq 的信息瓶颈问题的？
5. Subword 分词相比 Word 分词和 Char 分词有什么优势？
6. 什么是负采样 (Negative Sampling)？为什么需要它？
7. LSTM 中哪些门控结构是必需的？GRU 比 LSTM 少了什么？

---

## 📚 扩展阅读

- [The Annotated Transformer (Harvard)](http://nlp.seas.harvard.edu/2018/04/03/attention.html)
- [CS224n: Stanford NLP with Deep Learning](https://web.stanford.edu/class/cs224n/)
- [Colah's blog: Understanding LSTM](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

---

**🔗 上一篇: [神经网络与深度学习基础](./01-deep-learning-basics.md)**
**🔗 下一篇: [语言模型基础](./03-language-model-basics.md)** ➡️
