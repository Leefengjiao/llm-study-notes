# 13. 多模态大模型

## 🎯 学习目标
- 理解多模态模型的核心架构范式
- 掌握 CLIP 的原理和其在多模态中的地位
- 理解 LLaVA 等视觉语言模型的工作方式
- 了解多模态模型的最新进展

---

## 13.1 为什么需要多模态？

### 人类感知的多模态本质

人类天然通过多重感官感知世界：视觉、听觉、语言、触觉...

> **"一张图胜过千言万语"** — 很多信息在纯文本中无法有效传达。

### LLM 的"感官缺失"

纯文本 LLM 的局限：
- 不能理解图像中的布局、颜色、物体关系
- 不能处理音频（语音、音乐）
- 不能理解视频中的时序信息
- 无法处理表格、图表等结构化视觉信息

---

## 13.2 多模态架构范式

### 三大主流架构

```
1. 多模态编码器 + 融合层 → 任务头
   (如 CLIP: Image Encoder + Text Encoder → Contrastive Head)

2. 视觉编码器 + 连接器 → LLM
   (如 LLaVA: Visual Encoder → Projection → LLM Decoder)

3. 统一 Transformer
   (如 Flamingo, GPT-4V: 将所有模态统一为 token 序列)
```

### 范式对比

| 范式 | 代表 | 特点 |
|------|------|------|
| **双塔对比** | CLIP, SigLIP | 对齐图文表示，适合检索 |
| **Visual Connector + LLM** | LLaVA, Qwen-VL | 扩展 LLM 到视觉，适合 VQA |
| **统一 Token 化** | Flamingo, GPT-4 | 充分跨模态交互，计算量大 |

---

## 13.3 CLIP（Contrastive Language-Image Pre-training）

### 核心思想

> **用对比学习的方式，将图像和文本对齐到同一个向量空间。**

```
Batch of N 个 (图像, 文本) 对

Image Encoder → [I₁, I₂, ..., Iₙ]     ← 图像特征矩阵
Text Encoder  → [T₁, T₂, ..., Tₙ]     ← 文本特征矩阵

对比学习：对角线上的 Iᵢ↔Tᵢ 是正例，其他是负例
```

### 训练目标

```
Loss = -log( exp(Iᵢ·Tᵢ/τ) / Σⱼ exp(Iᵢ·Tⱼ/τ) )
       -log( exp(Tᵢ·Iᵢ/τ) / Σⱼ exp(Tᵢ·Iⱼ/τ) )

= symmetric cross-entropy loss
```

### 为什么 CLIP 重要？

1. **Zero-shot 迁移**：不需要在任务数据上训练，直接用自然语言描述新任务
2. **强大的对齐**：图文表示在语义上对齐
3. **可扩展性**：batch size 越大效果越好（需要大量负例）

### CLIP 的应用

- **Zero-shot 图像分类**：不再需要固定的类别标签
- **图文检索**：用文字找图片，用图片找文字
- **其他多模态模型的视觉编码器**：LLaVA、Stable Diffusion

---

## 13.4 LLaVA（Large Language and Vision Assistant）

### 架构

```
图像 → CLIP Visual Encoder → 投影层 (Projection) → LLM (Llama/Vicuna)
文本 → [LLM Token Embedding] ←───────────────┘

投影层是一个简单的 MLP（或单层线性），将视觉特征映射到 LLM 的 embedding 空间。
```

### 训练流程

**Stage 1: 特征对齐（预训练）**
- 冻结 Visual Encoder 和 LLM
- 只训练投影层
- 数据：CC-595K（图像 + 简短的 caption）

**Stage 2: 端到端微调**
- 训练投影层 + LLM（Visual Encoder 仍冻结）
- 数据：158K 多轮对话（图像 + 指令 + 回答）

### 为什么 LLaVA 重要？

1. **简单有效**：架构极简（Projection + LLM）
2. **训练成本低**：8 张 A100 训一天
3. **效果好**：在多个 VQA 基准上接近 GPT-4V
4. **开源**：推动多模态研究普及

---

## 13.5 其他多模态模型

### Gemini (Google)

- **原生多模态**：从零开始在多模态数据上联合训练，不是"LLM + 视觉编码器"的拼接
- 支持文本、图像、音频、视频、代码
- 3 种规格：Ultra、Pro、Nano

### GPT-4V / GPT-4o

- GPT-4V：ChatGPT 的多模态版本，支持图像输入
- GPT-4o："omni" — 支持文本、视觉、音频的端到端多模态
- 能处理图像中的文本、图表、数学公式

### Flamingo (DeepMind)

- **少量视觉 token + gated cross-attention**
- 在 freeze 的 LLM 上插入 gated cross-attention 层
- 只需要 4 个视觉 token 每张图 → 高效

### ImageBind (Meta)

> **探索六模态联合嵌入**：图像、文本、音频、深度、热感、IMU
- 核心 insight：不需要所有模态的都成对出现，**图像作为"桥梁"连接所有模态**

---

## 13.6 多模态模型的关键挑战

| 挑战 | 说明 |
|------|------|
| **模态对齐** | 不同模态的特征空间差异大 |
| **幻觉** | 多模态模型也会编造图片中的内容 |
| **细粒度理解** | 文字识别、小物体、计数等 |
| **时序理解** | 视频中的动作和时间关系 |
| **训练数据** | 高质量多模态数据难以获取 |
| **评估** | 缺乏统一的评估标准 |

---

## ✅ 自测问题

1. CLIP 是如何将图像和文本对齐到同一个向量空间的？训练目标是什么？
2. LLaVA 的架构是什么样的？训练分为哪两个阶段？
3. 双塔架构（如 CLIP）和 Connector + LLM 架构（如 LLaVA）各有什么优缺点？
4. 什么是"原生多模态"？它和"LLM + 适配器"有什么区别？
5. 多模态 LLM 的"幻觉"和纯文本 LLM 的"幻觉"有什么不同？
6. ImageBind 的"图像作为桥梁"思想是什么意思？
7. 为什么说 Batch Size 对 CLIP 训练很重要？

---

## 📚 扩展阅读

- [CLIP: Learning Transferable Visual Models From Natural Language Supervision (2021)](https://arxiv.org/abs/2103.00020)
- [LLaVA: Visual Instruction Tuning (2023)](https://arxiv.org/abs/2304.08485)
- [Flamingo: a Visual Language Model for Few-Shot Learning (2022)](https://arxiv.org/abs/2204.14198)
- [Gemini: A Family of Highly Capable Multimodal Models (2023)](https://arxiv.org/abs/2312.11805)
- [ImageBind: One Embedding Space To Bind Them All (2023)](https://arxiv.org/abs/2305.05665)

---

**🔗 上一篇: [评估与基准](./12-evaluation.md)**
**🔗 下一篇: [LLM Agent](./14-agents.md)** ➡️
