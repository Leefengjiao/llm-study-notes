# 🧠 大模型学习路线图

> 从基础原理到面试实战，系统掌握大语言模型（LLM）相关知识。

---

## 📚 学习路线总览

```
基础理论 ──▶ 核心技术 ──▶ 工程实践 ──▶ 进阶专题 ──▶ 面试冲刺
   │              │              │              │              │
   ├ 神经网络     ├ Transformer  ├ 推理优化     ├ Multi-modal  ├ 算法题
   ├ NLP 基础     ├ Pre-training ├ RAG          ├ Agent        ├ 八股文
   └ 语言模型     ├ Fine-tuning  ├ Evaluation   ├ Safety       └ 项目深挖
                  └ Alignment    └ 部署           └ Scalability
```

## 🗺️ 学习路径（推荐顺序）

### Phase 1: 基础理论
| # | 主题 | 说明 | 状态 |
|---|------|------|------|
| 1 | [神经网络与深度学习基础](./topics/01-deep-learning-basics.md) | BP、激活函数、正则化、优化器 | ⏳ 待开始 |
| 2 | [NLP 基础概念](./topics/02-nlp-basics.md) | Tokenization、词向量、RNN/LSTM、Seq2Seq、Attention | ⏳ 待开始 |
| 3 | [语言模型基础](./topics/03-language-model-basics.md) | N-gram、统计语言模型、Perplexity | ⏳ 待开始 |

### Phase 2: 核心技术 — Transformer
| # | 主题 | 说明 | 状态 |
|---|------|------|------|
| 4 | [Transformer 架构](./topics/04-transformer-architecture.md) | Scaled Dot-Product Attention、Multi-Head、Positional Encoding | ⏳ 待开始 |
| 5 | [Pre-training 详解](./topics/05-pretraining.md) | 训练目标、数据准备、Scaling Laws | ⏳ 待开始 |
| 6 | [Decoder-only 架构](./topics/06-decoder-only.md) | GPT 系列、Causal LM、In-context Learning | ⏳ 待开始 |

### Phase 3: 对齐与微调
| # | 主题 | 说明 | 状态 |
|---|------|------|------|
| 7 | [监督微调 (SFT)](./topics/07-sft.md) | Instruction Tuning、数据构建、LoRA/QLoRA | ⏳ 待开始 |
| 8 | [RLHF 与 DPO](./topics/08-rlhf-dpo.md) | Reward Model、PPO、Direct Preference Optimization | ⏳ 待开始 |
| 9 | [Prompt Engineering](./topics/09-prompt-engineering.md) | Chain-of-Thought、Few-shot、System Prompt | ⏳ 待开始 |

### Phase 4: 工程实践
| # | 主题 | 说明 | 状态 |
|---|------|------|------|
| 10 | [推理优化](./topics/10-inference-optimization.md) | KV-Cache、Quantization、Speculative Decoding | ⏳ 待开始 |
| 11 | [RAG](./topics/11-rag.md) | Retrieval Augmented Generation、Embedding、Vector DB | ⏳ 待开始 |
| 12 | [评估与基准](./topics/12-evaluation.md) | Benchmarks、自动评估、Human Evaluation | ⏳ 待开始 |

### Phase 5: 进阶专题
| # | 主题 | 说明 | 状态 |
|---|------|------|------|
| 13 | [多模态大模型](./topics/13-multimodal.md) | CLIP、LLaVA、Vision-Language Models | ⏳ 待开始 |
| 14 | [LLM Agent](./topics/14-agents.md) | ReAct、Tool Use、Multi-agent | ⏳ 待开始 |
| 15 | [安全与对齐](./topics/15-safety-alignment.md) | Red Teaming、Jailbreak、Constitutional AI | ⏳ 待开始 |

---

## 🎯 学习方法

1. **每个主题的流程**：
   - 📖 阅读笔记 → 理解核心概念
   - ✍️ 回答"自测问题"（笔记末尾）
   - 🗣️ 尝试用自己的话解释给"别人"听
   - 💻 跑通关联代码示例
   - ✅ 标记为完成，更新 [progress.md](./progress.md)

2. **间隔复习**：
   - 学完新主题后，24h、7d、30d 各复习一次
   - 复习时重点看"核心概念"和"自测问题"
   - 面试前集中刷 [面试问答](./interview/)

3. **主动回忆** (Active Recall)：
   - 不要只读，读完一个区块合上文件，试着默写或口述
   - 做笔记末尾的练习题，不要先看答案

---

## 📋 面试准备

面试问答按主题组织在 [`interview/`](./interview/) 目录下，每个主题对应一个文件，包含：

- 高频面试题
- 详细参考答案
- 追问方向
- 难度标注（⭐ 基础 / ⭐⭐ 进阶 / ⭐⭐⭐ 深入）

建议在学完对应主题后立刻查看相关面试题，巩固理解。

---

## 🚀 开始学习

从 **[Phase 1: 神经网络与深度学习基础](./topics/01-deep-learning-basics.md)** 开始 ➡️

或者直接查看 [面试问答索引](./interview/README.md) ➡️

---

## 📊 进度追踪

见 [progress.md](./progress.md)

---

*最后更新: 2026-06-18*
