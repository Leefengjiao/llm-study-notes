# 11. RAG (Retrieval-Augmented Generation)

## 🎯 学习目标
- 理解 RAG 的基本架构和工作流程
- 掌握 Embedding 模型和向量数据库的核心概念
- 了解 RAG 的各种优化策略
- 理解 RAG 与长上下文模型的优劣比较

---

## 11.1 为什么需要 RAG？

### LLM 的核心痛点

1. **知识截止日期**：训练数据固定，不知道新知识
2. **幻觉 (Hallucination)**：编造事实
3. **缺乏领域知识**：对专业领域不够了解
4. **无法访问私有数据**：公司内部文档、个人数据
5. **知识更新成本高**：不可能频繁重新训练

### RAG 的解决方案

> **在生成前先从知识库中检索相关文档，作为上下文提供给 LLM。**

```
用户提问
    ↓
[检索] → 从知识库召回相关文档
    ↓
[增强] → 将文档 + 问题组成 prompt
    ↓
[生成] → LLM 基于上下文生成回答
```

---

## 11.2 基本架构

```
                    ┌─────────────┐
                    │   用户查询    │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Query 编码器  │
                    └──────┬──────┘
                           │ 向量
                    ┌──────▼──────┐
                    │  向量检索     │────┐
                    └──────┬──────┘    │
                           │           │
                    ┌──────▼──────┐    │
                    │   检索结果    │    │
                    │ (Top-K 文档) │    │
                    └──────┬──────┘    │
                           │           │
                    ┌──────▼──────┐    │
                    │ Prompt 组装  │    │
                    │ (Query+Docs) │    │
                    └──────┬──────┘    │
                           │           │
                    ┌──────▼──────┐    │
                    │   LLM 生成   │    │
                    └──────┬──────┘    │
                           │           │
                    ┌──────▼──────┐    │
                    │    回答      │    │
                    └─────────────┘    │
                                        │
                    ┌─────────────┐    │
                    │  文档库 / DB │◄───┘
                    └─────────────┘
                        │
                    ┌───▼───┐
                    │ Chunk │ ← 文档分块
                    └───┬───┘
                        │
                    ┌───▼─────────────────┐
                    │ Embedding Model      │
                    │ → 向量存储到 Vector DB│
                    └─────────────────────┘
```

### 核心组件

1. **Document Chunking**：将文档分割为合理大小的块
2. **Embedding Model**：将文本转换为向量
3. **Vector Database**：存储和检索向量
4. **Retriever**：根据查询召回相关文档
5. **Generator (LLM)**：基于上下文生成回答

---

## 11.3 文档处理

### Chunking 策略

| 方法 | 说明 | 适用场景 |
|------|------|----------|
| **固定长度** | 按 token 数切分（加 overlap） | 简单场景 |
| **递归字符分割** | 按段落→句子→句子片段递归 | 通用 |
| **语义分割** | 按语义边界分割 | 文档结构清晰 |
| **专用 Splitter** | Markdown/代码等 | 结构化内容 |

**关键参数**：
- **Chunk Size**：太大 → 噪音多、精确度低；太小 → 上下文不足
- **Chunk Overlap**：保留边界上下文，通常 10-20%
- 推荐 start with: chunk_size=512, overlap=50

### Embedding Model

| 模型 | 维度 | 特点 |
|------|------|------|
| text-embedding-ada-002 (OpenAI) | 1536 | 通用强，商业 |
| text-embedding-3-small | 512-1536 | 更优 |
| **BGE** (BAAI) | 1024 | 开源强 |
| **E5** (Microsoft) | 1024 | 多语言好 |
| **GTE** (Alibaba) | 1024 | 中文优秀 |

**选型建议**：
- 中英双语：BGE 或 GTE
- 英文为主：E5 或 OpenAI
- 领域特定：在领域数据上微调 embedding

---

## 11.4 检索策略

### 检索方式

| 方法 | 原理 | 特点 |
|------|------|------|
| **向量检索** | 计算语义相似度 | 语义匹配强 |
| **关键词检索 (BM25)** | TF-IDF 类方法 | 精确匹配强 |
| **混合检索** | 向量 + 关键词融合 | 效果最好 ✅ |
| **重排序 (Reranking)** | 初检后精排 | 提升精度 |

### 混合检索 (Hybrid Search)

```
Score = α × vector_score + (1-α) × bm25_score

其中 α 控制两者权重
```

**为什么混合搜索好？**
- 向量检索擅长语义匹配（"怎么修车" → "汽车维修指南"）
- BM25 擅长精确匹配（"Python 3.12 新特性" → 必须包含 Python 3.12）

### Reranking

在第一轮检索后用一个**专门的重排序模型**对 Top-K 结果重排。

为什么需要？因为 embedding model 的双向编码器和重排序模型的跨编码器不同：
- 双向编码器 (Bi-encoder)：把问题和文档分别编码 → 效率高、精度一般
- 跨编码器 (Cross-encoder)：把问题和文档一起编码 → 精度高、效率低

---

## 11.5 RAG 优化策略

### 查询优化

| 策略 | 说明 |
|------|------|
| **Query Rewriting** | 改写用户查询使其更适合检索 |
| **Query Decomposition** | 将复杂问题分解为子问题 |
| **HyDE** (Hypothetical Document Embedding) | 先生成假设性回答，用回答检索 |
| **Multi-Query** | 生成多个同义查询，合并结果 |

### 索引优化

| 策略 | 说明 |
|------|------|
| **Metadata Filtering** | 用元数据（日期、类别等）过滤 |
| **Hierarchical Index** | 先粗检摘要，再细检具体段落 |
| **Small-to-Big** | 检小块，返回整块上下文 |
| **Document Summaries** | 检索摘要，返回全文 |

### 上下文优化

| 策略 | 说明 |
|------|------|
| **Reranking** | 精排检索结果 |
| **去重** | 去除冗余上下文 |
| **压缩** | 压缩上下文长度 |
| **LLM 自主选择** | 让 LLM 判断哪些上下文有用 |

---

## 11.6 RAG vs Long Context

### 争论：RAG 还有必要吗？

随着上下文窗口不断增大（GPT-4 128K, Gemini 1M, Claude 200K），有人质疑 RAG 是否还有必要。

对比：

| 维度 | RAG | 长上下文 |
|------|-----|----------|
| 成本 | 低（只传给 LLM 关键信息） | 高（O(n²) attention） |
| 延迟 | 快 | 长 prompt 慢 |
| 召回精度 | 可控（调检索参数） | 受"lost in the middle"影响 |
| 支持知识量 | 无上限 | 受窗口限制 |
| 更新成本 | 低（只需更新向量库） | 高（需重新训练/扩展窗口） |
| 场景 | 企业知识库 | 单文档长分析 |

**结论**：不是替代关系，而是互补。

"Lost in the Middle" 现象：当上下文非常长时，LLM 会"忘记"中间部分的信息（只记得开头和结尾）。

---

## 11.7 评估 RAG 系统

### 评测维度

| 维度 | 指标 | 说明 |
|------|------|------|
| **检索精度** | Recall@K, MRR, NDCG | 检索到的文档是否相关 |
| **生成质量** | Faithfulness, Relevance | 回答是否正确、相关 |
| **端到端** | Answer Accuracy | 最终回答的准确性 |
| **幻觉率** | Hallucination Rate | 编造事实的比例 |

### 常用评测框架

- **RAGAS**：RAG 评测专用框架
- **TruLens**：RAG 三部曲（Context Relevance, Groundedness, Answer Relevance）
- **ARES**：自动评估 RAG 系统的框架

---

## ✅ 自测问题

1. RAG 解决 LLM 的哪些核心痛点？
2. 画出 RAG 的完整工作流程图。
3. 为什么需要混合检索（向量 + BM25）？
4. Embedding Model 和 Cross-encoder 有什么区别？各有什么用途？
5. 什么是 "Lost in the Middle"？如何缓解？
6. 在什么场景下选择 RAG？什么场景下选择长上下文？
7. Chunk Size 对 RAG 效果有什么影响？如何选择合适的 chunk size？
8. 什么是 HyDE？它如何改善检索效果？

---

## 📚 扩展阅读

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) — **必读**
- [Lost in the Middle (Liu et al., 2023)](https://arxiv.org/abs/2307.03172)
- [Learning to Retrieve for LLMs (2023)](https://arxiv.org/abs/2310.01042)
- [RAGAS: Automated Evaluation of Retrieval Augmented Generation (2023)](https://arxiv.org/abs/2309.15217)
- [HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels (2022)](https://arxiv.org/abs/2212.10496)

---

**🔗 上一篇: [推理优化](./10-inference-optimization.md)**
**🔗 下一篇: [评估与基准](./12-evaluation.md)** ➡️
