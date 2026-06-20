# 第4章. Agentic RAG

## 🎯 学习目标
- 理解 RAG 的局限性
- 掌握 Agentic RAG 的核心思想
- 了解 Agent 如何增强 RAG 的检索和生成

---

## 4.1 传统 RAG 的局限性

### 标准 RAG 流程

```
用户问题
   ↓
Embedding 编码
   ↓
向量检索（Top-K）
   ↓
LLM 基于上下文生成回答
```

### 传统 RAG 的痛点

| 问题 | 场景 | 后果 |
|------|------|------|
| **单一检索策略** | 所有问题都用同样的检索方法 | 简单问题和复杂问题没有区别对待 |
| **固定 Top-K** | 总是取前 3 或前 5 个结果 | 不够时漏信息，太多时噪声大 |
| **无法处理复杂查询** | "对比 A 和 B 的区别" | 需要多步检索才能获取足够信息 |
| **检索失败无反馈** | 没查到相关内容 | LLM 直接胡说（幻觉） |
| **无法迭代** | 结果不好也不知道 | 不能再查一次 |

---

## 4.2 Agentic RAG 的核心思想

> **让 Agent 管理检索过程**——不再是"查一次就完事"，而是让 LLM 决定：查什么、怎么查、查几次。

### 对比

```
传统 RAG:
  问题 → 一次检索 → 生成回答
  
Agentic RAG:
  问题 → Agent 分析
       → 判断是否需要检索
       → 选择检索策略（关键词/语义/混合）
       → 执行检索
       → 评估结果是否足够
       → 不够就再检索
       → 综合所有信息生成回答
```

### Agentic RAG 的关键能力

| 能力 | 说明 | 传统 RAG | Agentic RAG |
|------|------|----------|-------------|
| 查询重写 | 改写原始问题以匹配文档 | ❌ | ✅ |
| 多步检索 | 根据前一步结果决定下一步 | ❌ | ✅ |
| 多种检索方式 | 灵活选择向量/关键词/混合 | ❌ | ✅ |
| 结果评估 | 判断检索结果是否足够回答问题 | ❌ | ✅ |
| 工具使用 | 结合检索和其他工具 | ❌ | ✅ |

---

## 4.3 Agentic RAG 的工具设计

### 核心工具

```python
@tool
def semantic_search(query: str, top_k: int = 5):
    """语义向量检索"""
    ...

@tool
def keyword_search(query: str, top_k: int = 5):
    """关键词精确匹配检索"""
    ...

@tool
def query_rewrite(original_query: str):
    """改写查询以改善检索效果"""
    ...

@tool
def check_relevance(query: str, documents: list):
    """判断检索到的文档是否相关"""
    ...
```

### Agent 的检索决策

```
用户问："Transformer 和 LSTM 在处理长序列时有什么不同？"

↓ Agent 分析

Thought: 这是一个对比问题，需要分别检索两者的信息。
Action: semantic_search("Transformer 长序列处理 优缺点")
Action: semantic_search("LSTM 长序列处理 局限性")
Action: semantic_search("Transformer LSTM 对比")

↓ 评估结果

Thought: 信息还不够，需要更具体的对比信息。
Action: query_rewrite("改写查询，生成对比关键词")
Action: keyword_search("Transformer vs LSTM 长依赖 梯度消失")

↓ 综合回答

Thought: 现在信息足够了。
Answer: Transformer 和 LSTM 在处理长序列时的核心区别是...
```

---

## 4.4 Agentic RAG 的架构模式

### 模式 1：Router（路由模式）

```
问题 → 分类器 → 技术问题 → 技术文档检索
              → 业务问题 → 企业内部知识库
              → 实时信息 → 网络搜索工具
              → 闲聊    → 直接对话
```

### 模式 2：Multi-Step（多步检索）

```
Step 1: 检索初步信息
Step 2: 根据结果决定下一步
   → 足够 → 生成回答
   → 不够 → 改写查询再检索
   → 矛盾 → 查更多资料澄清
```

### 模式 3：Tool-Enhanced RAG（工具增强）

```
检索 + 其他工具的配合：

用户："帮我查一下今天北京的天气和故宫的开放时间"
  → get_weather("北京")
  → search_web("故宫开放时间 2026")
  → 综合回答
```

---

## 4.5 与传统 RAG 的对比总结

| 维度 | 传统 RAG | Agentic RAG |
|------|----------|-------------|
| **检索次数** | 1 次 | 可能多次 |
| **查询策略** | 固定 | 动态选择 |
| **结果评估** | 无 | Agent 自行判断 |
| **灵活性** | 低 | 高 |
| **成本** | 低 | 较高（多次 LLM 调用） |
| **适用场景** | FAQ、简单问答 | 复杂查询、多步推理 |

---

## ✅ 自测问题

1. 传统 RAG 的主要局限性是什么？
2. Agentic RAG 的核心思想是什么？它和传统 RAG 的本质区别在哪里？
3. 设计一个 Agentic RAG 系统，让 Agent 能够自己判断"检索结果是否足够回答问题"。
4. 什么场景适合用传统 RAG？什么场景必须用 Agentic RAG？
5. 假设用户问"2024 年诺贝尔物理学奖和化学奖分别颁给了谁"，Agentic RAG 的检索流程应该是什么样的？
6. Agentic RAG 的优势和额外成本分别是什么？

---

**🔗 上一篇: [Agent进阶](./03-agent-advanced.md)**
**🔗 下一篇: [LangGraph](./05-langgraph.md)** ➡️
