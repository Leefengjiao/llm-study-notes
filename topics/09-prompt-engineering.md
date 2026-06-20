# 9. Prompt Engineering

## 🎯 学习目标
- 掌握 prompt 设计的基本原理
- 理解 Chain-of-Thought 等高级技巧
- 了解结构化 Prompt 的最佳实践
- 学会如何系统性地评测 prompt 效果

---

## 9.1 Prompt 的本质

### 什么是 Prompt Engineering？

> **通过设计输入文本，引导 LLM 产生期望输出的方法论。**

核心观察：**LLM 对输入的格式、措辞、结构极度敏感。** 同一个问题用不同的方式问，效果可能有天壤之别。

### Prompt 的构成要素

```
┌──────────────────────────────────────────┐
│ System Prompt: 设定模型角色和全局行为规则      │ ← 通常只有 API 支持
├──────────────────────────────────────────┤
│ User Message: 用户的输入                   │
│   ├ 指令 (Instruction)                    │ ← 做什么
│   ├ 上下文 (Context)                      │ ← 相关背景信息
│   ├ 示例 (Examples / Few-shot)            │ ← 输入输出示例
│   └ 输出格式 (Output Format)              │ ← 期望的输出结构
├──────────────────────────────────────────┤
│ 回复: 模型的输出                           │
└──────────────────────────────────────────┘
```

---

## 9.2 基本原则

### 1. 清晰具体

```
❌ 差: "帮我写点东西"
✅ 好: "帮我写一封 200 字以内的英文邮件，感谢客户 Smith 先生参加昨天的新产品发布会，并邀请他下周安排一次 demo 演示。语气专业、友好。"
```

### 2. 给模型指定角色

```
❌ 差: "解释量子计算"
✅ 好: "你是一位量子物理教授，正在给大一学生上课。请用简单的比喻解释量子计算的基本原理。"
```

### 3. 分步指导

```
❌ 差: "分析这段代码"
✅ 好: "请按以下步骤分析这段 Python 代码：
  1) 解释代码的整体功能
  2) 指出潜在的性能瓶颈
  3) 建议改进方案
  4) 提供重构后的代码"
```

### 4. 限定输出格式

```
✅ 好: "请以 JSON 格式输出，包含以下字段：
  {
    "summary": "一句话总结",
    "key_points": ["要点1", "要点2"],
    "sentiment": "positive/negative/neutral"
  }"
```

---

## 9.3 高级技巧

### Chain-of-Thought (CoT)

> **让模型逐步推理，而不是直接给出答案。**

```
❌ 直接问:
"一个球和一个球拍共 1.10 美元，球拍比球贵 1 美元，球多少钱？"

✅ Chain-of-Thought:
"一个球和一个球拍共 1.10 美元，球拍比球贵 1 美元，球多少钱？
让我们一步步思考：
设球的价格为 x 美元，则球拍的价格为 (x + 1.00) 美元。
x + (x + 1.00) = 1.10
2x + 1.00 = 1.10
2x = 0.10
x = 0.05
所以球的价格是 0.05 美元。"
```

**为什么 CoT 有效？**
- LLM 在预训练数据中见过很多"推理过程→答案"的示例
- 让模型的注意力可以沿着推理路径分布
- 本质上是在 prompt 中创建了一个"推理 scaffold"

**CoT 的变体：**
| 方法 | 说明 |
|------|------|
| Zero-shot CoT | 直接加 "Let's think step by step" |
| Few-shot CoT | 给几个逐步推理的示例 |
| Self-Consistency | 多次采样 CoT，取多数答案 |
| Tree-of-Thoughts | 探索多条推理路径，搜索式推理 |

### Few-shot Learning

> 在 prompt 中提供 k 个（输入, 输出）示例。

```
将以下英文翻译为西班牙语：

English: Hello
Spanish: Hola

English: How are you?
Spanish: ¿Cómo estás?

English: Good morning
Spanish: Buenos días

English: Thank you very much
Spanish:
```

**选择示例的原则：**
1. 示例覆盖不同模式
2. 示例的标签（输出）准确无误
3. 最近的示例影响更大（recency bias）
4. 选择与测试输入相似的示例

### System Prompt 设计

一个好的 system prompt 可以：
- 设定角色（你是一个...）
- 规定行为规则（保持简洁、不知道时说出来）
- 设定价值观（安全、有用、诚实）
- 控制语气（专业/友好/幽默）

```
你是一个专业的代码审查助手。请遵循以下规则：
1. 重点关注安全性、性能、可读性
2. 指出问题时提供具体的改进建议和代码示例
3. 如果代码没有明显问题，不要强行找茬
4. 不确定的事情要明确说"不确定"
5. 使用中文回复
```

### Structured Output / JSON Mode

```
输出以下 JSON 格式（不要包含其他文字）：
{
  "title": "...",
  "summary": "...",
  "key_points": ["..."]
}
```

提示：很多 API 现在支持更强大的 JSON mode（如 OpenAI 的 Structured Outputs）。

---

## 9.4 常见模式

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| **Role Prompting** | 给模型指定角色 | 需要特定专业视角 |
| **Chain-of-Thought** | 引导逐步推理 | 数学、逻辑、复杂分析 |
| **Tree-of-Thoughts** | 探索多条推理路径 | 需要创意或复杂规划 |
| **Self-Ask** | 让模型自己提问并回答 | 需要分解子问题 |
| **ReAct** | 推理 + 行动循环 | Agent / 工具使用 |
| **Generated Knowledge** | 让模型先生成相关知识再回答 | 需要专业知识 |
| **Least-to-Most** | 从简单到复杂逐步提问 | 复杂任务分解 |

---

## 9.5 Prompt 评测

### 评估维度

| 维度 | 评估内容 | 方法 |
|------|----------|------|
| 准确性 | 回复是否正确 | 自动评测 + 人工抽检 |
| 相关性 | 回复是否回答了问题 | NLI 等自动指标 |
| 忠实度 | 是否基于给定上下文 | Faithfulness 评测 |
| 格式 | 输出格式是否符合要求 | 正则匹配、JSON 解析 |
| 质量 | 整体质量评分 | Likert scale 人工评分 |

### 系统化评测

1. **构建测试集**：20-50 个代表性的 prompt
2. **基线**：定义原始 prompt 的效果
3. **A/B 测试**：比较不同 prompt 变体的效果
4. **自动化**：用 LLM-as-Judge 辅助评估

---

## 9.6 常见误区

| 误区 | 说明 |
|------|------|
| **过度工程化** | 在不必要的地方加太多技巧 |
| **忽略系统 prompt** | 系统 prompt 对行为的影响常被低估 |
| **不测试** | 凭感觉写 prompt 不改 |
| **信息过载** | 一个 prompt 里塞太多要求 |
| **忽视格式敏感性** | 换行、空格、标点都可能影响效果 |
| **忽略长上下文** | 长 prompt 中关键信息可能被稀释 |

---

## ✅ 自测问题

1. Chain-of-Thought 为什么有效？它的原理是什么？
2. Few-shot 示例的选择应该遵循什么原则？
3. System Prompt 和 User Prompt 分别用来控制什么？
4. 什么是 Self-Consistency？它如何提升 CoT 的效果？
5. 如何系统性地评估 prompt 的质量？有哪些维度？
6. 什么是 ReAct 模式？它和 CoT 有什么不同？
7. 在长上下文场景下，prompt 设计有哪些特殊的注意事项？

---

## 📚 扩展阅读

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2022)](https://arxiv.org/abs/2201.11903)
- [Tree of Thoughts: Deliberate Problem Solving (2023)](https://arxiv.org/abs/2305.10601)
- [ReAct: Synergizing Reasoning and Acting in Language Models (2022)](https://arxiv.org/abs/2210.03629)
- [OpenAI Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering)

---

**🔗 上一篇: [RLHF 与 DPO](./08-rlhf-dpo.md)**
**🔗 下一篇: [推理优化](./10-inference-optimization.md)** ➡️
