# 14. LLM Agent

## 🎯 学习目标
- 理解 Agent 的核心架构（感知、思考、行动）
- 掌握 ReAct 模式的工作原理
- 理解 Tool Use 和 Function Calling
- 了解 Multi-agent 协作模式

---

## 14.1 什么是 LLM Agent？

### 定义

> **Agent = LLM (大脑) + 工具 (手) + 记忆 (经验) + 规划 (策略)**

一个 Agent 的核心能力：
1. **感知**：接收用户指令和环境反馈
2. **思考**：分析当前状态、规划下一步行动
3. **行动**：调用工具、生成回复
4. **记忆**：记录历史、学习经验

### Agent vs 纯 LLM

| 维度 | 纯 LLM | Agent |
|------|--------|-------|
| 交互方式 | 单轮/多轮对话 | 多步推理 + 工具调用 |
| 信息获取 | 只能看 prompt | 可搜索、查数据库、调用 API |
| 行动能力 | 只能输出文本 | 可以操作外部系统 |
| 时效性 | 知识截止于训练数据 | 可获取实时信息 |
| 复杂度 | 适合简单任务 | 可完成复杂多步任务 |

---

## 14.2 ReAct（Reasoning + Acting）

### 核心思想

> **将推理 (Reasoning) 和行动 (Acting) 交替进行**，每一步思考后决定下一步行动，根据行动结果继续思考。

### 工作流程

```
用户: "帮我查一下今天北京的天气，然后推荐适合的活动"

Thought: 用户想知道北京的天气和活动推荐。我先查天气。
Action: search_weather(city="北京")
Observation: 当前气温 28°C，晴，湿度 60%

Thought: 天气晴朗温暖，适合户外活动。
Action: search_activities(weather="sunny", temp=28, city="北京")
Observation: 推荐：颐和园、胡同骑行、户外咖啡馆

Thought: 我有足够信息了，可以回答用户。
Answer: 今天北京天气晴好（28°C），非常适合户外活动。
推荐您去颐和园散步、胡同骑行体验老北京风情，
或找一家户外咖啡馆享受午后时光。
```

### ReAct 的关键洞察

> **交替的推理和行动让 LLM 能够"边想边做"。** 比单纯的推理（CoT）或单纯的行动（Tool Use）都更有效。

### ReAct 的 Prompt 设计

通常使用 Few-shot 示例来教模型按以下格式输出：

```
Thought: ... (思考下一步)
Action: tool_name(tool_input)  (调用工具)
Observation: ... (工具返回结果)
Thought: ... (基于结果继续推理)
Action: ...
...
Answer: ... (最终回答)
```

---

## 14.3 Tool Use / Function Calling

### 什么是 Function Calling？

> **LLM 输出结构化的函数调用指令（通常是 JSON），然后由外部系统执行并返回结果。**

### OpenAI Function Calling 示例

```json
// 工具定义
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "获取指定城市的天气信息",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "城市名称"
        }
      },
      "required": ["city"]
    }
  }
}

// 模型返回的调用
{
  "name": "get_weather",
  "arguments": "{\"city\": \"北京\"}"
}
```

### 常见工具类型

| 工具类型 | 示例 | 说明 |
|----------|------|------|
| **检索** | 搜索、查数据库 | 获取外部信息 |
| **计算** | 计算器、代码解释器 | 精确计算 |
| **存储** | 写文件、记忆 | 持久化信息 |
| **操作** | 发送邮件、创建订单 | 执行操作 |
| **感知** | 图像识别、语音识别 | 处理多模态输入 |

### Tool Use 的设计原则

1. **工具描述要清晰**：包括什么时候用、参数含义
2. **错误处理**：工具可能失败，Agent 需要能处理
3. **权限控制**：敏感工具需要用户确认
4. **安全边界**：防止工具被滥用

---

## 14.4 Planning（规划）

### 任务分解 (Task Decomposition)

复杂任务需要分解为子任务：

```
"帮我策划一次京都五日游"
→ 分解:
  1. 查询最佳旅行时间
  2. 查找景点列表
  3. 规划每日行程
  4. 推荐住宿
  5. 估算预算
```

### 规划方法

| 方法 | 说明 | 适用场景 |
|------|------|----------|
| **Chain-of-Thought** | 逐步推理 | 简单规划 |
| **Tree-of-Thoughts** | 探索多条路径 | 复杂决策 |
| **Plan-and-Solve** | 先计划再执行 | 多步任务 |
| **ReAct** | 计划 + 执行交替 | 动态环境 |
| **LLM+P** | LLM 生成计划，PDDL 执行 | 严格规划 |

---

## 14.5 记忆 (Memory)

### 记忆类型

```
短期记忆：当前对话上下文（prompt 内）
长期记忆：持久化存储（向量数据库、文件）
工作记忆：当前任务的中间结果
```

### 记忆管理

| 机制 | 说明 |
|------|------|
| **Context Window** | 短期记忆（有限） |
| **Summarization** | 压缩历史对话 |
| **Retrieval** | 从长期记忆中召回相关片段 |
| **Reflection** | 从经验中总结学习 |

---

## 14.6 Multi-Agent 系统

### 为什么需要多 Agent？

| 单 Agent 局限 | Multi-Agent 优势 |
|---------------|------------------|
| 单一视角 | 多种角色协作 |
| 一个 prompt 塞太多指令 | 各 Agent 职责明确 |
| 无法辩论/校验 | 可相互验证 |
| 易陷入局部最优 | 探索更多可能性 |

### 经典模式

**1. 监督者模式 (Supervisor)**
```
Supervisor 分解任务 → Specialist 1, Specialist 2, ...
Specialist 各自执行 → Supervisor 汇总结果
```

**2. 辩论模式 (Debate)**
```
Agent A: 提出方案
Agent B: 反驳、提出替代方案
Agent C: 裁判、综合最佳方案
```

**3. 流程模式 (Pipeline)**
```
搜索 Agent → 分析 Agent → 写作 Agent → 审校 Agent
```

### AutoGen (Microsoft)

- 定义 Agent 的角色和工具
- Agent 之间通过消息通信
- 支持人类介入

### CrewAI

- 基于角色的多 Agent 框架
- 支持顺序和层级执行

### 实际挑战

- **协调开销**：Agent 之间沟通成本
- **错误传播**：一个 Agent 的错误影响全局
- **效率低下**：有时不如一个强模型单干
- **幻觉叠加**：多 Agent 可能互相强化幻觉

---

## 14.7 Agent 的安全与限制

| 问题 | 说明 | 缓解 |
|------|------|------|
| **Prompt Injection** | 用户输入可操纵 Agent | 输入验证、权限分离 |
| **工具滥用** | Agent 过度调用工具 | 成本控制、使用限制 |
| **幻觉传播** | 错误的工具调用基于幻觉 | 校验机制 |
| **循环陷阱** | Agent 陷入死循环 | 最大步数限制、检测循环 |

---

## ✅ 自测问题

1. ReAct 模式的核心思想是什么？它和 CoT 有什么不同？
2. Function Calling 是如何工作的？描述一个完整的调用流程。
3. Multi-Agent 系统相比单 Agent 有什么优缺点？
4. Agent 的长时记忆如何实现？通常使用什么技术栈？
5. Prompt Injection 在 Agent 场景下有什么特殊风险？
6. 如何设计 Agent 的错误处理机制（工具调用失败怎么办）？
7. 什么场景适合用 Multi-Agent？什么场景不适合？
8. AutoGen 和 CrewAI 的设计哲学有什么不同？

---

## 📚 扩展阅读

- [ReAct: Synergizing Reasoning and Acting in Language Models (2022)](https://arxiv.org/abs/2210.03629)
- [Tool Learning with Foundation Models (2023)](https://arxiv.org/abs/2304.08354)
- [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation (2023)](https://arxiv.org/abs/2308.08155)
- [Tree of Thoughts (2023)](https://arxiv.org/abs/2305.10601)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)

---

**🔗 上一篇: [多模态大模型](./13-multimodal.md)**
**🔗 下一篇: [安全与对齐](./15-safety-alignment.md)** ➡️
