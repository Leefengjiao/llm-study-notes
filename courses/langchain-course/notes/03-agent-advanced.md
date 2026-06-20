# 第3章. Agent 进阶

## 🎯 学习目标
- 理解 Agent 的多步推理机制
- 掌握 Agent 的记忆管理
- 了解多个 Agent 协作模式
- 掌握 Agent 的调试与优化

---

## 3.1 Agent 的多步推理

### 复杂任务分解

当任务需要多步完成时，Agent 需要：

```
用户：帮我规划一个北京旅游行程

Step 1: 查询北京天气 → 决定出行时间
  Thought: 需要先了解天气才能推荐活动
  Action: get_weather("北京")
  
Step 2: 查询景点信息
  Thought: 天气不错，现在查景点
  Action: search_web("北京热门历史景点 2026")
  
Step 3: 综合分析给出方案
  Thought: 结合天气和景点信息，可以制定行程了
  Answer: 推荐行程如下...
```

### Token 消耗与思考链

Agent 的每一步推理都会消耗 tokens：
- 每次 `Thought:` 都是模型的推理输出
- 每次 `Action:` + `Observation:` 都会增加 prompt 长度
- 多步 Agent 的 prompt 会越来越长

> **Agent 的成本不仅仅是"回答问题"，还包括"思考过程"的 tokens。**

---

## 3.2 记忆 (Memory)

### 为什么要记忆？

Agent 需要记住：
- 对话历史（之前说过什么）
- 中间结果（之前查到了什么）
- 用户偏好（用户喜欢什么风格）

### LangChain 的 Memory 类型

| 类型 | 实现 | 特点 |
|------|------|------|
| **ConversationBufferMemory** | 完整保存所有对话 | 简单，但越长越贵 |
| **ConversationBufferWindowMemory** | 只保留最近 k 轮 | 控制上下文长度 |
| **ConversationSummaryMemory** | LLM 总结历史 | 压缩信息，但可能丢失细节 |
| **VectorStoreRetrieverMemory** | 向量检索历史 | 可扩展，适合长期记忆 |
| **ConversationKGMemory** | 知识图谱格式 | 结构化的关系记忆 |

### 记忆实现示例

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=model,
    memory=memory,
)

conversation.predict(input="我叫小明")
conversation.predict(input="我刚才说我叫什么？")
# → 能记住"小明"
```

### 在 Agent 中使用记忆

```python
from langchain.agents import AgentExecutor
from langchain.memory import ConversationBufferMemory

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
    ),
)
```

---

## 3.3 Tool 设计最佳实践

### 工具设计原则

```
✅ 好的工具设计：
  @tool
  def get_weather(location: str):
      """获取指定城市的当前天气"""
      return ...

❌ 不好的工具设计：
  @tool
  def do_everything(query: str):  # 太模糊
      """执行各种操作"""
      return ...
```

| 原则 | 说明 |
|------|------|
| **单一职责** | 一个工具只做一件事 |
| **清晰命名** | 名字要直观描述功能 |
| **完整参数** | 参数名称、类型、描述都要写清楚 |
| **描述精准** | 文档字符串让 LLM 理解什么时候用 |
| **容错处理** | 异常时返回友好信息，不要抛异常 |

### 参数描述的重要性

```python
@tool
def search_flights(
    origin: str,        # 好的：一目了然
    destination: str,   # 好的：一目了然
    date: str,          # 好的：明确
):
    """
    查询指定日期从出发地到目的地的航班信息
    """
    ...

# vs.

@tool
def search(a: str, b: str):  # 坏的：LLM 不知道 a 和 b 是什么
    """查询"""
    ...
```

---

## 3.4 Agent Executor 的关键参数

```python
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    
    # 控制循环
    max_iterations=5,        # 最大推理步数（防止死循环）
    max_execution_time=30,   # 最大执行时间（秒）
    
    # 调试
    verbose=True,            # 打印中间步骤
    return_intermediate_steps=True,  # 返回所有中间结果
    
    # 错误处理
    handle_parsing_errors=True,  # 处理 LLM 输出解析错误
    early_stopping_method="generate",  # 超时后的行为
)
```

### 关键参数的陷阱

| 参数 | 设太小 | 设太大 |
|------|--------|--------|
| `max_iterations` | Agent 没完成任务就停止 | 浪费 tokens，可能死循环 |
| `max_execution_time` | 复杂任务被截断 | 同上的死循环问题 |
| `verbose` | 调试困难 | 日志过多 |

---

## 3.5 Agent 的常见问题与优化

### 1. 循环陷阱 (Loops)

**问题**：Agent 反复调用相同的工具，无法前进

**解决方案**：
- 设置 `max_iterations` 上限
- 工具返回错误时，Agent 可以换策略
- 在 Prompt 中加入防循环指令

### 2. 幻觉工具调用

**问题**：LLM 调用了一个不存在的工具或参数

**解决方案**：
- `handle_parsing_errors=True`
- 给工具添加输入验证

### 3. 上下文过长

**问题**：多步 Agent 的 prompt 越来越长，超出上下文窗口

**解决方案**：
- 使用 `ConversationSummaryMemory` 压缩历史
- 修剪 agent_scratchpad

### 4. 工具选择错误

**问题**：Agent 用错工具（如用天气工具查时间）

**解决方案**：
- 改进工具的文档字符串
- 减少不必要的工具（每个 Agent 只绑定它需要的工具）

---

## 📌 本章小结

| 概念 | 关键要点 |
|------|----------|
| **多步推理** | Agent 通过 Thought→Action→Observation 循环 |
| **记忆** | 用 Memory 模块管理对话历史和状态 |
| **工具设计** | 单一职责、清晰命名、完整参数描述 |
| **参数控制** | max_iterations 和 max_execution_time 是安全网 |
| **常见问题** | 循环、幻觉、长上下文、工具选择错误 |

---

## ✅ 自测问题

1. 什么是 Agent 的多步推理？什么情况下 Agent 需要多步？
2. ConversationBufferWindowMemory 和 ConversationSummaryMemory 各有什么优缺点？
3. 一个搜索工具的函数名是 `search`，参数是 `q` 和 `n`。这有什么不好？怎么改进？
4. Agent 的 `max_iterations` 设太大或太小会有什么问题？
5. Agent 为什么会陷入死循环？如何预防？
6. 你如何调试一个行为异常的 Agent？

---

**🔗 上一篇: [LangChain入门](./02-langchain-intro.md)**
**🔗 下一篇: [Agentic RAG](./04-agentic-rag.md)** ➡️
