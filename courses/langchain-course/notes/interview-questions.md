# 🎯 课程专属面试问答

> LangChain / LangGraph / LLM Agent 方向面试题

---

## Q1: 🪜 LangChain 的 LCEL (LangChain Expression Language) 是什么？`|` 操作符是如何工作的？

⭐⭐ **进阶**

LCEL 是 LangChain 的核心语法。`|` 操作符类似 Unix 管道：
- 左侧组件的输出自动成为右侧组件的输入
- 每个组件的输出格式和下一个组件的输入格式要匹配

示例：
```python
chain = prompt | model | StrOutputParser()
```

`|` 操作符背后创建了一个 `RunnableSequence`，它确保组件按顺序执行。

---

## Q2: 🪜 LangChain Agent 和 LangGraph 有什么区别？什么时候选哪个？

⭐⭐⭐ **深入**

| 维度 | LangChain Agent | LangGraph |
|------|----------------|-----------|
| **抽象层次** | 高层封装 | 底层框架 |
| **控制流** | 固定的 ReAct 循环 | 自定义有向图 |
| **状态管理** | 通过 Memory 模块 | 通过 State + Reducer |
| **HITL** | 不支持原生 | 原生支持 |
| **多 Agent** | 不支持 | 支持 |
| **学习曲线** | 平缓 | 较陡 |

**选择建议**：
- 标准 Agent（单工具调用、简单推理）→ LangChain Agent
- 复杂流程（分支、循环、多 Agent、HITL）→ LangGraph

---

## Q3: 🪜 bind_tools() 的作用是什么？LLM 真的"执行"工具吗？

⭐⭐ **进阶**

`bind_tools()` 告诉 LLM "有哪些工具可用"——把工具的定义（名称、参数、描述）作为系统消息的一部分传给 LLM。

**关键理解**：LLM 不执行工具，它只**决定什么时候调用哪个工具、传入什么参数**。实际执行在你的代码中。

```
LLM 输出工具调用请求 →
{ name: "get_weather", args: { "location": "杭州" } }
→ 你的代码执行该函数 → 结果返回给 LLM
```

---

## Q4: 🪜 Agent 为什么会陷入死循环？如何预防？

⭐⭐ **进阶**

**原因**：
1. 工具调用链太长，Agent 没有自然终止
2. 工具返回错误，Agent 反复重试同样的操作
3. Agent 在两种方案间反复切换

**预防**：
```python
AgentExecutor(
    max_iterations=5,        # 最大步数
    max_execution_time=30,   # 最大时间
    early_stopping_method="generate",  # 超时后直接生成回答
    handle_parsing_errors=True,        # 解析错误时继续
)
```

---

## Q5: 🪜 什么是 Agentic RAG？它和传统 RAG 有什么区别？

⭐⭐ **进阶**

**传统 RAG**：一次检索 → LLM 生成回答

**Agentic RAG**：Agent 管理检索过程，可以：
- 自主决定是否检索（不是每个问题都需要检索）
- 选择和切换检索策略（向量/关键词/混合）
- 多步检索（第一次不够就再查）
- 评估检索结果是否足够
- 结合检索和其他工具

**核心区别**：传统 RAG 是固定的"检→答"流程，Agentic RAG 把"检索"本身变成一个由 LLM 决策的智能过程。

---

## Q6: 🪜 LangGraph 中的 State、Node、Edge 分别是什么？什么是 Conditional Edge？

⭐⭐⭐ **深入**

| 概念 | 类比编程 | 说明 |
|------|----------|------|
| **State** | 全局变量 | 整个图共享的数据对象 |
| **Node** | 函数 | 图中的每个步骤 |
| **Edge** | 函数调用 | 从一个节点到另一个节点 |
| **Conditional Edge** | if/else | 根据 State 决定下个节点 |

Conditional Edge 示例：
```python
def should_continue(state):
    if state.get("task_done"):
        return "end"
    return "continue"

graph.add_conditional_edges(
    "agent_node",
    should_continue,
    {"end": END, "continue": "tool_node"}
)
```

---

## Q7: 🪜 LangGraph 如何实现人机协同 (HITL)？

⭐⭐⭐ **深入**

LangGraph 通过在图中插入一个"等待节点"来实现 HITL：

1. 图执行到这个节点时自动暂停
2. 等待外部输入（人工审核结果）
3. 收到输入后，图从暂停处继续执行

这比传统方式的优势：**不需要手动管理状态**，LangGraph 的 Checkpoint 机制自动保存和恢复图的状态。

---

## Q8: 🪜 LangSmith 的 Tracing 为什么对 Agent 开发重要？

⭐⭐ **进阶**

Agent 的执行路径是 LLM 动态决定的。没有 Tracing：
- 不知道 Agent 为什么要调用某个工具
- 不知道工具返回了什么
- 不知道 LLM 基于工具结果生成了什么
- 出了问题很难复现

Tracing 让你：
1. 看到完整执行链（Traces）
2. 检查每步的输入输出
3. 分析 Token 消耗和延迟
4. 复现和调试线上问题

---

## Q9: 🪜 设计一个 Tool 时，最重要的是什么？

⭐⭐ **进阶**

1. **名称要清晰**：LLM 通过名字知道该在什么时候用
2. **描述要充分**：文档字符串准确描述功能和适用场景
3. **参数描述明确**：每个参数名称、类型、描述都要完整
4. **单一职责**：一个工具只做一件事
5. **容错处理**：失败时返回友好信息，不抛异常

反例：
```python
@tool
def do(q):  # ❌ 名字模糊、参数名不明
    """处理"""
    ...
```

正例：
```python
@tool
def search_web(query: str, max_results: int = 5):
    """搜索网络信息，适用于查询实时信息"""
    ...
```

---

## Q10: 🪜 在项目中，你如何判断用 Chain、Agent、还是 LangGraph？

⭐⭐⭐ **深入**

**选择决策树**：

```
任务流程是固定的吗？
  ├─ 是 → 用 Chain（最简单的 `prompt | model | parser`）
  └─ 否 → 需要 LLM 决定控制流吗？
         ├─ 是 → 需要精细控制吗？（分支、循环、HITL）
         │     ├─ 是 → LangGraph
         │     └─ 否 → LangChain Agent
         └─ 否 → 可能不需要 Agent，用 Chain 即可
```

---

## 📌 面试 Tips

- **用实际项目说话**：说"我用 LCEL 构建了一个 chain"比背概念更有力
- **展示思考**：说你为什么选 Agent 而不是 Chain，为什么选 LangGraph 而不是 Agent
- **谈踩过的坑**：Agent 循环、Token 消耗、Tool 设计——这些真实问题更能体现水平
- **不要只说概念**：结合代码示例说明

---

**🔗 [← 返回课程首页](../README.md)**
