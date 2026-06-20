# 第5章. LangGraph

## 🎯 学习目标
- 理解 LangGraph 和 LangChain Agent 的区别
- 掌握 StateGraph 的核心概念
- 理解记忆（Memory）和人机协同（HITL）的实现
- 了解多 Agent 协作模式

---

## 5.1 为什么需要 LangGraph？

### LangChain Agent 的局限

LangChain 的高层 Agent 虽然方便，但：

| 问题 | 说明 |
|------|------|
| **有限的控制流** | Agent 只能是线性循环（思考→行动→观察） |
| **难以构建复杂状态** | 多个 Agent 之间的状态共享困难 |
| **没有图结构** | 不能表示分支、并行、循环等复杂流程 |
| **人机协同不自然** | 打断 Agent 执行流程修改结果不方便 |
| **固定行为模式** | 所有 Agent 都遵循同一个模板 |

### LangGraph 的定位

> LangGraph 是一个**底层框架**，让你可以用**有向图**的方式精确控制 Agent 的行为。

```
LangChain (高层)
  └─ 快速、简单、模板化

LangGraph (底层)
  └─ 灵活、精确、可定制
```

---

## 5.2 LangGraph 核心概念

### StateGraph（状态图）

```
状态 (State) ── 整个图共享的数据
   │
   ▼
节点 (Node) ── 图中的"步骤"（一个函数）
   │
   ▼
边 (Edge) ── 定义节点之间的连接
   │
   ▼
条件边 (Conditional Edge) ── 根据状态决定走哪条路
```

### 核心类比

```
就像写程序：
  State = 全局变量（所有函数共享的数据）
  Node = 一个函数
  Edge = 函数 A 执行完后调用函数 B
  Conditional Edge = if/else 判断
```

### 最小示例

```python
from langgraph.graph import StateGraph, END

# 1. 定义状态
class AgentState(TypedDict):
    messages: list
    next_step: str

# 2. 定义节点（函数）
def call_model(state: AgentState):
    """调用 LLM"""
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):
    """条件边：判断是否要继续"""
    last_message = state["messages"][-1]
    if "工具调用" in last_message:
        return "工具节点"
    return "结束"

# 3. 构建图
graph = StateGraph(AgentState)
graph.add_node("model", call_model)
graph.add_node("工具节点", run_tool)

graph.set_entry_point("model")
graph.add_conditional_edges(
    "model",
    should_continue,
    {
        "工具节点": "工具节点",
        "结束": END,
    }
)
graph.add_edge("工具节点", "model")

# 4. 编译
app = graph.compile()
```

---

## 5.3 状态管理

### 什么是"状态"？

在 LangGraph 中，**状态 (State)** 是在整个图中传递的数据对象。

```python
class AgentState(TypedDict):
    # 必选：消息历史
    messages: Annotated[list, add_messages]
    
    # 自定义状态
    user_info: dict
    search_results: list
    intermediate_steps: list
    retry_count: int
```

关键特性：
- **所有节点都可以读写 State**
- **Reducer**（如 `add_messages`）定义了如何更新状态
- **状态是不可变的**——每次更新返回新状态

### Reducer 的作用

```python
from langgraph.graph.message import add_messages

# 默认 reducer：append（追加）
# add_messages：合并消息列表（去重）
class State(TypedDict):
    messages: Annotated[list, add_messages]
    counter: int  # 默认是"覆盖"（用新值替换旧值）
```

---

## 5.4 记忆 (Memory in LangGraph)

### LangGraph 的记忆方式

```
短期记忆：当前图执行的 State 中（自动传递）
长期记忆：用 checkpoint 持久化整个图状态
```

### Checkpoint 持久化

```python
from langgraph.checkpoint import MemorySaver

# 创建记忆保存器
memory = MemorySaver()

# 编译时传入
app = graph.compile(checkpointer=memory)

# 每次执行需要 thread_id
config = {"configurable": {"thread_id": "用户-会话-001"}}
result = app.invoke(
    {"messages": [("human", "你好")]},
    config=config
)

# 同一个 thread_id 可以继续对话
result2 = app.invoke(
    {"messages": [("human", "我刚才说了什么？")]},
    config=config  # ← 同一个 thread_id
)
```

### 记忆的粒度

| 粒度 | 作用域 | 实现 |
|------|--------|------|
| **会话级** | 一次对话内 | State 自动传递 |
| **用户级** | 跨会话持久化 | Checkpoint + thread_id |
| **应用级** | 所有用户共享 | 外部数据库 |

---

## 5.5 人机协同 (HITL)

### 为什么需要 HITL？

有些场景 AI 不应该完全自主：
- **关键决策**：付款、删除数据
- **边界情况**：模型不确定时
- **审核环节**：AI 生成内容需要人工确认
- **信息修正**：用户需要补充或纠正信息

### LangGraph 的 HITL 实现

```python
# 定义一个"需要确认"的节点
def human_review(state: AgentState):
    """等待人类确认"""
    # 这里 LangGraph 会暂停执行
    # 等待外部输入（人类的确认）
    return {"status": "awaiting_review"}

# 构建图
graph.add_node("自动生成", generate_content)
graph.add_node("人工审核", human_review)
graph.add_node("提交", submit_content)

graph.add_edge("自动生成", "人工审核")

# 条件：根据审核结果决定走哪条路
def review_decision(state):
    if state.get("approved"):
        return "提交"
    else:
        return "自动生成"  # 重新生成

graph.add_conditional_edges(
    "人工审核",
    review_decision,
    {"提交": "提交", "重新生成": "自动生成"}
)
```

### HITL 的执行流程

```
用户请求 → AI 生成方案 → 等用户确认 → 用户修改/确认 → 继续执行
                              ↓
                        （图在此暂停，等待输入）
```

---

## 5.6 多 Agent 协作

### Supervisor 模式

```
                    ┌─────────────┐
                    │  Supervisor  │ ← 负责任务分配和协调
                    └──────┬──────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
      ┌──────────┐  ┌──────────┐  ┌──────────┐
      │  搜索    │  │  分析    │  │  写作    │
      │  Agent   │  │  Agent   │  │  Agent   │
      └──────────┘  └──────────┘  └──────────┘
```

在 LangGraph 中，每个 Agent 是一个 Node，Supervisor 决定 Edge 的走向。

### Pipeline 模式

```
检索 Agent → 分析 Agent → 写作 Agent → 审校 Agent
```

### Debate 模式

```
Agent A 提出方案
Agent B 批评方案
Agent C 综合裁决
```

---

## 5.7 LangGraph vs LangChain Agent 对比

| 维度 | LangChain Agent | LangGraph |
|------|----------------|-----------|
| **抽象层次** | 高层封装 | 底层控制 |
| **控制流** | 固定的循环模板 | 自定义有向图 |
| **状态管理** | Memory 模块 | State + Reducer |
| **HITL** | 不原生支持 | 原生支持(暂停/恢复) |
| **多 Agent** | 不支持 | 支持（图结构） |
| **学习曲线** | 平缓 | 较陡 |
| **灵活性** | 受限 | 极高 |
| **适用场景** | 标准 Agent | 复杂流程、精细控制 |

---

## ✅ 自测问题

1. LangGraph 和 LangChain Agent 的核心区别是什么？什么场景选哪个？
2. StateGraph 中的 State、Node、Edge、Conditional Edge 各代表什么？
3. 为什么 LangGraph 需要 Reducer？add_messages 这个 reducer 做了什么？
4. LangGraph 中如何实现跨对话的记忆？Checkpoint 和 thread_id 的作用是什么？
5. 什么是 HITL？在什么场景下需要人机协同？
6. 如果要实现一个"AI 写日报 → 领导审核 → 修改 → 确认 → 发送"的流程，LangGraph 的图应该怎么设计？
7. Supervisor 模式中，多个 Agent 之间的状态如何共享？

---

**🔗 上一篇: [Agentic RAG](./04-agentic-rag.md)**
**🔗 下一篇: [项目实战](./06-project.md)** ➡️
