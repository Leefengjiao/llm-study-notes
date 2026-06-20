# 第2章. LangChain 入门

## 🎯 学习目标
- 理解 LangChain 核心组件及其作用
- 掌握 Model I/O 的用法：ChatModel, Prompt, OutputParser
- 理解 Tool/Function Calling 的基本原理
- 掌握 Agent 的构建流程

---

## 2.1 LangChain 核心组件

### 组件全景图

```
┌────────────────────────────────────────────────────┐
│                    LangChain                         │
├────────────────────────────────────────────────────┤
│  Model I/O   │  Retrieval   │   Chains   │  Agents │
│  ─────────   │  ─────────   │   ──────   │  ────── │
│  ChatModel   │  Document    │   LCEL     │  Agent  │
│  Prompt      │  Loaders     │   (管道)    │  Tools  │
│  OutputParser│  VectorStore │   Sequence │  Toolkits│
│              │  Embeddings  │   Router   │  Executor│
├──────────────┴──────────────┴────────────┴─────────┤
│  Memory      │  Callbacks   │  LangServe  │  ....  │
│  (短期/长期)  │  (事件钩子)   │  (API部署)  │        │
└────────────────────────────────────────────────────┘
```

### 六个核心模块

| 模块 | 作用 | 类比 |
|------|------|------|
| **Model I/O** | 与大模型交互的接口 | 人的"语言能力" |
| **Retrieval** | 从外部知识源获取信息 | 人的"查阅资料" |
| **Chains** | 串联多个步骤 | 人的"工作流程" |
| **Agents** | 让 LLM 决定下一步做什么 | 人的"自主决策" |
| **Memory** | 记住历史对话 | 人的"短期/长期记忆" |
| **Callbacks** | 监听事件、记录日志 | 人的"自我监控" |

---

## 2.2 Model I/O（模型输入输出）

### 核心流程

```
Prompt Template → ChatModel → OutputParser
     ↓              ↓             ↓
  定义格式       调用大模型     解析结果
```

### ChatModel 示例

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="deepseek-chat")
response = model.invoke("杭州今天天气如何?")
print(response.content)
```

关键点：
- LangChain 通过统一接口兼容所有模型提供商（OpenAI, DeepSeek, Llama...）
- `invoke()` 是最基本的调用方式
- 返回 `AIMessage` 对象

### Prompt Template

不再硬拼字符串，而是用模板：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate([
    ("system", "你是一个{role}，请用{style}的风格回答"),
    ("human", "{input}")
])

# 使用
chain = prompt | model
result = chain.invoke({
    "role": "天气预报员",
    "style": "简洁幽默",
    "input": "杭州明天会下雨吗"
})
```

### OutputParser

将 LLM 的文本输出解析为结构化数据：

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

# 最简单的：直接取文本
parser = StrOutputParser()

# 解析 JSON
json_parser = JsonOutputParser()
```

### LCEL (LangChain Expression Language)

> LangChain 的核心语法：用 `|` 管道符连接组件。

```python
# 一个完整的链
chain = prompt | model | StrOutputParser()
result = chain.invoke({"input": "你好"})
```

`|` 操作符的语义：
- 左侧的输出自动传递给右侧的输入
- 每个组件只需要关心自己的输入/输出
- 类似 Unix 管道的设计哲学

---

## 2.3 什么是 Tool / Function Calling

### 为什么需要 Tool？

LLM 本质上是一个**文本生成模型**，它不能：
- ❌ 查询实时天气
- ❌ 调用数据库
- ❌ 发送 HTTP 请求
- ❌ 执行数学计算

**Tool 就是给 LLM 的"超能力"**——让它可以调用外部系统。

### 工具定义

```python
from langchain_core.tools import tool

@tool
def get_weather(location: str):
    """查询指定城市的当前天气"""
    # 实际这里调用天气 API
    return f"Current weather in {location} is sunny"

# 或者更明确的 Schema 定义
@tool
def search_web(query: str):
    """搜索网络信息"""
    # 调用搜索 API
    return "搜索结果..."
```

### LLM 如何调用 Tool？

三步流程：
```
① LLM 分析：判断需要调用哪个工具
② LLM 输出结构化工具调用请求（tool_call）
   例如：{"name": "get_weather", "args": {"location": "杭州"}}
③ 系统执行工具，将结果返回给 LLM
④ LLM 基于工具结果生成最终回答
```

**关键理解**：LLM 本身不执行工具——它只是**决定"该调用哪个工具"和"传入什么参数"**，实际的工执行由你的代码完成。

### 为什么 LLM 能学会调用工具？

这是**预训练和微调的结果**：
- 训练数据中包含大量函数调用/API 使用的示例
- 通过 SFT 微调教会模型输出结构化的 tool_call 格式
- LLM 学会了模式匹配：当用户问天气 → 调用天气工具

---

## 2.4 Agent 工作原理

### Agent 的核心循环

```
用户输入
   │
   ▼
┌─────────────────────┐
│   LLM 推理           │ ← 思考：需要做什么？
│   → 决定调用工具     │ ← 可以调用哪个工具？
│   → 或者直接回答     │ ← 是否已有答案？
└─────────┬───────────┘
          │
    ┌─────┴─────┐
    ▼           ▼
  调用工具     直接回答
    │
    ▼
  获取结果
    │
    ▼
┌─────────────────────┐
│   LLM 分析结果       │ ← 工具返回了什么？
│   → 继续调用工具     │ ← 还需要更多信息吗？
│   → 或者给出回答     │ ← 可以回答用户了吗？
└─────────┬───────────┘
          │
    循环直到 LLM 决定回答
```

### 代码示例：天气查询 Agent

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# 1. 定义工具
@tool
def get_weather(location: str):
    """查询指定城市的天气"""
    return f"Current weather in {location} is sunny"

# 2. 创建模型并绑定工具
model = ChatOpenAI(model="deepseek-chat")
model_with_tools = model.bind_tools([get_weather])

# 3. 调用（LLM 自动判断是否需要调用工具）
response = model_with_tools.invoke("杭州今天天气如何?")
# response.tool_calls → [{"name": "get_weather", "args": {"location": "杭州"}}]

# 4. 执行工具并返回结果给 LLM
# （需要手动或通过 AgentExecutor 完成这个循环）
```

### Agent 的完整执行流程

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

# 1. 定义工具集
tools = [get_weather, search_web]

# 2. 创建 Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个有用的 AI 助手。"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),  # Agent 的中间推理过程
])

# 3. 创建 Agent
agent = create_tool_calling_agent(model, tools, prompt)

# 4. 创建执行器
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # 打印中间过程
    max_iterations=5,  # 防止无限循环
)

# 5. 运行
result = agent_executor.invoke({"input": "杭州今天天气如何？适合出去玩吗？"})
```

---

## 2.5 Agent vs Chain 的区别

| 维度 | Chain | Agent |
|------|-------|-------|
| **控制流** | 开发者预先定义 | LLM 运行时决定 |
| **灵活性** | 固定流程 | 动态规划 |
| **可预测性** | 高 | 低（LLM 可能走不同路径） |
| **适用场景** | 流程确定的场景 | 需要自主决策的场景 |
| **调试难度** | 低 | 高（需要追踪每次调用） |

---

## 2.6 关键概念总结

### 本章重点

1. **LCEL (`|`)** — LangChain 的核心语法，组件间通过管道连接
2. **Tool** — 给 LLM 的"超能力"，让它可以操作外部系统
3. **bind_tools** — 把工具"绑定"到模型上，告诉模型有哪些工具可用
4. **Agent Executor** — 管理 Agent 的执行循环（思考→行动→观察→...）
5. **agent_scratchpad** — 记录 Agent 的中间推理过程，用于多步决策

### 💡 理解 Tool Calling 的本质

> **LLM 调用工具 ≠ LLM 执行工具**
>
> LLM 的输出是一个"调用意图"，真正的执行在你的代码中。
> 就像你告诉助手"帮我查下天气"，助手不会自己飞出去看天气，
> 而是打开天气 App —— Tool 就是 LLM 的"天气 App"。

---

## ✅ 自测问题

1. LCEL 中的 `|` 操作符是如何工作的？举一个 chain 的例子。
2. `bind_tools()` 的作用是什么？它改变了模型的什么行为？
3. Agent 和 Chain 在处理"查询天气"这个任务时，控制流有什么不同？
4. 写一个函数工具，让它查询指定城市的当前时间。
5. 为什么说 "LLM 不执行工具"？那工具调用到底是谁在执行？
6. agent_scratchpad 的作用是什么？
7. 如果 Agent 陷入了死循环（不断调用工具），怎么办？

---

## 🔗 关联阅读

- [Prompt Engineering 基础](../../topics/09-prompt-engineering.md)
- [LLM Agent 基础](../../topics/14-agents.md)
- [RAG 基础](../../topics/11-rag.md)

---

**🔗 上一篇: [AI通识与基础](./01-ai-fundamentals.md)**
**🔗 下一篇: [Agent进阶](./03-agent-advanced.md)** ➡️
