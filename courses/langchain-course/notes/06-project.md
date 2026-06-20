# 第6章. 项目实战（施工中）

> **⏳ 本章内容正在施工中**，以下是根据课程大纲和 LangChain/LangGraph 最佳实践预设的学习路径。

## 🎯 学习目标
- 综合运用 LangChain + LangGraph + LangSmith
- 完成一个真实的 Agent 项目
- 掌握项目的调试、评估和部署

---

## 6.1 项目建议方向

### 推荐项目 1：AI 智能客服

```
功能：
  - 理解用户问题
  - 查询知识库（Agentic RAG）
  - 查询订单状态（Tool Use）
  - 处理退款/投诉（HITL 审核）
  - 记录对话历史（Memory）
  
技术栈：
  LangChain + LangGraph + LangSmith + Vector DB
```

### 推荐项目 2：自动化报告生成

```
功能：
  - 多数据源采集（搜索、数据库、API）
  - 数据分析与汇总
  - 报告撰写
  - 人工审核修改（HITL）
  
技术栈：
  LangGraph + 多 Agent 协作 + LangSmith
```

### 推荐项目 3：AI 编程助手

```
功能：
  - 理解需求
  - 搜索相关代码库（RAG）
  - 代码生成
  - 代码审查
  - 测试生成
  
技术栈：
  LangChain Agent + 代码执行工具 + LangSmith
```

---

## 6.2 项目开发流程

### 标准流程

```
① 需求分析
   → 确定项目目标和范围
   → 设计 Agent 的行为模式
   
② 原型开发
   → 用 LangChain 快速搭建
   → 验证核心功能
   
③ 精细化控制
   → 用 LangGraph 重构复杂流程
   → 添加 HITL、状态管理
   
④ 调试与评估
   → 用 LangSmith 追踪每次调用
   → 建立评估数据集
   
⑤ 优化与上线
   → 根据评估结果优化
   → 监控线上表现
```

---

## 6.3 LangSmith 在项目中的应用

### LangSmith 的核心功能

| 功能 | 说明 | 在项目中的用途 |
|------|------|---------------|
| **Tracing (追踪)** | 记录每次 LLM 调用 | 调试 Agent 行为 |
| **Evaluation (评估)** | 自动化评估 | 测试 Agent 回答质量 |
| **Datasets (数据集)** | 管理测试数据 | 构建回归测试集 |
| **Monitoring (监控)** | 线上监控 | 跟踪生产环境表现 |
| **Hub (模型库)** | 管理 Prompt | 版本控制 Prompt |

### LangSmith 追踪示例

开启追踪最简单的方式：

```python
import os
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "你的 API Key"

# 之后所有的 LangChain 调用自动被追踪
```

追踪能看到的：
- 每次 LLM 调用的输入/输出
- Token 使用量
- 延迟
- Agent 的每一步（Thought → Action → Observation）

### 评估自动化

```python
from langsmith import Client
from langsmith.evaluation import evaluate

# 定义评估函数
def check_answer_correctness(outputs, reference_outputs):
    """判断 Agent 的回答是否正确"""
    ...

# 运行评估
results = evaluate(
    agent_executor.invoke,
    data="测试数据集名称",
    evaluators=[check_answer_correctness],
)
```

---

## 📌 项目实战 Checklist

### 阶段 1：准备
- [ ] 确定项目需求和范围
- [ ] 设计 Agent 行为流程图
- [ ] 准备测试数据

### 阶段 2：实现
- [ ] 定义 Tool
- [ ] 构建 LangChain Agent
- [ ] 用 LangGraph 优化控制流
- [ ] 添加 Memory
- [ ] 添加 HITL（如果需要）

### 阶段 3：评估
- [ ] 配置 LangSmith 追踪
- [ ] 建立评估数据集
- [ ] 编写自动评估
- [ ] 迭代优化

### 阶段 4：部署
- [ ] 封装为 API（LangServe）
- [ ] 配置 LangSmith 监控
- [ ] 上线观察

---

**🔗 上一篇: [LangGraph](./05-langgraph.md)**
**🔗 🔙 返回课程首页 [README.md](../README.md)**
