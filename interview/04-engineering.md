# 面试题：工程实践篇

> 难度：⭐⭐ ~ ⭐⭐⭐
> 相关主题：推理优化、RAG、Agent、评估

---

## Q1: 🪜 KV-Cache 的原理是什么？它如何降低计算量？

⭐⭐⭐ **深入**

**核心思想**：缓存已经计算过的 Key 和 Value，每个新 token 只需计算新位置的 Q、K、V。

**传统方法**（每步重新计算所有 Attention）：
- Step n 需要计算 n×n 的 Attention 矩阵
- 总计算复杂度 O(1²+2²+...+n²) = O(n³)

**KV-Cache 方法**：
- Step 1: 计算 K₁, V₁ → 缓存
- Step n: 计算 K_n, V_n → 拼接到缓存 → Attention(Q_n, [K₁..K_n], [V₁..V_n])
- 每步复杂度 O(n) → 总复杂度 O(n²)

**代价**：显存占用随序列长度线性增长。长文本时 KV-Cache 是主要显存消耗者。

---

## Q2: 🪜 什么是量化？GPTQ 和 AWQ 有什么区别？

⭐⭐⭐ **深入**

量化：用低位宽数据（如 INT4/INT8）近似表示 FP16 模型权重，减少显存占用。

**GPTQ** (Post-Training Quantization)：
- 逐层进行 Hessian 感知的量化
- 用校准数据确定哪些权重更重要
- 效果好，但需要校准数据

**AWQ** (Activation-aware Weight Quantization)：
- 通过分析激活值找到"重要通道"（salient channels）
- 对重要通道保留更高精度
- 不需要校准数据反向传播
- 更通用，效果接近或超过 GPTQ

**区别**：
- GPTQ 关注权重本身的重要性，AWQ 关注激活值的分布
- AWQ 计算成本更低，部署更方便

---

## Q3: 🪜 Speculative Decoding 的原理是什么？

⭐⭐⭐ **深入**

**核心思想**：用小模型快速生成候选 tokens，大模型并行验证。

```
1. Draft Model (小模型) 快速生成 k 个 tokens
2. Target Model (大模型) 并行验证这些 tokens 的概率
3. 接受与 draft 一致的 tokens，在第一个不一致处停止
4. 从该位置用大模型重新生成
```

**为什么加速**：
- 大模型 Decode 的瓶颈是**内存带宽**（逐 token 读取权重）
- 验证阶段可以并行计算 k 个位置 → 更好地利用带宽
- 如果接受率高（70-90%），有效速度提升 2-3x

**要求**：Draft Model 的分布不能和 Target Model 差太远。

---

## Q4: 🪜 RAG 的基本工作流程是什么？

⭐⭐ **进阶**

```
用户查询
  → Embedding Model 编码
  → 向量检索 (Top-K)
  → 可选 Reranking
  → 拼装 Prompt (Query + 检索结果)
  → LLM 生成回答
```

**核心模块**：
1. Document Chunking（分块 + 重叠）
2. Embedding Model（文本 → 向量）
3. Vector DB（存储 + 检索）
4. Retriever（混合搜索最佳）
5. Generator（LLM）

---

## Q5: 🪜 RAG 和长上下文模型各有什么适用场景？

⭐⭐ **进阶**

| 场景 | 选择 | 原因 |
|------|------|------|
| 企业知识库（海量文档） | RAG | 检索成本固定，知识量无上限 |
| 单篇长文档分析 | 长上下文 | 不需要检索，直接分析 |
| 实时信息查询 | RAG | 更新成本低 |
| 代码库理解 | 两者结合 | 检索 + 全局上下文 |

**不是替代关系，而是互补。**

---

## Q6: 🪜 什么是 ReAct 模式？它和 Function Calling 的关系？

⭐⭐⭐ **深入**

**ReAct** = Reasoning + Acting

模型交替输出：
```
Thought: ... (推理)
Action: tool_name(params) (调用工具)
Observation: ... (工具返回)
Thought: ... (基于结果继续推理)
...
Answer: ... (最终回答)
```

**ReAct vs Function Calling**：
- Function Calling 是**手段**（模型输出结构化函数调用）
- ReAct 是**模式**（推理 + 行动交替循环）
- 两者互补：ReAct 模式通过 Function Calling 来调用工具

---

## Q7: 🪜 什么是 "Lost in the Middle"？如何应对？

⭐⭐ **进阶**

当给模型很长的上下文时，模型倾向于：
- 记住**开头**的信息（primacy effect）
- 记住**结尾**的信息（recency effect）
- **中间**部分容易被遗忘

**应对**：
1. 最重要的信息放在 prompt 开头或结尾
2. RAG 中对检索结果重排，把最相关的放在最前
3. 文档摘要前置 + 详情附后

---

## Q8: 🪜 LLM-as-Judge 评估有什么常见的偏差？

⭐⭐ **进阶**

| 偏差 | 说明 | 缓解 |
|------|------|------|
| **位置偏差** | 倾向于选第一个/最后一个 | 交换顺序重复评估 |
| **自偏偏差** | 更偏好自己的输出 | 用不同模型评估 |
| **长度偏差** | 更偏好长回答 | 控制回答长度 / 评估细则 |
| **语气偏差** | 更偏好自信语气 | 关注事实不关注语气 |

---

## Q9: 🪜 Continuous Batching 比 Static Batching 好在哪里？

⭐⭐ **进阶**

**Static Batching**：等 batch 中所有请求完成，一起返回 → 等待慢请求，GPU 资源浪费。

**Continuous Batching**：动态调度，请求的 Prefill 和 Decode 阶段可以交错执行。

- 一个请求在做 Prefill（计算密集型）
- 另一个请求在做 Decode（内存密集型）
- 充分利用 GPU 的计算和带宽资源

**效果**：吞吐量提升 2-10x（取决于负载特征）。

---

## Q10: 🪜 评估 LLM 时需要注意什么？数据泄露如何处理？

⭐⭐ **进阶**

**注意事项**：
1. **数据泄露**：确保评测数据不在训练集中 → 用新数据、留出验证集
2. **多样性**：覆盖各种任务类型和难度
3. **统计显著性**：样本量足够
4. **自动 vs 人工**：自动粗筛 + 人工精验

**检测数据泄露的方法**：
- 训练集和测试集的 n-gram 重叠分析
- 模型在测试集上的 PPL 异常低（明显低于预期）
- 构建专门的反向验证集

---

## 📌 进阶题

### Q11: PagedAttention (vLLM) 的核心思想是什么？

⭐⭐⭐ **深入**

类似操作系统虚拟内存管理：
- 将 KV-Cache 分成固定大小的"页"（page）
- 逻辑上连续的 KV 可以在物理上不连续
- 消除显存碎片
- 支持 Copy-on-Write（共享 KV 页）

**效果**：显存利用率提升，支持更大的 batch size，吞吐量 2-10x。

### Q12: Prefill 和 Decode 阶段各有什么计算特征？

⭐⭐⭐ **深入**

| 阶段 | 计算特征 | 瓶颈 |
|------|----------|------|
| **Prefill** | 计算密集型、Batched | 计算能力 (compute bound) |
| **Decode** | 逐个 token、逐行权重读取 | 内存带宽 (memory bound) |

**优化方向不同**：
- Prefill → Flash Attention、算子融合
- Decode → KV-Cache 优化、量化、Speculative Decoding

### Q13: 混合检索 (Hybrid Search) 为什么比纯向量检索好？

⭐⭐ **进阶**

```
Score = α × vector_score + (1-α) × bm25_score
```

- **向量检索**：语义匹配强（"怎么修车" → "汽车维修指南"）
- **BM25**：精确匹配强（"Python 3.12 新特性" → 必须包含"Python 3.12"）
- 两者互补，同时使用效果更好

### Q14: RAG 的 Chunk Size 如何选择？

⭐⭐ **进阶**

- 太小（<128） → 上下文不足，缺乏语义
- 太大（>2048） → 噪声多，检索精度下降
- **推荐 start with**：chunk_size=512, overlap=50
- 根据文档类型调整：技术文档可大些，对话数据可小些

### Q15: Agent 的 Tool Use 设计中最重要的原则是什么？

⭐⭐ **进阶**

1. **工具描述清晰**：包括什么时候用、参数含义、返回格式
2. **可靠的错误处理**：工具可能失败，Agent 需要能优雅处理
3. **权限控制**：敏感工具需要用户确认
4. **安全性**：防止工具被滥用或注入
5. **可观测性**：记录工具调用日志，方便调试

---

**🔗 [训练与微调篇](./03-training.md) | [← 返回索引](./README.md) | [进阶与开放篇 →](./05-advanced.md)**
