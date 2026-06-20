# 8. RLHF 与 DPO

## 🎯 学习目标
- 理解 RLHF 的三阶段流程
- 掌握 Reward Model 的训练目标
- 理解 PPO 在 LLM 微调中的应用
- 掌握 DPO 如何绕过显式 Reward Model

---

## 8.1 为什么需要 RLHF？

### SFT 的局限性

SFT 只是让模型学会"模仿"高质量回复，但：
1. **没有区分"好"和"更好"** — 有些回复虽然合理但不够好
2. **难以优化的价值观** — 有用性、诚实性、安全性不好用交叉熵定义
3. **曝光偏差 (Exposure Bias)** — 训练时 teacher-forcing，推理时 self-generation
4. **标注困难** — 写一个好的完整回复比比较两个回复哪个好难得多

### RLHF 的核心思想

> 用人类的偏好来指导模型训练，让模型学会生成"人类更喜欢"的内容。

而不是"模仿训练数据中的内容"。

---

## 8.2 RLHF 三阶段

```
Phase 1: SFT           Phase 2: Reward Model     Phase 3: RL (PPO)
──────────────         ──────────────────        ────────────────
预训练模型 +            人类标注偏好               PPO 优化策略
人工标注指令数据        训练 Reward Model         以 Reward 为信号
→ 基础指令遵循           → 自动打分器              → 更好的回复
```

### Phase 1: SFT（监督微调）

先收集高质量的人类示教数据，微调预训练模型。

目的：让模型学会基本的对话格式和指令遵循能力。

### Phase 2: 训练 Reward Model (RM)

**数据收集**：让人类标注员比较模型生成的多个回复，选出更好的。

```
Prompt: "解释什么是量子计算"
回复 A: "量子计算是..."          ← 人类偏好: A > B
回复 B: "量子力学研究原子..."    ← 人类偏好: A > B
```

**训练目标**：
```
Loss = -E[log(σ(r(x, y_w) - r(x, y_l)))]

其中:
  r(x, y) = Reward Model 对回复 y 的打分
  y_w = 人类更偏好的回复
  y_l = 人类不那么偏好的回复
  σ = sigmoid 函数
```

本质：RM 就是一个分类器，学习区分"好的"和"差的"回复。

**实践要点**：
- RM 通常和策略模型同规模（或稍小）
- 输出是一个标量（不需要额外特殊层，在最后一层加一个 linear head）
- 训练数据通常来自同一模型的不同生成（on-policy）

### Phase 3: PPO 优化

用 PPO (Proximal Policy Optimization) 算法优化策略模型，使其生成 RM 打分高的回复。

**RLHF 中的 PPO 目标函数**：
```
Objective = E[r(x, y) - β · KL(π_θ(y|x) || π_ref(y|x))]

其中:
  r(x, y) = RM 对回复的打分
  KL(π_θ || π_ref) = 当前策略和初始策略的 KL 散度
  β = KL 惩罚系数
```

**为什么需要 KL 惩罚？**
- 防止模型"欺骗" Reward Model（生成 RM 喜欢但没有意义的内容）
- 防止模型偏离参考策略太远（保持语言能力和多样性）
- 类似正则化的作用

### PPO 训练流程

```
1. 用当前策略 π_θ 生成回复 y
2. RM 给回复打分: r = RM(x, y)
3. 计算优势函数: advantage = r - baseline
4. 计算 PPO loss (含 clip 机制)
5. 计算 KL 惩罚
6. 更新策略参数 θ
7. 重复
```

---

## 8.3 PPO 详解

### PPO 的核心思想

> **不要让策略一步更新太多。** 用 clip 限制每次更新的幅度。

### PPO 的目标函数

```
L_CLIP(θ) = min(
    r_t(θ) · A_t,                           # 原始优势
    clip(r_t(θ), 1-ε, 1+ε) · A_t            # 裁剪后的优势
)

其中:
  r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)  # 新旧策略的比率
  A_t = 优势函数估计
  ε = 裁剪阈值（通常 0.2）
```

直观理解：
- 如果新策略下某动作的概率比旧策略高很多（r > 1+ε），裁剪掉
- 如果低很多（r < 1-ε），也裁剪掉
- 限制每次更新幅度 → 训练更稳定

### RLHF 中 PPO 的特殊之处

LLM + RL 的组合有一些特质：

1. **动作空间巨大**：词表里每个 token 都是一个动作
2. **稀疏奖励**：只有生成完完整回复才得到 RM 打分
3. **KL 惩罚**：防止策略偏离太远（比 clip 更重要的作用）
4. **价值函数 (Value Function)**：通常从策略模型复制一层

### PPO 的显存开销

PPO 需要同时加载多个模型：
- 策略模型 (Actor)
- 参考模型 (Reference, 用于计算 KL)
- 奖励模型 (Reward Model)
- 价值模型 (Critic/Value Function)

→ 4 个模型需要同时驻留显存，是大规模 RLHF 的主要成本。

---

## 8.4 DPO（Direct Preference Optimization）

### 核心突破

> **DPO 不需要显式的 Reward Model，也不需要 PPO 的复杂训练循环。**

关键 insight：RLHF 中的最优策略可以**直接表达为奖励函数的函数**。

### DPO 的目标函数

```
L_DPO(θ) = -E[log σ(β · log(π_θ(y_w|x) / π_ref(y_w|x))
                      - β · log(π_θ(y_l|x) / π_ref(y_l|x)))]
```

### 相比 RLHF 的优势

| 维度 | RLHF (PPO) | DPO |
|------|-----------|-----|
| 需要训练 RM | ✅ 是 | ❌ 否 |
| 复杂度 | 高（4 个模型） | 低（2 个模型） |
| 训练稳定性 | 需要 PPO 超参调优 | 相对稳定 |
| On-policy 数据 | ✅ 需要生成 | ❌ 不需要（off-policy） |
| 效果 | 可能有上限更高 | 通常有竞争力 |
| 计算成本 | 高 | 低 |

### DPO 的局限

- **没有明确的 reward signal**，不能做 reward 分析
- **对偏好数据质量更敏感**
- 不能处理**多轮偏好比较**
- 某些场景下 RLHF/PPO 效果更好（尤其是强 RL 团队）

### 💡 面试高频

> **RLHF 和 DPO 的主要区别：一个显式学 Reward Model 然后用 RL 优化，另一个直接从偏好数据中优化策略。DPO 不需要 RM 和 PPO（训练更简单），但 RLHF 在某些场景下可能表现更好。**

---

## 8.5 偏好数据

### 数据来源

| 方法 | 说明 | 成本 | 质量 |
|------|------|------|------|
| 人工标注 | 真人比较模型回复 | 高 | 最高 |
| AI Feedback | 用 GPT-4 等大模型排序 | 低 | 可能偏差 |
| 用户隐式反馈 | 点赞、收藏等行为 | 极低 | 有噪声 |

### 数据格式

**对比对 (Pairwise)**：
```
prompt, chosen_reply, rejected_reply
"如何做番茄炒蛋", "首先准备...", "番茄炒蛋..."
```

**排名 (Ranking)**：
```
prompt, [reply₁ < reply₂ < reply₃]
// 多个回复按偏好排序
```

**DPO 需要对比对，RLHF 也可以用排名数据。**

### 数据质量要求

- **区分度**：chosen 和 rejected 必须有明显区别
- **多样性**：覆盖各种 prompt 类型
- **真实性**：标注员不能"猜测"（复杂的事实类问题需要专家标注）
- **去毒性**：避免偏见和有害内容

---

## 8.6 RLHF/DPO 的挑战

| 挑战 | 说明 | 缓解方法 |
|------|------|----------|
| **Reward Hacking** | 模型学会欺骗 RM 获得高分 | KL 惩罚、RM 迭代优化 |
| **模式坍塌** | 模型产出多样性下降 | KL 惩罚、温度采样 |
| **对齐税** | 数学/代码等能力下降 | 混合训练、多目标 RL |
| **标注偏差** | 标注员偏好有偏见 | 多标注员、规范指导 |
| **Reward Model 泛化** | RM 对未见过的 prompt 打分不准 | 迭代收集数据 |

---

## ✅ 自测问题

1. 画出 RLHF 的完整三阶段流程图，并解释每个阶段的目的。
2. Reward Model 是如何训练的？它的损失函数是什么？
3. PPO 为什么要用 KL 惩罚？没有 KL 惩罚会怎样？
4. DPO 相比 RLHF 省去了哪部分？它们之间有什么 trade-off？
5. 什么是 Reward Hacking？如何防止？
6. 偏好数据为什么需要"区分度"？如果 chosen 和 rejected 几乎一样好会怎样？
7. RLHF 为什么需要 4 个模型同时加载？有什么优化方法？
8. 什么是 Alignment Tax？它和对齐过程中的 KL 惩罚有什么关系？

---

## 📚 扩展阅读

- [Training language models to follow instructions with human feedback (InstructGPT, 2022)](https://arxiv.org/abs/2203.02155)
- [Direct Preference Optimization (DPO, 2023)](https://arxiv.org/abs/2305.18290)
- [PPO: Proximal Policy Optimization Algorithms (2017)](https://arxiv.org/abs/1707.06347)
- [Deep Reinforcement Learning from Human Preferences (2017)](https://arxiv.org/abs/1706.03741)
- [Constitutional AI: Harmlessness from AI Feedback (2022)](https://arxiv.org/abs/2212.08073)

---

**🔗 上一篇: [监督微调 (SFT)](./07-sft.md)**
**🔗 下一篇: [Prompt Engineering](./09-prompt-engineering.md)** ➡️
