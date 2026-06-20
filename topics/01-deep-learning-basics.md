# 1. 神经网络与深度学习基础

## 🎯 学习目标
- 理解神经网络的基本结构和前向/反向传播过程
- 掌握常见激活函数及其适用场景
- 理解过拟合与正则化方法
- 了解常见优化器的工作原理

---

## 1.1 神经元与感知机

### 核心概念

**单个神经元**做的事情很简单：
```
输入: x₁, x₂, ..., xₙ
权重: w₁, w₂, ..., wₙ
偏置: b
输出: activation( Σ(wᵢ·xᵢ) + b )
```

关键 insight：**每个神经元就是一个"特征检测器"**，它学习的是输入的加权组合，然后通过激活函数决定要不要"兴奋"（点火）。

### 感知机 → 多层网络

感知机 (Perceptron) 只有输入层和输出层，只能解决线性可分问题（如 AND、OR）。多层感知机 (MLP) 通过引入**隐藏层**和**非线性激活函数**，可以逼近任意复杂函数——这就是**通用近似定理** (Universal Approximation Theorem)。

---

## 1.2 激活函数

### 常见激活函数对比

| 函数 | 公式 | 范围 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|------|----------|
| Sigmoid | σ(x)=1/(1+e⁻ˣ) | (0, 1) | 平滑、可解释为概率 | 梯度消失、非零中心 | 二分类输出层 |
| Tanh | tanh(x) | (-1, 1) | 零中心、比 Sigmoid 强 | 仍有梯度消失 | RNN、某些 FC 层 |
| ReLU | max(0, x) | [0, ∞) | 计算快、缓解梯度消失 | Dead ReLU、非零中心 | **默认选择** |
| Leaky ReLU | max(0.01x, x) | (-∞, ∞) | 解决 Dead ReLU | 额外超参数 | ReLU 失效时 |
| GELU | x·Φ(x) | (-∞, ∞) | 连续、BERT/GPT 标配 | 计算稍复杂 | **Transformer 首选** |
| Swish/SiLU | x·σ(x) | (-∞, ∞) | 自门控、无界上界 | 同 GELU | 某些现代架构 |

### 💡 记忆技巧

> **ReLU 是默认选择，GELU 是 Transformer 标配**。
> 如果你在做 NLP/LLM，默认用 GELU。

### 梯度消失 (Vanishing Gradient)

这是深层网络的大敌。当网络很深时，链式法则让梯度变成很多小数的乘积 → 梯度趋近于 0 → 浅层参数几乎不更新。

解决方案：
- 使用 ReLU 类激活函数（导数恒为 1 或 0）
- Residual Connection（残差连接）
- Batch/Layer Normalization

---

## 1.3 前向传播与反向传播

这是理解一切神经网络的基础。

### 前向传播 (Forward Pass)

```
输入 x → 层1 → 层2 → ... → 输出 y_hat → 计算 Loss L(y_hat, y_true)
```

每一层做的事情：
```
z = W · a_prev + b    # 线性变换
a = activation(z)     # 非线性变换
```

### 反向传播 (Backpropagation)

核心思想：**链式法则 (Chain Rule)**

```
∂L/∂W = ∂L/∂a · ∂a/∂z · ∂z/∂W
```

三步走：
1. 计算输出层的梯度 (∂L/∂a_output)
2. 从后往前逐层传播梯度
3. 用梯度更新参数：W = W - η · ∂L/∂W

### 🖐️ 用手算验证

假设一个网络：输入 x, 隐藏层 h = ReLU(W₁x + b₁), 输出 y_hat = σ(W₂h + b₂), 损失为 MSE。

前向：
```
z₁ = W₁x + b₁      →  h = max(0, z₁)
z₂ = W₂h + b₂      →  y_hat = σ(z₂)
L = ½(y_hat - y)²
```

反向（就一个样本）：
```
∂L/∂y_hat = y_hat - y
∂L/∂z₂ = ∂L/∂y_hat · σ(z₂)(1-σ(z₂))   # Sigmoid 导数
∂L/∂W₂ = ∂L/∂z₂ · hᵀ
∂L/∂h = W₂ᵀ · ∂L/∂z₂
∂L/∂z₁ = ∂L/∂h · [z₁ > 0]              # ReLU 导数
∂L/∂W₁ = ∂L/∂z₁ · xᵀ
```

> 会推这个，反向传播就掌握了 80%。

---

## 1.4 损失函数

| 任务 | 损失函数 | 公式 |
|------|----------|------|
| 回归 | MSE (均方误差) | L = ½(y_hat - y)² |
| 二分类 | BCE (交叉熵) | L = -[y·log(y_hat) + (1-y)·log(1-y_hat)] |
| 多分类 | Cross Entropy | L = -Σ yᵢ·log(y_hatᵢ) |
| 排序 | Contrastive Loss | L = max(0, margin - sim(pos) + sim(neg)) |

> ⚠️ 注意：PyTorch 的 `CrossEntropyLoss` 内部自带 Softmax，不要在外面再套一层 Softmax。

---

## 1.5 正则化 (Regularization)

防止过拟合的常用手段：

| 方法 | 原理 | 公式/做法 |
|------|------|-----------|
| L1 正则化 | 稀疏权重 | Loss + λ·Σ\|wᵢ\| |
| L2 正则化 | 权重衰减 | Loss + λ·Σwᵢ² |
| Dropout | 随机失活神经元 | 训练时以 p 概率丢弃，推理时乘以 (1-p) |
| Early Stopping | 验证集性能不再提升时停止 | 监控 val loss |
| Data Augmentation | 增加训练数据多样性 | 翻转、旋转、加噪声等 |
| Label Smoothing | 软化真实标签 | y_smooth = (1-ε)·y + ε/K |

### 🔑 核心区别

- **L1 → 特征选择**（让权重变稀疏，很多变为 0）
- **L2 → 权重均衡**（让权重变小但不为 0）
- **Dropout → 集成学习效果**（每次训练不同子网络）

---

## 1.6 优化器

| 优化器 | 核心思想 | 特点 |
|--------|----------|------|
| SGD | 沿梯度方向更新 | 简单、可能陷入局部最优 |
| SGD + Momentum | 积累动量冲破局部极小 | 加速收敛、减少震荡 |
| AdaGrad | 自适应学习率（参数级） | 对稀疏特征好，但学习率单调递减 |
| RMSProp | 指数移动平均梯度平方 | 解决 AdaGrad 学习率消失问题 |
| **Adam** | Momentum + RMSProp + 偏置校正 | **默认选择** |
| AdamW | Adam + 解耦权重衰减 | 比 Adam 泛化更好，LLM 训练标配 |

### Adam 更新公式（理解即可）

```
m_t = β₁·m_{t-1} + (1-β₁)·g_t              # 一阶矩估计
v_t = β₂·v_{t-1} + (1-β₂)·g_t²             # 二阶矩估计
m_hat = m_t / (1-β₁ᵗ)                        # 偏置校正
v_hat = v_t / (1-β₂ᵗ)
θ_t = θ_{t-1} - η·m_hat / (√v_hat + ε)      # 更新
```

默认超参数：β₁=0.9, β₂=0.999, ε=1e-8

---

## 1.7 归一化 (Normalization)

| 方法 | 归一化维度 | 适用 | 公式 |
|------|-----------|------|------|
| Batch Norm | 对 batch 维度 | CNN | 每个通道在 batch 上归一化 |
| Layer Norm | 对特征维度 | RNN/Transformer | 每个样本在特征上归一化 |
| Instance Norm | 对单样本单通道 | 图像风格迁移 | 单样本单通道归一化 |
| Group Norm | 通道分组 | 小 batch 场景 | 通道分组归一化 |

### 💡 LLM 视角

**Transformer 全部使用 Layer Norm**，不适用 Batch Norm。原因是：
- Layer Norm 不依赖 batch size
- Layer Norm 在序列长度上一致
- 训练和推理行为一致

---

## ✅ 自测问题

1. 为什么深度网络需要非线性激活函数？如果全用线性激活会怎样？
2. 推导一个 2 层 MLP 的反向传播过程（手算）。
3. ReLU 的 Dead Neuron 问题是什么？如何解决？
4. L1 和 L2 正则化在贝叶斯视角下分别对应什么先验？
5. Adam 优化器中偏置校正 (bias correction) 为什么必要？
6. 为什么 Transformer 用 LayerNorm 而不是 BatchNorm？
7. 什么是梯度消失？列举至少 3 种缓解方法。
8. Dropout 在训练和推理阶段的行为有何不同？

---

## 📚 扩展阅读

- [CS231n Notes: Neural Networks](https://cs231n.github.io/neural-networks-1/)
- [ distill.pub: Why Momentum Really Works](https://distill.pub/2017/momentum/)
- [Deep Learning Book (Goodfellow et al.)](https://www.deeplearningbook.org/)

---

**🔗 下一篇: [NLP 基础概念](./02-nlp-basics.md)** ➡️
