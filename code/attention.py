"""
Scaled Dot-Product Attention 从零实现（纯 Python，无需 numpy）

帮助理解：
1. Q, K, V 的计算过程
2. 为什么需要 /√d_k
3. Causal Mask 的实现
4. Multi-Head 的拼接
"""

import math
import random


def softmax(x):
    """Softmax（safe 版本，防止数值溢出）"""
    max_val = max(x)
    exp_x = [math.exp(v - max_val) for v in x]
    s = sum(exp_x)
    return [v / s for v in exp_x]


def matmul(A, B):
    """矩阵乘法"""
    m, n, k = len(A), len(B[0]), len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(k))
             for j in range(n)] for i in range(m)]


def transpose(M):
    """矩阵转置"""
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def scaled_dot_product_attention(Q, K, V, use_causal=False):
    """
    标准的 Scaled Dot-Product Attention
    
    Q, K, V 均为二维矩阵 (seq_len, d_k)
    """
    d_k = len(Q[0])
    seq_len_q, seq_len_k = len(Q), len(K)

    # 1. Q · Kᵀ
    scores = matmul(Q, transpose(K))

    # 2. /√d_k
    for i in range(seq_len_q):
        for j in range(seq_len_k):
            scores[i][j] /= math.sqrt(d_k)

    # 3. Causal Mask（可选）
    if use_causal:
        for i in range(seq_len_q):
            for j in range(i + 1, seq_len_k):
                scores[i][j] = -1e9

    # 4. Softmax（每行）
    attn_weights = [softmax(row) for row in scores]

    # 5. ·V
    output = matmul(attn_weights, V)

    return output, attn_weights


def multi_head_attention(X, num_heads=4):
    """
    简化版 Multi-Head Attention：直接切分最后一维
    """
    seq_len, d_model = len(X), len(X[0])
    d_k = d_model // num_heads

    # 切分
    heads = []
    for h in range(num_heads):
        s, e = h * d_k, (h + 1) * d_k
        heads.append([[row[c] for c in range(s, e)] for row in X])

    # 每个 head 做 attention
    outputs = []
    for h in range(num_heads):
        out, _ = scaled_dot_product_attention(heads[h], heads[h], heads[h])
        outputs.append(out)

    # 拼接
    return [sum(list(h), []) for h in zip(*outputs)]


def demonstrate_attention_patterns():
    """演示不同类型的 attention 模式"""
    d_k, seq_len = 4, 5
    random.seed(42)
    X = [[random.gauss(0, 1) for _ in range(d_k)] for _ in range(seq_len)]

    print("=" * 60)
    print("Self-Attention 模式演示")
    print("=" * 60)

    # —— 无 mask ——
    _, attn = scaled_dot_product_attention(X, X, X, use_causal=False)
    print("\n1. 双向 Self-Attention（无 mask）：")
    print("   每个位置可以看到所有位置")
    for i, row in enumerate(attn):
        print(f"   位置 {i}: {[round(v, 3) for v in row]}")

    # —— Causal mask ——
    _, attn_c = scaled_dot_product_attention(X, X, X, use_causal=True)
    print("\n2. Causal Self-Attention（有 mask）：")
    print("   每个位置只能看到自己及之前的位置")
    for i, row in enumerate(attn_c):
        print(f"   位置 {i}: {[round(v, 3) for v in row]}")

    # —— Scaling 的重要性 ——
    d_k_large = 128
    X_large = [[random.gauss(0, 1) for _ in range(d_k_large)] for _ in range(seq_len)]

    scores_no = matmul(X_large, transpose(X_large))
    attn_no = [softmax(row) for row in scores_no]

    scores_sc = [[v / math.sqrt(d_k_large) for v in row] for row in scores_no]
    attn_sc = [softmax(row) for row in scores_sc]

    print(f"\n3. Scaling 的重要性（d_k={d_k_large} 时）：")
    print("   无 scaling → 分布过于极端（几乎 one-hot）：")
    print(f"   {[round(v, 3) for v in attn_no[0]]}")
    print("   有 scaling → 分布平滑，梯度合理：")
    print(f"   {[round(v, 3) for v in attn_sc[0]]}")


if __name__ == "__main__":
    demonstrate_attention_patterns()

    print("\n" + "=" * 60)
    print("Multi-Head Attention 演示")
    print("=" * 60)
    seq_len, d_model = 4, 16
    random.seed(42)
    X = [[random.gauss(0, 1) for _ in range(d_model)] for _ in range(seq_len)]
    out = multi_head_attention(X, num_heads=4)
    print(f"输入形状: ({seq_len}, {d_model})")
    print(f"输出形状: ({len(out)}, {len(out[0])})")
    print("→ 输入输出形状保持不变 ✓")
