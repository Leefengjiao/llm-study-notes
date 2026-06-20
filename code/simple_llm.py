"""
极简 LLM 推理演示（纯 Python，无需第三方库）

展示自回归生成的核心逻辑：
1. Prompt → input_ids
2. 模拟 Transformer 计算 → logits
3. 温度采样 → 下一个 token
4. 拼接 → 重复
"""

import math
import random

# ── 工具函数 ──────────────────────────────────────────

def softmax(logits):
    max_l = max(logits)
    exp_l = [math.exp(v - max_l) for v in logits]
    s = sum(exp_l)
    return [v / s for v in exp_l]


def sample(logits, temperature=1.0):
    """温度采样"""
    logits = [v / temperature for v in logits]
    probs = softmax(logits)
    r = random.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += p
        if r < cum:
            return i
    return len(probs) - 1


# ── 模拟 LLM ──────────────────────────────────────────

class SimpleLLM:

    VOCAB = [
        "<BOS>", "<EOS>", "我", "喜欢", "学习", "大模型",
        "你", "好", "人工", "智能", "今天", "天气", "不错",
        "请", "解释", "一下", "Transformer", "Attention", "是", "什么",
        "的", "一个", "很", "非常",
    ]
    BOS = 0
    EOS = 1

    def __init__(self, seed=42):
        random.seed(seed)
        self.vocab_size = len(self.VOCAB)
        # 模拟的"世界知识"—— (上一个 token → {下一个 token: logits 加成})
        self.knowledge = {
            2: {3: 4.0, 17: 3.0},             # 我  → 喜欢 / 是
            3: {4: 4.0, 5: 3.0, 6: 2.0},      # 喜欢 → 学习 / 大模型 / 你
            4: {5: 4.0, 16: 2.0, 8: 2.0},     # 学习 → 大模型 / Transformer / 人工
            10: {11: 5.0},                     # 今天 → 天气
            11: {12: 4.0, 7: 3.0},            # 天气 → 不错 / 好
            13: {14: 5.0},                     # 请 → 解释
            14: {15: 4.0, 16: 3.0},           # 解释 → 一下 / Transformer
            16: {17: 3.0, 18: 2.0},           # Transformer → Attention / 是
        }

    def forward(self, input_ids):
        """模拟 Transformer 前向传播 → 返回最后一个位置的 logits"""
        n = self.vocab_size
        noise = [random.gauss(0, 0.1) for _ in range(n)]
        last = input_ids[-1]
        if last in self.knowledge:
            for tok, boost in self.knowledge[last].items():
                noise[tok] += boost
        return noise

    def generate(self, prompt_tokens, max_len=10, temperature=0.8):
        """自回归生成"""
        ids = prompt_tokens[:]

        print(f"Prompt: {' '.join(self.tok(t) for t in prompt_tokens)}")
        print()
        for step in range(max_len):
            logits = self.forward(ids)
            next_tok = sample(logits, temperature)
            ids.append(next_tok)
            print(f"  第 {step+1} 步 → '{self.tok(next_tok)}'  (T={temperature})")
            if next_tok == self.EOS:
                print(f"\n✅ 遇到 <EOS>，生成结束")
                break
        return ids

    @staticmethod
    def tok(t):
        return SimpleLLM.VOCAB[t] if t < len(SimpleLLM.VOCAB) else f"[{t}]"

    @staticmethod
    def encode(text):
        """贪婪匹配的 tokenizer（最长匹配优先）"""
        tokens = []
        i = 0
        while i < len(text):
            found = False
            for j in range(len(text), i, -1):
                cand = text[i:j]
                if cand in SimpleLLM.VOCAB:
                    tokens.append(SimpleLLM.VOCAB.index(cand))
                    i = j
                    found = True
                    break
            if not found:
                i += 1
        return tokens

    @staticmethod
    def decode(ids):
        return "".join(SimpleLLM.VOCAB[t] if t < len(SimpleLLM.VOCAB) else "?" for t in ids)


# ── 运行演示 ──────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🤖 模拟自回归语言模型生成过程")
    print("=" * 60)
    print("""
真实流程：
  文本 → Tokenizer → Transformer(N层) → Logits → 采样 → 下一个 token → 拼接 → 重复
    """)

    prompts = ["我喜欢", "今天", "请解释一下"]

    for text in prompts:
        print("\n" + "=" * 60)
        print(f"🔤 Prompt: {text}")
        print("=" * 60)

        for temp in (0.3, 0.8, 1.5):
            model = SimpleLLM(seed=42)
            prompt_ids = SimpleLLM.encode(text)
            tokens = model.generate(prompt_ids, max_len=7, temperature=temp)
            gen = SimpleLLM.decode(tokens)
            print(f"\n🌡️ T={temp} → {gen}")
            if temp == 0.3:
                print("   解释：低温 → 确定性高，适合代码/事实性回答")
            elif temp == 0.8:
                print("   解释：中温 → 平衡确定性与多样性")
            elif temp == 1.5:
                print("   解释：高温 → 随机性大，适合创意内容")
            print()

    print("=" * 60)
    print("🔑 关键理解")
    print("=" * 60)
    print("""
1. LLM 的核心是学习文本分布，不是真正的"理解"
2. 每次只预测下一个 token，但一步步形成连贯输出
3. Temperature 控制随机性：低→确定，高→创造
4. 温度采样的本质：对 logits 做缩放后 softmax 采样
   - logits / T 越小 → softmax 越平滑 → 更多随机性
   - logits / T 越大 → softmax 越尖锐 → 更确定
    """)
