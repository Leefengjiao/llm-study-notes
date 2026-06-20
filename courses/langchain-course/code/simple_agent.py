"""
LangChain Agent 入门示例

演示：
1. 定义 Tool
2. bind_tools 绑定到模型
3. Agent 的执行循环

注意：运行前需要设置 API Key
export DEEPSEEK_API_KEY=your_key_here
"""

# ⚠️ 运行前安装依赖：
# pip install langchain-core langchain-openai

"""
这段代码是"概念演示"，展示 Agent 的核心逻辑。
你也可以用代码编辑器查看它，理解每一步在做什么。
"""

SAMPLE_CODE = '''
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool


# ── 1. 定义工具 ─────────────────────────────────

@tool
def get_weather(location: str):
    """查询指定城市的当前天气"""
    # 实际项目中这里会调用天气 API
    return f"{location} 当前天气：晴朗，25°C"


@tool
def calculate(expression: str):
    """执行数学计算"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误：{e}"


# ── 2. 创建模型并绑定工具 ───────────────────────

model = ChatOpenAI(
    model="deepseek-chat",
    temperature=0.7,
)
model_with_tools = model.bind_tools([get_weather, calculate])


# ── 3. 工具调用循环 ─────────────────────────────

def run_agent(query: str, max_iterations: int = 5):
    """
    手动实现 Agent 的执行循环（演示用）
    
    真实场景中应该用 AgentExecutor
    """
    messages = [{"role": "user", "content": query}]
    
    for i in range(max_iterations):
        print(f"\\n{'='*50}")
        print(f"Step {i+1}: 调用 LLM")
        
        # 调用模型
        response = model_with_tools.invoke(messages)
        messages.append(response)
        
        # 检查是否有工具调用
        if not response.tool_calls:
            print(f"LLM 回答: {response.content}")
            return response.content
        
        # 执行工具
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"调用工具: {tool_name}({tool_args})")
            
            # 选择并执行工具
            if tool_name == "get_weather":
                result = get_weather.invoke(tool_args)
            elif tool_name == "calculate":
                result = calculate.invoke(tool_args)
            else:
                result = f"未知工具: {tool_name}"
            
            print(f"工具返回: {result}")
            
            # 将工具结果加入消息
            messages.append({
                "role": "tool",
                "content": result,
                "tool_call_id": tool_call["id"],
            })
    
    print(f"\\n⚠️ 达到最大迭代次数 ({max_iterations})")
    return "未能在限制步数内完成"


# ── 4. 运行 ─────────────────────────────────────

if __name__ == "__main__":
    print("🤖 Agent 执行演示")
    print("运行前请确保设置 DEEPSEEK_API_KEY")
    print()
    
    # 示例查询
    queries = [
        "杭州今天天气如何？",
        "计算 (15 + 23) * 2 等于多少？",
    ]
    
    for q in queries:
        print(f"\\n\\n📝 用户: {q}")
        result = run_agent(q)
        print(f"\\n✅ 最终回答: {result}")
'''

if __name__ == "__main__":
    print(SAMPLE_CODE)
    print("\\n" + "=" * 60)
    print("📖 这个文件展示了一个完整的 Agent 执行流程")
    print("   定义工具 → 绑定模型 → 执行循环")
    print("=" * 60)
