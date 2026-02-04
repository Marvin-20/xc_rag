import os
import sys
from openai import OpenAI
# 假设你的检索脚本叫 script.query_milvus
from script.query_milvus import get_context_for_llm, search
from script.crag_tools import evaluate_retrieval, web_search

# ================= 配置区 =================
API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-你的API_KEY")

# 评估用轻量模型省钱，生成用强模型(plus/max)保质量
EVALUATOR_MODEL = "qwen-flash" 
GENERATOR_MODEL = "qwen-max"

TOP_K = 5
MAX_CONTEXT_CHARS = 3000

# 生成用的系统提示词 
SYSTEM_PROMPT = """你是一个专业的铁路标准文档助手。
【回答要求】
1. 基于提供的【参考文档】回答，不要编造。
2. 若文档无相关信息，明确告知。
3. 引用来源。
"""

client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ================= CRAG 核心逻辑 (新加的) =================

def crag_process(user_question, retrieved_context):
    """
    CRAG 的核心路由逻辑：评估 -> 决策 -> 补救
    """
    # 1. 如果检索结果为空，直接判定为 Incorrect
    if not retrieved_context:
        print("🤔 知识库检索为空，直接触发网络搜索...")
        return "incorrect", ""

    # 2. 调用 LLM 评估器
    print("⚖️  正在评估检索质量 (Evaluator)...")
    eval_result = evaluate_retrieval(client, EVALUATOR_MODEL, user_question, retrieved_context)
    score = eval_result.get("score", "ambiguous")
    reason = eval_result.get("reason", "No reason")
    
    print(f"   ---> 评估结果: 【{score.upper()}】")
    print(f"   ---> 理由: {reason}")

    # 3. 动作触发 (Action Trigger)
    final_context = ""
    
    if score == "correct":
        # 【动作：利用】直接使用检索结果 (还可以加上知识精炼 Refinement，这里简化为直接用)
        print("✅ 检索准确，执行 Generate...")
        final_context = retrieved_context

    elif score == "incorrect":
        # 【动作：搜索】丢弃检索结果，使用网络搜索
        print("❌ 检索错误，丢弃知识库，执行 Web Search...")
        web_ctx = web_search(user_question)
        final_context = web_ctx if web_ctx else "（网络搜索也未找到相关信息）"

    else: # ambiguous
        # 【动作：补充】结合两者
        print("⚠️ 检索模糊，执行 Knowledge Supplement (知识库 + Web)...")
        web_ctx = web_search(user_question)
        final_context = f"{retrieved_context}\n\n====== 以下为网络补充信息 ======\n{web_ctx}"

    return score, final_context

# ================= 问答主流程 =================

def rag_chat(user_question, use_crag=True):
    """
    Args:
        user_question (str): 问题
        use_crag (bool): 是否开启 CRAG 模式
    """
    print(f"\n🔍 [1/3] 正在从 Milvus 检索...")
    # 1. 初始检索
    milvus_context = get_context_for_llm(
        user_question,
        top_k=TOP_K,
        max_chars=MAX_CONTEXT_CHARS
    )

    final_context = milvus_context
    
    # 2. CRAG 介入 (如果开启)
    if use_crag:
        print(f"🧠 [2/3] 进入 CRAG 修正流程...")
        score, final_context = crag_process(user_question, milvus_context)
    else:
        print(f"⏭️ [2/3] 标准 RAG 模式，跳过评估...")

    # 3. 生成回答
    print(f"🤖 [3/3] 正在生成回答 (使用 {GENERATOR_MODEL})...")
    
    full_prompt = f"""【参考文档】
{final_context}

【用户问题】
{user_question}
"""

    try:
        completion = client.chat.completions.create(
            model=GENERATOR_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_prompt},
            ],
            temperature=0.3,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"❌ LLM 调用失败: {e}"

# ================= 交互入口 =================

def interactive_chat():
    print("=" * 60)
    print("🚄 CRAG 铁路标准问答系统 (Corrective RAG)")
    print("=" * 60)
    print("输入 'q' 退出")
    print("输入 'mode' 切换 CRAG/Standard 模式")
    
    crag_mode = True

    while True:
        mode_str = "CRAG模式" if crag_mode else "普通模式"
        user_input = input(f"\n❓ [{mode_str}] 请输入问题: ").strip()

        if not user_input: continue
        if user_input.lower() in ['q', 'quit']: break
        
        if user_input.lower() == 'mode':
            crag_mode = not crag_mode
            print(f"🔄 模式已切换为: {'CRAG (带联网纠错)' if crag_mode else '标准 RAG (只查库)'}")
            continue

        answer = rag_chat(user_input, use_crag=crag_mode)
        
        print(f"\n💬 回答:")
        print("-" * 60)
        print(answer)
        print("-" * 60)

if __name__ == "__main__":
    interactive_chat()