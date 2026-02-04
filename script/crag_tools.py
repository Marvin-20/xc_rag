# crag_tools.py
import json
import time
from ddgs import DDGS

# ================= CRAG 评估器提示词 =================
# 这是一个专门用来打分的 Prompt，让 LLM 充当“老师”
EVALUATOR_SYSTEM_PROMPT = """你是一个检索质量评估员。你的任务是评估检索到的【参考文档】是否包含了回答【用户问题】所需的关键信息。

请严格按照以下标准判断：
1. Correct (正确): 文档包含回答问题的核心事实，可以直接用来回答。
2. Incorrect (错误): 文档与问题完全无关，或者包含的信息过时/错误。
3. Ambiguous (模糊): 文档包含部分信息，但不足以提供完整答案，需要补充。

请仅输出 JSON 格式的结果，格式如下：
{
    "score": "correct" | "incorrect" | "ambiguous",
    "reason": "简短的判断理由"
}
不要输出任何其他废话。
"""

def evaluate_retrieval(client, model, question, context):
    """
    使用 LLM 评估检索质量
    """
    prompt = f"""【用户问题】: {question}

【参考文档片段】:
{context[:2000]} 

(文档过长已截断，仅评估前2000字符)
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1, # 评估需要稳定，温度调低
            response_format={"type": "json_object"} # 强制 JSON (如果模型支持)
        )
        result_text = response.choices[0].message.content
        # 清洗一下以防万一
        result_text = result_text.replace("```json", "").replace("```", "")
        return json.loads(result_text)
    except Exception as e:
        print(f"⚠️ 评估过程出错，默认按 Ambiguous 处理: {e}")
        return {"score": "ambiguous", "reason": "Evaluator Error"}

def web_search(query, max_results=3, max_retries=3, retry_delay=2):
    """
    使用 DuckDuckGo 进行网络搜索，带重试机制

    Args:
        query: 搜索查询
        max_results: 最大结果数
        max_retries: 最大重试次数
        retry_delay: 重试延迟（秒）
    """
    print(f"🌐 正在进行网络搜索补救: {query} ...")

    for attempt in range(max_retries):
        try:
            results = DDGS().text(query, max_results=max_results)
            if not results:
                print(f"⚠️ 搜索无结果 (尝试 {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                return ""

            # 格式化为类似 Milvus 的上下文格式
            web_context = ""
            for res in results:
                web_context += f"【来源: 网络搜索 - {res['title']}】\n{res['body']}\n链接: {res['href']}\n\n"

            print(f"✅ 网络搜索成功 (尝试 {attempt + 1}/{max_retries})")
            return web_context

        except Exception as e:
            print(f"⚠️ 网络搜索失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                print(f"   {retry_delay}秒后重试...")
                time.sleep(retry_delay)
            else:
                print(f"❌ 网络搜索失败，已达最大重试次数 {max_retries}")
                return ""

    return ""