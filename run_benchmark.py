import os
import time
import pandas as pd
from openai import OpenAI
from script.query_milvus import get_context_for_llm
from script.crag_tools import evaluate_retrieval, web_search

# ================= 1. 测试数据集 (精选) =================
# 正样本：答案就在你提供的 TBT30002 片段中
POSITIVE_SAMPLES = [
    # 来源: 5.1.3
    {"id": 1, "type": "Positive", "question": "岗位作业标准中的作业人员分工应按什么执行？"},
    # 来源: 5.3.1
    {"id": 2, "type": "Positive", "question": "调车工作应按哪些依据进行？"},
    # 来源: 5.3.2
    {"id": 3, "type": "Positive", "question": "作固定替换用的调车机车应符合哪些条件？"},
    # 来源: 5.4
    {"id": 4, "type": "Positive", "question": "在扳动道岔时应执行什么制度？"},
    # 来源: 5.5
    {"id": 5, "type": "Positive", "question": "调车作业在空线上牵引运行时，速度不应超过多少？"},
    # 来源: 5.5
    {"id": 6, "type": "Positive", "question": "距停留车位置十车时，调车速度不应超过多少？"},
    # 来源: 5.6.5
    {"id": 7, "type": "Positive", "question": "调车人员发现危及人身安全时应如何处理？"},
    # 来源: 5.7.2.1
    {"id": 8, "type": "Positive", "question": "昼间持有手信号旗的人员在显示信号时，应如何持旗？"},
    # 来源: 5.7.3 a)
    {"id": 9, "type": "Positive", "question": "调车手信号中，停车信号在夜间的显示方式是什么？"},
    # 来源: 5.8.2 表2
    {"id": 10, "type": "Positive", "question": "调车扳道人员使用口笛鸣示一短一长声表示什么意思？"}
]

# 负样本：答案不在提供的片段中，需要联网或无法回答
NEGATIVE_SAMPLES = [
    # 库外知识 - 高铁相关
    {"id": 11, "type": "Negative", "question": "2024年复兴号动车组的最高运营时速是多少？"},
    # 库外知识 - 票价相关
    {"id": 12, "type": "Negative", "question": "铁路儿童票的最新身高和年龄限制标准是什么？"},
    # 库外知识 - 建设规划
    {"id": 13, "type": "Negative", "question": "川藏铁路预计在哪一年全线通车？"},
    # 库外知识 - 其他数据 
    {"id": 14, "type": "Negative", "question": "复兴号动车组的最高载客量是什么？"},
    # 库外知识 - 历史数据
    {"id": 15, "type": "Negative", "question": "中国第一条智能化高速铁路是哪一条？"},
    # 库外知识 - 国际铁路
    {"id": 16, "type": "Negative", "question": "中欧班列的主要路线有哪些？"},
    # 库外知识 - 统计数据
    {"id": 17, "type": "Negative", "question": "2023年全国铁路发送旅客总量是多少？"},
    # 库外知识 - 车型参数
    {"id": 18, "type": "Negative", "question": "CR400AF型动车组的定员人数是多少？"},
    # 库外知识 - 法律法规
    {"id": 19, "type": "Negative", "question": "《铁路法》中关于破坏铁路设施的处罚规定是什么？"},
    # 库外知识 - 信号系统 
    {"id": 20, "type": "Negative", "question": "CTCS-5级列控系统的主要组成部分有哪些？"}
]

TEST_DATASET = POSITIVE_SAMPLES + NEGATIVE_SAMPLES

# ================= 2. 配置与初始化 =================
API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-你的API_KEY")
EVALUATOR_MODEL = "qwen-flash" 
GENERATOR_MODEL = "qwen-max"


client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

SYSTEM_PROMPT = "你是一个铁路标准专家，请根据提供的参考资料准确回答问题。"

# ================= 3. 评测主逻辑 =================

def run_benchmark():
    results = []
    
    print(f"🚀 开始自动化评测，共 {len(TEST_DATASET)} 条数据...")
    print("-" * 50)
    
    for idx, item in enumerate(TEST_DATASET):
        qid = item['id']
        q_type = item['type']
        question = item['question']
        
        print(f"\n[{idx+1}/{len(TEST_DATASET)}] 正在测试 ({q_type}): {question}")
        
        # 1. 公共检索阶段 (Retrieval)
        milvus_context = get_context_for_llm(question, top_k=5)
        
        # 2. 裁判打分阶段 (Evaluator as Judge)
        eval_res = evaluate_retrieval(client, EVALUATOR_MODEL, question, milvus_context)
        score = eval_res.get("score", "ambiguous") 
        
        # 判定是否命中：正样本 Correct 算命中，负样本 Incorrect 算命中(拦截成功)
        is_retrieval_hit = "Yes" if score == "correct" else "No"
        print(f"   ---> 评估结果: {score.upper()} (Hit: {is_retrieval_hit})")
        
        # 3. 生成 Standard RAG 回答 (强制使用检索结果)
        # 即使检索结果为空或不相关，Standard RAG 也会尝试生成
        rag_answer = generate_answer(question, milvus_context, model_name="Standard RAG")
        
        # 4. 生成 CRAG 回答 (根据评估结果采取行动)
        final_crag_context = ""
        crag_action = ""
        
        if score == "correct":
            crag_action = "Knowledge Base"
            final_crag_context = milvus_context
        elif score == "incorrect":
            crag_action = "Web Search"
            web_ctx = web_search(question)
            final_crag_context = web_ctx if web_ctx else "（网络搜索未找到相关信息）"
        else:
            crag_action = "Hybrid (KB + Web)"
            web_ctx = web_search(question)
            final_crag_context = f"{milvus_context}\n\n=== 网络补充 ===\n{web_ctx}"
            
        crag_answer = generate_answer(question, final_crag_context, model_name="CRAG")
        
        print(f"   ---> CRAG 动作: {crag_action}")
        
        # 5. 记录结果
        results.append({
            "ID": qid,
            "Type": q_type,
            "Question": question,
            "Retrieval_Score": score,
            "CRAG_Action": crag_action,
            "Standard_RAG_Answer": rag_answer + "...", # Excel里只存前100字预览
            "CRAG_Answer": crag_answer + "..."
        })
        
        # 避免 API 速率限制
        time.sleep(1)

    # 6. 导出 Excel
    df = pd.DataFrame(results)
    output_file = "crag_benchmark_report.xlsx"
    df.to_excel(output_file, index=False)
    print(f"\n✅ 评测完成！详细报告已保存至 {output_file}")
    
    # 7. 打印统计面板
    calculate_metrics(df)

def generate_answer(question, context, model_name="RAG"):
    if not context:
        context = "（无参考资料）"
        
    try:
        completion = client.chat.completions.create(
            model=GENERATOR_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"参考资料:\n{context}\n\n问题:\n{question}"}
            ],
            temperature=0.3
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

def calculate_metrics(df):
    print("\n" + "="*40)
    print("📊 实验数据统计")
    print("="*40)
    
    # 1. 评估器准确性 (Evaluator Accuracy)
    # 正样本应该评为 Correct/Ambiguous，负样本应该评为 Incorrect
    pos_correct = len(df[(df['Type'] == 'Positive') & (df['Retrieval_Score'].isin(['correct', 'ambiguous']))])
    neg_correct = len(df[(df['Type'] == 'Negative') & (df['Retrieval_Score'] == 'incorrect')])
    total_acc = (pos_correct + neg_correct) / len(df)
    
    print(f"1. 评估器准确率 (Evaluator Accuracy): {total_acc:.2%}")
    print(f"   - 正样本识别率: {pos_correct}/10")
    print(f"   - 负样本拦截率: {neg_correct}/10")
    
    # 2. CRAG 触发 Web Search 的比例
    web_actions = len(df[df['CRAG_Action'].isin(['Web Search', 'Hybrid (KB + Web)'])])
    print(f"2. 外部搜索触发次数: {web_actions} 次")
    
    print("="*40)

if __name__ == "__main__":
    run_benchmark()