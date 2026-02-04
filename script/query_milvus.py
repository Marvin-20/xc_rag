"""
Milvus 向量数据库查询模块
提供文档检索功能，供主程序调用
"""

import dashscope
from http import HTTPStatus
from pymilvus import MilvusClient

# ================= 配置区 =================

# 向量维度 (text-embedding-v4 默认 1024 维)
EMBEDDING_DIM = 1024

# 数据库配置
DB_NAME = "railway_rag.db"
COLLECTION_NAME = "railway_standard"


# ================= 核心函数 =================

def get_embedding(text):
    """
    调用通义千问 text-embedding-v4 生成单条文本的向量

    Args:
        text (str): 待编码的文本

    Returns:
        list: 向量列表，失败返回 None
    """
    try:
        resp = dashscope.TextEmbedding.call(
            model="text-embedding-v4",
            input=text
        )
        if resp.status_code == HTTPStatus.OK:
            return resp.output['embeddings'][0]['embedding']
        else:
            print(f"❌ Embedding Error: {resp}")
            return None
    except Exception as e:
        print(f"❌ API Call Error: {e}")
        return None


def search(query_text, top_k=3, output_fields=None):
    """
    搜索相关文档片段

    Args:
        query_text (str): 查询文本
        top_k (int): 返回最相关的 K 条结果，默认 3
        output_fields (list): 需要返回的字段，默认 ["text", "breadcrumbs", "filename"]

    Returns:
        list: 搜索结果列表，每个元素包含 distance 和 entity
    """
    if output_fields is None:
        output_fields = ["text", "breadcrumbs", "filename"]

    # 生成查询向量
    query_vector = get_embedding(query_text)
    if query_vector is None:
        return []

    # 连接数据库并搜索
    client = MilvusClient(uri=DB_NAME)
    search_res = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        limit=top_k,
        output_fields=output_fields
    )

    return search_res[0]


def search_with_filters(query_text, filename_filter=None, breadcrumbs_filter=None, top_k=3):
    """
    带过滤条件的搜索

    Args:
        query_text (str): 查询文本
        filename_filter (str): 文件名过滤条件（模糊匹配）
        breadcrumbs_filter (str): 章节路径过滤条件（模糊匹配）
        top_k (int): 返回最相关的 K 条结果

    Returns:
        list: 搜索结果列表
    """
    # 生成查询向量
    query_vector = get_embedding(query_text)
    if query_vector is None:
        return []

    # 构建过滤表达式
    filter_expr = None
    conditions = []

    if filename_filter:
        conditions.append(f'filename like "%{filename_filter}%"')
    if breadcrumbs_filter:
        conditions.append(f'breadcrumbs like "%{breadcrumbs_filter}%"')

    if conditions:
        filter_expr = " and ".join(conditions)

    # 连接数据库并搜索
    client = MilvusClient(uri=DB_NAME)
    search_res = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        limit=top_k,
        output_fields=["text", "breadcrumbs", "filename", "full_display"],
        filter=filter_expr
    )

    return search_res[0]


def format_search_result(result):
    """
    格式化搜索结果为易读的文本

    Args:
        result: search 或 search_with_filters 返回的单条结果

    Returns:
        str: 格式化后的文本
    """
    distance = result.get('distance', 0)
    entity = result.get('entity', {})

    output = f"相似度: {distance:.4f}\n"
    output += f"来源文件: {entity.get('filename', 'Unknown')}\n"
    output += f"章节路径: {entity.get('breadcrumbs', '')}\n"
    output += f"内容: {entity.get('text', '')}\n"

    return output


def get_context_for_llm(query_text, top_k=3, max_chars=2000):
    """
    获取用于 LLM 的上下文文本

    Args:
        query_text (str): 查询文本
        top_k (int): 返回最相关的 K 条结果
        max_chars (int): 最大字符数限制

    Returns:
        str: 拼接后的上下文文本
    """
    results = search(query_text, top_k=top_k)

    context_parts = []
    total_chars = 0

    for result in results:
        entity = result.get('entity', {})
        text = entity.get('text', '')
        filename = entity.get('filename', 'Unknown')
        breadcrumbs = entity.get('breadcrumbs', '')

        # 格式化单条结果
        formatted = f"【{filename} - {breadcrumbs}】\n{text}\n"
        context_parts.append(formatted)
        total_chars += len(formatted)

        # 超出限制则停止
        if total_chars >= max_chars:
            break

    return "\n".join(context_parts)


# ================= 测试代码 =================

if __name__ == "__main__":
    # 测试基本搜索
    print("=== 测试基本搜索 ===")
    query = "怎么计算纵向惯性力？"
    results = search(query, top_k=3)

    for i, result in enumerate(results, 1):
        print(f"\n--- 结果 {i} ---")
        print(format_search_result(result))

    # 测试带过滤条件的搜索
    print("\n\n=== 测试带过滤条件的搜索 ===")
    query = "信号机"
    results = search_with_filters(query, filename_filter="TBT1917", top_k=2)

    for i, result in enumerate(results, 1):
        print(f"\n--- 结果 {i} ---")
        print(format_search_result(result))

    # 测试获取 LLM 上下文
    print("\n\n=== 测试获取 LLM 上下文 ===")
    context = get_context_for_llm("货物装载加固", top_k=2, max_chars=500)
    print(context)
