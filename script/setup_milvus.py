import os
import re
from pymilvus import MilvusClient, DataType
import dashscope
from http import HTTPStatus

# ================= 配置区 =================
# 1. 设置阿里云 DashScope API KEY
# 2. 向量维度 (text-embedding-v4 默认 1024 维)
EMBEDDING_DIM = 1024

# 3. 数据库文件 (Milvus Lite 会生成这个文件)
DB_NAME = "railway_rag.db"
COLLECTION_NAME = "railway_standard"

# 4. docs 目录路径
DOCS_DIR = "docs"

# ================= 核心函数 =================

def get_qwen_embedding(text_list):
    """
    调用通义千问 text-embedding-v4 生成向量
    """
    try:
        resp = dashscope.TextEmbedding.call(
            model="text-embedding-v4",
            input=text_list
        )
        if resp.status_code == HTTPStatus.OK:
            # 提取向量
            embeddings = [item['embedding'] for item in resp.output['embeddings']]
            return embeddings
        else:
            print(f"❌ Embedding Error: {resp}")
            return []
    except Exception as e:
        print(f"❌ API Call Error: {e}")
        return []

def parse_chunk_file(file_path):
    """
    解析之前生成的 chunks.txt 文件
    返回一个列表: [{'content':..., 'metadata':...}, ...]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    # 使用分隔符切分
    raw_chunks = raw_text.split("-" * 50)

    parsed_data = []

    for raw in raw_chunks:
        if not raw.strip():
            continue

        # 提取各个字段 (使用简单的正则或字符串处理)
        data = {}

        # 提取文件名
        filename_match = re.search(r"【来源文件】: (.*?)\n", raw)
        data['filename'] = filename_match.group(1).strip() if filename_match else "Unknown"

        # 提取面包屑
        bread_match = re.search(r"【章节层级】: (.*?)\n", raw)
        data['breadcrumbs'] = bread_match.group(1).strip() if bread_match else ""

        # 提取正文 (假设【正文内容】: 下面就是正文)
        content_match = re.search(r"【正文内容】:\n([\s\S]*)", raw) # [\s\S]* 匹配换行
        if content_match:
            content = content_match.group(1).strip()
            data['content'] = content

            # 组合一个用于显示的完整文本
            data['display_text'] = f"《{data['filename']}》\n章节：{data['breadcrumbs']}\n内容：{content}"

            parsed_data.append(data)

    return parsed_data

def get_all_chunk_files(docs_dir):
    """
    获取 docs 目录下所有 _chunks.txt 文件
    """
    chunk_files = []
    if not os.path.exists(docs_dir):
        print(f"❌ 目录不存在: {docs_dir}")
        return chunk_files

    for filename in os.listdir(docs_dir):
        if filename.endswith("_chunks.txt"):
            chunk_files.append(os.path.join(docs_dir, filename))

    return sorted(chunk_files)

# ================= 主流程 =================

def main():
    # 1. 初始化 Milvus Client (Lite模式)
    print(f"🚀 连接 Milvus: {DB_NAME}...")
    client = MilvusClient(uri=DB_NAME)

    # 2. 检查并创建集合 (Collection)
    if client.has_collection(collection_name=COLLECTION_NAME):
        client.drop_collection(collection_name=COLLECTION_NAME)
        print("   - 旧集合已删除")

    # 定义 Schema (结构)
    # 启用动态字段 (enable_dynamic_field=True) 可以方便存 metadata
    print("🛠️ 创建集合 Schema...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=EMBEDDING_DIM,
        metric_type="COSINE",  # 文本相似度通常用余弦距离
        auto_id=True,          # 自动生成 ID
        enable_dynamic_field=True # 关键：允许存额外的 JSON 字段 (filename, breadcrumbs)
    )
    print(f"✅ 集合 {COLLECTION_NAME} 创建成功")

    # 3. 获取所有 chunk 文件
    chunk_files = get_all_chunk_files(DOCS_DIR)
    if not chunk_files:
        print(f"❌ 在 {DOCS_DIR} 目录下未找到任何 _chunks.txt 文件")
        return

    print(f"📁 找到 {len(chunk_files)} 个 chunk 文件:")
    for f in chunk_files:
        print(f"   - {os.path.basename(f)}")

    # 4. 解析所有文件并合并数据
    all_chunks = []
    for chunk_file in chunk_files:
        print(f"\n📖 解析文件: {os.path.basename(chunk_file)}...")
        chunks = parse_chunk_file(chunk_file)
        print(f"   - 提取数据: {len(chunks)} 条")
        all_chunks.extend(chunks)

    print(f"\n✅ 总共待入库数据: {len(all_chunks)} 条")

    # 5. 批量生成向量并入库
    BATCH_SIZE = 10
    total_inserted = 0

    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i : i + BATCH_SIZE]

        # === 核心修改点 ===
        embedding_inputs = []
        for item in batch:
            # 1. 清洗文件名（可选）：去掉 .md, .txt 后缀，去掉 _chunks 等杂质
            clean_filename = item['filename'].replace(".md", "").replace("_chunks", "").replace(".txt", "")

            # 2. 拼接成【富语义文本】
            # 格式： 《标准名》 章节 > 子章节 : 正文
            combined_text = f"《{clean_filename}》 {item['breadcrumbs']} : {item['content']}"

            embedding_inputs.append(combined_text)

        # 3. 调用 API 生成向量 (使用 text-embedding-v4)
        vectors = get_qwen_embedding(embedding_inputs)

        if not vectors:
            print(f"⚠️  批次 {i//BATCH_SIZE + 1} 生成向量失败，跳过")
            continue

        # 4. 准备插入数据
        insert_data = []
        for j, vector in enumerate(vectors):
            insert_data.append({
                "vector": vector,                 # 这是一个融合了[文件名+章节+正文]的超级向量
                "text": batch[j]['content'],      # 存：只存正文 (给 LLM 看时，太长的文件名和路径可以放在别的字段展示)
                "filename": batch[j]['filename'], # 存：元数据 (用于展示来源)
                "breadcrumbs": batch[j]['breadcrumbs'], # 存：元数据 (用于展示章节)
                "full_display": batch[j]['display_text'] # 存：方便调试查看
            })

        # 5. 插入数据库
        client.insert(collection_name=COLLECTION_NAME, data=insert_data)
        total_inserted += len(insert_data)
        print(f"   - 批次 {i//BATCH_SIZE + 1}/{(len(all_chunks)-1)//BATCH_SIZE + 1} 入库完成: {len(insert_data)} 条")

    print(f"\n✅ 数据入库完成！总计: {total_inserted} 条")

    # 6. 刷新索引
    print("🔄 刷新索引...")
    client.flush(COLLECTION_NAME)

    # 7. 简单测试搜索
    print("\n🔍 测试搜索：'怎么计算纵向惯性力？'")
    test_query = "怎么计算纵向惯性力？"
    query_vector = get_qwen_embedding([test_query])[0]

    if query_vector:
        search_res = client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vector],
            limit=3,
            output_fields=["text", "breadcrumbs", "filename"] # 返回这些字段
        )

        for res in search_res[0]:
            print(f"\n[Score: {res['distance']:.4f}]")
            print(f"来源: {res['entity']['filename']}")
            print(f"章节: {res['entity']['breadcrumbs']}")
            print(f"内容: {res['entity']['text'][:100]}...")
    else:
        print("❌ 测试查询向量生成失败")

if __name__ == "__main__":
    main()
