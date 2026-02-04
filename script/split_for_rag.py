import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_single_file(file_path, max_length=512, output_extension=".txt"):
    """
    处理单个 Markdown 文件：
    1. 按标题层级切分，最深只到 Level 3 (###)。
    2. Level 4+ 的标题和内容都归并到 Level 3 中。
    3. 如果内容超过 max_length，进行二次切分。
    4. 加上文件名作为元数据。
    5. 保存为同名 txt 文件。
    6. 返回切分数量。
    """
    
    filename = os.path.basename(file_path)
    file_base_name = os.path.splitext(filename)[0]
    
    # 读取文件
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    lines = content.split('\n')
    
    # 获取文件第一行作为文件名后缀
    first_line = lines[0].strip() if lines else ""
    # 清理第一行中的非法文件名字符
    first_line_clean = re.sub(r'[<>:"/\\|?*]', '', first_line)
    # 限制长度，避免文件名过长
    first_line_clean = first_line_clean[:50]
    
    # 生成输出文件名：原文件名_第一行内容.txt
    if first_line_clean:
        output_filename = f"{file_base_name}_{first_line_clean}{output_extension}"
    else:
        output_filename = f"{file_base_name}_chunks{output_extension}"
    output_path = os.path.join(os.path.dirname(file_path), output_filename)
    
    # 状态变量
    chunks = []
    
    # 当前层级标题缓存 [H1, H2, H3]
    # 例如: ["1 范围", "1.1 子范围", "1.1.1 细节"]
    header_path = ["", "", ""] 
    
    current_buffer = [] # 暂存当前 Chunk 的文本内容
    
    # 正则匹配标题: # 开头
    header_pattern = re.compile(r'^(#+)\s+(.*)')
    
    # --- 辅助函数：保存当前缓冲区 ---
    def flush_buffer():
        if not current_buffer:
            return
            
        text_content = "\n".join(current_buffer).strip()
        if not text_content:
            return

        # 构建面包屑导航 (例如: 1 范围 > 1.1 测试)
        # 过滤掉空标题
        valid_headers = [h for h in header_path if h]
        breadcrumbs = " > ".join(valid_headers)
        
        # 组合完整文本对象
        full_chunk_text = text_content
        
        # 构建来源文件名：原文件名_第一行内容
        source_filename = f"{file_base_name}_{first_line_clean}" if first_line_clean else file_base_name
        
        # === 核心逻辑：长度检查与二次切分 ===
        if len(full_chunk_text) > max_length:
            # 如果这一段 H3 的内容太长，使用 LangChain 进行语义切分
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_length,
                chunk_overlap=100, # 稍微重叠一点，防止切断句子
                separators=["\n\n", "\n", "。", "；", "，", " ", ""]
            )
            sub_chunks = text_splitter.split_text(full_chunk_text)
            
            for i, sub_text in enumerate(sub_chunks):
                chunks.append({
                    "filename": source_filename,
                    "breadcrumbs": breadcrumbs,
                    "content": sub_text,
                    "part_index": i + 1 # 标记这是拆分后的第几段
                })
        else:
            # 长度正常，直接添加
            chunks.append({
                "filename": source_filename,
                "breadcrumbs": breadcrumbs,
                "content": full_chunk_text,
                "part_index": 0
            })

    # --- 主循环：遍历每一行（跳过第一行）---
    for line in lines[1:]:  # 跳过第一行
        match = header_pattern.match(line)
        
        if match:
            hashes, title = match.groups()
            level = len(hashes)
            title = title.strip()
            
            # === 核心逻辑：只在 Level 1, 2, 3 处截断 ===
            if level <= 3:
                # 遇到 H1/H2/H3，说明上一段结束了，先保存
                flush_buffer()
                
                # 更新标题路径
                # 如果是 H1，清空 H2, H3；如果是 H2，清空 H3
                header_path[level-1] = title
                for i in range(level, 3):
                    header_path[i] = ""
                
                # 清空缓冲区
                current_buffer = []
                
                # 可选：如果你想把标题也加进正文里，取消下面这行的注释
                # current_buffer.append(line) 
            else:
                # === Level 4, 5, 6... ===
                # 题目要求：一起打包放在3级里
                # 所以把 H4+ 的标题当做普通正文文本处理
                current_buffer.append(line)
        else:
            # 普通文本
            current_buffer.append(line)
    
    # 循环结束，保存最后一段
    flush_buffer()
    
    # --- 写入文件 ---
    # 格式化输出，方便人类阅读和 RAG 导入
    with open(output_path, 'w', encoding='utf-8') as out_f:
        count = 0
        for chunk in chunks:
            count += 1
            # 拼接格式：
            # 【文件名】: xxx
            # 【路径】: H1 > H2 > H3
            # 【内容】: ...
            
            # 这里按照你的要求：第一行就是文件名
            final_str = f"【来源文件】: {chunk['filename']}\n"
            final_str += f"【章节层级】: {chunk['breadcrumbs']}\n"
            if chunk['part_index'] > 0:
                 final_str += f"【切分片段】: 第 {chunk['part_index']} 部分\n"
            final_str += f"【正文内容】:\n{chunk['content']}\n"
            final_str += "-" * 50 + "\n" # 分隔符
            
            out_f.write(final_str)
            
    print(f"✅ 处理完成: {filename}")
    print(f"   - 生成文件: {output_path}")
    print(f"   - 切分数量: {count} 条")
    
    return count

def process_directory(directory_path, max_length=600, output_extension="_chunks.txt"):
    """
    处理指定目录下的所有 Markdown 文件：
    1. 遍历目录下所有 .md 文件
    2. 对每个文件进行切分处理
    3. 保存到同路径下
    """
    # 检查目录是否存在
    if not os.path.exists(directory_path):
        print(f"❌ 目录不存在: {directory_path}")
        return
    
    # 查找所有 .md 文件
    md_files = []
    for filename in os.listdir(directory_path):
        if filename.endswith('.md'):
            md_files.append(os.path.join(directory_path, filename))
    
    if not md_files:
        print(f"❌ 在 {directory_path} 目录下未找到 .md 文件")
        return
    
    print(f"📂 找到 {len(md_files)} 个 Markdown 文件，开始处理...\n")
    
    # 处理每个文件
    success_count = 0
    total_chunks = 0
    for file_path in md_files:
        try:
            chunk_count = process_single_file(file_path, max_length=max_length, output_extension=output_extension)
            success_count += 1
            total_chunks += chunk_count
        except Exception as e:
            print(f"❌ 处理文件 {file_path} 时出错: {e}")
    
    print(f"\n✅ 处理完成！")
    print(f"   - 成功处理文件: {success_count}/{len(md_files)} 个")
    print(f"   - 总切分数量: {total_chunks} 条")

# ================= 使用示例 =================

if __name__ == "__main__":
    # 处理 docs 目录下的所有 Markdown 文件
    docs_dir = "docs"
    
    # max_length 可以根据你的 Embedding 模型调整
    process_directory(docs_dir, max_length=1500)