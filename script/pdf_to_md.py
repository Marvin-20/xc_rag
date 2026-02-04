import os
import glob
import json
from vllm import LLM
from PIL import Image
from mineru_vl_utils import MinerUClient
from mineru_vl_utils import MinerULogitsProcessor
from modelscope import snapshot_download
import fitz  # PyMuPDF


def extract_blocks_to_markdown(extracted_blocks):
    """
    将提取的 blocks 转换为 Markdown 格式
    只处理大模型返回的 type='title' 且以数字编号开头的内容
    其他所有内容都当做正文处理
    保留数字序号
    单独一行的序号（如 3.1）也是标题
    以"附录"开头的内容也是标题
    """
    md_content = ""
    
    for block in extracted_blocks:
        block_type = block.get('type', '')
        content = block.get('content', '')
        
        if content is None:
            continue
            
        # 跳过 page_number 和 header 类型
        if block_type in ['page_number', 'header']:
            continue
            
        # 检测是否为标题
        is_title = False
        title_level = None
        title_text = ""
        
        # 1. type='title' 且以数字编号开头的内容
        if block_type == 'title' or "text":
            import re
            # 修改正则表达式，避免匹配日期格式（如 2023-09-01）
            # 要求数字后面只能是点号和空格，不能是连字符
            title_pattern = r'^(\d+(?:\.\d+)*)(?:\s*(.+))?$'
            match = re.match(title_pattern, content.strip())
            
            if match:
                numbering = match.group(1)
                title_text = match.group(2) if match.group(2) else ""
                
                # 额外检查：避免匹配日期
                should_skip = False
                
                # 检查是否包含时间/印刷相关词汇
                time_keywords = ['年', '月',"发布","实施",")"]
                for keyword in time_keywords:
                    if keyword in content.strip():
                        should_skip = True
                        break
                
                if not should_skip:
                    is_title = True
                    
                    # 根据编号的层级确定 Markdown 标题级别
                    # 单个数字（如 1, 2, 7）→ 一级标题
                    # 带一个点号（如 1.1, 7.1）→ 二级标题
                    # 带两个点号（如 1.1.1, 7.2.1）→ 三级标题
                    title_level = numbering.count('.') + 1
                    # 限制最大标题级别为 6
                    title_level = min(title_level, 6)
        

        
        # 3. 以"附录"开头的内容
        if not is_title and content.strip().startswith('附录'):
            is_title = True
            title_level = 1
            title_text = content.strip()
        
        if is_title:
            if title_text:
                # 对于 type='title' 的情况，保留编号
                if block_type == 'title':
                    numbering = ""
                    import re
                    title_pattern = r'^(\d+(?:\.\d+)*)(?:\s*(.+))?$'
                    match = re.match(title_pattern, content.strip())
                    if match:
                        numbering = match.group(1)
                    md_content += f"{'#' * title_level} {numbering} {title_text}\n\n"
                else:
                    # 对于单独一行的序号，直接输出
                    md_content += f"{'#' * title_level} {content.strip()}\n\n"
            else:
                md_content += f"{'#' * title_level} {content.strip()}\n\n"
        else:
            # 其他所有类型都当做正文处理
            md_content += f"{content}\n\n"
    
    return md_content


def init_model():
    """
    初始化模型，返回 MinerUClient
    只需初始化一次，可在多个 PDF 文件之间复用
    """
    # 设置 ModelScope 缓存目录
    os.environ["MODELSCOPE_CACHE"] = "./models"
    
    # 从魔搭下载模型（使用更大的模型以提高识别准确率）
    model_path = snapshot_download(
        "OpenDataLab/MinerU2.5-2509-1.2B",
        cache_dir="./models"
    )
    
    # 使用本地路径初始化 vLLM
    llm = LLM(
        model=model_path,
        logits_processors=[MinerULogitsProcessor],
        gpu_memory_utilization=0.85,
        enforce_eager=True
    )
    
    client = MinerUClient(
        backend="vllm-engine",
        vllm_llm=llm
    )
    
    return client


def pdf_to_markdown(pdf_path, client, output_md_path=None):
    """
    将 PDF 文件转换为 Markdown 格式
    
    Args:
        pdf_path: PDF 文件路径
        client: 已初始化的 MinerUClient
        output_md_path: 输出的 Markdown 文件路径，默认为 pdf_path + '.md'
    """
    # 设置输出路径
    if output_md_path is None:
        output_md_path = os.path.splitext(pdf_path)[0] + '.md'
    
    # 将 PDF 转换为图片
    print(f"正在将 PDF {pdf_path} 转换为图片...")
    pdf_doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(pdf_doc)):
        page = pdf_doc.load_page(page_num)
        # 将页面转换为图片，使用 300 DPI 提高识别准确率
        pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    pdf_doc.close()
    print(f"共 {len(images)} 页")
    
    # 处理每一页
    all_md_content = ""
    
    for page_num, image in enumerate(images, 1):
        print(f"正在处理第 {page_num}/{len(images)} 页...")
        
        # 提取内容
        extracted_blocks = client.two_step_extract(image)
        
        # 判断是否跳过：前5页且包含"前言"
        if page_num <= 5:
            page_text = ""
            for block in extracted_blocks:
                content = block.get('content', '')
                if content:
                    page_text += content
            if "前言" in page_text:
                print(f"跳过第 {page_num} 页（包含'前言'）")
                continue
        
        # 转换为 Markdown
        md_content = extract_blocks_to_markdown(extracted_blocks)
        
        # 添加页码分隔
        # all_md_content += f"\n\n---page {page_num}---\n\n"
        all_md_content += md_content
        
        print(f"第 {page_num} 页处理完成")
    
    # 保存 Markdown 文件
    print(f"正在保存到 {output_md_path}...")
    with open(output_md_path, 'w', encoding='utf-8') as f:
        f.write(all_md_content)
    
    print(f"转换完成！结果已保存到 {output_md_path}")
    
    return output_md_path


if __name__ == "__main__":
    # 获取 docs 目录下所有 PDF 文件
    pdf_files = glob.glob("docs/*.pdf")
    
    if not pdf_files:
        print("未找到任何 PDF 文件")
    else:
        print(f"找到 {len(pdf_files)} 个 PDF 文件")
        
        # 只初始化一次模型，避免重复占用 GPU 内存
        print("\n正在初始化模型...")
        client = init_model()
        print("模型初始化完成！")
        
        for i, pdf_path in enumerate(pdf_files, 1):
            print(f"\n{'='*50}")
            print(f"正在处理第 {i}/{len(pdf_files)} 个文件: {pdf_path}")
            print(f"{'='*50}")
            try:
                pdf_to_markdown(pdf_path, client)
            except Exception as e:
                print(f"处理 {pdf_path} 时出错: {e}")
        
        print(f"\n{'='*50}")
        print("所有文件处理完成！")
        print(f"{'='*50}")
