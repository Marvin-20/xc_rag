import os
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
    支持多级标题识别（如 1, 1.1, 1.1.1）
    """
    md_content = ""
    
    for block in extracted_blocks:
        block_type = block.get('type', '')
        content = block.get('content', '')
        
        if block_type == 'title':
            # 检测多级标题编号（如 1, 1.1, 1.1.1）
            import re
            title_pattern = r'^(\d+(?:\.\d+)*)\s*(.+)$'
            match = re.match(title_pattern, content.strip())
            
            if match:
                numbering = match.group(1)
                title_text = match.group(2)
                # 根据编号的层级确定 Markdown 标题级别
                level = numbering.count('.') + 1
                # 限制最大标题级别为 6
                level = min(level, 6)
                md_content += f"{'#' * level} {title_text}\n\n"
            else:
                # 没有编号的标题默认为二级标题
                md_content += f"## {content}\n\n"
        elif block_type == 'text':
            md_content += f"{content}\n\n"
        elif block_type == 'image':
            md_content += f"![图片]\n\n"
        elif block_type == 'table':
            md_content += f"```\n{content}\n```\n\n"
        else:
            md_content += f"{content}\n\n"
    
    return md_content


def pdf_to_markdown(pdf_path, output_md_path=None):
    """
    将 PDF 文件转换为 Markdown 格式
    
    Args:
        pdf_path: PDF 文件路径
        output_md_path: 输出的 Markdown 文件路径，默认为 pdf_path + '.md'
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
        
        # 转换为 Markdown
        md_content = extract_blocks_to_markdown(extracted_blocks)
        
        # 添加页码分隔
        all_md_content += f"\n\n---\n\n## 第 {page_num} 页\n\n"
        all_md_content += md_content
        
        print(f"第 {page_num} 页处理完成")
    
    # 保存 Markdown 文件
    print(f"正在保存到 {output_md_path}...")
    with open(output_md_path, 'w', encoding='utf-8') as f:
        f.write(all_md_content)
    
    print(f"转换完成！结果已保存到 {output_md_path}")
    
    return output_md_path


if __name__ == "__main__":
    pdf_path = "docs/TBT1917-2023FDIS+.pdf"
    pdf_to_markdown(pdf_path)
