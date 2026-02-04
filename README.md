# 🚄 铁路标准文档问答系统 (RAG)

基于检索增强生成（RAG）技术的铁路标准文档智能问答系统，支持 Corrective RAG（CRAG）模式，可自动评估检索质量并进行网络搜索补救。

## ✨ 功能特性

- **向量检索**：使用 Milvus 向量数据库存储和检索文档
- **智能问答**：基于通义千问大语言模型生成准确回答
- **CRAG 模式**：自动评估检索质量，支持网络搜索补救
- **批量导入**：自动处理 docs 目录下所有文档并导入向量库
- **重试机制**：网络搜索失败时自动重试

## 🛠️ 技术栈

| 组件 | 技术/模型 | 说明 |
|------|-----------|------|
| PDF 转 Markdown | MinerU2.5-2509-1.2B | 使用 vLLM 本地部署 |
| 向量编码 | text-embedding-v4 | 通义千问嵌入模型 |
| 生成模型 | qwen-max | 通义千问大模型 |
| 评估模型 | qwen-flash | 轻量级评估模型 |
| 向量数据库 | Milvus Lite | 本地向量存储 |
| 网络搜索 | DuckDuckGo | 搜索补救机制 |

## 项目结构

```
xc_rag/
├── main.py                  # RAG 主程序入口
├── run_benchmark.py         # 基准测试脚本
├── script/
│   ├── setup_milvus.py      # 向量数据库初始化和文档导入
│   ├── query_milvus.py      # 向量检索接口
│   ├── crag_tools.py        # CRAG 评估和网络搜索工具
│   ├── pdf_to_md.py         # PDF 转 Markdown
│   ├── split_for_rag.py      # 文档切分
│   └── test_llm.py          # LLM 测试脚本
├── docs/                    # 铁路标准文档目录
│   ├── TBT1917-2023FDIS+_铁路信号机 灯泡_chunks.txt
│   ├── TBT2629-2023FDIS+_铁路有砟轨道混凝土弹性轨枕_chunks.txt
│   └── ...
├── railway_rag.db           # Milvus 向量数据库
└── README.md
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.12
- DashScope API Key（[获取地址](https://dashscope.console.aliyun.com/)）

### 2. 安装依赖

```bash
# 安装基础依赖
pip install pymilvus[milvus_lite] openai dashscope ddgs

# 或使用 requirements.txt（如果存在）
pip install -r requirements.txt
```

### 3. 配置 API Key

```bash
# 方式一：设置环境变量
export DASHSCOPE_API_KEY="your-api-key-here"

# 方式二：直接修改脚本中的配置
# 在 main.py、script/setup_milvus.py、script/query_milvus.py 中修改
```

### 4. 初始化向量数据库

```bash
# 导入 docs 目录下所有文档到向量数据库
python script/setup_milvus.py
```

### 5. 运行问答系统

```bash
# 交互模式
python main.py

# 命令行模式
python main.py "怎么计算纵向惯性力？"
```

## 📖 使用说明

### 交互模式命令

| 命令 | 功能 |
|------|------|
| 输入问题 | 进行问答 |
| `q` / `quit` / `exit` | 退出程序 |
| `mode` | 切换 CRAG/Standard 模式 |

### CRAG 模式说明

CRAG（Corrective RAG）包含三个评估等级：

- **Correct（正确）**：检索结果准确，直接使用
- **Incorrect（错误）**：检索结果无关，执行网络搜索补救
- **Ambiguous（模糊）**：检索结果部分相关，结合知识库和网络搜索

### API 调用示例

```python
from script.query_milvus import search, get_context_for_llm

# 基本搜索
results = search("怎么计算纵向惯性力？", top_k=3)

# 获取 LLM 上下文
context = get_context_for_llm("货物装载加固", top_k=5)
```

## 🔧 配置参数

### 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EVALUATOR_MODEL` | `qwen-flash` | 评估模型（轻量级） |
| `GENERATOR_MODEL` | `qwen-max` | 生成模型（高质量） |
| `EMBEDDING_MODEL` | `text-embedding-v4` | 向量编码模型 |
| `TOP_K` | 5 | 检索文档数量 |
| `MAX_CONTEXT_CHARS` | 3000 | 上下文最大字符数 |

### MinerU PDF 转换

PDF 转 Markdown 使用本地部署的 MinerU2.5-2509-1.2B 模型（通过 vLLM）：

```bash
# 启动 MinerU 服务
vllm serve MinerU2.5-2509-1.2B --port 8000

# 转换 PDF
python script/pdf_to_md.py input.pdf output.md
```



## 🧪 测试

### 运行基准测试

```bash
python run_benchmark.py
```

### 测试 LLM 连接

```bash
python script/test_llm.py
```

