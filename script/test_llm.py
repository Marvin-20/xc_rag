import os
from vllm import LLM
from PIL import Image
from mineru_vl_utils import MinerUClient
from mineru_vl_utils import MinerULogitsProcessor
from modelscope import snapshot_download

# 设置 ModelScope 缓存目录
os.environ["MODELSCOPE_CACHE"] = "./models"

# 从魔搭下载模型
model_path = snapshot_download(
    "OpenDataLab/MinerU2.5-2509-1.2B",  # 魔搭上的模型ID
    cache_dir="./models"  # 可选：指定下载目录
)

# 使用本地路径初始化 vLLM
llm = LLM(
    model=model_path,  # 使用下载后的本地路径
    logits_processors=[MinerULogitsProcessor],
    gpu_memory_utilization=0.85,  # 降低 GPU 内存使用率，避免内存不足
    enforce_eager=True,  # 禁用编译，加快启动速度（WSL下编译很慢）
)

client = MinerUClient(
    backend="vllm-engine",
    vllm_llm=llm
)

image = Image.open("docs/111.png")
extracted_blocks = client.two_step_extract(image)
print(extracted_blocks)
