from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForMaskedLM
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "bert-base-uncased"

print("=" * 60)
print("BERT 预训练模型验证")
print("=" * 60)

# 检查运行环境
print("PyTorch 版本:", torch.__version__)
print("CUDA 可用:", torch.cuda.is_available())
print("XPU 可用:", torch.xpu.is_available()
      if hasattr(torch, "xpu") else False)

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# 加载情感二分类模型
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    num_labels=2,
    local_files_only=True
)

model.eval()

print("\n模型结构参数：")
print("模型类型:", model.config.model_type)
print("编码器层数:", model.config.num_hidden_layers)
print("隐藏层维度:", model.config.hidden_size)
print("注意力头数:", model.config.num_attention_heads)
print("词表大小:", model.config.vocab_size)
print("最大位置长度:", model.config.max_position_embeddings)
print("分类数量:", model.config.num_labels)
print("模型参数量:", f"{sum(p.numel() for p in model.parameters()):,}")

# 测试文本
texts = [
    "This book is absolutely wonderful.",
    "The movie is boring and disappointing."
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print("\n分词测试：")

for text in texts:
    print("原始文本:", text)
    print("Token:", tokenizer.tokenize(text))

# 分类模型前向传播
with torch.no_grad():
    outputs = model(**inputs)

print("\n分类模型前向传播测试：")
print("输入张量形状:", inputs["input_ids"].shape)
print("输出张量形状:", outputs.logits.shape)
print("分类模型验证通过")

del model

# 验证领域继续预训练所需的 MLM 模型
mlm_model = AutoModelForMaskedLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

mlm_model.eval()

masked_inputs = tokenizer(
    "This movie is [MASK].",
    return_tensors="pt"
)

with torch.no_grad():
    mlm_outputs = mlm_model(**masked_inputs)

print("\n掩码语言模型验证：")
print("MLM 输出形状:", mlm_outputs.logits.shape)
print("MLM 模型验证通过")

print("\n全部模型验证完成！")