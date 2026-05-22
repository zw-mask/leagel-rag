"""重建索引 - 使用 transformers 官方 BGE 用法"""
import os
import json
from pathlib import Path

os.environ['HF_HOME'] = 'D:/models/huggingface'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import chromadb
from chromadb.config import Settings
import torch
from transformers import AutoTokenizer, AutoModel

PROJECT_ROOT = Path(__file__).parent.parent.parent

print("=" * 60)
print("重建索引 - 使用 transformers 官方 BGE 用法")
print("=" * 60)

# 1. 读取 chunks
print("\n1. 读取分块数据...")
chunks_path = PROJECT_ROOT / "data" / "processed" / "criminal_law_chunks.json"
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f"   ✓ 共 {len(chunks)} 个 chunks")

# 2. 加载嵌入模型（官方 BGE 用法）
print("\n2. 加载嵌入模型...")
model_name = "BAAI/bge-small-zh-v1.5"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# 如果有 GPU
if torch.cuda.is_available():
    model = model.cuda()
    print("   模型加载到 GPU")
else:
    print("   模型加载到 CPU")

# 3. 定义正确的 BGE 编码函数
def encode_bge(texts, normalize=True, max_length=512):
    """
    BGE 模型的正确编码方式：
    1. 添加 instruction 前缀
    2. 使用 mean pooling（不是 CLS）
    3. 归一化
    """
    if isinstance(texts, str):
        texts = [texts]

    # 添加 BGE 查询前缀
    texts = [f"为这个句子生成表示以用于检索相关文章: {t}" for t in texts]

    # Tokenize
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt")

    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # Mean Pooling（BGE 官方使用 mean pooling）
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    if normalize:
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.cpu().numpy()

print("   ✓ 模型加载完成")

# 4. 生成向量
print("\n4. 生成向量...")
texts = [chunk['text'] for chunk in chunks]

embeddings = []
batch_size = 50
for i in range(0, len(texts), batch_size):
    batch_texts = texts[i:i+batch_size]
    batch_embeddings = encode_bge(batch_texts, normalize=True)
    embeddings.extend(batch_embeddings)
    print(f"   进度: {min(i+batch_size, len(texts))}/{len(texts)}")

print(f"   ✓ 完成 {len(embeddings)} 个向量，维度: {len(embeddings[0])}")

# 5. 创建 ChromaDB 集合
print("\n5. 创建 ChromaDB 集合...")
persist_dir = PROJECT_ROOT / "data" / "chroma_db"
persist_dir.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(
    path=str(persist_dir),
    settings=Settings(anonymized_telemetry=False)
)

try:
    client.delete_collection("criminal_law_v1")
    print("   已删除旧集合")
except:
    pass

collection = client.create_collection(
    name="criminal_law_v1",
    metadata={"hnsw:space": "cosine"}
)

# 6. 插入数据
print("\n6. 插入数据...")
ids = []
metadatas = []

for i, chunk in enumerate(chunks):
    doc_id = f"{chunk['metadata']['article_key']}_{chunk['metadata']['chunk_index']}"
    ids.append(doc_id)
    metadatas.append(chunk['metadata'])

for i in range(0, len(ids), batch_size):
    batch_ids = ids[i:i+batch_size]
    batch_texts = texts[i:i+batch_size]
    batch_metadatas = metadatas[i:i+batch_size]
    batch_embeddings = embeddings[i:i+batch_size]

    collection.add(
        ids=batch_ids,
        documents=batch_texts,
        embeddings=batch_embeddings,
        metadatas=batch_metadatas
    )
    print(f"   进度: {min(i+batch_size, len(ids))}/{len(ids)}")

print(f"\n✅ 索引重建完成！")
print(f"   集合: criminal_law_v1")
print(f"   条目数: {collection.count()}")