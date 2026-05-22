"""调试脚本 - 使用原生 transformers 加载模型"""
import sys
import os

# 设置离线模式和环境变量
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HOME'] = 'D:/models/huggingface'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

sys.path.insert(0, 'D:/project/leagel-RAG/src')

import chromadb
from chromadb.config import Settings
import torch
from transformers import AutoTokenizer, AutoModel

print("=" * 60)
print("调试模式 - 检查 ChromaDB 和检索（使用原生 transformers）")
print("=" * 60)

# 1. 连接 ChromaDB
print("\n1. 连接 ChromaDB...")
client = chromadb.PersistentClient(
    path="D:/project/leagel-RAG/data/chroma_db",
    settings=Settings(anonymized_telemetry=False)
)

collection = client.get_collection("criminal_law_v1")
count = collection.count()
print(f"   ✓ 集合中有 {count} 条数据")

# 2. 查看一些样本数据
print("\n2. 查看样本数据...")
sample = collection.get(limit=2)
for i, (doc_id, doc, meta) in enumerate(zip(sample['ids'], sample['documents'], sample['metadatas'])):
    print(f"   [{i+1}] ID: {doc_id}")
    print(f"       文本: {doc[:80]}...")
    print(f"       条款编号: {meta.get('article_key', '未知')}")
    print()

# 3. 加载嵌入模型（使用原生 transformers）
print("\n3. 加载嵌入模型（原生 transformers）...")
model_name = "BAAI/bge-small-zh-v1.5"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True)
    print("   ✓ 从本地缓存加载成功")
except Exception as e:
    print(f"   ⚠️ 本地加载失败: {e}")
    print("   尝试从镜像站下载...")
    os.environ['TRANSFORMERS_OFFLINE'] = '0'
    os.environ['HF_HUB_OFFLINE'] = '0'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    print("   ✓ 下载并加载完成")

model.eval()
print("   ✓ 模型加载完成")

# 4. 定义获取向量的函数
def get_embedding(text: str):
    """获取文本向量"""
    # BGE 模型需要前缀
    text_with_prefix = f"为这个句子生成表示以用于检索相关文章: {text}"

    inputs = tokenizer(text_with_prefix, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model(**inputs)
        # 使用 CLS token 的向量
        embedding = outputs.last_hidden_state[:, 0, :].numpy()[0]
        # L2 归一化
        embedding = embedding / (embedding ** 2).sum() ** 0.5

    return embedding.tolist()

# 5. 测试检索
print("\n4. 测试检索功能...")
test_queries = [
    "盗窃",
    "正当防卫",
    "死刑"
]

for query in test_queries:
    print(f"\n   --- 查询: '{query}' ---")

    # 生成查询向量
    print("   正在生成向量...")
    query_embedding = get_embedding(query)
    print(f"   向量维度: {len(query_embedding)}")

    # 检索
    print("   正在检索...")
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    # 打印结果
    if results['ids'] and results['ids'][0]:
        print(f"   ✓ 找到 {len(results['ids'][0])} 条结果:")
        for i, (doc_id, distance, doc, meta) in enumerate(zip(
            results['ids'][0],
            results['distances'][0],
            results['documents'][0],
            results['metadatas'][0]
        )):
            similarity = 1 - distance
            print(f"      [{i+1}] 条款 {meta.get('article_key', '?')}条 (相似度: {similarity:.4f})")
            print(f"          章节: {meta.get('chapter_title', '未知')}")
            print(f"          内容: {doc[:80]}...")
    else:
        print(f"   ✗ 没有找到结果")

print("\n" + "=" * 60)
print("调试完成")