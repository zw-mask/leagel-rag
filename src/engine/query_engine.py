"""查询引擎：基于 ChromaDB + Ollama 的法律问答"""

import os
# 强制离线模式（必须在导入 transformers 之前设置）
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HOME'] = 'D:/models/huggingface'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import requests
import torch


class LegalQueryEngine:
    """法律文档查询引擎"""

    def __init__(
        self,
        chroma_db_path: str = None,
        collection_name: str = "criminal_law_v1",
        ollama_model: str = "qwen2:1.5b",
        ollama_host: str = "http://localhost:11434",
        top_k: int = 5,
        similarity_threshold: float = 0.4
    ):
        """
        初始化查询引擎

        Args:
            chroma_db_path: ChromaDB 持久化目录路径
            collection_name: 集合名称
            ollama_model: Ollama 模型名称
            ollama_host: Ollama 服务地址
            top_k: 检索返回的条款数量
            similarity_threshold: 相似度阈值（低于此值的结果会被过滤）
        """
        # 设置 ChromaDB 路径
        if chroma_db_path is None:
            project_root = Path(__file__).parent.parent.parent
            chroma_db_path = project_root / "data" / "chroma_db"

        self.chroma_db_path = str(chroma_db_path)
        self.collection_name = collection_name
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        # 连接 ChromaDB
        print(f"连接 ChromaDB: {self.chroma_db_path}")
        self.client = chromadb.PersistentClient(
            path=self.chroma_db_path,
            settings=Settings(anonymized_telemetry=False)
        )

        # 获取集合
        try:
            self.collection = self.client.get_collection(collection_name)
            print(f"已加载集合: {collection_name}, 包含 {self.collection.count()} 条记录")
        except Exception as e:
            raise ValueError(f"无法找到集合 {collection_name}: {e}")

        # 检查 Ollama 服务
        self._check_ollama()

        # 延迟加载嵌入模型
        self._embed_tokenizer = None
        self._embed_model = None

    def _check_ollama(self):
        """检查 Ollama 服务是否可用"""
        try:
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                if self.ollama_model not in model_names:
                    print(f"⚠️ 警告: 模型 {self.ollama_model} 未安装")
                    print(f"   请运行: ollama pull {self.ollama_model}")
                else:
                    print(f"Ollama 服务正常，模型 {self.ollama_model} 已就绪")
            else:
                print(f"⚠️ 警告: Ollama 服务响应异常")
        except Exception as e:
            print(f"⚠️ 警告: 无法连接 Ollama 服务: {e}")
            print(f"   请确保 Ollama 已启动: ollama serve")

    def _get_embedding(self, text: str) -> List[float]:
        """获取文本的向量表示（使用 transformers 原生加载）"""
        if self._embed_model is None:
            from transformers import AutoTokenizer, AutoModel

            print("正在加载嵌入模型...")

            model_name = "BAAI/bge-small-zh-v1.5"

            try:
                # 尝试使用本地缓存
                self._embed_tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    local_files_only=True
                )
                self._embed_model = AutoModel.from_pretrained(
                    model_name,
                    local_files_only=True
                )
            except Exception as e:
                print(f"本地模型加载失败: {e}")
                print("尝试从镜像站下载...")
                # 临时允许联网下载
                os.environ['TRANSFORMERS_OFFLINE'] = '0'
                os.environ['HF_HUB_OFFLINE'] = '0'

                self._embed_tokenizer = AutoTokenizer.from_pretrained(
                    model_name
                )
                self._embed_model = AutoModel.from_pretrained(
                    model_name
                )

                # 恢复离线模式
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                os.environ['HF_HUB_OFFLINE'] = '1'

            self._embed_model.eval()

            # 如果有 GPU，移到 GPU
            if torch.cuda.is_available():
                self._embed_model = self._embed_model.cuda()
                print("嵌入模型已加载到 GPU")
            else:
                print("嵌入模型已加载到 CPU")

        # 添加 BGE 查询前缀（重要：提升检索效果）
        query_with_prefix = f"为这个句子生成表示以用于检索相关文章: {text}"

        # 编码
        inputs = self._embed_tokenizer(
            query_with_prefix,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        # 移到 GPU（如果有）
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._embed_model(**inputs)
            # 使用 CLS token 的向量（BGE 模型推荐）
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]

            # L2 归一化
            embedding = embedding / (embedding ** 2).sum() ** 0.5

        return embedding.tolist()

    def retrieve(self, query: str) -> List[Dict]:
        """检索相关法条"""
        # 获取查询向量
        query_embedding = self._get_embedding(query)

        # 检索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.top_k
        )

        # 格式化结果
        retrieved = []
        if results['ids'] and results['ids'][0]:
            for i, (doc_id, metadata, distance, document) in enumerate(zip(
                results['ids'][0],
                results['metadatas'][0],
                results['distances'][0],
                results['documents'][0]
            )):
                similarity = 1 - distance  # 余弦距离转相似度

                # 过滤低于阈值的结果
                if similarity < self.similarity_threshold:
                    continue

                retrieved.append({
                    'id': doc_id,
                    'article_key': metadata.get('article_key', ''),
                    'article_number': metadata.get('article_number', ''),
                    'chapter_title': metadata.get('chapter_title', ''),
                    'part_title': metadata.get('part_title', ''),
                    'text': document,
                    'similarity': similarity
                })

        return retrieved

    def _build_prompt(self, query: str, retrieved: List[Dict]) -> str:
        """构建 LLM 提示词"""
        # 构建法条上下文
        context_parts = []
        for i, item in enumerate(retrieved, 1):
            article_key = item['article_key']
            text = item['text']
            context_parts.append(f"[法条{i}] 条款 {article_key}\n{text}\n")

        context = "\n".join(context_parts)

        # 构建 prompt
        prompt = f"""你是一个专业的中国刑法专家。请基于以下《中华人民共和国刑法》法条，回答用户的问题。

## 提供的法条（请仅基于这些法条回答）
{context}

## 回答要求
1. **仅基于以上提供的法条回答**，不要编造法条中没有的内容
2. 回答时**注明引用的条款编号**（如"根据《刑法》第二百六十四条规定"）
3. 如果提供的法条不足以回答问题，请明确告知用户"根据提供的法条无法完整回答"
4. 使用中文回答，语气专业、准确

## 用户问题
{query}

## 回答
"""
        return prompt

    def _call_ollama(self, prompt: str) -> str:
        """调用 Ollama API"""
        response = requests.post(
            f"{self.ollama_host}/api/generate",
            json={
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # 低温度，减少幻觉
                    "top_p": 0.9,
                    "top_k": 40
                }
            },
            timeout=60
        )

        if response.status_code == 200:
            return response.json().get('response', '')
        else:
            raise Exception(f"Ollama API 错误: {response.status_code}")

    def query(self, question: str, verbose: bool = True) -> Dict:
        """
        执行查询

        Args:
            question: 用户问题
            verbose: 是否打印详细信息

        Returns:
            包含答案和检索结果的字典
        """
        if verbose:
            print(f"\n📝 问题: {question}")
            print("-" * 50)

        # 1. 检索相关法条
        if verbose:
            print("🔍 正在检索相关法条...")

        retrieved = self.retrieve(question)

        if not retrieved:
            return {
                'question': question,
                'answer': "抱歉，没有找到与您问题相关的法条。请尝试重新表述问题。",
                'retrieved_articles': [],
                'success': False
            }

        if verbose:
            print(f"📚 检索到 {len(retrieved)} 条相关法条:")
            for i, item in enumerate(retrieved, 1):
                print(f"   {i}. 第{item['article_key']}条 (相似度: {item['similarity']:.3f}) - {item['chapter_title']}")

        # 2. 构建 prompt
        prompt = self._build_prompt(question, retrieved)

        # 3. 调用 LLM 生成答案
        if verbose:
            print("🤖 正在生成答案...")

        try:
            answer = self._call_ollama(prompt)
            success = True
        except Exception as e:
            answer = f"生成答案时出错: {e}"
            success = False

        if verbose:
            print("\n✅ 答案:")
            print("-" * 50)
            print(answer)
            print("-" * 50)

        return {
            'question': question,
            'answer': answer,
            'retrieved_articles': [
                {
                    'article_key': r['article_key'],
                    'chapter_title': r['chapter_title'],
                    'similarity': r['similarity']
                }
                for r in retrieved
            ],
            'success': success
        }

    def interactive(self):
        """交互式问答模式"""
        print("\n" + "=" * 60)
        print("⚖️ 中国刑法 RAG 问答系统")
        print("=" * 60)
        print("输入问题开始查询，输入 'quit' 或 'exit' 退出")
        print("-" * 60)

        while True:
            try:
                question = input("\n🤔 请输入您的问题: ").strip()

                if question.lower() in ['quit', 'exit', 'q']:
                    print("再见！")
                    break

                if not question:
                    continue

                self.query(question)

            except KeyboardInterrupt:
                print("\n\n再见！")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")


def main():
    """测试函数"""
    engine = LegalQueryEngine()

    # 测试问题列表
    test_questions = [
        "什么是正当防卫？",
        "盗窃罪的量刑标准是什么？",
        "死刑适用于哪些犯罪？",
        "醉酒的人犯罪要负刑事责任吗？",
        "教唆他人犯罪如何处理？"
    ]

    print("\n" + "=" * 60)
    print("🧪 运行测试查询")
    print("=" * 60)

    for question in test_questions:
        print(f"\n{'=' * 60}")
        print(f"📝 问题: {question}")
        print("-" * 50)

        # 执行查询（verbose=True 会打印详情）
        result = engine.query(question, verbose=True)

        if not result['success']:
            print(f"❌ 查询失败: {result.get('answer', '未知错误')}")

        print("\n" + "-" * 50)


if __name__ == "__main__":
    main()