"""条款级智能分块：将法条切割成适合向量化的片段"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional


class LegalChunker:
    """法律文档智能分块器"""

    def __init__(
            self,
            chunk_size: int = 800,  # 每个 chunk 最大字符数
            chunk_overlap: int = 150,  # chunk 之间的重叠字符数
            min_chunk_size: int = 50  # 最小 chunk 字符数（小于此值不切分）
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        # 句子分隔符（优先级从高到低）
        self.sentence_delimiters = ['。', '；', '，', '、', ' ']

    def _build_chunk_text(self, article: Dict, content_snippet: str = None) -> str:
        """
        构建 chunk 的文本内容

        格式：[编 > 章 > 节]
        第X条 内容片段
        """
        # 构建层级前缀
        prefix_parts = []

        if article.get('part_title'):
            prefix_parts.append(f"{article.get('part_num', '')}编 {article['part_title']}")

        if article.get('chapter_title'):
            prefix_parts.append(f"{article.get('chapter_num', '')}章 {article['chapter_title']}")

        if article.get('section_title'):
            prefix_parts.append(f"{article.get('section_num', '')}节 {article['section_title']}")

        prefix = f"[{' > '.join(prefix_parts)}]\n" if prefix_parts else ""

        # 条款编号
        article_display = f"第{article['article_cn']}条"
        if article.get('article_suffix'):
            article_display += f"之{article['article_suffix']}"

        # 内容
        content = content_snippet if content_snippet else article['content']

        return f"{prefix}{article_display} {content}"

    def _split_by_sentences(self, text: str) -> List[str]:
        """按句子分割文本"""
        sentences = []
        current = ""

        for char in text:
            current += char
            if char in ['。', '；', '！', '？']:
                if current.strip():
                    sentences.append(current.strip())
                current = ""

        # 处理剩余内容
        if current.strip():
            sentences.append(current.strip())

        return sentences

    def _split_long_article(self, article: Dict) -> List[Dict]:
        """
        切分长条款
        策略：按句子切分，然后合并成不超过 chunk_size 的块
        """
        content = article['content']

        # 先按句子分割
        sentences = self._split_by_sentences(content)

        if not sentences:
            return []

        chunks = []
        current_chunk_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # 如果单个句子超过 chunk_size，强制切分
            if sentence_len > self.chunk_size:
                # 先保存当前 chunk
                if current_chunk_sentences:
                    chunk_text = self._build_chunk_text(
                        article,
                        '。'.join(current_chunk_sentences) + '。'
                    )
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'article_key': article['article_key'],
                            'article_number': article['article_number'],
                            'chapter_title': article.get('chapter_title'),
                            'part_title': article.get('part_title'),
                            'chunk_index': len(chunks),
                            'is_full_article': False
                        }
                    })
                    current_chunk_sentences = []
                    current_length = 0

                # 强制切分长句子
                for i in range(0, sentence_len, self.chunk_size - self.chunk_overlap):
                    snippet = sentence[i:i + self.chunk_size]
                    chunk_text = self._build_chunk_text(article, snippet)
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'article_key': article['article_key'],
                            'article_number': article['article_number'],
                            'chapter_title': article.get('chapter_title'),
                            'part_title': article.get('part_title'),
                            'chunk_index': len(chunks),
                            'is_full_article': False
                        }
                    })
                continue

            # 正常情况：检查是否需要新开一个 chunk
            if current_length + sentence_len + 2 > self.chunk_size:  # +2 for '。'
                # 保存当前 chunk
                if current_chunk_sentences:
                    chunk_text = self._build_chunk_text(
                        article,
                        '。'.join(current_chunk_sentences) + '。'
                    )
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'article_key': article['article_key'],
                            'article_number': article['article_number'],
                            'chapter_title': article.get('chapter_title'),
                            'part_title': article.get('part_title'),
                            'chunk_index': len(chunks),
                            'is_full_article': False
                        }
                    })

                # 开始新 chunk（带重叠）
                overlap_sentences = []
                overlap_length = 0
                if self.chunk_overlap > 0 and current_chunk_sentences:
                    # 从当前 chunk 末尾取一些句子作为重叠
                    for sent in reversed(current_chunk_sentences):
                        if overlap_length + len(sent) + 2 <= self.chunk_overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_length += len(sent) + 2
                        else:
                            break
                    current_chunk_sentences = overlap_sentences
                    current_length = overlap_length
                else:
                    current_chunk_sentences = []
                    current_length = 0

            current_chunk_sentences.append(sentence)
            current_length += sentence_len + 2  # +2 for '。'

        # 保存最后一个 chunk
        if current_chunk_sentences:
            chunk_text = self._build_chunk_text(
                article,
                '。'.join(current_chunk_sentences) + '。'
            )
            chunks.append({
                'text': chunk_text,
                'metadata': {
                    'article_key': article['article_key'],
                    'article_number': article['article_number'],
                    'chapter_title': article.get('chapter_title'),
                    'part_title': article.get('part_title'),
                    'chunk_index': len(chunks),
                    'is_full_article': False
                }
            })

        return chunks

    def chunk_article(self, article: Dict) -> List[Dict]:
        """
        对单条法条进行分块

        策略：
        1. 如果内容长度 <= chunk_size，不分块，直接返回
        2. 如果内容长度 > chunk_size，按句子切分
        """
        content = article['content']

        # 短条款：不分块
        if len(content) <= self.chunk_size:
            chunk_text = self._build_chunk_text(article)
            return [{
                'text': chunk_text,
                'metadata': {
                    'article_key': article['article_key'],
                    'article_number': article['article_number'],
                    'chapter_title': article.get('chapter_title'),
                    'part_title': article.get('part_title'),
                    'chunk_index': 0,
                    'is_full_article': True
                }
            }]

        # 长条款：按句子切分
        return self._split_long_article(article)

    def chunk_document(self, articles: List[Dict]) -> List[Dict]:
        """对整个文档进行分块"""
        all_chunks = []

        for article in articles:
            chunks = self.chunk_article(article)
            all_chunks.extend(chunks)

        return all_chunks


def main():
    """主函数：运行分块并保存结果"""
    # 路径配置
    project_root = Path(__file__).parent.parent.parent
    input_path = project_root / "data" / "processed" / "criminal_law_structured.json"
    output_path = project_root / "data" / "processed" / "criminal_law_chunks.json"

    # 检查输入文件
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        print("请先运行 structure_parser.py 生成 criminal_law_structured.json")
        return

    # 读取结构化数据
    print(f"正在读取: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"共读取 {len(articles)} 条法条")

    # 分块
    print("正在分块...")
    chunker = LegalChunker(chunk_size=800, chunk_overlap=150)
    chunks = chunker.chunk_document(articles)

    print(f"共生成 {len(chunks)} 个 chunks")

    # 统计分块情况
    full_articles = sum(1 for c in chunks if c['metadata'].get('is_full_article', False))
    split_articles = len(chunks) - full_articles

    print(f"  - 未分块的法条: {full_articles}")
    print(f"  - 被切分的法条: {split_articles}")

    # 保存结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"已保存到: {output_path}")

    # 预览前3个 chunks
    print("\n=== 预览前3个 chunks ===")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n[{i + 1}] 条款 {chunk['metadata']['article_key']}")
        print(f"    chunk索引: {chunk['metadata']['chunk_index']}")
        print(f"    是否完整: {chunk['metadata']['is_full_article']}")
        print(f"    文本预览: {chunk['text'][:150]}...")

    # 预览被切分的条款（如果有）
    split_chunks = [c for c in chunks if not c['metadata'].get('is_full_article', True)]
    if split_chunks:
        print("\n=== 被切分的条款示例 ===")
        # 按 article_key 分组
        from collections import defaultdict
        grouped = defaultdict(list)
        for chunk in split_chunks:
            grouped[chunk['metadata']['article_key']].append(chunk)

        for article_key, chunks_list in list(grouped.items())[:2]:
            print(f"\n条款 {article_key} 被切分成 {len(chunks_list)} 块:")
            for chunk in chunks_list[:2]:  # 只显示前2块
                print(f"  块{chunk['metadata']['chunk_index']}: {chunk['text'][:100]}...")

    # 统计信息
    print("\n=== 统计信息 ===")
    total_chars = sum(len(c['text']) for c in chunks)
    avg_chars = total_chars / len(chunks) if chunks else 0
    print(f"总字符数: {total_chars}")
    print(f"平均 chunk 长度: {avg_chars:.0f} 字符")

    # 长度分布
    lengths = [len(c['text']) for c in chunks]
    print(f"最短 chunk: {min(lengths)} 字符")
    print(f"最长 chunk: {max(lengths)} 字符")


if __name__ == "__main__":
    main()