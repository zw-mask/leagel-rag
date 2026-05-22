"""正则解析刑法文档，输出结构化 JSON"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from cn_num_utils import chinese_to_arabic, extract_article_number, make_article_key


# ========== 正则表达式模式 ==========

# 编：第一编、第二编...
RE_PART = re.compile(r'^第([一二三四五六七八九十百千万]+)编\s*(.*)$')

# 章：第一章、第二章...
RE_CHAPTER = re.compile(r'^第([一二三四五六七八九十百千万]+)章\s*(.*)$')

# 章标题单独一行的情况（如"第一章"单独一行，标题在下一行）
RE_CHAPTER_SIMPLE = re.compile(r'^第([一二三四五六七八九十百千万]+)章$')

# 节：第一节、第二节...
RE_SECTION = re.compile(r'^第([一二三四五六七八九十百千万]+)节\s*(.*)$')

# 条：第一条、第二条... 注意：包含"第一百二十条之一"这种格式
RE_ARTICLE = re.compile(r'^(第[^条]+条(?:之[^条]+)?)\s*(.*)$')


class StructureParser:
    """刑法文档结构解析器"""

    def __init__(self):
        self.current_part = None          # 当前编编号（阿拉伯数字）
        self.current_part_title = None    # 当前编标题
        self.current_chapter = None        # 当前章编号
        self.current_chapter_title = None  # 当前章标题
        self.current_section = None        # 当前节编号
        self.current_section_title = None  # 当前节标题
        self.articles = []                 # 存储所有条款
        self._pending_chapter_num = None   # 等待下一行作为标题的章编号
        self._pending_chapter_line_idx = -1  # 待处理章的行索引

    def _clean_line(self, line: str) -> str:
        """清洗单行文本：去除多余空格、修复格式"""
        # 去除首尾空白
        line = line.strip()
        # 合并多个连续空格为单个空格
        line = re.sub(r'\s+', ' ', line)
        return line

    def _clean_title(self, title: str) -> str:
        """清洗标题：去除多余空格和特殊字符"""
        if not title:
            return ""
        title = re.sub(r'\s+', ' ', title)
        title = title.strip()
        # 去除标题中可能包含的编号（如"第一章"中的"第一章"被错误提取）
        title = re.sub(r'^第[一二三四五六七八九十百千万]+章\s*', '', title)
        title = re.sub(r'^第[一二三四五六七八九十百千万]+节\s*', '', title)
        return title

    def _is_invalid_line(self, line: str) -> bool:
        """判断是否无效行（不应该被解析为条款）"""
        # 跳过空行
        if not line:
            return True

        # 跳过过短的行（少于5个字符）
        if len(line) < 5:
            return True

        return False

    def _num_to_cn(self, num: int) -> str:
        """阿拉伯数字转中文数字（简化版，只处理1-10）"""
        cn_map = {
            1: '一', 2: '二', 3: '三', 4: '四', 5: '五',
            6: '六', 7: '七', 8: '八', 9: '九', 10: '十'
        }
        return cn_map.get(num, str(num))

    def _set_chapter(self, chapter_num_cn: str, chapter_title: str):
        """设置当前章"""
        self.current_chapter = chinese_to_arabic(chapter_num_cn)
        self.current_chapter_title = self._clean_title(chapter_title) if chapter_title else None

    def parse_line(self, line: str, line_idx: int) -> Optional[Dict]:
        """解析单行，如果是条款则返回结构化数据"""
        original_line = line
        line = self._clean_line(line)

        # 检查是否无效行
        if self._is_invalid_line(line):
            return None

        # 0. 处理待定的章标题（上一行是"第一章"这种格式）
        if self._pending_chapter_num is not None:
            # 当前行就是标题
            self._set_chapter(self._pending_chapter_num, line)
            self._pending_chapter_num = None
            return None

        # 1. 匹配编
        match = RE_PART.match(line)
        if match:
            part_num_cn = match.group(1)
            part_title = match.group(2).strip() if match.group(2) else ""
            part_title = self._clean_title(part_title)

            self.current_part = chinese_to_arabic(part_num_cn)
            self.current_part_title = part_title if part_title else None

            # 重置章、节
            self.current_chapter = None
            self.current_chapter_title = None
            self.current_section = None
            self.current_section_title = None
            return None

        # 2. 匹配章（标题在同一行）
        match = RE_CHAPTER.match(line)
        if match:
            chapter_num_cn = match.group(1)
            chapter_title = match.group(2).strip() if match.group(2) else ""
            chapter_title = self._clean_title(chapter_title)

            # 如果标题为空，可能是标题在下一行
            if not chapter_title:
                self._pending_chapter_num = chapter_num_cn
            else:
                self._set_chapter(chapter_num_cn, chapter_title)

            # 重置节
            self.current_section = None
            self.current_section_title = None
            return None

        # 3. 匹配节
        match = RE_SECTION.match(line)
        if match:
            section_num_cn = match.group(1)
            section_title = match.group(2).strip() if match.group(2) else ""
            section_title = self._clean_title(section_title)

            self.current_section = chinese_to_arabic(section_num_cn)
            self.current_section_title = section_title if section_title else None
            return None

        # 4. 匹配条
        match = RE_ARTICLE.match(line)
        if match:
            article_full = match.group(1)
            content = match.group(2).strip()

            # 过滤内容过短的条款
            if len(content) < 5:
                return None

            # 提取条款编号和后缀
            article_number, suffix = extract_article_number(article_full)
            if article_number is None:
                return None

            # 构建完整路径
            full_path_parts = []
            if self.current_part:
                part_display = f"{self._num_to_cn(self.current_part)}编"
                if self.current_part_title:
                    part_display += f" {self.current_part_title}"
                full_path_parts.append(part_display)

            if self.current_chapter:
                chapter_display = f"{self._num_to_cn(self.current_chapter)}章"
                if self.current_chapter_title:
                    chapter_display += f" {self.current_chapter_title}"
                full_path_parts.append(chapter_display)

            if self.current_section:
                section_display = f"{self._num_to_cn(self.current_section)}节"
                if self.current_section_title:
                    section_display += f" {self.current_section_title}"
                full_path_parts.append(section_display)

            full_path = " > ".join(full_path_parts) if full_path_parts else ""

            # 构建结果
            article_data = {
                "article_number": article_number,
                "article_cn": article_full.replace("第", "").replace("条", ""),
                "article_suffix": suffix,
                "article_key": make_article_key(article_number, suffix),
                "content": content,
                "part_num": self.current_part,
                "part_title": self.current_part_title,
                "chapter_num": self.current_chapter,
                "chapter_title": self.current_chapter_title,
                "section_num": self.current_section,
                "section_title": self.current_section_title,
                "full_path": full_path
            }

            return article_data

        return None

    def parse_document(self, text: str) -> List[Dict]:
        """解析整个文档"""
        lines = text.split('\n')
        self.articles = []
        self._pending_chapter_num = None

        for idx, line in enumerate(lines):
            article = self.parse_line(line, idx)
            if article:
                self.articles.append(article)

        return self.articles


def main():
    """主函数：运行解析并保存结果"""
    # 路径配置
    project_root = Path(__file__).parent.parent.parent
    input_path = project_root / "data" / "processed" / "criminal_law_clean.txt"
    output_path = project_root / "data" / "processed" / "criminal_law_structured.json"

    # 检查输入文件是否存在
    if not input_path.exists():
        print(f"❌ 文件不存在: {input_path}")
        print("请先运行 docx_extractor.py 生成 criminal_law_clean.txt")
        return

    # 读取清洗后的文本
    print(f"正在读取: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"文本长度: {len(text)} 字符")

    # 解析
    print("正在解析结构...")
    parser = StructureParser()
    articles = parser.parse_document(text)

    print(f"共解析出 {len(articles)} 条")

    # 保存结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)

    print(f"已保存到: {output_path}")

    # 打印前5条作为预览
    print("\n=== 预览前5条 ===")
    for i, art in enumerate(articles[:5]):
        print(f"\n[{i+1}] 条款 {art['article_key']}")
        if art.get('full_path'):
            print(f"    路径: {art['full_path']}")
        if art.get('chapter_title'):
            print(f"    章: {art['chapter_title']}")
        print(f"    内容: {art['content'][:60]}...")

    # 打印最后1条
    print("\n=== 预览最后1条 ===")
    if articles:
        last = articles[-1]
        print(f"\n[{len(articles)}] 条款 {last['article_key']}")
        if last.get('full_path'):
            print(f"    路径: {last['full_path']}")
        print(f"    内容: {last['content'][:60]}...")

    # 验证关键条款
    print("\n=== 验证关键条款 ===")
    article_dict = {a['article_key']: a for a in articles}

    key_articles = ['20', '18', '29', '48', '264']

    for key in key_articles:
        if key in article_dict:
            art = article_dict[key]
            chapter = art.get('chapter_title', '无章标题')
            print(f"✅ 第{key}条: {chapter}")
        else:
            print(f"❌ 第{key}条 未找到")

    # 统计信息
    print("\n=== 统计信息 ===")
    print(f"总条款数: {len(articles)}")

    # 统计带后缀的条款
    with_suffix = [a for a in articles if a.get('article_suffix')]
    print(f"带后缀条款数: {len(with_suffix)}")

    # 统计有章标题的条款数
    with_chapter = [a for a in articles if a.get('chapter_title')]
    print(f"有章标题的条款数: {len(with_chapter)}/{len(articles)}")

    # 统计章节分布
    chapters = {}
    for art in articles:
        chap = art.get('chapter_title', '未知')
        chapters[chap] = chapters.get(chap, 0) + 1

    print(f"涉及章节数: {len(chapters)}")
    print("\n章节列表:")
    for chap, count in list(chapters.items())[:10]:
        if chap != '未知':
            print(f"  - {chap}: {count}条")


if __name__ == "__main__":
    main()