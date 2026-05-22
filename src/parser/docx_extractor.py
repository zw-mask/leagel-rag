"""从word中提取进行基础清洗"""
import re
from pathlib import Path
from docx import Document

def extract_text_from_docx(docx_path:Path) ->str:
    """提取 docx 中的文本跳过页眉页脚"""
    doc = Document(docx_path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs)

def clean_text(text:str)->str:
    """清洗文本：统一换行符、合并空行、修复空格/标点"""
    #统一换行符
    text = text.replace("\r\n","\n")

    #合并连续空行（3个以上变2个）
    text = re.sub(r"\n(3)","\n\n",text)

    #去除每行收尾空白
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 修复全角空格（如果有）
    text = text.replace("\u3000", " ")  # 全角空格转半角

    # 修复中文标点常见问题（可选）
    # 中文句号/逗号一般是全角，保持原样即可

    return text

def main():
    #路径配置
    project_root = Path(__file__).parent.parent.parent
    raw_path = project_root/"data"/"raw"/"中华人民共和国刑法.docx"
    processed_dir = project_root/"data"/"processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "criminal_law_clean.txt"

    # 提取并清洗
    print(f"正在读取: {raw_path}")
    raw_text = extract_text_from_docx(raw_path)
    print(f"提取到 {len(raw_text)} 字符")

    cleaned_text = clean_text(raw_text)
    print(f"清洗后 {len(cleaned_text)} 字符")

    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned_text)

    print(f"已保存到: {output_path}")

    # 打印前500字符预览
    print("\n=== 预览 ===")
    print(cleaned_text[:500])


if __name__ == "__main__":
    main()