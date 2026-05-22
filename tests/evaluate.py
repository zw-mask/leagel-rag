"""评估 RAG 系统性能"""
import json
import re
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.engine.query_engine import LegalQueryEngine

def convert_to_chinese(num: str) -> str:
    """将数字转换为中文数字（1-100）"""
    chinese_nums = {
        "1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
        "6": "六", "7": "七", "8": "八", "9": "九", "10": "十",
        "11": "十一", "12": "十二", "13": "十三", "14": "十四", "15": "十五",
        "16": "十六", "17": "十七", "18": "十八", "19": "十九", "20": "二十",
        "21": "二十一", "22": "二十二", "23": "二十三", "24": "二十四", "25": "二十五",
        "26": "二十六", "27": "二十七", "28": "二十八", "29": "二十九", "30": "三十",
        "31": "三十一", "32": "三十二", "33": "三十三", "34": "三十四", "35": "三十五",
        "36": "三十六", "37": "三十七", "38": "三十八", "39": "三十九", "40": "四十",
        "41": "四十一", "42": "四十二", "43": "四十三", "44": "四十四", "45": "四十五",
        "46": "四十六", "47": "四十七", "48": "四十八", "49": "四十九", "50": "五十",
        "100": "一百", "200": "二百", "264": "二百六十四"
    }
    return chinese_nums.get(num, num)

def evaluate():
    engine = LegalQueryEngine(similarity_threshold=0.4)

    # 读取测试文件
    test_file = Path(__file__).parent / "test_questions.json"

    if not test_file.exists():
        print(f"❌ 找不到测试文件: {test_file}")
        return

    with open(test_file, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    results = {
        "total": len(test_cases),
        "retrieval_hits": 0,
        "citation_hits": 0,
        "keyword_hits": 0,
        "details": []
    }

    for test in test_cases:
        question = test["question"]
        expected_articles = test.get("expected_articles", [])
        keywords = test.get("expected_answer_keywords", [])

        print(f"\n处理: {question}")

        # 执行查询
        result = engine.query(question, verbose=False)

        # 1. 评估检索：检查检索结果中是否包含预期条款
        retrieved_keys = [a.get("article_key", "") for a in result.get("retrieved_articles", [])]
        retrieval_ok = any(k in retrieved_keys for k in expected_articles) if expected_articles else True

        # 2. 评估引用：检查答案中是否包含预期条款（数字或中文形式）
        answer = result.get("answer", "")
        citation_ok = False
        for article in expected_articles:
            # 检查数字形式：如 "264" 或 "第264条"
            if article in answer or f"第{article}条" in answer:
                citation_ok = True
                break
            # 检查中文形式：如 "第二百六十四条"
            chinese_article = convert_to_chinese(article)
            if chinese_article in answer or f"第{chinese_article}条" in answer:
                citation_ok = True
                break

        # 3. 评估关键词
        keyword_ok = any(k in answer for k in keywords) if keywords else True

        # 更新统计
        results["retrieval_hits"] += retrieval_ok
        results["citation_hits"] += citation_ok
        results["keyword_hits"] += keyword_ok

        results["details"].append({
            "question": question,
            "retrieval_ok": retrieval_ok,
            "citation_ok": citation_ok,
            "keyword_ok": keyword_ok,
            "retrieved_articles": retrieved_keys,
            "answer": answer[:300] if answer else "无答案"
        })

    # 计算指标
    n = results["total"]
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"检索准确率 (Recall@5): {results['retrieval_hits']/n*100:.1f}%")
    print(f"引用准确率: {results['citation_hits']/n*100:.1f}%")
    print(f"关键词覆盖率: {results['keyword_hits']/n*100:.1f}%")

    print("\n详细结果:")
    for d in results["details"]:
        status = "✅" if d["retrieval_ok"] else "❌"
        citation_status = "📖" if d["citation_ok"] else "⚠️"
        print(f"  {status} {citation_status} {d['question'][:40]}...")
        if not d["citation_ok"]:
            print(f"      检索到: {d['retrieved_articles']}")
            print(f"      答案预览: {d['answer'][:150]}...")

    return results

if __name__ == "__main__":
    evaluate()