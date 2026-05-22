"""中文数字转阿拉伯数字"""

import re

# 数字映射
NUM_MAP = {
    '零': 0, '〇': 0,
    '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9
}

# 单位映射
UNIT_MAP = {
    '十': 10,
    '百': 100,
    '千': 1000,
    '万': 10000,
    '亿': 100000000
}


def chinese_to_arabic(chinese_num: str) -> int:
    """
    中文数字转阿拉伯数字

    支持格式：
    - "一" -> 1
    - "十一" -> 11
    - "二十五" -> 25
    - "一百二十三" -> 123
    - "四千五百二十" -> 4520
    - "一百二十万三千" -> 1203000

    特殊处理：
    - "十"开头：如"十二" -> 12
    - "零"中间：如"一百零一" -> 101
    """
    if not chinese_num:
        return 0

    # 去除"第"前缀和"条"后缀（如果有）
    chinese_num = chinese_num.strip()
    chinese_num = re.sub(r'^第', '', chinese_num)
    chinese_num = re.sub(r'[条条款]$', '', chinese_num)

    # 处理"之X"后缀（如"第一百二十条之一"中的"之一"）
    # 这部分单独处理，先提取主体数字
    suffix_match = re.search(r'之(.+)$', chinese_num)
    suffix_value = None
    if suffix_match:
        suffix_text = suffix_match.group(1)
        suffix_value = chinese_to_arabic(suffix_text) if suffix_text else None
        chinese_num = chinese_num[:suffix_match.start()]

    # 特殊情况：以"十"开头（如"十二"）
    if chinese_num.startswith('十') and len(chinese_num) > 1:
        chinese_num = '一' + chinese_num

    result = 0
    temp = 0  # 当前段累积值（小于一万）

    i = 0
    length = len(chinese_num)

    while i < length:
        char = chinese_num[i]

        if char in NUM_MAP:
            # 数字字符
            num = NUM_MAP[char]
            # 看下一个字符是不是单位
            if i + 1 < length and chinese_num[i + 1] in UNIT_MAP:
                unit = UNIT_MAP[chinese_num[i + 1]]
                if unit >= 10000:
                    # 万、亿：需要分段处理
                    temp = (temp + num) * unit
                    result += temp
                    temp = 0
                else:
                    # 十、百、千：累加到 temp
                    temp += num * unit
                i += 2  # 跳过数字和单位
            else:
                # 数字后没有单位，直接累加
                temp += num
                i += 1
        elif char in UNIT_MAP:
            # 单独的单元（如"十"开头的情况已处理，这里可能不会走到）
            unit = UNIT_MAP[char]
            if unit >= 10000:
                temp = max(temp, 1) * unit
                result += temp
                temp = 0
            else:
                temp = max(temp, 1) * unit
            i += 1
        elif char == '零':
            # 零通常跳过，但需要处理"一百零一"的情况
            # 检查下一个字符
            if i + 1 < length and chinese_num[i + 1] in NUM_MAP:
                # 零后面有数字，如"一百零一"中的"零一"
                pass
            i += 1
        else:
            # 未知字符，跳过
            i += 1

    result += temp

    # 处理后缀（如"之一"）
    if suffix_value is not None:
        # 构建类似 "120-1" 的格式，但这里返回数字时暂不拼接
        # 调用者需要单独处理 suffix
        result = result  # 保留主体数字，suffix 由调用者处理

    return result


def extract_article_number(article_text: str) -> tuple:
    """
    从条款文本中提取编号和可能的后缀

    输入："第二百六十四条"
    返回：(264, None)

    输入："第一百二十条之一"
    返回：(120, "之一")

    输入："第二百六十四条之一"
    返回：(264, "之一")
    """
    # 匹配模式：第X条 或 第X条之Y
    pattern = r'第([^条]+)条(?:之(.+))?'
    match = re.search(pattern, article_text)

    if not match:
        return None, None

    main_num_str = match.group(1)
    suffix = match.group(2) if match.group(2) else None

    main_num = chinese_to_arabic(main_num_str)

    return main_num, suffix


def make_article_key(article_number: int, suffix: str = None) -> str:
    """
    生成条款唯一标识

    - 无后缀："264"
    - 有后缀："120-1"
    """
    if suffix:
        # 提取后缀中的数字
        suffix_num = chinese_to_arabic(suffix) if suffix else None
        if suffix_num:
            return f"{article_number}-{suffix_num}"
        else:
            return f"{article_number}-{suffix}"
    return str(article_number)


# ========== 测试代码 ==========
if __name__ == "__main__":
    # 测试用例
    test_cases = [
        ("一", 1),
        ("十一", 11),
        ("十二", 12),
        ("二十五", 25),
        ("一百二十三", 123),
        ("四百五十二", 452),
        ("一千零一", 1001),
        ("一万二千三百四十五", 12345),
        ("一百万", 1000000),
        ("二百二十万三千", 2203000),
        ("第一百二十条之一", (120, "之一")),
        ("第二百六十四条", (264, None)),
        ("第二十条", (20, None)),
        ("第十八条", (18, None)),
        ("第二十九条", (29, None)),
        ("第四十八条", (48, None)),
    ]

    print("=== 测试中文数字转换 ===\n")
    for test in test_cases:
        if isinstance(test[1], tuple):
            # 测试 extract_article_number
            num, suffix = extract_article_number(test[0])
            expected_num, expected_suffix = test[1]
            status = "✅" if (num == expected_num and suffix == expected_suffix) else "❌"
            print(f"{status} {test[0]} → 编号:{num}, 后缀:{suffix}")
            if num is not None:
                key = make_article_key(num, suffix)
                print(f"   唯一标识: {key}")
        else:
            # 测试 chinese_to_arabic
            result = chinese_to_arabic(test[0])
            status = "✅" if result == test[1] else "❌"
            print(f"{status} {test[0]} → {result} (期望: {test[1]})")

    print("\n=== 特殊测试 ===")
    print(f"第一百二十条之一 → {extract_article_number('第一百二十条之一')}")
    print(f"第二百六十四条之一 → {extract_article_number('第二百六十四条之一')}")