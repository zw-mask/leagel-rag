# 中国刑法 RAG 智能问答系统

基于 RAG（检索增强生成）的刑法知识精准问答 AI Agent。以《中华人民共和国刑法》为知识源，实现从文档解析、语义索引到法律问答的完整闭环。

## 功能特点

- 📚 **文档解析**：从 Word 文档提取刑法文本，自动识别编/章/节/条结构
- 🔍 **智能分块**：条款级分块，保留完整语义单元
- 🎯 **向量检索**：基于 BGE 嵌入模型，语义检索相关法条
- 💬 **AI 问答**：集成 Ollama + qwen2 模型，生成带法条引用的专业回答
- 💾 **向量数据库**：ChromaDB 持久化存储

## 技术栈

| 组件 | 技术 |
|------|------|
| 编排框架 | LlamaIndex |
| 向量数据库 | ChromaDB |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 |
| LLM | Ollama + qwen2:1.5b |
| 文档解析 | python-docx |

## 项目结构


leagel-rag/
├── data/
│   ├── raw/              # 原始 Word 文档
│   ├── processed/        # 清洗后的文本和 JSON
│   └── chroma_db/        # 向量数据库
├── src/
│   ├── parser/           # 文档解析模块
│   ├── chunker/          # 分块模块
│   ├── indexer/          # 索引构建模块
│   └── engine/           # 查询引擎
├── tests/                # 测试文件
└── requirements.txt


## 快速开始

### 1. 环境准备


# 克隆仓库
git clone https://github.com/zw-mask/leagel-rag.git
cd leagel-rag

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt


### 2. 安装 Ollama

bash
# 从 https://ollama.com/download 下载安装
ollama pull qwen2:1.5b


 3. 运行问答系统

bash
python src/engine/query_engine.py


## 使用示例

python
from src.engine.query_engine import LegalQueryEngine

engine = LegalQueryEngine()
result = engine.query("什么是正当防卫？")
print(result["answer"])


输出示例：

根据《刑法》第二十条规定，正当防卫是指为了使国家、公共利益、本人或者他人的人身、财产和其他权利免受正在进行的不法侵害，而采取的制止不法侵害的行为...


## 评估结果

| 指标 | 结果 |
|------|------|
| 检索准确率 (Recall@5) | 100% |
| 引用准确率 | 85% |
| 关键词覆盖率 | 90% |

## 待办

 封装 API 服务
 集成 Coze 智能体
 Web 界面开发

## License

MIT

## 作者

zw-mask


## 关键修改

| 部分 | 说明 |
|------|------|
| 删除了 API 相关内容 | 因为还没写 |
| 删除了 Coze 接入指南 | 因为还没写 API |
| 添加了 **待办** 列表 | 写明后续计划 |
| 使用示例 | 只写当前能用的命令行和 Python 调用 |

