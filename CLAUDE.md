# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A personal RAG-based AI agent for Chinese Criminal Law Q&A. Uses LlamaIndex + Ollama (qwen2:7b) + ChromaDB + bge-small-zh-v1.5 to answer legal questions with precise article citations from the Criminal Law of the PRC.

## Common Commands

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install all dependencies
pip install llama-index llama-index-embeddings-huggingface llama-index-llms-ollama llama-index-vector-stores-chroma chromadb python-docx sentence-transformers torch pytest jupyter

# Run tests
pytest tests/ -v

# Run a single test file
pytest tests/test_cn_num_utils.py -v

# Full pipeline (docx → index → interactive query)
python scripts/run_full_pipeline.py --docx data/raw/中华人民共和国刑法.docx

# Build index only (skip interactive mode)
python scripts/run_full_pipeline.py --docx data/raw/中华人民共和国刑法.docx --build-only

# Query using existing index (skip rebuild)
python scripts/run_full_pipeline.py --query-only

# Verify index quality
python scripts/verify_index.py
```

## Architecture

**Data flow**: `.docx` → clean text → structured JSON (article-level) → chunks with hierarchy metadata → ChromaDB vectors → Ollama LLM answers

**Key pipeline stages**:
1. `src/parser/` — Extract and structurally parse the Word document. `cn_num_utils.py` converts Chinese numerals (四百五十二 → 452). `structure_parser.py` uses regex to parse the Part/Chapter/Section/Article hierarchy, handling amendment "之X" suffixes (e.g., 第一百二十条之一 → article key "120-1").
2. `src/chunker/` — Article-level chunking. Hierarchy path is prepended to chunk text (not just metadata) so embedding captures structural context. Long articles split at `。` separators. Never splits mid-article unless the article itself exceeds chunk_size.
3. `src/indexer/` — Embeds with BAAI/bge-small-zh-v1.5 (512-dim, requires instruction prefix for optimal quality), stores in ChromaDB persistent mode with cosine similarity.
4. `src/engine/` — Retrieves top_k=5 chunks, builds Chinese legal prompt with citations, queries Ollama at temperature=0.1.

**Article identity**: Each article has a unique key like `"264"` or `"120-1"` (with amendment suffix). Created by `make_article_key()`.

## Key Design Decisions

- **Chunk floor = one article (条)** — Articles are self-contained "if crime → then penalty" units; splitting mid-article breaks semantics.
- **LlamaIndex over LangChain** — Better `IngestionPipeline` and structured document chunking primitives.
- **ChromaDB with `hnsw:space=cosine`** — bge embeddings are cosine-optimized; FAISS lacks metadata filtering; Milvus requires Docker.
- **Temperature 0.1** — Legal Q&A demands factual accuracy; higher temperatures risk hallucinated article numbers.

## Constraints

- All code comments and prompts in Chinese (the target language)
- Must run on consumer hardware (CPU-only embedding, 7B LLM)
- Ollama must be running locally (`ollama serve`) before querying
- The Word document goes in `data/raw/` before running the pipeline
