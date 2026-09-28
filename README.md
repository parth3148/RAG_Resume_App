# RAG Resume App

This project is a minimal resume-search RAG application skeleton.

## Structure

- `main.py` entry point
- `config/` settings
- `ingestion/` document loading and splitting
- `embeddings/` embedding service
- `vectorstore/` vector index
- `retrieval/` retrieval logic
- `llm/` LLM service wrappers
- `rag/` orchestration
- `api/` API routes
- `tests/` unit tests

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

## Test

```bash
pytest
```
