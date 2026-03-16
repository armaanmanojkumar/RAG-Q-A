# RAG Document Q&A — Free, No API Key

Ask natural language questions over any PDF or text document.
Runs 100% locally — no OpenAI, no API key, no cost.

## How it works

```
PDF / Text  →  Chunker  →  all-MiniLM-L6-v2  →  FAISS Index
                           (sentence-transformers)
                                                       ↓
User Query  →  Embed Query  →  Similarity Search  →  Top 4 Chunks
                                                       ↓
                                              flan-t5-base  →  Answer
```

## Setup

```bash
git clone https://github.com/armaanmanojkumar/rag-document-qa
cd rag-document-qa
pip install -r requirements.txt
streamlit run app.py
```

Models are downloaded automatically on first run and cached locally by HuggingFace.

## Models (downloaded once, ~340 MB total)

| Model | Size | Purpose |
|-------|------|---------|
| all-MiniLM-L6-v2 | ~90 MB | Text embeddings |
| google/flan-t5-base | ~250 MB | Answer generation |

## Project structure

```
rag-document-qa/
├── app.py              # Streamlit UI and session management
├── requirements.txt
└── src/
    ├── loader.py       # PDF text extraction via pdfplumber
    ├── chunker.py      # Overlapping word-based chunking
    ├── embedder.py     # Local embeddings + FAISS index
    ├── retriever.py    # Semantic similarity search
    └── generator.py    # Local flan-t5-base generation
```

## Deploying to Streamlit Cloud

Push to GitHub and connect at share.streamlit.io.
Streamlit Cloud will install dependencies and cache the models automatically.
No secrets or environment variables needed.
