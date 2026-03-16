# RAG Production - Internal Document QA System

Production-ready RAG (Retrieval-Augmented Generation) system for answering natural language queries over 100+ internal corporate documents.

## 🏗️ Architecture

This is a POC RAG pipeline that:
- Ingests internal PDF documents with OCR support
- Indexes them in Pinecone vector database
- Answers employee queries with cited responses
- Runs locally on Windows 11 (no GPU required)
- Uses free cloud APIs for heavy compute (embeddings, LLM, reranking)

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| **Language** | Python 3.12 |
| **PDF Parsing** | PyMuPDF (fitz) |
| **OCR** | Tesseract 5.0 |
| **Chunking** | Custom section-aware parent-child (no library) |
| **Embeddings** | BGE-M3 via HuggingFace Inference API |
| **Vector DB** | Pinecone (free tier) |
| **Reranking** | Cohere Rerank free tier |
| **LLM** | Groq API — Llama 3.1 8B |
| **Query Rewriting** | Groq API |
| **API Framework** | FastAPI with async endpoints |
| **Web Interface** | Streamlit chat UI |

## 📋 Prerequisites

1. **Python 3.12** installed
2. **Tesseract OCR** installed at `C:\Program Files\Tesseract-OCR\tesseract.exe`
   - Download from: https://github.com/UB-Mannheim/tesseract/wiki
3. **API Keys** (all free tiers available):
   - Pinecone: https://www.pinecone.io/
   - Groq: https://groq.com/
   - HuggingFace: https://huggingface.co/
   - Cohere: https://cohere.com/

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Environment

```powershell
# Copy template and edit with your API keys
copy .env.example .env
notepad .env
```

Fill in your API keys in `.env`:
```env
PINECONE_API_KEY=your_pinecone_api_key_here
GROQ_API_KEY=your_groq_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
COHERE_API_KEY=your_cohere_api_key_here
```

### 3. Add Documents

Place your PDF files in the `data/documents/` folder:

```powershell
# Example
copy "C:\path\to\your\documents\*.pdf" "data\documents\"
```

### 4. Run Ingestion Pipeline

Process and index all documents:

```powershell
python run_ingestion.py
```

To force reprocessing all documents:
```powershell
python run_ingestion.py --force
```

To process a specific document:
```powershell
python run_ingestion.py --document "filename.pdf"
```

### 5. Start API Server

In one terminal:
```powershell
python -m api.main
```

The API will be available at: http://localhost:8000

### 6. Launch Streamlit Interface

In another terminal:
```powershell
streamlit run app.py
```

The chat interface will open in your browser at: http://localhost:8501

**💡 Quick Tip:** Use `.\start.ps1` to launch both API and UI together!

Alternatively, use API Documentation (Swagger): http://localhost:8000/docs

## � Using the Chat Interface

**Easiest way - Streamlit UI:**

```powershell
# Terminal 1: Start API
python -m api.main

# Terminal 2: Start UI
streamlit run app.py
```

Then open your browser to http://localhost:8501 and start asking questions!

## 📡 API Usage (Advanced)

### Query Documents

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the company vacation policy?",
    "top_k": 5
  }'
```

### Health Check

```bash
curl "http://localhost:8000/health"
```

## 🔍 How It Works

### Ingestion Pipeline (Offline)

1. **Parse PDF** - PyMuPDF + Tesseract OCR for scanned pages
2. **Detect Sections** - Font size analysis (>14pt = heading)
3. **Create Parent-Child Chunks**:
   - Parents: Full sections with title, content, page
   - Children: 400-600 tokens with 15% overlap
   - Special handling for: tables, FAQs, numbered lists
4. **Embed Chunks** - HuggingFace BGE-M3 (1024-dim vectors)
5. **Index in Pinecone** - Upsert children with metadata
6. **Store Parents** - Save to `data/parents.json` for expansion

### Query Pipeline (Online)

1. **Input Validation** - Guardrail checks for prompt injection
2. **Query Rewriting** - Groq API generates 2 alternative phrasings
3. **Hybrid Retrieval**:
   - Dense vector search (Pinecone + BGE-M3)
   - BM25 keyword search
   - Reciprocal Rank Fusion (RRF) merging
4. **Rerank** - Cohere Rerank selects top 3-5 chunks
5. **Parent Expansion** - Fetch full parent sections from JSON
6. **Generate Answer** - Groq Llama 3.1 8B with grounded prompt
7. **Output Validation** - Check for citations and quality
8. **Return Response** - Answer + citations + confidence score

## 📁 Project Structure

```
D:\projects\RAG Production\
├── ingestion/
│   ├── __init__.py
│   ├── parser.py          # PyMuPDF + OCR parsing
│   ├── chunker.py         # Custom section-aware chunking
│   ├── embedder.py        # HuggingFace BGE-M3 embeddings
│   └── indexer.py         # Pinecone upsert/delete operations
├── retrieval/
│   ├── __init__.py
│   ├── query_rewriter.py  # Groq API query expansion
│   ├── hybrid_search.py   # Pinecone + BM25 + RRF fusion
│   └── reranker.py        # Cohere reranking
├── generation/
│   ├── __init__.py
│   ├── llm.py             # Groq API answer generation
│   └── guardrail.py       # Input/output validation
├── api/
│   ├── __init__.py
│   └── main.py            # FastAPI application
├── data/
│   ├── documents/         # Put your PDFs here
│   ├── parents.json       # Parent sections storage
│   └── hashes.json        # Document change tracking
├── venv/                  # Python virtual environment
├── .env                   # API keys (create from .env.example)
├── .env.example           # Template for environment variables
├── requirements.txt       # Python dependencies
├── app.py                 # Streamlit chat interface
└── run_ingestion.py       # Ingestion pipeline entry point
```

## 🔧 Configuration

### Chunking Parameters

Edit in `ingestion/chunker.py`:
```python
heading_font_threshold = 14.0  # Font size for section detection
min_chunk_tokens = 400         # Min tokens per chunk
max_chunk_tokens = 600         # Max tokens per chunk
overlap_percentage = 0.15      # 15% overlap between chunks
```

### Pinecone Index

Default configuration:
- Index name: `rag-internal-docs`
- Dimension: 1024 (BGE-M3)
- Metric: cosine
- Cloud: AWS
- Region: us-east-1

Change in `.env` file if needed.

### LLM System Prompt

Edit in `generation/llm.py` to customize answer style.

## 🔒 Security

- **Input Guardrails** - Blocks prompt injection attempts
- **Output Validation** - Checks for hallucinations and citations

Note: Authentication will be added in a future update.

## 📊 Monitoring

Check index statistics:
```bash
curl "http://localhost:8000/health"
```

Returns:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "index_stats": {
    "total_vectors": 1234,
    "dimension": 1024
  }
}
```

## 🐛 Troubleshooting

### Tesseract Not Found
Install Tesseract and update path in `ingestion/parser.py`:
```python
tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### Pinecone Index Not Found
The index is created automatically on first run. Check API key and region in `.env`.

### BM25 Search Not Working
Ensure `data/parents.json` exists and contains indexed documents.

### Rate Limit Errors
Free tier APIs have rate limits. The code includes delays between batches.

## 📝 Notes

- This is a **POC system**, not production-ready
- No GPU required - all compute runs via APIs
- Uses **only free tier APIs** (check limits)
- Custom chunking - **no LangChain or LlamaIndex**
- Incremental updates - only re-process changed documents

## 🔄 Daily Updates

Run this as a scheduled task (Windows Task Scheduler):

```powershell
# daily_update.ps1
cd "D:\projects\RAG Production"
.\venv\Scripts\Activate.ps1
python run_ingestion.py
```

Only changed/new documents will be reprocessed (based on SHA-256 hashes).

## 📚 API Examples

See `http://localhost:8000/docs` for interactive API documentation.

## 🤝 Contributing

This is a POC project. For production use, consider:
- Proper authentication system
- Database for parent storage
- Caching layer
- Error monitoring (Sentry)
- Load balancing
- API rate limiting

## 📄 License

Internal use only.
