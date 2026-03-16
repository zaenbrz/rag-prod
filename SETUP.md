# RAG Production System - Setup Checklist

## ✅ Setup Steps

### 1. Install Tesseract OCR
- [ ] Download from: https://github.com/UB-Mannheim/tesseract/wiki
- [ ] Install to: `C:\Program Files\Tesseract-OCR\`
- [ ] Verify installation: Open Command Prompt and run `tesseract --version`

### 2. Get API Keys (All FREE Tiers)

- [ ] **Pinecone**
  - Sign up: https://www.pinecone.io/
  - Get API key from dashboard
  - Note: Free tier includes 1 index with 100k vectors

- [ ] **Groq**
  - Sign up: https://groq.com/
  - Get API key from console
  - Note: Free tier for Llama models

- [ ] **HuggingFace**
  - Sign up: https://huggingface.co/
  - Get token from: https://huggingface.co/settings/tokens
  - Note: Free Inference API access

- [ ] **Cohere**
  - Sign up: https://cohere.com/
  - Get API key from dashboard
  - Note: Free rerank API access

### 3. Configure Environment

```powershell
# Copy template
copy .env.example .env

# Edit with your API keys
notepad .env
```

Fill in:
```
PINECONE_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
HUGGINGFACE_API_KEY=your_key_here
COHERE_API_KEY=your_key_here
```

### 4. Install Python Dependencies

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt
```

### 5. Add Documents

- [ ] Place PDF files in `data/documents/` folder
- [ ] Recommended: Start with 2-3 test documents

### 6. Run Ingestion

```powershell
python run_ingestion.py
```

Expected output:
```
[Parser] Processing: document1.pdf
[Chunker] Detected X sections
[Embedder] Embedding X texts
[Indexer] Upserting X chunks
✓ Successfully processed document1.pdf
```

### 7. Start API Server

```powershell
# Option 1: Using PowerShell script
.\run_api.ps1

# Option 2: Direct command
python -m api.main
```

Server should start at: http://localhost:8000

### 8. Launch Streamlit Interface

```powershell
# In a second terminal
streamlit run app.py
```

Your browser will open automatically at http://localhost:8501

### 9. Start Chatting!

Type your questions in the chat interface and get answers with citations.

**Alternative - Query via API directly**

```powershell
# Query documents directly
curl -X POST "http://localhost:8000/query" `
  -H "Content-Type: application/json" `
  -d '{"query": "Your question here?", "top_k": 5}'
```

## 🔍 Troubleshooting

### Issue: "Tesseract not found"
**Solution**: Update path in `ingestion/parser.py` line 16:
```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Your\Path\To\tesseract.exe"
```

### Issue: "Pinecone API error"
**Solution**: 
1. Check API key is correct in `.env`
2. Wait a few seconds after creating Pinecone account
3. Verify region is correct (default: us-east-1)

### Issue: "Module not found"
**Solution**: Make sure virtual environment is activated:
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Issue: "BM25 search not working"
**Solution**: 
1. Run ingestion pipeline first: `python run_ingestion.py`
2. Restart API server
3. Check that `data/parents.json` exists and is not empty

### Issue: "Empty answers"
**Solution**:
1. Verify documents were processed: Check `data/parents.json`
2. Check Pinecone index has vectors: `curl http://localhost:8000/health`
3. Try broader queries that match document content

## 📝 Next Steps

Once setup is complete:

1. **Test with sample queries** matching your document content
2. **Adjust chunking parameters** in `ingestion/chunker.py` if needed
3. **Customize system prompt** in `generation/llm.py` for your use case
4. **Set up daily updates** with Windows Task Scheduler

## 🎯 Success Criteria

You're ready when:
- ✅ Ingestion completes without errors
- ✅ API server starts successfully
- ✅ Streamlit interface opens in browser
- ✅ Chat queries return relevant answers with citations
- ✅ Confidence scores > 0.5 for good matches

## 📚 Quick Reference

**Launch the chat interface:**
```powershell
.\start.ps1
```

**Reprocess all documents:**
```powershell
python run_ingestion.py --force
```

**Process single document:**
```powershell
python run_ingestion.py --document "filename.pdf"
```

**Check API health:**
```powershell
curl http://localhost:8000/health
```

**View API docs:**
Open browser: http://localhost:8000/docs

**View Streamlit UI:**
Open browser: http://localhost:8501

---

Need help? Check README.md for full documentation.
