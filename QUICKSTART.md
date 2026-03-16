# Quick Start Guide - Streamlit Chat Interface

## 🚀 Two Ways to Run

### Option 1: Quick Start Script (Easiest)

```powershell
.\start.ps1
```

This launches both the API server and Streamlit interface automatically.

### Option 2: Manual Start

**Terminal 1 - API Server:**
```powershell
python -m api.main
```

**Terminal 2 - Streamlit UI:**
```powershell
streamlit run app.py
```

## 💬 Using the Chat Interface

1. Open your browser to **http://localhost:8501**
2. Type your question in the chat input box
3. Press Enter
4. Get your answer with:
   - ✅ Confidence score
   - 📚 Source citations (document name, page, section)
   - 🔄 Alternative query phrasings used
   - ⚠️ Any warnings about answer quality

## ⚙️ Sidebar Settings

- **API Status**: Check if backend is connected
- **Number of results**: Adjust how many chunks to retrieve (1-10)
- **Clear Chat**: Reset conversation history

## 📝 Example Questions

Try asking:
- "What is the vacation policy?"
- "How do I submit an expense report?"
- "What are the working hours?"
- "What benefits does the company offer?"

**Tip**: Be specific in your questions for better results!

## 🔧 Troubleshooting

### "API server is not running"
Start the API first:
```powershell
python -m api.main
```

### Need to rebuild the index?
```powershell
python run_ingestion.py --force
```

### Port already in use?
Change the port in the Streamlit config or kill the existing process.

---

For full documentation, see [README.md](README.md)
