# RAG Ingestion Pipeline - Visual Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    📂 ADD YOUR DOCUMENTS                         │
│              data/documents/ (PDFs & Word docs)                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                   python run_ingestion.py
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: 📄 PARSE DOCUMENTS                                     │
│  ─────────────────────────────────────────────────────────────  │
│  • PDFs → PyMuPDF extracts text + font sizes                    │
│  • Scanned PDFs → Tesseract OCR                                 │
│  • Word docs → python-docx extracts text + styles               │
│  • Tables → Convert to markdown                                 │
│                                                                  │
│  Output: Text blocks with metadata (font size, page number)     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: ✂️  CUSTOM SECTION-AWARE CHUNKING                      │
│  ─────────────────────────────────────────────────────────────  │
│  A. Detect Sections (font size > 14 = heading)                  │
│     "Introduction"                                               │
│     "Company Policy"                                             │
│     "Benefits"                                                   │
│                                                                  │
│  B. Create PARENT nodes (full sections)                         │
│     └─ Parent ID: abc123                                        │
│        Section: "Company Policy"                                 │
│        Content: [full section text...]                          │
│        Page: 5                                                   │
│                                                                  │
│  C. Split into CHILD chunks                                     │
│     └─ Child 1: 400-600 tokens, 15% overlap                     │
│     └─ Child 2: 400-600 tokens, 15% overlap                     │
│     └─ Child 3: 400-600 tokens, 15% overlap                     │
│     Each child knows its parent_id                              │
│                                                                  │
│  Special handling:                                               │
│  • FAQ pairs → Keep Q&A together                                │
│  • Numbered lists → Keep entire list                            │
│  • Tables → Already in markdown                                 │
│                                                                  │
│  Output: Parents + Children with metadata                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: 🧬 EMBED CHILD CHUNKS                                  │
│  ─────────────────────────────────────────────────────────────  │
│  • Send chunk text → HuggingFace BGE-M3 API                     │
│  • Get back 1024-dimensional vector                             │
│  • Process in batches (avoid rate limits)                       │
│                                                                  │
│  Child chunk text: "The vacation policy states..."              │
│        ↓                                                         │
│  Vector: [0.23, -0.45, 0.67, ..., 0.12] (1024 dims)            │
│                                                                  │
│  Output: Children with embedded vectors                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: 🗑️  DELETE OLD CHUNKS (if doc was updated)             │
│  ─────────────────────────────────────────────────────────────  │
│  • Query Pinecone for existing chunks from this document        │
│  • Delete them by doc_name                                      │
│  • Tracks changes using SHA-256 hash                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: 📤 UPSERT TO PINECONE                                  │
│  ─────────────────────────────────────────────────────────────  │
│  For each child chunk:                                           │
│    Vector ID: chunk_abc123                                       │
│    Vector: [0.23, -0.45, ...]                                   │
│    Metadata:                                                     │
│      • doc_name: "employee_handbook.pdf"                        │
│      • page: 5                                                   │
│      • section_title: "Company Policy"                          │
│      • parent_id: abc123                                        │
│      • role_access: "all"                                       │
│      • chunk_index: 0                                           │
│      • chunk_text: "[preview first 500 chars]"                  │
│                                                                  │
│  Upsert in batches of 100                                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  💾 SAVE LOCALLY                                                │
│  ─────────────────────────────────────────────────────────────  │
│  data/parents.json    → Full parent sections for expansion      │
│  data/hashes.json     → SHA-256 hashes for change detection     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  ✅ DONE! Documents indexed and ready for querying              │
└─────────────────────────────────────────────────────────────────┘
```

## 🔄 Daily Updates

The pipeline is **incremental**:
- Computes SHA-256 hash of each document
- Only reprocesses if hash changed (file modified/new)
- Skips unchanged documents
- Soft-deletes old chunks before adding new ones

## 📊 Example Numbers

If you have **3 PDFs** with 50 pages each:
- **Parents**: ~150 sections (1 per heading)
- **Children**: ~450-600 chunks (3-4 per section)
- **Vectors in Pinecone**: 450-600
- **Storage in parents.json**: 150 full sections

## 🎯 Why Parent-Child?

**Child chunks** (400-600 tokens):
- Small enough for precise search
- Embed well into vectors
- Fast to retrieve

**Parent sections** (full sections):
- Provide full context to LLM
- No information cut off mid-sentence
- Better answer quality

**Best of both worlds!**
