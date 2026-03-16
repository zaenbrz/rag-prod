"""
FastAPI Application for RAG System
Provides endpoints for querying documents
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

# Import RAG components
from retrieval.query_rewriter import rewrite_query
from retrieval.hybrid_search import HybridSearcher
from retrieval.reranker import rerank_results
from generation.llm import GroqLLM
from generation.guardrail import validate_input, sanitize_input, validate_output

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="RAG Internal Documents System",
    description="Production RAG system for internal corporate documents",
    version="1.0.0"
)

# Global searcher instance (initialized once)
searcher = None
rag_chain = None


# Request/Response models
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class Citation(BaseModel):
    doc_name: str
    page: int
    section_title: str


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    citations: list[Citation]
    query_variants: list[str]
    num_chunks_retrieved: int
    warnings: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    index_stats: Dict[str, Any]


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the hybrid searcher on startup"""
    global searcher
    global rag_chain
    
    print("[API] Starting up RAG system...")
    
    # Initialize hybrid searcher
    searcher = HybridSearcher()
    
    # Load BM25 corpus from parent chunks (if available)
    try:
        parents_path = Path("data/parents.json")
        if parents_path.exists():
            with open(parents_path, 'r', encoding='utf-8') as f:
                parents = json.load(f)
            
            # Convert parents to chunks format for BM25
            corpus_chunks = []
            for parent_id, parent_data in parents.items():
                corpus_chunks.append({
                    'chunk_id': parent_id,
                    'chunk_text': parent_data.get('content', ''),
                    'doc_name': parent_data.get('doc_name', ''),
                    'page': parent_data.get('page', 0),
                    'section_title': parent_data.get('section_title', ''),
                    'parent_id': parent_id,
                    'role_access': 'all'
                })
            
            searcher.build_bm25_index(corpus_chunks)
            print(f"[API] Loaded {len(corpus_chunks)} chunks for BM25 index")
        else:
            print("[API] Warning: parents.json not found, BM25 search will be unavailable")
    
    except Exception as e:
        print(f"[API] Error loading BM25 corpus: {e}")

    # Build LangChain retrieval chain to wire retrieval, rerank, and generation.
    rag_chain = _build_langchain_retrieval_chain()
    
    print("[API] RAG system ready!")


def _build_langchain_retrieval_chain():
    """Create LangChain retrieval chain while preserving existing pipeline steps."""
    system_prompt = """You are an internal document assistant. Answer ONLY using the provided document excerpts.
For every claim include [Source: DocumentName, Page X].
If the answer is not in the provided context respond with:
\"I could not find relevant information in the available documents.\"
Be concise and factual. Do not make up information."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Context from documents:\n{context}\n\nQuestion: {input}\n\nAnswer (with citations):"),
    ])

    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0.1,
    )

    combine_chain = create_stuff_documents_chain(llm, prompt)
    retriever_runnable = RunnableLambda(_retrieve_rerank_expand_docs)
    return create_retrieval_chain(retriever_runnable, combine_chain)


async def _retrieve_rerank_expand_docs(inputs: Dict[str, Any]) -> list[Document]:
    """Retrieve with hybrid search, rerank, and parent expansion in the existing order."""
    if searcher is None:
        return []

    user_query = (inputs or {}).get("input", "")
    search_query = (inputs or {}).get("search_query", user_query)
    top_k = int((inputs or {}).get("top_k", 5))

    search_results = await searcher.search_async(
        query=search_query,
        top_k=20,
        role_access=None,
    )

    if not search_results:
        return []

    reranked_results = rerank_results(
        query=user_query,
        documents=search_results,
        top_k=top_k,
    )

    expanded_chunks = await expand_parent_contexts(reranked_results)

    documents = []
    for chunk in expanded_chunks:
        metadata = dict(chunk.get("metadata", {}))
        metadata["id"] = chunk.get("id", metadata.get("chunk_id", ""))
        metadata["score"] = chunk.get("score", 0.0)
        metadata["relevance_score"] = chunk.get("relevance_score", metadata.get("relevance_score", 0.0))
        content = metadata.get("chunk_text", "")
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def _documents_to_chunks(documents: list[Document]) -> list[Dict]:
    """Convert LangChain documents to the existing chunk-like structure."""
    chunks = []
    for doc in documents:
        metadata = dict(doc.metadata or {})
        if not metadata.get("chunk_text"):
            metadata["chunk_text"] = doc.page_content

        chunks.append({
            "id": metadata.get("id", ""),
            "score": metadata.get("score", 0.0),
            "relevance_score": metadata.get("relevance_score", metadata.get("score", 0.0)),
            "metadata": metadata,
        })

    return chunks


# Health check endpoint
@app.get("/health")
async def health_check():
    """Lightweight health check endpoint"""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "bm25_loaded": searcher is not None and hasattr(searcher, 'bm25')
    }


# Main query endpoint with streaming support
@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Query internal documents with RAG pipeline (streaming response)
    """
    try:
        query = request.query
        top_k = request.top_k
        
        print(f"[API] Query: {query}")
        
        # Step 1: Input validation
        is_valid, error_msg = validate_input(query)
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid query: {error_msg}"
            )
        
        # Sanitize input
        query = sanitize_input(query)
        
        # Step 2: Query rewriting
        query_variants = rewrite_query(query, num_variants=2)
        
        # Step 3-6: LangChain retrieval chain (hybrid search -> rerank -> parent expansion -> generation)
        global rag_chain
        if rag_chain is None:
            rag_chain = _build_langchain_retrieval_chain()

        chain_result = await rag_chain.ainvoke({
            "input": query,
            "search_query": query_variants[0],
            "top_k": top_k,
        })

        context_docs = chain_result.get("context", [])
        expanded_chunks = _documents_to_chunks(context_docs)

        if not expanded_chunks:
            async def empty_stream():
                yield f"data: {json.dumps({'type': 'answer', 'content': 'I could not find relevant information in the available documents.'})}\n\n"
                yield f"data: {json.dumps({'type': 'metadata', 'confidence': 0.0, 'citations': [], 'query_variants': query_variants, 'num_chunks_retrieved': 0})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                empty_stream(),
                media_type="text/event-stream"
            )

        # Create streaming generator for response payload
        async def generate_stream():
            try:
                full_answer = (chain_result.get("answer") or "").strip()
                if not full_answer:
                    full_answer = "I could not find relevant information in the available documents."

                # Keep SSE chunked semantics for the frontend.
                for token in full_answer.split(" "):
                    content = token + " "
                    yield f"data: {json.dumps({'type': 'answer', 'content': content})}\n\n"

                # Calculate confidence based on the full answer
                llm = GroqLLM()
                confidence = llm._calculate_confidence(full_answer, expanded_chunks)
                
                # Output validation
                is_valid_output, warnings, quality_score = validate_output(full_answer, expanded_chunks)
                
                if not is_valid_output:
                    warnings = f"Warning: {warnings}. Quality score: {quality_score:.2f}"
                
                # Extract citations
                citations = extract_citations(expanded_chunks)
                citations_data = [
                    {
                        'doc_name': c.doc_name,
                        'page': c.page,
                        'section_title': c.section_title
                    }
                    for c in citations
                ]
                
                # Send final metadata chunk
                metadata = {
                    'type': 'metadata',
                    'confidence': confidence,
                    'citations': citations_data,
                    'query_variants': query_variants,
                    'num_chunks_retrieved': len(expanded_chunks),
                    'warnings': warnings if warnings else None
                }
                yield f"data: {json.dumps(metadata)}\n\n"
                
                # Send done signal
                yield "data: [DONE]\n\n"
            
            except Exception as e:
                print(f"[API] Error in stream generation: {e}")
                error_data = {
                    'type': 'error',
                    'message': str(e)
                }
                yield f"data: {json.dumps(error_data)}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"[API] Error processing query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


async def expand_parent_contexts(chunks: list[Dict]) -> list[Dict]:
    """
    Expand child chunks to include full parent section context
    
    Args:
        chunks: List of child chunks with parent_id
        
    Returns:
        Chunks with expanded parent context
    """
    try:
        parents_path = Path("data/parents.json")
        if not parents_path.exists():
            return chunks
        
        with open(parents_path, 'r', encoding='utf-8') as f:
            parents = json.load(f)
        
        expanded = []
        for chunk in chunks:
            parent_id = chunk.get('metadata', {}).get('parent_id', '')
            
            if parent_id and parent_id in parents:
                # Replace chunk_text with full parent content
                parent_data = parents[parent_id]
                chunk['metadata']['chunk_text'] = parent_data.get('content', chunk['metadata'].get('chunk_text', ''))
            
            expanded.append(chunk)
        
        return expanded
    
    except Exception as e:
        print(f"[API] Error expanding parent contexts: {e}")
        return chunks


def extract_citations(chunks: list[Dict]) -> list[Citation]:
    """
    Extract unique citations from chunks
    
    Args:
        chunks: List of chunks with metadata
        
    Returns:
        List of unique citations
    """
    citations_set = set()
    citations = []
    
    for chunk in chunks:
        metadata = chunk.get('metadata', {})
        doc_name = metadata.get('doc_name', '')
        page = metadata.get('page', 0)
        section_title = metadata.get('section_title', '')
        
        citation_key = (doc_name, page)
        if citation_key not in citations_set:
            citations_set.add(citation_key)
            citations.append(Citation(
                doc_name=doc_name,
                page=page,
                section_title=section_title
            ))
    
    return citations


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
