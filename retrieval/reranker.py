"""
Reranking using Cohere Rerank API
Reorders search results based on relevance to query
"""

import os
from typing import List, Dict
from langchain_cohere import CohereRerank
from langchain_core.documents import Document


class CohereReranker:
    """
    Rerank search results using Cohere's rerank API
    Improves precision by reordering results based on query relevance
    """
    
    def __init__(self, api_key: str = None, model: str = "rerank-english-v3.0"):
        """
        Initialize Cohere reranker
        
        Args:
            api_key: Cohere API key (defaults to env var)
            model: Rerank model to use
        """
        self.api_key = api_key or os.getenv('COHERE_API_KEY')
        if not self.api_key:
            raise ValueError("Cohere API key not found")

        self.client = CohereRerank(
            cohere_api_key=self.api_key,
            model=model,
            top_n=10,
        )
        self.model = model
    
    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Rerank documents based on query relevance
        
        Args:
            query: User query
            documents: List of document dicts with 'metadata' containing 'chunk_text'
            top_k: Number of top results to return after reranking
            
        Returns:
            Reranked list of documents with relevance scores
        """
        print(f"[Reranker] Reranking {len(documents)} documents for query: {query}")
        
        if not documents:
            print("[Reranker] No documents to rerank")
            return []
        
        # Extract texts for reranking
        docs = []
        for idx, doc in enumerate(documents):
            # Get chunk_text from metadata
            chunk_text = doc.get('metadata', {}).get('chunk_text', '')
            if not chunk_text:
                # If chunk_text not in metadata, try to get it from doc directly
                chunk_text = doc.get('chunk_text', '')
            md = dict(doc.get('metadata', {}))
            md['_orig_index'] = idx
            docs.append(Document(page_content=chunk_text, metadata=md))
        
        try:
            self.client.top_n = min(top_k, len(docs))
            compressed = self.client.compress_documents(docs, query)

            # Build reranked results while mapping back to original docs.
            reranked = []
            for rank, result_doc in enumerate(compressed):
                orig_index = result_doc.metadata.get('_orig_index')
                if orig_index is None or orig_index >= len(documents):
                    continue

                original_doc = documents[orig_index]

                relevance_score = result_doc.metadata.get('relevance_score')
                if relevance_score is None:
                    relevance_score = float(top_k - rank) / max(top_k, 1)
                reranked_doc = {
                    'id': original_doc.get('id', ''),
                    'relevance_score': relevance_score,
                    'metadata': original_doc.get('metadata', {}),
                    'original_score': original_doc.get('score', 0.0)
                }

                reranked.append(reranked_doc)
            
            print(f"[Reranker] Reranked to top {len(reranked)} documents")
            return reranked
            
        except Exception as e:
            print(f"[Reranker] Error during reranking: {e}")
            # Return original documents if reranking fails
            return documents[:top_k]
    
    async def rerank_async(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Asynchronous version of rerank
        Note: Cohere client is synchronous, but we provide async wrapper for consistency
        
        Args:
            query: User query
            documents: List of documents
            top_k: Number of results
            
        Returns:
            Reranked documents
        """
        # Cohere Python client doesn't have async support yet
        # So we just call the sync version
        return self.rerank(query, documents, top_k)


def rerank_results(
    query: str,
    documents: List[Dict],
    top_k: int = 5,
    api_key: str = None
) -> List[Dict]:
    """
    Main entry point for reranking
    
    Args:
        query: User query
        documents: List of search results
        top_k: Number of top results to return
        api_key: Optional Cohere API key
        
    Returns:
        Reranked documents with relevance scores
    """
    reranker = CohereReranker(api_key=api_key)
    return reranker.rerank(query, documents, top_k)
