"""
Hybrid Search - Combines Pinecone dense retrieval + BM25 + Reciprocal Rank Fusion
"""

import os
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
import asyncio
from ingestion.indexer import PineconeIndexer
from ingestion.embedder import embed_query


class HybridSearcher:
    """
    Hybrid search combining:
    1. Dense vector search (Pinecone)
    2. BM25 keyword search
    3. Reciprocal Rank Fusion (RRF) to merge results
    """
    
    def __init__(self, api_key: str = None, hf_api_key: str = None):
        """
        Initialize hybrid searcher
        
        Args:
            api_key: Pinecone API key
            hf_api_key: HuggingFace API key for embeddings
        """
        self.indexer = PineconeIndexer(api_key=api_key)
        self.hf_api_key = hf_api_key or os.getenv('HUGGINGFACE_API_KEY')
        
        # BM25 index (will be built from corpus)
        self.bm25 = None
        self.corpus_chunks = []
        
    def build_bm25_index(self, chunks: List[Dict]):
        """
        Build BM25 index from chunk texts
        Call this during ingestion or on startup
        
        Args:
            chunks: List of chunks with 'chunk_text' field
        """
        print(f"[HybridSearch] Building BM25 index from {len(chunks)} chunks")
        
        self.corpus_chunks = chunks
        tokenized_corpus = [chunk['chunk_text'].lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        print("[HybridSearch] BM25 index built successfully")
    
    async def search_async(
        self,
        query: str,
        top_k: int = 20,
        role_access: Optional[str] = None
    ) -> List[Dict]:
        """
        Perform hybrid search asynchronously
        
        Args:
            query: User query
            top_k: Number of results to return
            role_access: User role for filtering (e.g., 'admin', 'user', 'all')
            
        Returns:
            List of ranked chunks with scores
        """
        print(f"[HybridSearch] Searching for: {query}")
        
        # Step 1: Dense vector search (Pinecone)
        dense_results = await self._dense_search(query, top_k * 2, role_access)
        
        # Step 2: BM25 keyword search
        bm25_results = self._bm25_search(query, top_k * 2, role_access)
        
        # Step 3: Merge using Reciprocal Rank Fusion
        merged_results = self._reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            top_k
        )
        
        print(f"[HybridSearch] Returned {len(merged_results)} results")
        return merged_results
    
    def search(
        self,
        query: str,
        top_k: int = 20,
        role_access: Optional[str] = None
    ) -> List[Dict]:
        """
        Synchronous wrapper for search_async
        
        Args:
            query: User query
            top_k: Number of results
            role_access: User role filter
            
        Returns:
            List of ranked chunks
        """
        return asyncio.run(self.search_async(query, top_k, role_access))
    
    async def _dense_search(
        self,
        query: str,
        top_k: int,
        role_access: Optional[str]
    ) -> List[Dict]:
        """Perform dense vector search using Pinecone"""
        print("[HybridSearch] Running dense vector search...")
        
        # Embed query
        query_vector = await embed_query(query, self.hf_api_key)
        
        # Build filter for role-based access
        filter_dict = None
        if role_access and role_access != 'all':
            filter_dict = {'role_access': {'$in': ['all', role_access]}}
        
        # Query Pinecone
        matches = self.indexer.query_similar(
            query_vector=query_vector,
            top_k=top_k,
            filter_dict=filter_dict,
            include_metadata=True
        )
        
        print(f"[HybridSearch] Dense search returned {len(matches)} results")
        return matches
    
    def _bm25_search(
        self,
        query: str,
        top_k: int,
        role_access: Optional[str]
    ) -> List[Dict]:
        """Perform BM25 keyword search"""
        print("[HybridSearch] Running BM25 keyword search...")
        
        if not self.bm25:
            print("[HybridSearch] Warning: BM25 index not built, returning empty results")
            return []
        
        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Rank and filter by role
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )
        
        results = []
        for idx in ranked_indices[:top_k]:
            chunk = self.corpus_chunks[idx]
            
            # Apply role filter
            if role_access and role_access != 'all':
                chunk_role = chunk.get('role_access', 'all')
                if chunk_role not in ['all', role_access]:
                    continue
            
            results.append({
                'id': chunk.get('chunk_id', str(idx)),
                'score': float(scores[idx]),
                'metadata': {
                    'doc_name': chunk.get('doc_name', ''),
                    'page': chunk.get('page', 0),
                    'section_title': chunk.get('section_title', ''),
                    'parent_id': chunk.get('parent_id', ''),
                    'chunk_text': chunk.get('chunk_text', '')
                }
            })
        
        print(f"[HybridSearch] BM25 search returned {len(results)} results")
        return results
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict],
        bm25_results: List[Dict],
        top_k: int,
        k: int = 60
    ) -> List[Dict]:
        """
        Merge results using Reciprocal Rank Fusion
        
        RRF formula: score = sum(1 / (k + rank_i))
        where rank_i is the position in result list i
        
        Args:
            dense_results: Results from dense search
            bm25_results: Results from BM25 search
            top_k: Number of final results
            k: RRF constant (typically 60)
            
        Returns:
            Merged and ranked results
        """
        print("[HybridSearch] Merging results with Reciprocal Rank Fusion...")
        
        # Calculate RRF scores
        rrf_scores = {}
        
        # Add dense results
        for rank, result in enumerate(dense_results, start=1):
            chunk_id = result['id']
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (1 / (k + rank))
            
            # Store the full result
            if chunk_id not in rrf_scores or 'result' not in str(rrf_scores.get(chunk_id, {})):
                rrf_scores[f"{chunk_id}_data"] = result
        
        # Add BM25 results
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result['id']
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (1 / (k + rank))
            
            # Store result if not already stored
            if f"{chunk_id}_data" not in rrf_scores:
                rrf_scores[f"{chunk_id}_data"] = result
        
        # Sort by RRF score
        chunk_ids = [k for k in rrf_scores.keys() if not k.endswith('_data')]
        sorted_ids = sorted(chunk_ids, key=lambda x: rrf_scores[x], reverse=True)
        
        # Build final results
        merged_results = []
        for chunk_id in sorted_ids[:top_k]:
            result_data = rrf_scores.get(f"{chunk_id}_data", {})
            merged_results.append({
                'id': chunk_id,
                'score': rrf_scores[chunk_id],
                'metadata': result_data.get('metadata', {})
            })
        
        print(f"[HybridSearch] RRF merged to {len(merged_results)} results")
        return merged_results


async def hybrid_search(
    query: str,
    top_k: int = 20,
    role_access: Optional[str] = None,
    pinecone_api_key: str = None,
    hf_api_key: str = None
) -> List[Dict]:
    """
    Main entry point for hybrid search
    
    Args:
        query: User query
        top_k: Number of results
        role_access: User role for filtering
        pinecone_api_key: Optional Pinecone API key
        hf_api_key: Optional HuggingFace API key
        
    Returns:
        List of ranked chunks
    """
    searcher = HybridSearcher(api_key=pinecone_api_key, hf_api_key=hf_api_key)
    return await searcher.search_async(query, top_k, role_access)
