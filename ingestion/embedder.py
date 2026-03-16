"""Embeddings using LangChain HuggingFaceInferenceAPIEmbeddings."""

import os
import asyncio
import time
from typing import List, Dict
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings


class BGEEmbedder:
    """
    Generate embeddings using BAAI/bge-m3 via LangChain embedding interface.
    Dimension: 1024
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize embedder with HuggingFace API key
        
        Args:
            api_key: HuggingFace API key (defaults to env var)
        """
        self.api_key = api_key or os.getenv('HUGGINGFACE_API_KEY')
        if not self.api_key:
            raise ValueError("HuggingFace API key not found")

        self.model_id = "BAAI/bge-m3"
        self.embeddings = HuggingFaceInferenceAPIEmbeddings(
            api_key=self.api_key,
            model_name=self.model_id,
        )

    def _embed_documents_with_retry(self, texts: List[str], retries: int = 3) -> List[List[float]]:
        """Run batched embedding with retry for transient network/API issues."""
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                return self.embeddings.embed_documents(texts)
            except Exception as e:
                last_error = e
                if attempt < retries:
                    time.sleep(0.8 * attempt)
        raise last_error

    def _embed_query_with_retry(self, text: str, retries: int = 3) -> List[float]:
        """Run single-text embedding with retry for transient network/API issues."""
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                return self.embeddings.embed_query(text)
            except Exception as e:
                last_error = e
                if attempt < retries:
                    time.sleep(0.8 * attempt)
        raise last_error
        
    async def embed_batch_async(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """
        Embed a batch of texts using HuggingFace InferenceClient
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to embed per API call
            
        Returns:
            List of embedding vectors (1024-dim each)
        """
        print(f"[Embedder] Embedding {len(texts)} texts in batches of {batch_size}")

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            print(f"[Embedder] Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")

            try:
                embeddings = await asyncio.to_thread(self._embed_documents_with_retry, batch)

                # Some providers may return fewer vectors than inputs for batched calls.
                # Guarantee 1:1 alignment with input texts.
                if not isinstance(embeddings, list):
                    embeddings = []

                if len(embeddings) != len(batch):
                    print(
                        f"[Embedder] Batch size mismatch (expected {len(batch)}, got {len(embeddings)}), "
                        "falling back to per-text embedding"
                    )
                    recovered = []
                    for text in batch:
                        try:
                            recovered.append(await asyncio.to_thread(self._embed_query_with_retry, text))
                        except Exception as inner_e:
                            print(f"[Embedder] Error embedding text in fallback: {inner_e}")
                            recovered.append([0.0] * 1024)
                    embeddings = recovered

                all_embeddings.extend(embeddings)

                if i + batch_size < len(texts):
                    await asyncio.sleep(0.5)

            except Exception as e:
                print(f"[Embedder] Error embedding batch {i//batch_size + 1}: {e}")
                # Return zero vectors for failed batches
                all_embeddings.extend([[0.0] * 1024 for _ in batch])

        print(f"[Embedder] Successfully embedded {len(all_embeddings)} texts")
        return all_embeddings
    
    def embed_batch(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """
        Synchronous wrapper for embed_batch_async
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts per API call
            
        Returns:
            List of embedding vectors
        """
        return asyncio.run(self.embed_batch_async(texts, batch_size))
    
    async def embed_single_async(self, text: str) -> List[float]:
        """
        Embed a single text string asynchronously
        
        Args:
            text: Text to embed
            
        Returns:
            1024-dimensional embedding vector
        """
        try:
            return await asyncio.to_thread(self._embed_query_with_retry, text)
        except Exception as e:
            print(f"[Embedder] Error embedding query: {e}")
            return [0.0] * 1024
    
    def embed_single(self, text: str) -> List[float]:
        """
        Synchronous wrapper for embed_single_async
        
        Args:
            text: Text to embed
            
        Returns:
            1024-dimensional embedding vector
        """
        return asyncio.run(self.embed_single_async(text))
    
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Embed a list of chunk dictionaries (adds 'vector' field)
        
        Args:
            chunks: List of chunk dicts with 'chunk_text' field
            
        Returns:
            Same chunks with 'vector' field added
        """
        texts = [chunk['chunk_text'] for chunk in chunks]
        vectors = self.embed_batch(texts)
        
        for chunk, vector in zip(chunks, vectors):
            chunk['vector'] = vector
        
        return chunks


def embed_chunks(chunks: List[Dict], api_key: str = None) -> List[Dict]:
    """
    Main entry point for embedding chunks
    
    Args:
        chunks: List of chunk dictionaries
        api_key: Optional HuggingFace API key
        
    Returns:
        Chunks with 'vector' field added
    """
    embedder = BGEEmbedder(api_key)
    return embedder.embed_chunks(chunks)


async def embed_query(query: str, api_key: str = None) -> List[float]:
    """
    Embed a single query string (for retrieval)
    
    Args:
        query: Query text
        api_key: Optional HuggingFace API key
        
    Returns:
        1024-dimensional embedding vector
    """
    embedder = BGEEmbedder(api_key)
    return await embedder.embed_single_async(query)
