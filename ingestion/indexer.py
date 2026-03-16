"""
Pinecone Vector Database Indexer
Upserts child chunks with metadata to Pinecone index
"""

import os
from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec
import time
from langchain_pinecone import PineconeVectorStore

from ingestion.embedder import BGEEmbedder


class PineconeIndexer:
    """
    Manage Pinecone vector database operations
    Index: rag-internal-docs
    Dimension: 1024 (BGE-M3)
    Metric: cosine
    """
    
    def __init__(
        self,
        api_key: str = None,
        index_name: str = None,
        cloud: str = "aws",
        region: str = "us-east-1"
    ):
        """
        Initialize Pinecone client
        
        Args:
            api_key: Pinecone API key (defaults to env var)
            index_name: Index name (defaults to env var or 'rag-internal-docs')
            cloud: Cloud provider (aws, gcp, azure)
            region: Region for index
        """
        self.api_key = api_key or os.getenv('PINECONE_API_KEY')
        if not self.api_key:
            raise ValueError("Pinecone API key not found")
        
        self.index_name = index_name or os.getenv('PINECONE_INDEX_NAME', 'rag-internal-docs')
        self.cloud = cloud
        self.region = region
        self.dimension = 1024
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.api_key)

        # Get or create index
        self.index = self._get_or_create_index()

        # LangChain embedding and vector store wrapper
        self.embedding = BGEEmbedder().embeddings
        self.vector_store = PineconeVectorStore(
            index=self.index,
            embedding=self.embedding,
            text_key="chunk_text",
        )
        
    def _get_or_create_index(self):
        """Get existing index or create new one"""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"[Indexer] Creating new Pinecone index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud=self.cloud,
                    region=self.region
                )
            )
            # Wait for index to be ready
            print("[Indexer] Waiting for index to be ready...")
            time.sleep(10)
        else:
            print(f"[Indexer] Using existing index: {self.index_name}")
        
        return self.pc.Index(self.index_name)
    
    def upsert_chunks(self, chunks: List[Dict], batch_size: int = 100) -> int:
        """
        Upsert child chunks to Pinecone
        
        Args:
            chunks: List of chunks with 'vector' field and metadata
            batch_size: Number of vectors to upsert per batch
            
        Returns:
            Number of vectors upserted
        """
        print(f"[Indexer] Upserting {len(chunks)} chunks to Pinecone")
        
        vectors_to_upsert = []
        
        for chunk in chunks:
            vector_id = chunk['chunk_id']
            vector = chunk.get('vector')

            if not vector:
                print(f"[Indexer] Missing vector for chunk {vector_id}, skipping")
                continue
            
            # Metadata (Pinecone has size limits, so keep it concise)
            metadata = {
                'chunk_id': vector_id,
                'doc_name': chunk['doc_name'],
                'page': chunk['page'],
                'section_title': chunk['section_title'][:200],  # Truncate long titles
                'parent_id': chunk['parent_id'],
                'role_access': chunk['role_access'],
                'chunk_index': chunk['chunk_index'],
                'chunk_text': chunk['chunk_text'][:500]  # Store preview (first 500 chars)
            }
            
            vectors_to_upsert.append((vector_id, vector, metadata))
        
        # Upsert in batches
        total_upserted = 0
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i+batch_size]
            
            try:
                # Use vector store's backing index for stable precomputed-vector upsert.
                self.vector_store._index.upsert(vectors=batch)
                total_upserted += len(batch)
                print(f"[Indexer] Upserted batch {i//batch_size + 1}/{(len(vectors_to_upsert)-1)//batch_size + 1}")
            except Exception as e:
                print(f"[Indexer] Error upserting batch {i//batch_size + 1}: {e}")
        
        print(f"[Indexer] Successfully upserted {total_upserted} vectors")
        return total_upserted
    
    def delete_by_doc_name(self, doc_name: str) -> bool:
        """
        Delete all chunks for a specific document (for updates)
        
        Args:
            doc_name: Document name to delete
            
        Returns:
            True if successful
        """
        print(f"[Indexer] Deleting all chunks for document: {doc_name}")
        
        try:
            self.vector_store.delete(filter={'doc_name': {'$eq': doc_name}})
            print(f"[Indexer] Deleted chunks for document: {doc_name}")
            
            return True
            
        except Exception as e:
            print(f"[Indexer] Error deleting document {doc_name}: {e}")
            return False
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the index"""
        try:
            stats = self.index.describe_index_stats()
            return {
                'total_vectors': stats.total_vector_count,
                'dimension': stats.dimension,
                'namespaces': stats.namespaces
            }
        except Exception as e:
            print(f"[Indexer] Error getting stats: {e}")
            return {}
    
    def query_similar(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filter_dict: Dict = None,
        include_metadata: bool = True
    ) -> List[Dict]:
        """
        Query similar vectors from Pinecone
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_dict: Metadata filter (e.g., {'role_access': 'admin'})
            include_metadata: Whether to include metadata in results
            
        Returns:
            List of matches with scores and metadata
        """
        try:
            docs_with_scores = self.vector_store.similarity_search_by_vector_with_score(
                embedding=query_vector,
                k=top_k,
                filter=filter_dict,
            )

            matches = []
            for doc, score in docs_with_scores:
                metadata = dict(doc.metadata or {}) if include_metadata else {}
                matches.append({
                    'id': metadata.get('id', metadata.get('chunk_id', '')),
                    'score': float(score),
                    'metadata': metadata
                })

            # Fill IDs from metadata fallback if not available.
            for idx, match in enumerate(matches):
                if not match['id']:
                    match['id'] = match['metadata'].get('parent_id', f"result-{idx}")

            return matches
            
        except Exception as e:
            print(f"[Indexer] Error querying Pinecone: {e}")
            return []


def upsert_to_pinecone(chunks: List[Dict], api_key: str = None) -> int:
    """
    Main entry point for upserting chunks to Pinecone
    
    Args:
        chunks: List of chunks with vectors and metadata
        api_key: Optional Pinecone API key
        
    Returns:
        Number of vectors upserted
    """
    indexer = PineconeIndexer(api_key=api_key)
    return indexer.upsert_chunks(chunks)


def delete_document_from_index(doc_name: str, api_key: str = None) -> bool:
    """
    Delete all chunks for a document from Pinecone
    
    Args:
        doc_name: Document name
        api_key: Optional Pinecone API key
        
    Returns:
        True if successful
    """
    indexer = PineconeIndexer(api_key=api_key)
    return indexer.delete_by_doc_name(doc_name)
