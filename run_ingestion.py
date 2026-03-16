"""
RAG Ingestion Pipeline Entry Point
Processes all PDFs in data/documents/ folder and indexes them
Supports incremental updates using SHA-256 hash tracking
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

# Import ingestion modules
from ingestion.parser import parse_document
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_chunks
from ingestion.indexer import upsert_to_pinecone, delete_document_from_index

# Load environment variables
load_dotenv()


class IngestionPipeline:
    """
    Main ingestion pipeline for processing documents
    Handles: parsing, chunking, embedding, and indexing
    """
    
    def __init__(
        self,
        documents_dir: str = "data/documents",
        parents_file: str = "data/parents.json",
        hashes_file: str = "data/hashes.json"
    ):
        """
        Initialize ingestion pipeline
        
        Args:
            documents_dir: Directory containing PDF files
            parents_file: JSON file to store parent sections
            hashes_file: JSON file to track document hashes
        """
        self.documents_dir = Path(documents_dir)
        self.parents_file = Path(parents_file)
        self.hashes_file = Path(hashes_file)
        
        # Load existing hashes
        self.document_hashes = self._load_hashes()
        
        # Load existing parents
        self.parents = self._load_parents()
    
    def _load_hashes(self) -> Dict[str, str]:
        """Load document hashes from file"""
        if self.hashes_file.exists():
            with open(self.hashes_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_hashes(self):
        """Save document hashes to file"""
        with open(self.hashes_file, 'w', encoding='utf-8') as f:
            json.dump(self.document_hashes, indent=2, fp=f)
    
    def _load_parents(self) -> Dict:
        """Load parent sections from file"""
        if self.parents_file.exists():
            with open(self.parents_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_parents(self):
        """Save parent sections to file"""
        with open(self.parents_file, 'w', encoding='utf-8') as f:
            json.dump(self.parents, indent=2, fp=f)
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """
        Compute SHA-256 hash of a file
        
        Args:
            file_path: Path to file
            
        Returns:
            Hex digest of SHA-256 hash
        """
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def _has_document_changed(self, doc_name: str, file_path: Path) -> bool:
        """
        Check if document has changed since last ingestion
        Also checks if parents exist (handles crash recovery)
        
        Args:
            doc_name: Document name
            file_path: Path to document
            
        Returns:
            True if document is new, changed, or missing parents
        """
        current_hash = self._compute_file_hash(file_path)
        old_hash = self.document_hashes.get(doc_name)
        
        # Check if any parents exist for this document
        has_parents = any(p.get('doc_name') == doc_name for p in self.parents.values())
        
        if old_hash != current_hash:
            print(f"[Ingestion] Document {doc_name} has changed or is new")
            self.document_hashes[doc_name] = current_hash
            return True
        
        if not has_parents:
            print(f"[Ingestion] Document {doc_name} missing parents, reprocessing")
            return True
        
        print(f"[Ingestion] Document {doc_name} unchanged, skipping")
        return False
    
    def process_document(
        self,
        pdf_path: Path,
        role_access: str = "all",
        force_reprocess: bool = False
    ) -> bool:
        """
        Process a single PDF document through the pipeline
        
        Args:
            pdf_path: Path to PDF file
            role_access: Access control level
            force_reprocess: Force reprocessing even if unchanged
            
        Returns:
            True if successfully processed
        """
        doc_name = pdf_path.stem
        
        print(f"\n{'='*60}")
        print(f"[Ingestion] Processing: {doc_name}")
        print(f"{'='*60}")
        
        # Check if document has changed
        if not force_reprocess and not self._has_document_changed(doc_name, pdf_path):
            return True
        
        try:
            # Step 1: Parse PDF (OCR + PyMuPDF)
            print(f"[Ingestion] Step 1/5: Parsing PDF...")
            text_blocks, tables = parse_document(str(pdf_path))
            
            # Step 2: Chunk document (section-aware parent-child)
            print(f"[Ingestion] Step 2/5: Chunking document...")
            parents, child_chunks = chunk_document(
                text_blocks=text_blocks,
                tables=tables,
                doc_name=doc_name,
                role_access=role_access
            )
            
            # Save parents to JSON
            for parent in parents:
                self.parents[parent['parent_id']] = parent
            
            # Step 3: Embed child chunks
            print(f"[Ingestion] Step 3/5: Embedding chunks...")
            child_chunks = embed_chunks(child_chunks)

            # Validate embeddings before mutating the index.
            valid_vectors = 0
            for chunk in child_chunks:
                vector = chunk.get('vector', [])
                if isinstance(vector, list) and any(v != 0.0 for v in vector):
                    valid_vectors += 1

            if valid_vectors < len(child_chunks):
                raise RuntimeError(
                    f"Embedding failed for {len(child_chunks) - valid_vectors}/{len(child_chunks)} chunks. "
                    "Aborting before index mutation."
                )
            
            # Step 4: Delete old chunks from Pinecone (if exists)
            print(f"[Ingestion] Step 4/5: Removing old chunks from index...")
            delete_document_from_index(doc_name)
            
            # Step 5: Upsert new chunks to Pinecone
            print(f"[Ingestion] Step 5/5: Upserting to Pinecone...")
            upserted = upsert_to_pinecone(child_chunks)
            if upserted < len(child_chunks):
                raise RuntimeError(
                    f"Upsert incomplete: {upserted}/{len(child_chunks)} vectors indexed."
                )
            
            # Save parents and hashes immediately after successful processing
            self._save_parents()
            self._save_hashes()
            
            print(f"[Ingestion] ✓ Successfully processed {doc_name}")
            return True
            
        except Exception as e:
            print(f"[Ingestion] ✗ Error processing {doc_name}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def process_all_documents(self, force_reprocess: bool = False):
        """
        Process all documents (PDF and Word) in the documents directory
        
        Args:
            force_reprocess: Force reprocessing all documents
        """
        print(f"\n{'#'*60}")
        print(f"# RAG INGESTION PIPELINE")
        print(f"{'#'*60}\n")
        
        # Find all PDF and Word files
        pdf_files = list(self.documents_dir.glob("*.pdf"))
        docx_files = list(self.documents_dir.glob("*.docx"))
        doc_files = list(self.documents_dir.glob("*.doc"))
        
        all_files = pdf_files + docx_files + doc_files
        
        if not all_files:
            print(f"[Ingestion] No documents found in {self.documents_dir}")
            print(f"[Ingestion] Supported formats: PDF (.pdf), Word (.docx, .doc)")
            return
        
        print(f"[Ingestion] Found {len(all_files)} documents:")
        print(f"  - PDFs: {len(pdf_files)}")
        print(f"  - Word documents: {len(docx_files) + len(doc_files)}")
        
        # Process each document
        success_count = 0
        failed_count = 0
        
        for file_path in all_files:
            success = self.process_document(file_path, force_reprocess=force_reprocess)
            if success:
                success_count += 1
            else:
                failed_count += 1
        
        # Save updated hashes and parents
        self._save_hashes()
        self._save_parents()
        
        print(f"\n{'='*60}")
        print(f"[Ingestion] Pipeline complete!")
        print(f"[Ingestion] Successful: {success_count}")
        print(f"[Ingestion] Failed: {failed_count}")
        print(f"[Ingestion] Total parents stored: {len(self.parents)}")
        print(f"{'='*60}\n")


def main():
    """Main entry point for ingestion pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline")
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force reprocessing all documents (ignore hashes)'
    )
    parser.add_argument(
        '--document',
        type=str,
        help='Process specific document (filename without path)'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = IngestionPipeline()
    
    if args.document:
        # Process single document
        doc_path = pipeline.documents_dir / args.document
        if not doc_path.exists():
            print(f"[Error] Document not found: {doc_path}")
            return
        
        pipeline.process_document(doc_path, force_reprocess=args.force)
        pipeline._save_hashes()
        pipeline._save_parents()
    else:
        # Process all documents
        pipeline.process_all_documents(force_reprocess=args.force)


if __name__ == "__main__":
    main()
