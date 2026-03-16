"""
Document parser built on LangChain document loaders.
Supports PDF and Word files while preserving the parser output contract
expected by the custom section-aware chunker.
"""

from pathlib import Path
import re
from typing import List, Dict, Tuple

import fitz  # Kept for PDF table extraction
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader


class DocumentParser:
    """Parse PDF and Word documents into chunker-compatible block structures."""
    
    def __init__(self):
        """Initialize parser."""
        
    def parse_pdf(self, pdf_path: str) -> List[Dict]:
        """
        Parse a PDF file using LangChain's PyMuPDFLoader.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of text blocks with metadata:
            [{
                'text': str,
                'font_size': float,
                'page': int,
                'bbox': tuple  # (x0, y0, x1, y1)
            }, ...]
        """
        print(f"[Parser] Processing: {pdf_path}")

        loader = PyMuPDFLoader(pdf_path)
        pages = loader.load()
        all_blocks = []

        for i, page_doc in enumerate(pages, start=1):
            page_num = int(page_doc.metadata.get("page", i - 1)) + 1
            print(f"[Parser] Page {i}/{len(pages)}")

            for line in self._split_into_blocks(page_doc.page_content):
                all_blocks.append({
                    "text": line,
                    "font_size": self._estimate_font_size(line),
                    "page": page_num,
                    "bbox": (0, 0, 0, 0),
                })

        print(f"[Parser] Extracted {len(all_blocks)} text blocks")
        return all_blocks
    
    def detect_tables(self, pdf_path: str) -> List[Dict]:
        """
        Detect tables in PDF and convert to markdown format
        
        Returns:
            List of tables with metadata:
            [{
                'markdown': str,
                'page': int
            }, ...]
        """
        # Simple table detection - in production you might use camelot or tabula
        # For now, we'll detect tables by looking for aligned columns
        
        doc = fitz.open(pdf_path)
        tables = []
        
        for page_num, page in enumerate(doc, start=1):
            # Get tables using PyMuPDF's table detection
            try:
                tabs = page.find_tables()
                for table in tabs:
                    # Convert to markdown
                    markdown = self._table_to_markdown(table)
                    tables.append({
                        'markdown': markdown,
                        'page': page_num
                    })
            except Exception as e:
                print(f"[Parser] Table detection failed on page {page_num}: {e}")
        
        doc.close()
        return tables
    
    def _table_to_markdown(self, table) -> str:
        """Convert PyMuPDF table object to markdown format"""
        if not table or not table.extract():
            return ""
        
        rows = table.extract()
        if not rows:
            return ""
        
        # Create markdown table
        markdown_lines = []
        
        # Header row
        if rows:
            header = " | ".join(str(cell) if cell else "" for cell in rows[0])
            markdown_lines.append(f"| {header} |")
            markdown_lines.append("|" + " --- |" * len(rows[0]))
        
        # Data rows
        for row in rows[1:]:
            row_text = " | ".join(str(cell) if cell else "" for cell in row)
            markdown_lines.append(f"| {row_text} |")
        
        return "\n".join(markdown_lines)
    
    def parse_docx(self, docx_path: str) -> List[Dict]:
        """
        Parse a Word document using LangChain's Docx2txtLoader.
        
        Args:
            docx_path: Path to DOCX file
            
        Returns:
            List of blocks (text or tables) with font metadata and is_table flag
        """
        loader = Docx2txtLoader(docx_path)
        docs = loader.load()
        blocks = []

        for doc in docs:
            for paragraph in self._split_into_blocks(doc.page_content):
                is_table = self._looks_like_table(paragraph)
                blocks.append({
                    "text": paragraph,
                    "font_size": 12 if is_table else self._estimate_font_size(paragraph),
                    "page": 1,
                    "bbox": (0, 0, 0, 0),
                    "is_table": is_table,
                })
        
        print(f"[Parser] Extracted {len(blocks)} blocks (text and tables) from Word document")
        return blocks
    
    def parse_docx_tables(self, docx_path: str) -> List[Dict]:
        """
        DEPRECATED: Use parse_docx() which now returns tables in document order
        
        This method is kept for backward compatibility but returns empty list
        since tables are now included in parse_docx() output
        """
        return []
    
    def _split_into_blocks(self, text: str) -> List[str]:
        """Split loader output into clean paragraph-like blocks."""
        if not text:
            return []

        chunks = re.split(r"\n\s*\n", text)
        blocks = []
        for chunk in chunks:
            line = re.sub(r"\s+", " ", chunk).strip()
            if line:
                blocks.append(line)
        return blocks

    def _estimate_font_size(self, text: str) -> float:
        """Heuristic heading detection to preserve chunker behavior."""
        stripped = text.strip()
        if not stripped:
            return 12.0

        if len(stripped) <= 120 and stripped.isupper():
            return 16.0

        if re.match(r"^(\d+(\.\d+)*\s+)?[A-Z][^\.!?]{2,120}$", stripped):
            return 15.0

        if stripped.endswith(":") and len(stripped) <= 140:
            return 15.0

        return 12.0

    def _looks_like_table(self, text: str) -> bool:
        """Best-effort table detection from plain extracted text."""
        if "|" in text:
            return True
        if "\t" in text:
            return True
        return bool(re.search(r"\s{3,}", text))


def parse_document(file_path: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Main entry point for document parsing
    Supports both PDF and Word documents
    
    Args:
        file_path: Path to PDF or DOCX file
        
    Returns:
        Tuple of (text_blocks, tables)
    """
    parser = DocumentParser()
    file_ext = Path(file_path).suffix.lower()
    
    if file_ext == '.pdf':
        text_blocks = parser.parse_pdf(file_path)
        tables = parser.detect_tables(file_path)
    elif file_ext in ['.docx', '.doc']:
        # For Word documents, parse_docx now returns both text and tables in order
        text_blocks = parser.parse_docx(file_path)
        tables = []  # Tables are already in text_blocks with is_table flag
    else:
        raise ValueError(f"Unsupported file type: {file_ext}. Only PDF and DOCX are supported.")
    
    return text_blocks, tables
