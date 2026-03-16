"""
Custom Section-Aware Parent-Child Chunking Strategy
No libraries - built from scratch according to spec
"""

import tiktoken
import re
from typing import List, Dict, Tuple
from uuid import uuid4


class SectionAwareChunker:
    """
    Custom chunker that:
    1. Detects section headings by font size (> 14 = heading)
    2. Creates parent nodes for each section
    3. Splits parents into child chunks (400-600 tokens, 15% overlap)
    4. Handles special cases: tables, FAQ pairs, numbered lists
    """
    
    def __init__(
        self,
        heading_font_threshold: float = 14.0,
        min_chunk_tokens: int = 400,
        max_chunk_tokens: int = 600,
        overlap_percentage: float = 0.15
    ):
        """
        Initialize chunker with parameters
        
        Args:
            heading_font_threshold: Font size above which text is considered a heading
            min_chunk_tokens: Minimum tokens per child chunk
            max_chunk_tokens: Maximum tokens per child chunk
            overlap_percentage: Overlap between chunks (0.15 = 15%)
        """
        self.heading_font_threshold = heading_font_threshold
        self.min_chunk_tokens = min_chunk_tokens
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_percentage = overlap_percentage
        
        # Initialize tokenizer for token counting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def chunk_document(
        self,
        text_blocks: List[Dict],
        tables: List[Dict],
        doc_name: str,
        role_access: str = "all"
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Chunk a document into parent sections and child chunks
        
        Args:
            text_blocks: List of text blocks from parser with font_size and page
            tables: List of tables in markdown format
            doc_name: Name of the source document
            role_access: Access control for this document
            
        Returns:
            Tuple of (parent_sections, child_chunks)
        """
        print(f"[Chunker] Processing document: {doc_name}")
        
        # Step 1: Detect sections by font size
        sections = self._detect_sections(text_blocks, tables)
        print(f"[Chunker] Detected {len(sections)} sections")
        
        # Step 2: Create parent nodes for each section
        parents = []
        all_child_chunks = []
        
        for section in sections:
            parent_id = str(uuid4())
            
            # Create parent node
            parent = {
                'parent_id': parent_id,
                'section_title': section['title'],
                'content': section['content'],
                'page': section['page'],
                'doc_name': doc_name
            }
            parents.append(parent)
            
            # Step 3: Split parent into child chunks
            child_chunks = self._create_child_chunks(
                parent_content=section['content'],
                parent_id=parent_id,
                section_title=section['title'],
                doc_name=doc_name,
                page=section['page'],
                role_access=role_access
            )
            
            all_child_chunks.extend(child_chunks)
        
        print(f"[Chunker] Created {len(parents)} parents and {len(all_child_chunks)} children")
        return parents, all_child_chunks
    
    def _detect_sections(self, text_blocks: List[Dict], tables: List[Dict]) -> List[Dict]:
        """
        Detect sections based on font size threshold
        Handle tables in two ways:
        1. Embedded in text_blocks with is_table flag (Word documents)
        2. Separate tables list (PDF documents - legacy)
        """
        sections = []
        current_section = None
        
        # For backward compatibility with PDF documents
        # Create table_dict only if tables list is not empty and blocks don't have is_table flags
        has_embedded_tables = any(block.get('is_table', False) for block in text_blocks)
        table_dict = {}
        
        if not has_embedded_tables and tables:
            # Legacy mode: PDF documents with separate tables list
            # Group tables by page, but store as list to handle multiple tables per page
            for table in tables:
                page = table['page']
                if page not in table_dict:
                    table_dict[page] = []
                table_dict[page].append(table['markdown'])
        
        for block in text_blocks:
            # Check if this block is a table (Word document mode)
            is_table = block.get('is_table', False)
            
            if is_table:
                # Insert table directly into current section without heading detection
                if current_section:
                    current_section['content'] += '\n' + block['text'] + '\n\n'
                else:
                    # No section yet, create default section
                    current_section = {
                        'title': 'Introduction',
                        'content': block['text'] + '\n\n',
                        'page': block['page']
                    }
            else:
                # Regular text block - check font size for heading detection
                font_size = block['font_size']
                text = block['text']
                page = block['page']
                
                # Check if this is a heading
                if font_size > self.heading_font_threshold:
                    # Save previous section
                    if current_section:
                        sections.append(current_section)
                    
                    # Start new section
                    current_section = {
                        'title': text,
                        'content': text + '\n\n',
                        'page': page
                    }
                else:
                    # Add to current section
                    if current_section:
                        current_section['content'] += text + '\n'
                    else:
                        # No heading found yet, create default section
                        current_section = {
                            'title': 'Introduction',
                            'content': text + '\n',
                            'page': page
                        }
                
                # Legacy: Insert PDF tables for this page (if any)
                if page in table_dict and current_section:
                    for table_markdown in table_dict[page]:
                        current_section['content'] += '\n' + table_markdown + '\n\n'
                    del table_dict[page]  # Only insert once
        
        # Add the last section
        if current_section:
            sections.append(current_section)
        
        return sections
    
    def _create_child_chunks(
        self,
        parent_content: str,
        parent_id: str,
        section_title: str,
        doc_name: str,
        page: int,
        role_access: str
    ) -> List[Dict]:
        """
        Split parent content into child chunks with overlap
        Handles special cases: FAQs, lists, tables
        """
        # Check for special content types
        if self._is_faq_content(parent_content):
            return self._chunk_faq(parent_content, parent_id, section_title, doc_name, page, role_access)
        
        if self._is_numbered_list(parent_content):
            return self._chunk_list(parent_content, parent_id, section_title, doc_name, page, role_access)
        
        # Standard chunking
        return self._standard_chunking(parent_content, parent_id, section_title, doc_name, page, role_access)
    
    def _standard_chunking(
        self,
        parent_content: str,
        parent_id: str,
        section_title: str,
        doc_name: str,
        page: int,
        role_access: str
    ) -> List[Dict]:
        """
        Standard token-based chunking with overlap (no content type detection)
        """
        tokens = self.tokenizer.encode(parent_content)
        total_tokens = len(tokens)
        
        if total_tokens <= self.max_chunk_tokens:
            # Content fits in one chunk
            return [{
                'chunk_id': str(uuid4()),
                'parent_id': parent_id,
                'chunk_text': parent_content,
                'chunk_index': 0,
                'section_title': section_title,
                'doc_name': doc_name,
                'page': page,
                'role_access': role_access
            }]
        
        # Split into overlapping chunks
        chunks = []
        chunk_index = 0
        overlap_tokens = int(self.max_chunk_tokens * self.overlap_percentage)
        
        start_idx = 0
        while start_idx < total_tokens:
            end_idx = min(start_idx + self.max_chunk_tokens, total_tokens)
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            chunks.append({
                'chunk_id': str(uuid4()),
                'parent_id': parent_id,
                'chunk_text': chunk_text,
                'chunk_index': chunk_index,
                'section_title': section_title,
                'doc_name': doc_name,
                'page': page,
                'role_access': role_access
            })
            
            chunk_index += 1
            start_idx = end_idx - overlap_tokens
            
            # Prevent infinite loop
            if start_idx >= total_tokens - overlap_tokens:
                break
        
        return chunks
    
    def _is_faq_content(self, content: str) -> bool:
        """Check if content is FAQ format (Q: ... A: ...)"""
        faq_pattern = r'(Q:|Question:|A:|Answer:)'
        matches = re.findall(faq_pattern, content, re.IGNORECASE)
        return len(matches) >= 2
    
    def _is_numbered_list(self, content: str) -> bool:
        """Check if content is a numbered list (1. ... 2. ... 3. ...)"""
        numbered_pattern = r'^\s*\d+\.\s+'
        lines = content.split('\n')
        numbered_lines = [l for l in lines if re.match(numbered_pattern, l)]
        return len(numbered_lines) >= 3
    
    def _chunk_faq(
        self,
        content: str,
        parent_id: str,
        section_title: str,
        doc_name: str,
        page: int,
        role_access: str
    ) -> List[Dict]:
        """
        Chunk FAQ content keeping Q&A pairs together
        Each Q&A pair becomes one chunk
        """
        chunks = []
        
        # Split into Q&A pairs
        qa_pattern = r'(Q:|Question:)(.*?)(A:|Answer:)(.*?)(?=(Q:|Question:)|$)'
        matches = re.finditer(qa_pattern, content, re.IGNORECASE | re.DOTALL)
        
        chunk_index = 0
        for match in matches:
            question = match.group(2).strip()
            answer = match.group(4).strip()
            qa_text = f"Q: {question}\nA: {answer}"
            
            chunks.append({
                'chunk_id': str(uuid4()),
                'parent_id': parent_id,
                'chunk_text': qa_text,
                'chunk_index': chunk_index,
                'section_title': section_title,
                'doc_name': doc_name,
                'page': page,
                'role_access': role_access
            })
            chunk_index += 1
        
        # If no matches found, fall back to standard chunking
        if not chunks:
            chunks = self._standard_chunking(content, parent_id, section_title, doc_name, page, role_access)
        
        return chunks
    
    def _chunk_list(
        self,
        content: str,
        parent_id: str,
        section_title: str,
        doc_name: str,
        page: int,
        role_access: str
    ) -> List[Dict]:
        """
        Chunk numbered lists - keep entire list as one chunk if possible
        """
        tokens = self.tokenizer.encode(content)
        
        if len(tokens) <= self.max_chunk_tokens:
            # Keep entire list together
            return [{
                'chunk_id': str(uuid4()),
                'parent_id': parent_id,
                'chunk_text': content,
                'chunk_index': 0,
                'section_title': section_title,
                'doc_name': doc_name,
                'page': page,
                'role_access': role_access
            }]
        
        # If too long, fall back to standard chunking
        return self._standard_chunking(content, parent_id, section_title, doc_name, page, role_access)


def chunk_document(
    text_blocks: List[Dict],
    tables: List[Dict],
    doc_name: str,
    role_access: str = "all"
) -> Tuple[List[Dict], List[Dict]]:
    """
    Main entry point for chunking
    
    Args:
        text_blocks: Parsed text blocks with font metadata
        tables: Parsed tables in markdown
        doc_name: Document name
        role_access: Access control level
        
    Returns:
        Tuple of (parent_sections, child_chunks)
    """
    chunker = SectionAwareChunker()
    return chunker.chunk_document(text_blocks, tables, doc_name, role_access)
