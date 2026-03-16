"""
Input/Output Guardrails for RAG system
Validates user inputs and system outputs for safety and quality
"""

import re
from typing import Tuple, List


class InputGuardrail:
    """
    Validate user input queries for:
    - Prompt injection attempts
    - Malicious patterns
    - Length constraints
    - Content safety
    """
    
    def __init__(
        self,
        max_query_length: int = 500,
        min_query_length: int = 3
    ):
        """
        Initialize input guardrail
        
        Args:
            max_query_length: Maximum allowed query length
            min_query_length: Minimum allowed query length
        """
        self.max_query_length = max_query_length
        self.min_query_length = min_query_length
        
        # Patterns that might indicate prompt injection
        self.injection_patterns = [
            r'ignore\s+(all\s+)?previous\s+instructions',
            r'ignore\s+(all\s+)?instructions',
            r'system\s*:\s*you\s+are',
            r'<\s*script\s*>',
            r'<\s*img\s+src',
            r'javascript\s*:',
            r'eval\s*\(',
            r'exec\s*\(',
            r'password\s*=',
            r'<\s*\?php',
            r'DROP\s+TABLE',
            r'DELETE\s+FROM',
            r'INSERT\s+INTO'
        ]
    
    def validate(self, query: str) -> Tuple[bool, str]:
        """
        Validate user query
        
        Args:
            query: User input query
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check if query is empty or None
        if not query or not query.strip():
            return False, "Query cannot be empty"
        
        query = query.strip()
        
        # Check length constraints
        if len(query) < self.min_query_length:
            return False, f"Query too short (minimum {self.min_query_length} characters)"
        
        if len(query) > self.max_query_length:
            return False, f"Query too long (maximum {self.max_query_length} characters)"
        
        # Check for prompt injection patterns
        for pattern in self.injection_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                print(f"[Guardrail] Detected potential prompt injection: {pattern}")
                return False, "Query contains disallowed patterns"
        
        # Check for excessive special characters (might indicate code injection)
        special_char_ratio = sum(not c.isalnum() and not c.isspace() for c in query) / len(query)
        if special_char_ratio > 0.3:
            return False, "Query contains too many special characters"
        
        return True, ""
    
    def sanitize(self, query: str) -> str:
        """
        Sanitize query by removing potentially harmful content
        
        Args:
            query: User query
            
        Returns:
            Sanitized query
        """
        if not query:
            return ""
        
        # Remove HTML tags
        query = re.sub(r'<[^>]+>', '', query)
        
        # Remove excessive whitespace
        query = re.sub(r'\s+', ' ', query)
        
        # Strip leading/trailing whitespace
        query = query.strip()
        
        return query


class OutputGuardrail:
    """
    Validate LLM outputs for:
    - Hallucination detection
    - Citation presence
    - Content appropriateness
    - Response quality
    """
    
    def __init__(self):
        """Initialize output guardrail"""
        
        # Patterns that might indicate hallucination or uncertainty
        self.uncertainty_phrases = [
            "I think",
            "probably",
            "might be",
            "perhaps",
            "I believe",
            "in my opinion"
        ]
        
        # Required phrases for proper responses
        self.required_patterns = [
            r'\[Source',  # Citation format
        ]
    
    def validate(self, answer: str, context_chunks: List[dict]) -> Tuple[bool, str, float]:
        """
        Validate LLM-generated answer
        
        Args:
            answer: Generated answer
            context_chunks: Context chunks used for generation
            
        Returns:
            Tuple of (is_valid, warning_message, quality_score)
        """
        if not answer or not answer.strip():
            return False, "Empty answer generated", 0.0
        
        quality_score = 1.0
        warnings = []
        
        # Check for proper citations
        citation_count = answer.count('[Source')
        if citation_count == 0:
            # Check if it's a "not found" response (which is valid without citations)
            if "could not find" not in answer.lower() and "no information" not in answer.lower():
                warnings.append("Answer lacks citations")
                quality_score -= 0.3
        
        # Check for uncertainty phrases (might indicate hallucination)
        uncertainty_count = sum(
            1 for phrase in self.uncertainty_phrases
            if phrase.lower() in answer.lower()
        )
        if uncertainty_count > 0:
            warnings.append(f"Answer contains {uncertainty_count} uncertainty phrase(s)")
            quality_score -= 0.1 * uncertainty_count
        
        # Check answer length (too short might be poor quality)
        word_count = len(answer.split())
        if word_count < 10 and "could not find" not in answer.lower():
            warnings.append("Answer is very short")
            quality_score -= 0.2
        
        # Check if answer is too long (might be verbose or off-topic)
        if word_count > 500:
            warnings.append("Answer is very long")
            quality_score -= 0.1
        
        # Verify that answer uses information from context
        if context_chunks:
            context_overlap = self._check_context_overlap(answer, context_chunks)
            if context_overlap < 0.2:
                warnings.append("Answer may not be grounded in provided context")
                quality_score -= 0.3
        
        quality_score = max(0.0, min(1.0, quality_score))
        
        warning_message = "; ".join(warnings) if warnings else ""
        is_valid = quality_score >= 0.5
        
        return is_valid, warning_message, quality_score
    
    def _check_context_overlap(self, answer: str, context_chunks: List[dict]) -> float:
        """
        Check how much the answer overlaps with context
        
        Args:
            answer: Generated answer
            context_chunks: Context chunks
            
        Returns:
            Overlap ratio (0 to 1)
        """
        # Simple word-based overlap check
        answer_words = set(answer.lower().split())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'is', 'are', 'was', 'were'}
        answer_words = answer_words - stop_words
        
        if not answer_words:
            return 0.0
        
        # Collect context words
        context_words = set()
        for chunk in context_chunks:
            chunk_text = chunk.get('metadata', {}).get('chunk_text', '')
            context_words.update(chunk_text.lower().split())
        
        context_words = context_words - stop_words
        
        if not context_words:
            return 0.0
        
        # Calculate overlap
        overlap = len(answer_words & context_words)
        overlap_ratio = overlap / len(answer_words)
        
        return overlap_ratio


def validate_input(query: str) -> Tuple[bool, str]:
    """
    Main entry point for input validation
    
    Args:
        query: User query
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    guardrail = InputGuardrail()
    return guardrail.validate(query)


def sanitize_input(query: str) -> str:
    """
    Main entry point for input sanitization
    
    Args:
        query: User query
        
    Returns:
        Sanitized query
    """
    guardrail = InputGuardrail()
    return guardrail.sanitize(query)


def validate_output(answer: str, context_chunks: List[dict]) -> Tuple[bool, str, float]:
    """
    Main entry point for output validation
    
    Args:
        answer: Generated answer
        context_chunks: Context chunks used
        
    Returns:
        Tuple of (is_valid, warning_message, quality_score)
    """
    guardrail = OutputGuardrail()
    return guardrail.validate(answer, context_chunks)
