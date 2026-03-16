"""
LLM Generation using LangChain ChatGroq
Generates grounded responses based on retrieved context
Model: Llama 3.1 8B
"""

import os
from typing import List, Dict, Tuple
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage


class GroqLLM:
    """
    Generate responses using LangChain ChatGroq with Llama 3.1 8B
    Implements grounded RAG with citations
    """
    
    def __init__(
        self,
        api_key: str = None,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.1
    ):
        """
        Initialize Groq LLM client wrapper
        
        Args:
            api_key: Groq API key (defaults to env var)
            model: Model to use
            temperature: Generation temperature (low for factual responses)
        """
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("Groq API key not found")
        
        self.client = ChatGroq(
            api_key=self.api_key,
            model=model,
            temperature=temperature,
        )
        self.model = model
        self.temperature = temperature
        
        # System prompt for grounded RAG
        self.system_prompt = """You are an internal document assistant. Answer ONLY using the provided document excerpts. 
For every claim include [Source: DocumentName, Page X]. 
If the answer is not in the provided context respond with: 
"I could not find relevant information in the available documents."
Be concise and factual. Do not make up information."""
    
    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict],
        max_tokens: int = 1000
    ):
        """
        Generate an answer to the query based on context (streaming)
        
        Args:
            query: User query
            context_chunks: List of retrieved chunks with metadata
            max_tokens: Maximum tokens in response
            
        Returns:
            Stream iterator that yields response chunks
        """
        print(f"[LLM] Generating answer for query: {query}")
        
        if not context_chunks:
            # Return a mock stream with empty message for no context
            def empty_stream():
                # Create a mock chunk with the "not found" message
                class MockDelta:
                    def __init__(self):
                        self.content = "I could not find relevant information in the available documents."
                
                class MockChoice:
                    def __init__(self):
                        self.delta = MockDelta()
                
                class MockChunk:
                    def __init__(self):
                        self.choices = [MockChoice()]
                
                yield MockChunk()
            
            return empty_stream()
        
        # Build context string from chunks
        context = self._build_context(context_chunks)
        
        # Build user prompt
        user_prompt = f"""Context from documents:
{context}

Question: {query}

Answer (with citations):"""
        
        try:
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=user_prompt),
            ]

            lc_stream = self.client.stream(messages, max_tokens=max_tokens)

            # Adapt LangChain chunks to the API's existing chunk access pattern.
            def adapted_stream():
                for lc_chunk in lc_stream:
                    content = getattr(lc_chunk, "content", None)
                    if isinstance(content, list):
                        content = "".join(str(part) for part in content)

                    class MockDelta:
                        def __init__(self, c):
                            self.content = c

                    class MockChoice:
                        def __init__(self, c):
                            self.delta = MockDelta(c)

                    class MockChunk:
                        def __init__(self, c):
                            self.choices = [MockChoice(c)]

                    yield MockChunk(content or "")

            return adapted_stream()
            
        except Exception as e:
            print(f"[LLM] Error generating answer: {e}")
            # Return mock error stream
            def error_stream():
                class MockDelta:
                    def __init__(self):
                        self.content = "An error occurred while generating the answer."
                
                class MockChoice:
                    def __init__(self):
                        self.delta = MockDelta()
                
                class MockChunk:
                    def __init__(self):
                        self.choices = [MockChoice()]
                
                yield MockChunk()
            
            return error_stream()
    
    def generate_answer_complete(
        self,
        query: str,
        context_chunks: List[Dict],
        max_tokens: int = 1000
    ) -> Tuple[str, float]:
        """
        Generate a complete answer (non-streaming) with confidence score
        
        Args:
            query: User query
            context_chunks: List of retrieved chunks with metadata
            max_tokens: Maximum tokens in response
            
        Returns:
            Tuple of (answer, confidence_score)
        """
        print(f"[LLM] Generating complete answer for query: {query}")
        
        if not context_chunks:
            return "I could not find relevant information in the available documents.", 0.0
        
        # Build context string from chunks
        context = self._build_context(context_chunks)
        
        # Build user prompt
        user_prompt = f"""Context from documents:
{context}

Question: {query}

Answer (with citations):"""
        
        try:
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=user_prompt),
            ]

            response = self.client.invoke(messages, max_tokens=max_tokens)
            answer = (response.content or "").strip()
            
            # Calculate confidence score
            confidence = self._calculate_confidence(answer, context_chunks)
            
            print(f"[LLM] Generated answer with confidence: {confidence:.2f}")
            return answer, confidence
            
        except Exception as e:
            print(f"[LLM] Error generating answer: {e}")
            return "An error occurred while generating the answer.", 0.0
    
    def _build_context(self, chunks: List[Dict]) -> str:
        """
        Build context string from chunks with source information
        
        Args:
            chunks: List of chunks with metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, chunk in enumerate(chunks, start=1):
            metadata = chunk.get('metadata', {})
            doc_name = metadata.get('doc_name', 'Unknown')
            page = metadata.get('page', 0)
            section_title = metadata.get('section_title', '')
            chunk_text = metadata.get('chunk_text', '')
            
            # Format: [Source X: DocName, Page Y, Section Z]
            source_info = f"[Source {i}: {doc_name}, Page {page}"
            if section_title:
                source_info += f", {section_title}"
            source_info += "]"
            
            context_parts.append(f"{source_info}\n{chunk_text}\n")
        
        return "\n---\n".join(context_parts)
    
    def _calculate_confidence(self, answer: str, chunks: List[Dict]) -> float:
        """
        Calculate confidence score for the answer
        
        Args:
            answer: Generated answer
            chunks: Context chunks used
            
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.5  # Base confidence
        
        # Check if answer indicates uncertainty
        uncertainty_phrases = [
            "could not find",
            "no information",
            "not mentioned",
            "unclear",
            "don't know"
        ]
        
        if any(phrase in answer.lower() for phrase in uncertainty_phrases):
            confidence = 0.2
            return confidence
        
        # Check for citations
        citation_count = answer.count('[Source')
        if citation_count > 0:
            confidence += 0.2
        
        # Check answer length (too short might indicate poor quality)
        if len(answer.split()) > 20:
            confidence += 0.1
        
        # Use relevance scores from chunks if available
        if chunks:
            avg_relevance = sum(
                c.get('relevance_score', c.get('score', 0.5))
                for c in chunks
            ) / len(chunks)
            confidence += avg_relevance * 0.2
        
        # Cap at 1.0
        return min(confidence, 1.0)
    
    async def generate_answer_async(
        self,
        query: str,
        context_chunks: List[Dict],
        max_tokens: int = 1000
    ) -> Tuple[str, float]:
        """
        Async wrapper for generate_answer_complete (returns full answer)
        Note: Groq client is synchronous
        
        Args:
            query: User query
            context_chunks: Retrieved chunks
            max_tokens: Max response tokens
            
        Returns:
            Tuple of (answer, confidence)
        """
        # Groq client is sync, but we provide async wrapper for consistency
        return self.generate_answer_complete(query, context_chunks, max_tokens)


def generate_answer(
    query: str,
    context_chunks: List[Dict],
    api_key: str = None,
    max_tokens: int = 1000
):
    """
    Main entry point for answer generation (streaming)
    
    Args:
        query: User query
        context_chunks: Retrieved and reranked chunks
        api_key: Optional Groq API key
        max_tokens: Maximum tokens in response
        
    Returns:
        Stream iterator for response chunks
    """
    llm = GroqLLM(api_key=api_key)
    return llm.generate_answer(query, context_chunks, max_tokens)


def generate_answer_complete(
    query: str,
    context_chunks: List[Dict],
    api_key: str = None,
    max_tokens: int = 1000
) -> Tuple[str, float]:
    """
    Main entry point for complete answer generation (non-streaming)
    
    Args:
        query: User query
        context_chunks: Retrieved and reranked chunks
        api_key: Optional Groq API key
        max_tokens: Maximum tokens in response
        
    Returns:
        Tuple of (answer, confidence_score)
    """
    llm = GroqLLM(api_key=api_key)
    return llm.generate_answer_complete(query, context_chunks, max_tokens)
