"""
Query Rewriter using Groq API
Generates alternative phrasings of user queries for better retrieval
"""

import os
from typing import List
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage


class QueryRewriter:
    """
    Rewrite user queries into multiple phrasings using Groq API
    Model: Llama 3.1 8B
    """
    
    def __init__(self, api_key: str = None, model: str = "llama-3.1-8b-instant"):
        """
        Initialize query rewriter
        
        Args:
            api_key: Groq API key (defaults to env var)
            model: Model to use for rewriting
        """
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("Groq API key not found")
        
        self.client = ChatGroq(
            api_key=self.api_key,
            model=model,
            temperature=0.7,
        )
        self.model = model
    
    async def rewrite_query_async(self, query: str, num_variants: int = 2) -> List[str]:
        """
        Generate alternative phrasings of a query asynchronously
        
        Args:
            query: Original user query
            num_variants: Number of alternative phrasings to generate
            
        Returns:
            List of query variants (including original)
        """
        print(f"[QueryRewriter] Rewriting query: {query}")
        
        system_prompt = """You are a query rewriter. Given a user question, generate alternative phrasings that preserve the original meaning but use different words.
Return ONLY the alternative phrasings, one per line, without numbering or explanations."""
        
        user_prompt = f"""Original question: {query}

Generate {num_variants} alternative phrasings of this question."""
        
        try:
            response = self.client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ], max_tokens=300)

            content = (response.content or "").strip()
            
            # Parse variants (one per line)
            variants = [line.strip() for line in content.split('\n') if line.strip()]
            
            # Remove numbering if present (1., 2., etc.)
            variants = [self._remove_numbering(v) for v in variants]
            
            # Include original query
            all_queries = [query] + variants[:num_variants]
            
            print(f"[QueryRewriter] Generated {len(all_queries)} query variants")
            return all_queries
            
        except Exception as e:
            print(f"[QueryRewriter] Error rewriting query: {e}")
            # Return original query if rewriting fails
            return [query]
    
    def rewrite_query(self, query: str, num_variants: int = 2) -> List[str]:
        """
        Synchronous wrapper for rewrite_query_async
        
        Args:
            query: Original user query
            num_variants: Number of alternative phrasings
            
        Returns:
            List of query variants
        """
        # Groq client is synchronous by default, so we don't need asyncio here
        print(f"[QueryRewriter] Rewriting query: {query}")
        
        system_prompt = """You are a query rewriter. Given a user question, generate alternative phrasings that preserve the original meaning but use different words.
Return ONLY the alternative phrasings, one per line, without numbering or explanations."""
        
        user_prompt = f"""Original question: {query}

Generate {num_variants} alternative phrasings of this question."""
        
        try:
            response = self.client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ], max_tokens=300)

            content = (response.content or "").strip()
            
            # Parse variants (one per line)
            variants = [line.strip() for line in content.split('\n') if line.strip()]
            
            # Remove numbering if present
            variants = [self._remove_numbering(v) for v in variants]
            
            # Include original query
            all_queries = [query] + variants[:num_variants]
            
            print(f"[QueryRewriter] Generated {len(all_queries)} query variants")
            return all_queries
            
        except Exception as e:
            print(f"[QueryRewriter] Error rewriting query: {e}")
            return [query]
    
    def _remove_numbering(self, text: str) -> str:
        """Remove numbering from text (e.g., '1. ' or '- ')"""
        import re
        # Remove leading numbering patterns
        text = re.sub(r'^\d+[\.\)]\s*', '', text)
        text = re.sub(r'^[\-\*]\s*', '', text)
        return text.strip()


def rewrite_query(query: str, num_variants: int = 2, api_key: str = None) -> List[str]:
    """
    Main entry point for query rewriting
    
    Args:
        query: Original user query
        num_variants: Number of alternative phrasings
        api_key: Optional Groq API key
        
    Returns:
        List of query variants (including original)
    """
    rewriter = QueryRewriter(api_key=api_key)
    return rewriter.rewrite_query(query, num_variants)
