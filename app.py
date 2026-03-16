"""
Streamlit Chat Interface for RAG System
Interactive UI for querying internal documents
"""

import streamlit as st
import requests
from typing import Dict, List, Generator
import time
import json

# API Configuration
API_BASE_URL = "http://127.0.0.1:8000"

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .citation-box {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.5rem 0;
        border-left: 3px solid #4CAF50;
    }
    .confidence-high {
        color: #4CAF50;
        font-weight: bold;
    }
    .confidence-medium {
        color: #FF9800;
        font-weight: bold;
    }
    .confidence-low {
        color: #F44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def check_api_status() -> bool:
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        print(f"[DEBUG] Health check response: {response.status_code}")
        return response.status_code == 200
    except Exception as e:
        print(f"[DEBUG] Health check failed: {e}")
        return False


def query_rag_stream(query: str, top_k: int = 5) -> Generator[Dict, None, None]:
    """Send query to RAG API and stream the response"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={"query": query, "top_k": top_k},
            headers={"Content-Type": "application/json"},
            stream=True,
            timeout=60
        )
        response.raise_for_status()
        
        # Parse Server-Sent Events (SSE) stream
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                # SSE format: "data: {json}"
                if line.startswith('data: '):
                    data_str = line[6:]  # Remove "data: " prefix
                    
                    # Check for done signal
                    if data_str.strip() == '[DONE]':
                        break
                    
                    try:
                        data = json.loads(data_str)
                        yield data
                    except json.JSONDecodeError:
                        continue
    
    except requests.exceptions.ConnectionError:
        yield {"type": "error", "message": "Cannot connect to API. Make sure the server is running."}
    except requests.exceptions.Timeout:
        yield {"type": "error", "message": "Request timed out. The query might be too complex."}
    except Exception as e:
        yield {"type": "error", "message": f"Error: {str(e)}"}


def query_rag(query: str, top_k: int = 5) -> Dict:
    """Send query to RAG API (legacy non-streaming version - kept for compatibility)"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={"query": query, "top_k": top_k},
            headers={"Content-Type": "application/json"},
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API. Make sure the server is running."}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The query might be too complex."}
    except Exception as e:
        return {"error": f"Error: {str(e)}"}


def format_confidence(confidence: float) -> str:
    """Format confidence score with color"""
    if confidence >= 0.7:
        css_class = "confidence-high"
        emoji = "🟢"
    elif confidence >= 0.4:
        css_class = "confidence-medium"
        emoji = "🟡"
    else:
        css_class = "confidence-low"
        emoji = "🔴"
    
    return f'{emoji} <span class="{css_class}">{confidence:.0%}</span>'


def display_citations(citations: List[Dict]):
    """Display citations in a formatted way"""
    if not citations:
        return
    
    st.markdown("**📎 Sources:**")
    for i, citation in enumerate(citations, 1):
        doc_name = citation.get('doc_name', 'Unknown')
        page = citation.get('page', 'N/A')
        section = citation.get('section_title', '')
        
        citation_text = f"{i}. **{doc_name}** (Page {page})"
        if section:
            citation_text += f" • _{section}_"
        
        st.markdown(f'<div class="citation-box">{citation_text}</div>', unsafe_allow_html=True)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_status" not in st.session_state:
    st.session_state.api_status = check_api_status()

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    
    # API Status
    st.subheader("API Status")
    if st.session_state.api_status:
        st.success("✅ Connected")
    else:
        st.error("❌ Disconnected")
        st.info("Start the API server:\n```\npython -m api.main\n```")
    
    if st.button("🔄 Refresh Status"):
        st.session_state.api_status = check_api_status()
        st.rerun()
    
    st.divider()
    
    # Query settings
    st.subheader("Query Settings")
    top_k = st.slider(
        "Number of results to retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="How many document chunks to use for generating the answer"
    )
    
    st.divider()
    
    # Chat controls
    st.subheader("Chat Controls")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    # Info
    st.subheader("ℹ️ About")
    st.markdown("""
    **RAG Document Assistant**
    
    Ask questions about your internal documents and get answers with citations.
    
    The system uses:
    - 🔍 Hybrid search (vector + keyword)
    - 🎯 Reranking for precision
    - 🤖 LLM for natural responses
    - 📚 Source citations
    """)

# Main chat interface
st.title("📚 RAG Document Assistant")
st.markdown("Ask questions about your internal documents")

# Check API before allowing queries
if not st.session_state.api_status:
    st.warning("⚠️ API server is not running. Please start it before using the chat interface.")
    st.code("python -m api.main", language="bash")
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display additional info for assistant messages
        if message["role"] == "assistant" and "metadata" in message:
            metadata = message["metadata"]
            
            # Confidence score
            if "confidence" in metadata:
                st.markdown(
                    f'**Confidence:** {format_confidence(metadata["confidence"])}',
                    unsafe_allow_html=True
                )
            
            # Citations
            if "citations" in metadata and metadata["citations"]:
                display_citations(metadata["citations"])
            
            # Warnings
            if "warnings" in metadata and metadata["warnings"]:
                st.warning(f"⚠️ {metadata['warnings']}")
            
            # Query variants
            if "query_variants" in metadata and len(metadata["query_variants"]) > 1:
                with st.expander("🔄 Alternative phrasings used"):
                    for variant in metadata["query_variants"][1:]:
                        st.markdown(f"- {variant}")

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get streaming response from API
    with st.chat_message("assistant"):
        # Create placeholder for streaming answer
        answer_placeholder = st.empty()
        full_answer = ""
        metadata = None
        error_occurred = False
        
        # Stream the response
        for chunk in query_rag_stream(prompt, top_k=top_k):
            chunk_type = chunk.get("type")
            
            if chunk_type == "answer":
                # Append answer chunk
                content = chunk.get("content", "")
                full_answer += content
                answer_placeholder.markdown(full_answer + "▌")  # Show cursor while streaming
            
            elif chunk_type == "metadata":
                # Final metadata chunk
                metadata = chunk
                # Remove cursor
                answer_placeholder.markdown(full_answer)
            
            elif chunk_type == "error":
                # Error occurred
                error_msg = chunk.get("message", "Unknown error")
                answer_placeholder.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ {error_msg}"
                })
                error_occurred = True
                break
        
        # Display metadata if no error
        if not error_occurred and metadata:
            confidence = metadata.get("confidence", 0.0)
            citations = metadata.get("citations", [])
            warnings = metadata.get("warnings")
            query_variants = metadata.get("query_variants", [])
            
            # Display metadata
            st.markdown(
                f'**Confidence:** {format_confidence(confidence)}',
                unsafe_allow_html=True
            )
            
            if citations:
                display_citations(citations)
            
            if warnings:
                st.warning(f"⚠️ {warnings}")
            
            if len(query_variants) > 1:
                with st.expander("🔄 Alternative phrasings used"):
                    for variant in query_variants[1:]:
                        st.markdown(f"- {variant}")
            
            # Save to chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_answer,
                "metadata": {
                    "confidence": confidence,
                    "citations": citations,
                    "warnings": warnings,
                    "query_variants": query_variants
                }
            })
        elif full_answer and not error_occurred:
            # Answer received but no metadata (shouldn't happen normally)
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_answer
            })

# Footer
st.markdown("---")
st.markdown(
    "💡 **Tip:** Be specific in your questions to get better answers. "
    "The system will cite sources from your documents."
)
