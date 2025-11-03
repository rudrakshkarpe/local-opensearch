#!/usr/bin/env python3
"""
Streamlit Demo App for Privacy-Focused RAG Pipeline
"""

import warnings
import logging

# Suppress PyTorch warnings about class registration
warnings.filterwarnings('ignore', message='.*torch.classes.*')
warnings.filterwarnings('ignore', message='.*Examining the path.*')

# Suppress other common warnings
logging.getLogger('torch').setLevel(logging.ERROR)

import streamlit as st
import os
from dotenv import load_dotenv
from query_rag import RAGQuerySystem
import time

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Privacy-Focused RAG Demo",
    page_icon="🔒",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .privacy-badge {
        background-color: #28a745;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        display: inline-block;
        margin: 0.25rem;
        font-weight: bold;
    }
    .stAlert {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Display OpenSearchCon South Korea logo centered
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image("opensearchcon-southkorea-logo.png", use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'uploaded_docs' not in st.session_state:
    st.session_state.uploaded_docs = []

def initialize_rag_system():
    """Initialize the RAG system"""
    with st.spinner("🔄 Initializing RAG system..."):
        try:
            rag = RAGQuerySystem()
            st.session_state.rag_system = rag
            st.success("✅ RAG system initialized successfully!")
            st.rerun()  # Refresh to show chat interface
            return True
        except Exception as e:
            st.error(f"❌ Error initializing RAG system: {str(e)}")
            return False

def process_uploaded_file(uploaded_file, rag_system):
    """Process and index an uploaded document"""
    try:
        # Extract text based on file type
        if uploaded_file.type == "application/pdf":
            import PyPDF2
            import io
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            import docx
            import io
            doc = docx.Document(io.BytesIO(uploaded_file.read()))
            text = "\n".join([para.text for para in doc.paragraphs])
        else:  # text file
            text = uploaded_file.read().decode('utf-8')
        
        # Chunk the document (500 words per chunk)
        words = text.split()
        chunk_size = 500
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        # Index each chunk
        for idx, chunk in enumerate(chunks):
            # Generate embedding via LM Studio API
            try:
                response = rag_system.embedding_client.embeddings.create(
                    model=rag_system.embedding_model_name,
                    input=chunk
                )
                embedding = response.data[0].embedding
            except Exception as e:
                st.error(f"Error generating embedding for chunk {idx}: {e}")
                continue
            
            # Create document
            doc = {
                'content': chunk,
                'embedding': embedding,
                'metadata': {
                    'filename': uploaded_file.name,
                    'file_type': uploaded_file.type,
                    'chunk_index': idx,
                    'total_chunks': len(chunks),
                    'upload_timestamp': time.time()
                }
            }
            
            # Index to OpenSearch
            rag_system.opensearch_client.index(
                index=rag_system.index_name,
                body=doc,
                refresh=True
            )
        
        return True, len(chunks), text[:1000]  # Return success, chunk count, and preview
    except Exception as e:
        return False, 0, str(e)

# Header
st.markdown('<div class="main-header">🔒 Privacy-Focused RAG Pipeline</div>', unsafe_allow_html=True)

# Privacy features badges
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="privacy-badge">🏠 100% Local Processing</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="privacy-badge">🔐 No Cloud APIs</div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="privacy-badge">📦 Containerized</div>', unsafe_allow_html=True)

st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.subheader("System Components")
    st.markdown("""
    - **Vector DB**: OpenSearch (Docker)
    - **Embeddings**: LM Studio (nomic-embed-text-v1.5)
    - **LLM**: LM Studio (Qwen3)
    - **Pipeline**: Fully local RAG
    """)
    
    st.markdown("---")
    
    st.subheader("Settings")
    top_k = st.slider("Documents to retrieve", 1, 5, 3)
    show_context = st.checkbox("Show retrieved context", value=True)
    
    st.markdown("---")
    
    st.subheader("System Status")
    
    # Check OpenSearch
    try:
        import requests
        response = requests.get(os.getenv('OPENSEARCH_HOST', 'http://localhost:9200'))
        if response.status_code == 200:
            st.success("✅ OpenSearch: Online")
        else:
            st.error("❌ OpenSearch: Offline")
    except:
        st.error("❌ OpenSearch: Offline")
    
    # Check LM Studio
    try:
        response = requests.get(os.getenv('LM_STUDIO_BASE_URL', 'http://localhost:1234/v1') + '/models')
        if response.status_code == 200:
            st.success("✅ LM Studio: Online")
        else:
            st.warning("⚠️ LM Studio: Check connection")
    except:
        st.warning("⚠️ LM Studio: Offline")
    
    st.markdown("---")
    
    if st.button("🔄 Reset System", type="secondary"):
        st.session_state.rag_system = None
        st.session_state.query_history = []
        st.rerun()

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Query", "📤 Upload Documents", "📊 System Info", "📚 About"])

with tab1:
    st.header("Ask Questions")
    
    # Initialize RAG system if not already done
    if st.session_state.rag_system is None:
        if st.button("🚀 Initialize RAG System", type="primary"):
            initialize_rag_system()
    else:
        # Query interface
        query = st.text_input(
            "Enter your question:",
            placeholder="What would you like to know?",
            key="query_input"
        )
        
        col1, col2 = st.columns([1, 5])
        with col1:
            submit = st.button("🔍 Search", type="primary")
        with col2:
            clear = st.button("🗑️ Clear History")
        
        if clear:
            st.session_state.query_history = []
            st.rerun()
        
        if submit and query:
            with st.spinner("🔄 Processing your query..."):
                start_time = time.time()
                
                # Perform query
                rag = st.session_state.rag_system
                
                # Override top_k setting
                rag.top_k = top_k
                
                try:
                    # Search documents
                    search_results = rag.search_documents(query)
                    
                    if search_results:
                        # Show context if enabled
                        if show_context:
                            st.subheader("📄 Retrieved Context")
                            for i, doc in enumerate(search_results):
                                with st.expander(f"Document {i+1}: {doc['metadata']['filename']} (Score: {doc['score']:.4f})"):
                                    st.text(doc['content'][:500] + "...")
                        
                        # Construct prompt and generate response
                        prompt = rag.construct_prompt(query, search_results)
                        response = rag.generate_response(prompt)
                        
                        # Display response
                        st.subheader("💡 Answer")
                        st.markdown(response)
                        
                        # Timing
                        elapsed_time = time.time() - start_time
                        st.info(f"⏱️ Query completed in {elapsed_time:.2f} seconds")
                        
                        # Add to history
                        st.session_state.query_history.append({
                            'query': query,
                            'response': response,
                            'num_docs': len(search_results),
                            'time': elapsed_time
                        })
                    else:
                        st.warning("No relevant documents found in the knowledge base.")
                
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
        
        # Show query history
        if st.session_state.query_history:
            st.markdown("---")
            st.subheader("📜 Query History")
            
            for i, item in enumerate(reversed(st.session_state.query_history)):
                with st.expander(f"Q{len(st.session_state.query_history)-i}: {item['query'][:50]}..."):
                    st.markdown(f"**Question:** {item['query']}")
                    st.markdown(f"**Answer:** {item['response']}")
                    st.caption(f"Retrieved {item['num_docs']} documents | {item['time']:.2f}s")

with tab2:
    st.header("📤 Upload & Manage Documents")
    
    if st.session_state.rag_system is None:
        st.warning("⚠️ Please initialize the RAG system first from the Query tab.")
    else:
        # File upload section
        st.subheader("Upload New Document")
        
        uploaded_file = st.file_uploader(
            "Choose a file to upload",
            type=['pdf', 'docx', 'txt'],
            help="Upload PDF, DOCX, or TXT files to add to the knowledge base"
        )
        
        if uploaded_file is not None:
            # Display file info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Filename", uploaded_file.name)
            with col2:
                st.metric("File Size", f"{uploaded_file.size / 1024:.2f} KB")
            with col3:
                st.metric("File Type", uploaded_file.type.split('/')[-1].upper())
            
            # Process button
            if st.button("🚀 Process & Index Document", type="primary"):
                with st.spinner("Processing document..."):
                    success, chunks, preview = process_uploaded_file(
                        uploaded_file, 
                        st.session_state.rag_system
                    )
                    
                    if success:
                        st.success(f"✅ Successfully indexed {chunks} chunks from {uploaded_file.name}")
                        
                        # Store in session state
                        st.session_state.uploaded_docs.append({
                            'name': uploaded_file.name,
                            'type': uploaded_file.type,
                            'size': uploaded_file.size,
                            'chunks': chunks,
                            'timestamp': time.time()
                        })
                        
                        # Show preview
                        st.subheader("📄 Document Preview")
                        st.text_area("First 1000 characters:", preview, height=200)
                        
                        st.info("💡 You can now query this document in the Query tab!")
                    else:
                        st.error(f"❌ Error processing document: {preview}")
        
        # Show uploaded documents
        st.markdown("---")
        st.subheader("📚 Uploaded Documents in This Session")
        
        if st.session_state.uploaded_docs:
            for idx, doc in enumerate(st.session_state.uploaded_docs):
                with st.expander(f"📄 {doc['name']} ({doc['chunks']} chunks)"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Type:** {doc['type'].split('/')[-1].upper()}")
                    with col2:
                        st.write(f"**Size:** {doc['size'] / 1024:.2f} KB")
                    with col3:
                        st.write(f"**Chunks:** {doc['chunks']}")
                    st.caption(f"Uploaded: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(doc['timestamp']))}")
        else:
            st.info("No documents uploaded in this session yet.")
        
        # Knowledge base statistics
        st.markdown("---")
        st.subheader("📊 Knowledge Base Statistics")
        
        try:
            # Query OpenSearch for index stats
            stats = st.session_state.rag_system.opensearch_client.count(
                index=st.session_state.rag_system.index_name
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Documents", stats['count'])
            with col2:
                st.metric("Session Uploads", len(st.session_state.uploaded_docs))
            
            # Get unique filenames from index
            search_response = st.session_state.rag_system.opensearch_client.search(
                index=st.session_state.rag_system.index_name,
                body={
                    "size": 0,
                    "aggs": {
                        "unique_files": {
                            "terms": {
                                "field": "metadata.filename.keyword",
                                "size": 100
                            }
                        }
                    }
                }
            )
            
            if 'aggregations' in search_response:
                filenames = [bucket['key'] for bucket in search_response['aggregations']['unique_files']['buckets']]
                
                st.subheader("📑 All Documents in Knowledge Base")
                for filename in filenames:
                    st.write(f"• {filename}")
        except Exception as e:
            st.warning(f"Could not retrieve statistics: {str(e)}")

with tab3:
    st.header("📊 System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Architecture")
        st.markdown("""
        ```
        User Query
            ↓
        Embedding Model (Local)
            ↓
        OpenSearch KNN Search
            ↓
        Context Retrieval
            ↓
        Prompt Construction
            ↓
        LM Studio (Local LLM)
            ↓
        Response
        ```
        """)
    
    with col2:
        st.subheader("Components")
        
        st.markdown("**Vector Database:**")
        st.code(f"OpenSearch @ {os.getenv('OPENSEARCH_HOST')}", language="text")
        
        st.markdown("**Embedding Model:**")
        st.code(os.getenv('EMBEDDING_MODEL'), language="text")
        
        st.markdown("**LLM Service:**")
        st.code(f"LM Studio @ {os.getenv('LM_STUDIO_BASE_URL')}", language="text")
        
        st.markdown("**Index:**")
        st.code(os.getenv('OPENSEARCH_INDEX'), language="text")
    
    st.markdown("---")
    
    st.subheader("Privacy Features")
    st.markdown("""
    ✅ **Local Processing**: All embeddings generated on your machine
    
    ✅ **No External APIs**: LM Studio runs locally, no cloud LLM calls
    
    ✅ **Containerized**: OpenSearch runs in Docker, fully isolated
    
    ✅ **Data Control**: All data stays on your infrastructure
    
    ✅ **Offline Capable**: Can work without internet connection
    
    ✅ **Open Source**: Built with open-source tools
    """)

with tab4:
    st.header("📚 About This Demo")
    
    st.markdown("""
    ### Privacy-Focused RAG Pipeline
    
    This demonstration showcases a complete **Retrieval-Augmented Generation (RAG)** pipeline 
    that operates entirely locally, ensuring data privacy and security.
    
    #### Key Features
    
    1. **Containerized Vector Database**
       - OpenSearch running in Docker
       - KNN vector search enabled
       - No data leaves your machine
    
    2. **Local Embeddings**
       - sentence-transformers library
       - Models run on your hardware
       - No API calls to cloud services
    
    3. **Local LLM Integration**
       - LM Studio serving Qwen3 or similar models
       - OpenAI-compatible API
       - Full control over model selection
    
    4. **Semantic Search**
       - Vector similarity search
       - Context-aware retrieval
       - Ranked results by relevance
    
    #### Use Cases
    
    - **Enterprise**: Keep sensitive data in-house
    - **Healthcare**: HIPAA-compliant document search
    - **Legal**: Confidential case research
    - **Research**: Proprietary knowledge bases
    - **Development**: Offline-capable applications
    
    #### Technology Stack
    
    - **Vector DB**: OpenSearch with KNN plugin
    - **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
    - **LLM**: LM Studio (Qwen3, GPT-OSS, etc.)
    - **Orchestration**: Python with OpenSearch-py, OpenAI SDK
    - **Interface**: Streamlit
    
    #### Demo Setup
    
    ```bash
    # 1. Start OpenSearch
    cd local-opensearch
    docker compose up -d
    
    # 2. Install dependencies
    pip install -r requirements.txt
    
    # 3. Start LM Studio and load a model
    
    # 4. Ingest documents
    python ingest_documents.py --documents-dir documents
    
    # 5. Run demo
    streamlit run demo_app.py
    ```
    
    #### Learn More
    
    - OpenSearch: https://opensearch.org
    - LM Studio: https://lmstudio.ai
    - sentence-transformers: https://www.sbert.net
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "🔒 Privacy-Focused RAG Pipeline | Built with OpenSearch & LM Studio | "
    "OpenSearchCon 2025 Demo"
    "</div>",
    unsafe_allow_html=True
)
