# 🔒 Privacy-Focused RAG Pipeline

A complete Retrieval-Augmented Generation (RAG) system that runs entirely locally, ensuring data privacy and security. Built for OpenSearchCon 2025 demonstration.

## 🎯 Overview

This project demonstrates how to build a production-ready RAG pipeline without relying on cloud services:

- **Containerized OpenSearch**: Vector database running in Docker
- **Local Embeddings**: sentence-transformers running on your machine
- **Local LLM**: LM Studio serving models like Qwen3
- **No Cloud Dependencies**: All processing happens locally

## 🚀 Quick Start

### Prerequisites

1. **Docker & Docker Compose** installed
2. **Python 3.8+** with pip
3. **LM Studio** installed and running (download from https://lmstudio.ai)
4. At least **4GB RAM** available for OpenSearch

### Step 1: Start OpenSearch

```bash
cd local-opensearch
docker compose up -d
```

Wait for OpenSearch to be healthy:
```bash
# Check health
curl http://localhost:9200/_cluster/health
```

### Step 2: Set Up Python Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Start LM Studio

1. Open LM Studio
2. Download a model (recommended: Qwen2.5, Mistral, or Llama)
3. Load the model
4. Start the server (default port: 1234)
5. Verify it's running: http://localhost:1234/v1/models

### Step 4: Prepare Documents

Create a `documents` folder and add your documents:

```bash
mkdir documents
# Add your PDF, DOCX, or TXT files to this folder
```

For testing, you can use the sample documents provided in `documents/samples/`

### Step 5: Ingest Documents

```bash
python ingest_documents.py --documents-dir documents --recreate-index
```

This will:
- Create the OpenSearch index with KNN enabled
- Process all documents (PDF, DOCX, TXT)
- Generate embeddings locally
- Index everything in OpenSearch

### Step 6: Run Demo

#### Option A: Streamlit Web UI (Recommended for Presentations)

```bash
streamlit run demo_app.py
```

Access at: http://localhost:8501

#### Option B: CLI Interface

```bash
# Single query
python query_rag.py --query "Your question here" --verbose

# Interactive mode
python query_rag.py --interactive
```

## 📁 Project Structure

```
local-opensearch/
├── docker-compose.yml       # OpenSearch container setup
├── .env                     # Configuration settings
├── requirements.txt         # Python dependencies
├── ingest_documents.py      # Document ingestion pipeline
├── query_rag.py            # RAG query system (CLI)
├── demo_app.py             # Streamlit web interface
├── documents/              # Your documents go here
│   ├── samples/           # Sample documents for testing
│   └── *.pdf, *.docx, *.txt
└── README.md              # This file
```

## 🔧 Configuration

Edit `.env` file to customize settings:

```bash
# OpenSearch Configuration
OPENSEARCH_HOST=http://localhost:9200
OPENSEARCH_INDEX=documents

# LM Studio Configuration
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=local-model

# Embedding Model
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# RAG Configuration
TOP_K_RESULTS=3
MAX_CONTEXT_LENGTH=2000
```

## 📊 Architecture

```
┌─────────────────┐
│   User Query    │
└────────┬────────┘
         │
         ▼
┌──────────────────────────┐
│  Embedding Model (Local) │
│  sentence-transformers   │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  OpenSearch KNN Search   │
│  (Docker Container)      │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│   Context Retrieval      │
│   Top-K Documents        │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Prompt Construction     │
│  Context + Query         │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  LM Studio (Local LLM)   │
│  Qwen3, Mistral, etc.    │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│       Response           │
└──────────────────────────┘
```

## 🎤 Demo Talking Points

### 1. Privacy Challenges in AI Search
- Traditional RAG systems rely on cloud APIs (OpenAI, Anthropic)
- Data exposure risks
- Vendor lock-in
- Compliance concerns (HIPAA, GDPR)

### 2. Our Solution
- **100% Local Processing**: No data leaves your infrastructure
- **Containerized**: Easy deployment, full isolation
- **Flexible**: Choose your own models
- **Offline-Capable**: No internet required after setup

### 3. Live Demo Flow
1. **Show the stack**: Docker, Python, LM Studio
2. **Ingest documents**: Live ingestion of research paper
3. **Query the system**: Ask relevant questions
4. **Show context**: Display retrieved chunks
5. **Compare**: Traditional vs semantic search
6. **Emphasize privacy**: Network monitor showing no external calls

### 4. Key Benefits
- **Data Security**: Everything stays on-premise
- **Cost Control**: No API costs
- **Customization**: Full control over models and settings
- **Compliance**: Meets strict data privacy requirements
- **Performance**: Low latency with local processing

## 🔍 Example Queries

Try these queries with your documents:

```bash
# General questions
python query_rag.py --query "What are the main findings?" --verbose

# Specific information
python query_rag.py --query "What methodology was used?" --verbose

# Comparisons
python query_rag.py --query "Compare the results from different studies" --verbose
```

## 🛠️ Troubleshooting

### OpenSearch Issues

```bash
# Check if container is running
docker ps

# View logs
docker compose logs opensearch

# Restart container
docker compose restart opensearch
```

### LM Studio Issues

- Ensure LM Studio server is running
- Check port 1234 is not in use
- Verify model is loaded in LM Studio
- Test endpoint: `curl http://localhost:1234/v1/models`

### Python Dependencies

```bash
# If torch installation fails on Mac M1/M2
pip install torch torchvision torchaudio

# If OpenSearch connection fails
pip install --upgrade opensearch-py
```

### Memory Issues

If OpenSearch fails to start:

```bash
# Increase Docker memory allocation to at least 4GB
# Docker Desktop: Settings → Resources → Memory

# Or reduce OpenSearch heap size in docker-compose.yml
OPENSEARCH_JAVA_OPTS=-Xms256m -Xmx256m
```

## 📚 Additional Features

### Custom Document Processing

Extend `ingest_documents.py` to support more formats:

```python
def read_markdown(self, file_path: str) -> str:
    with open(file_path, 'r') as f:
        return f.read()
```

### Advanced Search

Implement hybrid search (vector + keyword):

```python
# In query_rag.py
search_body = {
    "query": {
        "bool": {
            "should": [
                {"knn": {"embedding": {"vector": query_embedding, "k": 5}}},
                {"match": {"content": query}}
            ]
        }
    }
}
```

### Model Context Protocol (MCP)

Future enhancement: Add MCP server for selective web fetching while maintaining privacy.

## 🎓 Learning Resources

- **OpenSearch Documentation**: https://opensearch.org/docs/latest/
- **sentence-transformers**: https://www.sbert.net/
- **LM Studio**: https://lmstudio.ai/docs
- **RAG Best Practices**: https://arxiv.org/abs/2312.10997

## 📝 License

MIT License - Feel free to use this for your own projects!

## 🤝 Contributing

This is a demo project for OpenSearchCon 2025. Feedback and improvements welcome!

## 📞 Support

For questions during the conference, visit our booth or open an issue on GitHub.

---

Built with ❤️ for OpenSearchCon 2025 | Privacy-First AI Search
