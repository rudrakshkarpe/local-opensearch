#!/bin/bash

# Privacy-Focused RAG Pipeline Setup Script
# OpenSearchCon 2025 Demo

set -e

echo "=========================================="
echo "Privacy-Focused RAG Pipeline Setup"
echo "OpenSearchCon 2025 Demo"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if running on macOS
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo -e "${YELLOW}Detected macOS${NC}"
fi

# 1. Check Docker
echo "Checking Docker installation..."
if ! command -v docker &> /dev/null; then
    echo -e "${RED}✗ Docker not found. Please install Docker Desktop from https://docker.com${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker found${NC}"

# Check Docker Compose
if ! command -v docker compose &> /dev/null; then
    echo -e "${RED}✗ Docker Compose not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose found${NC}"

# 2. Check Python
echo ""
echo "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python 3 not found. Please install Python 3.8+${NC}"
    exit 1
fi
PYTHON_VERSION=$(python3 --version | cut -d ' ' -f 2)
echo -e "${GREEN}✓ Python $PYTHON_VERSION found${NC}"

# 3. Start OpenSearch
echo ""
echo "Starting OpenSearch container..."
docker compose up -d

echo "Waiting for OpenSearch to be healthy..."
MAX_TRIES=30
TRIES=0
while [ $TRIES -lt $MAX_TRIES ]; do
    if curl -s http://localhost:9200/_cluster/health > /dev/null 2>&1; then
        echo -e "${GREEN}✓ OpenSearch is running${NC}"
        break
    fi
    echo "Waiting... ($((TRIES + 1))/$MAX_TRIES)"
    sleep 2
    TRIES=$((TRIES + 1))
done

if [ $TRIES -eq $MAX_TRIES ]; then
    echo -e "${RED}✗ OpenSearch failed to start. Check logs with: docker compose logs${NC}"
    exit 1
fi

# 4. Create Python virtual environment
echo ""
echo "Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${YELLOW}Virtual environment already exists${NC}"
fi

# 5. Activate virtual environment and install dependencies
echo ""
echo "Installing Python dependencies..."
source venv/bin/activate
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt

echo -e "${GREEN}✓ Dependencies installed${NC}"

# 6. Create documents directory with samples
echo ""
echo "Creating documents directory..."
mkdir -p documents

# Create sample documents if they don't exist
if [ ! -f "documents/sample_opensearch.txt" ]; then
    cat > documents/sample_opensearch.txt << 'EOF'
OpenSearch: The Open Source Search and Analytics Suite

OpenSearch is a community-driven, open-source search and analytics suite derived from Apache 2.0 licensed Elasticsearch 7.10.2 and Kibana 7.10.2. It consists of a data store and search engine (OpenSearch), and a visualization and user interface (OpenSearch Dashboards).

Key Features:
1. Full-text search with advanced queries
2. Vector search with k-NN algorithms
3. Real-time analytics and visualizations
4. Machine learning capabilities
5. Security and access control
6. Alerting and anomaly detection

OpenSearch provides a flexible architecture that allows users to build solutions for log analytics, application monitoring, website search, and more. The vector search functionality enables semantic search and similarity matching, making it ideal for modern AI applications.

Performance and Scalability:
OpenSearch is designed to scale horizontally, allowing clusters to handle petabytes of data across hundreds of nodes. The distributed architecture ensures high availability and fault tolerance.

Community and Ecosystem:
As an open-source project, OpenSearch has a vibrant community of contributors and users. The project is backed by Amazon Web Services but remains vendor-neutral and community-driven.
EOF
    echo -e "${GREEN}✓ Created sample_opensearch.txt${NC}"
fi

if [ ! -f "documents/sample_rag.txt" ]; then
    cat > documents/sample_rag.txt << 'EOF'
Retrieval-Augmented Generation (RAG): Enhancing Large Language Models

RAG is a technique that combines the power of large language models with external knowledge retrieval to produce more accurate and contextual responses.

How RAG Works:
1. Query Processing: User question is converted to a vector embedding
2. Document Retrieval: Similar documents are found using vector search
3. Context Assembly: Retrieved documents are formatted as context
4. Generation: LLM generates response based on context and query

Benefits of RAG:
- Reduces hallucinations by grounding responses in actual data
- Allows LLMs to access current information without retraining
- Enables domain-specific knowledge without fine-tuning
- Provides attribution and citations for answers
- More cost-effective than fine-tuning large models

Privacy Considerations:
Traditional RAG implementations often rely on cloud-based APIs, which can expose sensitive data. Local RAG implementations using self-hosted vector databases and local LLMs address these privacy concerns while maintaining effectiveness.

Implementation Approaches:
- Vector databases: OpenSearch, Pinecone, Weaviate, Milvus
- Embedding models: sentence-transformers, OpenAI embeddings
- LLMs: GPT-4, Claude, local models via LM Studio, Ollama

Best Practices:
- Chunk documents appropriately (300-500 words)
- Use appropriate embedding models for your domain
- Implement hybrid search (vector + keyword)
- Monitor and evaluate retrieval quality
- Consider re-ranking for better results
EOF
    echo -e "${GREEN}✓ Created sample_rag.txt${NC}"
fi

if [ ! -f "documents/sample_privacy.txt" ]; then
    cat > documents/sample_privacy.txt << 'EOF'
Privacy-First AI Systems: Why It Matters

Data Privacy in the AI Era:
As AI systems become more prevalent, concerns about data privacy have grown significantly. Traditional cloud-based AI solutions often require sensitive data to be sent to third-party servers, creating potential security and compliance risks.

Key Privacy Challenges:
1. Data Exposure: Sensitive information sent to external APIs
2. Vendor Lock-in: Dependence on proprietary cloud services
3. Compliance: Meeting HIPAA, GDPR, SOC2 requirements
4. Control: Limited visibility into how data is processed
5. Costs: Unpredictable API usage costs

Local AI Solutions:
Running AI systems locally addresses these challenges by:
- Keeping all data on-premise
- Providing complete control over data processing
- Enabling offline operation
- Eliminating per-query API costs
- Meeting strict compliance requirements

Technical Approaches:
1. Containerization: Docker for isolated, reproducible environments
2. Local Models: Running LLMs locally with LM Studio, Ollama
3. Local Embeddings: sentence-transformers for vector generation
4. Self-hosted Databases: OpenSearch, PostgreSQL with pgvector

Use Cases for Privacy-First AI:
- Healthcare: Patient data analysis
- Legal: Case research and document review
- Finance: Risk assessment and fraud detection
- Enterprise: Internal knowledge management
- Government: Sensitive document processing

Model Context Protocol (MCP):
MCP enables selective external data fetching while maintaining privacy. Instead of sending all data to cloud services, systems can fetch specific, non-sensitive information when needed, giving users control over what data leaves their infrastructure.
EOF
    echo -e "${GREEN}✓ Created sample_privacy.txt${NC}"
fi

echo -e "${GREEN}✓ Sample documents created in documents/ directory${NC}"

# 7. Summary
echo ""
echo "=========================================="
echo -e "${GREEN}Setup Complete!${NC}"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Start LM Studio:"
echo "   - Open LM Studio application"
echo "   - Download and load a model (Qwen3, Mistral, Llama)"
echo "   - Start the local server (port 1234)"
echo ""
echo "2. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "3. Ingest sample documents:"
echo "   python ingest_documents.py --documents-dir documents --recreate-index"
echo ""
echo "4. Run the demo:"
echo "   Option A (Web UI): streamlit run demo_app.py"
echo "   Option B (CLI): python query_rag.py --interactive --verbose"
echo ""
echo "5. Try a query:"
echo "   'What is OpenSearch?'"
echo "   'Explain how RAG works'"
echo "   'What are the privacy benefits of local AI?'"
echo ""
echo "=========================================="
echo -e "${GREEN}Good luck with your OpenSearchCon demo! 🚀${NC}"
echo "=========================================="
