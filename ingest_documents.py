#!/usr/bin/env python3
"""
Document Ingestion Pipeline for Privacy-Focused RAG
Loads documents, generates embeddings locally, and indexes in OpenSearch
"""

import os
import json
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
from opensearchpy import OpenSearch, helpers
from openai import OpenAI
from tqdm import tqdm
import PyPDF2
import docx

# Load environment variables
load_dotenv()

class DocumentIngester:
    def __init__(self):
        self.opensearch_host = os.getenv('OPENSEARCH_HOST', 'http://localhost:9200')
        self.index_name = os.getenv('OPENSEARCH_INDEX', 'documents')
        self.embedding_model_name = os.getenv('EMBEDDING_MODEL', 'text-embedding-nomic-embed-text-v1.5')
        self.embedding_dim = int(os.getenv('EMBEDDING_DIMENSION', '768'))
        self.lm_studio_url = os.getenv('LM_STUDIO_BASE_URL', 'http://localhost:1234/v1')
        
        # Initialize OpenSearch client
        self.client = OpenSearch(
            hosts=[self.opensearch_host],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False
        )
        
        # Initialize LM Studio client for embeddings
        print(f"Connecting to LM Studio for embeddings: {self.embedding_model_name}")
        self.embedding_client = OpenAI(
            base_url=self.lm_studio_url,
            api_key="not-needed"  # LM Studio doesn't require API key
        )
        print(f"✓ Connected to LM Studio at {self.lm_studio_url}")
        print("✓ Using embedding model via LM Studio API")
        
    def create_index(self):
        """Create OpenSearch index with KNN vector search enabled"""
        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                }
            },
            "mappings": {
                "properties": {
                    "content": {
                        "type": "text",
                        "analyzer": "standard"
                    },
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.embedding_dim,
                        "method": {
                            "name": "hnsw",
                            "space_type": "l2",
                            "engine": "lucene",
                            "parameters": {
                                "ef_construction": 128,
                                "m": 16
                            }
                        }
                    },
                    "metadata": {
                        "properties": {
                            "filename": {"type": "keyword"},
                            "file_type": {"type": "keyword"},
                            "chunk_id": {"type": "integer"}
                        }
                    }
                }
            }
        }
        
        # Delete existing index if it exists
        if self.client.indices.exists(index=self.index_name):
            print(f"Deleting existing index: {self.index_name}")
            self.client.indices.delete(index=self.index_name)
        
        # Create new index
        print(f"Creating index: {self.index_name}")
        self.client.indices.create(index=self.index_name, body=index_body)
        print("✓ Index created successfully")
    
    def read_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def read_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        doc = docx.Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])
    
    def read_txt(self, file_path: str) -> str:
        """Read text file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def read_document(self, file_path: Path) -> str:
        """Read document based on file extension"""
        extension = file_path.suffix.lower()
        
        try:
            if extension == '.pdf':
                return self.read_pdf(str(file_path))
            elif extension == '.docx':
                return self.read_docx(str(file_path))
            elif extension == '.txt':
                return self.read_txt(str(file_path))
            else:
                print(f"Unsupported file type: {extension}")
                return ""
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return ""
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def ingest_documents(self, documents_dir: str):
        """Ingest all documents from directory"""
        documents_path = Path(documents_dir)
        
        if not documents_path.exists():
            print(f"Error: Directory {documents_dir} does not exist")
            return
        
        # Get all supported document files
        supported_extensions = ['.pdf', '.docx', '.txt']
        files = [f for f in documents_path.iterdir() 
                if f.is_file() and f.suffix.lower() in supported_extensions]
        
        if not files:
            print(f"No supported documents found in {documents_dir}")
            print(f"Supported formats: {', '.join(supported_extensions)}")
            return
        
        print(f"\nFound {len(files)} documents to ingest")
        
        # Process each document
        all_docs = []
        for file_path in tqdm(files, desc="Processing documents"):
            # Read document
            content = self.read_document(file_path)
            if not content:
                continue
            
            # Split into chunks
            chunks = self.chunk_text(content)
            
            # Generate embeddings and prepare documents
            for idx, chunk in enumerate(chunks):
                # Generate embedding via LM Studio API
                try:
                    response = self.embedding_client.embeddings.create(
                        model=self.embedding_model_name,
                        input=chunk
                    )
                    embedding = response.data[0].embedding
                except Exception as e:
                    print(f"Error generating embedding for chunk {idx}: {e}")
                    continue
                
                doc = {
                    "_index": self.index_name,
                    "_source": {
                        "content": chunk,
                        "embedding": embedding,
                        "metadata": {
                            "filename": file_path.name,
                            "file_type": file_path.suffix,
                            "chunk_id": idx
                        }
                    }
                }
                all_docs.append(doc)
        
        # Bulk index documents
        if all_docs:
            print(f"\nIndexing {len(all_docs)} chunks to OpenSearch...")
            helpers.bulk(self.client, all_docs)
            print(f"✓ Successfully indexed {len(all_docs)} document chunks")
            
            # Refresh index
            self.client.indices.refresh(index=self.index_name)
            
            # Get index stats
            stats = self.client.indices.stats(index=self.index_name)
            doc_count = stats['indices'][self.index_name]['total']['docs']['count']
            print(f"✓ Total documents in index: {doc_count}")
        else:
            print("No documents to index")
    
    def verify_index(self):
        """Verify index exists and show sample document"""
        if not self.client.indices.exists(index=self.index_name):
            print(f"Index {self.index_name} does not exist")
            return
        
        # Get a sample document
        response = self.client.search(
            index=self.index_name,
            body={"query": {"match_all": {}}, "size": 1}
        )
        
        if response['hits']['total']['value'] > 0:
            sample = response['hits']['hits'][0]['_source']
            print("\n" + "="*60)
            print("Sample indexed document:")
            print("="*60)
            print(f"Content: {sample['content'][:200]}...")
            print(f"Embedding dimension: {len(sample['embedding'])}")
            print(f"Metadata: {sample['metadata']}")
            print("="*60)

def main():
    """Main ingestion function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Ingest documents into OpenSearch')
    parser.add_argument('--documents-dir', type=str, default='documents',
                       help='Directory containing documents to ingest')
    parser.add_argument('--recreate-index', action='store_true',
                       help='Recreate the index before ingestion')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Privacy-Focused RAG Pipeline - Document Ingestion")
    print("="*60)
    print("✓ All processing happens locally")
    print("✓ No data sent to external APIs")
    print("✓ Embeddings generated on your machine")
    print("="*60 + "\n")
    
    ingester = DocumentIngester()
    
    # Create or recreate index
    if args.recreate_index or not ingester.client.indices.exists(index=ingester.index_name):
        ingester.create_index()
    
    # Ingest documents
    ingester.ingest_documents(args.documents_dir)
    
    # Verify ingestion
    ingester.verify_index()
    
    print("\n✓ Document ingestion complete!")

if __name__ == "__main__":
    main()
