#!/usr/bin/env python3
"""
System Test Script for Privacy-Focused RAG Pipeline
Verifies all components are working correctly
"""

import os
import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

load_dotenv()
console = Console()

def test_opensearch():
    """Test OpenSearch connection"""
    try:
        from opensearchpy import OpenSearch
        client = OpenSearch(
            hosts=[os.getenv('OPENSEARCH_HOST', 'http://localhost:9200')],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False
        )
        info = client.info()
        health = client.cluster.health()
        
        return {
            'status': 'PASS',
            'details': f"Version {info['version']['number']}, Status: {health['status']}"
        }
    except Exception as e:
        return {
            'status': 'FAIL',
            'details': str(e)
        }

def test_embedding_model():
    """Test embedding model"""
    try:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        model = SentenceTransformer(model_name)
        
        # Test encoding
        test_text = "This is a test sentence."
        embedding = model.encode(test_text)
        
        return {
            'status': 'PASS',
            'details': f"Model loaded, embedding dim: {len(embedding)}"
        }
    except Exception as e:
        return {
            'status': 'FAIL',
            'details': str(e)
        }

def test_lm_studio():
    """Test LM Studio connection"""
    try:
        from openai import OpenAI
        client = OpenAI(
            base_url=os.getenv('LM_STUDIO_BASE_URL', 'http://localhost:1234/v1'),
            api_key="not-needed"
        )
        
        # Try to list models
        models = client.models.list()
        model_names = [model.id for model in models.data]
        
        if not model_names:
            return {
                'status': 'WARN',
                'details': 'LM Studio running but no models loaded'
            }
        
        return {
            'status': 'PASS',
            'details': f"Connected, models: {', '.join(model_names)}"
        }
    except Exception as e:
        return {
            'status': 'FAIL',
            'details': str(e)
        }

def test_index():
    """Test if documents are indexed"""
    try:
        from opensearchpy import OpenSearch
        client = OpenSearch(
            hosts=[os.getenv('OPENSEARCH_HOST', 'http://localhost:9200')],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False
        )
        
        index_name = os.getenv('OPENSEARCH_INDEX', 'documents')
        
        if not client.indices.exists(index=index_name):
            return {
                'status': 'WARN',
                'details': f"Index '{index_name}' does not exist. Run ingestion first."
            }
        
        # Get document count
        stats = client.indices.stats(index=index_name)
        doc_count = stats['indices'][index_name]['total']['docs']['count']
        
        if doc_count == 0:
            return {
                'status': 'WARN',
                'details': f"Index exists but has 0 documents"
            }
        
        return {
            'status': 'PASS',
            'details': f"Index contains {doc_count} documents"
        }
    except Exception as e:
        return {
            'status': 'FAIL',
            'details': str(e)
        }

def test_end_to_end():
    """Test complete RAG pipeline"""
    try:
        from query_rag import RAGQuerySystem
        
        rag = RAGQuerySystem()
        
        # Test query
        query = "test query"
        results = rag.search_documents(query)
        
        if not results:
            return {
                'status': 'WARN',
                'details': 'No documents found for test query'
            }
        
        # Try to generate response (might fail if LM Studio not ready)
        try:
            prompt = rag.construct_prompt(query, results[:1])
            response = rag.generate_response(prompt)
            
            if "Error" in response:
                return {
                    'status': 'WARN',
                    'details': 'Search works, but LLM generation failed'
                }
            
            return {
                'status': 'PASS',
                'details': 'Full pipeline working'
            }
        except:
            return {
                'status': 'WARN',
                'details': 'Search works, but LLM not responding'
            }
            
    except Exception as e:
        return {
            'status': 'FAIL',
            'details': str(e)
        }

def main():
    """Run all tests"""
    console.print(Panel.fit(
        "[bold]System Test - Privacy-Focused RAG Pipeline[/bold]",
        border_style="blue"
    ))
    
    tests = [
        ("OpenSearch Connection", test_opensearch),
        ("Embedding Model", test_embedding_model),
        ("LM Studio Connection", test_lm_studio),
        ("Document Index", test_index),
        ("End-to-End Pipeline", test_end_to_end)
    ]
    
    results = []
    all_pass = True
    
    for test_name, test_func in tests:
        console.print(f"\n[yellow]Testing {test_name}...[/yellow]")
        result = test_func()
        results.append((test_name, result))
        
        if result['status'] == 'PASS':
            console.print(f"[green]✓ PASS:[/green] {result['details']}")
        elif result['status'] == 'WARN':
            console.print(f"[yellow]⚠ WARN:[/yellow] {result['details']}")
            all_pass = False
        else:
            console.print(f"[red]✗ FAIL:[/red] {result['details']}")
            all_pass = False
    
    # Summary table
    console.print("\n")
    table = Table(title="Test Summary", show_header=True, header_style="bold")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")
    
    for test_name, result in results:
        status_color = {
            'PASS': '[green]✓ PASS[/green]',
            'WARN': '[yellow]⚠ WARN[/yellow]',
            'FAIL': '[red]✗ FAIL[/red]'
        }[result['status']]
        
        table.add_row(test_name, status_color, result['details'])
    
    console.print(table)
    
    # Recommendations
    console.print("\n")
    if all_pass:
        console.print(Panel(
            "[bold green]All tests passed! ✓[/bold green]\n\n"
            "Your system is ready for the demo.\n\n"
            "Run: [cyan]streamlit run demo_app.py[/cyan]",
            title="Success",
            border_style="green"
        ))
        return 0
    else:
        console.print(Panel(
            "[bold yellow]Some tests did not pass[/bold yellow]\n\n"
            "Review the issues above and:\n"
            "1. Ensure Docker is running (OpenSearch)\n"
            "2. Ensure LM Studio is running with a model loaded\n"
            "3. Run document ingestion if needed:\n"
            "   [cyan]python ingest_documents.py --documents-dir documents --recreate-index[/cyan]",
            title="Action Required",
            border_style="yellow"
        ))
        return 1

if __name__ == "__main__":
    sys.exit(main())
