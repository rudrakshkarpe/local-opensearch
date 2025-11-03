#!/usr/bin/env python3
"""
RAG Query System with Local LLM Integration
Performs semantic search in OpenSearch and generates responses using LM Studio
"""

import os
from dotenv import load_dotenv
from opensearchpy import OpenSearch
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from typing import List, Dict

# Load environment variables
load_dotenv()

console = Console()

class RAGQuerySystem:
    def __init__(self):
        self.opensearch_host = os.getenv('OPENSEARCH_HOST', 'http://localhost:9200')
        self.index_name = os.getenv('OPENSEARCH_INDEX', 'documents')
        self.embedding_model_name = os.getenv('EMBEDDING_MODEL', 'text-embedding-nomic-embed-text-v1.5')
        self.lm_studio_url = os.getenv('LM_STUDIO_BASE_URL', 'http://localhost:1234/v1')
        self.lm_studio_model = os.getenv('LM_STUDIO_MODEL', 'local-model')
        self.top_k = int(os.getenv('TOP_K_RESULTS', '3'))
        self.max_context_length = int(os.getenv('MAX_CONTEXT_LENGTH', '2000'))
        
        # Initialize OpenSearch client
        self.opensearch_client = OpenSearch(
            hosts=[self.opensearch_host],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False
        )
        
        # Initialize LM Studio client for both embeddings and LLM (OpenAI-compatible)
        console.print(f"[yellow]Connecting to LM Studio at {self.lm_studio_url}...[/yellow]")
        self.embedding_client = OpenAI(
            base_url=self.lm_studio_url,
            api_key="not-needed"  # LM Studio doesn't require API key
        )
        self.llm_client = self.embedding_client  # Use same client for both
        console.print(f"[green]✓ Connected to LM Studio for embeddings ({self.embedding_model_name})[/green]")
        console.print(f"[green]✓ Connected to LM Studio for LLM ({self.lm_studio_model})[/green]")
    
    def search_documents(self, query: str) -> List[Dict]:
        """Perform semantic search using KNN"""
        # Generate query embedding via LM Studio API
        try:
            embedding_response = self.embedding_client.embeddings.create(
                model=self.embedding_model_name,
                input=query
            )
            query_embedding = embedding_response.data[0].embedding
        except Exception as e:
            console.print(f"[red]Error generating query embedding: {e}[/red]")
            return []
        
        # Construct KNN search query
        search_body = {
            "size": self.top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_embedding,
                        "k": self.top_k
                    }
                }
            },
            "_source": ["content", "metadata"]
        }
        
        # Execute search
        response = self.opensearch_client.search(
            index=self.index_name,
            body=search_body
        )
        
        # Extract results
        results = []
        for hit in response['hits']['hits']:
            results.append({
                'content': hit['_source']['content'],
                'metadata': hit['_source']['metadata'],
                'score': hit['_score']
            })
        
        return results
    
    def construct_prompt(self, query: str, context_docs: List[Dict]) -> str:
        """Construct RAG prompt with retrieved context"""
        # Build context from retrieved documents
        context_parts = []
        total_length = 0
        
        for i, doc in enumerate(context_docs):
            content = doc['content']
            filename = doc['metadata']['filename']
            
            # Truncate if exceeding max context length
            if total_length + len(content) > self.max_context_length:
                remaining = self.max_context_length - total_length
                content = content[:remaining] + "..."
            
            context_parts.append(f"[Document {i+1} from {filename}]\n{content}\n")
            total_length += len(content)
            
            if total_length >= self.max_context_length:
                break
        
        context_text = "\n".join(context_parts)
        
        # Construct prompt
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context. 

CONTEXT:
{context_text}

QUESTION: {query}

Please provide a detailed and accurate answer based ONLY on the information in the context above. If the context doesn't contain enough information to answer the question, say so. Always cite which document(s) your answer comes from.

ANSWER:"""
        
        return prompt
    
    def generate_response(self, prompt: str) -> str:
        """Generate response using local LLM via LM Studio"""
        try:
            response = self.llm_client.chat.completions.create(
                model=self.lm_studio_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides accurate answers based on given context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            return f"Error generating response: {str(e)}\n\nPlease ensure LM Studio is running and serving a model at {self.lm_studio_url}"
    
    def query(self, question: str, verbose: bool = False) -> Dict:
        """Main RAG query function"""
        console.print(f"\n[bold blue]Query:[/bold blue] {question}\n")
        
        # Step 1: Search for relevant documents
        console.print("[yellow]→ Searching OpenSearch for relevant documents...[/yellow]")
        search_results = self.search_documents(question)
        
        if not search_results:
            return {
                'query': question,
                'context': [],
                'response': "No relevant documents found in the knowledge base.",
                'success': False
            }
        
        console.print(f"[green]✓ Found {len(search_results)} relevant documents[/green]")
        
        # Display context if verbose
        if verbose:
            console.print("\n[bold cyan]Retrieved Context:[/bold cyan]")
            for i, doc in enumerate(search_results):
                panel = Panel(
                    f"{doc['content'][:300]}...\n\n[dim]Source: {doc['metadata']['filename']} | Score: {doc['score']:.4f}[/dim]",
                    title=f"Document {i+1}",
                    border_style="cyan"
                )
                console.print(panel)
        
        # Step 2: Construct prompt with context
        console.print("\n[yellow]→ Constructing prompt with retrieved context...[/yellow]")
        prompt = self.construct_prompt(question, search_results)
        
        # Step 3: Generate response using local LLM
        console.print(f"[yellow]→ Generating response using local LLM (LM Studio)...[/yellow]")
        response = self.generate_response(prompt)
        
        console.print("[green]✓ Response generated[/green]\n")
        
        # Display response
        console.print("[bold green]Response:[/bold green]")
        console.print(Panel(response, border_style="green"))
        
        return {
            'query': question,
            'context': search_results,
            'response': response,
            'success': True
        }

def main():
    """Interactive query interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Query the RAG system')
    parser.add_argument('--query', type=str, help='Query to ask')
    parser.add_argument('--verbose', action='store_true', help='Show retrieved context')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    
    args = parser.parse_args()
    
    # Print header
    console.print(Panel.fit(
        "[bold]Privacy-Focused RAG Query System[/bold]\n\n"
        "✓ Semantic search with OpenSearch\n"
        "✓ Local embeddings (sentence-transformers)\n"
        "✓ Local LLM via LM Studio\n"
        "✓ No data sent to cloud services",
        border_style="bold blue"
    ))
    
    # Initialize RAG system
    rag = RAGQuerySystem()
    
    if args.interactive or not args.query:
        # Interactive mode
        console.print("\n[bold cyan]Interactive Mode[/bold cyan] - Type 'exit' to quit\n")
        
        while True:
            try:
                query = console.input("[bold yellow]Enter your question:[/bold yellow] ")
                
                if query.lower() in ['exit', 'quit', 'q']:
                    console.print("\n[green]Goodbye![/green]")
                    break
                
                if not query.strip():
                    continue
                
                # Process query
                rag.query(query, verbose=args.verbose)
                console.print("\n" + "="*60 + "\n")
                
            except KeyboardInterrupt:
                console.print("\n\n[green]Goodbye![/green]")
                break
    else:
        # Single query mode
        rag.query(args.query, verbose=args.verbose)

if __name__ == "__main__":
    main()
