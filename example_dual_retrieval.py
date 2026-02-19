"""
Example script demonstrating dual retrieval (knowledge graph + semantic search)

This script shows how to:
1. Create a knowledge graph and populate the vector store
2. Query using dual retrieval to get both concept relationships and lecture content
"""

import os
import dspy
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from src import create_knowledge_graph, LearningPathRAG, DocumentStore

# Load environment variables
load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

# Setup Neo4j
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"


def create_kg_with_vector_store(pdf_path: str, start_page: int, end_page: int, db_name: str = 'algorithm'):
    """Create knowledge graph and populate vector store simultaneously"""

    print("Step 1: Initializing LLMs...")
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    dspy.configure(lm=haiku_llm)

    print("Step 2: Initializing Neo4j graph and vector store...")
    graph_db = Neo4jGraph(refresh_schema=False, database=db_name)
    doc_store = DocumentStore(persist_directory="./chroma_db", collection_name=db_name)

    print("Step 3: Creating knowledge graph and populating vector store...")
    create_knowledge_graph(
        filepath=pdf_path,
        start_page=start_page,
        end_page=end_page,
        graph=graph_db,
        entity_llm=haiku_llm,
        prereq_llm=haiku_llm,
        prereq_method='llm',
        document_store=doc_store  # Pass document store to populate it
    )

    print("✓ Knowledge graph and vector store created successfully!")


def query_with_dual_retrieval(question: str, db_name: str = 'algorithm'):
    """Query using dual retrieval (graph + semantic search)"""

    print(f"\nQuerying: {question}")
    print("-" * 60)

    # Initialize LLM and RAG system
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    rag = LearningPathRAG(llm=haiku_llm, collection_name=db_name)

    # Perform dual retrieval
    response = rag.query(question, use_vector_search=True, k=5)

    # Display results
    print(f"Category: {response['category']}")
    print(f"Concept: {response['concept']}\n")

    print("Graph Results (Concept Relationships):")
    for i, result in enumerate(response['graph_results'], 1):
        print(f"  {i}. {result}")

    print(f"\nVector Results ({len(response['vector_results'])} relevant chunks):")
    for i, chunk in enumerate(response['vector_results'][:3], 1):  # Show first 3
        content_preview = chunk['content'][:150] + "..." if len(chunk['content']) > 150 else chunk['content']
        print(f"  {i}. {content_preview}")

    print("\nNatural Language Response:")
    print(response['natural_response'])
    print("-" * 60)


if __name__ == "__main__":
    # Example 1: Create KG with vector store
    # Uncomment to create a new knowledge graph
    """
    create_kg_with_vector_store(
        pdf_path="../MathsMethods2_LectureNotes.pdf",
        start_page=1,
        end_page=10,
        db_name='algorithm'
    )
    """

    # Example 2: Query with dual retrieval
    queries = [
        "What is a good learning path for learning complex numbers?",
        "Explain eigenvalues and eigenvectors",
        "What are the prerequisites for understanding gradient descent?",
    ]

    for query in queries:
        query_with_dual_retrieval(query, db_name='algorithm')
        print("\n")
