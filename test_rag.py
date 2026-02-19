import os
import dspy
from src import LearningPathRAG
from dotenv import load_dotenv

load_dotenv()

# --- 1. Setup Your Environment ---
haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=os.getenv("ANTHROPIC_API_KEY"))
rag = LearningPathRAG(llm=haiku_llm, collection_name='princeton')

# --- 2. Query the RAG system ---
queries = [
    "What is a good learning path for learning binary search trees?",
]

for query in queries:
    print(f"\nQuery: {query}")
    print("-" * 60)
    response = rag.query(query, use_vector_search=True, k=5)
    print(f"Category: {response['category']}")
    print(f"Concept: {response['concept']}")
    print(f"Graph Results: {response['graph_results']}")
    print(f"Vector Results: {len(response['vector_results'])} chunks")
    print(f"Response: {response['natural_response']}")
    print("-" * 60)
