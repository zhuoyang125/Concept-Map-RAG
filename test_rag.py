import os
import dspy
from src import LearningPathRAG
from dotenv import load_dotenv

load_dotenv()

# --- 1. Setup Your Environment ---
deepseek_llm = dspy.LM('openai/deepseek-chat', api_key=os.getenv("DEEPSEEK_API_KEY"), api_base='https://api.deepseek.com/v1')
rag = LearningPathRAG(llm=deepseek_llm, collection_name='princeton')

# --- 2. Query the RAG system ---
queries = [
    "What is a good learning path for learning binary search trees?",
]

for query in queries:
    print(f"\nQuery: {query}")
    print("-" * 60)
    response = rag.query(query, k=5)
    print(f"Concept: {response['concept']}")
    print(f"Graph Results: {response['graph_results']}")
    print(f"Vector Results: {len(response['vector_results'])} chunks")
    print(f"Response: {response['response']}")
    print("-" * 60)
