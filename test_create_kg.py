import os
import dspy
from langchain_neo4j import Neo4jGraph
from src import create_knowledge_graph, DocumentStore
from dotenv import load_dotenv

load_dotenv()

# --- 1. Setup Your Environment ---
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

graph_db = Neo4jGraph(refresh_schema=False, database='princeton')
deepseek_llm = dspy.LM('openai/deepseek-chat', api_key=os.getenv("DEEPSEEK_API_KEY"), api_base='https://api.deepseek.com/v1')
doc_store = DocumentStore(collection_name='princeton')

# --- 2. Call the Function ---
print("--- Running KG creation for a new document ---")
create_knowledge_graph(
    filepath='/Users/zhuoy1/Downloads/algorithms_princeton/32BinarySearchTrees.pdf',
    start_page=1,
    end_page=3,
    document_store=doc_store,
    graph=graph_db,
    entity_llm=deepseek_llm,
    prereq_llm=deepseek_llm,
)