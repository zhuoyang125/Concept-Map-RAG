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

graph_db = Neo4jGraph(refresh_schema=False)
haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=os.getenv("ANTHROPIC_API_KEY"))
doc_store = DocumentStore(collection_name='princeton')

# --- 2. Call the Function ---
print("--- Running KG creation for a new document ---")
create_knowledge_graph(
    filepath='/Users/zhuoy1/Downloads/algorithms_princeton/32BinarySearchTrees.pdf',
    start_page=1,
    end_page=3,
    document_store=doc_store,
    graph=graph_db,
    entity_llm=haiku_llm,
    prereq_llm=haiku_llm,
    prereq_method='llm'
)