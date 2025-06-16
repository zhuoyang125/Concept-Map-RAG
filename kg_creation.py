import os
import getpass
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

graph = Neo4jGraph(refresh_schema=False)

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass('Enter API Key for Google Gemini:')

llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash', temperature=0)
llm_transformer = LLMGraphTransformer(llm=llm)

text = """
Alan Turing was a British mathematician and computer scientist. He worked at Bletchley Park during World War II.
He is considered the father of theoretical computer science and artificial intelligence.
"""

documents = [Document(page_content=text)]
graph_documents = llm_transformer.convert_to_graph_documents(documents)

print("Nodes:", graph_documents[0].nodes)
print("Relationships:", graph_documents[0].relationships)

graph.add_graph_documents(graph_documents=graph_documents)
