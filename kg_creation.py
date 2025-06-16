import os
import argparse
import getpass
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from pypdf import PdfReader

# args
parser = argparse.ArgumentParser()
parser.add_argument('filepath', type=str, help='path to the PDF lecture file')
parser.add_argument('num_pages', type=int, help='how many pages to process')
args = parser.parse_args()

# initialisation
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

graph = Neo4jGraph(refresh_schema=False)

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass('Enter API Key for Google Gemini:')

# document loading
reader = PdfReader(args.filepath)
total_num_pages = len(reader.pages)
documents = []

for i in range(min(args.num_pages, total_num_pages)):
    page = reader.pages[i]
    text = page.extract_text()
    if text.strip(): # add non-empty page only
        documents.append(Document(
            page_content=text
            ))

llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash', temperature=0)
llm_transformer = LLMGraphTransformer(llm=llm)

graph_documents = llm_transformer.convert_to_graph_documents(documents)

print("Nodes:", graph_documents[0].nodes)
print("Relationships:", graph_documents[0].relationships)

graph.add_graph_documents(graph_documents=graph_documents)
