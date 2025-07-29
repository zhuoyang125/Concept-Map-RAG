import os
import argparse
import getpass
import pickle
import warnings
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from typing import Set, Tuple
from pypdf import PdfReader
from llm import CustomLLM
from dbpedia_spotlight import DBpediaSpotlight
from clustering import cluster_graph
from get_relations import get_relations
from src.get_entities_llm import get_entities

# remove this during prod
warnings.filterwarnings("ignore")

# args
parser = argparse.ArgumentParser()
parser.add_argument('filepath', type=str, help='path to the PDF lecture file')
parser.add_argument('num_pages', type=int, help='how many pages to process')
args = parser.parse_args()

# initialisation
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

file_name = os.path.splitext(os.path.basename(args.filepath))[0]
CACHE_ENTITIES = f'cache_entities_{file_name}.pkl'
CACHE_RELATIONS = f'cache_relations_{file_name}.pkl'

graph = Neo4jGraph(refresh_schema=False)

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

llm = CustomLLM('gemma3:4b')

# extract entities with dbpedia spotlight
all_entities = set()
all_relations = set()

for i, doc in enumerate(documents):
    entities = get_entities(llm, doc.page_content).entities
    relations = get_relations(llm, doc.page_content, list(entities))
    all_relations.update(relations.relations)

for relation in all_relations:
    all_entities.add(relation.subject)
    all_entities.add(relation.object)

nodes_dict = {name: Node(id=name, type='Entity') for name in all_entities}
nodes = list(nodes_dict.values())
print('Nodes:', nodes)
relationships = []
for r in all_relations:
    print(f'Subject: {r.subject}, Predicate: {r.predicate}, Object: {r.object}')
    subj = nodes_dict[r.subject]
    pred = r.predicate
    obj = nodes_dict[r.object]
    relationships.append(Relationship(source=subj, target=obj, type=pred))

graph_doc = GraphDocument(source=Document(page_content=text), nodes=nodes, relationships=relationships)

clustered_graph_doc = cluster_graph(llm, graph_doc)

graph.add_graph_documents(graph_documents=[clustered_graph_doc])
