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
from src.get_entities_llm import get_entities, EntityList
from get_relations import get_relations, RelationList
from clustering import cluster_graph

# remove this during prod
warnings.filterwarnings("ignore")

# args
parser = argparse.ArgumentParser()
parser.add_argument('filepath', type=str, help='path to the PDF lecture file')
parser.add_argument('start_page', type=int, help='first page to process (one-index)')
parser.add_argument('end_page', type=int, help='last page to process (one-index)')
args = parser.parse_args()

# initialisation
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

file_name = os.path.splitext(os.path.basename(args.filepath))[0]
CACHE_ENTITIES = f'cache_entities_{file_name}.pkl'
CACHE_RELATIONS = f'cache_relations_{file_name}.pkl'

graph = Neo4jGraph(refresh_schema=False)

def extract_raw_entities_and_relations(text: str, llm: CustomLLM) -> Tuple[EntityList, RelationList]:
    entities = get_entities(llm, text)
    relations = get_relations(llm, text, entities.entities)
    print('Entities: ', entities)
    print('Relations: ', relations)
    return entities, relations


# document loading
reader = PdfReader(args.filepath)
total_num_pages = len(reader.pages)
documents = []

if args.start_page > total_num_pages:
    raise ValueError('start page is greater than total number of pages!')
elif args.end_page < args.start_page:
    raise ValueError('end page is smaller than start page!')


for i in range(args.start_page - 1, args.end_page):
    page = reader.pages[i]
    text = page.extract_text()
    if text.strip(): # add non-empty page only
        documents.append(Document(
            page_content=text
            ))

llm = CustomLLM('llama4:latest')

# try to load cached entities and relations
if os.path.exists(CACHE_ENTITIES) and os.path.exists(CACHE_RELATIONS):
    print("Loading cached entities and relations...")
    with open(CACHE_ENTITIES, 'rb') as f:
        all_entities = pickle.load(f)
    with open(CACHE_RELATIONS, 'rb') as f:
        all_relations = pickle.load(f)
else:
    # extract entities and relations
    all_entities = set()
    all_relations = set()
    for i, doc in enumerate(documents):
        print(f"Extracting entities from page {i+1}...")
        try:
            entities, relations = extract_raw_entities_and_relations(doc.page_content, llm)
            all_entities.update(entities.entities)
            all_relations.update(relations.relations)
        except Exception as e:
            print(f'Error extracting entities from page: {i+1}: {e}')
    # filter relations to only those with valid subjects and objects
    all_relations = {r for r in all_relations if r.subject in all_entities and r.object in all_entities}
    # cache entities and relations
    with open(CACHE_ENTITIES, 'wb') as f:
        pickle.dump(all_entities, f)
    with open(CACHE_RELATIONS, 'wb') as f:
        pickle.dump(all_relations, f)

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
