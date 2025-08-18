import os
import argparse
import getpass
import pickle
import dspy
import warnings
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from typing import Set, Tuple
from pypdf import PdfReader
from .get_entities_llm import get_entities, filter_entities
from .get_prerequisites import get_prerequisite_candidates, has_prerequisite
from .utils import get_similarity, UnionFind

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

graph = Neo4jGraph(refresh_schema=False)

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

flash_lite_llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
flash_llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
dspy.configure(lm=flash_lite_llm)
predicted_concepts = {}
similar_terms = {}

# extract entities and relations
entity_appearance = {}
all_entities = set()
all_relations = set()

for i, doc in enumerate(documents):
    print(f"Extracting entities from page {i+1}...")
    entities = get_entities(flash_lite_llm, doc.page_content)
    entities = [e.strip().lower() for e in entities]
    filtered_entities = filter_entities(flash_lite_llm, doc.page_content, entities)
    all_entities.update(filtered_entities)
    for entity in filtered_entities:
        if entity not in entity_appearance:
            entity_appearance[entity] = i + 1 # page number
all_entities = list(all_entities)
# merge very similar entities between pages
uf = UnionFind(len(all_entities))

for i in range(len(all_entities)):
    for j in range(i+1, len(all_entities)):
        similarity_score = get_similarity(all_entities[i], all_entities[j])
        if similarity_score > 0.85:
            uf.union(i, j)

for i in range(len(all_entities)):
    root = uf.find(i)
    if root not in similar_terms:
        similar_terms[root] = [all_entities[i]]
    else:
        similar_terms[root].append(all_entities[i])

deduplicated_entities = []
for group in similar_terms.values():
    rep = min(group, key=len)
    deduplicated_entities.append(rep)

candidate_concept_pairs = get_prerequisite_candidates(list(deduplicated_entities), entity_appearance)
for i, concept_pair in enumerate(candidate_concept_pairs):
    print(f"Extracting prereqs {i+1} / {len(candidate_concept_pairs)}")
    result = has_prerequisite(flash_llm, concept_pair)
    if result.is_prereq:
        all_relations.add(concept_pair)

nodes_dict = {name: Node(id=name, type='Entity') for name in deduplicated_entities}
nodes = list(nodes_dict.values())
print('Nodes:', nodes)
relationships = []
for r in all_relations:
    print(f'{r[0]} prereq of {r[1]}')
    subj = nodes_dict[r[0]]
    obj = nodes_dict[r[1]]
    relationships.append(Relationship(source=subj, target=obj, type='prerequisite of'))

graph_doc = GraphDocument(source=Document(page_content=text), nodes=nodes, relationships=relationships)

graph.add_graph_documents(graph_documents=[graph_doc])
