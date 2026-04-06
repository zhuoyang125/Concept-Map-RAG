import os
import argparse
import dspy
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from typing import Set, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from pypdf import PdfReader
from dotenv import load_dotenv
 
from .get_entities import get_entities, refine_entities
from .get_prerequisites import has_prerequisite
from .get_hierarchies import extract_hierarchy, build_hierarchy_index, get_hierarchy_aware_prerequisite_candidates
from .utils import get_similarity, UnionFind
from .document_store import DocumentStore
 
load_dotenv()
anthropic_api_key = os.getenv("DEEPSEEK_API_KEY")
 
 
def create_knowledge_graph(
    filepath: str,
    start_page: int,
    end_page: int,
    graph: Neo4jGraph,
    entity_llm: dspy.LM,
    prereq_llm: dspy.LM,
    document_store: DocumentStore = None,
):
    """
    Loads a PDF, extracts entities, hierarchy, and prerequisites,
    and saves them to a Neo4j graph.
    """
    # ── 1. Document Loading ──────────────────────────────────────────────
    print(f"Loading document: {filepath}")
    reader = PdfReader(filepath)
    documents = []
    if start_page > len(reader.pages) or end_page < start_page:
        raise ValueError('Invalid page range provided.')
 
    for i in range(start_page - 1, end_page):
        page = reader.pages[i]
        text = page.extract_text()
        if text.strip():
            documents.append(Document(page_content=text))
 
    if not documents:
        print("No content found in the specified page range.")
        return
 
    if document_store is not None:
        print("Adding documents to vector store...")
        document_store.add_documents(documents)
 
    # ── 2. Extract and Deduplicate Entities ──────────────────────────────
    print("Extracting and deduplicating entities...")
    entity_appearance = {}
    all_entities = set()
    for i, doc in enumerate(documents):
        with dspy.context(lm=entity_llm):
            entities = get_entities(doc.page_content)
            entities = [e.strip().lower() for e in entities]
            refined_entities = refine_entities(doc.page_content, entities)
            all_entities.update(refined_entities)
            for entity in refined_entities:
                if entity not in entity_appearance:
                    entity_appearance[entity] = i + 1
    all_entities = list(all_entities)
 
    uf = UnionFind(len(all_entities))
    for i in range(len(all_entities)):
        for j in range(i + 1, len(all_entities)):
            if get_similarity(all_entities[i], all_entities[j]) > 0.7:
                uf.union(i, j)
 
    similar_terms = {}
    for i in range(len(all_entities)):
        root = uf.find(i)
        similar_terms.setdefault(root, []).append(all_entities[i])
 
    deduplicated_entities = [min(group, key=len) for group in similar_terms.values()]
 
    # ── 3. Hierarchy Extraction ────────────────────────────────────────
    print("Extracting concept hierarchy...")
    document_texts = [doc.page_content for doc in documents]
    hierarchy_pairs = extract_hierarchy(
        llm=entity_llm,
        concepts=deduplicated_entities,
        entity_appearance=entity_appearance,
        document_texts=document_texts,
    )
    hierarchy_index = build_hierarchy_index(hierarchy_pairs, deduplicated_entities)
    print(f"  Found {len(hierarchy_pairs)} containment relationships")
 
    # ── 4. Prerequisite Extraction (hierarchy-aware) ─────────────────────
    print("Extracting prerequisites...")
    all_relations = set()
 
    candidate_concept_pairs = get_hierarchy_aware_prerequisite_candidates(
        deduplicated_entities, hierarchy_index
    )
 
    def check_pair(i, concept_pair):
        print(f"  Processing candidate {i+1} / {len(candidate_concept_pairs)}")
        return concept_pair, has_prerequisite(prereq_llm, concept_pair).is_prereq
 
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(check_pair, i, pair): pair
            for i, pair in enumerate(candidate_concept_pairs)
        }
        for future in as_completed(futures):
            concept_pair, is_prereq = future.result()
            if is_prereq:
                all_relations.add(concept_pair)
 
    # ── 5. Construct and Save Graph ──────────────────────────────────────
    print("Constructing and saving graph to Neo4j...")
    nodes_dict = {name: Node(id=name, type='Entity') for name in deduplicated_entities}
    nodes = list(nodes_dict.values())
    relationships = []
 
    for r in all_relations:
        subj = nodes_dict[r[0]]
        obj = nodes_dict[r[1]]
        relationships.append(Relationship(source=subj, target=obj, type='PREREQUISITE_OF'))
 
    for parent, child in hierarchy_pairs:
        parent_node = nodes_dict[parent]
        child_node = nodes_dict[child]
        relationships.append(Relationship(source=parent_node, target=child_node, type='CONTAINS'))
 
    graph_doc = GraphDocument(source=documents[0], nodes=nodes, relationships=relationships)
    graph.add_graph_documents(graph_documents=[graph_doc])
 
    n_prereq = sum(1 for r in relationships if r.type == 'PREREQUISITE_OF')
    n_hier = sum(1 for r in relationships if r.type == 'CONTAINS')
    print(f"Successfully added {len(nodes)} nodes, {n_prereq} prerequisite edges, {n_hier} hierarchy edges.")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('filepath', type=str, help='path to the PDF lecture file')
    parser.add_argument('start_page', type=int, help='first page to process (one-index)')
    parser.add_argument('end_page', type=int, help='last page to process (one-index)')
    args = parser.parse_args()
 
    os.environ["NEO4J_URI"] = "bolt://localhost:7689"
    os.environ["NEO4J_USERNAME"] = "neo4j"
    os.environ["NEO4J_PASSWORD"] = "password"
 
    graph_db = Neo4jGraph(refresh_schema=False)
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    dspy.configure(lm=haiku_llm)
 
    create_knowledge_graph(
        filepath=args.filepath,
        start_page=args.start_page,
        end_page=args.end_page,
        graph=graph_db,
        entity_llm=haiku_llm,
        prereq_llm=haiku_llm,
    )
