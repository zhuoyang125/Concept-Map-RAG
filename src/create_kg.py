import os
import argparse
import dspy
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from typing import Set, Tuple
from pypdf import PdfReader
from skimage.filters import threshold_otsu
from dotenv import load_dotenv

from .get_entities_llm import get_entities, filter_entities, refine_entities
from .get_prerequisites import get_prerequisite_candidates, has_prerequisite
from .feature_prereq_scoring import scoring
from .utils import get_similarity, UnionFind
from .document_store import DocumentStore

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

WEIGHTS = {'sim': 0.25, 'contc': 0.35, 'ppr': 0.25, 'indeg': 0.15}

def create_knowledge_graph(
    filepath: str,
    start_page: int,
    end_page: int,
    graph: Neo4jGraph,
    entity_llm: dspy.LM,
    prereq_llm: dspy.LM,
    prereq_method: str = 'llm',
    document_store: DocumentStore = None,
):
    """
    Loads a PDF, extracts entities and prerequisites, and saves them to a Neo4j graph.

    Args:
        filepath: Path to the PDF lecture file.
        start_page: First page to process (one-indexed).
        end_page: Last page to process (one-indexed).
        graph: An initialized Neo4jGraph object.
        entity_llm: An initialized dspy LM object for entity extraction.
        prereq_llm: An initialized dspy LM object for prerequisite extraction.
        prereq_method: The prerequisite extraction method ('llm' or 'feature').
        document_store: Optional DocumentStore for semantic similarity search.
    """
    # 1. Document Loading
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

    # 1b. Populate document store (if provided)
    if document_store is not None:
        print("Adding documents to vector store...")
        document_store.add_documents(documents)

    # 2. Extract and Deduplicate Entities
    print("Extracting and deduplicating entities...")
    entity_appearance = {}
    all_entities = set()
    for i, doc in enumerate(documents):
        with dspy.context(lm=entity_llm):
            entities = get_entities(doc.page_content)
            entities = [e.strip().lower() for e in entities]
            print(entities)
            filtered_entities = filter_entities(doc.page_content, entities)
            print(filtered_entities)
            all_entities.update(filtered_entities)
            for entity in filtered_entities:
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

    # 3. Prerequisite Extraction
    print(f"Extracting prerequisites using the '{prereq_method}' method...")
    all_relations = set()
    candidate_concept_pairs = get_prerequisite_candidates(deduplicated_entities, entity_appearance)

    if prereq_method == 'llm':
        for i, concept_pair in enumerate(candidate_concept_pairs):
            print(f"  Processing candidate {i+1} / {len(candidate_concept_pairs)}")
            if has_prerequisite(prereq_llm, concept_pair).is_prereq:
                all_relations.add(concept_pair)
    elif prereq_method == 'feature':
        S = scoring(candidate_concept_pairs, WEIGHTS)
        thresh = threshold_otsu(S)
        for concept_pair, score in zip(candidate_concept_pairs, S):
            if score >= thresh:
                all_relations.add(concept_pair)
    
    # 4. Construct and Save Graph
    print("Constructing and saving graph to Neo4j...")
    nodes_dict = {name: Node(id=name, type='Entity') for name in deduplicated_entities}
    nodes = list(nodes_dict.values())
    relationships = []
    for r in all_relations:
        subj = nodes_dict[r[0]]
        obj = nodes_dict[r[1]]
        relationships.append(Relationship(source=subj, target=obj, type='PREREQUISITE_OF'))

    graph_doc = GraphDocument(source=documents[0], nodes=nodes, relationships=relationships)
    graph.add_graph_documents(graph_documents=[graph_doc])
    print(f"Successfully added {len(nodes)} nodes and {len(relationships)} relationships to the graph.")


if __name__ == "__main__":
    # Setup for direct execution
    parser = argparse.ArgumentParser()
    parser.add_argument('filepath', type=str, help='path to the PDF lecture file')
    parser.add_argument('start_page', type=int, help='first page to process (one-index)')
    parser.add_argument('end_page', type=int, help='last page to process (one-index)')
    parser.add_argument('--prereq_method', choices=['llm', 'feature'], default='llm', help='choose prerequisite extraction method')
    args = parser.parse_args()

    os.environ["NEO4J_URI"] = "bolt://localhost:7689"
    os.environ["NEO4J_USERNAME"] = "neo4j"
    os.environ["NEO4J_PASSWORD"] = "password"
    

    graph_db = Neo4jGraph(refresh_schema=False)
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    dspy.configure(lm=haiku_llm)

    # Call the main function with arguments from the command line
    create_knowledge_graph(
        filepath=args.filepath,
        start_page=args.start_page,
        end_page=args.end_page,
        graph=graph_db,
        entity_llm=haiku_llm,
        prereq_llm=haiku_llm,
        prereq_method=args.prereq_method
    )
