import os
import argparse
import getpass
import pickle
import warnings
import dspy
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from typing import Set, Tuple, List, Dict
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModel
from collections import Counter
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import torch
from huggingface_hub import login
from .clustering import cluster_items
from .llm import LangchainLM, DspyLM
from .get_entities import get_entities, filter_entities
from .get_prerequisites import has_prerequisite_batch, get_prerequisite_candidates

# concept ranker
class ConceptRanker:
    def __init__(self, model_name='bert-base-uncased', eps=0.3, min_samples=2, top_clusters=None):
        """
        Initialize the concept ranker (without seed clusters)
        
        Args:
            model_name: BERT model to use for embeddings
            n_clusters: Number of clusters to create (default 15)
            top_clusters: Number of top clusters to select (default 2)
        """
        self.model_name = model_name
        self.eps = eps
        self.min_samples = min_samples
        self.top_clusters = top_clusters
       
        # Load BERT model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
    
    def get_bert_embedding(self, text: str) -> np.ndarray:
        """
        Get BERT embedding for a single text/concept
        """
        inputs = self.tokenizer(text, return_tensors='pt', 
                               padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use [CLS] token embedding as sentence representation
            embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        
        return embedding
    
    def get_embeddings_batch(self, concepts: List[str]) -> np.ndarray:
        """
        Get BERT embeddings for a batch of concepts (more efficient)
        """
        embeddings = []
        for concept in concepts:
            embedding = self.get_bert_embedding(concept)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    
    def cluster_course_concepts_dbscan(self, course_concepts: List[str]) -> Tuple[np.ndarray, DBSCAN, np.ndarray]:
        """
        Cluster concepts using DBSCAN
        
        Args:
            course_concepts: List of extracted concepts for the course
        
        Returns:
            concept_embeddings: BERT embeddings for all concepts
            dbscan_model: Fitted DBSCAN model
            cluster_labels: Cluster assignment for each concept (-1 = noise)
        """
        print(f"Clustering {len(course_concepts)} course concepts using DBSCAN...")
        concept_embeddings = self.get_embeddings_batch(course_concepts)
        
        
        # Cluster course concepts using precomputed distance matrix
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric='cosine')
        cluster_labels = dbscan.fit_predict(concept_embeddings)
        
        # Print cluster statistics
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        print(f"Found {n_clusters} clusters and {n_noise} noise points")
        
        return concept_embeddings, dbscan, cluster_labels

    def select_central_concepts_from_cluster(self, cluster_concepts: List[str], 
                                           cluster_embeddings: np.ndarray, 
                                           max_concepts: int) -> List[str]:
        """
        Select the most central concepts from a cluster based on distance to centroid
        
        Args:
            cluster_concepts: List of concepts in the cluster
            cluster_embeddings: Embeddings for concepts in the cluster
            max_concepts: Maximum number of concepts to select
        
        Returns:
            selected_concepts: Most central concepts from the cluster
        """
        if len(cluster_concepts) <= max_concepts:
            return cluster_concepts
        
        # Calculate cluster centroid
        centroid = np.mean(cluster_embeddings, axis=0)
        
        # Calculate cosine similarity to centroid for each concept
        similarities = cosine_similarity(cluster_embeddings, centroid.reshape(1, -1)).flatten()
        
        # Get indices of concepts with highest similarity to centroid
        top_indices = np.argsort(similarities)[-max_concepts:][::-1]  # Descending order
        
        # Return the most central concepts
        return [cluster_concepts[i] for i in top_indices]

    def score_clusters_dbscan(self, concept_embeddings: np.ndarray, cluster_labels: np.ndarray) -> Dict:
        """
        Score DBSCAN clusters by size and cohesion
        
        Args:
            concept_embeddings: BERT embeddings for all concepts
            cluster_labels: Cluster assignment for each concept
        
        Returns:
            cluster_info: Dictionary with cluster information and scores
        """
        unique_clusters = set(cluster_labels)
        if -1 in unique_clusters:
            unique_clusters.remove(-1)  # Remove noise label
        
        cluster_info = {}
        
        for cluster_id in unique_clusters:
            # Get concepts in this cluster
            cluster_mask = cluster_labels == cluster_id
            cluster_concepts_emb = concept_embeddings[cluster_mask]
            cluster_size = np.sum(cluster_mask)
            
            # Calculate internal cohesion (average pairwise cosine similarity)
            if cluster_size > 1:
                cluster_similarities = cosine_similarity(cluster_concepts_emb)
                # Get upper triangle (excluding diagonal) for pairwise similarities
                upper_triangle = np.triu(cluster_similarities, k=1)
                cohesion = np.mean(upper_triangle[upper_triangle > 0])
            else:
                cohesion = 1.0  # Single concept cluster has perfect cohesion
            
            # Combined score: size * cohesion (you can adjust this formula)
            combined_score = cluster_size * cohesion
            
            cluster_info[cluster_id] = {
                'size': cluster_size,
                'cohesion': cohesion,
                'combined_score': combined_score
            }
        
        return cluster_info

    def select_top_concepts_dbscan(self, course_concepts: List[str], 
                                   concept_embeddings: np.ndarray,
                                   cluster_labels: np.ndarray, 
                                   cluster_info: Dict, 
                                   max_concepts_per_cluster: int = None) -> Tuple[List[str], Dict]:
        """
        Select central concepts from DBSCAN clusters
        
        Args:
            course_concepts: Original list of course concepts
            concept_embeddings: BERT embeddings for all concepts
            cluster_labels: Cluster assignment for each concept
            cluster_info: Information about each cluster
            max_concepts_per_cluster: Maximum concepts to select per cluster (None = all)
        
        Returns:
            selected_concepts: Selected central concepts
            updated_cluster_info: Updated cluster information with selected concepts
        """
        # Sort clusters by combined score (descending)
        sorted_clusters = sorted(cluster_info.items(), key=lambda x: x[1]['combined_score'], reverse=True)
        
        # Select top clusters if specified
        if self.top_clusters:
            sorted_clusters = sorted_clusters[:self.top_clusters]
        
        selected_concepts = []
        
        for cluster_id, info in sorted_clusters:
            # Get concepts and embeddings in this cluster
            cluster_indices = [i for i, label in enumerate(cluster_labels) if label == cluster_id]
            cluster_concepts = [course_concepts[i] for i in cluster_indices]
            cluster_embeddings = concept_embeddings[cluster_indices]
            
            # Select central concepts from this cluster
            if max_concepts_per_cluster and len(cluster_concepts) > max_concepts_per_cluster:
                selected_cluster_concepts = self.select_central_concepts_from_cluster(
                    cluster_concepts, cluster_embeddings, max_concepts_per_cluster
                )
            else:
                selected_cluster_concepts = cluster_concepts
            
            selected_concepts.extend(selected_cluster_concepts)
            
            # Update cluster info
            cluster_info[cluster_id]['concepts'] = cluster_concepts
            cluster_info[cluster_id]['selected_concepts'] = selected_cluster_concepts
            cluster_info[cluster_id]['selected'] = True
        
        # Mark non-selected clusters
        for cluster_id in cluster_info:
            if cluster_id not in [c[0] for c in sorted_clusters]:
                cluster_indices = [i for i, label in enumerate(cluster_labels) if label == cluster_id]
                cluster_concepts = [course_concepts[i] for i in cluster_indices]
                cluster_info[cluster_id]['selected'] = False
                cluster_info[cluster_id]['concepts'] = cluster_concepts
                cluster_info[cluster_id]['selected_concepts'] = []
        
        return selected_concepts, cluster_info


    def rank_concepts_dbscan(self, course_concepts: List[str], max_concepts_per_cluster: int = None) -> Dict:
        """
        Complete DBSCAN pipeline: cluster concepts and select top ones
        
        Args:
            course_concepts: List of extracted concepts for the course
            max_concepts_per_cluster: Maximum concepts to select per cluster
        
        Returns:
            results: Dictionary containing selected concepts and metadata
        """
        embeddings, dbscan_model, cluster_labels = self.cluster_course_concepts_dbscan(course_concepts)
        cluster_info = self.score_clusters_dbscan(embeddings, cluster_labels)
        selected_concepts, updated_cluster_info = self.select_top_concepts_dbscan(
            course_concepts, embeddings, cluster_labels, cluster_info, max_concepts_per_cluster
        )
        
        # Count noise points
        n_noise = list(cluster_labels).count(-1)
        noise_concepts = [course_concepts[i] for i, label in enumerate(cluster_labels) if label == -1]
        
        results = {
            'selected_concepts': selected_concepts,
            'all_concepts': course_concepts,
            'cluster_labels': cluster_labels,
            'cluster_info': updated_cluster_info,
            'noise_concepts': noise_concepts,
            'n_selected': len(selected_concepts),
            'n_total': len(course_concepts),
            'n_noise': n_noise,
            'n_clusters': len([c for c in updated_cluster_info if updated_cluster_info[c]['selected']])
        }
        
        return results
    

def extract_entities_spotlight(text: str, confidence: float) -> List[str]:
    spotlight = DBpediaSpotlight()
    res = spotlight(query=text, confidence=confidence)
    entities = [e['@surfaceForm'] for e in res['Resources']]
    return entities

if __name__ == '__main__': # remove this during prod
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

    # document loading
    reader = PdfReader(args.filepath)
    total_num_pages = len(reader.pages)
    documents = []

    if args.start_page > total_num_pages:
        raise ValueError('start page is greater than total number of pages!')
    elif args.end_page < args.start_page:
        raise ValueError('end page is smaller than start page!')

    for i in range(total_num_pages):
        page = reader.pages[i]
        text = page.extract_text()
        if text.strip(): # add non-empty page only
            documents.append(text)

    # llm = DspyLM('llama4:scout')
    login(token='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')
    llm = dspy.LM('openai/gpt-4o-mini', api_key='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')
    dspy.configure(lm=llm)

    # extract seeds
    # seed_candidates = set()
    # for doc in documents:
    #     seeds = get_entities(llm, doc)
    #     seed_candidates.update(seeds.entities)
    #
    # vectorizer = TfidfVectorizer(vocabulary=seed_candidates, ngram_range=(1,3), lowercase=True)
    # tfidf_matrix = vectorizer.fit_transform(documents)
    #
    # tfidf_scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
    # seed_scores = dict(zip(vectorizer.get_feature_names_out(), tfidf_scores))
    # sorted_seeds = sorted(seed_scores.items(), key=lambda x:x[1], reverse=True)
    # for seed, score in sorted_seeds:
    #     print(f"{seed}: {score:.4f}")

    # extract entities
    all_entities = set()
    entity_appearance = {}

    for i, doc in enumerate(documents[(args.start_page - 1):args.end_page]):
        # extract from LLM
        entities = get_entities(llm, doc)
        all_entities.update(entities)
        for entity in entities:
            if entity not in entity_appearance:
                entity_appearance[entity] = i
    # filter entities
    all_entities = filter_entities(list(all_entities))
        # # extract from dbspotlight
        # spotlight_entities = extract_entities_spotlight(doc.page_content, confidence=0.3)
        # all_entities.update(spotlight_entities)

    # increase precision with KNN clustering
    ranker = ConceptRanker(model_name='sentence-transformers/all-MiniLM-L6-v2',
                           eps=0.1,
                           min_samples=2,
                           top_clusters=None
                           )
    results = ranker.rank_concepts_dbscan(course_concepts=list(all_entities), max_concepts_per_cluster=20)

    print(f"Total concepts: {results['n_total']}")
    print(f"Number of selected concepts: {results['n_selected']}")
    print(f"Selected concepts: {results['selected_concepts']}")
    selected_entities = results['selected_concepts']
    node_dict = {entity: Node(id=entity) for entity in selected_entities}
    # print(f"Noise concepts: {results['noise_concepts']}")
    # print(f"Number of clusters: {results['n_clusters']}")
    # print(f"Cluster Info: {results['cluster_info']}")
    # perform a round of clustering to remove duplicate entities
    # entity_clusters = cluster_items(llm, selected_entities)
    # selected_entities = [cluster.representative for cluster in entity_clusters]

    # get prerequisites
    relationships = []
    concept_pairs = get_prerequisite_candidates(selected_entities, entity_appearance)
    prerequisite_scores = has_prerequisite_batch(llm, concept_pairs, batch_size=6)
    for (a, b), score in zip(concept_pairs, prerequisite_scores):
        if score > 0.7:
            relationships.append(Relationship(source=node_dict[a], target=node_dict[b], type='prereq of'))
        elif score < -0.7:
            relationships.append(Relationship(source=node_dict[b], target=node_dict[a], type='prereq of'))

        print(f"{a} -> {b}: {score}")

    graph_doc = GraphDocument(source=Document(page_content=text), nodes=list(node_dict.values()), relationships=relationships)
    graph.add_graph_documents(graph_documents=[graph_doc])
