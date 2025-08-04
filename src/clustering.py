import dspy
from pydantic import BaseModel
from typing import List, Set, Optional, Dict
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from .llm import DspyLM

class Cluster(BaseModel):
    representative: str
    members: set[str]

class StringList(BaseModel):
    items: List[Optional[str]]

LOOP_N = 2
BATCH_SIZE = 8

class ClusterExtraction(dspy.Signature):
    '''
    Find one cluster of items from the entities list that are exactly the same entity, just phrased
    with different word order, spelling or grammatical form.
    Do not cluster items that are related, broader, narrower, or have different modifiers, even if they are similar in meaning.
    
    GOOD EXAMPLE: cluster "margin of profit" and "profit margin"

    BAD EXAMPLE: cluster 'pixel by pixel metric' and 'objective image quality metric': whie they are highly related, they do not refer to the same entity.

    If no cluster is found, return an EMPTY list.
    '''
    entity_list: List[str] = dspy.InputField(desc='list of entities from which to find a cluster')
    cluster: List[str] = dspy.OutputField(desc='list of entities belonging to a cluster')

class ClusterValidation(dspy.Signature):
    '''
    Validate if these items belong in the same cluster.
    A cluster should contain items that are the strictly the same entity, just phrased differently (e.g., different tenses, plural/singular, different word order).
    Do not cluster items that are related, broader, narrower, or have different modifiers, even if they are similar in meaning.
    
    GOOD EXAMPLE: cluster "margin of profit" and "profit margin"

    BAD EXAMPLE: cluster 'pixel by pixel metric' and 'objective image quality metric': whie they are highly related, they do not refer to the same entity.

    If no cluster is found, return an EMPTY list.
    '''
    cluster: List[str] = dspy.InputField(desc='original cluster to be validated')
    validated_cluster: List[str] = dspy.OutputField(desc='validated cluster')

class ClusterRepresentative(dspy.Signature):
    '''
    Given a list of entities belonging to a cluster, where they share similar semantic meaning, return 
    an entity from that cluster that best represents that cluster.
    '''
    cluster: List[str] = dspy.InputField(desc='list of entities from a cluster')
    representative: str = dspy.OutputField(desc='representative name of this cluster')

class CheckExistingClusters(dspy.Signature):
    '''
    Determine if the given entities can be added to any of the existing clusters.
    A cluster should contain items that are the strictly the same entity, just phrased differently (e.g., different tenses, plural/singular, minor spelling variations, or common synonyms).
    Do NOT cluster items that are related but not exactly the same (e.g., do not cluster "linear ODEs" with "ODEs", or "2nd order ODEs" with "ODEs").
    '''
    entity_list: List[str] = dspy.InputField(desc='list of entities of which to potentially match to clusters')
    cluster_list: List[str] = dspy.InputField(desc='list of clusters to try to match entities to')
    cluster_assignments: List[Optional[str]] = dspy.OutputField(desc='list of cluster representatives where each is the cluster where that item belongs to, or None if no match. THIS LIST LENGTH IS SAME AS ITEMS LIST LENGTH')

def cluster_items(entities_list: List[str]) -> List[Cluster]:
    clusters = {}
    remaining_items = set(entities_list)
    no_progress_count = 0

    while (len(remaining_items)) > 0:
        # print('=' * 100)
        # print(f"Remaining items: {remaining_items}")

        # prompt for possible cluster
        cluster_extractor = dspy.Predict(ClusterExtraction) 
        found_cluster = cluster_extractor(entity_list=remaining_items)
        if len(found_cluster.cluster) > 1:
            # validate that cluster
            found_cluster = set(found_cluster.cluster)

            cluster_validator = dspy.Predict(ClusterValidation)
            validated_cluster = cluster_validator(cluster=found_cluster).validated_cluster

            if len(validated_cluster) > 1:
                no_progress_count = 0

                # choose representative
                representative_extractor = dspy.Predict(ClusterRepresentative)
                cluster_rep = representative_extractor(cluster=validated_cluster).representative

                clusters[cluster_rep] = Cluster(
                            representative=cluster_rep,
                            members=validated_cluster
                            )
                # print('Cluster Found: ', cluster_rep, ':', validated_cluster)
                remaining_items = remaining_items - set(validated_cluster)
                continue
            no_progress_count += 1

            if no_progress_count >= LOOP_N or len(remaining_items) == 0:
                break
        else:
            no_progress_count += 1
            if no_progress_count >= LOOP_N or len(remaining_items) == 0:
                break
                
    # handle remaining entities, process in batches
    if len(remaining_items) > 0:
        # print(f"Processing remaining items {len(remaining_items)}...")
        items_to_process = list(remaining_items)

        for i in range(0, len(items_to_process), BATCH_SIZE):
            # print(f"Processing batch {i // BATCH_SIZE + 1}/{len(items_to_process) // BATCH_SIZE + 1}")
            batch = items_to_process[i:min(i+BATCH_SIZE, len(items_to_process))]

            # if no clusters have been formed so far, create a cluster per item
            if not clusters:
                for item in batch:
                    # print(item)
                    clusters[item] = Cluster(
                        representative=item,
                        members={item}
                        )
                continue
            

            clusters_str = "; ".join(
                f"{rep}: {', '.join(sorted(cluster.members))}" for rep, cluster in clusters.items()
            )

            existing_cluster_checker = dspy.Predict(CheckExistingClusters)
            cluster_assignments = existing_cluster_checker(
                    entity_list=batch,
                    cluster_list=clusters_str
                    ).cluster_assignments

            for i, assignment in zip(batch, cluster_assignments):
                if assignment and assignment.lower() != 'none' and assignment in clusters:
                    # print(f"{i} added to cluster {clusters[assignment]}")
                    clusters[assignment].members.add(i)
                
                else:
                    # print(f"Creating cluster for {i}")
                    # create a new cluster for this item
                    new_cluster = Cluster(
                        representative=i,
                        members={i}
                        )
                    clusters[i] = new_cluster
    return list(clusters.values())

