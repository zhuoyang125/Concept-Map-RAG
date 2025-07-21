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


# prompts
make_cluster_prompt = """
Find one cluster of items from the entities list that are strictly the same entity, just phrased differently (e.g., different tenses, plural/singular, minor spelling variations, or common synonyms).
Do NOT cluster items that are related but not exactly the same (e.g., do not cluster "linear ODEs" with "ODEs", or "2nd order ODEs" with "ODEs").
Return the result as a JSON object with a single field "members" (a list of strings).

Positive Example:
{{
  "members": ["cat", "cats", "kitty"]
}}

If you can't find any cluster, respond with an empty list as such:
{{
  "members": []
}}

Negative Example:
Do NOT cluster these together: ["ODE", "linear ODE", "2nd order ODE"]

Entities: {entities}
"""

validate_cluster_prompt = """
Validate if these items belong in the same cluster.
A cluster should contain items that are the strictly the same entity, just phrased differently (e.g., different tenses, plural/singular, minor spelling variations, or common synonyms).
Do NOT cluster items that are related but not exactly the same (e.g., do not cluster "linear ODEs" with "ODEs", or "2nd order ODEs" with "ODEs").
Return the result as a JSON object with a single field "members" (a list of strings).
Example:
{{
  "members": ["cat", "cats", "kitty"]
}}
cluster: {cluster_members}
"""

choose_representative_prompt = """
Select the best item name to represent the cluster of similar terms, ideally from the cluster.
Prefer shorter names and generalisability across the cluster.
Cluster: {cluster_members}
Return the result as a JSON object with two fields: "representative" (string), "members" (list of strings).
Example:
{{
  "representative": "cat",
  "members": ["cat", "cats", "kitty"]
}}
"""

check_existing_clusters_prompt = """
Determine if the given items can be added to any of the existing clusters.
A cluster should contain items that are the strictly the same entity, just phrased differently (e.g., different tenses, plural/singular, minor spelling variations, or common synonyms).
Do NOT cluster items that are related but not exactly the same (e.g., do not cluster "linear ODEs" with "ODEs", or "2nd order ODEs" with "ODEs").
Return the result as a JSON object with a single field "assignments" (a list of strings, each being the representative of the matching cluster or "None" for no match, in order).
Example:
{{
  "assignments": ["cat", "None", "dog"]
}}
Items: {batch_items}
Clusters: {clusters}
"""

def cluster_items(llm: DspyLM, entities_list: set[str]) -> List[Cluster]:
    clusters = {}
    remaining_items = set(entities_list)
    no_progress_count = 0

    while (len(remaining_items)) > 0:
        print('=' * 100)
        print(f"Remaining items: {remaining_items}")

        # prompt for possible cluster
        prompt = make_cluster_prompt.format(entities=', '.join(remaining_items))
        found_cluster = llm.call_json(prompt)
            
        if found_cluster:
            # validate that cluster
            found_cluster = set(found_cluster['members'])
            prompt = validate_cluster_prompt.format(cluster_members=', '.join(found_cluster))
            updated_cluster = llm.call_json(prompt)
            print('UPDATED CLUSTER: ', updated_cluster) 
            if updated_cluster and 'members' in updated_cluster and len(updated_cluster['members']) > 1:
                updated_cluster = set(updated_cluster['members'])
                no_progress_count = 0

                # choose representative
                prompt = choose_representative_prompt.format(cluster_members=', '.join(updated_cluster))
                representative_response = llm.call_json(prompt)
                representative = representative_response['representative'].strip() if representative_response else next(iter(updated_cluster))

                clusters[representative] = Cluster(
                            representative=representative,
                            members=updated_cluster
                            )
                print('Cluster Found: ', representative, ':', updated_cluster)
                remaining_items = remaining_items - updated_cluster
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
        print(f"Processing remaining items {len(remaining_items)}...")
        items_to_process = list(remaining_items)

        for i in range(0, len(items_to_process), BATCH_SIZE):
            print(f"Processing batch {i // BATCH_SIZE + 1}/{len(items_to_process) // BATCH_SIZE + 1}")
            batch = items_to_process[i:min(i+BATCH_SIZE, len(items_to_process))]

            # if no clusters have been formed so far, create a cluster per item
            if not clusters:
                for item in batch:
                    clusters[item] = Cluster(
                        representative=item,
                        members={item}
                        )
                continue
            

            clusters_str = "; ".join(
                f"{rep}: {', '.join(sorted(cluster.members))}" for rep, cluster in clusters.items()
            )
            prompt = check_existing_clusters_prompt.format(
                batch_items=', '.join(batch),
                clusters=clusters_str
            )
            response = llm.call_json(prompt)

            if not response:
                for i in batch:
                    new_cluster = Cluster(
                            representative=i,
                            members={i}
                            )
                    clusters[i] = new_cluster
            else:
                assignments = [x.strip() for x in response['assignments']]

                for i, assignment in zip(batch, assignments):
                    if assignment and assignment.lower() != 'none' and assignment in clusters:
                        print(f"{i} added to cluster {clusters[assignment]}")
                        clusters[assignment].members.add(i)
                    
                    else:
                        print(f"Creating cluster for {i}")
                        # create a new cluster for this item
                        new_cluster = Cluster(
                            representative=i,
                            members={i}
                            )
                        clusters[i] = new_cluster
    return list(clusters.values())

def cluster_graph(llm: DspyLM, graph: GraphDocument) -> GraphDocument:
    nodes_set = {node.id for node in graph.nodes}
    predicates_set = {r.type for r in graph.relationships}

    node_clusters = cluster_items(llm, nodes_set)
    #predicate_clusters = cluster_items(llm, predicates_set)
    #print(predicate_clusters)

    updated_nodes = [Node(id=cluster.representative, type='Entity') for cluster in node_clusters]
    updated_relationships = []
    existing_relationships = set()

    # one edge across 2 entities
    for r in graph.relationships:
        updated_subj, updated_pred, updated_obj = '', '', ''

        # check subject in node clusters
        for cluster in node_clusters:
            if r.source.id in cluster.members:
                updated_subj = cluster.representative

        # check predicate in predicate clusters
        # for cluster in predicate_clusters:
        #     if r.type in cluster.members:
        #         updated_pred = cluster.representative

        # check object in node clusters
        for cluster in node_clusters:
            if r.target.id in cluster.members:
                updated_obj = cluster.representative

        if updated_subj != updated_obj and (updated_subj, updated_obj) not in existing_relationships:
            # avoid self loops
            updated_relationships.append(Relationship(
                source=Node(id=updated_subj, type='Entity'),
                target=Node(id=updated_obj, type='Entity'),
                type=r.type
                ))
            existing_relationships.add((updated_subj, updated_obj))
    graph.nodes = updated_nodes
    graph.relationships = list(updated_relationships)
    #print(f"final num of relationships: {len(graph.relationships)}")
    return graph
                

