import numpy as np
import warnings
import json
import re
import time
import os
import dspy
from huggingface_hub import login
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score
from src import DspyLM, ConceptRanker, get_entities, analyse_entity_relevance

class Context:
    def __init__(self, dataDir):
        self.dataDir = dataDir
        self.captions = {}
        self.conceptList = {}
        self.synonym_to_rep = {}
        self.testNames = []
        self.loadGroundTruth()

    def loadGroundTruth(self):
        # load captions
        for file in os.listdir(self.dataDir):
            if file.endswith('.txt'):
                name = os.path.splitext(file)[0]
                print('processing: ', name)
                with open(os.path.join(self.dataDir, file), 'r') as textfile:
                    ann_file = os.path.join(self.dataDir, name + '.ann')
                    if os.path.exists(ann_file):
                        # load the captions first
                        id_to_name = {}
                        synonym_pairs = []
                        file_captions = []
                        for line in textfile:
                            file_captions.append(line.strip())
                        self.captions[name] = file_captions
                        with open(os.path.join(self.dataDir, name + '.ann'), 'r') as annfile:
                            concepts = set()
                            for line in annfile:
                                if line.startswith('T'):
                                    parts = line.strip().split('\t')
                                    if len(parts) == 3:
                                        entity_id = parts[0]
                                        entity_name = parts[2].strip()
                                        id_to_name[entity_id] = entity_name
                                        concepts.add(entity_name)
                                elif line.startswith('*'): # synonym
                                    parts = line.strip().split()
                                    if len(parts) == 4 and parts[1] == 'Synonym-of':
                                        synonym_pairs.append((parts[2], parts[3]))
                        parent = {}
                        def find(x):
                            while parent[x] != x:
                                parent[x] = parent[parent[x]]
                                x = parent[x]
                            return x

                        def union(x, y):
                            px, py = find(x), find(y)
                            if px != py:
                                parent[py] = px

                        # Initialize parent pointers
                        for eid in id_to_name:
                            parent[eid] = eid

                        # Union synonym pairs
                        for eid1, eid2 in synonym_pairs:
                            if eid1 in parent and eid2 in parent:
                                union(eid1, eid2)

                        # Group by root parent
                        groups = {}
                        for eid in id_to_name:
                            root = find(eid)
                            if root not in groups:
                                groups[root] = set()
                            groups[root].add(id_to_name[eid])

                        # Assign representative (lex smallest) and build mapping
                        for group in groups.values():
                            rep = sorted(group)[0]  # Pick lex smallest as representative
                            for concept in group:
                                self.synonym_to_rep[concept] = rep 

                        self.conceptList[name] = set(id_to_name.values())
                    self.testNames.append(name)

        

    def evaluate_concepts(self, test_name, predicted_concepts):
        predicted_concepts = {concept.lower() for concept in predicted_concepts}
        gt_concepts = {self.synonym_to_rep[concept].lower() for concept in self.conceptList[test_name]}

        true_positives = len(predicted_concepts & gt_concepts)
        false_positives = predicted_concepts - (predicted_concepts & gt_concepts)
        false_negatives = gt_concepts - (predicted_concepts & gt_concepts)
        print('false positives: ', false_positives)
        print('=' * 50)
        print('false negatives: ', false_negatives)
        precision = true_positives / len(predicted_concepts) if predicted_concepts else 0.0
        recall = true_positives / len(gt_concepts) if gt_concepts else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    context = Context('../semeval_articles_test')

        
    # entity extraction code
    # llm = DspyLM('qwen3:32b')
    # dspy.configure(lm=llm)

    login(token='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')
    llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    # llm = dspy.LM('openai/gpt-4.1', api_key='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')
    dspy.configure(lm=llm)

    ranker = ConceptRanker(model_name='sentence-transformers/all-MiniLM-L6-v2',
                           eps=0.1,
                           min_samples=2,
                           top_clusters=None
                           )

    selected_entities = set()

    file_path = 'selected_concepts.json'

    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            selected_entities = json.load(f)
            selected_entities = set(selected_entities)
    else:
        all_entities = set()
        for i, caption in enumerate(context.captions):
            print(f'caption {i+1} / {len(context.captions)}')
            entities = get_entities(llm, caption)
            all_entities.update(entities)

        results = ranker.rank_concepts_dbscan(course_concepts=list(all_entities), max_concepts_per_cluster=20)
        selected_entities = results['selected_concepts']
        with open(file_path, 'w') as f:
            json.dump(selected_entities, f, indent=4)

    print(selected_entities)

    results = context.evaluate_concepts(selected_entities)
    print(results)

