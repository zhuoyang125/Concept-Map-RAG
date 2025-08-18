import numpy as np
import warnings
import json
import re
import time
import os
import dspy
from typing import List, Dict
from huggingface_hub import login
from datasets import load_dataset
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score
from thefuzz import fuzz
from src import DspyLM, ConceptRanker, get_entities, filter_entities, extract_concepts_stat, cluster_items

class TestDataLoader:
    def __init__(self, dataset_name='inspec'):
       self.dataset_name = dataset_name
       # mapping from id to caption/concepts
       self.captions = {}
       self.concepts = {}
       self.ids = []
       self.loadGroundTruth(self.dataset_name)

    def loadGroundTruth(self, dataset_name: str) -> None:
        if dataset_name == 'inspec':
            ds = load_dataset('taln-ls2n/inspec')
            test_ds = ds['test']
            for row in test_ds:
                idx = int(row['id'])
                caption = row['abstract']
                concepts = row['keyphrases']
                self.captions[idx] = caption
                self.concepts[idx] = concepts
                self.ids.append(idx)
        elif dataset_name == 'semeval2017':
            ds = load_dataset("Supraj/SemEval2017")
            train_ds = ds['train']
            for row in train_ds:
                idx = row['id']
                caption = row['paragraph']
                concepts = row['keyphrases']
                self.captions[idx] = caption
                self.concepts[idx] = concepts
                self.ids.append(idx)
            
        else:
            raise Exception('invalid dataset name specified')

    def _fuzz_concepts_match(self, actual_concept, predicted_concept, high_threshold=95, low_threshold=65):
        if len(actual_concept.split()) < 3:
            return fuzz.ratio(actual_concept, predicted_concept) > high_threshold
        else:
            return fuzz.ratio(actual_concept, predicted_concept) > low_threshold

    def evaluate_concepts(self, test_ids: List[int], predicted_concepts: Dict[int, List[str]], use_fuzzy: bool = False) -> Dict[str, float]:
        '''
        test_ids: test ids used for prediction
        predicted_concepts: concepts predicted from captions of test_ids
        '''
        total_true_positives = 0
        total_false_positives = 0
        total_false_negatives = 0

        total_fuzzy_true_positives = 0
        total_fuzzy_false_positives = 0
        total_fuzzy_false_negatives = 0

        for test_id in test_ids:
            predicted_concepts_norm = {concept.lower() for concept in predicted_concepts[test_id]}
            gt_concepts_norm = {concept.lower() for concept in self.concepts[test_id] if concept}

            if use_fuzzy:
                # Fuzzy matching logic
                matched_predicted = set()
                matched_gt = set()
                
                # Find fuzzy matches
                for pred_concept in predicted_concepts_norm:
                    for gt_concept in gt_concepts_norm:
                        if self._fuzz_concepts_match(gt_concept, pred_concept):
                            matched_predicted.add(pred_concept)
                            matched_gt.add(gt_concept)
                            break  # Each predicted concept matches at most one GT concept
            
                fuzzy_true_positives = len(matched_predicted)
                fuzzy_false_positives = len(predicted_concepts_norm - matched_predicted)
                fuzzy_false_negatives = len(gt_concepts_norm - matched_gt)

                total_fuzzy_true_positives += fuzzy_true_positives
                total_fuzzy_false_positives += fuzzy_false_positives
                total_fuzzy_false_negatives += fuzzy_false_negatives

            # Exact matching (original logic)
            true_positives = len(predicted_concepts_norm & gt_concepts_norm)
            false_positives = len(predicted_concepts_norm - gt_concepts_norm)
            false_negatives = len(gt_concepts_norm - predicted_concepts_norm)
            
            print('false positives: ', predicted_concepts_norm - gt_concepts_norm)
            print('false negatives: ', gt_concepts_norm - predicted_concepts_norm)
            print('=' * 50)
        
            total_true_positives += true_positives
            total_false_positives += false_positives
            total_false_negatives += false_negatives

        precision = (
            total_true_positives / (total_true_positives + total_false_positives)
            if (total_true_positives + total_false_positives) > 0 else 0.0
        )
        recall = (
            total_true_positives / (total_true_positives + total_false_negatives)
            if (total_true_positives + total_false_negatives) > 0 else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0 else 0.0
        )
        if use_fuzzy:
            fuzzy_precision = (
                total_fuzzy_true_positives / (total_fuzzy_true_positives + total_fuzzy_false_positives)
                if (total_fuzzy_true_positives + total_fuzzy_false_positives) > 0 else 0.0
            )
            fuzzy_recall = (
                total_fuzzy_true_positives / (total_fuzzy_true_positives + total_fuzzy_false_negatives)
                if (total_fuzzy_true_positives + total_fuzzy_false_negatives) > 0 else 0.0
            )
            fuzzy_f1 = (
                2 * fuzzy_precision * fuzzy_recall / (fuzzy_precision + fuzzy_recall)
                if (fuzzy_precision + fuzzy_recall) > 0.0 else 0.0
            )
            return {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'total_true_positives': total_true_positives,  # renamed
                'total_false_positives': total_false_positives,  # renamed
                'total_false_negatives': total_false_negatives,  # renamed
                'fuzzy_precision': fuzzy_precision,
                'fuzzy_recall': fuzzy_recall,
                'fuzzy_f1': fuzzy_f1,
                'total_fuzzy_true_positives': total_fuzzy_true_positives,  # renamed
                'total_fuzzy_false_positives': total_fuzzy_false_positives,  # renamed
                'total_fuzzy_false_negatives': total_fuzzy_false_negatives,  # renamed
            }
        else:
            return {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'total_true_positives': total_true_positives,
                'total_false_positives': total_false_positives,
                'total_false_negatives': total_false_negatives,
            }

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    dataloader = TestDataLoader('inspec')

        
    # entity extraction code
    # llm = DspyLM('qwen3:32b')
    # dspy.configure(lm=llm)

    login(token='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')
    flash_llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    flash_lite_llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    # llm = dspy.LM('openai/gpt-4.1-mini', api_key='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')
    dspy.configure(lm=flash_lite_llm)

    # ranker = ConceptRanker(model_name='sentence-transformers/all-MiniLM-L6-v2',
    #                        eps=0.1,
    #                        min_samples=2,
    #                        top_clusters=None
    #                        )
    predicted_concepts = {}
    for i, test_id in enumerate(dataloader.ids):
        print(f"Processing {i+1} / {len(dataloader.ids)}")
        # stat_entities =  extract_concepts_stat(dataloader.captions[test_id])
        llm_entities = get_entities(flash_lite_llm, dataloader.captions[test_id])
        # clusters  = cluster_items(llm_entities)
        # print(filtered_entities)
        # print(dataloader.concepts[test_id])
        # combining them
        # combined_entities = set(llm_entities + stat_entities)
        filtered_entities = filter_entities(flash_lite_llm, dataloader.captions[test_id], list(llm_entities))
        # clusters = cluster_items(filtered_entities)
        predicted_concepts[test_id] = filtered_entities

        # print(clusters)
        # dataloader.evaluate_concepts([test_id], {test_id: [cluster.representative for cluster in clusters]}, use_fuzzy=True)

        # selected_entities = results['selected_concepts']
        # main_topic = get_main_topic(dataloader.captions[test_id])
        # is_relevant = analyse_entity_relevance(main_topic, entities)
        # filtered_entities = [entity for entity, relevance in zip(entities, is_relevant) if relevance]
        # clusters = cluster_items(entities)
        # selected_entities = [cluster.representative for cluster in clusters]
    overall_results = dataloader.evaluate_concepts(dataloader.ids, predicted_concepts, use_fuzzy=True)
    print(overall_results)


    # results = ranker.rank_concepts_dbscan(course_concepts=list(all_entities), max_concepts_per_cluster=20)
    # selected_entities = results['selected_concepts'
