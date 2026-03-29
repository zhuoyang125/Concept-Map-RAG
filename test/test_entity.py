import numpy as np
import os
import dspy
from typing import List, Dict
from huggingface_hub import login
from datasets import load_dataset
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score
from thefuzz import fuzz
from enum import Enum
from src import get_entities, filter_entities, refine_entities, extract_concepts_stat
from dotenv import load_dotenv

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
huggingface_api_key = os.getenv("HUGGING_FACE_API_KEY")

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
            test_ds = ds['test']
            for row in test_ds:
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
                'total_true_positives': total_true_positives,  
                'total_false_positives': total_false_positives,  
                'total_false_negatives': total_false_negatives, 
                'fuzzy_precision': fuzzy_precision,
                'fuzzy_recall': fuzzy_recall,
                'fuzzy_f1': fuzzy_f1,
                'total_fuzzy_true_positives': total_fuzzy_true_positives, 
                'total_fuzzy_false_positives': total_fuzzy_false_positives,  
                'total_fuzzy_false_negatives': total_fuzzy_false_negatives, 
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
    class Method(Enum):
        TWO_PASS = 'two_pass'
        STAT = 'stat'

    method = Method.TWO_PASS
    dataloader = TestDataLoader('inspec')

    login(token=huggingface_api_key)
    llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    dspy.configure(lm=llm)
    ratios = []


    predicted_concepts = {}
    for i, test_id in enumerate(dataloader.ids):
        print(f"Processing {i+1} / {len(dataloader.ids)}")
        if method == Method.STAT:
            stat_entities =  extract_concepts_stat(dataloader.captions[test_id])
            refined_entities = refine_entities(dataloader.captions[test_id], list(stat_entities))
            print(refined_entities)
            if refined_entities:
                predicted_concepts[test_id] = refined_entities
            else:
                predicted_concepts[test_id] = []
        elif method == Method.TWO_PASS:
            llm_entities = get_entities(dataloader.captions[test_id])

            # filtered_entities = filter_entities(dataloader.captions[test_id], list(llm_entities))
            predicted_concepts[test_id] = llm_entities

    overall_results = dataloader.evaluate_concepts(dataloader.ids, predicted_concepts, use_fuzzy=True)
    print(overall_results)
