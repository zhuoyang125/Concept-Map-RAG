import numpy as np
import json
import dspy
import os
import warnings
from huggingface_hub import login
from typing import List, Tuple, Dict
from sklearn.metrics import precision_score, recall_score, f1_score
from src import get_entities, has_prerequisite, has_prerequisite_batch, cluster_items

class TestDataLoader:
    def __init__(self, data_dir: str, domain: str ='CS'):
        valid_domains = ['CS', 'MATH']
        if domain.upper() not in valid_domains:
            raise Exception('domain should be in ', valid_domains)
        
        self.domain = domain
        self.data_dir = data_dir
        self.is_prereq = {}
        self.load_data()

    def load_data(self):
        data_files = os.listdir(self.data_dir)
        if (self.domain + '.edges' not in data_files) and (self.domain + '.edges_neg' not in data_files):
            raise Exception('files are not present in data dir!')
        
        # prerequisites present
        with open(os.path.join(self.data_dir, self.domain + '.edges'), 'r') as f:
            for i, line in enumerate(f.readlines()):
                entities = line.split('\t')
                if len(entities) != 2:
                    raise Exception(f'line {i+1} does not have two concepts')
                self.is_prereq[(entities[1], entities[0])] = True

        # prerequisites present
        with open(os.path.join(self.data_dir, self.domain + '.edges_neg'), 'r') as f:
            for i, line in enumerate(f.readlines()):
                entities = line.split('\t')
                if len(entities) != 2:
                    raise Exception(f'line {i+1} does not have two concepts')
                self.is_prereq[(entities[1], entities[0])] = False

    def evaluate_concepts(self, preds: List[Tuple[str, str]]) -> Dict[str, float]:
        all_pairs = list(self.is_prereq.keys())
        y_true, y_pred = [], []

        pred_set = set(preds)

        for pair in all_pairs:
            is_true_prereq = self.is_prereq[pair]
            is_predicted = pair in pred_set
            
            y_true.append(1 if is_true_prereq else 0)
            y_pred.append(1 if is_predicted else 0)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    dataloader = TestDataLoader(
            data_dir='../RefD-dataset/Course',
            domain='CS'
            )

    login(token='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')
    llm = dspy.LM('gemini/gemini-2.5-pro', api_key='AIzaSyC6XzYU8iBjmtDD8O6UJk4lUEEI57bjcgk')
    # llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    # llm = dspy.LM('openai/gpt-4.1-mini', api_key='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')
    dspy.configure(lm=llm)

    preds = []
    for i, concept_pair in enumerate(list(dataloader.is_prereq.keys())):
        print(f'processing {i+1} / {len(list(dataloader.is_prereq.keys()))}')
        result = has_prerequisite(llm, concept_pair)
        if result.is_prereq:
            preds.append(concept_pair)

        if not result.is_prereq and dataloader.is_prereq[concept_pair]:
            print(result.explanation)
            print(concept_pair)

    results = dataloader.evaluate_concepts(preds)
    print(results)
    

