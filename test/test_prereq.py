import numpy as np
import json
import dspy
import os
import random
import warnings
from huggingface_hub import login
from typing import List, Tuple, Dict
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from src import get_entities, has_prerequisite
from sklearn.model_selection import StratifiedKFold

class TestDataLoader:
    def __init__(self, data_dir: str, domain: str ='CS'):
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


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    dataloader = TestDataLoader(
            data_dir='../RefD-dataset/Course',
            domain='CS'
            )

    login(token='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')
    llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDx5DPGsIcop08h_l0Ppip-R9eweSsk8yU')
    # llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    # llm = dspy.LM('openai/gpt-4.1-mini', api_key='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')
    dspy.configure(lm=llm)

    # implement 5-fold cross validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pairs = list(dataloader.is_prereq.keys())
    labels = np.array([int(v) for v in dataloader.is_prereq.values()])
    ids = np.array([i for i in range(len(pairs))])
    f1s, accuracies, precisions, recalls = [], [], [], []
    for train_index, test_index in skf.split(ids, labels):
        train_pairs, test_pairs = [pairs[i] for i in train_index], [pairs[i] for i in test_index]
        train_labels, test_labels = labels[train_index], labels[test_index]
        few_shot_ids = random.sample([i for i in range(len(train_pairs))], k=5)
        few_shot_examples = []
        for i in few_shot_ids:
            eg_pair = train_pairs[i]
            eg_label = train_labels[i]
            if eg_label:
                few_shot_examples.append(f"concept A: {eg_pair[0]} concept B: {eg_pair[1]} label: True (A is a prerequisite of B)")
            else:
                few_shot_examples.append(f"concept A: {eg_pair[0]} concept B: {eg_pair[1]} label: False (A is not a prerequisite of B)")
        test_preds = []
        for test_pair in test_pairs:
            results = has_prerequisite(llm, test_pair, str(few_shot_examples))
            if results.is_prereq:
                test_preds.append(1)
            else:
                test_preds.append(0)
        f1 = f1_score(test_labels, test_preds)        
        accuracy = accuracy_score(test_labels, test_preds)
        precision = precision_score(test_labels, test_preds)
        recall = recall_score(test_labels, test_preds)
        print(f'F1: {f1}, Accuracy: {accuracy}, Recall: {recall}, Precision: {precision}')
        f1s.append(f1)
        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
    print(f'Mean F1: {np.mean(f1s)}, Mean Precision: {np.mean(precisions)}, Mean Recall: {np.mean(recalls)}, Mean Accuracy: {np.mean(accuracies)}')
    

        

        

