import numpy as np
import json
import dspy
import os
import csv
import random
import warnings
from huggingface_hub import login
from typing import List, Tuple, Dict
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from src import get_entities, scoring
from sklearn.model_selection import StratifiedKFold
from dotenv import load_dotenv

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
huggingface_api_key = os.getenv("HUGGING_FACE_API_KEY")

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

class LectureBankDataloader:
    def __init__(self, data_dir, domain='CS'):
        self.data_dir = data_dir
        self.domain = domain
        self.is_prereq = {}
        self.load_data()

    def load_data(self):
        # create a mapping of topics first
        id_to_topic = {}
        with open(os.path.join(self.data_dir, self.domain + '.topics.tsv')) as topic_f:
            reader = csv.reader(topic_f, delimiter='\t')
            for row in reader:
                id, topic = int(row[0]), row[1]
                id_to_topic[id] = topic

        # read annotations file
        with open(os.path.join(self.data_dir, self.domain + '.annotation.csv')) as anno_f:
            reader = csv.reader(anno_f, delimiter=',')
            for row in reader:
                source_id, target_id, is_prereq = int(row[0]), int(row[1]), int(row[2])
                source, target = id_to_topic[source_id], id_to_topic[target_id]
                # if is_prereq, source is a prerequisite of target
                self.is_prereq[(target, source)] = True if is_prereq == 1 else False
        for i, (k, v) in enumerate(self.is_prereq.items()):
            if i >= 50:
                break

            print(f"{k}: {v}")



WEIGHTS = {'sim': 0.25, 'contc': 0.35, 'ppr': 0.25, 'indeg': 0.15}

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    dataloader = LectureBankDataloader(
            data_dir='../LectureBank/LB-Paper/LectureBankCD/data',
            domain='CV'
            )
    pairs = list(dataloader.is_prereq.keys())
    scores = scoring(pairs, WEIGHTS)
    # dataloader = TestDataLoader(
    #         data_dir='../RefD-dataset/Course',
    #         domain='CS'
    #         )

    # implement 5-fold cross validation
    # skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # pairs = list(dataloader.is_prereq.keys())
    # labels = np.array([int(v) for v in dataloader.is_prereq.values()])
    # ids = np.array([i for i in range(len(pairs))])
    # f1s, accuracies, precisions, recalls = [], [], [], []
    # for train_index, test_index in skf.split(ids, labels):
    #     print('Starting new fold...')
    #     train_pairs, test_pairs = [pairs[i] for i in train_index], [pairs[i] for i in test_index]
    #     train_labels, test_labels = labels[train_index], labels[test_index]
    #     # calibrate threshold using train pairs
    #     train_scores = scoring(train_pairs, weights=WEIGHTS)
    #     max_f1 = 0
    #     best_thresh = 0
    #     for thresh in np.arange(0, 1, 0.05):
    #         train_preds = [1 if s >= thresh else 0 for s in train_scores]
    #         f1 = f1_score(train_labels, train_preds)
    #         if f1 > max_f1:
    #             best_thresh = thresh
    #             max_f1 = f1
    #     test_scores = scoring(test_pairs, weights=WEIGHTS)
    #     test_preds = [1 if s >= best_thresh else 0 for s in test_scores]
    #
    #     f1 = f1_score(test_labels, test_preds)        
    #     accuracy = accuracy_score(test_labels, test_preds)
    #     precision = precision_score(test_labels, test_preds)
    #     recall = recall_score(test_labels, test_preds)
    #     print(f'F1: {f1}, Accuracy: {accuracy}, Recall: {recall}, Precision: {precision}')
    #     f1s.append(f1)
    #     accuracies.append(accuracy)
    #     precisions.append(precision)
    #     recalls.append(recall)
    # print(f'Mean F1: {np.mean(f1s)}, Mean Precision: {np.mean(precisions)}, Mean Recall: {np.mean(recalls)}, Mean Accuracy: {np.mean(accuracies)}')
    

        

        

