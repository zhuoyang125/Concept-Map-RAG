import numpy as np
import warnings
import pickle 
import json
import re
import time
import dspy
import os
from itertools import permutations
from typing import List, Tuple, Dict
from sklearn.metrics import precision_score, recall_score, f1_score
from src import get_entities, has_prerequisite_batch, cluster_items

BATCH_SIZE = 10


class Context:
    def __init__(self, dataDir):
        # self.courseDir = os.path.join(dataDir, 'Dataset/ML/')
        # self.captionFilenameList = ['Captions_machine-learning_Stanford.json', 'Captions_machine-learning_Washington.json']
        # self.conceptFilename = 'CoreConcepts_ML' 
        # self.prereqLabels = 'ML_LabeledFile'
        
        self.courseDir = os.path.join(dataDir, 'Dataset/DSA/')
        self.captionFilenameList = ['Captions_data-structure-and-algorithm_UC-San-Diego.json', 'Captions_algorithms_Stanford.json', 'Captions_algorithms_Princeton.json']
        self.conceptFilename = 'CoreConcepts_DSA'
        self.prereqLabels = 'DSA_LabeledFile'
        
        self.captions = []
        self.conceptList = []
        self.isPrereq = {} # key: (head, tail), value: true if head is prereq of tail
        self.synonymMap = {}
        self.loadGroundTruth()
        
    def loadGroundTruth(self):
        for filename in self.captionFilenameList:
            with open(os.path.join(self.courseDir, filename), 'r') as frCap:
                for line in frCap.readlines():
                    self.captions.append(json.loads(line.strip()))
        with open(self.courseDir+self.conceptFilename, 'r') as frCon:
            for line in frCon.readlines():
                words = line.strip().split("::;")
                self.conceptList.append(words[0])
                for synonym in words:
                    self.synonymMap[synonym.lower()] = words[0].lower()


        self.Cn = len(self.conceptList)
        self.Vn = len(self.captions)
        print('Concept list length:', self.Cn)
        print('Captions length:', self.Vn)

        # load prereqs
        with open(self.courseDir+self.prereqLabels, 'r') as fr:
            for line in fr.readlines():
                words = line.strip().split('\t\t')
                if len(words) < 3:
                    raise Exception("line doesn't have 3 values: ", words)
                head, tail = words[0], words[1]
                if words[2] == '-':
                    self.isPrereq[(head, tail)] = False
                    self.isPrereq[(tail, head)] = False
                elif words[2] == '1-':
                    self.isPrereq[(tail, head)] = True
                elif words[2] == '-1':
                    self.isPrereq[(head, tail)] = True
                elif words[2] == 'w':
                    self.isPrereq[(head, tail)] = True
                    self.isPrereq[(tail, head)] = True
        print('Prerequisites length: ', len(self.isPrereq))

    def evaluate_prerequisites(self, predicted_prerequisites: List[Tuple[str, str]]) -> Dict[str, float]:
        pred_norm = set()
        for head, tail in predicted_prerequisites:
            h = self.synonymMap.get(head.lower(), head.lower())
            t = self.synonymMap.get(tail.lower(), tail.lower())
            pred_norm.add((h, t))

        true_prereqs = {pair for pair, is_true in self.isPrereq.items() if is_true}
        true_non_prereqs = {pair for pair, is_true in self.isPrereq.items() if not is_true}
        
        true_positives = len(pred_norm & true_prereqs)
        false_positives = len(pred_norm & true_non_prereqs)
        false_negatives = len(true_prereqs - pred_norm)
        true_negatives = len(true_non_prereqs - pred_norm)
        
        print(pred_norm & true_non_prereqs)

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }

if __name__ == '__main__':

    warnings.filterwarnings("ignore")
    context = Context('../ACL 2017')

    # create llm
    llm = dspy.LM('gemini/gemini-2.5-flash-lite-preview-06-17', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    # llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDbUR5eLFX9xRq0_8ZSYKazw6OTppKtjuU')
    dspy.configure(lm=llm)

    has_prereqs = has_prerequisite_batch(list(context.isPrereq.keys())) 
    prereq_preds = []
    
    for has_prereq, concept_pair in zip(has_prereqs, list(context.isPrereq.keys())):
        if has_prereq:
            prereq_preds.append(concept_pair)

    result = context.evaluate_prerequisites(prereq_preds)
    print(result)
        

    
