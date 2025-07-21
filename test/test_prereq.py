import numpy as np
import warnings
import pickle 
import json
import re
import time
import os
from itertools import permutations
from sklearn.metrics import precision_score, recall_score, f1_score
from src import CustomLLM, ConceptRanker, get_entities, get_prerequisites, cluster_items

BATCH_SIZE = 10


class Context:
    def __init__(self, dataDir):
        # self.courseDir = '../rawdata/Dataset/ML/'
        # self.captionFilenameList = ['Captions_machine-learning_Stanford.json', 'Captions_machine-learning_Washington.json']
        # self.conceptFilename = 'CoreConcepts_ML'
        # self.dataStructureDir = '../datastructure/20170109/ML/'
        
        self.courseDir = os.path.join(dataDir, 'Dataset/DSA/')
        self.captionFilenameList = ['Captions_data-structure-and-algorithm_UC-San-Diego.json', 'Captions_algorithms_Stanford.json', 'Captions_algorithms_Princeton.json']
        self.conceptFilename = 'CoreConcepts_DSA'
        self.prereqLabels = 'DSA_LabeledFile'
        
        self.captions = []
        self.conceptList = []
        self.isPrereq = {} # key: (head, tail), value: true if head has tail as prereq
        self.synonymMap = {}
        self.loadGroundTruth()
        
    def loadGroundTruth(self):
        for filename in self.captionFilenameList:
            with open(self.courseDir+filename, 'r') as frCap:
                for line in frCap.readlines():
                    self.captions.append(json.loads(line.strip()))
        with open(self.courseDir+self.conceptFilename, 'r') as frCon:
            for line in frCon.readlines():
                words = line.strip().split("::;")
                self.conceptList.append(words[0])
                for synonym in words:
                    self.synonymMap[words[0]] = synonym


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

    def evaluate_prerequisites(self, predicted_prerequisites):
        preq_norm = set()
        for head, tail in predicted_prerequisites:
            h = self.synonymMap.get(head.lower(), head.lower())
            t = self.synonymMap.get(tail.lower(), tail.lower())
            pred_norm.add((h, t))

        true_prereqs = {pair for pair, is_true in self.isPrereq.items() if is_true}
        
        true_positives = len(pred_norm & true_prereqs)
        precision = true_positives / len(pred_norm) if pred_norm else 0.0
        recall = true_positives / len(true_prereqs) if true_prereqs else 0.0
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
    llm = CustomLLM('gemma3n:e4b')


    ordered_pairs = list(permutations(context.conceptList, 2))
    predicted_prerequisites = set()
    start_idx = 0
    
    if os.path.exists('predicted_prerequisites.pkl'):
        with open('predicted_prerequisites.pkl', 'rb') as f:
            predicted_prerequisites, start_idx = pickle.load(f)
    
    remaining_pairs = ordered_pairs[start_idx:]
    for i in range(start_idx, len(remaining_pairs)):
        print(f"pair {i + 1} / {len(remaining_pairs)}")
        pair = remaining_pairs[i]
        if get_prerequisites(llm, pair[0], pair[1]):
            predicted_prerequisites.add(pair)
        with open('predicted_prerequisites.pkl', 'wb') as f:
            pickle.dump((predicted_prerequisites, i), f)

    results = evaluate_prerequisites(predicted_prerequisites)
    print(results)

    
