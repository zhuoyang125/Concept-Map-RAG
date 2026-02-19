import os
import numpy as np
import dspy
import json
from src import LearningPathRAG
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

def check_words_match(true_labels, pred_labels):
    if len(true_labels) != len(pred_labels):
        raise ValueError("Lists must have the same length.")

    matches = np.sum(
        [1 for true, pred in zip(true_labels, pred_labels) if true == pred]
    )
    return matches / len(true_labels)

if __name__ == '__main__':
    test_data_pth = './dataset/retrieval_test.json'
    with open(test_data_pth, 'r') as f:
        retrieval_dataset = json.load(f)
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key, max_tokens=8000)
    rag = LearningPathRAG(llm=haiku_llm) 

    labels = [
    "prerequisites",
    "applications",
    "learning_path",
    "related_concepts",
    "concept_info",
    ]

    true_concepts = [test_obj['target_concept'].lower() for test_obj in retrieval_dataset] 
    true_categories = [test_obj['category'] for test_obj in retrieval_dataset]
    predicted_concepts = []
    predicted_categories = []
    for i, test_obj in enumerate(retrieval_dataset):
        q = test_obj['question']
        response = rag.query(q)
        predicted_concept = response['concept']
        predicted_category = response['category']
        predicted_concepts.append(predicted_concept.lower())
        predicted_categories.append(predicted_category)
        if predicted_concept != true_concepts[i]:
            print(predicted_concept)
            print(true_concepts[i])
    
    # target concept eval
    concepts_match_ratio = check_words_match(true_concepts, predicted_concepts)
    print(f'Concept Extraction Accuracy: {concepts_match_ratio}')

    # category eval
    accuracy = accuracy_score(true_categories, predicted_categories)
    report = classification_report(true_categories, predicted_categories, labels=labels)
    cm = confusion_matrix(true_categories, predicted_categories, labels=labels)

    print(f'Category Classification Accuracy: {accuracy}')
    print('Classification Report\n', report)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual Category")
    plt.xlabel("Predicted Category")
    # Adjust layout to prevent labels from being cut off
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
        
    plt.show()






