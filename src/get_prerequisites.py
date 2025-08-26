import dspy
import torch
from typing import List, Tuple, Dict
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel
from .utils import get_similarity

class BatchPrerequisiteExtraction(dspy.Signature):
    """
    For each concept pair (A, B), return a boolean on whether A is a prerequisite of B.
    Prerequisite means that being familiar with concept A is crucial to learning
    concept B.
    Do not consider cases where concept A is only helpful or related in practice—only
    answer "yes" if concept B truly depends on the knowledge of concept A at a conceptual level.

    Return a list of booleans per concept pair, this list should be the SAME SIZE as 
    number of pairs.
    """

    concept_pairs: str = dspy.InputField(desc="List of concept pairs in the form '(A, B), (C, D)...' ")
    has_prerequisites: List[bool] = dspy.OutputField(
            desc='Return a list of booleans, where each boolean specifies whether the head is a prerequisite of the tail per concept pair.'
            )

class PrerequisiteExtraction(dspy.Signature):
    '''
    Given concept A and concept B, determine if concept A is a *necessary* prerequisite of concept B. 
    A prerequisite means that you cannot fully understand concept B without first understanding concept A.
    Do not consider cases where concept A is only helpful or related in practice—only
    answer "yes" if concept B truly depends on the knowledge of concept A at a conceptual level.
    Provide an explanation for your prediction.

    Examples:
    1. concept A: Python, concept B: Machine Learning -> Answer: No (can learn machine learning in other languages)
    2. concept A: Probability, concept B: Bayes' Rule -> Answer: Yes (Bayes' Rule requires probability concepts like conditional probability)
    3. concept A: Scarcity, concept B: Supply and Demand -> Answer: Yes (Without scarcity, no need to decide on allocation or think about supply and demand)
    4. concept A: Gravity, concept B: Laws of Motion -> Answer: No (While gravity can affect motion, it's not needed to understand the laws of motion fundamentally)
    '''
    concept_a: str = dspy.InputField(desc='concept A')
    concept_b: str = dspy.InputField(desc='concept B')
    # context: str = dspy.InputField(desc='context describing concept A and B')
    is_prereq: bool = dspy.OutputField(desc='if concept A is a prerequisite of concept B')
    explanation: str = dspy.OutputField(desc='explanation for the decision')


def get_prerequisite_candidates(concept_list: List[str], entity_appearance: Dict[str, int]) -> List[Tuple[str, str]]:
    '''
    preprocessing steps to obtain candidate prerequisite pairs, before feeding into LLM.
    '''
    # get concept pairs (a, b) only if b appears after a
    candidate_pairs = set()
    for a in concept_list:
        for b in concept_list:
            if a != b and entity_appearance[a] <= entity_appearance[b]:
                similarity_score = get_similarity(a, b)
                if similarity_score >= 0.3 and similarity_score <= 0.7:
                    candidate_pairs.add((a, b))
    print('num candidate pairs: ', len(candidate_pairs))
    return list(candidate_pairs)

def has_prerequisite_batch(llm: dspy.LM, concept_pairs: List[Tuple[str, str]], batch_size: int = 8) -> List[bool]:
    """
    Process concept pairs in batches.
    
    Args:
        concept_pairs: List of (concept_a, concept_b) tuples
        batch_size: Number of pairs to process per batch
    
    Returns:
        List of booleans, one per concept pair on whether its head is a prerequisite
        of its tail.
    """
    overall_has_prerequisites = []
    
    # Process in batches
    for i in range(0, len(concept_pairs), batch_size):
        print(f'prereq processing batch {i//batch_size + 1} / {len(concept_pairs) // batch_size + 1}')
        batch = concept_pairs[i:i+batch_size]
        
        # Format batch for prompt
        formatted_pairs = ", ".join([
            f"({pair[0]}, {pair[1]})" 
            for pair in batch
        ])
        
        with dspy.settings.context(lm=llm):
            predictor = dspy.Predict(BatchPrerequisiteExtraction)
            result = predictor(concept_pairs=formatted_pairs)
             
        overall_has_prerequisites.extend(result.has_prerequisites) 
    
    return overall_has_prerequisites

def has_prerequisite(llm: dspy.LM, concept_pair: Tuple[str, str]) -> bool:
    '''
    Returns whether the head concept is a prerequisite of the tail concept.
    
    Args:
        concept_pair: (concept_a, concept_b)
        context: context mentioning concept_a and concept_b to aid in deciding

    Returns:
        boolean on whether concept_a is a prerequisite of concept_b.
    '''
    with dspy.settings.context(lm=llm):
        predictor = dspy.Predict(PrerequisiteExtraction)
        result = predictor(concept_a=concept_pair[0], concept_b=concept_pair[1])
    return result

