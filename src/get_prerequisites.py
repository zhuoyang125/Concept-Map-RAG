import dspy
import torch
from typing import List, Tuple, Dict
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel
from .utils import get_similarity
from .llm import DspyLM

class BatchPrerequisiteExtraction(dspy.Signature):
    """
    For each concept pair (A, B), return ONLY a float in [-1, 1].
    -1 means B is definitely a prerequisite of A,
    1 means A is definitely a prerequisite of B,
    0 means no prerequisite relationship.
    Values in [0, 1] represent confidence that A is a prerequisite of B.
    Values in [-1, 0] represent confidence that B is a prerequisite of A.

    Return scores as a comma-separated list in the same order as the input pairs.
    """

    concept_pairs: str = dspy.InputField(desc='list of concept pairs in the format: "1. A1, B1; 2. A2, B2"')
    relation_scores: List[float] = dspy.OutputField(
            desc='Return ONLY comma-separated floats in [-1, 1]. Do not include any other text.'
            )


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

def has_prerequisite_batch(llm: DspyLM, concept_pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
    """
    Process concept pairs in batches.
    
    Args:
        llm: DspyLM instance
        concept_pairs: List of (concept_a, concept_b) tuples
        batch_size: Number of pairs to process per batch
    
    Returns:
        List of relation scores corresponding to input pairs
    """
    all_scores = []
    
    # Process in batches
    for i in range(0, len(concept_pairs), batch_size):
        batch = concept_pairs[i:i+batch_size]
        
        # Format batch for prompt
        formatted_pairs = "; ".join([
            f"{j+1}. {pair[0]}, {pair[1]}" 
            for j, pair in enumerate(batch)
        ])
        
        try:
            with dspy.context(lm=llm):
                predictor = dspy.Predict(BatchPrerequisiteExtraction)
                result = predictor(concept_pairs=formatted_pairs)
            
            # Parse comma-separated scores
            scores = result.relation_scores
            
            # Validate we got the right number of scores
            if len(scores) != len(batch):
                print(f"Warning: Expected {len(batch)} scores, got {len(batch_scores)}")
                # Pad with zeros if needed
                while len(batch_scores) < len(batch):
                    batch_scores.append(0.0)
            
            all_scores.extend(scores[:len(batch)])
            
        except Exception as e:
            print(f"Error processing batch {i//batch_size + 1}: {e}")
            # Add zeros for failed batch
            all_scores.extend([0.0] * len(batch))
    
    return all_scores
