import dspy
import torch
from typing import List, Tuple, Dict
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel
from .utils import get_similarity

class PrerequisiteExtraction(dspy.Signature):
    '''
    Given concept A and concept B, determine if concept A is a *necessary* prerequisite of concept B.
    A prerequisite means that you cannot fully understand concept B without first understanding concept A.
    Do not consider cases where concept A is only helpful or related in practice—only
    answer "yes" if concept B truly depends on the knowledge of concept A at a conceptual level.
    Provide an explanation for your prediction.
    Examples are provided in the form of a concept pair and label (A)
    '''
    concept_a: str = dspy.InputField(desc='concept A')
    concept_b: str = dspy.InputField(desc='concept B')
    examples: str = dspy.InputField(desc='examples')
    is_prereq: bool = dspy.OutputField(desc='if concept A is a prerequisite of concept B')
    explanation: str = dspy.OutputField(desc='explanation for the decision')


class PrerequisiteJudge(dspy.Signature):
    '''
    You are a judge deciding whether concept A is a necessary prerequisite of concept B.
    You are given two analyses:
      - Forward analysis: does A→B hold? (is A a prerequisite of B?)
      - Backward analysis: does B→A hold? (is B a prerequisite of A?)
    Use both analyses to make a final, calibrated verdict.
    If both directions are true the relationship is likely bidirectional or the concepts are too tightly coupled
    to form a directed prerequisite — lean toward False.
    If only the forward direction is true, that is the strongest signal for A→B.
    '''
    concept_a: str = dspy.InputField(desc='concept A')
    concept_b: str = dspy.InputField(desc='concept B')
    forward_is_prereq: bool = dspy.InputField(desc='forward analysis verdict: is A a prerequisite of B?')
    forward_explanation: str = dspy.InputField(desc='explanation from the forward analysis')
    backward_is_prereq: bool = dspy.InputField(desc='backward analysis verdict: is B a prerequisite of A?')
    backward_explanation: str = dspy.InputField(desc='explanation from the backward analysis')
    is_prereq: bool = dspy.OutputField(desc='final verdict: is A a necessary prerequisite of B?')
    explanation: str = dspy.OutputField(desc='explanation for the final verdict')


def get_prerequisite_candidates(concept_list: List[str], entity_appearance: Dict[str, int]) -> List[Tuple[str, str]]:
    '''
    preprocessing steps to obtain candidate prerequisite pairs, before feeding into LLM.
    '''
    # get concept pairs (a, b) only if b appears after a
    candidate_pairs = set()
    for a in concept_list:
        for b in concept_list:
            if a != b:
                similarity_score = get_similarity(a, b)
                if similarity_score >= 0.3 and similarity_score <= 0.7:
                    candidate_pairs.add((a, b))
    print('num candidate pairs: ', len(candidate_pairs))
    return list(candidate_pairs)

def has_prerequisite(llm: dspy.LM, concept_pair: Tuple[str, str], few_shot_egs: str = None):
    '''
    Returns whether concept_a is a prerequisite of concept_b using three LLM calls:
      1. Forward analysis  (A→B)
      2. Backward analysis (B→A)
      3. Judge: reconciles both analyses into a final verdict

    Args:
        concept_pair: (concept_a, concept_b)
        few_shot_egs: optional few-shot examples string

    Returns:
        Judge result object with .is_prereq and .explanation
    '''
    a, b = concept_pair
    examples = str(few_shot_egs)

    with dspy.settings.context(lm=llm):
        predictor = dspy.Predict(PrerequisiteExtraction)
        judge = dspy.Predict(PrerequisiteJudge)

        forward = predictor(concept_a=a, concept_b=b, examples=examples)
        backward = predictor(concept_a=b, concept_b=a, examples=examples)

        result = judge(
            concept_a=a,
            concept_b=b,
            forward_is_prereq=forward.is_prereq,
            forward_explanation=forward.explanation,
            backward_is_prereq=backward.is_prereq,
            backward_explanation=backward.explanation,
        )

    return result

