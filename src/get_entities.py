import dspy
from typing import List
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel


class EntityExtraction(dspy.Signature):
    """
    Extract all educational concepts and topics from the following text.
 
    A concept is a distinct, teachable knowledge unit that a student would study —
    something that could reasonably appear as a section heading in a textbook or
    as a learning objective in a course syllabus.
 
    Extract concepts at the level of granularity where a student could be tested on them.
    Do not extract sub-components, properties, or vocabulary that only make sense
    within the context of a broader concept.
    Do not extract people's names, generic academic terms, or variable names.
 
    Be comprehensive — include all genuine concepts mentioned in the text.
    """
    text: str = dspy.InputField(desc='input text to extract entities from')
    entities: List[str] = dspy.OutputField(desc='thorough list of concepts')

class EntityRefinement(dspy.Signature):
    '''
    Refine the list of candidate concepts extracted from educational material.
 
    Keep only concepts that represent distinct, teachable knowledge units — topics
    that a student would study, that could appear as a section heading or learning
    objective in a course syllabus.
 
    Remove any candidate that is:
      - A person's name (authors, researchers, historical figures)
      - A sub-component or property of a broader concept, rather than a concept itself
      - A generic academic term (e.g., "introduction", "overview", "method", "example")
      - A variable name, label, or notation rather than a concept
 
    The test: could a student be meaningfully tested on this as a standalone topic?
    If it only makes sense as vocabulary within another concept, remove it.
 
    Merge candidates that refer to the same concept under a single canonical name.
    Add any important concepts from the text that are missing from the candidate list.
 
    Return the refined list.
    '''
    text: str = dspy.InputField(desc='input text where candidate entities were extracted from')
    candidate_entities: List[str] = dspy.InputField(desc='list of candidate entities')
    refined_entiites: List[str] = dspy.OutputField(desc='refined list of relevant entities')


def refine_entities(input_data: str, candidate_entities: List[str]) -> List[str]:
    entity_refiner = dspy.Predict(EntityRefinement)
    result = entity_refiner(text=input_data, candidate_entities=candidate_entities)
    return result.refined_entiites

def get_entities(input_data: str) -> List[str]:
    entity_extractor = dspy.Predict(EntityExtraction)
    result = entity_extractor(text=input_data)
    return result.entities
