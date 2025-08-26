import dspy
from typing import List
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel


class EntityExtraction(dspy.Signature):
    """
    Extract all possible concepts, technical terms, and entities that are explicitly 
    mentioned in the following text. 
    Be comprehensive—even include terms that might be generic or repeated in different forms.
    """
    text: str = dspy.InputField(desc='input text to extract entities from')
    entities: List[str] = dspy.OutputField(desc='thorough list of concepts')

class EntityFiltering(dspy.Signature):
    '''
    From the candidate concept phrases, select only those that are clearly present, relevant and specific to the document.
    Exclude any that are not explicitly mentioned, are too generic, or do not fit the context. Return the filtered list.
    If there are several concepts with similar semantic meaning, pick the most representative one.
    '''
    text: str = dspy.InputField(desc='input text where candidate entities were extracted from')
    candidate_entities: List[str] = dspy.InputField(desc='list of candidate entities')
    filtered_entiites: List[str] = dspy.OutputField(desc='filtered list of relevant entities')

class EntityRefinement(dspy.Signature):
    '''
    Your task is to refine the list of candidate concepts extracted from a given text.
    From the candidate concept phrases, select only those that are clearly present, relevant and specific to the document.
    If there are several concepts with similar semantic meaning, pick the most representative one.
    If there are any key concepts from the text that are missing from the candidate concepts, include them in.
    Return a list of concepts after refinement.
    '''
    text: str = dspy.InputField(desc='input text where candidate entities were extracted from')
    candidate_entities: List[str] = dspy.InputField(desc='list of candidate entities')
    refined_entiites: List[str] = dspy.OutputField(desc='refined list of relevant entities')

def filter_entities(input_data: str, candidate_entities: List[str]) -> List[str]:
    entity_filter = dspy.Predict(EntityFiltering)
    result = entity_filter(text=input_data, candidate_entities=candidate_entities)
    return result.filtered_entiites

def refine_entities(input_data: str, candidate_entities: List[str]) -> List[str]:
    entity_refiner = dspy.Predict(EntityRefinement)
    result = entity_refiner(text=input_data, candidate_entities=candidate_entities)
    return result.refined_entiites


def get_entities(input_data: str) -> List[str]:
    entity_extractor = dspy.Predict(EntityExtraction)
    result = entity_extractor(text=input_data)
    return result.entities

def analyse_entity_relevance(llm: dspy.LM, main_concept: str, entities: List[str]) -> List[bool]:
    with dspy.settings.context(lm=llm):
        relevance_extractor = dspy.Predict(EntityRelevance)
        result = relevance_extractor(main_concept=main_concept, entities=entities)
    return result.analysis

def get_main_topic(llm: dspy.LM, input_data: str) -> str:
    with dspy.settings.context(lm=llm):
        main_topic_extractor = dspy.Predict(MainTopic)
        result = main_topic_extractor(text=input_data)
    return result.topic

