import dspy
from typing import List
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel
from .utils import get_similarity
from .llm import DspyLM


class EntityExtraction(dspy.Signature):
    """Extract key educational concepts from text"""
    text: str = dspy.InputField(desc='input text to extract entities from')
    entities: List[str] = dspy.OutputField(desc='thorough list of concepts')

class EntityRelevance(dspy.Signature):
    """Analyse if entities are related to a main concept"""
    entities: List[str] = dspy.InputField(desc='list of entities to analyse')
    main_concept: str = dspy.InputField(desc='main concept to compare entities against')
    analysis: List[bool] = dspy.OutputField(desc='for each entity, return a boolean value on whether they are related to the main concept')

def filter_entities(candidate_entities: List[str]) -> List[str]:
    """apply any entity filtering rules here"""
    print('filtering entities...')
    # concept length is not long
    candidate_entities = [entity for entity in candidate_entities if len(entity.split()) < 5]
    
    # filter out concepts with digits
    candidate_entities = [entity for entity in candidate_entities if not any(c.isdigit() for c in entity)]

    # filter out candidates that are very similar
    filtered_candidates = set()
    curr = 0 
    for i in range(len(candidate_entities)):
        for j in range(i+1, len(candidate_entities)):
            curr += 1
            print(f'progress: {curr}/{len(candidate_entities) * (len(candidate_entities) - 1) // 2}')
            if get_similarity(candidate_entities[i], candidate_entities[j]) > 0.9:
                if candidate_entities[i] not in filtered_candidates and candidate_entities[j] not in filtered_candidates:
                    filtered_candidates.add(candidate_entities[i])
            else:
                filtered_candidates.add(candidate_entities[i])
                filtered_candidates.add(candidate_entities[j])
    candidate_entities = list(filtered_candidates)

    print('filtering entities done...')
    return candidate_entities


def get_entities(llm: DspyLM, input_data: str) -> List[str]:
    entity_extractor = dspy.Predict(EntityExtraction)
    result = entity_extractor(text=input_data)
    return result.entities

def analyse_entity_relevance(llm: DspyLM, main_concept: str, entities: List[str]) -> List[bool]:
    relevance_extractor = dspy.Predict(EntityRelevance)
    result = relevance_extractor(main_concept=main_concept, entities=entities)
    return result.analysis

