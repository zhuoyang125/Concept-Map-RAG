from typing import List
from pydantic import BaseModel
from llm import CustomLLM
from dbpedia_spotlight import DBpediaSpotlight

class EntityList(BaseModel):
    entities : List[str]

entity_prompt = """
    Extract key entities from the source text. Extracted entities are subjects or objects.
    This is for an extraction task, please be THOROUGH and accurate to the reference text.

    Return only a comma-separated list of entities and nothing else.
    Text: {text}
    """

def get_entities(llm: CustomLLM, input_data: str, threshold: float = 0.7) -> EntityList:
    prompt = entity_prompt.format(text=input_data)
    response = llm(prompt)
    response = response.replace("’", "'")
    # parse entities into the EntityList class
    entities = [e.strip() for e in response.split(',') if e.strip()]
    print('original entities: ', entities)
    filtered_entities = []

    # run it through DBpediaSpotlight to further filter
    spotlight = DBpediaSpotlight()
    for entity in entities:
        try:
            dbpedia_response = spotlight(entity)
            if 'Resources' in dbpedia_response:
                top_result = max(data['Resources'], key=lambda x: float(x['@similarityScore']))
                if top_result['@similarityScore'] > threshold:
                    filtered_entities.append(entity)
        except Exception as e:
            print(e)
            continue
    print('filtered entities: ', filtered_entities)

    return EntityList(entities=filtered_entities)
    
