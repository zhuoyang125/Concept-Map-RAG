from typing import List
from pydantic import BaseModel
from llm import CustomLLM

class EntityList(BaseModel):
    entities : List[str]

entity_prompt = """
    Extract key entities from the source text. Extracted entities are subjects or objects.
    This is for an extraction task, please be THOROUGH and accurate to the reference text.

    Return only a comma-separated list of entities and nothing else.
    Text: {text}
    """

def get_entities(llm: CustomLLM, input_data: str) -> EntityList:
    prompt = entity_prompt.format(text=input_data)
    response = llm(prompt)
    response = response.replace("’", "'")
    # parse entities into the EntityList class
    entities = [e.strip() for e in response.split(',') if e.strip()]
    return EntityList(entities=entities)
    
