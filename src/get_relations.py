from typing import List, Tuple
from pydantic import BaseModel
from get_entities import EntityList
from llm import CustomLLM

class Relation(BaseModel):
    subject: str
    predicate: str
    object: str

    def __hash__(self):
        return hash((self.subject, self.predicate, self.object))

    def __eq__(self, other):
        if isinstance(other, Relation):
            return (self.subject, self.predicate, self.object) == (other.subject, other.predicate, other.object)
        return False


class RelationList(BaseModel):
    relations : List[Relation]

relationship_prompt = """
        Given the following entities extracted from a document: {entities}
        Original text content: {text}

        Extract subject-predicate-object triples from the source text.
        Subject and object must be from the entities list. This is for an extraction task, please be thorough, accurate, and faithful to the text content.

        Return only a list of triples in the format without any additional symbols or text:
        subject, predicate, object
        subject, predicate, object
        ...
        """


def get_relations(llm: CustomLLM, input_data: str, entity_list: List[str]) -> RelationList:
    prompt = relationship_prompt.format(entities=', '.join(entity_list), text=input_data)
    response = llm(prompt)
    response = response.replace("’", "'")
    relations = []
    for line in response.strip().split('\n'):
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3:
            relations.append(Relation(subject=parts[0], predicate=parts[1], object=parts[2]))
    return RelationList(relations=relations)

