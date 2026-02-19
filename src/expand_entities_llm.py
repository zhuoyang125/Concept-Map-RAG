import dspy
from typing import List, Dict

class EntityExpansion(dspy.Signature):
    """
    Based on the provided course name, course description, existing course concepts, and course video subtitles, generate a set of new course concepts that summarize the course content.
    Format Indicator: Please strictly adhere to the following requirements:
    The generated course concepts must be directly relevant to the course content and represent core knowledge points or technical terms.
    Avoid generating overly general concepts.
    The generated concepts must be diverse and non-redundant, avoiding repetition with existing course concepts if provided.
    Generate at least 30 course-related concepts.
    Separate concepts using spaces without including additional content, punctuation, or formatting.

    Example: Below is an example for reference: 
        Course Name: Natural Disasters (Self-Paced); 
        Course Description: Explore the causes ... ; 
        Existing Course Concepts: Climate-Change, Natural-Disasters, ... ; 
        Course Video Subtitles: Natural disasters often occur ... ; 
        Output: Prediction Annotation ... The above example is for demonstration purposes only.
    The final generated concepts should be richer and adhere to the specified requirements.
    """
    candidate_entities: Dict = dspy.InputField(desc='dictionary of course information')
    expanded_entities: List[str] = dspy.OutputField(desc='expanded list of related concepts')

def expand_entities(input_data: Dict) -> List[str]:
    entity_expander = dspy.Predict(EntityExpansion)
    result = entity_expander(candidate_entities=input_data)
    return result.expanded_entities

