import pandas as pd
import os

MOOCCUBE_DIR = '../MOOCCube'

def load_mooc_info():
    concept_path = os.path.join(MOOCCUBE_DIR, 'entities', 'concept.json')
    course_path = os.path.join(MOOCCUBE_DIR, 'entities', 'course.json')
    course_concept_path = os.path.join(MOOCCUBE_DIR, 'relations', 'course-concept.json')

    concept_df = pd.read_json(concept_path, lines=True)
    courses_df = pd.read_json(course_path, lines=True)
    course_concept_df = pd.read_json(course_concept_path, lines=True)

    course_concepts = {}
    for _, row in course_concept_df.iterrows():
        course_id = row['from_id']
        concept_id = row['to_id']



    
    
