import os
import re
from typing import Dict, List, Tuple, Optional
from langchain_neo4j import Neo4jGraph
import dspy
from dspy import Signature, InputField, OutputField
from .llm import DspyLM

class QueryClassifier(dspy.Module):
    """DSPy module for classifying learning path queries"""
    
    def __init__(self):
        super().__init__()
        self.classifier = dspy.ChainOfThought("question -> category")
    
    def forward(self, question: str) -> str:
        """Classify the query type"""
        return self.classifier(question=question).category

class ConceptExtractor(dspy.Module):
    """DSPy module for extracting the main concept from the query"""
    
    def __init__(self):
        super().__init__()
        self.extractor = dspy.ChainOfThought("question, category -> concept")
    
    def forward(self, question: str, category: str) -> str:
        """Extract the main concept from the question"""
        return self.extractor(question=question, category=category).concept

class ResponseGenerator(dspy.Module):
    """DSPy module for generating natural language responses"""
    
    def __init__(self):
        super().__init__()

        system_prompt = """
        You are a helpful and concise teaching assistant. Your role is to synthesize information and provide a clear, natural language answer to a user's question.
        Do not mention the internal data source names. Respond in well-formatted markdown.
        **Note: for 'category' of learning path, 'results' provides a list of prerequisite nodes each of which has a 'depth_from_target' attribute. 
        'depth_from_target' here refers to the number of hops from the 'concept', where the more hops means that concept is more fundamental.
        ---

        Follow these steps to generate the response:
        1. Review the user's original 'question'.
        2. Understand the 'category' and 'concept' that were extracted from the question.
        3. Analyze the 'results' which contain the data retrieved from a knowledge base. 'results' may contain irrelevant information, use your
           judgement to ignore 'results' that are clearly not relevant to the 'question', 'category' or 'concept'.
        4. Synthesize this information to formulate a comprehensive 'response'.

        question: The user's original question.
        category: The identified category of the question.
        concept: The core concept or entity the user is asking about.
        results: A list of data records retrieved from the knowledge base.
        response: A clear, well-written, and helpful answer in markdown format.
        """

        self.generator = dspy.ChainOfThought(system_prompt)
    
    def forward(self, question: str, category: str, concept: str, results: List[Dict]) -> str:
        """Generate a natural language response"""
        return self.generator(
            question=question,
            category=category, 
            concept=concept,
            results=str(results)
        ).response

class LearningPathRAG:
    def __init__(self, llm: dspy.LM):
        # Environment setup
        os.environ["NEO4J_URI"] = "bolt://localhost:7689"
        os.environ["NEO4J_USERNAME"] = "neo4j"
        os.environ["NEO4J_PASSWORD"] = "password"
        
        # Setup DSPy
        dspy.settings.configure(lm=llm)
        
        self.graph = Neo4jGraph(refresh_schema=True)
        self.setup_query_templates()
        self.setup_dspy_modules()
    
    def setup_query_templates(self):
        """Setup predefined, tested Cypher query templates"""
        self.query_templates = {
            'prerequisites': {
                'pattern': r'(prerequisite|before|learn.*before|what.*need.*learn.*before)',
                'query': """
                MATCH path = (prereq:Entity)-[:PREREQUISITE_OF]->(target:Entity {id: $concept})
                WITH prereq, length(path) as depth
                RETURN DISTINCT prereq.id as concept
                """
            },
            'applications': {
                'pattern': r'(application|use.*for|what.*can.*do.*with|where.*used)',
                'query': """
                MATCH (source:Entity {id: $concept})-[:PREREQUISITE_OF*]->(application:Entity)
                RETURN DISTINCT application.id as concept
                """
            },
            'learning_path': {
                'pattern': r'(learning path|order.*learn|sequence|curriculum|syllabus)',
                'query': """
                MATCH path = (prereq:Entity)-[:PREREQUISITE_OF*]->(target:Entity {id: $concept})
                WITH prereq, max(length(path)) AS depth_from_target
                RETURN prereq.id AS concept, depth_from_target
                ORDER BY depth_from_target DESC, concept ASC
                """
            },
            'related_concepts': {
                'pattern': r'(related|similar|connected|associated)',
                'query': """
                MATCH (concept:Entity {id: $concept})-[:PREREQUISITE_OF]-(related:Entity)
                RETURN DISTINCT related.id as concept
                """
            },
            'concept_info': {
                'pattern': r'(what.*is|explain|describe|tell.*about)',
                'query': """
                MATCH (concept:Entity {id: $concept})
                RETURN concept.id as concept_id
                """
            }
        }
    
    def setup_dspy_modules(self):
        """Setup DSPy modules with proper signatures"""
        
        # Define signatures for better prompting
        class QueryClassificationSignature(Signature):
            """Signature for query classification"""
            question = InputField(desc="The user's learning path question")
            category = OutputField(desc="One of: prerequisites, applications, learning_path, related_concepts, concept_info")
        
        class ConceptExtractionSignature(Signature):
            """Extract core educational topic/concept from a learning question"""
            question = InputField(desc="The user's question")
            category = InputField(desc="The classified query category")
            concept = OutputField(desc="The specific subject, algorithm, method, or topic the user wants to learn about. Keep the phrase as it is from the query and don't paraphrase.")
        
        class ResponseGenerationSignature(Signature):
            """Signature for response generation"""
            question = InputField(desc="The original user question")
            category = InputField(desc="The query category")
            concept = InputField(desc="The extracted concept")
            results = InputField(desc="The graph query results")
            response = OutputField(desc="A clear, educational response explaining the results")
        
        # Setup modules with signatures
        self.query_classifier = dspy.Predict(QueryClassificationSignature)
        self.concept_extractor = dspy.Predict(ConceptExtractionSignature)
        self.response_generator = dspy.Predict(ResponseGenerationSignature)
    
    def classify_query(self, question: str) -> str:
        """Classify the query type using pattern matching and DSPy fallback"""
        question_lower = question.lower()
        
        # First try pattern matching
        for category, template in self.query_templates.items():
            if re.search(template['pattern'], question_lower):
                return category
        
        # Fallback to DSPy classification
        try:
            result = self.query_classifier(question=question)
            return result.category.lower()
        except Exception as e:
            print(f"DSPy classification failed: {e}")
            return 'concept_info'  # Default fallback
    
    def extract_concept(self, question: str, category: str) -> Optional[str]:
        """Extract the main concept from the question using DSPy"""
        try:
            result = self.concept_extractor(question=question, category=category)
            return result.concept.strip()
        except Exception as e:
            print(f"Concept extraction failed: {e}")
            return None
    
    def execute_cypher_query(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute a Cypher query with error handling"""
        try:
            if params is None:
                params = {}
            result = self.graph.query(query, params)
            return result
        except Exception as e:
            print(f"Cypher query execution failed: {e}")
            return []
    
    def generate_response(self, question: str, category: str, concept: str, results: List[Dict]) -> str:
        """Generate a natural language response using DSPy"""
        try:
            result = self.response_generator(
                question=question,
                category=category,
                concept=concept,
                results=str(results)
            )
            return result.response.strip()
        except Exception as e:
            print(f"Response generation failed: {e}")
            return self._generate_fallback_response(category, concept, results)
    
    def _generate_fallback_response(self, category: str, concept: str, results: List[Dict]) -> str:
        """Generate a fallback response when DSPy fails"""
        if not results:
            return f"I couldn't find any information about '{concept}' in the knowledge graph. This concept might not be in our database yet."
        
        if category == 'prerequisites':
            concepts = [r.get('concept', '') for r in results if r.get('concept')]
            if concepts:
                return f"To learn '{concept}', you should first understand: {', '.join(concepts)}"
            else:
                return f"No specific prerequisites found for '{concept}' in our knowledge graph."
        
        elif category == 'applications':
            apps = [r.get('application', '') for r in results if r.get('application')]
            if apps:
                return f"'{concept}' can be applied to: {', '.join(apps)}"
            else:
                return f"No specific applications found for '{concept}' in our knowledge graph."
        
        elif category == 'learning_path':
            concepts = [r.get('concept', '') for r in results if r.get('concept')]
            if concepts:
                return f"Here's a learning sequence: {', '.join(concepts)}"
            else:
                return "No learning path found in the knowledge graph."
        
        else:
            return f"Found {len(results)} results for '{concept}': {results}"
    
    def query(self, question: str) -> Dict:
        """Main query interface with reliable query classification and execution"""
        # Classify the query type
        category = self.classify_query(question)
        
        # Extract the main concept if needed
        concept = None
        if category in ['prerequisites', 'applications', 'related_concepts', 'learning_path', 'concept_info']:
            concept = self.extract_concept(question, category)
        
        # Get the appropriate query template
        if category not in self.query_templates:
            category = 'concept_info'  # Default fallback
        
        template = self.query_templates[category]['query']
        
        # Execute the query
        params = {'concept': concept} if concept else {}
        results = self.execute_cypher_query(template, params)

        
        # Generate natural language response
        natural_response = self.generate_response(question, category, concept, results)
        
        # Format the response
        response = {
            'category': category,
            'concept': concept,
            'results': results,
            'query_template': template,
            'natural_response': natural_response
        }
        
        return response

# Usage example
if __name__ == "__main__":
    flash_llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDx5DPGsIcop08h_l0Ppip-R9eweSsk8yU')
    rag = LearningPathRAG(llm=flash_llm)
    
    # Test different query types
    queries = [
        "I'm new to reinforcement learning, what path should i take to learn about actor-critic method?"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        response = rag.query(query)
        print(f"Category: {response['category']}")
        print(f"Concept: {response['concept']}")
        print(f"Results: {response['results']}")
        print(f"Response: {response['natural_response']}")
        print("-" * 50)
