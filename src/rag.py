import os
from typing import Dict, List, Tuple, Optional
from langchain_neo4j import Neo4jGraph
import dspy
from dspy import Signature, InputField, OutputField
from dotenv import load_dotenv
from .document_store import DocumentStore

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")


class StandardRAG:
    """Simple standard RAG implementation using vector search + LLM generation"""

    def __init__(self, llm: dspy.LM, collection_name: str = 'algorithm'):
        dspy.settings.configure(lm=llm)

        # Initialize document store for semantic search
        self.document_store = DocumentStore(
            persist_directory="./chroma_db",
            collection_name=collection_name
        )

        self._setup_response_generator()

    def _setup_response_generator(self):
        """Setup the response generation signature"""

        class RAGResponseSignature(Signature):
            """Generate a response based on retrieved context"""
            question = InputField(desc="The user's question")
            context = InputField(desc="Retrieved relevant documents/chunks")
            response = OutputField(desc="A helpful answer based on the context. If the context doesn't contain relevant information, say so.")

        self.response_generator = dspy.Predict(RAGResponseSignature)

    def retrieve(self, question: str, k: int = 5) -> List[Dict]:
        """Retrieve relevant documents using semantic similarity"""
        try:
            docs = self.document_store.search(question, k=k)
            return [{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]
        except Exception as e:
            print(f"Retrieval failed: {e}")
            return []

    def generate(self, question: str, context: List[Dict]) -> str:
        """Generate response from question and retrieved context"""
        try:
            # Format context as string
            context_str = "\n\n".join([
                f"[Source: {chunk.get('metadata', {})}]\n{chunk['content']}"
                for chunk in context
            ])

            result = self.response_generator(
                question=question,
                context=context_str
            )
            return result.response.strip()
        except Exception as e:
            print(f"Generation failed: {e}")
            return "Sorry, I couldn't generate a response."

    def query(self, question: str, k: int = 5) -> Dict:
        """Main RAG pipeline: retrieve then generate"""
        # 1. Retrieve relevant chunks
        retrieved_docs = self.retrieve(question, k=k)

        # 2. Generate response
        response = self.generate(question, retrieved_docs)

        return {
            'question': question,
            'retrieved_docs': retrieved_docs,
            'response': response
        }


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
        1. Review the user's original 'question' and 'concept'.
        2. Analyze the 'results' which contain the data retrieved from a knowledge base. 'results' may contain irrelevant information, use your
           judgement to ignore 'results' that are clearly not relevant to the 'question', 'category' or 'concept'.
        3. Synthesize this information to formulate a comprehensive 'response'.

        question: The user's original question.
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
    def __init__(self, llm: dspy.LM, collection_name: str = 'algorithm'):
        # Environment setup
        os.environ["NEO4J_URI"] = "bolt://localhost:7689"
        os.environ["NEO4J_USERNAME"] = "neo4j"
        os.environ["NEO4J_PASSWORD"] = "password"

        # Setup DSPy
        dspy.settings.configure(lm=llm)

        self.graph = Neo4jGraph(refresh_schema=True, database=collection_name)

        # Initialize document store for semantic search
        self.document_store = DocumentStore(
            persist_directory="./chroma_db",
            collection_name=collection_name
        )

        self.setup_query_templates()
        self.setup_dspy_modules()
    
    def setup_query_templates(self):
        """Setup predefined, tested Cypher query templates"""
        self.query_templates = {
            'prerequisites': {
                'query': """
                MATCH path = (prereq:Entity)-[:PREREQUISITE_OF]->(target:Entity {id: $concept})
                WITH prereq, length(path) as depth
                RETURN DISTINCT prereq.id as concept
                """
            },
            'applications': {
                'query': """
                MATCH (source:Entity {id: $concept})-[:PREREQUISITE_OF*]->(application:Entity)
                RETURN DISTINCT application.id as concept
                """
            },
            'learning_path': {
                'query': """
                MATCH path = (prereq:Entity)-[:PREREQUISITE_OF*]->(target:Entity {id: $concept})
                WITH prereq, max(length(path)) AS depth_from_target
                RETURN prereq.id AS concept, depth_from_target
                ORDER BY depth_from_target DESC, concept ASC
                """
            },
            'related_concepts': {
                'query': """
                MATCH (concept:Entity {id: $concept})-[:PREREQUISITE_OF]-(related:Entity)
                RETURN DISTINCT related.id as concept
                """
            },
            'concept_info': {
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
            """Signature for response generation with dual retrieval"""
            question = InputField(desc="The original user question")
            concept = InputField(desc="The extracted concept")
            graph_results = InputField(desc="Knowledge graph query results showing concept relationships")
            content_chunks = InputField(desc="Relevant lecture content chunks from semantic search")
            response = OutputField(desc="A clear educational response combining graph relationships and lecture content. Cite specific details from the content chunks when relevant.")
        
        # Setup modules with signatures
        self.query_classifier = dspy.Predict(QueryClassificationSignature)
        self.concept_extractor = dspy.Predict(ConceptExtractionSignature)
        self.response_generator = dspy.Predict(ResponseGenerationSignature)
    
    def classify_query(self, question: str) -> str:
        """Classify the query type using pattern matching and DSPy fallback"""
        try:
            # result = self.query_classifier(question=question)
            # return result.category.lower()
            return 'learning_path'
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

    def retrieve_from_vector_store(self, question: str, k: int = 5) -> List[Dict]:
        """Retrieve relevant document chunks using semantic similarity

        Args:
            question: The user's question
            k: Number of chunks to retrieve

        Returns:
            List of dictionaries with 'content' and 'metadata' keys
        """
        try:
            docs = self.document_store.search(question, k=k)
            return [{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]
        except Exception as e:
            print(f"Vector store retrieval failed: {e}")
            return []
    
    def generate_response(self, question: str, concept: str,
                         graph_results: List[Dict], vector_results: List[Dict]) -> str:
        """Generate a natural language response using DSPy with dual retrieval"""
        try:
            result = self.response_generator(
                question=question,
                concept=concept,
                graph_results=str(graph_results),
                content_chunks=str(vector_results)
            )
            return result.response.strip()
        except Exception as e:
            print(f"Response generation failed: {e}")
            return self._generate_fallback_response(concept, graph_results, vector_results)
    
    def _generate_fallback_response(self, concept: str,
                                    graph_results: List[Dict],
                                    vector_results: List[Dict]) -> str:
        """Generate a fallback response when DSPy fails"""
        if not graph_results and not vector_results:
            return f"I couldn't find any information about '{concept}' in the knowledge graph or lecture content."

        response_parts = []
        if graph_results:
            response_parts.append(f"Found {len(graph_results)} related concepts in the knowledge graph.")
        if vector_results:
            response_parts.append(f"Found {len(vector_results)} relevant sections in the lecture content.")

        return " ".join(response_parts)
    
    def query(self, question: str, use_vector_search: bool = True, k: int = 5) -> Dict:
        """Main query interface with dual retrieval (graph + vector search)

        Args:
            question: The user's question
            use_vector_search: Whether to also retrieve from vector store
            k: Number of document chunks to retrieve from vector store
        """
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

        # Execute graph query
        params = {'concept': concept} if concept else {}
        graph_results = self.execute_cypher_query(template, params)

        # Execute vector search
        vector_results = []
        if use_vector_search:
            vector_results = self.retrieve_from_vector_store(question, k=k)

        # Generate natural language response using both sources
        natural_response = self.generate_response(
            question, concept, graph_results, vector_results
        )

        # Format the response
        response = {
            'category': category,
            'concept': concept,
            'graph_results': graph_results,
            'vector_results': vector_results,
            'query_template': template,
            'natural_response': natural_response
        }

        return response

if __name__ == "__main__":
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key)
    rag = LearningPathRAG(llm=haiku_llm)
    
    # Test different query types
    queries = [
       'What is a good learning path for learning complex numbers.'
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        response = rag.query(query)
        print(f"Category: {response['category']}")
        print(f"Concept: {response['concept']}")
        print(f"Graph Results: {response['graph_results']}")
        print(f"Vector Results: {len(response['vector_results'])} chunks")
        print(f"Response: {response['natural_response']}")
        print("-" * 50)
