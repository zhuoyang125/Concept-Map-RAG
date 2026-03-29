import os
from typing import Dict, List, Optional
from langchain_neo4j import Neo4jGraph
import dspy
from dspy import Signature, InputField, OutputField
from .document_store import DocumentStore
from .utils import get_similarity


class StandardRAG:
    """Simple standard RAG implementation using vector search + LLM generation"""

    def __init__(self, llm: dspy.LM, collection_name: str = 'algorithm'):
        dspy.settings.configure(lm=llm)

        self.document_store = DocumentStore(
            persist_directory="./chroma_db",
            collection_name=collection_name
        )

        class RAGResponseSignature(Signature):
            """Generate a response based on retrieved context"""
            question = InputField(desc="The user's question")
            context = InputField(desc="Retrieved relevant documents/chunks")
            response = OutputField(
                desc="A helpful answer based on the context. "
                     "If the context doesn't contain relevant information, say so."
            )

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
            context_str = "\n\n".join([
                f"[Source: {chunk.get('metadata', {})}]\n{chunk['content']}"
                for chunk in context
            ])
            result = self.response_generator(question=question, context=context_str)
            return result.response.strip()
        except Exception as e:
            print(f"Generation failed: {e}")
            return "Sorry, I couldn't generate a response."

    def query(self, question: str, k: int = 5) -> Dict:
        """Main RAG pipeline: retrieve then generate"""
        retrieved_docs = self.retrieve(question, k=k)
        response = self.generate(question, retrieved_docs)
        return {
            'question': question,
            'retrieved_docs': retrieved_docs,
            'response': response
        }


class LearningPathRAG:
    """Concept map-driven RAG that always retrieves the prerequisite subgraph
    for the target concept, combined with semantic vector search."""

    PREREQUISITE_QUERY = """
    MATCH path = (prereq:Entity)-[:PREREQUISITE_OF*..3]->(target:Entity {id: $concept})
    WITH prereq, max(length(path)) AS depth_from_target
    RETURN prereq.id AS concept, depth_from_target
    ORDER BY depth_from_target DESC, concept ASC
    """

    def __init__(self, llm: dspy.LM, collection_name: str = 'algorithm',
                 neo4j_uri: str = None, neo4j_user: str = None, neo4j_password: str = None):
        dspy.settings.configure(lm=llm)

        # Use provided credentials or fall back to environment / defaults
        os.environ.setdefault("NEO4J_URI", neo4j_uri or "bolt://localhost:7689")
        os.environ.setdefault("NEO4J_USERNAME", neo4j_user or "neo4j")
        os.environ.setdefault("NEO4J_PASSWORD", neo4j_password or "password")

        self.graph = Neo4jGraph(refresh_schema=True, database=collection_name)

        self.document_store = DocumentStore(
            persist_directory="./chroma_db",
            collection_name=collection_name
        )

        self._setup_dspy_modules()

    def _setup_dspy_modules(self):
        """Setup DSPy modules for concept extraction and response generation"""

        class ConceptExtractionSignature(Signature):
            """Extract the core educational topic from a learning question"""
            question = InputField(desc="The user's question")
            concept = OutputField(
                desc="The specific subject, algorithm, method, or topic the user "
                     "wants to learn about. Keep the phrase as-is from the query; "
                     "don't paraphrase."
            )

        class ResponseGenerationSignature(Signature):
            """Generate an educational response using prerequisite structure and lecture content"""
            question = InputField(desc="The original user question")
            concept = InputField(desc="The extracted target concept")
            prerequisite_chain = InputField(
                desc="Prerequisite concepts ordered from most foundational to the target. "
                     "Each entry includes a foundation level (higher = more foundational). "
                     "If empty, the concept is itself foundational — explain it directly."
            )
            content_chunks = InputField(desc="Relevant lecture content chunks from semantic search")
            response = OutputField(
                desc="A clear educational response that introduces prerequisites before "
                     "the target concept, using the prerequisite chain for structure and "
                     "the content chunks for specific details. If no prerequisite chain "
                     "is provided, answer using the content chunks only."
            )

        self.concept_extractor = dspy.Predict(ConceptExtractionSignature)
        self.response_generator = dspy.Predict(ResponseGenerationSignature)

    # ── Concept extraction & resolution ──────────────────────────────────

    def extract_concept(self, question: str) -> Optional[str]:
        """Extract the main concept from the question using DSPy"""
        try:
            result = self.concept_extractor(question=question)
            return result.concept.strip()
        except Exception as e:
            print(f"Concept extraction failed: {e}")
            return None

    def resolve_concept(self, concept: str) -> str:
        """Map an extracted concept to the closest node ID in the graph."""
        try:
            result = self._execute_cypher("MATCH (n:Entity) RETURN n.id AS id")
            node_ids = [r['id'] for r in result if r.get('id')]
            if not node_ids:
                return concept

            best_id, best_score = max(
                ((nid, get_similarity(concept.lower(), nid.lower())) for nid in node_ids),
                key=lambda x: x[1]
            )
            if best_score >= 0.4:
                print(f"  Resolved '{concept}' -> '{best_id}' (similarity: {best_score:.2f})")
                return best_id
            return concept
        except Exception as e:
            print(f"Concept resolution failed: {e}")
            return concept

    # ── Retrieval ────────────────────────────────────────────────────────

    def _execute_cypher(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute a Cypher query with error handling"""
        try:
            return self.graph.query(query, params or {})
        except Exception as e:
            print(f"Cypher query execution failed: {e}")
            return []

    def retrieve_prerequisites(self, concept: str) -> List[Dict]:
        """Retrieve the prerequisite subgraph for a concept (depth-limited to 3 hops)"""
        return self._execute_cypher(self.PREREQUISITE_QUERY, {'concept': concept})

    def retrieve_chunks(self, question: str, k: int = 5) -> List[Dict]:
        """Retrieve relevant document chunks via semantic similarity"""
        try:
            docs = self.document_store.search(question, k=k)
            return [{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]
        except Exception as e:
            print(f"Vector store retrieval failed: {e}")
            return []

    # ── Context formatting ───────────────────────────────────────────────

    @staticmethod
    def format_prerequisite_chain(graph_results: List[Dict]) -> str:
        """Format graph results into a readable prerequisite chain for the LLM"""
        if not graph_results:
            return "No prerequisite structure found — this concept is foundational."

        sorted_results = sorted(graph_results, key=lambda x: -x['depth_from_target'])
        lines = [
            f"- {r['concept']} (foundation level: {r['depth_from_target']})"
            for r in sorted_results
        ]
        return "Prerequisite chain (most foundational first):\n" + "\n".join(lines)

    @staticmethod
    def format_content_chunks(vector_results: List[Dict]) -> str:
        """Format vector search results into a readable string for the LLM"""
        if not vector_results:
            return "No relevant lecture content found."

        sections = []
        for i, chunk in enumerate(vector_results, 1):
            source = chunk.get('metadata', {})
            sections.append(f"[Chunk {i} | Source: {source}]\n{chunk['content']}")
        return "\n\n".join(sections)

    # ── Response generation ──────────────────────────────────────────────

    def generate_response(self, question: str, concept: str,
                          graph_results: List[Dict], vector_results: List[Dict]) -> str:
        """Generate a natural language response using prerequisite structure + lecture content"""
        try:
            result = self.response_generator(
                question=question,
                concept=concept,
                prerequisite_chain=self.format_prerequisite_chain(graph_results),
                content_chunks=self.format_content_chunks(vector_results)
            )
            return result.response.strip()
        except Exception as e:
            print(f"Response generation failed: {e}")
            return self._fallback_response(concept, graph_results, vector_results)

    @staticmethod
    def _fallback_response(concept: str, graph_results: List[Dict],
                           vector_results: List[Dict]) -> str:
        """Generate a fallback response when DSPy fails"""
        if not graph_results and not vector_results:
            return f"I couldn't find any information about '{concept}'."

        parts = []
        if graph_results:
            parts.append(f"Found {len(graph_results)} prerequisite concepts.")
        if vector_results:
            parts.append(f"Found {len(vector_results)} relevant lecture sections.")
        return " ".join(parts)

    # ── Main entry point ─────────────────────────────────────────────────

    def query(self, question: str, k: int = 5) -> Dict:
        """Main query interface: extract concept → retrieve prerequisites + chunks → generate"""

        # 1. Extract and resolve the target concept
        concept = self.extract_concept(question)
        if concept:
            concept = self.resolve_concept(concept)

        # 2. Retrieve prerequisite subgraph
        graph_results = []
        if concept:
            graph_results = self.retrieve_prerequisites(concept)

        # 3. Retrieve semantic chunks
        vector_results = self.retrieve_chunks(question, k=k)

        # 4. Generate response
        response = self.generate_response(question, concept, graph_results, vector_results)

        return {
            'concept': concept,
            'graph_results': graph_results,
            'vector_results': vector_results,
            'response': response
        }