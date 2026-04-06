import os
import logging
from typing import Dict, List, Optional
from langchain_neo4j import Neo4jGraph
import dspy
from dspy import Signature, InputField, OutputField
from .document_store import DocumentStore
from .utils import get_similarity

logger = logging.getLogger(__name__)


class LearningPathRAG:
    """Concept map-driven RAG that retrieves prerequisite subgraph
    and subtopics for the target concept, combined with semantic
    vector search."""

    PREREQUISITE_QUERY = """
    MATCH path = (prereq:Entity)-[:PREREQUISITE_OF*..3]->(target:Entity {id: $concept})
    WITH prereq, max(length(path)) AS depth_from_target
    RETURN prereq.id AS concept, depth_from_target
    ORDER BY depth_from_target DESC, concept ASC
    """

    CHILDREN_QUERY = """
    MATCH (target:Entity {id: $concept})-[:CONTAINS]->(child:Entity)
    RETURN child.id AS child
    ORDER BY child ASC
    """

    PARENT_QUERY = """
    MATCH (parent:Entity)-[:CONTAINS]->(target:Entity {id: $concept})
    RETURN parent.id AS parent
    LIMIT 1
    """

    def __init__(self, llm: dspy.LM, collection_name: str = 'algorithm',
                 neo4j_uri: str = None, neo4j_user: str = None, neo4j_password: str = None):
        dspy.settings.configure(lm=llm)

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

        class ScaffoldFromSubgraph(Signature):
            """
            Task: You are a curriculum analyst. Given a student's question
            and a concept map, produce a concise teaching sequence.

            You must NOT answer the student's question directly.

            Instructions:
            1. The concept map contains:
               - Prerequisites with foundation levels (higher = more fundamental).
                 Teach these BEFORE the target concept, respecting foundation
                 level ordering.
               - Subtopics that the target concept contains. Teach these
                 AFTER introducing the target concept itself.
               - Optionally, a parent topic for context (do not teach it).

            2. Identify which prerequisites are necessary to answer the
               student's question. Exclude any that are not required.

            3. Identify which subtopics are relevant to the student's
               question. Include only those that help answer the question.

            4. Arrange into a numbered teaching sequence:
               - Prerequisites first (highest foundation level first)
               - Target concept next
               - Relevant subtopics last

            Output format:

            1. [Concept(s)]: [Why the student needs this first]
            2. [Concept(s)]: [What this builds on and why it's needed]
            ...
            N. [Target concept]: [How it ties everything together]
            N+1. [Subtopic(s)]: [Relevant subtopics to cover after the target]
            """
            question = InputField(desc="The student's question")
            target_concept = InputField(desc="The target concept the student wants to learn")
            subgraph = InputField(
                desc="The retrieved concept map: prerequisites (with foundation levels), "
                     "subtopics contained within the target, and optional parent context."
            )
            scaffold = OutputField(
                desc="A numbered teaching sequence ordered from foundational "
                     "prerequisites through the target to relevant subtopics."
            )

        class TutoringSignature(Signature):
            """
            Task: You are a patient and encouraging tutor. A curriculum
            analysis has already determined which concepts the student
            needs and in what order. Your job is to explain these concepts
            clearly, following the provided structure.

            Instructions:
            1. Follow the concept ordering above. Introduce each concept
               before moving to the next.
            2. For each concept:
               a. Explain what it is, grounded in the source material.
               b. Use the provided rationale to bridge to the next
                  concept — help the student see why they needed to
                  learn this before moving on.
               c. Where helpful, include an example, analogy, or
                  intuition to make the concept accessible.
            3. Stay focused. Do not introduce concepts outside the list
               above. Do not discuss applications or tangential topics
               unless they appear in the source material for a listed
               concept.
            4. Conclude by connecting everything back to the student's
               original question.
            5. Keep the tone conversational and supportive.
            """
            question = InputField(desc="The student's original question")
            teaching_order_with_depths = InputField(
                desc="Numbered list of concepts to cover, ordered from most foundational "
                     "to target to subtopics."
            )
            edge_rationales = InputField(
                desc="Transition rationales explaining why each concept leads to the next."
            )
            source_material = InputField(
                desc="Per-concept source material sections. Each section is headed by the concept name "
                     "and contains only content retrieved from lecture notes. "
                     "Use ONLY this content — do not introduce facts not present here."
            )
            response = OutputField(desc="The tutoring response in markdown format.")

        self.concept_extractor = dspy.Predict(ConceptExtractionSignature)
        self.scaffold_from_subgraph = dspy.Predict(ScaffoldFromSubgraph)
        self.tutor = dspy.Predict(TutoringSignature)

    # ── Concept extraction & resolution ──────────────────────────────────

    def extract_concept(self, question: str) -> Optional[str]:
        """Extract the main concept from the question using DSPy"""
        try:
            result = self.concept_extractor(question=question)
            concept = result.concept.strip()
            logger.info("[1/5] Concept extracted: '%s'", concept)
            return concept
        except Exception as e:
            logger.error("Concept extraction failed: %s", e)
            return None

    def resolve_concept(self, concept: str) -> str:
        """Map an extracted concept to the closest node ID in the graph."""
        try:
            result = self._execute_cypher("MATCH (n:Entity) RETURN n.id AS id")
            node_ids = [r['id'] for r in result if r.get('id')]
            if not node_ids:
                logger.info("[2/5] Concept resolution: no nodes in graph, using '%s' as-is", concept)
                return concept

            scores = [(nid, get_similarity(concept.lower(), nid.lower())) for nid in node_ids]
            logger.debug("[2/5] Concept resolution candidates (top 5): %s",
                         sorted(scores, key=lambda x: -x[1])[:5])

            best_id, best_score = max(scores, key=lambda x: x[1])
            if best_score >= 0.4:
                logger.info("[2/5] Concept resolved: '%s' → '%s' (similarity: %.2f)", concept, best_id, best_score)
                return best_id
            logger.info("[2/5] Concept resolution: no match above threshold for '%s', using as-is", concept)
            return concept
        except Exception as e:
            logger.error("Concept resolution failed: %s", e)
            return concept

    # ── Retrieval ────────────────────────────────────────────────────────

    def _execute_cypher(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute a Cypher query with error handling"""
        try:
            return self.graph.query(query, params or {})
        except Exception as e:
            logger.error("Cypher query execution failed: %s", e)
            return []

    def retrieve_prerequisites(self, concept: str) -> List[Dict]:
        """Retrieve the prerequisite subgraph for a concept (depth-limited to 3 hops)"""
        return self._execute_cypher(self.PREREQUISITE_QUERY, {'concept': concept})

    def retrieve_hierarchy(self, concept: str) -> Dict:
        """Retrieve hierarchy context: children (for teaching) and parent (for context)."""
        # Children — subtopics to teach after the target
        children_results = self._execute_cypher(self.CHILDREN_QUERY, {'concept': concept})
        children = [r['child'] for r in children_results]

        # Parent — lightweight context only
        parent_results = self._execute_cypher(self.PARENT_QUERY, {'concept': concept})
        parent = parent_results[0]['parent'] if parent_results else None

        hierarchy = {
            'parent': parent,
            'children': children,
        }
        logger.info("[2/5] Hierarchy retrieved: parent=%s, %d child(ren): %s",
                    parent, len(children), children)
        return hierarchy

    def retrieve_chunks(self, question: str, k: int = 5) -> List[Dict]:
        """Retrieve relevant document chunks via semantic similarity"""
        try:
            docs = self.document_store.search(question, k=k)
            return [{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]
        except Exception as e:
            logger.error("Vector store retrieval failed: %s", e)
            return []

    # ── Context formatting ───────────────────────────────────────────────

    def retrieve_chunks_per_concept(self, concepts: List[str], k: int = 3) -> Dict[str, List[Dict]]:
        """Retrieve vector-store chunks for each concept individually."""
        chunks_per_concept = {}
        for concept in concepts:
            try:
                docs = self.document_store.search(concept, k=k)
                chunks_per_concept[concept] = [
                    {'content': doc.page_content, 'metadata': doc.metadata} for doc in docs
                ]
            except Exception as e:
                logger.error("Chunk retrieval failed for '%s': %s", concept, e)
                chunks_per_concept[concept] = []
        summary = {c: len(v) for c, v in chunks_per_concept.items()}
        logger.info("[4/5] Chunks retrieved per concept: %s", summary)
        return chunks_per_concept

    @staticmethod
    def format_source_material(ordered_concepts: List[str], chunks_per_concept: Dict[str, List[Dict]]) -> str:
        """Format per-concept chunks into a single source-material block."""
        sections = []
        for i, concept in enumerate(ordered_concepts, 1):
            chunks = chunks_per_concept.get(concept, [])
            if chunks:
                body = "\n\n".join(c['content'] for c in chunks)
            else:
                body = "(No source material found for this concept.)"
            sections.append(f"[Concept {i}: {concept}]\n{body}")
        return "\n\n".join(sections)

    @staticmethod
    def format_subgraph_context(
        concept: str,
        graph_results: List[Dict],
        hierarchy: Dict,
    ) -> str:
        """Format prerequisites + hierarchy into a context string for the scaffold LLM."""
        sections = []

        # Prerequisites
        if graph_results:
            sorted_results = sorted(graph_results, key=lambda x: -x['depth_from_target'])
            prereq_lines = [
                f"  - {r['concept']} (foundation level: {r['depth_from_target']})"
                for r in sorted_results
            ]
            sections.append(
                "Prerequisites (most foundational first):\n" + "\n".join(prereq_lines)
            )
        else:
            sections.append("Prerequisites: None — this concept is foundational.")

        # Children (subtopics to teach)
        if hierarchy.get('children'):
            child_list = "\n".join(f"  - {c}" for c in hierarchy['children'])
            sections.append(f"Subtopics within {concept}:\n{child_list}")

        # Parent (lightweight context)
        if hierarchy.get('parent'):
            sections.append(f"Context: {concept} falls under the broader topic of {hierarchy['parent']}.")

        return "\n\n".join(sections)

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

    @staticmethod
    def _build_teaching_order(
        concept: str,
        graph_results: List[Dict],
        hierarchy: Dict,
    ) -> List[str]:
        """Build the ordered list of concepts for chunk retrieval.

        Order: prerequisites (most foundational first) → target → children.
        """
        sorted_prereqs = [
            r['concept']
            for r in sorted(graph_results, key=lambda x: -x['depth_from_target'])
        ]

        teaching_order = sorted_prereqs + [concept]

        children = hierarchy.get('children', [])
        teaching_order.extend(children)

        return teaching_order

    def generate_response(self, question: str, concept: str,
                          graph_results: List[Dict], hierarchy: Dict,
                          k: int = 5) -> str:
        """Two-step pipeline: ScaffoldFromSubgraph → Tutor."""
        try:
            # Step 1: build combined context (prereqs + hierarchy)
            subgraph_str = self.format_subgraph_context(
                concept, graph_results, hierarchy
            )

            # Step 2: scaffold
            scaffold_result = self.scaffold_from_subgraph(
                question=question,
                target_concept=concept,
                subgraph=subgraph_str,
            )
            scaffold = scaffold_result.scaffold
            logger.info("[3/5] Scaffold generated:\n%s", scaffold)

            # Step 3: derive ordered concept list for per-concept retrieval
            teaching_order = self._build_teaching_order(concept, graph_results, hierarchy)
            logger.info("[3/5] Teaching order: %s", teaching_order)

            # Step 4: retrieve source material per concept
            chunks_per_concept = self.retrieve_chunks_per_concept(teaching_order, k=k)
            source_material = self.format_source_material(teaching_order, chunks_per_concept)

            # Step 5: tutor
            result = self.tutor(
                question=question,
                teaching_order_with_depths=scaffold,
                edge_rationales=scaffold,
                source_material=source_material,
            )
            response = result.response.strip()
            logger.debug("[5/5] Tutor response (first 300 chars): %s", response[:300])
            return response
        except Exception as e:
            logger.error("Response generation failed: %s", e)
            return self._fallback_response(concept, graph_results, [])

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
        """Main query interface: extract concept → retrieve prerequisites
        + hierarchy + chunks → generate"""

        # 1. Extract and resolve the target concept
        concept = self.extract_concept(question)
        if concept:
            concept = self.resolve_concept(concept)

        # 2. Retrieve prerequisite subgraph
        graph_results = []
        if concept:
            graph_results = self.retrieve_prerequisites(concept)
            depth_dist = {}
            for r in graph_results:
                d = r['depth_from_target']
                depth_dist[d] = depth_dist.get(d, 0) + 1
            logger.info("[2/5] Prerequisites retrieved: %d node(s), depth distribution: %s",
                        len(graph_results), depth_dist)

        # 3. Retrieve hierarchy (children + parent context)
        hierarchy = {}
        if concept:
            hierarchy = self.retrieve_hierarchy(concept)

        # 4. Generate response
        response = self.generate_response(question, concept, graph_results, hierarchy, k=k)

        return {
            'concept': concept,
            'graph_results': graph_results,
            'hierarchy': hierarchy,
            'response': response
        }