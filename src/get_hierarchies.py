import dspy
from typing import List, Tuple, Dict, Set
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from .utils import get_similarity


# ---------------------------------------------------------------------------
# DSPy Signatures
# ---------------------------------------------------------------------------

class HierarchyClassification(dspy.Signature):
    """
    Given concept A and concept B, determine if concept A *contains* concept B
    as a subtopic in an educational curriculum.

    Containment means B is a specific instance, technique, or component that falls
    under A's conceptual umbrella. Students would learn B as part of studying A.

    Examples of valid containment:
      - "graph algorithms" contains "BFS" (BFS is a type of graph algorithm)
      - "neural networks" contains "backpropagation" (backpropagation is a technique within neural networks)

    This is NOT about prerequisites. "Linear algebra" is needed before "neural networks",
    but linear algebra does not *contain* neural networks.

    This is NOT about siblings. "BFS" does not contain "DFS" — they are peers.
    """
    concept_a: str = dspy.InputField(desc="proposed parent concept")
    concept_b: str = dspy.InputField(desc="proposed child concept")
    document_context: str = dspy.InputField(desc="text from the source material for grounding")
    contains: bool = dspy.OutputField(desc="whether concept A contains concept B as a subtopic")
    explanation: str = dspy.OutputField(desc="brief justification")


class HierarchyJudge(dspy.Signature):
    """
    You are a judge deciding whether concept A contains concept B as a subtopic.

    You are given two analyses:
      - Forward analysis: does A contain B?
      - Backward analysis: does B contain A?

    Containment is inherently asymmetric. If both directions are true, the concepts
    are likely synonyms or too tightly coupled — lean toward False.
    If only the forward direction is true, that is the strongest signal for A containing B.
    """
    concept_a: str = dspy.InputField(desc="proposed parent concept")
    concept_b: str = dspy.InputField(desc="proposed child concept")
    forward_contains: bool = dspy.InputField(desc="forward analysis: does A contain B?")
    forward_explanation: str = dspy.InputField(desc="explanation from forward analysis")
    backward_contains: bool = dspy.InputField(desc="backward analysis: does B contain A?")
    backward_explanation: str = dspy.InputField(desc="explanation from backward analysis")
    contains: bool = dspy.OutputField(desc="final verdict: does A contain B as a subtopic?")
    explanation: str = dspy.OutputField(desc="explanation for final verdict")


# ---------------------------------------------------------------------------
# Candidate Generation
# ---------------------------------------------------------------------------

def get_hierarchy_candidates(
    concept_list: List[str],
    entity_appearance: Dict[str, int],
) -> List[Tuple[str, str]]:
    """
    Generate candidate (parent, child) pairs for hierarchy classification.

    Unlike prerequisite candidates which filter for moderate similarity (0.3-0.7),
    hierarchy candidates tend to have HIGH similarity (a subtopic is semantically
    close to its parent). We use a higher similarity threshold and also use
    string-based heuristics (e.g., one concept's name appearing within the other).

    Returns:
        List of (potential_parent, potential_child) tuples
    """
    candidate_pairs = set()

    for a in concept_list:
        for b in concept_list:
            if a == b:
                continue

            # Heuristic 1: substring containment
            # e.g., "graph algorithms" and "graph" or "DFS" and "depth-first search"
            a_in_b = a in b
            b_in_a = b in a

            # Heuristic 2: semantic similarity — hierarchy pairs tend to be
            # moderately to highly similar (child is related to parent's domain)
            similarity_score = get_similarity(a, b)

            # Include pair if:
            #   - One name is a substring of the other (strong signal), OR
            #   - Similarity is above a moderate threshold (they share domain)
            #     but not so high they're likely synonyms (those are already
            #     deduplicated by UnionFind at >0.7)
            if b_in_a or (0.4 <= similarity_score <= 0.7):
                # a might contain b (a is broader, b is substring/related)
                candidate_pairs.add((a, b))
            if a_in_b or (0.4 <= similarity_score <= 0.7):
                # b might contain a
                candidate_pairs.add((b, a))

    print(f"  Hierarchy candidates: {len(candidate_pairs)} pairs")
    return list(candidate_pairs)


# ---------------------------------------------------------------------------
# Pairwise Classification
# ---------------------------------------------------------------------------

def check_hierarchy(
    llm: dspy.LM,
    concept_pair: Tuple[str, str],
    document_context: str,
) -> dspy.Prediction:
    """
    Determine whether concept_a contains concept_b using three LLM calls:
      1. Forward analysis  (A contains B?)
      2. Backward analysis (B contains A?)
      3. Judge: reconciles both into a final verdict

    Mirrors the structure of has_prerequisite() exactly.

    Args:
        llm: DSPy language model
        concept_pair: (potential_parent, potential_child)
        document_context: source text for grounding

    Returns:
        Prediction with .contains (bool) and .explanation (str)
    """
    a, b = concept_pair

    with dspy.settings.context(lm=llm):
        classifier = dspy.Predict(HierarchyClassification)
        judge = dspy.Predict(HierarchyJudge)

        # Forward: does A contain B?
        forward = classifier(
            concept_a=a, concept_b=b, document_context=document_context
        )
        # Backward: does B contain A?
        backward = classifier(
            concept_a=b, concept_b=a, document_context=document_context
        )

        # Judge reconciles
        result = judge(
            concept_a=a,
            concept_b=b,
            forward_contains=forward.contains,
            forward_explanation=forward.explanation,
            backward_contains=backward.contains,
            backward_explanation=backward.explanation,
        )

    return result


# ---------------------------------------------------------------------------
# Top-Level Extraction Function
# ---------------------------------------------------------------------------

def extract_hierarchy(
    llm: dspy.LM,
    concepts: List[str],
    entity_appearance: Dict[str, int],
    document_texts: List[str],
    max_context_chars: int = 3000,
) -> List[Tuple[str, str]]:
    """
    Extract hierarchy relationships from a flat list of concepts using
    pairwise LLM classification.

    Pipeline:
      1. Generate candidate pairs (filtered by similarity + substring heuristics)
      2. Classify each pair with forward/backward/judge pattern
      3. Remove cycles to ensure a valid DAG
      4. Resolve multi-parent conflicts to enforce tree structure

    Args:
        llm: DSPy language model
        concepts: deduplicated concept list
        entity_appearance: {concept: first page of appearance}
        document_texts: list of page texts for context
        max_context_chars: max chars of context to pass to LLM

    Returns:
        List of verified (parent, child) tuples
    """
    context = "\n".join(document_texts)[:max_context_chars]

    # Step 1: Generate candidates
    candidates = get_hierarchy_candidates(concepts, entity_appearance)

    # Step 2: Classify each pair
    verified = []

    def classify_pair(i, pair):
        print(f"  Hierarchy pair {i+1} / {len(candidates)}")
        result = check_hierarchy(llm, pair, context)
        return pair, result.contains

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(classify_pair, i, pair): pair
            for i, pair in enumerate(candidates)
        }
        for future in as_completed(futures):
            pair, contains = future.result()
            if contains:
                verified.append(pair)

    print(f"  Hierarchy: {len(verified)} pairs verified out of {len(candidates)} candidates")

    # Step 3: Remove cycles
    verified = _remove_containment_cycles(verified)

    # Step 4: Resolve conflicts — a child should have at most one parent
    verified = _resolve_multiple_parents(verified)

    return verified


# ---------------------------------------------------------------------------
# Index Building
# ---------------------------------------------------------------------------

def build_hierarchy_index(
    hierarchy_pairs: List[Tuple[str, str]],
    all_concepts: List[str],
) -> Dict:
    """
    Build lookup structures from verified hierarchy pairs.

    Returns a dict with:
      - parent_to_children: {parent: set of children}
      - child_to_parent: {child: parent or None}
      - roots: concepts with no parent
      - levels: {concept: depth} where 0 = root/standalone
    """
    parent_to_children = defaultdict(set)
    child_to_parent = {}

    for parent, child in hierarchy_pairs:
        parent_to_children[parent].add(child)
        child_to_parent[child] = parent

    all_parents = set(parent_to_children.keys())
    all_children = set(child_to_parent.keys())
    roots = (all_parents - all_children) | (set(all_concepts) - all_parents - all_children)

    levels = {}
    def _assign_depth(concept, depth):
        levels[concept] = depth
        for child in parent_to_children.get(concept, []):
            _assign_depth(child, depth + 1)

    for concept in all_concepts:
        if concept not in all_children:
            _assign_depth(concept, 0)

    return {
        "parent_to_children": dict(parent_to_children),
        "child_to_parent": child_to_parent,
        "roots": roots,
        "levels": levels,
    }


def get_hierarchy_aware_prerequisite_candidates(
    concepts: List[str],
    hierarchy_index: Dict,
) -> List[Tuple[str, str]]:
    """
    Generate prerequisite candidate pairs scoped by hierarchy.

    Rules:
      - SKIP pairs where one contains the other (that's hierarchy, not prerequisite)
      - ALLOW sibling pairs (same parent)
      - ALLOW cross-branch pairs (different parents)
      - ALLOW pairs involving standalone concepts
    """
    child_to_parent = hierarchy_index["child_to_parent"]
    parent_to_children = hierarchy_index["parent_to_children"]

    containment_set = set()
    for parent, children in parent_to_children.items():
        for child in children:
            containment_set.add((parent, child))
            containment_set.add((child, parent))

    candidate_pairs = set()
    for a in concepts:
        for b in concepts:
            if a == b:
                continue
            if (a, b) in containment_set:
                continue

            similarity_score = get_similarity(a, b)

            parent_a = child_to_parent.get(a)
            parent_b = child_to_parent.get(b)
            same_parent = parent_a is not None and parent_a == parent_b

            if same_parent:
                if 0.3 <= similarity_score <= 0.7:
                    candidate_pairs.add((a, b))
            else:
                if 0.2 <= similarity_score <= 0.75:
                    candidate_pairs.add((a, b))

    print(f"  Hierarchy-aware prerequisite candidates: {len(candidate_pairs)} pairs")
    return list(candidate_pairs)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _remove_containment_cycles(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Remove pairs that would create cycles in the containment DAG."""
    adj = defaultdict(set)
    clean = []

    for parent, child in pairs:
        adj[parent].add(child)
        if _has_cycle(adj, parent):
            adj[parent].discard(child)
        else:
            clean.append((parent, child))

    return clean


def _has_cycle(adj: Dict[str, Set[str]], start: str) -> bool:
    """DFS cycle detection from start node."""
    visited = set()
    stack = set()

    def dfs(node):
        visited.add(node)
        stack.add(node)
        for neighbor in adj.get(node, []):
            if neighbor not in visited:
                if dfs(neighbor):
                    return True
            elif neighbor in stack:
                return True
        stack.discard(node)
        return False

    return dfs(start)


def _resolve_multiple_parents(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """
    If a child has multiple parents, keep only the tightest fit
    (highest semantic similarity). This enforces a tree structure.

    If you want to allow a DAG (multiple parents), remove this function.
    """
    child_parents = defaultdict(list)
    for parent, child in pairs:
        child_parents[child].append(parent)

    resolved = []
    for child, parents in child_parents.items():
        if len(parents) == 1:
            resolved.append((parents[0], child))
        else:
            best_parent = max(parents, key=lambda p: get_similarity(p, child))
            resolved.append((best_parent, child))

    return resolved