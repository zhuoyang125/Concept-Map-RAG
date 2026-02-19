import numpy as np
import dspy
import os
import pandas as pd
from typing import List
from sklearn.metrics.pairwise import cosine_similarity
from src import LearningPathRAG, StandardRAG
from dotenv import load_dotenv

load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

class FaithfulnessStatements(dspy.Signature):
    '''
    Given a question and answer, create one or more statements from each sentence in the given answer.
    Focus on extracting technical claims, definitions, or statements involving specific concepts, and ignore conversational filler.
    '''
    question: str = dspy.InputField(desc='question')
    answer: str = dspy.InputField(desc='answer')
    statements: List[str] = dspy.OutputField(desc='list of statements from sentences in the answer')

class FaithfulnessVerification(dspy.Signature):
    '''
    Determine if a statement is supported by the provided context.
    
    A statement is considered SUPPORTED if:
    1. It is directly supported by the text content in the context, OR
    2. It correctly references or mentions concepts that appear in the concept list
    
    Provide a brief explanation before the verdict.
    '''
    text_context: str = dspy.InputField(desc='text content from lecture material')
    concept_list: List[str] = dspy.InputField(desc='list of concepts present in the context')
    statement: str = dspy.InputField(desc='the provided statement to verify')

    verdict: bool = dspy.OutputField(desc='verdicts as a boolean')
    explanation: str = dspy.OutputField(desc='brief explanation of verdict')

class AnswerRelevanceQuestions(dspy.Signature):
    '''
    Generate n relevant questions that can be answered well by the given answer.
    '''
    answer: str = dspy.InputField(desc='answer')
    n: int = dspy.InputField(desc='the number of questions to produce.')
    questions: List[str] = dspy.OutputField(desc='n questions which can be answered well by the given answer.')

class ContextRelevanceChecker(dspy.Signature):
    '''
    Evaluate the relevance of retrieved context for answering a question.
    
    For concept_list: Determine which concepts are relevant prerequisites or related topics.
    For text_chunks: Determine which text passages contain information useful for answering.
    
    Return the relevant items from each category.
    '''
    concept_list: List[str] = dspy.InputField(desc='List of concept names from knowledge graph')
    text_chunks: List[str] = dspy.InputField(desc='List of text passages from lecture materials')
    question: str = dspy.InputField(desc='The question to answer')
    
    relevant_concepts: List[str] = dspy.OutputField(desc='Concepts from concept_list that are relevant')
    relevant_chunks: List[str] = dspy.OutputField(desc='Text chunks that contain relevant information')

class ProgressionAssessor(dspy.Signature):
    '''
    System/Role:
    You are an expert instructional designer. Evaluate the learning path’s Progression towards the given target concept: the logical sequencing of topics,
    prerequisite coverage, incremental difficulty, and scaffolding toward the stated goal. Be strict, specific, and evidence-based.

    Evaluation Criteria:
    Define and rate "Progression" using these dimensions:
    - Prerequisite Alignment: Are foundational skills covered before advanced topics?
    - Conceptual Coherence: Do steps build conceptually and reduce cognitive load?
    - Difficulty Ramp: Is there a clear, gradual increase in complexity and independence?
    - Skill Transfer: Do later steps reuse and extend earlier skills toward the goal?

    Scale:
    Use a 1–5 Likert rating for overall Progression, where:
    1 = Very poor (disjointed ordering; missing prerequisites; abrupt jumps)
    2 = Poor (some ordering but key gaps; weak scaffolding)
    3 = Adequate (mostly logical with minor gaps or uneven pacing)
    4 = Good (clear scaffolding; minor issues only)
    5 = Excellent (exemplary sequencing, scaffolding, and evidence of skill consolidation)
    
    Provide a brief explanation for your score.
    '''
    learning_path: str = dspy.InputField(desc='learning path')
    target_concept: str = dspy.InputField(desc='target concept to learn')
    score: int = dspy.OutputField(desc='rating of the learning path progression')
    explanation: str = dspy.OutputField(desc='brief explanation of the rating')

class RagGenerationTester:
    def __init__(self, question: str, answer: str, context: List, lm: dspy.LM):
        self.llm = lm
        self.question = question
        self.answer = answer
        self.context = context

    def faithfulness_score(self) -> float:
        with dspy.settings.context(lm=self.llm):
            # print('Faithfulness check')
            # print('Retrieving statements from generated answer..')
            statement_generator = dspy.Predict(FaithfulnessStatements)
            statement_results = statement_generator(
                    question=self.question,
                    answer=self.answer
                    )
            text_content, concept_names = [], []
            for item in self.context:
                if item.get('source') == 'vector_store':
                    text_content.append(item.get('concept', ''))
                else:
                    # Graph result - extract concept name
                    concept_names.append(item.get('concept', ''))
            verifier = dspy.Predict(FaithfulnessVerification)
            faithful_num = 0
            for statement in statement_results.statements:
                verification_result = verifier(
                        text_context='\n'.join(text_content),
                        concept_list=concept_names,
                        statement=statement
                        )
                if verification_result.verdict:
                    faithful_num += 1
            score = faithful_num / len(statement_results.statements)
            return score
            
    def answer_relevance_score(self, n: int = 5) -> float:
        # print('Answer relevance check')
        emb_model = dspy.Embedder(model='text-embedding-ada-002',
                                  api_key=openai_api_key
                                  )
        generated_questions = []
        with dspy.settings.context(lm=self.llm):
            # print('Generating likely questions..')
            question_generator = dspy.Predict(AnswerRelevanceQuestions)
            questions = question_generator(n=n, answer=self.answer)
            generated_questions = questions.questions

        # compute embedding similarity
        # print('Computing embeddings..')
        cos_sim_sum = 0 
        for generated_question in generated_questions:
            true_emb = emb_model(self.question.strip())
            gen_emb = emb_model(generated_question.strip())
            cos_sim = cosine_similarity(true_emb.reshape(1, -1), gen_emb.reshape(1, -1))[0][0]
            cos_sim_sum += cos_sim
        return cos_sim_sum / n

    def context_relevance_score(self) -> float:
        with dspy.settings.context(lm=self.llm):
            try:
                if not self.context:
                    return 0.0
            
                # Separate concepts from text chunks
                concept_names = []
                text_chunks = []
                for item in self.context:
                    if item.get('source') == 'vector_store':
                        text_chunks.append(item.get('concept', ''))
                    else:
                        concept_names.append(item.get('concept', ''))
            
                context_checker = dspy.Predict(ContextRelevanceChecker)
                result = context_checker(
                    concept_list=concept_names,
                    text_chunks=text_chunks,
                    question=self.question
                )
                
                # Combined score
                total_items = len(concept_names) + len(text_chunks)
                relevant_items = len(result.relevant_concepts) + len(result.relevant_chunks)
                
                return relevant_items / total_items if total_items > 0 else 0.0
                
            except Exception as e:
                return 0.0
 
    def progression_score(self, target_concept: str) -> int:
        with dspy.settings.context(lm=self.llm):
            try: 
                progression_assessor = dspy.Predict(ProgressionAssessor)
                # print(self.answer)
                progression_results = progression_assessor(learning_path=self.answer, target_concept=target_concept)
                print(progression_results.explanation)
                print(progression_results.score)
                return progression_results.score
            except Exception as e:
                print(e)
                return 0.0
            
if __name__ == '__main__':
    
    haiku_llm = dspy.LM('anthropic/claude-haiku-4-5-20251001', api_key=anthropic_api_key, max_tokens=8000, temperature=0.7)
    rag = LearningPathRAG(llm=haiku_llm, collection_name='drl')
    standard_rag = StandardRAG(llm=haiku_llm, collection_name='drl')

    queries = [
        # # Prerequisites
        # "What are the prerequisites for TD learning?",
        # "What concepts should I learn before the actor-critic method?",
        # "What are the prerequisites for DQN?",
        # "What concepts are needed to understand the TD error?",
        # "Before learning policy network, what concepts should I know about?",
        # "What should I learn before stochastic gradient ascent?",
        #
        # # Applications
        # "What are some applications of the state-value function?",
        # "Which methods make use of random variables?",
        # "What are some direct applications of temporal difference learning?",
        # "Which concepts use the concept of an agent?",
        #
        # # Related Concepts
        # "What concepts are related to critic?",
        # "What are some topics related to neural network?",
        # "What concepts are associated with state?",
        # "What are some concepts related to a deterministic policy?",
        # "What ideas are connected to a policy function?",
        
        # Learning Paths
        "What's a good learning path for policy-based methods?",
        "What is the learning path to understand the actor-critic method?",
        "What topics are on the learning path for DQN?",
        "What is the learning path to understand the optimal action-value function?",
        "What's a good learning path for policy gradient?",
        "Give me a full comprehensive plan to learn TD learning.",
        "I want a guide to learn about neural network from the beginning.",
        "I want a step-by-step plan to master deterministic policy.",
        "Can you recommend a full study guide for learning value-based methods?",
        "I want to learn expectation from scratch, what are the steps needed?",
        # "Explain to me Kruskal's.",
        # "What is needed for me to learn about Steiner Tree?",
        # "How should I go about learning Heap?",
        # "How do MST algorithms work?",
        # "Explain to me what's the master theorem.",
        # "How do you build a kd-Tree?",
        # "Teach me how I should go about learning QuickSort?"
        # "What is needed for me to learn about "
    ]
    c_rag_sum = 0.0
    f_rag_sum, a_rag_sum, progression_rag_sum = 0.0, 0.0, 0.0
    f_vanilla_sum, a_vanilla_sum, progression_vanilla_sum = 0.0, 0.0, 0.0

    path_results = []
    for i, query in enumerate(queries):
        # Query with both graph and vector search enabled
        response = rag.query(query, use_vector_search=True, k=5)
        # response = standard_rag.query(query, k=5)
        print(f"\n{'='*80}")
        print(f"Query {i+1}: {query}")
        print(f"{'='*80}")
        # print(f"\nConcept: {response['concept']}")
        # print(f"Category: {response['category']}")

        # Combine graph and vector results for comprehensive context
        combined_context = response['graph_results'] + [
            {'concept': chunk['content'], 'source': 'vector_store'}
            for chunk in response['vector_results']
        ]
        # combined_context = [
        #     {'concept': chunk['content'], 'source': 'vector_store'}
        #     for chunk in response['retrieved_docs']
        # ]

        # print(f"\n--- COMBINED CONTEXT ({len(combined_context)} items) ---")
        # print(f"Graph results: {len(response['graph_results'])}")
        # print(f"Vector results: {len(response['vector_results'])}")
        # print(f"\nCombined Context Details:")
        # for idx, ctx in enumerate(combined_context, 1):
        #     print(f"{idx}. {ctx}")
        # print(f"\nNatural Response:\n{response['natural_response']}")
        # print(f"{'='*80}\n")

        rag_tester = RagGenerationTester(
                question=query,
                answer=response['natural_response'],
                context=combined_context,
                lm=pro_llm
                )
        # rag_tester = RagGenerationTester(
        #         question=query,
        #         answer=response['response'],
        #         context=combined_context,
        #         lm=pro_llm
        #         )
        path_results.append({
            'query': query,
            'graph_results': response['graph_results'],
            'vector_results': response['vector_results'],
            'response': response['natural_response']
        })
        # path_results.append({
        #     'query': query,
        #     'retrieved_docs': response['retrieved_docs'],
        #     'response': response['response']
        # })
        vanilla_tester = RagGenerationTester(
                question=query,
                answer=flash_llm(query),
                context=combined_context,
                lm=pro_llm
                )
        # rag_faithfulness_score = rag_tester.faithfulness_score()
        # rag_answer_relevance = rag_tester.answer_relevance_score()
        rag_progression = rag_tester.progression_score(response['concept'])
        # rag_context_relevance = rag_tester.context_relevance_score()

        # vanilla_faithfulness_score = vanilla_tester.faithfulness_score()
        # vanilla_answer_relevance = vanilla_tester.answer_relevance_score()
        # vanilla_progression = vanilla_tester.progression_score(response['concept'])

        # f_rag_sum += rag_faithfulness_score
        # a_rag_sum += rag_answer_relevance
        progression_rag_sum += rag_progression
        # c_rag_sum += rag_context_relevance
        # print(f"RAG - Faithfulness: {rag_faithfulness_score}, Answer Relevance: {rag_answer_relevance}, Context Relevance: {rag_context_relevance}")
        # f_vanilla_sum += vanilla_faithfulness_score
        # a_vanilla_sum += vanilla_answer_relevance
        # progression_vanilla_sum += vanilla_progression

    # compute averages
    # f_rag_avg = f_rag_sum / len(queries)
    # a_rag_avg = a_rag_sum / len(queries)
    # c_rag_avg = c_rag_sum / len(queries)
    progression_rag_avg = progression_rag_sum / len(queries)

    # f_vanilla_avg = f_vanilla_sum / len(queries)
    # a_vanilla_avg = a_vanilla_sum / len(queries)
    # progression_vanilla_avg = progression_vanilla_sum / len(queries)
    # print(f"Average faithfulness: {f_rag_avg}, Average answer relevance: {a_rag_avg}, Average context relevance: {c_rag_avg}")
    print(f"Average progression of RAG: {progression_rag_avg}")
    # print(f"Average faithfulness: {f_vanilla_avg}, Average answer relevance: {a_vanilla_avg}, Average progression: {progression_vanilla_avg}")
    # print(f"Average progression of Vanilla LLM: {progression_vanilla_avg}")
    # df = pd.DataFrame(path_results)
    # df.to_csv('vanilla_rag_learning_path_results.csv', index=False)








            
    