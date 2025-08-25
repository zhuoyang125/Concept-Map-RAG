import numpy as np
import dspy
from typing import List
from sklearn.metrics.pairwise import cosine_similarity
from src import LearningPathRAG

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
    Your task is to act as a strict fact-checker. You will be given the user question and a list of trusted concepts from a knowledge graph.
    You must verify if the given statement can be directly inferred from this concept list.

    **Verification Steps:**
    1.  **Identify Core Concept:** First, analyze the provided user question and identify its core technical concept or entity of interest.
    2.  **Verify Statement:** Then, perform the following checks using the core concept you just identified:
    * A statement is **faithful** if it is about the **identified core concept**.
    * The claims in the statement must also be supported by, or be a plausible inference from, the concepts in the provided context.
    * It is acceptable for the statement to contain the **identified core concept**, even if that concept is not in the provided context.
    * Flag as unfaithful if the statement introduces new technical concepts not found in either the **identified core concept** or the context.
    '''
    question: str = dspy.InputField(desc='user question')
    context: str = dspy.InputField(desc='context provided as a subgraph of a knowledge graph')
    statement: str = dspy.InputField(desc='the provided statement')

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
    Given a question and a list of concepts, extract the relevant concepts that 
    can potentially help answer the question. While extracting concepts, you are not
    allowed to make any changes to the concepts.
    '''
    concepts: List[str] = dspy.InputField(desc='List of concepts')
    question: str = dspy.InputField(desc='question that may be answered by the list of concepts provided.')
    relevant_concepts: List[str] = dspy.OutputField(desc='List of concepts from the given input concepts that are useful and relevant in answering the question.')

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
            verifier = dspy.Predict(FaithfulnessVerification)
            faithful_num = 0
            for statement in statement_results.statements:
                verification_result = verifier(
                        question=self.question,
                        context=self.context,
                        statement=statement
                        )
                if verification_result.verdict:
                    faithful_num += 1
            score = faithful_num / len(statement_results.statements)
            return score
            
    def answer_relevance_score(self, n: int = 5) -> float:
        # print('Answer relevance check')
        emb_model = dspy.Embedder(model='text-embedding-ada-002',
                                api_key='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')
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
        # print('Context relevance check')
        with dspy.settings.context(lm=self.llm):
            try:
                context_list = self.context
                if not context_list:
                    return 0.0
                context_checker = dspy.Predict(ContextRelevanceChecker)
                context_titles = {c['concept'] for c in context_list} # set as learning path response has multiple depths
                # print('Filtering out relevant concepts..')
                relevant_concepts = context_checker(concepts=context_titles, question=self.question)
                # print(relevant_concepts.explanation)

                cr_score = len(relevant_concepts.relevant_concepts) / len(context_titles)

                return cr_score

            except Exception as e:
                return 0.0
    
    def progression_score(self, target_concept: str) -> int:
        with dspy.settings.context(lm=self.llm):
            try: 
                progression_assessor = dspy.Predict(ProgressionAssessor)
                # print(self.answer)
                progression_results = progression_assessor(learning_path=self.answer, target_concept=target_concept)
                print(progression_results.explanation)
                return progression_results.score
            except Exception as e:
                print(e)
                return 0.0
            
if __name__ == '__main__':
    
    flash_llm = dspy.LM('gemini/gemini-2.5-flash', api_key='AIzaSyDx5DPGsIcop08h_l0Ppip-R9eweSsk8yU', max_tokens=8000)
    pro_llm = dspy.LM('gemini/gemini-2.5-pro', api_key='AIzaSyDx5DPGsIcop08h_l0Ppip-R9eweSsk8yU', max_tokens=8000, temperature=0.7)
    rag = LearningPathRAG(llm=flash_llm)


    queries = [
        # Prerequisites
        # "What are the prerequisites for temporal difference learning?",
        # "What concepts should I learn before the actor-critic method?",
        # "What are the prerequisites for DQN?",
        # "What concepts are needed to understand the TD error?",
        # "What are the foundational ideas behind a policy network?",
        # "What should I learn before stochastic gradient ascent?",
        #
        # # Applications
        # "What are some applications of the state-value function?",
        # "Which methods use random variables?",
        # "What can I learn after learning about reward system?",
        # "What are some direct applications of temporal difference learning?",
        # "Which concepts use the concept of an agent?",
        #
        # # Related Concepts
        # "What concepts are related to a critic?",
        # "What are some topics related to a neural network?",
        # "What concepts are associated with a state?",
        # "What are some concepts related to a deterministic policy?",
        # "What ideas are connected to a policy function?",
        #
        # Learning Paths
        "What's a good learning path for policy-based methods?",
        "What is the learning path to understand the actor-critic method?",
        "What topics are on the learning path for DQN?",
        "What is the learning path to understand the optimal action-value function?",
        "What's a good learning path for policy gradient?",
        "Give me a full comprehensive plan to learn temporal difference learning.",
        "I want a guide to learn about neural network from the beginning."
        "I want a step-by-step plan to master deterministic policy gradient.",
        "Can you recommend a full study guide for learning value-based methods?",
        "I want to learn the concept of expectation from scratch, what are the steps needed?"
    ]

    f_rag_sum, a_rag_sum, progression_rag_sum = 0.0, 0.0, 0.0
    f_vanilla_sum, a_vanilla_sum, progression_vanilla_sum = 0.0, 0.0, 0.0

    for i, query in enumerate(queries):
        print(query)
        response = rag.query(query)
        rag_tester = RagGenerationTester(
                question=query,
                answer=response['natural_response'],
                context=response['results'],
                lm=pro_llm
                )
        vanilla_tester = RagGenerationTester(
                question=query,
                answer=flash_llm(query),
                context=response['results'],
                lm=pro_llm
                )
        print(response['results'])
        # print(flash_llm(query))
        # rag_faithfulness_score = rag_tester.faithfulness_score()
        # rag_answer_relevance = rag_tester.answer_relevance_score()
        rag_progression = rag_tester.progression_score(response['concept'])
        # rag_context_relevance = rag_tester.context_relevance_score()
        # vanilla_faithfulness_score = vanilla_tester.faithfulness_score()
        # vanilla_answer_relevance = vanilla_tester.answer_relevance_score()
        vanilla_progression = vanilla_tester.progression_score(response['concept'])
        print('RAG')
        print(rag_progression)
        print('Vanilla')
        print(vanilla_progression)
        print('=' * 20)
        # f_rag_sum += rag_faithfulness_score
        # a_rag_sum += rag_answer_relevance
        progression_rag_sum += rag_progression
        # c_rag_sum += rag_context_relevance
        # f_vanilla_sum += vanilla_faithfulness_score
        # a_vanilla_sum += vanilla_answer_relevance
        progression_vanilla_sum += vanilla_progression

    # compute averages
    # f_rag_avg = f_rag_sum / len(queries)
    # a_rag_avg = a_rag_sum / len(queries)
    progression_rag_avg = progression_rag_sum / len(queries)

    # f_vanilla_avg = f_vanilla_sum / len(queries)
    # a_vanilla_avg = a_vanilla_sum / len(queries)
    progression_vanilla_avg = progression_vanilla_sum / len(queries)
    # print(f"Average faithfulness: {f_rag_avg}, Average answer relevance: {a_rag_avg}, Average progression: {progression_rag_avg}")
    # print(f"Average faithfulness: {f_vanilla_avg}, Average answer relevance: {a_vanilla_avg}, Average progression: {progression_vanilla_avg}")
    print(f"Average progression of RAG: {progression_rag_avg}, Average progression of vanilla: {progression_vanilla_avg}")







            
