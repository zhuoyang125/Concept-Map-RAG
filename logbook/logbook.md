# Logbook

Li Yang - LY (Teammate)
Chan Zhuo Yang - CZY
Yang Wenxia - YWX (Main Supervisor)
Marijan Beg - MB (Second Supervisor)

#### Date: 28/5

*   **Present:** LY, CZY, YWX, MB
*   **Key points:**
  *  Initial meeting, introduce the project and scopes
  *  Share existing literature
  *  To do: read up on past works, think about how we want to tackle this

#### Date: 5/6

*   **Present:** LY, CZY, YWX
*   **Key points:**
   *   Read up on some literature for each aspect of the pipeline: KG generation, RAG implementation, learning path recommendation, evaluation etc.
   *   Asked YWX about more specific project requirements, for example what are the inputs/outputs, what are the essential features?
   *   Discussed how LY and I would split up the task, I will focus more on KG generation and maybe RAG. LY will focus on customising answers based on student profiles.
   *   To do: have a more clear idea on my project objectives and plan.

#### Date: 10/6

*   **Present:** LY, CZY, YWX
*   **Key points:**
  *   Shared my proposed KG: has to be unsupervised methods, 1) LLM-based method like KGGen 2) keyphrase extraction with NLP methods, then link keyphrases to DBPedia to check keyphrase quality. Relatioships between keyphrases can be found using BERT embeddings.
  *   To do: focused literature review on KGs, draft out a feasible and meaningful project plan.  

#### Date: 18/6

*   **Present:** LY, CZY, YWX
*   **Key points:**
  * Implemented up to the entity aggregation steps of KGGen. Notably, there are many duplicates in the graph as clustering has not been implemented.
  * To do: got asked on how evaluation is typically done on these tasks, develop an evaluation framework to present.

#### Date: 25/6

*   **Present:** LY, CZY, YWX
*   **Key points:**
  *   Highlighted that sometimes I am rate-limited quickly by the LLM endpoints hosted by the school.
  *   Presented a KG evaluation approach from GenWiki: https://aclanthology.org/2020.coling-main.217.pdf. Breaks a graph into triplets (source - predicate - object) to compute accuracy and F1.
  *   Talked about tools I'm choosing: Neo4j as a graph database, LangChain for easy RAG prototyping
  *   To do: research on ways evaluate a learning path

#### Date: 2/7

*   **Present:** LY, CZY, YWX
*   **Key points:**
  *   Shared KG-Gen progress, implemented clustering on entities and relations
  *   Shared how the LLM often fails to generate structured outputs, causing the app to crash
  *   To do: look into dspy module for handling structured LLM outputs, look into ways to filter out poor quality entities. YWX suggested focusing on prerequisite relations instead of extracting relations from the text.

#### Date: 10/7

*   **Present:** LY, CZY, YWX
*   **Key points:**
  *   Shared a few papers on prerequisite extraction, focusing on reference distance (RefD)
  *   Experimented with several techniques to improve entity extraction, such as using DBpedia as a reference list and clustering methods
  *   To do: fine tune and select the best entity extraction method for the app. Look into suitable ways to evaluate prerequisite extraction.

#### Date: 16/7

*   **Present:** LY, CZY, YWX, MB
*   **Key points:**
  *   Evaluate entity extraction on the Inspec dataset. We are achieving very poor F1, analyse why the method is struggling
  *   Perhaps more lenient scoring approaches such as fuzzy matching
  *   Shared a prerequisite extraction dataset
  *   To do: Analyse strengths/weaknesses of entity extraction approaches, look for other methods in similar papers.

#### Date: 30/7

*   **Present:** LY, CZY, YWX, MB

