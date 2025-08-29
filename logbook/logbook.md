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
  *   To do: Analyse strengths/weaknesses of entity extraction approaches, look for other methods in similar papers like MOOCCubeX shared by YWX.

#### Date: 30/7

*   **Present:** LY, CZY, YWX
*   **Key points:**
  * Went back to the drawing board, implemented a two-pass LLM approach that worked very well, matching performance from current literature.
  * Currently trying an NLP technique for keyphrase extraction: regex to extract candidates, then scoring candidates by 'phraseness' and 'informativeness'. Seeing if this can support LLM for stronger performance. https://aclanthology.org/I17-1088/.
  * Shared how currently for prerequisite extraction, I'm currently just using an LLM to decide. At least we have a pipeline to create KGs. LLM performance on dataset: Mean F1: 0.6714707670302162, Mean Precision: 0.643416529830323, Mean Recall: 0.7112554112554113
  * To do: Finish NLP technique and try to improve entity extraction performance.

#### Date: 6/8

*   **Present:** LY, CZY, YWX
*   **Key points:**
  * LLM two-pass is still the best approach, without any hybrid methods
  * Shared my simple RAG implementation, where I limit queries to four categories.
  * YWX asked how these learning paths can be evaluated, and I realised the evaluation methods found during the lit. review are not suitable.
  * Finished implementing RefD, but poor results, likely due to differences in Wikipedia dumps. Currently implementing newer papers using more complex Wikipedia features.
  * To do: Look into RAG and learning path evaluation frameworks. Test my RAG on reinforcement learning notes provided by YWX. Continue looking into newer methods for prerequisite extraction.

#### Date: 13/8

*   **Present:** LY, CZY, YWX
*   **Key points:**
  * Shared my proposed evaluation using the RAGAS framework, which can be easily adapted to our context.
  * Brought up that learning paths require additional evaluation, because the sequence of answers is crucial. Also good to assess pedagogigcal quality of learning paths.
  * Wikipedia features work well with supervised threshold selection, but poorly when unsupervised.
  
  * To do: continue working on prerequisite extraction, look into graph metrics e.g. pagerank
#### Date: 20/8

*   **Present:** LY, CZY, YWX
*   **Key points:**
  * Shared our slides to YWX for feedback. I further discussed how best to evaluate learning paths, especially without user feedback. She shared a paper which evaluated a tutoring system with LLMs, which was very useful.
  * Graph features show promise in prerequisite extraction, but needs further fine-tuning especially if it needs to be unsupervised.
  * To do: Keep trying to improve prerequisite extraction, implement RAGAS and collate all metrics for the report.
