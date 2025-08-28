# Automated Educational Chatbot Development via Knowledge Graphs Extracted from Lecture Content

## Overview

This project is a package that automatically constructs a knowledge graph from lecture materials (e.g., PDF notes) and uses it to power an educational chatbot. This is implemented as a RAG-based system that can answer student queries about concepts, prerequisites, and learning paths based on a structured representation of the course content.

---

## Features

* **Knowledge Graph Extraction**: Automatically extracts key concepts and their prerequisite relationships from PDF documents.
* **RAG-based Chatbot**: Implements a Retrieval-Augmented Generation (RAG) pipeline to answer user questions.
* **LLM & Feature-Based Methods**: Supports both Large Language Model (LLM) and traditional feature-based methods for prerequisite relationship extraction.
* **Neo4j Integration**: Stores and visualizes the extracted knowledge graph in a Neo4j database.

---

## Project Structure
In `src/` directory, `create_kg.py` and `rag.py` are the main scripts for knowledge graph creation and RAG implementation. In`test/` directory, we store scripts that evaluate different aspects of graph generation and RAG performance.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/ese-ada-lovelace-2024/irp-zyc24.git
    cd irp-zyc24
    ```

2.  **Set up the environment:**
    * **Using Conda (recommended):**
        ```bash
        conda env create -f environment.yml
        conda activate kg
        ```
    * **Using pip:**
        ```bash
        python -m venv venv
        source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
        pip install -r requirements.txt
        ```
3. **Install the package:**
   ```bash
   pip install -e .
   ```

5.  **Set up API Keys:**
    Create a `.env` file in the root directory and add your API keys:
    ```
    GEMINI_API_KEY="your_gemini_api_key_here"
    ```
    A Gemini API key is required as our system is built around Gemini models. For testing, a HuggingFace token and OpenAI API key is also required to access datasets and models.
    ```
    OPENAI_API_KEY="your_openai_api_key_here"
    HUGGING_FACE_API_KEY="your_huggingface_api_key_here"
    ```
6. **Set up Neo4j Database**
   The knowledge is saved in a Neo4j database instance. Before executing the modules, ensure a running database instance and update the environment variables in `src/create_kg.py` and `src/rag.py`.

---

## Usage

**Import and Use in a Script**

You can now import the core `create_knowledge_graph` function for knowledge graph creation, and `LearningPathRAG` class for a running RAG instance based on the graph created.


**Example (`run.py`):**
```python
import os
import dspy
from langchain_neo4j import Neo4jGraph
from src.create_kg import create_knowledge_graph
from src.rag import LearningPathRAG

# --- 1. Setup Your Environment ---
os.environ["NEO4J_URI"] = "bolt://localhost:7689"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"
os.environ["GEMINI_API_KEY"] = "YOUR_API_KEY_HERE"

graph_db = Neo4jGraph()
llm = dspy.LM('gemini/gemini-2.5-flash', api_key=os.getenv("GEMINI_API_KEY"))
dspy.configure(lm=llm)

# --- 2. Call the Function ---
print("--- Running KG creation for a new document ---")
create_knowledge_graph(
    filepath='path/to/your/lecture.pdf',
    start_page=1,
    end_page=10,
    graph=graph_db,
    entity_llm=llm,
    prereq_llm=llm,
    prereq_method='llm'
)
rag = LearningPathRAG(llm=llm)
response = rag.query("What should I learn after conditional probability?")
```

**Run as standalone modules**
Another way is to run the individual modules directly. However, RAG queries have to be defined at runtime.

```bash
python -m src.create_kg "path/to/your/lecture.pdf" <start_page> <end_page>
```
and 
```bash
python -m src.rag
```
## License
This project is licensed under the MIT License - see the [LICENSE](/LICENSE.txt) file for details.
