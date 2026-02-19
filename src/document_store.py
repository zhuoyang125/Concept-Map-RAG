"""Simple document store for semantic similarity search using ChromaDB"""
import os
from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Fallback to old import for compatibility
    from langchain_community.embeddings import HuggingFaceEmbeddings


class DocumentStore:
    """Manages document chunking and vector storage"""

    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "lecture_content"):
        """Initialize the document store with ChromaDB

        Args:
            persist_directory: Directory to persist the vector database
            collection_name: Name of the collection (e.g., database name)
        """
        # Use the same embedding model as in your existing code
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize text splitter with simple chunking strategy
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        # Initialize ChromaDB
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )

    def add_documents(self, documents: List[Document]):
        """Chunk and add documents to the vector store

        Args:
            documents: List of LangChain Document objects with page_content
        """
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)

        # Add to vector store
        self.vectorstore.add_documents(chunks)
        print(f"Added {len(chunks)} chunks to vector store")

    def search(self, query: str, k: int = 5) -> List[Document]:
        """Search for relevant document chunks

        Args:
            query: The search query
            k: Number of results to return

        Returns:
            List of relevant Document chunks with page_content and metadata
        """
        results = self.vectorstore.similarity_search(query, k=k)
        return results

    def clear(self):
        """Clear all documents from the vector store"""
        # Delete and recreate the collection
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            collection_name=self.vectorstore._collection.name,
            embedding_function=self.embeddings,
            persist_directory=self.vectorstore._persist_directory
        )
