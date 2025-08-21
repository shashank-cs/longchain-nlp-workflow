"""
Vector store management utilities
"""
import os
from typing import List, Optional
import logging
from pathlib import Path

from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer

class VectorStoreManager:
    """Manages vector store operations for document retrieval"""

    def __init__(self, persist_directory: str = "./chroma_db", embedding_model: str = "text-embedding-ada-002"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        self.embedding_model = embedding_model
        self.logger = logging.getLogger(__name__)

        # Initialize embeddings
        try:
            self.embeddings = OpenAIEmbeddings(model=embedding_model)
        except Exception as e:
            self.logger.warning(f"Failed to initialize OpenAI embeddings: {e}")
            self.logger.info("Falling back to sentence-transformers")
            # Fallback to sentence-transformers for demo purposes
            self._sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.embeddings = self._get_sentence_embeddings

        self.vector_store = None

    def _get_sentence_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Fallback embedding function using sentence-transformers"""
        if isinstance(texts, str):
            texts = [texts]
        return self._sentence_model.encode(texts).tolist()

    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """Create a new vector store from documents"""
        try:
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=str(self.persist_directory)
            )
            self.vector_store.persist()
            self.logger.info(f"Created vector store with {len(documents)} documents")
            return self.vector_store
        except Exception as e:
            self.logger.error(f"Failed to create vector store: {e}")
            raise

    def load_vector_store(self) -> Optional[Chroma]:
        """Load existing vector store"""
        try:
            if self.persist_directory.exists():
                self.vector_store = Chroma(
                    persist_directory=str(self.persist_directory),
                    embedding_function=self.embeddings
                )
                self.logger.info("Loaded existing vector store")
                return self.vector_store
        except Exception as e:
            self.logger.error(f"Failed to load vector store: {e}")

        return None

    def add_documents(self, documents: List[Document]):
        """Add new documents to existing vector store"""
        if self.vector_store is None:
            self.vector_store = self.create_vector_store(documents)
        else:
            self.vector_store.add_documents(documents)
            self.vector_store.persist()
            self.logger.info(f"Added {len(documents)} documents to vector store")

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Perform similarity search"""
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        results = self.vector_store.similarity_search(query, k=k)
        self.logger.info(f"Found {len(results)} similar documents for query")
        return results

    def similarity_search_with_score(self, query: str, k: int = 5) -> List[tuple]:
        """Perform similarity search with scores"""
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        results = self.vector_store.similarity_search_with_score(query, k=k)
        self.logger.info(f"Found {len(results)} similar documents with scores")
        return results

    def delete_vector_store(self):
        """Delete the vector store"""
        import shutil
        if self.persist_directory.exists():
            shutil.rmtree(self.persist_directory)
            self.logger.info("Deleted vector store")
        self.vector_store = None
