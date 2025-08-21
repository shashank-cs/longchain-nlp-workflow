"""
Document processing utilities for various file formats
"""
import os
from pathlib import Path
from typing import List, Dict, Any
import logging

try:
    import PyPDF2
    from docx import Document as DocxDocument
except ImportError:
    print("Warning: PyPDF2 or python-docx not installed. Install with: pip install PyPDF2 python-docx")

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class DocumentProcessor:
    """Handles document loading and processing for various formats"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        self.logger = logging.getLogger(__name__)

    def load_document(self, file_path: str) -> str:
        """Load document content based on file extension"""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = file_path.suffix.lower()

        if extension == '.txt':
            return self._load_txt(file_path)
        elif extension == '.pdf':
            return self._load_pdf(file_path)
        elif extension == '.docx':
            return self._load_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {extension}")

    def _load_txt(self, file_path: Path) -> str:
        """Load text file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()

    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text()
            return text
        except Exception as e:
            self.logger.error(f"Error loading PDF {file_path}: {str(e)}")
            raise

    def _load_docx(self, file_path: Path) -> str:
        """Load Word document"""
        try:
            doc = DocxDocument(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            self.logger.error(f"Error loading DOCX {file_path}: {str(e)}")
            raise

    def process_document(self, file_path: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """Load and split document into chunks"""
        content = self.load_document(file_path)

        if metadata is None:
            metadata = {"source": file_path}

        # Split text into chunks
        text_chunks = self.text_splitter.split_text(content)

        # Create Document objects
        documents = []
        for i, chunk in enumerate(text_chunks):
            doc_metadata = metadata.copy()
            doc_metadata.update({
                "chunk_index": i,
                "total_chunks": len(text_chunks)
            })

            documents.append(Document(
                page_content=chunk,
                metadata=doc_metadata
            ))

        return documents

    def process_directory(self, directory_path: str) -> List[Document]:
        """Process all supported documents in a directory"""
        directory = Path(directory_path)
        supported_extensions = {'.txt', '.pdf', '.docx'}
        all_documents = []

        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    documents = self.process_document(str(file_path))
                    all_documents.extend(documents)
                    self.logger.info(f"Processed {file_path}: {len(documents)} chunks")
                except Exception as e:
                    self.logger.error(f"Failed to process {file_path}: {str(e)}")

        return all_documents
