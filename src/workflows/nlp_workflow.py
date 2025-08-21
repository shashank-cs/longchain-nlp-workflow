"""
Main workflow orchestrator for document processing, summarization, and Q&A
"""
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMChain
from langchain.chains.summarize import load_summarize_chain
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

from ..utils import ConfigManager, DocumentProcessor, VectorStoreManager

class NLPWorkflowOrchestrator:
    """
    Main orchestrator for chaining NLP tasks:
    1. Document processing and ingestion
    2. Document summarization
    3. Question answering on processed documents
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = ConfigManager(config_path)
        self.logger = self._setup_logging()

        # Initialize components
        self.doc_processor = DocumentProcessor(
            chunk_size=self.config.get('workflows.document_processing.chunk_size', 1000),
            chunk_overlap=self.config.get('workflows.document_processing.chunk_overlap', 200)
        )

        self.vector_manager = VectorStoreManager(
            persist_directory=self.config.get('vector_store.persist_directory', './chroma_db')
        )

        # Initialize LLM
        api_key = self.config.get_api_key('openai')
        model_name = self.config.get('models.default_llm', 'gpt-3.5-turbo')

        if api_key:
            self.llm = ChatOpenAI(
                model_name=model_name,
                openai_api_key=api_key,
                temperature=0.3
            )
        else:
            self.logger.warning("OpenAI API key not found. Some features may not work.")
            self.llm = None

        self.documents = []
        self.processed_docs = []
        self.summaries = []
        self.qa_chain = None

    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = self.config.get('logging.level', 'INFO')
        log_file = self.config.get('logging.file', 'logs/workflow.log')

        # Create logs directory
        Path(log_file).parent.mkdir(exist_ok=True)

        logging.basicConfig(
            level=getattr(logging, log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

        return logging.getLogger(__name__)

    def ingest_documents(self, source_path: str) -> Dict[str, Any]:
        """
        Step 1: Ingest and process documents from a file or directory
        """
        self.logger.info(f"Starting document ingestion from: {source_path}")

        try:
            source = Path(source_path)

            if source.is_file():
                self.processed_docs = self.doc_processor.process_document(str(source))
            elif source.is_directory():
                self.processed_docs = self.doc_processor.process_directory(str(source))
            else:
                raise ValueError(f"Invalid source path: {source_path}")

            # Create vector store
            self.vector_manager.create_vector_store(self.processed_docs)

            result = {
                'status': 'success',
                'documents_processed': len(self.processed_docs),
                'total_chunks': len(self.processed_docs),
                'message': f'Successfully processed {len(self.processed_docs)} document chunks'
            }

            self.logger.info(result['message'])
            return result

        except Exception as e:
            error_msg = f"Failed to ingest documents: {str(e)}"
            self.logger.error(error_msg)
            return {'status': 'error', 'message': error_msg}

    def summarize_documents(self, summary_type: str = "map_reduce") -> Dict[str, Any]:
        """
        Step 2: Generate summaries of processed documents
        """
        if not self.processed_docs:
            return {'status': 'error', 'message': 'No documents to summarize. Please ingest documents first.'}

        if not self.llm:
            return {'status': 'error', 'message': 'LLM not available. Please check OpenAI API key.'}

        self.logger.info(f"Starting document summarization using {summary_type} method")

        try:
            # Create summarization chain
            summarize_chain = load_summarize_chain(
                self.llm, 
                chain_type=summary_type,
                verbose=True
            )

            # Generate summary
            summary_result = summarize_chain.run(self.processed_docs)

            self.summaries.append({
                'type': summary_type,
                'summary': summary_result,
                'document_count': len(self.processed_docs)
            })

            result = {
                'status': 'success',
                'summary': summary_result,
                'method': summary_type,
                'documents_summarized': len(self.processed_docs),
                'message': f'Successfully generated summary using {summary_type} method'
            }

            self.logger.info(result['message'])
            return result

        except Exception as e:
            error_msg = f"Failed to summarize documents: {str(e)}"
            self.logger.error(error_msg)
            return {'status': 'error', 'message': error_msg}

    def setup_qa_system(self) -> Dict[str, Any]:
        """
        Step 3: Setup Question-Answering system on processed documents
        """
        if not self.processed_docs:
            return {'status': 'error', 'message': 'No documents available. Please ingest documents first.'}

        if not self.llm:
            return {'status': 'error', 'message': 'LLM not available. Please check OpenAI API key.'}

        self.logger.info("Setting up Q&A system")

        try:
            # Load or create vector store
            vector_store = self.vector_manager.load_vector_store()
            if vector_store is None:
                vector_store = self.vector_manager.create_vector_store(self.processed_docs)

            # Create retrieval QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=vector_store.as_retriever(
                    search_kwargs={"k": self.config.get('workflows.question_answering.top_k', 5)}
                ),
                return_source_documents=True,
                verbose=True
            )

            result = {
                'status': 'success',
                'message': 'Q&A system setup successfully',
                'retriever_top_k': self.config.get('workflows.question_answering.top_k', 5)
            }

            self.logger.info(result['message'])
            return result

        except Exception as e:
            error_msg = f"Failed to setup Q&A system: {str(e)}"
            self.logger.error(error_msg)
            return {'status': 'error', 'message': error_msg}

    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Ask a question using the Q&A system
        """
        if not self.qa_chain:
            setup_result = self.setup_qa_system()
            if setup_result['status'] == 'error':
                return setup_result

        self.logger.info(f"Processing question: {question}")

        try:
            result = self.qa_chain({"query": question})

            response = {
                'status': 'success',
                'question': question,
                'answer': result['result'],
                'source_documents': [
                    {
                        'content': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                        'metadata': doc.metadata
                    }
                    for doc in result.get('source_documents', [])
                ],
                'message': 'Question answered successfully'
            }

            self.logger.info(f"Question answered: {len(result.get('source_documents', []))} source documents used")
            return response

        except Exception as e:
            error_msg = f"Failed to answer question: {str(e)}"
            self.logger.error(error_msg)
            return {'status': 'error', 'message': error_msg}

    def run_complete_workflow(self, source_path: str, questions: List[str] = None) -> Dict[str, Any]:
        """
        Run the complete workflow: ingest -> summarize -> Q&A
        """
        self.logger.info("Starting complete NLP workflow")

        workflow_results = {
            'workflow_status': 'started',
            'steps': {}
        }

        # Step 1: Ingest documents
        ingest_result = self.ingest_documents(source_path)
        workflow_results['steps']['ingestion'] = ingest_result

        if ingest_result['status'] == 'error':
            workflow_results['workflow_status'] = 'failed'
            return workflow_results

        # Step 2: Summarize documents
        summary_result = self.summarize_documents()
        workflow_results['steps']['summarization'] = summary_result

        # Step 3: Setup Q&A (even if summarization fails)
        qa_setup_result = self.setup_qa_system()
        workflow_results['steps']['qa_setup'] = qa_setup_result

        # Step 4: Answer questions if provided
        if questions and qa_setup_result['status'] == 'success':
            workflow_results['steps']['qa_results'] = []
            for question in questions:
                qa_result = self.ask_question(question)
                workflow_results['steps']['qa_results'].append(qa_result)

        workflow_results['workflow_status'] = 'completed'
        self.logger.info("Complete NLP workflow finished")

        return workflow_results

    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status"""
        return {
            'documents_processed': len(self.processed_docs),
            'summaries_generated': len(self.summaries),
            'qa_system_ready': self.qa_chain is not None,
            'vector_store_ready': self.vector_manager.vector_store is not None
        }
