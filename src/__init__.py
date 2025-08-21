"""
LangChain NLP Workflow Package
"""

__version__ = "1.0.0"
__author__ = "AI Intern Candidate"
__email__ = "candidate@example.com"

from .workflows import NLPWorkflowOrchestrator
from .utils import ConfigManager, DocumentProcessor, VectorStoreManager

__all__ = [
    'NLPWorkflowOrchestrator',
    'ConfigManager', 
    'DocumentProcessor', 
    'VectorStoreManager'
]
