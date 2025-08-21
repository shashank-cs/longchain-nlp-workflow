"""
Unit tests for NLP Workflow components
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import ConfigManager, DocumentProcessor, VectorStoreManager

class TestDocumentProcessor(unittest.TestCase):
    """Test document processing functionality"""

    def setUp(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create test documents
        self.test_txt = self.temp_path / "test.txt"
        self.test_txt.write_text("This is a test document for processing.")

        self.processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)

    def tearDown(self):
        """Cleanup test environment"""
        shutil.rmtree(self.temp_dir)

    def test_load_txt_document(self):
        """Test loading text documents"""
        content = self.processor.load_document(str(self.test_txt))
        self.assertEqual(content, "This is a test document for processing.")

    def test_process_document(self):
        """Test document processing and chunking"""
        documents = self.processor.process_document(str(self.test_txt))

        self.assertIsInstance(documents, list)
        self.assertGreater(len(documents), 0)

        # Check document structure
        doc = documents[0]
        self.assertTrue(hasattr(doc, 'page_content'))
        self.assertTrue(hasattr(doc, 'metadata'))

        # Check metadata
        self.assertIn('source', doc.metadata)
        self.assertIn('chunk_index', doc.metadata)

    def test_process_directory(self):
        """Test processing entire directory"""
        # Create additional test file
        test_txt2 = self.temp_path / "test2.txt"
        test_txt2.write_text("This is another test document.")

        documents = self.processor.process_directory(str(self.temp_path))

        self.assertIsInstance(documents, list)
        self.assertGreaterEqual(len(documents), 2)  # At least 2 documents processed

class TestConfigManager(unittest.TestCase):
    """Test configuration management"""

    def setUp(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = Path(self.temp_dir) / "test_config.yaml"

        # Create test config
        test_config = """models:
  default_llm: "test-model"
  temperature: 0.5

workflows:
  document_processing:
    chunk_size: 1000
    chunk_overlap: 200
"""
        self.config_path.write_text(test_config)
        self.config = ConfigManager(str(self.config_path))

    def tearDown(self):
        """Cleanup test environment"""
        shutil.rmtree(self.temp_dir)

    def test_load_config(self):
        """Test configuration loading"""
        # Test simple key
        model = self.config.get('models.default_llm')
        self.assertEqual(model, "test-model")

        # Test nested key
        chunk_size = self.config.get('workflows.document_processing.chunk_size')
        self.assertEqual(chunk_size, 1000)

        # Test default value
        missing = self.config.get('missing.key', 'default')
        self.assertEqual(missing, 'default')

if __name__ == '__main__':
    unittest.main()
