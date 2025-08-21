"""
Streamlit Web Interface for LangChain NLP Workflow
"""

import streamlit as st
import sys
from pathlib import Path
import tempfile
import os
import json

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from workflows import NLPWorkflowOrchestrator

# Page config
st.set_page_config(
    page_title="LangChain NLP Workflow",
    page_icon="🔗",
    layout="wide"
)

def main():
    st.title("🔗 LangChain NLP Workflow")
    st.markdown("**Document Processing → Summarization → Question Answering**")

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key input
        api_key = st.text_input("OpenAI API Key", type="password", 
                               help="Enter your OpenAI API key")

        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        # Workflow options
        st.subheader("Workflow Options")
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000)
        chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200)
        top_k = st.slider("Top K Results", 1, 10, 5)

    # Main interface
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📄 Document Upload")

        # File upload
        uploaded_files = st.file_uploader(
            "Upload Documents", 
            accept_multiple_files=True,
            type=['txt', 'pdf', 'docx'],
            help="Upload one or more documents for processing"
        )

        # Sample questions
        st.subheader("❓ Questions")
        default_questions = [
            "What are the main topics discussed in the documents?",
            "Can you provide a summary of the key findings?",
            "What are the most important points to remember?"
        ]

        questions = []
        for i in range(3):
            question = st.text_input(
                f"Question {i+1}", 
                value=default_questions[i] if i < len(default_questions) else "",
                key=f"question_{i}"
            )
            if question.strip():
                questions.append(question.strip())

        # Add custom question
        custom_question = st.text_input("Additional Question")
        if custom_question.strip():
            questions.append(custom_question.strip())

    with col2:
        st.header("🚀 Results")

        if uploaded_files and api_key:
            if st.button("🔄 Process Documents", type="primary"):
                process_documents(uploaded_files, questions, chunk_size, chunk_overlap, top_k)
        else:
            if not api_key:
                st.warning("⚠️ Please enter your OpenAI API key in the sidebar")
            if not uploaded_files:
                st.info("ℹ️ Please upload documents to process")

def process_documents(uploaded_files, questions, chunk_size, chunk_overlap, top_k):
    """Process uploaded documents through the workflow"""

    # Create progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        # Save uploaded files to temp directory
        status_text.text("📁 Saving uploaded files...")
        progress_bar.progress(20)

        temp_dir = tempfile.mkdtemp()
        file_paths = []

        for uploaded_file in uploaded_files:
            file_path = Path(temp_dir) / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(str(file_path))

        # Initialize workflow with custom settings
        status_text.text("⚙️ Initializing workflow...")
        progress_bar.progress(40)

        # Update config temporarily
        temp_config = {
            'workflows': {
                'document_processing': {
                    'chunk_size': chunk_size,
                    'chunk_overlap': chunk_overlap
                },
                'question_answering': {
                    'top_k': top_k
                }
            }
        }

        workflow = NLPWorkflowOrchestrator()
        workflow.doc_processor.chunk_size = chunk_size
        workflow.doc_processor.chunk_overlap = chunk_overlap

        # Process documents
        status_text.text("📄 Processing documents...")
        progress_bar.progress(60)

        results = workflow.run_complete_workflow(temp_dir, questions)

        progress_bar.progress(100)
        status_text.text("✅ Processing complete!")

        # Display results
        display_results(results)

    except Exception as e:
        st.error(f"❌ Error processing documents: {str(e)}")
        st.exception(e)

def display_results(results):
    """Display workflow results"""

    # Ingestion results
    if 'ingestion' in results['steps']:
        ingest = results['steps']['ingestion']
        if ingest['status'] == 'success':
            st.success(f"📄 {ingest['message']}")

            # Show processing stats
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents Processed", ingest.get('documents_processed', 0))
            with col2:
                st.metric("Total Chunks", ingest.get('total_chunks', 0))
        else:
            st.error(f"❌ Ingestion failed: {ingest['message']}")
            return

    # Summarization results
    if 'summarization' in results['steps']:
        summary = results['steps']['summarization']
        if summary['status'] == 'success':
            st.subheader("📋 Document Summary")
            st.write(summary['summary'])

            with st.expander("📊 Summary Details"):
                st.json({
                    'method': summary['method'],
                    'documents_summarized': summary['documents_summarized']
                })
        else:
            st.warning(f"⚠️ Summarization: {summary['message']}")

    # Q&A results
    if 'qa_results' in results['steps']:
        st.subheader("❓ Question & Answers")

        for i, qa in enumerate(results['steps']['qa_results']):
            if qa['status'] == 'success':
                with st.container():
                    st.markdown(f"**Q{i+1}: {qa['question']}**")
                    st.markdown(f"💡 **Answer:** {qa['answer']}")

                    # Show sources
                    if qa.get('source_documents'):
                        with st.expander(f"📚 View {len(qa['source_documents'])} Source Documents"):
                            for j, doc in enumerate(qa['source_documents']):
                                st.markdown(f"**Source {j+1}:**")
                                st.text(doc['content'])
                                st.caption(f"Metadata: {doc['metadata']}")

                    st.divider()
            else:
                st.error(f"❌ {qa['question']}: {qa['message']}")

    # Download results
    st.subheader("💾 Export Results")

    # JSON download
    json_str = json.dumps(results, indent=2)
    st.download_button(
        label="📄 Download Full Results (JSON)",
        data=json_str,
        file_name="nlp_workflow_results.json",
        mime="application/json"
    )

    # Summary download
    if 'summarization' in results['steps'] and results['steps']['summarization']['status'] == 'success':
        summary_text = results['steps']['summarization']['summary']
        st.download_button(
            label="📋 Download Summary (TXT)",
            data=summary_text,
            file_name="document_summary.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()
