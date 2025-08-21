#!/usr/bin/env python3
"""
Main application entry point for LangChain NLP Workflow
Provides both CLI and programmatic interfaces
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from workflows import NLPWorkflowOrchestrator

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(description='LangChain NLP Workflow')
    parser.add_argument('--source', '-s', required=True, 
                       help='Source document or directory path')
    parser.add_argument('--questions', '-q', nargs='*', 
                       help='Questions to ask about the documents')
    parser.add_argument('--config', '-c', default='config/config.yaml',
                       help='Configuration file path')
    parser.add_argument('--output', '-o', 
                       help='Output file for results (JSON format)')
    parser.add_argument('--summarize-only', action='store_true',
                       help='Only run summarization, skip Q&A')

    args = parser.parse_args()

    # Initialize workflow
    workflow = NLPWorkflowOrchestrator(args.config)

    print("🚀 Starting LangChain NLP Workflow...")
    print("="*50)

    if args.summarize_only:
        # Run ingestion and summarization only
        print("📄 Ingesting documents...")
        ingest_result = workflow.ingest_documents(args.source)
        print(f"✅ {ingest_result['message']}")

        if ingest_result['status'] == 'success':
            print("📋 Generating summary...")
            summary_result = workflow.summarize_documents()

            if summary_result['status'] == 'success':
                print("✅ Summary generated successfully!")
                print("\n📋 SUMMARY:")
                print("-" * 40)
                print(summary_result['summary'])
            else:
                print(f"❌ Summarization failed: {summary_result['message']}")
    else:
        # Run complete workflow
        questions = args.questions or [
            "What are the main topics discussed in the documents?",
            "Can you provide a brief overview of the content?"
        ]

        results = workflow.run_complete_workflow(args.source, questions)

        # Display results
        print("\n📊 WORKFLOW RESULTS:")
        print("="*50)

        # Ingestion results
        if 'ingestion' in results['steps']:
            ingest = results['steps']['ingestion']
            print(f"📄 Ingestion: {ingest['message']}")

        # Summarization results
        if 'summarization' in results['steps']:
            summary = results['steps']['summarization']
            if summary['status'] == 'success':
                print("\n📋 SUMMARY:")
                print("-" * 40)
                print(summary['summary'])
            else:
                print(f"❌ Summarization: {summary['message']}")

        # Q&A results
        if 'qa_results' in results['steps']:
            print("\n❓ QUESTION & ANSWERS:")
            print("-" * 40)
            for qa in results['steps']['qa_results']:
                if qa['status'] == 'success':
                    print(f"\n❓ Q: {qa['question']}")
                    print(f"💡 A: {qa['answer']}")
                    print(f"📚 Sources: {len(qa['source_documents'])} documents")
                else:
                    print(f"❌ Q: {qa['question']} - {qa['message']}")

    print("\n🎉 Workflow completed!")

    # Save results if output file specified
    if args.output:
        with open(args.output, 'w') as f:
            if args.summarize_only:
                json.dump({'summarization': summary_result}, f, indent=2)
            else:
                json.dump(results, f, indent=2)
        print(f"💾 Results saved to {args.output}")

def demo_workflow():
    """Demo function showing programmatic usage"""
    print("🔬 Running Demo Workflow...")

    # Initialize workflow
    workflow = NLPWorkflowOrchestrator()

    # Check if sample documents exist
    sample_dir = Path("data/sample_docs")
    if not sample_dir.exists() or not any(sample_dir.iterdir()):
        print("❌ No sample documents found. Please add documents to data/sample_docs/")
        return

    # Run complete workflow
    demo_questions = [
        "What are the main topics discussed?",
        "Can you summarize the key points?",
        "What are the most important findings?"
    ]

    results = workflow.run_complete_workflow(str(sample_dir), demo_questions)

    print("\n📊 Demo Results:")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # If no arguments provided, show help
        print("LangChain NLP Workflow")
        print("=====================")
        print("Usage: python main.py -s <source_path> [options]")
        print("\nFor demo: python main.py --demo")
        print("For help: python main.py --help")
    elif "--demo" in sys.argv:
        demo_workflow()
    else:
        main()
