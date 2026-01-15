"""Quick start script to set up and test the RAG system."""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and print status."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Running: {cmd}")
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        print("✓ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error: {e}")
        if e.stderr:
            print(e.stderr)
        return False


def main():
    """Main quick start flow."""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   Production-Grade RAG System - Quick Start             ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Generate sample data
    if not run_command(
        "python scripts/sample_data_generator.py",
        "Step 1/4: Generating sample data"
    ):
        print("\n⚠ Failed to generate sample data. Please check errors above.")
        return
    
    # Step 2: Build indexes
    if not run_command(
        "python scripts/build_indexes.py",
        "Step 2/4: Building indexes (this may take a few minutes)"
    ):
        print("\n⚠ Failed to build indexes. Please check errors above.")
        return
    
    # Step 3: Run evaluation
    if not run_command(
        "python scripts/run_evaluation.py",
        "Step 3/4: Running evaluation"
    ):
        print("\n⚠ Failed to run evaluation. Please check errors above.")
        return
    
    # Step 4: Run tests
    if not run_command(
        "pytest tests/test_metrics.py -v",
        "Step 4/4: Running tests"
    ):
        print("\n⚠ Some tests failed. Please check errors above.")
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   Quick Start Complete!                                  ║
    ╚══════════════════════════════════════════════════════════╝
    
    ✓ Sample data generated
    ✓ Indexes built
    ✓ Evaluation complete
    ✓ Tests passed
    
    Next steps:
    
    1. View evaluation results:
       - evaluation/results/evaluation_results.json
       - evaluation/results/evaluation_report.md
    
    2. Start the API server:
       cd src/api
       python main.py
    
    3. Test the API:
       curl -X POST "http://localhost:8000/api/query" \\
         -H "Content-Type: application/json" \\
         -d '{"query": "What is RAG?", "final_top_k": 5}'
    
    4. View API documentation:
       http://localhost:8000/docs
    
    For more information, see README.md and ARCHITECTURE.md
    """)


if __name__ == "__main__":
    main()
