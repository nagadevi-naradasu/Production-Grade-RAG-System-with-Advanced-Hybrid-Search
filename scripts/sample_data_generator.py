"""Generate sample corpus and ground truth data for testing."""

import json
from pathlib import Path
import argparse


# Sample technical documents about RAG and NLP
SAMPLE_DOCUMENTS = [
    {
        "filename": "rag_introduction.txt",
        "content": """Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation. 
RAG systems first retrieve relevant documents from a knowledge base, then use those documents as context for generating responses. 
This approach helps language models access up-to-date information and reduces hallucinations. The retrieval component typically 
uses vector similarity search with embeddings, while the generation component uses a large language model like GPT or T5."""
    },
    {
        "filename": "hybrid_search.txt",
        "content": """Hybrid search combines dense and sparse retrieval methods to improve search quality. Dense retrieval uses 
neural embeddings to capture semantic similarity, while sparse retrieval like BM25 excels at exact keyword matching. 
By fusing results from both approaches using techniques like Reciprocal Rank Fusion (RRF), hybrid search achieves better 
performance than either method alone. This is especially important for queries that require both semantic understanding 
and precise term matching."""
    },
    {
        "filename": "vector_databases.txt",
        "content": """Vector databases are specialized systems for storing and querying high-dimensional embeddings. Popular options 
include FAISS, Pinecone, Weaviate, and Milvus. These databases enable efficient similarity search using techniques like 
approximate nearest neighbor (ANN) search. FAISS, developed by Facebook AI Research, is particularly popular for its speed 
and flexibility. It supports various index types including flat indexes for exact search and IVF indexes for approximate search."""
    },
    {
        "filename": "bm25_algorithm.txt",
        "content": """BM25 (Best Matching 25) is a ranking function used in information retrieval. It's based on the probabilistic 
retrieval framework and considers term frequency, inverse document frequency, and document length normalization. BM25 has 
two parameters: k1 controls term frequency saturation, and b controls document length normalization. Despite being developed 
in the 1990s, BM25 remains highly effective for keyword-based search and is widely used in modern search engines."""
    },
    {
        "filename": "cross_encoders.txt",
        "content": """Cross-encoders are neural models that jointly encode a query and document pair to predict relevance. Unlike 
bi-encoders which encode queries and documents separately, cross-encoders can capture fine-grained interactions between 
query and document tokens. This makes them excellent for re-ranking, though they're too slow for initial retrieval over 
large corpora. Cross-encoders trained on datasets like MS MARCO achieve state-of-the-art re-ranking performance."""
    },
    {
        "filename": "evaluation_metrics.txt",
        "content": """Information retrieval systems are evaluated using metrics like Mean Reciprocal Rank (MRR), Normalized 
Discounted Cumulative Gain (nDCG), and Mean Average Precision (MAP). MRR measures how quickly the first relevant result 
appears. nDCG considers both relevance and ranking position, with higher-ranked relevant documents contributing more to 
the score. These metrics require ground truth data with relevance judgments for query-document pairs."""
    },
    {
        "filename": "sentence_transformers.txt",
        "content": """Sentence-BERT (SBERT) and sentence-transformers are frameworks for generating semantic embeddings of sentences 
and paragraphs. These models are fine-tuned using siamese and triplet networks to produce embeddings that capture semantic 
similarity. Popular models include all-MiniLM-L6-v2 for efficiency and all-mpnet-base-v2 for quality. Sentence transformers 
enable efficient semantic search by pre-computing document embeddings and using cosine similarity for retrieval."""
    },
    {
        "filename": "query_expansion.txt",
        "content": """Query expansion is a technique to improve retrieval by adding related terms to the original query. Methods 
include pseudo-relevance feedback, using WordNet synonyms, or leveraging language models to generate query variations. 
Modern approaches use LLMs to rewrite queries or generate hypothetical documents (HyDE). Query expansion helps bridge the 
vocabulary gap between user queries and document content, improving recall especially for short or ambiguous queries."""
    }
]


# Sample ground truth with graded relevance
SAMPLE_GROUND_TRUTH = [
    {
        "query": "What is RAG and how does it work?",
        "relevant_chunks": {
            # Format: "doc_id_chunk_id": relevance_score (1-3)
            # Will be populated after chunking
        }
    },
    {
        "query": "Explain hybrid search and its benefits",
        "relevant_chunks": {}
    },
    {
        "query": "What is BM25 algorithm?",
        "relevant_chunks": {}
    },
    {
        "query": "How do cross-encoders work for re-ranking?",
        "relevant_chunks": {}
    },
    {
        "query": "What metrics are used to evaluate retrieval systems?",
        "relevant_chunks": {}
    },
    {
        "query": "What are sentence transformers?",
        "relevant_chunks": {}
    },
    {
        "query": "Explain query expansion techniques",
        "relevant_chunks": {}
    },
    {
        "query": "What vector databases are available?",
        "relevant_chunks": {}
    }
]


def generate_sample_data(corpus_dir: str, ground_truth_dir: str):
    """
    Generate sample corpus and ground truth data.
    
    Args:
        corpus_dir: Directory to save corpus documents
        ground_truth_dir: Directory to save ground truth file
    """
    # Create directories
    corpus_path = Path(corpus_dir)
    corpus_path.mkdir(parents=True, exist_ok=True)
    
    ground_truth_path = Path(ground_truth_dir)
    ground_truth_path.mkdir(parents=True, exist_ok=True)
    
    # Save corpus documents
    print(f"Generating {len(SAMPLE_DOCUMENTS)} sample documents...")
    for doc in SAMPLE_DOCUMENTS:
        file_path = corpus_path / doc["filename"]
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(doc["content"])
    
    print(f"Corpus saved to {corpus_dir}")
    
    # Create ground truth with manual relevance judgments
    # Note: In a real scenario, these would be carefully annotated
    ground_truth = []
    
    # Query 1: RAG
    ground_truth.append({
        "query": "What is RAG and how does it work?",
        "relevant_chunks": {
            "rag_introduction_0": 3,  # Highly relevant
            "hybrid_search_0": 1,     # Somewhat relevant
            "vector_databases_0": 1
        }
    })
    
    # Query 2: Hybrid search
    ground_truth.append({
        "query": "Explain hybrid search and its benefits",
        "relevant_chunks": {
            "hybrid_search_0": 3,
            "bm25_algorithm_0": 2,
            "vector_databases_0": 1
        }
    })
    
    # Query 3: BM25
    ground_truth.append({
        "query": "What is BM25 algorithm?",
        "relevant_chunks": {
            "bm25_algorithm_0": 3,
            "hybrid_search_0": 2
        }
    })
    
    # Query 4: Cross-encoders
    ground_truth.append({
        "query": "How do cross-encoders work for re-ranking?",
        "relevant_chunks": {
            "cross_encoders_0": 3,
            "sentence_transformers_0": 1
        }
    })
    
    # Query 5: Evaluation metrics
    ground_truth.append({
        "query": "What metrics are used to evaluate retrieval systems?",
        "relevant_chunks": {
            "evaluation_metrics_0": 3
        }
    })
    
    # Query 6: Sentence transformers
    ground_truth.append({
        "query": "What are sentence transformers?",
        "relevant_chunks": {
            "sentence_transformers_0": 3,
            "vector_databases_0": 1
        }
    })
    
    # Query 7: Query expansion
    ground_truth.append({
        "query": "Explain query expansion techniques",
        "relevant_chunks": {
            "query_expansion_0": 3
        }
    })
    
    # Query 8: Vector databases
    ground_truth.append({
        "query": "What vector databases are available?",
        "relevant_chunks": {
            "vector_databases_0": 3,
            "sentence_transformers_0": 1
        }
    })
    
    # Save ground truth
    gt_file = ground_truth_path / "ground_truth.json"
    with open(gt_file, 'w', encoding='utf-8') as f:
        json.dump(ground_truth, f, indent=2)
    
    print(f"Ground truth saved to {gt_file}")
    print(f"\nGenerated {len(ground_truth)} test queries")
    
    print("\n" + "="*60)
    print("Sample data generation complete!")
    print("="*60)
    print(f"Corpus: {corpus_dir}")
    print(f"Ground truth: {gt_file}")
    print("\nNext steps:")
    print("1. Run: python scripts/build_indexes.py")
    print("2. Run: python scripts/run_evaluation.py")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate sample data for RAG system")
    parser.add_argument(
        "--corpus-dir",
        type=str,
        default="data/corpus",
        help="Directory to save corpus documents"
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=str,
        default="data/ground_truth",
        help="Directory to save ground truth file"
    )
    
    args = parser.parse_args()
    
    generate_sample_data(args.corpus_dir, args.ground_truth_dir)


if __name__ == "__main__":
    main()
