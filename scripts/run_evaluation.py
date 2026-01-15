"""Run evaluation on RAG system."""

import sys
from pathlib import Path
import argparse
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.indexing.dense_indexer import DenseIndexer
from src.indexing.sparse_indexer import SparseIndexer
from src.reranking.cross_encoder import CrossEncoderReranker
from src.query_transformation.llm_transformer import LLMQueryTransformer
from evaluation.evaluator import Evaluator
from evaluation.generate_report import generate_report
from config.config_loader import get_config


def load_pipeline(enable_reranking: bool = True, 
                  enable_query_transformation: bool = False):
    """
    Load RAG pipeline with specified configuration.
    
    Args:
        enable_reranking: Whether to enable re-ranking
        enable_query_transformation: Whether to enable query transformation
        
    Returns:
        RAGPipeline instance
    """
    config = get_config()
    cfg = config.get_all()
    
    # Load indexes
    print("Loading indexes...")
    
    dense_indexer = DenseIndexer(
        model_name=cfg["models"]["embedding_model"],
        device=cfg["models"]["device"],
        normalize_embeddings=cfg["indexing"]["normalize_embeddings"]
    )
    dense_indexer.load(
        cfg["paths"]["dense_index_file"],
        cfg["paths"]["metadata_file"]
    )
    
    sparse_indexer = SparseIndexer()
    sparse_metadata_path = str(Path(cfg["paths"]["sparse_index_file"]).parent / "sparse_metadata.json")
    sparse_indexer.load(
        cfg["paths"]["sparse_index_file"],
        sparse_metadata_path
    )
    
    # Create retrievers
    dense_retriever = DenseRetriever(dense_indexer)
    sparse_retriever = SparseRetriever(sparse_indexer)
    
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        rrf_k=cfg["retrieval"]["rrf_constant"]
    )
    
    # Load optional components
    reranker = None
    if enable_reranking:
        print("Loading re-ranker...")
        reranker = CrossEncoderReranker(
            model_name=cfg["models"]["cross_encoder_model"],
            device=cfg["models"]["device"]
        )
    
    query_transformer = None
    if enable_query_transformation:
        print("Loading query transformer...")
        query_transformer = LLMQueryTransformer(
            model_name=cfg["models"]["query_transformer_model"],
            device=cfg["models"]["device"],
            strategy=cfg["query_transformation"]["strategy"]
        )
    
    # Create pipeline
    pipeline = RAGPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        query_transformer=query_transformer,
        enable_reranking=enable_reranking,
        enable_query_transformation=enable_query_transformation
    )
    
    return pipeline


def run_evaluation(ground_truth_path: str, 
                   output_dir: str,
                   compare_configs: bool = True):
    """
    Run evaluation and generate report.
    
    Args:
        ground_truth_path: Path to ground truth file
        output_dir: Directory to save results
        compare_configs: Whether to compare multiple configurations
    """
    print("="*60)
    print("RAG System Evaluation")
    print("="*60)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    if compare_configs:
        # Load pipeline (without optional features for fair comparison)
        print("\nLoading pipeline...")
        pipeline = load_pipeline(enable_reranking=False, enable_query_transformation=False)
        
        # Create evaluator
        evaluator = Evaluator(pipeline)
        
        # Compare configurations
        results = evaluator.compare_configurations(
            ground_truth_path=ground_truth_path,
            k_values=[5, 10]
        )
        
        # Test with re-ranking
        print("\n" + "="*60)
        print("Configuration: Hybrid + Re-ranking")
        print("="*60)
        
        pipeline_with_rerank = load_pipeline(enable_reranking=True, enable_query_transformation=False)
        evaluator_rerank = Evaluator(pipeline_with_rerank)
        
        ground_truth = evaluator.load_ground_truth(ground_truth_path)
        rerank_metrics = evaluator_rerank.evaluate(ground_truth, mode="hybrid", k_values=[5, 10])
        
        results["Hybrid + Re-ranking"] = rerank_metrics
        
        print(f"\nResults for Hybrid + Re-ranking:")
        for metric_name, value in rerank_metrics.items():
            print(f"  {metric_name}: {value:.4f}")
        
    else:
        # Single configuration evaluation
        pipeline = load_pipeline(enable_reranking=True, enable_query_transformation=False)
        evaluator = Evaluator(pipeline)
        
        ground_truth = evaluator.load_ground_truth(ground_truth_path)
        metrics = evaluator.evaluate(ground_truth, mode="hybrid", k_values=[5, 10])
        
        results = {"Hybrid + Re-ranking": metrics}
    
    # Save results
    results_path = Path(output_dir) / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    # Generate report
    report_path = Path(output_dir) / "evaluation_report.md"
    generate_report(results, str(report_path))
    
    print("\n" + "="*60)
    print("Evaluation complete!")
    print("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run RAG system evaluation")
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Path to ground truth file (default: from config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation/results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip configuration comparison"
    )
    
    args = parser.parse_args()
    
    # Get ground truth path
    if args.ground_truth:
        ground_truth_path = args.ground_truth
    else:
        config = get_config()
        ground_truth_dir = config.get("paths.ground_truth_dir")
        ground_truth_path = str(Path(ground_truth_dir) / "ground_truth.json")
    
    # Run evaluation
    run_evaluation(
        ground_truth_path=ground_truth_path,
        output_dir=args.output,
        compare_configs=not args.no_compare
    )


if __name__ == "__main__":
    main()
