"""Evaluation orchestrator for comparing pipeline configurations."""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import time

from evaluation.metrics import (
    mean_reciprocal_rank,
    mean_ndcg_at_k,
    precision_at_k,
    recall_at_k
)


class Evaluator:
    """Evaluator for RAG pipeline performance."""
    
    def __init__(self, pipeline):
        """
        Initialize evaluator.
        
        Args:
            pipeline: RAGPipeline instance
        """
        self.pipeline = pipeline
    
    def load_ground_truth(self, ground_truth_path: str) -> List[Dict[str, Any]]:
        """
        Load ground truth dataset.
        
        Expected format:
        [
            {
                "query": "What is RAG?",
                "relevant_chunks": {
                    "doc1_0": 3,  # graded relevance (3 = highly relevant)
                    "doc1_1": 2,
                    "doc2_0": 1
                }
            },
            ...
        ]
        
        Args:
            ground_truth_path: Path to ground truth JSON file
            
        Returns:
            List of ground truth entries
        """
        with open(ground_truth_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
    
    def evaluate(self,
                 ground_truth: List[Dict[str, Any]],
                 mode: str = "hybrid",
                 k_values: List[int] = [5, 10],
                 binary_relevance: bool = False) -> Dict[str, Any]:
        """
        Evaluate pipeline on ground truth dataset.
        
        Args:
            ground_truth: List of ground truth entries
            mode: Retrieval mode ('hybrid', 'dense', 'sparse')
            k_values: List of k values for nDCG@k
            binary_relevance: Whether to use binary relevance for nDCG
            
        Returns:
            Dictionary with evaluation results
        """
        print(f"\nEvaluating {mode} retrieval on {len(ground_truth)} queries...")
        
        all_results = []
        all_relevant = []
        all_relevant_dicts = []
        
        # Run retrieval for each query
        for entry in tqdm(ground_truth, desc=f"Evaluating {mode}"):
            query = entry["query"]
            relevant_chunks = entry["relevant_chunks"]
            
            # Retrieve
            results = self.pipeline.retrieve_only(query, mode=mode, top_k=max(k_values))
            
            # Extract chunk IDs
            result_ids = [chunk.global_id for chunk, _ in results]
            
            all_results.append(result_ids)
            all_relevant.append(set(relevant_chunks.keys()))
            all_relevant_dicts.append(relevant_chunks)
        
        # Calculate metrics
        metrics = {}
        
        # MRR
        mrr = mean_reciprocal_rank(all_results, all_relevant)
        metrics["mrr"] = mrr
        
        # nDCG@k for each k
        for k in k_values:
            ndcg = mean_ndcg_at_k(all_results, all_relevant_dicts, k, binary=binary_relevance)
            metrics[f"ndcg@{k}"] = ndcg
        
        # Additional metrics
        for k in k_values:
            precisions = []
            recalls = []
            for result, relevant in zip(all_results, all_relevant):
                precisions.append(precision_at_k(result, relevant, k))
                recalls.append(recall_at_k(result, relevant, k))
            
            metrics[f"precision@{k}"] = sum(precisions) / len(precisions)
            metrics[f"recall@{k}"] = sum(recalls) / len(recalls)
        
        return metrics
    
    def compare_configurations(self,
                               ground_truth_path: str,
                               configurations: Optional[List[Dict[str, Any]]] = None,
                               k_values: List[int] = [5, 10]) -> Dict[str, Dict[str, float]]:
        """
        Compare different pipeline configurations.
        
        Args:
            ground_truth_path: Path to ground truth file
            configurations: List of configuration dicts (if None, use defaults)
            k_values: List of k values for evaluation
            
        Returns:
            Dictionary mapping configuration names to metrics
        """
        # Load ground truth
        ground_truth = self.load_ground_truth(ground_truth_path)
        
        # Default configurations
        if configurations is None:
            configurations = [
                {"name": "Dense Only", "mode": "dense"},
                {"name": "Sparse Only", "mode": "sparse"},
                {"name": "Hybrid (RRF)", "mode": "hybrid"},
            ]
        
        results = {}
        
        for config in configurations:
            name = config["name"]
            mode = config.get("mode", "hybrid")
            
            print(f"\n{'='*60}")
            print(f"Configuration: {name}")
            print(f"{'='*60}")
            
            metrics = self.evaluate(
                ground_truth=ground_truth,
                mode=mode,
                k_values=k_values
            )
            
            results[name] = metrics
            
            # Print results
            print(f"\nResults for {name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")
        
        return results
    
    def save_results(self, results: Dict[str, Dict[str, float]], output_path: str):
        """
        Save evaluation results to JSON file.
        
        Args:
            results: Evaluation results
            output_path: Path to save results
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    print("Evaluator module loaded successfully!")
