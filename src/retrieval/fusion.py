"""Reciprocal Rank Fusion (RRF) for combining retrieval results."""

from typing import List, Tuple, Dict
from collections import defaultdict
from src.ingestion.chunker import Chunk


class ReciprocalRankFusion:
    """Reciprocal Rank Fusion for score fusion."""
    
    def __init__(self, k: int = 60):
        """
        Initialize RRF.
        
        Args:
            k: RRF constant (default: 60 as per literature)
        """
        self.k = k
    
    def fuse(self, *result_lists: List[Tuple[Chunk, float]]) -> List[Tuple[Chunk, float]]:
        """
        Fuse multiple ranked lists using RRF.
        
        Formula: RRF_score(d) = Σ 1/(k + rank_i(d))
        
        Args:
            *result_lists: Variable number of result lists, each containing (Chunk, score) tuples
            
        Returns:
            Fused list of (Chunk, RRF_score) tuples sorted by RRF score
        """
        # Dictionary to accumulate RRF scores
        rrf_scores: Dict[str, float] = defaultdict(float)
        chunk_map: Dict[str, Chunk] = {}
        
        # Process each result list
        for result_list in result_lists:
            for rank, (chunk, _) in enumerate(result_list, start=1):
                # Calculate RRF contribution: 1/(k + rank)
                rrf_contribution = 1.0 / (self.k + rank)
                
                # Accumulate score
                rrf_scores[chunk.global_id] += rrf_contribution
                
                # Store chunk reference
                if chunk.global_id not in chunk_map:
                    chunk_map[chunk.global_id] = chunk
        
        # Sort by RRF score (descending)
        sorted_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Convert to list of (Chunk, score) tuples
        fused_results = [
            (chunk_map[global_id], score)
            for global_id, score in sorted_results
        ]
        
        return fused_results


def reciprocal_rank_fusion(result_lists: List[List[Tuple[Chunk, float]]], k: int = 60) -> List[Tuple[Chunk, float]]:
    """
    Convenience function for RRF fusion.
    
    Args:
        result_lists: List of result lists
        k: RRF constant
        
    Returns:
        Fused results
    """
    rrf = ReciprocalRankFusion(k=k)
    return rrf.fuse(*result_lists)


if __name__ == "__main__":
    # Test RRF
    print("Testing Reciprocal Rank Fusion...")
    
    from src.ingestion.chunker import Chunk
    
    # Create dummy chunks
    chunk1 = Chunk("Content 1", "doc1", 0)
    chunk2 = Chunk("Content 2", "doc1", 1)
    chunk3 = Chunk("Content 3", "doc2", 0)
    
    # Create dummy result lists
    list1 = [(chunk1, 0.9), (chunk2, 0.7), (chunk3, 0.5)]
    list2 = [(chunk3, 0.95), (chunk1, 0.8), (chunk2, 0.6)]
    
    # Fuse
    rrf = ReciprocalRankFusion(k=60)
    fused = rrf.fuse(list1, list2)
    
    print("\nFused results:")
    for chunk, score in fused:
        print(f"  {chunk.global_id}: {score:.4f}")
