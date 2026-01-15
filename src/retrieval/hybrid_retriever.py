"""Hybrid retriever combining dense and sparse retrieval with RRF fusion."""

from typing import List, Tuple, Optional
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.fusion import ReciprocalRankFusion
from src.ingestion.chunker import Chunk


class HybridRetriever:
    """Hybrid retriever combining dense and sparse search."""
    
    def __init__(self, 
                 dense_retriever: DenseRetriever,
                 sparse_retriever: SparseRetriever,
                 rrf_k: int = 60):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_retriever: DenseRetriever instance
            sparse_retriever: SparseRetriever instance
            rrf_k: RRF constant for fusion
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf = ReciprocalRankFusion(k=rrf_k)
    
    def retrieve(self, 
                 query: str,
                 dense_top_k: int = 20,
                 sparse_top_k: int = 20,
                 final_top_k: Optional[int] = None) -> List[Tuple[Chunk, float]]:
        """
        Retrieve using hybrid search with RRF fusion.
        
        Args:
            query: Query text
            dense_top_k: Number of results from dense retrieval
            sparse_top_k: Number of results from sparse retrieval
            final_top_k: Number of final results to return (None = all)
            
        Returns:
            Fused list of (Chunk, RRF_score) tuples
        """
        # Retrieve from both retrievers
        dense_results = self.dense_retriever.retrieve(query, top_k=dense_top_k)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=sparse_top_k)
        
        # Fuse results using RRF
        fused_results = self.rrf.fuse(dense_results, sparse_results)
        
        # Return top-k if specified
        if final_top_k is not None:
            fused_results = fused_results[:final_top_k]
        
        return fused_results
    
    def retrieve_dense_only(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """Retrieve using only dense retrieval."""
        return self.dense_retriever.retrieve(query, top_k=top_k)
    
    def retrieve_sparse_only(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """Retrieve using only sparse retrieval."""
        return self.sparse_retriever.retrieve(query, top_k=top_k)


if __name__ == "__main__":
    print("HybridRetriever module loaded successfully!")
