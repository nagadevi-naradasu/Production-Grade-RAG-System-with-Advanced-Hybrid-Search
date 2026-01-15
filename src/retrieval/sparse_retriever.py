"""Sparse retriever using BM25 keyword search."""

from typing import List, Tuple
from src.indexing.sparse_indexer import SparseIndexer
from src.ingestion.chunker import Chunk


class SparseRetriever:
    """Sparse retriever for keyword-based search."""
    
    def __init__(self, indexer: SparseIndexer):
        """
        Initialize sparse retriever.
        
        Args:
            indexer: SparseIndexer instance
        """
        self.indexer = indexer
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """
        Retrieve relevant chunks using BM25.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of (Chunk, score) tuples sorted by relevance
        """
        results = self.indexer.search(query, top_k)
        return results


if __name__ == "__main__":
    print("SparseRetriever module loaded successfully!")
