"""Dense retriever using semantic search."""

from typing import List, Tuple
from src.indexing.dense_indexer import DenseIndexer
from src.ingestion.chunker import Chunk


class DenseRetriever:
    """Dense retriever for semantic search."""
    
    def __init__(self, indexer: DenseIndexer):
        """
        Initialize dense retriever.
        
        Args:
            indexer: DenseIndexer instance
        """
        self.indexer = indexer
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """
        Retrieve relevant chunks using dense retrieval.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of (Chunk, score) tuples sorted by relevance
        """
        results = self.indexer.search(query, top_k)
        return results


if __name__ == "__main__":
    print("DenseRetriever module loaded successfully!")
