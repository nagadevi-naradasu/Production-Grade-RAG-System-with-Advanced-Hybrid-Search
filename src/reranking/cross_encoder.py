"""Cross-encoder re-ranker for improving retrieval precision."""

from typing import List, Tuple, Optional
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from src.ingestion.chunker import Chunk


class CrossEncoderReranker:
    """Cross-encoder based re-ranker."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu"):
        """
        Initialize cross-encoder re-ranker.
        
        Args:
            model_name: Name of cross-encoder model
            device: Device to use ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.device = device
        
        print(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name, device=device)
    
    def rerank(self, 
               query: str,
               candidates: List[Tuple[Chunk, float]],
               top_n: Optional[int] = None,
               batch_size: int = 32) -> List[Tuple[Chunk, float]]:
        """
        Re-rank candidate chunks using cross-encoder.
        
        Args:
            query: Query text
            candidates: List of (Chunk, score) tuples from retrieval
            top_n: Number of top results to return (None = all)
            batch_size: Batch size for scoring
            
        Returns:
            Re-ranked list of (Chunk, cross_encoder_score) tuples
        """
        if not candidates:
            return []
        
        # Prepare query-document pairs
        chunks = [chunk for chunk, _ in candidates]
        pairs = [(query, chunk.content) for chunk in chunks]
        
        # Score all pairs in batches
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i + batch_size]
            batch_scores = self.model.predict(batch_pairs, show_progress_bar=False)
            scores.extend(batch_scores)
        
        # Combine chunks with new scores
        reranked = list(zip(chunks, scores))
        
        # Sort by cross-encoder score (descending)
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-n if specified
        if top_n is not None:
            reranked = reranked[:top_n]
        
        return reranked


if __name__ == "__main__":
    print("CrossEncoderReranker module loaded successfully!")
