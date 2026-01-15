"""Sparse indexer using BM25 for keyword-based search."""

import pickle
import json
from pathlib import Path
from typing import List, Tuple, Optional
from rank_bm25 import BM25Okapi
import re

from src.ingestion.chunker import Chunk


class SparseIndexer:
    """BM25-based sparse indexer for keyword search."""
    
    def __init__(self):
        """Initialize sparse indexer."""
        self.index: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.tokenized_corpus = []
    
    def build_index(self, chunks: List[Chunk]):
        """
        Build BM25 index from chunks.
        
        Args:
            chunks: List of Chunk objects
        """
        print(f"Building sparse index for {len(chunks)} chunks...")
        
        self.chunks = chunks
        
        # Tokenize all chunks
        self.tokenized_corpus = [self._tokenize(chunk.content) for chunk in chunks]
        
        # Build BM25 index
        self.index = BM25Okapi(self.tokenized_corpus)
        
        print(f"Sparse index built with {len(self.chunks)} documents")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """
        Search for relevant chunks using BM25.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of (Chunk, score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.index.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = scores.argsort()[-top_k:][::-1]
        
        # Return results
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            score = float(scores[idx])
            results.append((chunk, score))
        
        return results
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and split on whitespace
        tokens = re.findall(r'\b\w+\b', text)
        
        return tokens
    
    def save(self, index_path: str, metadata_path: str):
        """
        Save index and metadata to disk.
        
        Args:
            index_path: Path to save BM25 index (pickle)
            metadata_path: Path to save metadata (chunks)
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Create directories
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save BM25 index
        index_data = {
            "index": self.index,
            "tokenized_corpus": self.tokenized_corpus
        }
        
        with open(index_path, 'wb') as f:
            pickle.dump(index_data, f)
        
        # Save metadata
        metadata = {
            "num_chunks": len(self.chunks),
            "chunks": [chunk.to_dict() for chunk in self.chunks]
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"Sparse index saved to {index_path}")
        print(f"Metadata saved to {metadata_path}")
    
    def load(self, index_path: str, metadata_path: str):
        """
        Load index and metadata from disk.
        
        Args:
            index_path: Path to BM25 index
            metadata_path: Path to metadata file
        """
        # Load BM25 index
        with open(index_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.index = index_data["index"]
        self.tokenized_corpus = index_data["tokenized_corpus"]
        
        # Load metadata
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Reconstruct chunks
        from src.ingestion.chunker import Chunk
        self.chunks = [
            Chunk(
                content=chunk_data["content"],
                doc_id=chunk_data["doc_id"],
                chunk_id=chunk_data["chunk_id"],
                metadata=chunk_data.get("metadata", {})
            )
            for chunk_data in metadata["chunks"]
        ]
        
        print(f"Sparse index loaded from {index_path}")
        print(f"Loaded {len(self.chunks)} chunks")


if __name__ == "__main__":
    # Test sparse indexer
    print("Testing SparseIndexer...")
    indexer = SparseIndexer()
    print("Sparse indexer initialized successfully!")
