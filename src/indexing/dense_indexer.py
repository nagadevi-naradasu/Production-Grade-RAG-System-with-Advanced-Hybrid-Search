"""Dense indexer using FAISS for vector similarity search."""

import numpy as np
import faiss
import json
from pathlib import Path
from typing import List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.ingestion.chunker import Chunk


class DenseIndexer:
    """FAISS-based dense vector indexer."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 device: str = "cpu", normalize_embeddings: bool = True):
        """
        Initialize dense indexer.
        
        Args:
            model_name: Name of sentence-transformers model
            device: Device to use ('cpu' or 'cuda')
            normalize_embeddings: Whether to normalize embeddings
        """
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []
        self.chunk_map = {}  # Maps index position to chunk
    
    def build_index(self, chunks: List[Chunk], batch_size: int = 32):
        """
        Build FAISS index from chunks.
        
        Args:
            chunks: List of Chunk objects
            batch_size: Batch size for encoding
        """
        print(f"Building dense index for {len(chunks)} chunks...")
        
        self.chunks = chunks
        
        # Extract texts
        texts = [chunk.content for chunk in chunks]
        
        # Generate embeddings in batches
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding chunks"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        embeddings = np.vstack(embeddings).astype('float32')
        
        # Create FAISS index
        # Using IndexFlatIP for inner product (cosine similarity with normalized vectors)
        if self.normalize_embeddings:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        # Add vectors to index
        self.index.add(embeddings)
        
        # Create chunk mapping
        for i, chunk in enumerate(chunks):
            self.chunk_map[i] = chunk
        
        print(f"Dense index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """
        Search for similar chunks.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of (Chunk, score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True
        ).astype('float32')
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # FAISS returns -1 for empty results
                chunk = self.chunk_map[idx]
                results.append((chunk, float(score)))
        
        return results
    
    def save(self, index_path: str, metadata_path: str):
        """
        Save index and metadata to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata (chunks)
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Create directories
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "normalize_embeddings": self.normalize_embeddings,
            "num_chunks": len(self.chunks),
            "chunks": [chunk.to_dict() for chunk in self.chunks]
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"Dense index saved to {index_path}")
        print(f"Metadata saved to {metadata_path}")
    
    def load(self, index_path: str, metadata_path: str):
        """
        Load index and metadata from disk.
        
        Args:
            index_path: Path to FAISS index
            metadata_path: Path to metadata file
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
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
        
        # Rebuild chunk map
        self.chunk_map = {i: chunk for i, chunk in enumerate(self.chunks)}
        
        print(f"Dense index loaded from {index_path}")
        print(f"Loaded {len(self.chunks)} chunks")


if __name__ == "__main__":
    # Test dense indexer
    print("Testing DenseIndexer...")
    indexer = DenseIndexer()
    print(f"Embedding dimension: {indexer.embedding_dim}")
