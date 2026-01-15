"""Tests for retrieval components."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.chunker import Chunk
from src.retrieval.fusion import ReciprocalRankFusion


class TestReciprocalRankFusion:
    """Test RRF implementation."""
    
    def test_rrf_basic(self):
        """Test basic RRF fusion."""
        # Create test chunks
        chunk1 = Chunk("Content 1", "doc1", 0)
        chunk2 = Chunk("Content 2", "doc1", 1)
        chunk3 = Chunk("Content 3", "doc2", 0)
        
        # Create result lists
        list1 = [(chunk1, 0.9), (chunk2, 0.7), (chunk3, 0.5)]
        list2 = [(chunk3, 0.95), (chunk1, 0.8), (chunk2, 0.6)]
        
        # Fuse
        rrf = ReciprocalRankFusion(k=60)
        fused = rrf.fuse(list1, list2)
        
        # Check results
        assert len(fused) == 3
        assert all(isinstance(chunk, Chunk) for chunk, _ in fused)
        assert all(isinstance(score, float) for _, score in fused)
        
        # Chunk that appears first in both lists should have highest RRF score
        assert fused[0][0].global_id in [chunk1.global_id, chunk3.global_id]
    
    def test_rrf_single_list(self):
        """Test RRF with single list."""
        chunk1 = Chunk("Content 1", "doc1", 0)
        chunk2 = Chunk("Content 2", "doc1", 1)
        
        list1 = [(chunk1, 0.9), (chunk2, 0.7)]
        
        rrf = ReciprocalRankFusion(k=60)
        fused = rrf.fuse(list1)
        
        assert len(fused) == 2
        assert fused[0][0].global_id == chunk1.global_id
    
    def test_rrf_empty_list(self):
        """Test RRF with empty list."""
        rrf = ReciprocalRankFusion(k=60)
        fused = rrf.fuse([])
        
        assert len(fused) == 0
    
    def test_rrf_score_calculation(self):
        """Test RRF score calculation."""
        chunk1 = Chunk("Content 1", "doc1", 0)
        
        # Appears at rank 1 in both lists
        list1 = [(chunk1, 1.0)]
        list2 = [(chunk1, 1.0)]
        
        rrf = ReciprocalRankFusion(k=60)
        fused = rrf.fuse(list1, list2)
        
        # Expected RRF score: 1/(60+1) + 1/(60+1) = 2/61
        expected_score = 2.0 / 61.0
        assert abs(fused[0][1] - expected_score) < 0.0001


class TestDenseRetriever:
    """Test dense retriever (requires model loading, marked as slow)."""
    
    @pytest.mark.slow
    def test_dense_retriever_basic(self):
        """Test basic dense retrieval."""
        # This would require loading actual models
        # Skipped in fast test suite
        pass


class TestSparseRetriever:
    """Test sparse retriever."""
    
    @pytest.mark.slow
    def test_sparse_retriever_basic(self):
        """Test basic sparse retrieval."""
        # This would require building actual index
        # Skipped in fast test suite
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
