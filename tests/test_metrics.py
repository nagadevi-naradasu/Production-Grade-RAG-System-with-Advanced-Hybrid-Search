"""Tests for evaluation metrics."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    mean_ndcg_at_k,
    dcg_at_k,
    precision_at_k,
    recall_at_k
)


class TestMRR:
    """Test Mean Reciprocal Rank."""
    
    def test_mrr_perfect(self):
        """Test MRR with perfect results."""
        results = [
            ["doc1", "doc2", "doc3"],
            ["doc4", "doc5", "doc6"]
        ]
        relevant = [
            {"doc1"},
            {"doc4"}
        ]
        
        mrr = mean_reciprocal_rank(results, relevant)
        assert mrr == 1.0
    
    def test_mrr_second_position(self):
        """Test MRR with relevant doc at second position."""
        results = [
            ["doc1", "doc2", "doc3"],
            ["doc4", "doc5", "doc6"]
        ]
        relevant = [
            {"doc2"},
            {"doc5"}
        ]
        
        mrr = mean_reciprocal_rank(results, relevant)
        assert mrr == 0.5  # (1/2 + 1/2) / 2
    
    def test_mrr_no_relevant(self):
        """Test MRR with no relevant documents."""
        results = [
            ["doc1", "doc2", "doc3"]
        ]
        relevant = [
            {"doc4"}
        ]
        
        mrr = mean_reciprocal_rank(results, relevant)
        assert mrr == 0.0
    
    def test_mrr_mixed(self):
        """Test MRR with mixed results."""
        results = [
            ["doc1", "doc2", "doc3"],  # Relevant at position 1
            ["doc4", "doc5", "doc6"],  # Relevant at position 3
            ["doc7", "doc8", "doc9"]   # No relevant
        ]
        relevant = [
            {"doc1"},
            {"doc6"},
            {"doc10"}
        ]
        
        mrr = mean_reciprocal_rank(results, relevant)
        expected = (1.0 + 1.0/3.0 + 0.0) / 3.0
        assert abs(mrr - expected) < 0.0001


class TestDCG:
    """Test Discounted Cumulative Gain."""
    
    def test_dcg_basic(self):
        """Test basic DCG calculation."""
        relevances = [3, 2, 1, 0]
        dcg = dcg_at_k(relevances, k=4)
        
        # Manual calculation:
        # (2^3 - 1) / log2(2) + (2^2 - 1) / log2(3) + (2^1 - 1) / log2(4) + (2^0 - 1) / log2(5)
        # = 7/1 + 3/1.585 + 1/2 + 0/2.322
        # = 7 + 1.893 + 0.5 + 0 = 9.393
        assert dcg > 9.0 and dcg < 10.0
    
    def test_dcg_empty(self):
        """Test DCG with empty relevances."""
        dcg = dcg_at_k([], k=5)
        assert dcg == 0.0
    
    def test_dcg_cutoff(self):
        """Test DCG respects cutoff."""
        relevances = [3, 2, 1, 0, 3]
        dcg_3 = dcg_at_k(relevances, k=3)
        dcg_5 = dcg_at_k(relevances, k=5)
        
        # DCG@3 should be less than DCG@5
        assert dcg_3 < dcg_5


class TestNDCG:
    """Test Normalized Discounted Cumulative Gain."""
    
    def test_ndcg_perfect(self):
        """Test nDCG with perfect ranking."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc1": 3, "doc2": 2, "doc3": 1}
        
        ndcg = ndcg_at_k(results, relevant, k=3)
        assert ndcg == 1.0
    
    def test_ndcg_reversed(self):
        """Test nDCG with reversed ranking."""
        results = ["doc3", "doc2", "doc1"]
        relevant = {"doc1": 3, "doc2": 2, "doc3": 1}
        
        ndcg = ndcg_at_k(results, relevant, k=3)
        assert ndcg < 1.0
    
    def test_ndcg_no_relevant(self):
        """Test nDCG with no relevant documents."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc4": 3}
        
        ndcg = ndcg_at_k(results, relevant, k=3)
        assert ndcg == 0.0
    
    def test_ndcg_binary(self):
        """Test nDCG with binary relevance."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc1": 1, "doc3": 1}
        
        ndcg = ndcg_at_k(results, relevant, k=3, binary=True)
        assert ndcg > 0.0 and ndcg <= 1.0


class TestPrecisionRecall:
    """Test Precision and Recall."""
    
    def test_precision_perfect(self):
        """Test precision with all relevant."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc1", "doc2", "doc3"}
        
        precision = precision_at_k(results, relevant, k=3)
        assert precision == 1.0
    
    def test_precision_half(self):
        """Test precision with half relevant."""
        results = ["doc1", "doc2", "doc3", "doc4"]
        relevant = {"doc1", "doc3"}
        
        precision = precision_at_k(results, relevant, k=4)
        assert precision == 0.5
    
    def test_recall_perfect(self):
        """Test recall with all relevant found."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc1", "doc2"}
        
        recall = recall_at_k(results, relevant, k=3)
        assert recall == 1.0
    
    def test_recall_partial(self):
        """Test recall with partial relevant found."""
        results = ["doc1", "doc2", "doc3"]
        relevant = {"doc1", "doc2", "doc4", "doc5"}
        
        recall = recall_at_k(results, relevant, k=3)
        assert recall == 0.5  # Found 2 out of 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
