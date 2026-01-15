"""Information retrieval metrics: MRR and nDCG."""

import numpy as np
from typing import List, Dict, Set, Union


def mean_reciprocal_rank(results: List[List[str]], relevant_docs: List[Set[str]]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    
    MRR = (1/|Q|) Σ 1/rank_i
    where rank_i is the position of the first relevant document for query i
    
    Args:
        results: List of ranked document IDs for each query
        relevant_docs: List of sets of relevant document IDs for each query
        
    Returns:
        MRR score (0.0 to 1.0)
    """
    if len(results) != len(relevant_docs):
        raise ValueError("Number of results and relevant docs must match")
    
    reciprocal_ranks = []
    
    for result, relevant in zip(results, relevant_docs):
        # Find position of first relevant document
        rank = None
        for i, doc_id in enumerate(result, start=1):
            if doc_id in relevant:
                rank = i
                break
        
        # If no relevant document found, reciprocal rank is 0
        if rank is None:
            reciprocal_ranks.append(0.0)
        else:
            reciprocal_ranks.append(1.0 / rank)
    
    # Calculate mean
    mrr = np.mean(reciprocal_ranks)
    return float(mrr)


def dcg_at_k(relevances: List[float], k: int) -> float:
    """
    Calculate Discounted Cumulative Gain at k.
    
    DCG@k = Σ (2^rel_i - 1) / log2(i + 1)
    
    Args:
        relevances: List of relevance scores (graded or binary)
        k: Cutoff position
        
    Returns:
        DCG@k score
    """
    relevances = relevances[:k]
    
    if not relevances:
        return 0.0
    
    # Calculate DCG
    dcg = 0.0
    for i, rel in enumerate(relevances, start=1):
        dcg += (2 ** rel - 1) / np.log2(i + 1)
    
    return float(dcg)


def ndcg_at_k(results: List[str], 
              relevant_docs: Dict[str, float], 
              k: int,
              binary: bool = False) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at k.
    
    nDCG@k = DCG@k / IDCG@k
    
    Args:
        results: List of ranked document IDs
        relevant_docs: Dictionary mapping doc IDs to relevance scores
        k: Cutoff position
        binary: If True, use binary relevance (1 if relevant, 0 otherwise)
        
    Returns:
        nDCG@k score (0.0 to 1.0)
    """
    # Get relevance scores for retrieved documents
    relevances = []
    for doc_id in results[:k]:
        if doc_id in relevant_docs:
            rel_score = relevant_docs[doc_id]
            if binary:
                rel_score = 1.0 if rel_score > 0 else 0.0
            relevances.append(rel_score)
        else:
            relevances.append(0.0)
    
    # Calculate DCG@k
    dcg = dcg_at_k(relevances, k)
    
    # Calculate ideal DCG (IDCG@k)
    # Sort all relevant documents by relevance score (descending)
    ideal_relevances = sorted(relevant_docs.values(), reverse=True)
    if binary:
        ideal_relevances = [1.0 if r > 0 else 0.0 for r in ideal_relevances]
    
    idcg = dcg_at_k(ideal_relevances, k)
    
    # Calculate nDCG
    if idcg == 0.0:
        return 0.0
    
    ndcg = dcg / idcg
    return float(ndcg)


def mean_ndcg_at_k(results: List[List[str]], 
                   relevant_docs: List[Dict[str, float]], 
                   k: int,
                   binary: bool = False) -> float:
    """
    Calculate mean nDCG@k across multiple queries.
    
    Args:
        results: List of ranked document IDs for each query
        relevant_docs: List of dictionaries mapping doc IDs to relevance scores
        k: Cutoff position
        binary: If True, use binary relevance
        
    Returns:
        Mean nDCG@k score
    """
    if len(results) != len(relevant_docs):
        raise ValueError("Number of results and relevant docs must match")
    
    ndcg_scores = []
    for result, relevant in zip(results, relevant_docs):
        ndcg = ndcg_at_k(result, relevant, k, binary)
        ndcg_scores.append(ndcg)
    
    return float(np.mean(ndcg_scores))


def precision_at_k(results: List[str], relevant_docs: Set[str], k: int) -> float:
    """
    Calculate Precision@k.
    
    Args:
        results: List of ranked document IDs
        relevant_docs: Set of relevant document IDs
        k: Cutoff position
        
    Returns:
        Precision@k score
    """
    results_at_k = results[:k]
    
    if not results_at_k:
        return 0.0
    
    num_relevant = sum(1 for doc_id in results_at_k if doc_id in relevant_docs)
    precision = num_relevant / len(results_at_k)
    
    return float(precision)


def recall_at_k(results: List[str], relevant_docs: Set[str], k: int) -> float:
    """
    Calculate Recall@k.
    
    Args:
        results: List of ranked document IDs
        relevant_docs: Set of relevant document IDs
        k: Cutoff position
        
    Returns:
        Recall@k score
    """
    if not relevant_docs:
        return 0.0
    
    results_at_k = results[:k]
    num_relevant = sum(1 for doc_id in results_at_k if doc_id in relevant_docs)
    recall = num_relevant / len(relevant_docs)
    
    return float(recall)


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Test MRR
    results = [
        ["doc1", "doc2", "doc3"],
        ["doc4", "doc5", "doc1"],
        ["doc2", "doc1", "doc3"]
    ]
    relevant = [
        {"doc2"},
        {"doc1"},
        {"doc1"}
    ]
    
    mrr = mean_reciprocal_rank(results, relevant)
    print(f"MRR: {mrr:.4f}")
    
    # Test nDCG
    result = ["doc1", "doc2", "doc3", "doc4"]
    relevant_dict = {"doc1": 3, "doc2": 2, "doc3": 1}
    
    ndcg5 = ndcg_at_k(result, relevant_dict, k=5)
    print(f"nDCG@5: {ndcg5:.4f}")
