"""End-to-end RAG pipeline with configurable stages."""

from typing import List, Tuple, Optional, Dict, Any
import time

from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker
from src.query_transformation.llm_transformer import LLMQueryTransformer, SimpleQueryTransformer
from src.ingestion.chunker import Chunk


class RAGPipeline:
    """End-to-end RAG pipeline with configurable stages."""
    
    def __init__(self,
                 hybrid_retriever: HybridRetriever,
                 reranker: Optional[CrossEncoderReranker] = None,
                 query_transformer: Optional[LLMQueryTransformer] = None,
                 enable_reranking: bool = True,
                 enable_query_transformation: bool = True):
        """
        Initialize RAG pipeline.
        
        Args:
            hybrid_retriever: HybridRetriever instance
            reranker: CrossEncoderReranker instance (optional)
            query_transformer: Query transformer instance (optional)
            enable_reranking: Whether to enable re-ranking
            enable_query_transformation: Whether to enable query transformation
        """
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.query_transformer = query_transformer
        self.enable_reranking = enable_reranking and reranker is not None
        self.enable_query_transformation = enable_query_transformation and query_transformer is not None
    
    def query(self,
              query: str,
              dense_top_k: int = 20,
              sparse_top_k: int = 20,
              rerank_top_n: int = 10,
              final_top_k: int = 5) -> Dict[str, Any]:
        """
        Execute full RAG pipeline.
        
        Args:
            query: User query
            dense_top_k: Top-k for dense retrieval
            sparse_top_k: Top-k for sparse retrieval
            rerank_top_n: Number of candidates to re-rank
            final_top_k: Final number of results to return
            
        Returns:
            Dictionary containing results and metadata
        """
        start_time = time.time()
        metadata = {
            "original_query": query,
            "query_transformation_enabled": self.enable_query_transformation,
            "reranking_enabled": self.enable_reranking,
            "stages": []
        }
        
        # Stage 1: Query Transformation (optional)
        transformed_query = query
        if self.enable_query_transformation:
            transform_start = time.time()
            transformed_query = self.query_transformer.transform(query)
            transform_time = time.time() - transform_start
            metadata["stages"].append({
                "stage": "query_transformation",
                "time": transform_time,
                "transformed_query": transformed_query
            })
        
        # Stage 2: Hybrid Retrieval
        retrieval_start = time.time()
        retrieval_results = self.hybrid_retriever.retrieve(
            transformed_query,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            final_top_k=rerank_top_n if self.enable_reranking else final_top_k
        )
        retrieval_time = time.time() - retrieval_start
        metadata["stages"].append({
            "stage": "hybrid_retrieval",
            "time": retrieval_time,
            "num_results": len(retrieval_results)
        })
        
        # Stage 3: Re-ranking (optional)
        final_results = retrieval_results
        if self.enable_reranking:
            rerank_start = time.time()
            final_results = self.reranker.rerank(
                query,  # Use original query for re-ranking
                retrieval_results,
                top_n=final_top_k
            )
            rerank_time = time.time() - rerank_start
            metadata["stages"].append({
                "stage": "reranking",
                "time": rerank_time,
                "num_results": len(final_results)
            })
        else:
            final_results = final_results[:final_top_k]
        
        total_time = time.time() - start_time
        metadata["total_time"] = total_time
        
        return {
            "query": query,
            "transformed_query": transformed_query,
            "results": final_results,
            "metadata": metadata
        }
    
    def retrieve_only(self,
                      query: str,
                      mode: str = "hybrid",
                      top_k: int = 10) -> List[Tuple[Chunk, float]]:
        """
        Retrieve without re-ranking or query transformation.
        
        Args:
            query: User query
            mode: Retrieval mode ('hybrid', 'dense', 'sparse')
            top_k: Number of results
            
        Returns:
            List of (Chunk, score) tuples
        """
        if mode == "hybrid":
            return self.hybrid_retriever.retrieve(query, final_top_k=top_k)
        elif mode == "dense":
            return self.hybrid_retriever.retrieve_dense_only(query, top_k=top_k)
        elif mode == "sparse":
            return self.hybrid_retriever.retrieve_sparse_only(query, top_k=top_k)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
    
    def format_results(self, results: List[Tuple[Chunk, float]]) -> str:
        """
        Format results as readable text.
        
        Args:
            results: List of (Chunk, score) tuples
            
        Returns:
            Formatted string
        """
        output = []
        for i, (chunk, score) in enumerate(results, 1):
            output.append(f"\n--- Result {i} (Score: {score:.4f}) ---")
            output.append(f"Content: {chunk.content[:200]}...")
            output.append(f"Source: {chunk.metadata.get('source', 'Unknown')}")
            output.append(f"Chunk ID: {chunk.global_id}")
        
        return "\n".join(output)


if __name__ == "__main__":
    print("RAG Pipeline module loaded successfully!")
