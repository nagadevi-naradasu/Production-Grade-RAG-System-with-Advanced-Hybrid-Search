"""Pydantic models for API request/response validation."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    
    query: str = Field(..., description="User query", min_length=1, max_length=512)
    dense_top_k: Optional[int] = Field(20, description="Top-k for dense retrieval", ge=1, le=100)
    sparse_top_k: Optional[int] = Field(20, description="Top-k for sparse retrieval", ge=1, le=100)
    rerank_top_n: Optional[int] = Field(10, description="Number of candidates to re-rank", ge=1, le=50)
    final_top_k: Optional[int] = Field(5, description="Final number of results", ge=1, le=20)
    enable_reranking: Optional[bool] = Field(None, description="Override re-ranking setting")
    enable_query_transformation: Optional[bool] = Field(None, description="Override query transformation setting")


class SourceDocument(BaseModel):
    """Source document with citation information."""
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    content: str = Field(..., description="Chunk content")
    score: float = Field(..., description="Relevance score")
    rank: int = Field(..., description="Rank position")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    
    query: str = Field(..., description="Original query")
    transformed_query: Optional[str] = Field(None, description="Transformed query if transformation was applied")
    sources: List[SourceDocument] = Field(..., description="Retrieved source documents with citations")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Pipeline execution metadata")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether models are loaded")


class ConfigResponse(BaseModel):
    """Configuration response."""
    
    config: Dict[str, Any] = Field(..., description="Current configuration")


class ErrorResponse(BaseModel):
    """Error response."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
