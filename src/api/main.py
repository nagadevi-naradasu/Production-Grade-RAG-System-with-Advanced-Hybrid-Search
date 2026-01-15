"""FastAPI application for RAG system."""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.models import (
    QueryRequest, QueryResponse, SourceDocument,
    HealthResponse, ConfigResponse, ErrorResponse
)
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.indexing.dense_indexer import DenseIndexer
from src.indexing.sparse_indexer import SparseIndexer
from src.reranking.cross_encoder import CrossEncoderReranker
from src.query_transformation.llm_transformer import LLMQueryTransformer
from config.config_loader import get_config

# Global variables for loaded components
pipeline: RAGPipeline = None
config = get_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    print("Starting RAG API...")
    await load_models()
    yield
    # Shutdown
    print("Shutting down RAG API...")


async def load_models():
    """Load all models and indexes."""
    global pipeline
    
    try:
        print("Loading indexes and models...")
        
        # Get configuration
        cfg = config.get_all()
        
        # Paths
        dense_index_path = cfg["paths"]["dense_index_file"]
        sparse_index_path = cfg["paths"]["sparse_index_file"]
        metadata_path = cfg["paths"]["metadata_file"]
        
        # Load dense indexer
        print("Loading dense index...")
        dense_indexer = DenseIndexer(
            model_name=cfg["models"]["embedding_model"],
            device=cfg["models"]["device"],
            normalize_embeddings=cfg["indexing"]["normalize_embeddings"]
        )
        
        # Check if index exists
        if Path(dense_index_path).exists() and Path(metadata_path).exists():
            dense_indexer.load(dense_index_path, metadata_path)
        else:
            print(f"Warning: Dense index not found at {dense_index_path}")
            print("Please run build_indexes.py first")
        
        # Load sparse indexer
        print("Loading sparse index...")
        sparse_indexer = SparseIndexer()
        
        sparse_metadata_path = str(Path(sparse_index_path).parent / "sparse_metadata.json")
        if Path(sparse_index_path).exists() and Path(sparse_metadata_path).exists():
            sparse_indexer.load(sparse_index_path, sparse_metadata_path)
        else:
            print(f"Warning: Sparse index not found at {sparse_index_path}")
            print("Please run build_indexes.py first")
        
        # Create retrievers
        dense_retriever = DenseRetriever(dense_indexer)
        sparse_retriever = SparseRetriever(sparse_indexer)
        
        # Create hybrid retriever
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=cfg["retrieval"]["rrf_constant"]
        )
        
        # Load re-ranker if enabled
        reranker = None
        if cfg["reranking"]["enabled"]:
            print("Loading re-ranker...")
            reranker = CrossEncoderReranker(
                model_name=cfg["models"]["cross_encoder_model"],
                device=cfg["models"]["device"]
            )
        
        # Load query transformer if enabled
        query_transformer = None
        if cfg["query_transformation"]["enabled"]:
            print("Loading query transformer...")
            query_transformer = LLMQueryTransformer(
                model_name=cfg["models"]["query_transformer_model"],
                device=cfg["models"]["device"],
                strategy=cfg["query_transformation"]["strategy"]
            )
        
        # Create pipeline
        pipeline = RAGPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            query_transformer=query_transformer,
            enable_reranking=cfg["reranking"]["enabled"],
            enable_query_transformation=cfg["query_transformation"]["enabled"]
        )
        
        print("All models loaded successfully!")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        import traceback
        traceback.print_exc()


# Create FastAPI app
app = FastAPI(
    title="Production-Grade RAG System API",
    description="Advanced hybrid search RAG system with cross-encoder re-ranking",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
cfg = config.get_all()
if cfg["api"]["cors_enabled"]:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg["api"]["cors_origins"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with health check."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=pipeline is not None
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if pipeline is not None else "unhealthy",
        version="1.0.0",
        models_loaded=pipeline is not None
    )


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main query endpoint for question answering.
    
    Args:
        request: QueryRequest with query and optional parameters
        
    Returns:
        QueryResponse with answer and source citations
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Please wait for initialization."
        )
    
    try:
        # Execute pipeline
        result = pipeline.query(
            query=request.query,
            dense_top_k=request.dense_top_k,
            sparse_top_k=request.sparse_top_k,
            rerank_top_n=request.rerank_top_n,
            final_top_k=request.final_top_k
        )
        
        # Format sources
        sources = []
        for rank, (chunk, score) in enumerate(result["results"], 1):
            source = SourceDocument(
                chunk_id=chunk.global_id,
                content=chunk.content,
                score=float(score),
                rank=rank,
                metadata=chunk.metadata
            )
            sources.append(source)
        
        # Create response
        response = QueryResponse(
            query=result["query"],
            transformed_query=result.get("transformed_query"),
            sources=sources,
            metadata=result["metadata"]
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/api/config", response_model=ConfigResponse)
async def get_configuration():
    """Get current configuration."""
    return ConfigResponse(config=config.get_all())


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "detail": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn
    
    # Get API configuration
    api_config = config.get_all()["api"]
    
    uvicorn.run(
        "main:app",
        host=api_config["host"],
        port=api_config["port"],
        reload=True
    )
