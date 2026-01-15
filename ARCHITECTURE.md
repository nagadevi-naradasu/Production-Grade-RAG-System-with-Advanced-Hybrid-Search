# System Architecture

## Overview

This document describes the architecture of the Production-Grade RAG System, detailing design decisions, component interactions, and implementation rationale.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Query                               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Query Transformation (Optional)               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  LLM-based Query Enhancement                              │  │
│  │  - Expansion: Add related terms                           │  │
│  │  - Rewriting: Rephrase for clarity                        │  │
│  │  - HyDE: Generate hypothetical document                   │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Hybrid Retrieval                              │
│  ┌──────────────────────┐    ┌──────────────────────────────┐  │
│  │  Dense Retrieval      │    │  Sparse Retrieval            │  │
│  │  ┌────────────────┐  │    │  ┌────────────────────────┐ │  │
│  │  │ FAISS Index    │  │    │  │ BM25 Index             │ │  │
│  │  │ (Embeddings)   │  │    │  │ (Term Frequencies)     │ │  │
│  │  └────────────────┘  │    │  └────────────────────────┘ │  │
│  │  Top-K: 20           │    │  Top-K: 20                   │  │
│  └──────────────────────┘    └──────────────────────────────┘  │
│                         │                │                       │
│                         └────────┬───────┘                       │
│                                  ▼                               │
│                    ┌──────────────────────────┐                 │
│                    │ Reciprocal Rank Fusion   │                 │
│                    │ RRF(d) = Σ 1/(k + rank)  │                 │
│                    └──────────────────────────┘                 │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                Cross-Encoder Re-ranking (Optional)               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Neural Re-ranker                                         │  │
│  │  - Scores query-document pairs jointly                    │  │
│  │  - Refines top-N candidates                               │  │
│  │  - Improves precision                                      │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Final Ranked Results                          │
│              (Top-K with scores and citations)                   │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Document Ingestion Pipeline

**Purpose**: Load, preprocess, and chunk documents for indexing.

**Components**:
- `DocumentProcessor`: Loads documents from various formats (txt, md, json)
- `Chunker`: Splits documents into overlapping chunks

**Design Decisions**:
- **Chunking Strategy**: Sentence-based chunking preserves semantic coherence better than fixed-size
- **Chunk Size**: 512 characters balances context and granularity
- **Overlap**: 50 characters ensures important information isn't split across boundaries

**Trade-offs**:
- Larger chunks: More context but less precise retrieval
- Smaller chunks: More precise but may lack context
- Chosen middle ground optimizes for most use cases

### 2. Dual Indexing System

#### Dense Index (FAISS)

**Purpose**: Semantic similarity search using vector embeddings.

**Implementation**:
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Index Type: `IndexFlatIP` (Inner Product for cosine similarity)
- Embedding Dimension: 384

**Why FAISS**:
- Highly optimized for similarity search
- Supports both exact and approximate search
- Production-ready with Facebook's backing
- CPU and GPU support

**Why all-MiniLM-L6-v2**:
- Excellent balance of speed and quality
- 384-dimensional embeddings (compact)
- Fast inference on CPU
- Strong performance on semantic similarity tasks

#### Sparse Index (BM25)

**Purpose**: Keyword-based retrieval for exact term matching.

**Implementation**:
- Algorithm: BM25 (Okapi BM25)
- Library: `rank-bm25`
- Parameters: k1=1.5, b=0.75 (defaults)

**Why BM25**:
- State-of-the-art keyword search
- Handles term frequency and document length
- Complements dense retrieval perfectly
- Fast and memory-efficient

### 3. Hybrid Retrieval with RRF

**Reciprocal Rank Fusion Formula**:

```
RRF_score(d) = Σ 1/(k + rank_i(d))
```

Where:
- `d` = document
- `k` = constant (default: 60)
- `rank_i(d)` = rank of document d in retriever i

**Why RRF**:
- No score normalization required (rank-based)
- Robust to different score distributions
- Simple and effective
- Well-studied in IR literature

**Alternative Considered**:
- Linear combination of scores: Requires careful score normalization
- Chosen RRF for simplicity and robustness

### 4. Cross-Encoder Re-ranking

**Purpose**: Refine top candidates with more expensive but accurate scoring.

**Implementation**:
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Input: Query-document pairs
- Output: Relevance scores

**Architecture**:
```
[CLS] query [SEP] document [SEP] → Transformer → Score
```

**Why Cross-Encoders**:
- Captures fine-grained query-document interactions
- Significantly improves precision
- MS MARCO training provides strong relevance signals

**Two-Stage Retrieval Rationale**:
1. **Stage 1 (Hybrid)**: Fast retrieval over entire corpus (thousands of docs)
2. **Stage 2 (Re-rank)**: Expensive scoring on top candidates (10-20 docs)

This balances speed and accuracy.

### 5. Query Transformation

**Purpose**: Enhance queries to improve retrieval recall.

**Strategies**:

1. **Expansion**: Add related terms and synonyms
   - Helps with vocabulary mismatch
   - Improves recall

2. **Rewriting**: Rephrase for clarity
   - Makes implicit intent explicit
   - Better for complex queries

3. **HyDE (Hypothetical Document Embeddings)**:
   - Generate hypothetical answer
   - Search for similar documents
   - Effective for question answering

**Implementation**:
- Model: `google/flan-t5-base`
- Seq2seq architecture
- Configurable strategy

**Trade-off**:
- Adds latency (~200ms)
- Improves recall but may reduce precision
- Made optional via configuration

### 6. REST API

**Framework**: FastAPI

**Why FastAPI**:
- High performance (async support)
- Automatic OpenAPI documentation
- Pydantic validation
- Modern Python features

**Endpoints**:
- `POST /api/query`: Main QA endpoint
- `GET /health`: Health check
- `GET /api/config`: Configuration inspection

**Design Patterns**:
- Lifespan events for model loading
- Dependency injection for shared state
- Pydantic models for validation
- Proper error handling with HTTP status codes

## Evaluation Framework

### Metrics Implementation

#### Mean Reciprocal Rank (MRR)

```
MRR = (1/|Q|) Σ 1/rank_i
```

Where `rank_i` is the position of the first relevant document for query i.

**Use Case**: Measures how quickly users find relevant results.

#### Normalized Discounted Cumulative Gain (nDCG@k)

```
DCG@k = Σ (2^rel_i - 1) / log2(i + 1)
nDCG@k = DCG@k / IDCG@k
```

Where:
- `rel_i` = relevance grade of document at position i
- `IDCG@k` = ideal DCG (perfect ranking)

**Use Case**: Measures ranking quality with graded relevance.

**Why These Metrics**:
- Industry standard for IR evaluation
- MRR for binary relevance (found/not found)
- nDCG for graded relevance (highly/somewhat/not relevant)
- Enable fair comparison across configurations

### Ground Truth Format

```json
{
  "query": "What is RAG?",
  "relevant_chunks": {
    "doc1_0": 3,  // Highly relevant
    "doc1_1": 2,  // Relevant
    "doc2_0": 1   // Somewhat relevant
  }
}
```

Graded relevance (1-3) enables nDCG calculation.

## Configuration Management

**Approach**: YAML + Environment Variables

**Hierarchy**:
1. Default values in code
2. YAML configuration file
3. Environment variable overrides

**Benefits**:
- Version control friendly (YAML)
- Deployment flexibility (env vars)
- Type-safe loading with validation

## Scalability Considerations

### Current Implementation

- **Corpus Size**: Optimized for 1K-100K documents
- **Query Latency**: ~300ms on CPU (with re-ranking)
- **Memory**: ~2GB for models + indexes

### Scaling Strategies

**For Larger Corpora (100K-1M docs)**:
1. Use FAISS IVF index (approximate search)
2. Implement index sharding
3. Add caching layer (Redis)
4. Use GPU acceleration

**For Higher Throughput**:
1. Deploy multiple API instances (load balancer)
2. Batch processing for re-ranking
3. Async processing with queues
4. Model quantization (INT8)

**For Distributed Systems**:
1. Separate retrieval and re-ranking services
2. Use vector database (Pinecone, Weaviate)
3. Implement result caching
4. Add monitoring and observability

## Security Considerations

**Current Implementation**:
- Input validation with Pydantic
- CORS configuration
- Request size limits

**Production Recommendations**:
- Add authentication (API keys, OAuth)
- Rate limiting
- Input sanitization
- HTTPS only
- Audit logging

## Future Improvements

1. **Advanced Retrieval**:
   - Multi-vector representations
   - Dense passage retrieval with hard negatives
   - Learned sparse retrieval (SPLADE)

2. **Better Re-ranking**:
   - Ensemble of re-rankers
   - Distilled cross-encoders for speed
   - Listwise ranking models

3. **Query Understanding**:
   - Intent classification
   - Entity recognition
   - Query segmentation

4. **Evaluation**:
   - Online A/B testing framework
   - User feedback integration
   - Continuous evaluation pipeline

5. **Performance**:
   - Model quantization
   - ONNX runtime
   - GPU batching optimization

## References

1. **Reciprocal Rank Fusion**: Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009)
2. **BM25**: Robertson, S., & Zaragoza, H. (2009)
3. **Sentence-BERT**: Reimers, N., & Gurevych, I. (2019)
4. **Cross-Encoders**: Nogueira, R., & Cho, K. (2019)
5. **HyDE**: Gao, L., et al. (2022)
6. **nDCG**: Järvelin, K., & Kekäläinen, J. (2002)
