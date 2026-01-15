# Production-Grade RAG System with Advanced Hybrid Search

A sophisticated Retrieval-Augmented Generation (RAG) system that combines dense (semantic) and sparse (keyword-based) retrieval with cross-encoder re-ranking and LLM-based query transformation.

## Features

- **Hybrid Retrieval**: Combines FAISS dense vectors and BM25 sparse retrieval
- **Reciprocal Rank Fusion (RRF)**: Advanced score fusion technique
- **Cross-Encoder Re-ranking**: Improves precision with neural re-ranking
- **Query Transformation**: LLM-based query expansion and rewriting
- **Comprehensive Evaluation**: MRR and nDCG@k metrics with comparative analysis
- **REST API**: FastAPI-based production-ready API
- **Fully Configurable**: YAML configuration with environment variable overrides

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Download required NLTK data (if needed)
python -c "import nltk; nltk.download('punkt')"
```

### 2. Generate Sample Data

```bash
python scripts/sample_data_generator.py
```

This creates:
- Sample corpus in `data/corpus/`
- Ground truth dataset in `data/ground_truth/ground_truth.json`

### 3. Build Indexes

```bash
python scripts/build_indexes.py
```

This creates:
- Dense index (FAISS) in `data/indexes/faiss_index.bin`
- Sparse index (BM25) in `data/indexes/bm25_index.pkl`
- Metadata in `data/indexes/metadata.json`

### 4. Run Evaluation

```bash
python scripts/run_evaluation.py
```

This generates:
- Evaluation results in `evaluation/results/evaluation_results.json`
- Markdown report in `evaluation/results/evaluation_report.md`

### 5. Start API Server

```bash
# From project root
cd src/api
python main.py

# Or using uvicorn directly
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 6. Query the API

```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is RAG?",
    "final_top_k": 5
  }'
```

## Project Structure

```
c:\Prouction-grade_RAG\
├── config/
│   ├── config.yaml              # Main configuration
│   └── config_loader.py         # Configuration loader
├── data/
│   ├── corpus/                  # Document corpus
│   ├── ground_truth/            # Evaluation datasets
│   └── indexes/                 # Built indexes
├── src/
│   ├── ingestion/               # Document processing
│   ├── indexing/                # Dense & sparse indexers
│   ├── retrieval/               # Retrieval components
│   ├── reranking/               # Cross-encoder re-ranker
│   ├── query_transformation/    # Query enhancement
│   ├── pipeline/                # End-to-end pipeline
│   └── api/                     # REST API
├── evaluation/
│   ├── metrics.py               # MRR, nDCG implementations
│   ├── evaluator.py             # Evaluation orchestrator
│   └── generate_report.py      # Report generation
├── scripts/
│   ├── build_indexes.py         # Index builder
│   ├── run_evaluation.py       # Evaluation runner
│   └── sample_data_generator.py # Sample data creator
├── tests/                       # Test suite
├── ARCHITECTURE.md              # Architecture documentation
├── README.md                    # This file
├── requirements.txt             # Dependencies
└── submission.yml               # Automation config
```

## Configuration

Edit `config/config.yaml` to customize:

- **Models**: Embedding, cross-encoder, query transformer models
- **Retrieval**: Top-k values, RRF constant
- **Features**: Enable/disable re-ranking and query transformation
- **Chunking**: Strategy, size, overlap
- **API**: Host, port, CORS settings

Environment variables override config file (see `.env.example`).

## API Endpoints

### POST /api/query

Main query endpoint for question answering.

**Request:**
```json
{
  "query": "What is hybrid search?",
  "dense_top_k": 20,
  "sparse_top_k": 20,
  "rerank_top_n": 10,
  "final_top_k": 5
}
```

**Response:**
```json
{
  "query": "What is hybrid search?",
  "transformed_query": "...",
  "sources": [
    {
      "chunk_id": "doc1_0",
      "content": "Hybrid search combines...",
      "score": 0.95,
      "rank": 1,
      "metadata": {...}
    }
  ],
  "metadata": {
    "total_time": 0.234,
    "stages": [...]
  }
}
```

### GET /health

Health check endpoint.

### GET /api/config

Get current configuration.

## Evaluation Metrics

The system uses standard IR metrics:

- **MRR (Mean Reciprocal Rank)**: Measures how quickly the first relevant document appears
- **nDCG@k**: Normalized Discounted Cumulative Gain, measures ranking quality with graded relevance
- **Precision@k**: Proportion of relevant documents in top-k
- **Recall@k**: Proportion of all relevant documents found in top-k

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run fast tests only (skip slow model-loading tests)
pytest tests/ -v -m "not slow"

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

## Advanced Usage

### Custom Corpus

1. Add your documents to `data/corpus/` (supports .txt, .md, .json)
2. Rebuild indexes: `python scripts/build_indexes.py --force`

### Custom Ground Truth

Create `data/ground_truth/ground_truth.json`:

```json
[
  {
    "query": "Your question",
    "relevant_chunks": {
      "doc_id_chunk_id": 3,  # Graded relevance (1-3)
      "another_chunk": 2
    }
  }
]
```

### Configuration Comparison

The evaluation script automatically compares:
- Dense-only retrieval
- Sparse-only retrieval
- Hybrid (RRF) retrieval
- Hybrid + Re-ranking

Results show which configuration performs best for your data.

## Performance

Typical query latency (on CPU):
- Dense retrieval: ~100ms
- Sparse retrieval: ~50ms
- Hybrid (RRF): ~150ms
- + Re-ranking: ~300ms total

GPU acceleration significantly improves performance.

## Troubleshooting

**Models not loading:**
- Ensure internet connection for first-time model download
- Models are cached in `~/.cache/huggingface/`

**Index not found:**
- Run `python scripts/build_indexes.py` first
- Check `data/indexes/` directory exists

**API returns 503:**
- Wait for models to load (check logs)
- Verify indexes exist

**Low evaluation scores:**
- Ensure ground truth matches your corpus
- Try different chunking strategies
- Adjust retrieval parameters

## License

MIT License

## Citation

If you use this system in your research, please cite:

```bibtex
@software{rag_system_2024,
  title={Production-Grade RAG System with Advanced Hybrid Search},
  author={RAG System Team},
  year={2024},
  url={https://github.com/yourusername/rag-system}
}
```

## References

- Reciprocal Rank Fusion: Cormack et al., 2009
- BM25: Robertson & Zaragoza, 2009
- Sentence-BERT: Reimers & Gurevych, 2019
- Cross-Encoders: Nogueira & Cho, 2019
