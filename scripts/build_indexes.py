"""Build indexes from corpus documents."""

import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.document_processor import DocumentProcessor
from src.ingestion.chunker import Chunker
from src.indexing.dense_indexer import DenseIndexer
from src.indexing.sparse_indexer import SparseIndexer
from config.config_loader import get_config


def build_indexes(corpus_dir: str, force_rebuild: bool = False):
    """
    Build both dense and sparse indexes from corpus.
    
    Args:
        corpus_dir: Path to corpus directory
        force_rebuild: If True, rebuild even if indexes exist
    """
    # Load configuration
    config = get_config()
    cfg = config.get_all()
    
    # Paths
    dense_index_path = cfg["paths"]["dense_index_file"]
    sparse_index_path = cfg["paths"]["sparse_index_file"]
    metadata_path = cfg["paths"]["metadata_file"]
    sparse_metadata_path = str(Path(sparse_index_path).parent / "sparse_metadata.json")
    
    # Check if indexes already exist
    if not force_rebuild:
        if (Path(dense_index_path).exists() and 
            Path(sparse_index_path).exists() and
            Path(metadata_path).exists()):
            print("Indexes already exist. Use --force to rebuild.")
            return
    
    print("="*60)
    print("Building RAG System Indexes")
    print("="*60)
    
    # Step 1: Load documents
    print("\n[1/4] Loading documents from corpus...")
    processor = DocumentProcessor()
    documents = processor.load_documents(corpus_dir)
    print(f"Loaded {len(documents)} documents")
    
    if len(documents) == 0:
        print("Error: No documents found in corpus directory!")
        print(f"Please add documents to: {corpus_dir}")
        return
    
    # Step 2: Chunk documents
    print("\n[2/4] Chunking documents...")
    chunker = Chunker(
        strategy=cfg["chunking"]["strategy"],
        chunk_size=cfg["chunking"]["chunk_size"],
        chunk_overlap=cfg["chunking"]["chunk_overlap"],
        min_chunk_size=cfg["chunking"]["min_chunk_size"]
    )
    chunks = chunker.chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    # Step 3: Build dense index
    print("\n[3/4] Building dense index (FAISS)...")
    dense_indexer = DenseIndexer(
        model_name=cfg["models"]["embedding_model"],
        device=cfg["models"]["device"],
        normalize_embeddings=cfg["indexing"]["normalize_embeddings"]
    )
    dense_indexer.build_index(chunks, batch_size=cfg["indexing"]["batch_size"])
    dense_indexer.save(dense_index_path, metadata_path)
    
    # Step 4: Build sparse index
    print("\n[4/4] Building sparse index (BM25)...")
    sparse_indexer = SparseIndexer()
    sparse_indexer.build_index(chunks)
    sparse_indexer.save(sparse_index_path, sparse_metadata_path)
    
    print("\n" + "="*60)
    print("Index building complete!")
    print("="*60)
    print(f"Dense index: {dense_index_path}")
    print(f"Sparse index: {sparse_index_path}")
    print(f"Total chunks indexed: {len(chunks)}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Build RAG system indexes")
    parser.add_argument(
        "--corpus",
        type=str,
        default=None,
        help="Path to corpus directory (default: from config)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if indexes exist"
    )
    
    args = parser.parse_args()
    
    # Get corpus directory
    if args.corpus:
        corpus_dir = args.corpus
    else:
        config = get_config()
        corpus_dir = config.get("paths.corpus_dir")
    
    # Build indexes
    build_indexes(corpus_dir, force_rebuild=args.force)


if __name__ == "__main__":
    main()
