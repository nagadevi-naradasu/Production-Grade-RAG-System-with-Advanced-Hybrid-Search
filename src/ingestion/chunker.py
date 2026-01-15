"""Text chunking strategies for document processing."""

from typing import List, Optional
import re
from src.ingestion.document_processor import Document


class Chunk:
    """Represents a text chunk with metadata."""
    
    def __init__(self, content: str, doc_id: str, chunk_id: int, metadata: Optional[dict] = None):
        self.content = content
        self.doc_id = doc_id
        self.chunk_id = chunk_id
        self.metadata = metadata or {}
        self.global_id = f"{doc_id}_{chunk_id}"
    
    def to_dict(self) -> dict:
        """Convert chunk to dictionary."""
        return {
            "content": self.content,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "global_id": self.global_id,
            "metadata": self.metadata
        }


class Chunker:
    """Text chunking with multiple strategies."""
    
    def __init__(self, strategy: str = "sentence", chunk_size: int = 512, 
                 chunk_overlap: int = 50, min_chunk_size: int = 100):
        """
        Initialize chunker.
        
        Args:
            strategy: Chunking strategy ('fixed', 'sentence', 'semantic')
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters
            min_chunk_size: Minimum chunk size in characters
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """
        Chunk a list of documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of Chunk objects
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_text(doc.content, doc.doc_id, doc.metadata)
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def chunk_text(self, text: str, doc_id: str, metadata: dict = None) -> List[Chunk]:
        """
        Chunk text using selected strategy.
        
        Args:
            text: Text to chunk
            doc_id: Document ID
            metadata: Document metadata
            
        Returns:
            List of Chunk objects
        """
        if self.strategy == "fixed":
            return self._fixed_size_chunking(text, doc_id, metadata)
        elif self.strategy == "sentence":
            return self._sentence_based_chunking(text, doc_id, metadata)
        elif self.strategy == "semantic":
            # For now, use sentence-based as fallback
            # Can be enhanced with semantic similarity later
            return self._sentence_based_chunking(text, doc_id, metadata)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")
    
    def _fixed_size_chunking(self, text: str, doc_id: str, metadata: dict = None) -> List[Chunk]:
        """Fixed-size chunking with overlap."""
        chunks = []
        chunk_id = 0
        
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            if len(chunk_text) >= self.min_chunk_size:
                chunk = Chunk(
                    content=chunk_text.strip(),
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    metadata=metadata
                )
                chunks.append(chunk)
                chunk_id += 1
            
            start += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def _sentence_based_chunking(self, text: str, doc_id: str, metadata: dict = None) -> List[Chunk]:
        """Sentence-based chunking that respects sentence boundaries."""
        # Split into sentences
        sentences = self._split_sentences(text)
        
        chunks = []
        chunk_id = 0
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                if len(chunk_text) >= self.min_chunk_size:
                    chunk = Chunk(
                        content=chunk_text.strip(),
                        doc_id=doc_id,
                        chunk_id=chunk_id,
                        metadata=metadata
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                
                # Keep last few sentences for overlap
                overlap_text = chunk_text[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                overlap_sentences = self._split_sentences(overlap_text)
                current_chunk = overlap_sentences
                current_length = len(overlap_text)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            if len(chunk_text) >= self.min_chunk_size:
                chunk = Chunk(
                    content=chunk_text.strip(),
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    metadata=metadata
                )
                chunks.append(chunk)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting using regex
        # Matches periods, exclamation marks, question marks followed by space or end
        sentence_endings = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_endings.split(text)
        
        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences


if __name__ == "__main__":
    # Test chunker
    chunker = Chunker(strategy="sentence", chunk_size=512, chunk_overlap=50)
    test_text = "This is a test. This is another sentence. And here's a third one. " * 20
    chunks = chunker.chunk_text(test_text, "test_doc", {})
    print(f"Created {len(chunks)} chunks")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i}: {chunk.content[:100]}...")
