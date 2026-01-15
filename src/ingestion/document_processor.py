"""Document processor for loading and preprocessing documents."""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import re


class Document:
    """Represents a document with content and metadata."""
    
    def __init__(self, content: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None):
        self.content = content
        self.metadata = metadata or {}
        self.doc_id = doc_id or self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate unique document ID."""
        import hashlib
        return hashlib.md5(self.content.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Document':
        """Create document from dictionary."""
        return cls(
            content=data["content"],
            metadata=data.get("metadata", {}),
            doc_id=data.get("doc_id")
        )


class DocumentProcessor:
    """Process and load documents from various formats."""
    
    def __init__(self):
        self.supported_formats = ['.txt', '.md', '.json']
    
    def load_documents(self, corpus_dir: str) -> List[Document]:
        """
        Load all documents from corpus directory.
        
        Args:
            corpus_dir: Path to corpus directory
            
        Returns:
            List of Document objects
        """
        corpus_path = Path(corpus_dir)
        documents = []
        
        if not corpus_path.exists():
            raise ValueError(f"Corpus directory not found: {corpus_dir}")
        
        for file_path in corpus_path.rglob('*'):
            if file_path.is_file() and file_path.suffix in self.supported_formats:
                doc = self._load_file(file_path)
                if doc:
                    documents.append(doc)
        
        return documents
    
    def _load_file(self, file_path: Path) -> Optional[Document]:
        """Load a single file."""
        try:
            if file_path.suffix == '.txt' or file_path.suffix == '.md':
                return self._load_text_file(file_path)
            elif file_path.suffix == '.json':
                return self._load_json_file(file_path)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def _load_text_file(self, file_path: Path) -> Document:
        """Load text or markdown file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Clean and normalize text
        content = self._clean_text(content)
        
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "format": file_path.suffix
        }
        
        return Document(content=content, metadata=metadata)
    
    def _load_json_file(self, file_path: Path) -> Document:
        """Load JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Assume JSON has 'content' field, or convert entire JSON to string
        if isinstance(data, dict) and 'content' in data:
            content = data['content']
            metadata = {k: v for k, v in data.items() if k != 'content'}
        else:
            content = json.dumps(data, indent=2)
            metadata = {}
        
        metadata.update({
            "source": str(file_path),
            "filename": file_path.name,
            "format": file_path.suffix
        })
        
        content = self._clean_text(content)
        
        return Document(content=content, metadata=metadata)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def save_documents(self, documents: List[Document], output_path: str):
        """Save documents to JSON file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        data = [doc.to_dict() for doc in documents]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_saved_documents(self, input_path: str) -> List[Document]:
        """Load documents from saved JSON file."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return [Document.from_dict(item) for item in data]


if __name__ == "__main__":
    # Test document processor
    processor = DocumentProcessor()
    print("Document processor initialized successfully!")
