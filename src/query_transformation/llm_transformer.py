"""LLM-based query transformation for improved retrieval."""

from typing import Optional, List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


class LLMQueryTransformer:
    """LLM-based query transformer."""
    
    def __init__(self, 
                 model_name: str = "google/flan-t5-base",
                 device: str = "cpu",
                 strategy: str = "expansion"):
        """
        Initialize query transformer.
        
        Args:
            model_name: Name of LLM model
            device: Device to use ('cpu' or 'cuda')
            strategy: Transformation strategy ('expansion', 'rewriting', 'hyde')
        """
        self.model_name = model_name
        self.device = device
        self.strategy = strategy
        
        print(f"Loading query transformation model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    
    def transform(self, query: str, max_length: int = 128) -> str:
        """
        Transform query using selected strategy.
        
        Args:
            query: Original query
            max_length: Maximum length of generated text
            
        Returns:
            Transformed query
        """
        if self.strategy == "expansion":
            return self._expand_query(query, max_length)
        elif self.strategy == "rewriting":
            return self._rewrite_query(query, max_length)
        elif self.strategy == "hyde":
            return self._generate_hypothetical_document(query, max_length)
        else:
            # Default: return original query
            return query
    
    def _expand_query(self, query: str, max_length: int) -> str:
        """
        Expand query with related terms.
        
        Args:
            query: Original query
            max_length: Maximum length
            
        Returns:
            Expanded query
        """
        prompt = f"Expand this search query with related terms and synonyms: {query}"
        return self._generate(prompt, max_length)
    
    def _rewrite_query(self, query: str, max_length: int) -> str:
        """
        Rewrite query for better retrieval.
        
        Args:
            query: Original query
            max_length: Maximum length
            
        Returns:
            Rewritten query
        """
        prompt = f"Rewrite this question to be more specific and detailed: {query}"
        return self._generate(prompt, max_length)
    
    def _generate_hypothetical_document(self, query: str, max_length: int) -> str:
        """
        Generate hypothetical document (HyDE approach).
        
        Args:
            query: Original query
            max_length: Maximum length
            
        Returns:
            Hypothetical document
        """
        prompt = f"Write a detailed answer to this question: {query}"
        return self._generate(prompt, max_length * 2)  # Longer for document generation
    
    def _generate(self, prompt: str, max_length: int) -> str:
        """
        Generate text using LLM.
        
        Args:
            prompt: Input prompt
            max_length: Maximum length
            
        Returns:
            Generated text
        """
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4,
                early_stopping=True,
                temperature=0.7
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text


class SimpleQueryTransformer:
    """Simple rule-based query transformer (fallback)."""
    
    def __init__(self, strategy: str = "expansion"):
        """
        Initialize simple transformer.
        
        Args:
            strategy: Transformation strategy
        """
        self.strategy = strategy
    
    def transform(self, query: str, max_length: int = 128) -> str:
        """
        Simple query transformation.
        
        Args:
            query: Original query
            max_length: Not used in simple transformer
            
        Returns:
            Transformed query (currently just returns original)
        """
        # Simple expansion: just return the original query
        # In production, could add simple heuristics
        return query


if __name__ == "__main__":
    print("Query transformation module loaded successfully!")
