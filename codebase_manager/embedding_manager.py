"""
Embedding Manager - BAAI BGE Embeddings for Semantic Search
============================================================
Provides embedding-based semantic search using BAAI BGE models.
Supports both dense (semantic) and sparse (lexical) retrieval.

Model: BAAI/bge-large-en-v1.5 (or bge-base-en-v1.5 for lower memory)

Requirements:
    pip install sentence-transformers

Usage:
    embedder = EmbeddingManager()
    emb = embedder.embed("How to fix ImportError")
    similarity = embedder.similarity(emb1, emb2)
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""
    model_name: str = "BAAI/bge-base-en-v1.5"  # Smaller model, faster loading
    # Alternative: "BAAI/bge-large-en-v1.5" for better quality
    # Alternative: "BAAI/bge-m3" for multilingual + hybrid search
    device: str = "cpu"  # or "cuda" if GPU available
    normalize: bool = True
    max_length: int = 512


class EmbeddingManager:
    """
    Manages embeddings using BAAI BGE models via sentence-transformers.
    
    Features:
    - Lazy model loading (only loads when first used)
    - Caching of embeddings to disk
    - Efficient batch embedding
    - Cosine similarity search
    """
    
    def __init__(self, config: EmbeddingConfig = None, cache_dir: Optional[str] = None):
        """
        Initialize embedding manager.
        
        Args:
            config: Embedding configuration
            cache_dir: Optional directory for caching embeddings
        """
        self.config = config or EmbeddingConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model = None  # Lazy loading
        self._available = None
    
    @property
    def is_available(self) -> bool:
        """Check if sentence-transformers is installed."""
        if self._available is None:
            try:
                import sentence_transformers
                self._available = True
            except ImportError:
                self._available = False
        return self._available
    
    def _load_model(self):
        """Lazy load the embedding model."""
        if self._model is not None:
            return
        
        if not self.is_available:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
        
        from sentence_transformers import SentenceTransformer
        
        print(f"[Embeddings] Loading model: {self.config.model_name}...")
        self._model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device
        )
        print(f"[Embeddings] Model loaded on {self.config.device}")
    
    def embed(self, texts: Union[str, List[str]], 
              show_progress: bool = False) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts
            show_progress: Show progress bar for batch processing
        
        Returns:
            Numpy array of embeddings (n_texts x embedding_dim)
        """
        self._load_model()
        
        # Handle single text
        if isinstance(texts, str):
            texts = [texts]
        
        # BGE models work best with instruction prefix for queries
        # For passages/documents, use as-is
        # For queries, prefix with "Represent this sentence for searching relevant passages: "
        
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a query with BGE-specific instruction prefix.
        
        Use this for search queries to get better retrieval results.
        """
        # BGE instruction prefix for queries
        instruction = "Represent this sentence for searching relevant passages: "
        return self.embed(instruction + query)[0]
    
    def embed_passages(self, passages: List[str], 
                       show_progress: bool = False) -> np.ndarray:
        """
        Embed passages/documents without instruction prefix.
        
        Use this when indexing documents for later retrieval.
        """
        return self.embed(passages, show_progress=show_progress)
    
    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Assumes embeddings are already normalized (which is default).
        """
        # If normalized, dot product = cosine similarity
        return float(np.dot(emb1, emb2))
    
    def batch_similarity(self, query_emb: np.ndarray, 
                         passage_embs: np.ndarray) -> np.ndarray:
        """
        Compute similarities between query and all passages.
        
        Args:
            query_emb: Single query embedding (embedding_dim,)
            passage_embs: Passage embeddings (n_passages x embedding_dim)
        
        Returns:
            Array of similarity scores (n_passages,)
        """
        # Dot product for cosine similarity (assumes normalized)
        return np.dot(passage_embs, query_emb)
    
    def find_most_similar(self, query: str, passages: List[str], 
                          top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find most similar passages to a query.
        
        Args:
            query: The search query
            passages: List of passages to search
            top_k: Number of results to return
        
        Returns:
            List of dicts with 'index', 'text', 'score'
        """
        if not passages:
            return []
        
        # Embed query with instruction prefix
        query_emb = self.embed_query(query)
        
        # Embed passages
        passage_embs = self.embed_passages(passages)
        
        # Compute similarities
        scores = self.batch_similarity(query_emb, passage_embs)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'index': int(idx),
                'text': passages[idx],
                'score': float(scores[idx])
            })
        
        return results
    
    def save_embeddings(self, embeddings: np.ndarray, 
                        ids: List[str], filepath: str) -> None:
        """Save embeddings to disk for later use."""
        data = {
            'embeddings': embeddings.tolist(),
            'ids': ids,
            'model': self.config.model_name
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)
    
    def load_embeddings(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load embeddings from disk.
        
        Returns:
            Dict mapping IDs to embedding arrays
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        embeddings = np.array(data['embeddings'])
        ids = data['ids']
        
        return {id_: emb for id_, emb in zip(ids, embeddings)}


# Fallback for when sentence-transformers is not installed
class KeywordMatcher:
    """
    Simple keyword-based matching as fallback.
    
    Used when sentence-transformers is not available.
    """
    
    STOP_WORDS = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'to', 'of', 'in',
        'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'it',
        'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she',
        'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our'
    }
    
    def extract_keywords(self, text: str) -> set:
        """Extract keywords from text."""
        import re
        text = text.lower()
        words = re.findall(r'[a-z_][a-z0-9_]*', text)
        return {w for w in words if w not in self.STOP_WORDS and len(w) > 2}
    
    def jaccard_similarity(self, text1: str, text2: str) -> float:
        """Compute Jaccard similarity between two texts."""
        kw1 = self.extract_keywords(text1)
        kw2 = self.extract_keywords(text2)
        
        if not kw1 or not kw2:
            return 0.0
        
        intersection = len(kw1 & kw2)
        union = len(kw1 | kw2)
        
        return intersection / union if union > 0 else 0.0
    
    def find_most_similar(self, query: str, passages: List[str], 
                          top_k: int = 5) -> List[Dict[str, Any]]:
        """Find most similar passages using keyword matching."""
        scored = []
        for i, passage in enumerate(passages):
            score = self.jaccard_similarity(query, passage)
            if score > 0:
                scored.append({'index': i, 'text': passage, 'score': score})
        
        scored.sort(key=lambda x: x['score'], reverse=True)
        return scored[:top_k]


def get_retriever(prefer_embeddings: bool = True, 
                  config: EmbeddingConfig = None) -> Union[EmbeddingManager, KeywordMatcher]:
    """
    Factory function to get the best available retriever.
    
    Args:
        prefer_embeddings: If True, use embeddings if available
        config: Optional embedding configuration
    
    Returns:
        EmbeddingManager if available and preferred, else KeywordMatcher
    """
    if prefer_embeddings:
        embedder = EmbeddingManager(config=config)
        if embedder.is_available:
            return embedder
        else:
            print("[Embeddings] sentence-transformers not available, using keyword matching")
    
    return KeywordMatcher()


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    print("Testing embedding manager...")
    
    # Check availability
    embedder = EmbeddingManager()
    print(f"Embeddings available: {embedder.is_available}")
    
    if embedder.is_available and len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Test embedding
        texts = [
            "ImportError: No module named 'xyz'",
            "ModuleNotFoundError: No module named 'abc'",
            "TypeError: NoneType has no attribute 'split'",
            "How to fix package installation issues"
        ]
        
        query = "Cannot import module, getting import error"
        
        print(f"\nQuery: {query}")
        print("\nSearching...")
        
        results = embedder.find_most_similar(query, texts, top_k=3)
        
        print("\nResults:")
        for r in results:
            print(f"  [{r['score']:.3f}] {r['text']}")
    else:
        print("\nRun with --test to test embedding search")
        print("First, install: pip install sentence-transformers")
