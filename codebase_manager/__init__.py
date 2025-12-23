"""
GCC Codebase Manager - Meta-Layer for AI Development
=====================================================
A Git-Context-Controller memory system that helps future LLMs understand
and work with the Reflections codebase.

This is a STANDALONE meta-layer that does NOT modify any existing app code.
It lives in .agent/codebase_manager/ and is read by AI assistants.

Components:
- GCCController: Commit/branch/revert for cognitive state
- RepoMapGenerator: AST parsing for compressed codebase view
- DependencyAnalyzer: Import graph for impact analysis
- TrajectoryCache: Experience reuse for recurring patterns
- EmbeddingManager: BAAI BGE embeddings for semantic search
"""

from .gcc_controller import GCCController
from .repo_map_generator import RepoMapGenerator, FileSignature
from .dependency_analyzer import DependencyAnalyzer
from .trajectory_cache import TrajectoryCache, Trajectory
from .embedding_manager import EmbeddingManager, KeywordMatcher, get_retriever

__all__ = [
    "GCCController",
    "RepoMapGenerator", 
    "FileSignature",
    "DependencyAnalyzer",
    "TrajectoryCache",
    "Trajectory",
    "EmbeddingManager",
    "KeywordMatcher",
    "get_retriever",
]
