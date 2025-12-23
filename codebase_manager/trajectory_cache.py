"""
Trajectory Cache - Experience Reuse for Recurring Patterns
===========================================================
Stores successful problem-solving trajectories for future retrieval.
When similar problems arise, the agent can retrieve past strategies.

Features:
- Hybrid search: Semantic (BGE embeddings) + Lexical (keyword matching)
- Graceful fallback: Uses keyword matching if embeddings not available
- Persistent storage: JSONL for trajectories, NPY for embeddings

Concepts:
- Trajectory: A recorded sequence of (trigger → strategy → outcome)
- Trigger: Error message, stack trace, or problem description
- Strategy: The steps taken to solve the problem
- Outcome: Success/failure + result summary

Usage:
    cache = TrajectoryCache(storage_path)
    cache.add_trajectory(
        trigger="ImportError: No module named 'xyz'",
        strategy="1. Check if installed 2. pip install xyz 3. Verify import",
        outcome="SUCCESS: Module now imports correctly"
    )
    
    # Later, when similar error occurs:
    similar = cache.find_similar("ImportError: No module named 'abc'")
"""

import os
import json
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import hashlib
import re


@dataclass
class Trajectory:
    """A recorded problem-solving trajectory."""
    id: str
    trigger: str           # Error message or problem description
    trigger_type: str      # Category: "error", "bug", "feature", "refactor"
    strategy: str          # Sequence of steps taken
    outcome: str           # SUCCESS/FAILURE + result
    files_involved: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    keywords: List[str] = field(default_factory=list)
    # Note: embeddings stored separately for efficiency
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Trajectory':
        return cls(**data)
    
    def get_searchable_text(self) -> str:
        """Combine trigger and strategy for embedding."""
        return f"{self.trigger} | {self.strategy}"


class TrajectoryCache:
    """
    Stores and retrieves successful problem-solving trajectories.
    
    Uses hybrid search:
    - Semantic: BAAI BGE embeddings (if available)
    - Lexical: Keyword matching (fallback)
    
    Search modes:
    - "hybrid": Combine semantic + lexical scores (default)
    - "semantic": Pure embedding similarity
    - "lexical": Pure keyword matching
    """
    
    TRIGGER_TYPES = ["error", "bug", "feature", "refactor", "question", "other"]
    
    def __init__(self, storage_path: str, use_embeddings: bool = True):
        """
        Initialize trajectory cache.
        
        Args:
            storage_path: Path to JSONL file for storing trajectories
            use_embeddings: Whether to use BGE embeddings (if available)
        """
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Embeddings file (same name with .npy extension)
        self.embeddings_path = self.storage_path.with_suffix('.npy')
        self.embeddings_index_path = self.storage_path.with_suffix('.idx.json')
        
        self.trajectories: List[Trajectory] = []
        self._embeddings: Optional[np.ndarray] = None
        self._embedding_ids: List[str] = []
        
        # Initialize embedding manager
        self._embedder = None
        self._use_embeddings = use_embeddings
        
        self._load()
    
    @property
    def embedder(self):
        """Lazy load embedding manager."""
        if self._embedder is None and self._use_embeddings:
            try:
                from .embedding_manager import EmbeddingManager
                self._embedder = EmbeddingManager()
                if not self._embedder.is_available:
                    print("[Trajectory] Embeddings not available, using keyword matching")
                    self._embedder = None
            except ImportError:
                print("[Trajectory] Could not import embedding_manager")
                self._embedder = None
        return self._embedder
    
    @property
    def embeddings_available(self) -> bool:
        """Check if embeddings are available."""
        return self.embedder is not None and self.embedder.is_available
    
    def _generate_id(self, trigger: str) -> str:
        """Generate unique ID for a trajectory."""
        content = f"{trigger}{datetime.now().isoformat()}"
        return hashlib.sha1(content.encode()).hexdigest()[:12]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text for matching."""
        text = text.lower()
        words = re.findall(r'[a-z_][a-z0-9_]*', text)
        
        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'must', 'to', 'of', 'in',
            'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'it',
            'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she',
            'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our'
        }
        
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        # Extract error-like patterns
        error_patterns = re.findall(
            r'[A-Z][a-z]+Error|[A-Z][a-z]+Exception|[A-Z][a-z]+Warning', 
            text
        )
        keywords.extend([p.lower() for p in error_patterns])
        
        return list(set(keywords))
    
    def _detect_trigger_type(self, trigger: str) -> str:
        """Auto-detect the trigger type from content."""
        trigger_lower = trigger.lower()
        
        if any(kw in trigger_lower for kw in ['error', 'exception', 'traceback', 'failed']):
            return "error"
        elif any(kw in trigger_lower for kw in ['bug', 'incorrect', 'wrong', 'unexpected']):
            return "bug"
        elif any(kw in trigger_lower for kw in ['add', 'implement', 'create', 'new feature']):
            return "feature"
        elif any(kw in trigger_lower for kw in ['refactor', 'clean', 'reorganize', 'restructure']):
            return "refactor"
        elif any(kw in trigger_lower for kw in ['how', 'why', 'what', '?']):
            return "question"
        else:
            return "other"
    
    def _load(self) -> None:
        """Load trajectories and embeddings from disk."""
        self.trajectories = []
        self._embeddings = None
        self._embedding_ids = []
        
        # Load trajectories
        if self.storage_path.exists():
            try:
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            data = json.loads(line)
                            self.trajectories.append(Trajectory.from_dict(data))
            except (json.JSONDecodeError, IOError) as e:
                print(f"Warning: Could not load trajectories: {e}")
        
        # Load embeddings
        if self.embeddings_path.exists() and self.embeddings_index_path.exists():
            try:
                self._embeddings = np.load(str(self.embeddings_path))
                with open(self.embeddings_index_path, 'r') as f:
                    self._embedding_ids = json.load(f)
            except Exception as e:
                print(f"Warning: Could not load embeddings: {e}")
    
    def _save(self) -> None:
        """Save all trajectories to JSONL file."""
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            for traj in self.trajectories:
                f.write(json.dumps(traj.to_dict()) + '\n')
    
    def _save_embeddings(self) -> None:
        """Save embeddings to disk."""
        if self._embeddings is not None and len(self._embedding_ids) > 0:
            np.save(str(self.embeddings_path), self._embeddings)
            with open(self.embeddings_index_path, 'w') as f:
                json.dump(self._embedding_ids, f)
    
    def _compute_embedding(self, text: str) -> Optional[np.ndarray]:
        """Compute embedding for a single text."""
        if not self.embeddings_available:
            return None
        
        try:
            return self.embedder.embed_passages([text])[0]
        except Exception as e:
            print(f"Warning: Could not compute embedding: {e}")
            return None
    
    def add_trajectory(self, trigger: str, strategy: str, outcome: str,
                       trigger_type: str = None, files: List[str] = None) -> str:
        """
        Add a new trajectory to the cache.
        
        Args:
            trigger: The problem description or error message
            strategy: The steps taken to solve it
            outcome: The result (SUCCESS/FAILURE + details)
            trigger_type: Optional category (auto-detected if not provided)
            files: Optional list of files involved
        
        Returns:
            The trajectory ID
        """
        traj_id = self._generate_id(trigger)
        
        traj = Trajectory(
            id=traj_id,
            trigger=trigger,
            trigger_type=trigger_type or self._detect_trigger_type(trigger),
            strategy=strategy,
            outcome=outcome,
            files_involved=files or [],
            keywords=self._extract_keywords(trigger + " " + strategy)
        )
        
        self.trajectories.append(traj)
        self._save()
        
        # Compute and store embedding
        if self.embeddings_available:
            emb = self._compute_embedding(traj.get_searchable_text())
            if emb is not None:
                if self._embeddings is None:
                    self._embeddings = emb.reshape(1, -1)
                else:
                    self._embeddings = np.vstack([self._embeddings, emb])
                self._embedding_ids.append(traj_id)
                self._save_embeddings()
        
        print(f"[Trajectory] Saved: {traj_id} - {trigger[:50]}...")
        return traj_id
    
    def _lexical_search(self, problem: str, trigger_type: str = None) -> List[Tuple[float, Trajectory]]:
        """Keyword-based search."""
        problem_keywords = set(self._extract_keywords(problem))
        
        if not problem_keywords:
            return []
        
        scored = []
        for traj in self.trajectories:
            if trigger_type and traj.trigger_type != trigger_type:
                continue
            
            traj_keywords = set(traj.keywords)
            overlap = len(problem_keywords & traj_keywords)
            union = len(problem_keywords | traj_keywords)
            
            if union > 0:
                score = overlap / union
                if score > 0.05:  # Lower threshold for lexical
                    scored.append((score, traj))
        
        return scored
    
    def _semantic_search(self, problem: str, trigger_type: str = None) -> List[Tuple[float, Trajectory]]:
        """Embedding-based semantic search."""
        if not self.embeddings_available or self._embeddings is None:
            return []
        
        # Get query embedding
        try:
            query_emb = self.embedder.embed_query(problem)
        except Exception as e:
            print(f"Warning: Semantic search failed: {e}")
            return []
        
        # Compute similarities
        scores = np.dot(self._embeddings, query_emb)
        
        # Map back to trajectories
        id_to_traj = {t.id: t for t in self.trajectories}
        scored = []
        
        for i, traj_id in enumerate(self._embedding_ids):
            if traj_id not in id_to_traj:
                continue
            
            traj = id_to_traj[traj_id]
            
            if trigger_type and traj.trigger_type != trigger_type:
                continue
            
            score = float(scores[i])
            if score > 0.3:  # Semantic threshold
                scored.append((score, traj))
        
        return scored
    
    def find_similar(self, problem: str, top_k: int = 3, 
                     trigger_type: str = None,
                     mode: str = "hybrid") -> List[Trajectory]:
        """
        Find trajectories similar to the given problem.
        
        Args:
            problem: The current problem description
            top_k: Number of results to return
            trigger_type: Optional filter by type
            mode: Search mode - "hybrid", "semantic", or "lexical"
        
        Returns:
            List of similar trajectories, sorted by relevance
        """
        if not self.trajectories:
            return []
        
        if mode == "semantic" and self.embeddings_available:
            scored = self._semantic_search(problem, trigger_type)
        elif mode == "lexical" or not self.embeddings_available:
            scored = self._lexical_search(problem, trigger_type)
        else:  # hybrid
            # Combine both with weighted average
            semantic = self._semantic_search(problem, trigger_type)
            lexical = self._lexical_search(problem, trigger_type)
            
            # Merge scores (semantic weighted higher)
            scores_by_id = {}
            for score, traj in semantic:
                scores_by_id[traj.id] = {'semantic': score, 'traj': traj}
            
            for score, traj in lexical:
                if traj.id in scores_by_id:
                    scores_by_id[traj.id]['lexical'] = score
                else:
                    scores_by_id[traj.id] = {'lexical': score, 'traj': traj}
            
            # Compute hybrid score: 0.7 * semantic + 0.3 * lexical
            scored = []
            for info in scores_by_id.values():
                sem = info.get('semantic', 0)
                lex = info.get('lexical', 0)
                hybrid_score = 0.7 * sem + 0.3 * lex
                if hybrid_score > 0.1:
                    scored.append((hybrid_score, info['traj']))
        
        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        
        return [traj for score, traj in scored[:top_k]]
    
    def rebuild_embeddings(self) -> int:
        """
        Rebuild all embeddings from scratch.
        
        Useful after model upgrade or if embeddings get corrupted.
        
        Returns:
            Number of trajectories embedded
        """
        if not self.embeddings_available:
            print("[Trajectory] Embeddings not available")
            return 0
        
        print("[Trajectory] Rebuilding embeddings...")
        
        texts = [t.get_searchable_text() for t in self.trajectories]
        ids = [t.id for t in self.trajectories]
        
        if not texts:
            return 0
        
        self._embeddings = self.embedder.embed_passages(texts, show_progress=True)
        self._embedding_ids = ids
        self._save_embeddings()
        
        print(f"[Trajectory] Rebuilt {len(ids)} embeddings")
        return len(ids)
    
    def get_by_id(self, traj_id: str) -> Optional[Trajectory]:
        """Get a trajectory by its ID."""
        for traj in self.trajectories:
            if traj.id == traj_id:
                return traj
        return None
    
    def get_by_type(self, trigger_type: str) -> List[Trajectory]:
        """Get all trajectories of a specific type."""
        return [t for t in self.trajectories if t.trigger_type == trigger_type]
    
    def format_for_prompt(self, problem: str = None, top_k: int = 2,
                          mode: str = "hybrid") -> str:
        """
        Format relevant trajectories for LLM prompt injection.
        
        Args:
            problem: Optional current problem to find similar solutions
            top_k: Number of trajectories to include
            mode: Search mode - "hybrid", "semantic", or "lexical"
        
        Returns:
            Markdown-formatted trajectory context
        """
        lines = ["## Past Solutions (Experience Reuse)", ""]
        
        if problem:
            similar = self.find_similar(problem, top_k=top_k, mode=mode)
            if similar:
                for traj in similar:
                    lines.append(f"### Similar: {traj.trigger[:60]}...")
                    lines.append(f"**Type**: {traj.trigger_type}")
                    lines.append(f"**Strategy**: {traj.strategy[:200]}...")
                    lines.append(f"**Outcome**: {traj.outcome[:100]}")
                    lines.append("")
            else:
                lines.append("_No similar past solutions found._")
        else:
            recent = self.trajectories[-top_k:][::-1]
            if recent:
                for traj in recent:
                    lines.append(f"- `{traj.id}` ({traj.trigger_type}): {traj.trigger[:50]}...")
            else:
                lines.append("_No trajectories recorded yet._")
        
        return '\n'.join(lines)
    
    def stats(self) -> Dict[str, Any]:
        """Get statistics about the trajectory cache."""
        type_counts = {}
        for traj in self.trajectories:
            type_counts[traj.trigger_type] = type_counts.get(traj.trigger_type, 0) + 1
        
        return {
            "total": len(self.trajectories),
            "by_type": type_counts,
            "embeddings_available": self.embeddings_available,
            "embeddings_count": len(self._embedding_ids) if self._embedding_ids else 0
        }


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    script_dir = Path(__file__).parent
    state_dir = script_dir / "state"
    storage_path = state_dir / "trajectories.jsonl"
    
    cache = TrajectoryCache(str(storage_path))
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  trajectory_cache.py add <trigger> <strategy> <outcome>")
        print("  trajectory_cache.py find <problem> [--mode=hybrid|semantic|lexical]")
        print("  trajectory_cache.py rebuild  # Rebuild embeddings")
        print("  trajectory_cache.py stats")
        print()
        print("Example:")
        print('  trajectory_cache.py add "ImportError xyz" "pip install xyz" "SUCCESS"')
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "add" and len(sys.argv) >= 5:
        trigger = sys.argv[2]
        strategy = sys.argv[3]
        outcome = sys.argv[4]
        traj_id = cache.add_trajectory(trigger, strategy, outcome)
        print(f"Added trajectory: {traj_id}")
    
    elif command == "find" and len(sys.argv) > 2:
        # Parse mode if specified
        mode = "hybrid"
        args = sys.argv[2:]
        for arg in args:
            if arg.startswith("--mode="):
                mode = arg.split("=")[1]
                args.remove(arg)
                break
        
        problem = ' '.join(args)
        similar = cache.find_similar(problem, mode=mode)
        
        print(f"\nSearch mode: {mode}")
        print(f"Query: {problem}\n")
        
        if similar:
            print("Similar trajectories found:")
            for traj in similar:
                print(f"\n  ID: {traj.id}")
                print(f"  Trigger: {traj.trigger[:80]}")
                print(f"  Strategy: {traj.strategy[:100]}")
                print(f"  Outcome: {traj.outcome}")
        else:
            print("No similar trajectories found.")
    
    elif command == "rebuild":
        count = cache.rebuild_embeddings()
        print(f"Rebuilt embeddings for {count} trajectories")
    
    elif command == "stats":
        stats = cache.stats()
        print(f"Total trajectories: {stats['total']}")
        print(f"Embeddings available: {stats['embeddings_available']}")
        print(f"Embeddings count: {stats['embeddings_count']}")
        for ttype, count in stats['by_type'].items():
            print(f"  {ttype}: {count}")
    
    else:
        print(f"Unknown command or missing arguments: {command}")
