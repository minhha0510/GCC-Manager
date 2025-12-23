# GCC Codebase Manager

A **Git-Context-Controller (GCC)** memory system that helps LLM coding assistants maintain persistent context about your codebase.

## Features

| Component | Purpose |
|-----------|---------|
| **RepoMapGenerator** | Parse Python AST to create compressed codebase signatures |
| **DependencyAnalyzer** | Build import graph for "what breaks if X changes?" analysis |
| **GCCController** | Git-like commit/branch/revert for cognitive state |
| **TrajectoryCache** | Store successful problem-solving patterns with semantic search |
| **EmbeddingManager** | BAAI BGE embeddings for similarity search |

## Installation

1. Copy `.agent/codebase_manager/` to your project:
```bash
git clone https://github.com/YOUR_USERNAME/gcc-codebase-manager.git
cp -r gcc-codebase-manager/codebase_manager .agent/codebase_manager
```

2. Install dependencies:
```bash
pip install sentence-transformers  # Optional, for semantic search
```

## Quick Start

```python
import sys
sys.path.insert(0, '.agent')
from codebase_manager import RepoMapGenerator, DependencyAnalyzer, GCCController, TrajectoryCache

# 1. Get codebase overview
gen = RepoMapGenerator('.')
print(gen.format_for_prompt())

# 2. Check impact before changes
analyzer = DependencyAnalyzer('.')
analyzer.build_graph()
print(analyzer.impact_analysis('my_module.py'))

# 3. Record successful solutions
cache = TrajectoryCache('.agent/codebase_manager/state/trajectories.jsonl')
cache.add_trajectory(
    trigger="ImportError: No module named 'xyz'",
    strategy="pip install xyz",
    outcome="SUCCESS"
)

# 4. Commit cognitive state
gcc = GCCController('.agent/codebase_manager/state')
gcc.commit("Completed feature X", goals=["Next goal"])
```

## Interactive Playground

```bash
python .agent/codebase_manager/playground.py
```

Or run specific demos:
```bash
python playground.py repo_map      # Codebase structure
python playground.py deps          # Impact analysis
python playground.py gcc           # Commit/branch/revert
python playground.py trajectories  # Experience reuse
python playground.py embeddings    # Semantic search
```

## For LLM Assistants

Create `.agent/workflows/gcc-codebase-manager.md` and future LLM sessions can use `/gcc-codebase-manager` to load the workflow.

## State Files

Generated in `.agent/codebase_manager/state/`:
- `repo_map.json` - Codebase signatures
- `dependency_graph.json` - Import graph
- `main.md` - Roadmap (human-readable)
- `trajectories.jsonl` - Problem-solving patterns
- `memory/` - Technical memos

## Requirements

- Python 3.8+
- `sentence-transformers` (optional, for embeddings)
- No changes to your existing codebase

## License

MIT
