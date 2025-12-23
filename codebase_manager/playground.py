"""
GCC Codebase Manager - Interactive Playground
==============================================
Run this script interactively to explore the GCC system!

Usage:
    python playground.py

Or run specific demos:
    python playground.py repo_map
    python playground.py deps
    python playground.py gcc
    python playground.py trajectories
    python playground.py embeddings
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import codebase_manager
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent))

from codebase_manager import (
    RepoMapGenerator,
    DependencyAnalyzer, 
    GCCController,
    TrajectoryCache,
    EmbeddingManager
)

# Paths
ROOT_DIR = script_dir.parent.parent  # Reflections root
STATE_DIR = script_dir / "state"

def divider(title: str):
    """Print a section divider."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60 + "\n")


def demo_repo_map():
    """Demo: Repo Map Generator - See your codebase structure."""
    divider("REPO MAP GENERATOR")
    
    print("This tool parses Python files and extracts signatures.")
    print("It creates a 'skeleton' of your codebase for LLM context.\n")
    
    gen = RepoMapGenerator(str(ROOT_DIR))
    repo_map = gen.generate_map()
    
    print(f"[FILES] Found {len(repo_map)} Python files\n")
    
    # Show a summary
    for filepath, sig in list(repo_map.items())[:5]:
        print(f"  {filepath} ({sig.line_count} lines)")
        for cls in sig.classes[:2]:
            print(f"    - class {cls.name}: {len(cls.methods)} methods")
        for func in sig.functions[:2]:
            print(f"    - def {func.name}()")
    
    print("\n[PROMPT] Prompt-ready format (truncated):")
    print("-" * 40)
    prompt_text = gen.format_for_prompt(max_tokens=500)
    print(prompt_text[:800] + "\n...")
    
    print("\n[TRY IT]")
    print("  gen = RepoMapGenerator('.')")
    print("  gen.generate_map()")
    print("  print(gen.format_for_prompt())")


def demo_dependencies():
    """Demo: Dependency Analyzer - See what breaks when you change files."""
    divider("DEPENDENCY ANALYZER")
    
    print("This tool builds an import graph to answer:")
    print("  'If I change file X, what other files might break?'\n")
    
    analyzer = DependencyAnalyzer(str(ROOT_DIR))
    analyzer.build_graph()
    
    # Show most imported files
    print("[STATS] Most imported files:")
    import_counts = []
    for path, info in analyzer.dependencies.items():
        if info.imported_by:
            import_counts.append((path, len(info.imported_by)))
    
    import_counts.sort(key=lambda x: x[1], reverse=True)
    for path, count in import_counts[:5]:
        print(f"  {path}: imported by {count} files")
    
    # Demo impact analysis
    print("\n[IMPACT] Impact Analysis Demo:")
    test_file = "graph_schema.py"
    impacted = analyzer.impact_analysis(test_file)
    print(f"  If you change '{test_file}', these files might break:")
    for f in impacted:
        print(f"    - {f}")
    
    print("\n[TRY IT]")
    print("  analyzer = DependencyAnalyzer('.')")
    print("  analyzer.build_graph()")
    print("  analyzer.impact_analysis('context_manager.py')")


def demo_gcc():
    """Demo: GCC Controller - Version control for cognitive state."""
    divider("GCC CONTROLLER")
    
    print("This tool provides Git-like version control for LLM cognitive state.")
    print("  - commit(): Save a milestone")
    print("  - branch(): Create experimental path")
    print("  - revert(): Undo failed experiments\n")
    
    gcc = GCCController(str(STATE_DIR))
    
    print(f"[BRANCH] Current branch: {gcc.current_branch}")
    print(f"[HEAD] Head commit: {gcc.head_commit or 'initial'}")
    
    # Show current state
    print("\n[STATE] Current state:")
    state = gcc.branches.get(gcc.current_branch)
    if state:
        print(f"  Goals: {state.goals[:3]}")
        print(f"  Open loops: {state.open_loops[:3]}")
    
    # Show recent commits
    print("\n[COMMITS] Recent commits:")
    for commit in gcc.commits[-3:]:
        print(f"  [{commit.id}] {commit.message} (branch: {commit.branch})")
    
    print("\n[TRY IT]")
    print("  gcc.commit('Implemented feature X', goals=['Complete Y'])")
    print("  gcc.branch('experiment/new-approach')")
    print("  gcc.revert('main')  # If experiment fails")
    print("  gcc.add_memo('decision', 'Chose approach A because...')")
    
    # Interactive demo
    print("\n[INTERACTIVE]")
    user_input = input("  Enter a commit message (or press Enter to skip): ").strip()
    if user_input:
        commit_id = gcc.commit(user_input)
        print(f"  [OK] Committed: {commit_id}")


def demo_trajectories():
    """Demo: Trajectory Cache - Remember successful solutions."""
    divider("TRAJECTORY CACHE")
    
    print("This tool stores successful problem-solving patterns.")
    print("When you encounter a similar problem, it retrieves past solutions.\n")
    
    cache = TrajectoryCache(str(STATE_DIR / "trajectories.jsonl"))
    stats = cache.stats()
    
    print(f"[STATS] Current stats:")
    print(f"  Total trajectories: {stats['total']}")
    print(f"  Embeddings available: {stats['embeddings_available']}")
    print(f"  By type: {stats['by_type']}")
    
    # Show existing trajectories
    if cache.trajectories:
        print("\n[STORED] Stored trajectories:")
        for traj in cache.trajectories[-3:]:
            print(f"  [{traj.id}] {traj.trigger_type}: {traj.trigger[:50]}...")
    
    print("\n[TRY IT]")
    print("  cache.add_trajectory(")
    print("      trigger='FileNotFoundError when loading config',")
    print("      strategy='Check if file exists, create default if missing',")
    print("      outcome='SUCCESS'")
    print("  )")
    print("  cache.find_similar('Config file not found error')")
    
    # Interactive demo
    print("\n[INTERACTIVE]")
    print("  Let's add a trajectory! (or press Enter to skip each)")
    
    trigger = input("  Trigger (problem description): ").strip()
    if trigger:
        strategy = input("  Strategy (how you solved it): ").strip() or "No strategy provided"
        outcome = input("  Outcome (SUCCESS/FAILURE + result): ").strip() or "SUCCESS"
        
        traj_id = cache.add_trajectory(trigger, strategy, outcome)
        print(f"  [OK] Added trajectory: {traj_id}")
        
        # Test similarity search
        print("\n  [SEARCH] Testing similarity search...")
        similar = cache.find_similar(trigger)
        if similar:
            print(f"  Found {len(similar)} similar trajectories!")


def demo_embeddings():
    """Demo: Embedding Manager - Semantic search capabilities."""
    divider("EMBEDDING MANAGER")
    
    print("This tool provides semantic similarity search using BAAI BGE.")
    print("It understands meaning, not just keywords.\n")
    
    embedder = EmbeddingManager()
    
    print(f"[STATS] Embeddings available: {embedder.is_available}")
    
    if not embedder.is_available:
        print("  [WARN] Install sentence-transformers: pip install sentence-transformers")
        return
    
    print("\n[SEARCH] Semantic Search Demo:")
    
    passages = [
        "ImportError: No module named 'pandas'",
        "TypeError: NoneType object has no attribute 'split'",
        "FileNotFoundError: Config file not found",
        "How to install Python packages using pip",
        "Memory error when loading large dataset"
    ]
    
    print("  Passages:")
    for i, p in enumerate(passages):
        print(f"    [{i}] {p}")
    
    query = input("\n  Enter a search query (or press Enter for default): ").strip()
    if not query:
        query = "Cannot import numpy library"
    
    print(f"\n  Query: '{query}'")
    print("  Loading model and searching...")
    
    results = embedder.find_most_similar(query, passages, top_k=3)
    
    print("\n  Results (by semantic similarity):")
    for r in results:
        print(f"    [{r['score']:.3f}] {r['text']}")


def main():
    """Main entry point."""
    demos = {
        'repo_map': demo_repo_map,
        'deps': demo_dependencies,
        'gcc': demo_gcc,
        'trajectories': demo_trajectories,
        'embeddings': demo_embeddings,
    }
    
    if len(sys.argv) > 1:
        demo_name = sys.argv[1]
        if demo_name in demos:
            demos[demo_name]()
            return
        else:
            print(f"Unknown demo: {demo_name}")
            print(f"Available: {list(demos.keys())}")
            return
    
    # Run all demos
    print("\n" + "=" * 60)
    print("  GCC CODEBASE MANAGER - INTERACTIVE PLAYGROUND")
    print("=" * 60)
    
    print("\nThis playground lets you explore all components interactively.")
    print("Press Enter to continue through each demo, or Ctrl+C to exit.\n")
    
    input("Press Enter to start...")
    
    for name, demo_func in demos.items():
        try:
            demo_func()
            print("\n" + "-" * 60)
            input("Press Enter for next demo...")
        except KeyboardInterrupt:
            print("\n\nExiting playground. Happy coding!")
            break
    
    print("\n[DONE] Playground complete! Feel free to run again with specific demos:")
    print("  python playground.py repo_map")
    print("  python playground.py deps")
    print("  python playground.py gcc")
    print("  python playground.py trajectories")
    print("  python playground.py embeddings")


if __name__ == "__main__":
    main()
