"""
Dependency Analyzer - Import Graph for Impact Analysis
=======================================================
Builds a graph of module dependencies to answer:
"If I change file X, what other files might break?"

Usage:
    python -m .agent.codebase_manager.dependency_analyzer --query graph_schema.py
"""

import ast
import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional
from pathlib import Path


@dataclass
class DependencyInfo:
    """Dependency information for a single file."""
    filepath: str
    imports: List[str] = field(default_factory=list)  # What this file imports
    imported_by: List[str] = field(default_factory=list)  # What imports this file


class DependencyAnalyzer:
    """Builds and queries import dependency graph for impact analysis."""
    
    def __init__(self, root_dir: str):
        """
        Initialize dependency analyzer.
        
        Args:
            root_dir: Root directory of the codebase
        """
        self.root_dir = Path(root_dir)
        self.dependencies: Dict[str, DependencyInfo] = {}
        self._module_to_file: Dict[str, str] = {}  # Maps module names to file paths
    
    def _get_module_name(self, filepath: Path) -> str:
        """Convert file path to module name."""
        rel_path = filepath.relative_to(self.root_dir)
        # Remove .py extension and convert path separators to dots
        module = str(rel_path).replace('.py', '').replace('\\', '.').replace('/', '.')
        return module
    
    def _resolve_import(self, import_name: str) -> Optional[str]:
        """Resolve an import name to a local file path, if it exists."""
        # Try direct module resolution
        if import_name in self._module_to_file:
            return self._module_to_file[import_name]
        
        # Try parent module (e.g., "tracking_schema.TargetGoal" -> "tracking_schema")
        parts = import_name.split('.')
        for i in range(len(parts), 0, -1):
            partial = '.'.join(parts[:i])
            if partial in self._module_to_file:
                return self._module_to_file[partial]
        
        return None  # External dependency
    
    def build_graph(self) -> Dict[str, DependencyInfo]:
        """Scan codebase and build dependency graph."""
        self.dependencies = {}
        self._module_to_file = {}
        
        # First pass: map all module names to file paths
        for filepath in self.root_dir.rglob("*.py"):
            rel_path = str(filepath.relative_to(self.root_dir))
            
            # Skip non-source directories
            if any(skip in rel_path for skip in ["__pycache__", ".git", ".agent", "tests", ".venv", "gcc-temp"]):
                continue
            
            module_name = self._get_module_name(filepath)
            self._module_to_file[module_name] = rel_path
            
            # Also map just the filename without extension
            base_name = filepath.stem
            if base_name not in self._module_to_file:
                self._module_to_file[base_name] = rel_path
            
            self.dependencies[rel_path] = DependencyInfo(filepath=rel_path)
        
        # Second pass: extract imports and build edges
        for filepath in self.root_dir.rglob("*.py"):
            rel_path = str(filepath.relative_to(self.root_dir))
            
            if rel_path not in self.dependencies:
                continue
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    source = f.read()
                
                tree = ast.parse(source)
                
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self._add_dependency(rel_path, alias.name)
                    
                    elif isinstance(node, ast.ImportFrom):
                        if node.module:
                            self._add_dependency(rel_path, node.module)
                            # Also track specific imports
                            for alias in node.names:
                                self._add_dependency(rel_path, f"{node.module}.{alias.name}")
            
            except (SyntaxError, UnicodeDecodeError):
                pass
        
        return self.dependencies
    
    def _add_dependency(self, source_file: str, import_name: str) -> None:
        """Add a dependency edge if it points to a local file."""
        target_file = self._resolve_import(import_name)
        
        if target_file and target_file != source_file:
            # source_file imports target_file
            if target_file not in self.dependencies[source_file].imports:
                self.dependencies[source_file].imports.append(target_file)
            
            # target_file is imported by source_file
            if target_file in self.dependencies:
                if source_file not in self.dependencies[target_file].imported_by:
                    self.dependencies[target_file].imported_by.append(source_file)
    
    def impact_analysis(self, changed_file: str) -> List[str]:
        """
        Find all files that might break if changed_file is modified.
        
        Returns:
            List of file paths that depend on (import from) changed_file
        """
        if not self.dependencies:
            self.build_graph()
        
        # Normalize the file path
        if not changed_file.endswith('.py'):
            changed_file = changed_file + '.py'
        
        # Find the file in our graph
        target = None
        for path in self.dependencies:
            if path == changed_file or path.endswith(changed_file):
                target = path
                break
        
        if not target:
            return []
        
        # BFS to find all files that depend on this one (transitive)
        affected = set()
        queue = list(self.dependencies[target].imported_by)
        
        while queue:
            current = queue.pop(0)
            if current not in affected:
                affected.add(current)
                # Also add files that import the files that import target
                if current in self.dependencies:
                    for dep in self.dependencies[current].imported_by:
                        if dep not in affected:
                            queue.append(dep)
        
        return sorted(list(affected))
    
    def get_dependencies(self, filepath: str) -> List[str]:
        """Get files that this file depends on (imports)."""
        if not self.dependencies:
            self.build_graph()
        
        for path, info in self.dependencies.items():
            if path == filepath or path.endswith(filepath):
                return info.imports
        
        return []
    
    def save_graph(self, output_path: str) -> None:
        """Save dependency graph to JSON."""
        if not self.dependencies:
            self.build_graph()
        
        data = {path: {"imports": info.imports, "imported_by": info.imported_by}
                for path, info in self.dependencies.items()}
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"Dependency graph saved to {output_path}")
    
    def format_for_prompt(self, focus_file: Optional[str] = None) -> str:
        """Format dependency info for LLM context."""
        if not self.dependencies:
            self.build_graph()
        
        lines = ["# Dependency Graph", ""]
        
        if focus_file:
            # Focus on a specific file
            impacted = self.impact_analysis(focus_file)
            deps = self.get_dependencies(focus_file)
            
            lines.append(f"## Impact Analysis: {focus_file}")
            lines.append(f"**Imports**: {', '.join(deps) if deps else 'None'}")
            lines.append(f"**Would break if changed**: {', '.join(impacted) if impacted else 'None'}")
        else:
            # Show high-level overview
            for path, info in sorted(self.dependencies.items()):
                if info.imported_by:
                    lines.append(f"- **{path}** ← imported by {len(info.imported_by)} files")
        
        return '\n'.join(lines)


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    script_dir = Path(__file__).parent
    root_dir = Path.cwd()
    
    analyzer = DependencyAnalyzer(str(root_dir))
    analyzer.build_graph()
    
    # Save to state directory
    state_dir = script_dir / "state"
    state_dir.mkdir(exist_ok=True)
    
    output_path = state_dir / "dependency_graph.json"
    analyzer.save_graph(str(output_path))
    
    # Handle --query argument
    if len(sys.argv) > 2 and sys.argv[1] == "--query":
        query_file = sys.argv[2]
        print(f"\n{'='*50}")
        print(f"Impact Analysis: {query_file}")
        print('='*50)
        
        impacted = analyzer.impact_analysis(query_file)
        if impacted:
            print("Files that would be affected:")
            for f in impacted:
                print(f"  - {f}")
        else:
            print("No local files depend on this file.")
        
        deps = analyzer.get_dependencies(query_file)
        if deps:
            print("\nThis file depends on:")
            for f in deps:
                print(f"  - {f}")
    else:
        print("\nUsage: python dependency_analyzer.py --query <filename>")
        print("\nExample: python dependency_analyzer.py --query graph_schema.py")
