"""
Repo Map Generator - AST-based Codebase Compression
====================================================
Parses Python files to extract signatures, creating a compressed
"skeleton" of the codebase that fits in LLM context windows.

Usage:
    python -m .agent.codebase_manager.repo_map_generator
"""

import ast
import os
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from pathlib import Path


@dataclass
class FunctionInfo:
    """Information about a function or method."""
    name: str
    args: List[str]
    docstring: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0


@dataclass
class ClassInfo:
    """Information about a class."""
    name: str
    bases: List[str]
    methods: List[FunctionInfo]
    docstring: Optional[str] = None
    line_start: int = 0
    line_end: int = 0


@dataclass
class FileSignature:
    """Compressed signature of a Python file."""
    filepath: str
    classes: List[ClassInfo] = field(default_factory=list)
    functions: List[FunctionInfo] = field(default_factory=list)
    globals: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    docstring: Optional[str] = None
    line_count: int = 0


class RepoMapGenerator:
    """Generates compressed repo maps from codebase AST."""
    
    DEFAULT_EXCLUDES = [
        "__pycache__", ".git", ".agent", "tests", "node_modules",
        ".venv", "venv", ".env", "*.pyc", "*.json", "*.html", "gcc-temp"
    ]
    
    def __init__(self, root_dir: str, exclude_patterns: Optional[List[str]] = None):
        """
        Initialize repo map generator.
        
        Args:
            root_dir: Root directory of the codebase
            exclude_patterns: Patterns to exclude (default: common non-code dirs)
        """
        self.root_dir = Path(root_dir)
        self.exclude = exclude_patterns or self.DEFAULT_EXCLUDES
        self._signatures: Dict[str, FileSignature] = {}
    
    def should_exclude(self, path: Path) -> bool:
        """Check if path should be excluded."""
        path_str = str(path)
        for pattern in self.exclude:
            if pattern in path_str:
                return True
        return False
    
    def parse_file(self, filepath: Path) -> Optional[FileSignature]:
        """Parse a single Python file and extract its signature."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                source = f.read()
            
            tree = ast.parse(source)
            rel_path = str(filepath.relative_to(self.root_dir))
            
            sig = FileSignature(
                filepath=rel_path,
                line_count=len(source.splitlines()),
                docstring=ast.get_docstring(tree)
            )
            
            for node in ast.walk(tree):
                # Extract imports
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        sig.imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    for alias in node.names:
                        sig.imports.append(f"{module}.{alias.name}")
            
            # Extract top-level classes and functions
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, ast.ClassDef):
                    sig.classes.append(self._parse_class(node))
                elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                    sig.functions.append(self._parse_function(node))
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            sig.globals.append(target.id)
            
            return sig
            
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"Warning: Could not parse {filepath}: {e}")
            return None
    
    def _parse_function(self, node: ast.FunctionDef) -> FunctionInfo:
        """Extract function information from AST node."""
        args = []
        for arg in node.args.args:
            args.append(arg.arg)
        
        decorators = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name):
                decorators.append(dec.id)
            elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name):
                decorators.append(dec.func.id)
        
        return FunctionInfo(
            name=node.name,
            args=args,
            docstring=ast.get_docstring(node),
            decorators=decorators,
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno
        )
    
    def _parse_class(self, node: ast.ClassDef) -> ClassInfo:
        """Extract class information from AST node."""
        bases = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(base.attr)
        
        methods = []
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(self._parse_function(child))
        
        return ClassInfo(
            name=node.name,
            bases=bases,
            methods=methods,
            docstring=ast.get_docstring(node),
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno
        )
    
    def generate_map(self) -> Dict[str, FileSignature]:
        """Parse all Python files and generate the repo map."""
        self._signatures = {}
        
        for filepath in self.root_dir.rglob("*.py"):
            if self.should_exclude(filepath):
                continue
            
            sig = self.parse_file(filepath)
            if sig:
                self._signatures[sig.filepath] = sig
        
        return self._signatures
    
    def save_map(self, output_path: str) -> None:
        """Save the repo map to JSON."""
        if not self._signatures:
            self.generate_map()
        
        # Convert dataclasses to dicts
        data = {}
        for path, sig in self._signatures.items():
            data[path] = asdict(sig)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"Repo map saved to {output_path}")
    
    def format_for_prompt(self, max_tokens: int = 2000) -> str:
        """
        Format repo map for LLM context window.
        
        Returns a compressed text representation suitable for prompt injection.
        """
        if not self._signatures:
            self.generate_map()
        
        lines = ["# Codebase Map", ""]
        
        for path, sig in sorted(self._signatures.items()):
            lines.append(f"## {path} ({sig.line_count} lines)")
            
            if sig.docstring:
                # First line of docstring only
                first_line = sig.docstring.split('\n')[0][:80]
                lines.append(f"_{first_line}_")
            
            # Classes
            for cls in sig.classes:
                method_names = [m.name for m in cls.methods if not m.name.startswith('_') or m.name == '__init__']
                lines.append(f"- class **{cls.name}**({', '.join(cls.bases)}): {', '.join(method_names[:5])}")
            
            # Top-level functions
            for func in sig.functions:
                if not func.name.startswith('_'):
                    lines.append(f"- def **{func.name}**({', '.join(func.args[:3])})")
            
            lines.append("")
        
        text = '\n'.join(lines)
        
        # Rough token estimate (4 chars per token)
        if len(text) / 4 > max_tokens:
            # Truncate if too long
            char_limit = max_tokens * 4
            text = text[:char_limit] + "\n\n[... truncated ...]"
        
        return text


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    # Default to current working directory (assuming ran from repo root)
    script_dir = Path(__file__).parent
    root_dir = Path.cwd() # robust to installation location
    
    generator = RepoMapGenerator(str(root_dir))
    generator.generate_map()
    
    # Save to state directory
    state_dir = script_dir / "state"
    state_dir.mkdir(exist_ok=True)
    
    output_path = state_dir / "repo_map.json"
    generator.save_map(str(output_path))
    
    # Also print the prompt format
    print("\n" + "="*50)
    print("PROMPT FORMAT:")
    print("="*50)
    print(generator.format_for_prompt())
