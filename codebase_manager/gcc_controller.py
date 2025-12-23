"""
GCC Controller - Git-like Cognitive State Management
=====================================================
Manages commit/branch/revert semantics for agent memory state.
Mirrors developer's version control workflow for cognitive context.

Concepts:
- Commit: Snapshot memory state after a milestone
- Branch: Diverge reasoning path for experiments
- Revert: Restore previous state if experiment fails

Usage:
    controller = GCCController(state_dir)
    controller.commit("Implemented authentication logic")
    controller.branch("feature/login-refactor")
    controller.revert("main")  # If refactor fails
"""

import os
import json
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from pathlib import Path
import hashlib


@dataclass
class MemoryState:
    """Snapshot of the cognitive state at a point in time."""
    branch: str
    commit_id: str
    message: str
    timestamp: str
    goals: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    open_loops: List[str] = field(default_factory=list)


@dataclass
class CommitRecord:
    """Record of a single commit."""
    id: str
    branch: str
    message: str
    timestamp: str
    parent_id: Optional[str] = None


class GCCController:
    """
    Git-Context-Controller for managing agent cognitive state.
    
    Provides version control semantics (commit/branch/revert) for the
    agent's memory, allowing experimental reasoning paths that can be
    reverted if they fail.
    """
    
    def __init__(self, state_dir: str):
        """
        Initialize GCC controller.
        
        Args:
            state_dir: Directory for storing state files
        """
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize subdirectories
        (self.state_dir / "memory").mkdir(exist_ok=True)
        (self.state_dir / "snapshots").mkdir(exist_ok=True)
        
        # State files
        self.main_file = self.state_dir / "main.md"
        self.log_file = self.state_dir / "log.md"
        self.state_file = self.state_dir / "gcc_state.json"
        
        # Load or initialize state
        self.current_branch = "main"
        self.branches: Dict[str, MemoryState] = {}
        self.commits: List[CommitRecord] = []
        self.head_commit: Optional[str] = None
        
        self._load_state()
        self._ensure_main_initialized()
    
    def _generate_commit_id(self, message: str) -> str:
        """Generate a short commit ID."""
        content = f"{message}{datetime.now().isoformat()}"
        return hashlib.sha1(content.encode()).hexdigest()[:8]
    
    def _load_state(self) -> None:
        """Load state from JSON file."""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.current_branch = data.get("current_branch", "main")
                    self.head_commit = data.get("head_commit")
                    self.commits = [CommitRecord(**c) for c in data.get("commits", [])]
                    
                    # Load branch states
                    for name, state in data.get("branches", {}).items():
                        self.branches[name] = MemoryState(**state)
            except (json.JSONDecodeError, KeyError):
                pass
    
    def _save_state(self) -> None:
        """Save state to JSON file."""
        data = {
            "current_branch": self.current_branch,
            "head_commit": self.head_commit,
            "commits": [asdict(c) for c in self.commits],
            "branches": {name: asdict(state) for name, state in self.branches.items()}
        }
        
        with open(self.state_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    
    def _ensure_main_initialized(self) -> None:
        """Ensure main.md and log.md exist with initial content."""
        if not self.main_file.exists():
            self._write_main_md()
        
        if not self.log_file.exists():
            self._write_log_md_header()
        
        if "main" not in self.branches:
            self.branches["main"] = MemoryState(
                branch="main",
                commit_id="initial",
                message="Initial state",
                timestamp=datetime.now().isoformat()
            )
            self._save_state()
    
    def _write_main_md(self) -> None:
        """Write/update the main.md roadmap file."""
        state = self.branches.get(self.current_branch)
        
        content = f"""# Current Roadmap
Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Current branch: `{self.current_branch}`
Head commit: `{self.head_commit or 'initial'}`

## Active Goals
{self._format_list(state.goals if state else [])}

## Recent Commits
{self._format_recent_commits(5)}

## Open Branches
{self._format_branches()}

## Open Loops
{self._format_list(state.open_loops if state else [])}
"""
        with open(self.main_file, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def _write_log_md_header(self) -> None:
        """Initialize log.md with header."""
        content = """# Execution Log

This log tracks all GCC operations (commits, branches, reverts).
Most recent entries are at the bottom.

---

"""
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def _append_log(self, action: str, message: str, details: Dict[str, Any] = None) -> None:
        """Append an entry to log.md."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        entry = f"""
## [{timestamp}] {action}
Branch: `{self.current_branch}`
{message}
"""
        if details:
            for key, value in details.items():
                entry += f"- {key}: {value}\n"
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(entry)
    
    def _format_list(self, items: List[str]) -> str:
        """Format a list for markdown."""
        if not items:
            return "_None_"
        return '\n'.join(f"- {item}" for item in items)
    
    def _format_recent_commits(self, n: int) -> str:
        """Format recent commits for display."""
        if not self.commits:
            return "_No commits yet_"
        
        recent = self.commits[-n:][::-1]  # Reverse to show newest first
        lines = []
        for c in recent:
            lines.append(f"- `{c.id}` ({c.branch}): {c.message}")
        return '\n'.join(lines)
    
    def _format_branches(self) -> str:
        """Format active branches."""
        lines = []
        for name, state in self.branches.items():
            marker = "→ " if name == self.current_branch else "  "
            lines.append(f"{marker}**{name}**: {state.message[:50]}")
        return '\n'.join(lines) if lines else "_main only_"
    
    # ==================== PUBLIC API ====================
    
    def commit(self, message: str, goals: List[str] = None, 
               open_loops: List[str] = None, context: Dict[str, Any] = None) -> str:
        """
        Commit the current memory state.
        
        Args:
            message: Commit message describing the milestone
            goals: Current active goals
            open_loops: Questions/topics to follow up on
            context: Additional context data
        
        Returns:
            The commit ID
        """
        commit_id = self._generate_commit_id(message)
        
        # Create commit record
        record = CommitRecord(
            id=commit_id,
            branch=self.current_branch,
            message=message,
            timestamp=datetime.now().isoformat(),
            parent_id=self.head_commit
        )
        self.commits.append(record)
        self.head_commit = commit_id
        
        # Update branch state
        state = MemoryState(
            branch=self.current_branch,
            commit_id=commit_id,
            message=message,
            timestamp=datetime.now().isoformat(),
            goals=goals or [],
            open_loops=open_loops or [],
            context=context or {}
        )
        self.branches[self.current_branch] = state
        
        # Save snapshot
        snapshot_path = self.state_dir / "snapshots" / f"{commit_id}.json"
        with open(snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(state), f, indent=2)
        
        # Update files
        self._save_state()
        self._write_main_md()
        self._append_log("COMMIT", message, {"commit_id": commit_id})
        
        print(f"[GCC] Committed: {commit_id} - {message}")
        return commit_id
    
    def branch(self, name: str) -> str:
        """
        Create and switch to a new branch.
        
        Args:
            name: Branch name (e.g., "feature/login-refactor")
        
        Returns:
            The new branch name
        """
        # Copy current branch state
        current_state = self.branches.get(self.current_branch)
        if current_state:
            new_state = MemoryState(
                branch=name,
                commit_id=current_state.commit_id,
                message=f"Branched from {self.current_branch}",
                timestamp=datetime.now().isoformat(),
                goals=current_state.goals.copy(),
                open_loops=current_state.open_loops.copy(),
                context=current_state.context.copy()
            )
            self.branches[name] = new_state
        else:
            self.branches[name] = MemoryState(
                branch=name,
                commit_id="initial",
                message=f"New branch: {name}",
                timestamp=datetime.now().isoformat()
            )
        
        self.current_branch = name
        
        self._save_state()
        self._write_main_md()
        self._append_log("BRANCH", f"Created branch: {name}")
        
        print(f"[GCC] Switched to branch: {name}")
        return name
    
    def revert(self, to_branch: str = "main") -> None:
        """
        Revert to a previous branch state.
        
        Args:
            to_branch: Branch to revert to (default: main)
        """
        if to_branch not in self.branches:
            print(f"[GCC] Error: Branch '{to_branch}' not found")
            return
        
        old_branch = self.current_branch
        self.current_branch = to_branch
        
        # Optionally delete the abandoned branch
        if old_branch != to_branch and old_branch in self.branches:
            del self.branches[old_branch]
        
        self._save_state()
        self._write_main_md()
        self._append_log("REVERT", f"Reverted from {old_branch} to {to_branch}")
        
        print(f"[GCC] Reverted to branch: {to_branch}")
    
    def add_goal(self, goal: str) -> None:
        """Add a goal to the current branch state."""
        if self.current_branch in self.branches:
            self.branches[self.current_branch].goals.append(goal)
            self._save_state()
            self._write_main_md()
    
    def add_open_loop(self, loop: str) -> None:
        """Add an open loop (question to follow up on)."""
        if self.current_branch in self.branches:
            self.branches[self.current_branch].open_loops.append(loop)
            self._save_state()
            self._write_main_md()
    
    def add_memo(self, name: str, content: str) -> str:
        """
        Add a technical memo to the memory folder.
        
        Args:
            name: Memo filename (without .md extension)
            content: Memo content
        
        Returns:
            Path to the created memo
        """
        memo_path = self.state_dir / "memory" / f"{name}.md"
        
        header = f"""# {name}
Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Branch: {self.current_branch}

---

"""
        with open(memo_path, 'w', encoding='utf-8') as f:
            f.write(header + content)
        
        print(f"[GCC] Created memo: {memo_path}")
        return str(memo_path)
    
    def get_state_for_prompt(self) -> str:
        """
        Get current state formatted for LLM prompt injection.
        
        Returns:
            Markdown-formatted state summary
        """
        state = self.branches.get(self.current_branch)
        if not state:
            return "No cognitive state available."
        
        lines = [
            f"## Cognitive State (GCC)",
            f"Branch: `{self.current_branch}` | Head: `{self.head_commit or 'initial'}`",
            "",
        ]
        
        if state.goals:
            lines.append("**Active Goals:**")
            for g in state.goals[:3]:
                lines.append(f"- {g}")
            lines.append("")
        
        if state.open_loops:
            lines.append("**Open Loops:**")
            for loop in state.open_loops[:3]:
                lines.append(f"- {loop}")
            lines.append("")
        
        # Recent commits
        if self.commits:
            lines.append("**Recent commits:**")
            for c in self.commits[-3:][::-1]:
                lines.append(f"- `{c.id}`: {c.message}")
        
        return '\n'.join(lines)


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    script_dir = Path(__file__).parent
    state_dir = script_dir / "state"
    
    controller = GCCController(str(state_dir))
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  gcc_controller.py commit <message>")
        print("  gcc_controller.py branch <name>")
        print("  gcc_controller.py revert [branch]")
        print("  gcc_controller.py status")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "commit" and len(sys.argv) > 2:
        message = ' '.join(sys.argv[2:])
        controller.commit(message)
    
    elif command == "branch" and len(sys.argv) > 2:
        controller.branch(sys.argv[2])
    
    elif command == "revert":
        to_branch = sys.argv[2] if len(sys.argv) > 2 else "main"
        controller.revert(to_branch)
    
    elif command == "status":
        print(controller.get_state_for_prompt())
    
    else:
        print(f"Unknown command: {command}")
