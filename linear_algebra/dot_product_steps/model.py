"""Compatibility imports for the shared educational Transformer."""
from pathlib import Path
import sys

repo_root = str(Path(__file__).resolve().parents[2])
if repo_root not in sys.path:
    sys.path.append(repo_root)

from transformer_core import Attention, Block, Recurrent, Transformer

__all__ = ["Attention", "Block", "Recurrent", "Transformer"]
