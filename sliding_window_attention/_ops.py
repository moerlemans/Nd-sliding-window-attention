"""Op namespace for the setuptools build.

HF kernel-builder generates a module with this name and interface into its copy of the
package (torch-ext/sliding_window_attention/_ops.py, from its `_ops.py.in` template),
pointing at a per-build unique namespace. This file is the setuptools equivalent, so
attention.py is byte-identical in both builds and imports `._ops` unconditionally (HF
forbids try/except fallbacks around that import). Never copied to torch-ext/.
"""
import torch

# Importing the extension registers the CUDA ops (csrc/binding.cpp).
from . import _C  # noqa: F401

ops = torch.ops.sliding_window_attention


def add_op_namespace_prefix(op_name: str):
    """Prefix op by namespace."""
    return f"sliding_window_attention::{op_name}"
