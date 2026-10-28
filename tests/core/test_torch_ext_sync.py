"""The HF kernel-builder copy of the package (torch-ext/) matches the source package.

No GPU or build needed. If it fails: python ci/sync_torch_ext.py
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _sync_module():
    spec = importlib.util.spec_from_file_location("sync_torch_ext", ROOT / "ci" / "sync_torch_ext.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_torch_ext_matches_package():
    diff = _sync_module().differences()
    assert not diff, f"torch-ext out of sync: {diff}; run: python ci/sync_torch_ext.py"


def test_build_toml_lists_every_kernel_source():
    # kernel-builder's Nix sandbox only sees files listed in build.toml (plus torch-ext
    # Python files), so a new .cu/.cuh/.h in csrc that is not listed breaks the HF build
    # while the setuptools build keeps working.
    tomllib = pytest.importorskip("tomllib")  # Python >= 3.11
    cfg = tomllib.loads((ROOT / "build.toml").read_text())
    listed = set(cfg["torch"]["src"])
    for kernel in cfg["kernel"].values():
        listed |= set(kernel["src"])
    csrc = ROOT / "sliding_window_attention" / "csrc"
    on_disk = {str(p.relative_to(ROOT)).replace("\\", "/") for p in csrc.iterdir()
               if p.suffix in (".cu", ".cuh", ".h")}
    assert on_disk <= listed, f"not in build.toml: {sorted(on_disk - listed)}"
    assert all((ROOT / f).is_file() for f in listed), "build.toml lists a missing file"
