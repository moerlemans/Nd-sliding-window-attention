"""Mirror the package's Python files into torch-ext/ for the HF kernel-builder build.

    python ci/sync_torch_ext.py           # copy
    python ci/sync_torch_ext.py --check   # exit 1 if out of sync (also a test:
                                          # tests/core/test_torch_ext_sync.py)

sliding_window_attention/ is the source of truth; torch-ext/sliding_window_attention/
is a generated copy. A copy, not a symlink: kernel-builder's Nix source filter only
takes regular files under torch-ext/, and its local CMake flow writes the generated
_ops.py into torch-ext/<name>/, which through a symlink would overwrite ours.
_ops.py is skipped both ways: each build has its own (see sliding_window_attention/_ops.py).
"""
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sliding_window_attention"
DST = ROOT / "torch-ext" / "sliding_window_attention"
SKIP = {"_ops.py"}


def _py_files(d: Path) -> set:
    return {p.name for p in d.glob("*.py") if p.name not in SKIP} if d.is_dir() else set()


def differences() -> list:
    """Files that differ, are missing from, or are stale in the torch-ext copy."""
    src, dst = _py_files(SRC), _py_files(DST)
    return sorted((src ^ dst) | {f for f in src & dst
                                 if not filecmp.cmp(SRC / f, DST / f, shallow=False)})


def sync() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for name in _py_files(DST) - _py_files(SRC):
        (DST / name).unlink()
    for name in _py_files(SRC):
        shutil.copyfile(SRC / name, DST / name)


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        diff = differences()
        if diff:
            sys.exit(f"torch-ext out of sync ({', '.join(diff)}); run: python ci/sync_torch_ext.py")
        print("torch-ext in sync")
    else:
        sync()
        print(f"synced {len(_py_files(SRC))} files into {DST.relative_to(ROOT)}")
