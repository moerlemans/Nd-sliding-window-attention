"""Shared pytest config for tests/.

`kernels_ci`: HF kernel-builder's `nix run .#ci-test` runs
`pytest <src>/tests -m kernels_ci` with only the built kernel on PYTHONPATH (no
`sliding_window_attention` package), so the other test modules would fail at import.
With exactly `-m kernels_ci`, collect only tests/kernels_ci/. Normal runs are unaffected.
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "kernels_ci: loads the kernel through kernels.get_kernel (HF Kernel Hub CI)")


def pytest_ignore_collect(collection_path, config):
    if config.getoption("markexpr", "").strip() != "kernels_ci":
        return None
    if collection_path.is_dir() and collection_path.name == "kernels_ci":
        return None
    if "kernels_ci" not in collection_path.parts:
        return True
    return None
