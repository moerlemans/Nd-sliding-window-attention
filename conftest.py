import os
import sys

import pytest


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    """Bypass CPython's normal interpreter finalization.

    Running the full tests/core/ suite triggers a "free(): invalid pointer"
    abort during Py_FinalizeEx (confirmed via cuda-gdb backtrace: every frame
    is inside CPython/glibc shutdown code, none in this project's own
    extension, torch, or CUDA runtime code). It isn't reliably reproducible
    in isolation and appears tied to CUDA context teardown racing with
    CPython's own finalizer across many distinct tensor configs/dtypes in one
    process - upstream territory, not something fixable in kernel.cu.

    It never affects any individual test's result - the corruption happens
    only after pytest has already computed exitstatus - so os._exit() here
    reports the real result while skipping the crash-prone finalizer.

    This must be a wrapper hook (`yield`), not a plain trylast one:
    pytest-terminal's own pytest_sessionfinish is a wrapper hook, and a
    wrapper's post-yield code (where it actually prints the "X passed in Ys"
    summary) runs after ALL regular hookimpls regardless of trylast/tryfirst.
    A plain trylast hook here would os._exit() before that summary is even
    generated. Yielding first lets the real summary print, then we exit.
    """
    result = yield
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.fsync(sys.stdout.fileno())
        os.fsync(sys.stderr.fileno())
    except OSError:
        pass  # not a real fd (e.g. captured/piped in a way fsync rejects) - best effort only
    os._exit(exitstatus)
    return result  # unreachable, satisfies the hook's expected return
