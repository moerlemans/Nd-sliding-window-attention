import os
import sys

import pytest


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    """Exit via os._exit(), skipping CPython's interpreter finalization.

    A long CUDA test session can abort with "free(): invalid pointer" inside
    Py_FinalizeEx (CPython/glibc shutdown code, after exitstatus is known), so
    the real result is reported and the finalizer skipped.

    Must be a wrapper hook: the terminal summary is printed by a wrapper's
    post-yield code, so yield first, then exit.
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
