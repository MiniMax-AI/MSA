"""Test-only runtime deadlines that exclude explicitly measured JIT compilation."""

import logging
import signal
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

logger = logging.getLogger(__name__)
_IN_RUN = ContextVar("msa_test_in_run", default=False)
_IN_COMPILE = ContextVar("msa_test_in_compile", default=False)
_compile_seconds = 0.0


def compile_seconds():
    return _compile_seconds


@contextmanager
def run_deadline(seconds=30):
    """Bound runtime, preserving an enclosing alarm and its remaining budget."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def on_timeout(_signum, _frame):
        raise TimeoutError(f"kernel run exceeded {seconds}s; possible deadlock")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    start, compilation_start = time.monotonic(), compile_seconds()
    token = _IN_RUN.set(True)
    signal.signal(signal.SIGALRM, on_timeout)
    limit = min(seconds, previous_timer[0]) if previous_timer[0] else seconds
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        _IN_RUN.reset(token)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0]:
            elapsed = time.monotonic() - start - (compile_seconds() - compilation_start)
            remaining = max(previous_timer[0] - elapsed, 1e-6)
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def time_compilation(compiler):
    """Suspend only the test runtime alarm while the real compiler is executing."""

    @wraps(compiler)
    def timed(*args, **kwargs):
        global _compile_seconds
        if _IN_COMPILE.get():
            return compiler(*args, **kwargs)
        token = _IN_COMPILE.set(True)
        timer = signal.getitimer(signal.ITIMER_REAL) if _IN_RUN.get() else None
        if timer is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
        start = time.monotonic()
        try:
            return compiler(*args, **kwargs)
        finally:
            elapsed = time.monotonic() - start
            _compile_seconds += elapsed
            _IN_COMPILE.reset(token)
            if timer is not None:
                signal.setitimer(signal.ITIMER_REAL, *timer)
            logger.info("JIT compilation took %.3fs", elapsed)

    return timed
