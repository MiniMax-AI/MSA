"""Regression coverage for cold compilation inside runtime-protected calls."""

import signal
import time

import pytest

from tests.cuda_timing import compile_seconds, run_deadline, time_compilation

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="POSIX timer")


@pytest.mark.parametrize("raises", [False, True])
def test_new_compilations_suspend_and_restore_runtime_budget(raises):
    marker = object()

    @time_compilation
    def compile_variant(variant):
        # Each configuration compiles longer than the complete runtime budget.
        assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
        time.sleep(0.3)
        if raises and variant == "fp16":
            raise ValueError("compiler failure")
        return marker

    start = compile_seconds()
    with run_deadline(0.2):
        assert compile_variant("fp32") is marker
        if raises:
            with pytest.raises(ValueError, match="compiler failure"):
                compile_variant("fp16")
        else:
            assert compile_variant("fp16") is marker
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    assert compile_seconds() - start >= 0.6
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_runtime_deadline_protects_first_and_repeated_runs():
    for _ in range(2):
        with pytest.raises(TimeoutError, match="kernel run exceeded"):
            with run_deadline(0.02):
                time.sleep(0.2)
        assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
