"""Verify symbol-policy isolation and serialization of the global DSL patch."""

from concurrent.futures import ThreadPoolExecutor
import threading

from cutlass.base_dsl.dsl import BaseDSL
from cutlass.cutlass_dsl.cutlass import CutlassBaseDSL

from inference.msa_v2.common import aot_cache


def test_symbol_policies_use_distinct_cache_entries(monkeypatch):
    cache = {}
    monkeypatch.setattr(aot_cache, "try_load_aot", cache.get)
    monkeypatch.setattr(aot_cache, "save_aot", cache.__setitem__)
    native_mangler = CutlassBaseDSL.mangle_name
    observed = []

    def build():
        observed.append(CutlassBaseDSL.mangle_name)
        return object()

    key = ("example_kernel", (10, 3), 4)
    plain = aot_cache.compile_or_load(key, build)
    native = aot_cache.compile_or_load(key, build, preserve_kernel_symbols=True)
    assert observed == [BaseDSL.mangle_name, native_mangler]
    assert plain is not native
    assert key in cache
    assert len(cache) == 2
    assert all(stored_key[0] == key[0] for stored_key in cache)
    assert aot_cache.compile_or_load(key, build) is plain
    assert aot_cache.compile_or_load(key, build, preserve_kernel_symbols=True) is native
    assert len(observed) == 2
    assert CutlassBaseDSL.mangle_name is native_mangler


def test_native_compile_waits_for_plain_symbol_patch(monkeypatch):
    plain_entered = threading.Event()
    allow_plain_exit = threading.Event()
    native_waiting = threading.Event()
    native_compiled = threading.Event()
    real_lock = threading.Lock()
    attempts = []
    native_mangler = CutlassBaseDSL.mangle_name

    class ObservedLock:
        def __enter__(self):
            attempts.append(threading.get_ident())
            if len(attempts) == 2:
                native_waiting.set()
            real_lock.acquire()

        def __exit__(self, *exc):
            real_lock.release()

    monkeypatch.setattr(aot_cache, "_COMPILE_LOCK", ObservedLock())
    monkeypatch.setattr(aot_cache, "try_load_aot", lambda key: None)
    monkeypatch.setattr(aot_cache, "save_aot", lambda key, value: None)

    def plain_build():
        assert CutlassBaseDSL.mangle_name is BaseDSL.mangle_name
        plain_entered.set()
        assert allow_plain_exit.wait(10)
        return "plain"

    def native_build():
        assert CutlassBaseDSL.mangle_name is native_mangler
        native_compiled.set()
        return "native"

    with ThreadPoolExecutor(max_workers=2) as pool:
        plain = pool.submit(aot_cache.compile_or_load, ("plain",), plain_build)
        try:
            assert plain_entered.wait(10)
            native = pool.submit(
                aot_cache.compile_or_load,
                ("native",),
                native_build,
                preserve_kernel_symbols=True,
            )
            assert native_waiting.wait(10)
            assert not native_compiled.is_set()
        finally:
            allow_plain_exit.set()
        assert plain.result(timeout=10) == "plain"
        assert native.result(timeout=10) == "native"
    assert native_compiled.is_set()
    assert CutlassBaseDSL.mangle_name is native_mangler
