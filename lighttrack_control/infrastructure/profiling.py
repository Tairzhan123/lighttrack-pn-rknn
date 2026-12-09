"""Lightweight optional runtime profiling helpers (zero external dependencies)."""

from contextlib import contextmanager
from functools import wraps
import time


class NullProfiler:
    """No-op profiler used when profiling is not attached to an instance."""

    enabled = False

    def record(self, name, duration_s):
        return None


def get_profiler(owner):
    """Return an attached profiler if present, otherwise None."""
    return getattr(owner, "profiler", None)


@contextmanager
def profile_span(owner, name):
    """Measure a code span if ``owner`` exposes an enabled profiler."""
    profiler = get_profiler(owner)
    if profiler is None or not getattr(profiler, "enabled", True):
        yield
        return
    started = time.monotonic()
    try:
        yield
    finally:
        profiler.record(name, time.monotonic() - started)


def profiled(name):
    """Method decorator that records execution time when an owner has a profiler."""

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with profile_span(self, name):
                return func(self, *args, **kwargs)

        return wrapper

    return decorator
