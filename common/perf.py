"""record durations and counter deltas without including request data"""

import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_stages = ContextVar("performance_stages", default=None)


def _counters():
    counts = {}
    for label, module_name in (("data", "common.cache"), ("llm", "common.llm")):
        stats = getattr(sys.modules.get(module_name), "stats", {})
        for field in ("api_calls", "cache_hits"):
            counts[f"{label}_{field}"] = stats.get(field, 0)
    return counts


@contextmanager
def stage(name):
    stages = _stages.get()
    if stages is None:
        yield
        return

    entry = stages.setdefault(name, {"calls": 0, "ms": 0.0})
    start = perf_counter()
    try:
        yield
    except Exception as err:
        entry["error_type"] = type(err).__name__
        raise
    finally:
        entry["calls"] += 1
        entry["ms"] += (perf_counter() - start) * 1000


def timed(name):
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            if _stages.get() is None:
                return function(*args, **kwargs)
            with stage(name):
                return function(*args, **kwargs)
        return run
    return decorate


def profile_request(name):
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            if _stages.get() is not None:
                with stage(name):
                    return function(*args, **kwargs)

            stages = {}
            token = _stages.set(stages)
            before = _counters()
            try:
                with stage(name):
                    return function(*args, **kwargs)
            finally:
                _stages.reset(token)
                counts = {key: value - before[key] for key, value in _counters().items()}
                for entry in stages.values():
                    entry["ms"] = round(entry["ms"], 2)
                print("[perf] " + json.dumps({"request": name, "total_ms": stages[name]["ms"],
                                              "stages": stages, "counters": counts}), flush=True)
        return run
    return decorate
