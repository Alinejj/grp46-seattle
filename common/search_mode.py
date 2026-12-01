"""carry the selected hotel search mode through one chat turn"""

from contextlib import contextmanager
from contextvars import ContextVar

CACHE_ONLY = "cache_only"
CACHE_PREFERRED = "cache_preferred"
LIVE_REFRESH = "live_refresh"
FULL_CATALOGUE = "full_catalogue"

_mode = ContextVar("hotel_search_mode", default=None)
_progress = ContextVar("hotel_search_progress", default=None)


class CacheMiss(RuntimeError):
    """a required cached response is unavailable"""


def current_mode():
    return _mode.get()


@contextmanager
def use_mode(mode):
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


@contextmanager
def use_progress(callback):
    token = _progress.set(callback)
    try:
        yield
    finally:
        _progress.reset(token)


def report_progress(checked, total, priced, in_budget):
    callback = _progress.get()
    if callback is not None:
        callback(checked, total, priced, in_budget)
