"""carry the selected hotel search mode through one chat turn"""

from contextlib import contextmanager
from contextvars import ContextVar

CACHE_ONLY = "cache_only"
CACHE_PREFERRED = "cache_preferred"
LIVE_REFRESH = "live_refresh"

_mode = ContextVar("hotel_search_mode", default=None)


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
