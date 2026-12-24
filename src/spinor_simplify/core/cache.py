"""Process-local digest-keyed caches for expensive deterministic DAG metrics."""
from __future__ import annotations

from collections import OrderedDict
import time
from typing import Any

from spinor_simplify.core.dag import CutDAG, metric

_METRIC_CACHE_MAX = 4096
_METRIC_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def cached_metric(dag: CutDAG, deadline: float | None = None) -> dict[str, Any]:
    """Return ``metric(dag)`` using a process-local LRU cache keyed by ``dag.digest``.

    Only caches exact metrics (``T is not None``) or complete structural metrics
    so a short-deadline timeout never poisons subsequent longer-deadline calls.
    """
    key = dag.digest
    hit = _METRIC_CACHE.get(key)
    if hit is not None:
        _METRIC_CACHE.move_to_end(key)
        return dict(hit)
    res = metric(dag, deadline=deadline)
    if res.get("T") is not None or deadline is None or time.monotonic() < deadline:
        _METRIC_CACHE[key] = dict(res)
        if len(_METRIC_CACHE) > _METRIC_CACHE_MAX:
            _METRIC_CACHE.popitem(last=False)
    return res


def clear_metric_cache() -> None:
    """Clear the process-local DAG metric cache."""
    _METRIC_CACHE.clear()
