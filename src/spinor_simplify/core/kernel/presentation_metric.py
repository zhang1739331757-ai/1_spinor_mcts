"""Bounded presentation measurements of current expressions, never identities.

The existing reporting kernel expands free bracket numerators and keeps
normalized sum denominators as formal factors.  This is a representation metric,
not a momentum/Schouten simplifier. Unknown measurements are never numeric scores.
"""
from collections import OrderedDict
from copy import deepcopy
import importlib.util
from pathlib import Path
import math
import time

_path = Path(__file__).with_name('term_metrics.py')
_spec = importlib.util.spec_from_file_location('joint_presentation_reporting_kernel', _path)
_kernel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kernel)

DEFAULT_SETTINGS = dict(source_seconds=2., candidate_seconds=.25,
                        window_seconds=8., maximum_candidates=64,
                        term_cap=20000, work_cap=2000000, cache_entries=256,
                        source_cost_multiplier=2., candidate_max_seconds=2.,
                        maximum_unknown_retries=1)
MAX_UNKNOWN_RECORDS = 1024
SEARCH_SETTINGS = {'tool_endpoint_reserve', 'total_search_candidates', 'total_search_seconds'}


def settings_record(settings=None):
    supplied = {} if settings is None else dict(settings)
    if set(supplied) - set(DEFAULT_SETTINGS) - SEARCH_SETTINGS:
        raise ValueError('unknown presentation metric setting')
    result = dict(DEFAULT_SETTINGS, **supplied)
    for name in ('source_seconds', 'candidate_seconds', 'window_seconds',
                 'source_cost_multiplier', 'candidate_max_seconds'):
        value = result[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 30:
            raise ValueError('invalid presentation metric seconds: ' + name)
    if not result['candidate_seconds'] <= result['candidate_max_seconds'] <= 2:
        raise ValueError('candidate floor/ceiling must satisfy floor <= ceiling <= 2 seconds')
    if type(result['maximum_unknown_retries']) is not int or not 0 <= result['maximum_unknown_retries'] <= 4:
        raise ValueError('invalid bounded unknown retry count')
    for name, maximum in [('maximum_candidates', 1024), ('term_cap', 200000),
                          ('work_cap', 20000000), ('cache_entries', 1024)]:
        if type(result[name]) is not int or not 1 <= result[name] <= maximum:
            raise ValueError('invalid presentation metric capacity: ' + name)
    if SEARCH_SETTINGS.intersection(supplied):
        if not SEARCH_SETTINGS.issubset(supplied):
            raise ValueError('incomplete cumulative search count contract')
        reserve, total, seconds = (result[k] for k in ('tool_endpoint_reserve', 'total_search_candidates', 'total_search_seconds'))
        if (type(reserve) is not int or not 0 <= reserve <= result['maximum_candidates']
                or type(total) is not int or not 1 <= total <= 65536
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 3600):
            raise ValueError('invalid cumulative search count contract')
    return result


class PresentationMetrics:
    """One source measurement and shared bounded cache; explicit search windows.

    Windows charge actual monotonic time in the metric, not unrelated search
    time. They do not extend the caller's owner deadline. Callers must check
    their owner before/after measurement; kernel deadlines are cooperative.
    """
    def __init__(self, source, settings=None):
        self.settings = settings_record(settings)
        self._bound_settings = dict(self.settings)
        self.count_contract = 'tool_endpoint_reserve' in self.settings
        self.search_fresh = 0
        self.search_elapsed = 0.
        self.source_digest = source.digest
        self.cache = OrderedDict()
        # Small failure receipts survive exact-result LRU eviction. Otherwise
        # evicting a timeout would silently admit the same inadequate grant.
        self.unknown_attempts = {}
        self.windows = []
        self.source_metric = self._measure(source, self.settings['source_seconds'])
        self.cache[source.digest] = self.source_metric
        self.begin_window('frontier_initial')

    def begin_window(self, label):
        if self.settings != self._bound_settings:
            raise ValueError('presentation metric settings changed after source measurement')
        self.window = dict(label=str(label), fresh_candidates=0, cache_hits=0,
                           elapsed_monotonic_seconds=0., unknown_requests=0, unknown_retries=0)
        if self.count_contract:
            if label not in ('frontier_initial', 'forward_round') or (self.windows and label == 'frontier_initial'):
                raise ValueError('unregistered count window or repeated initialization')
            self.window.update(reserved_used=0, requests=[])
        self.windows.append(self.window)
        return len(self.windows) - 1

    def _measure(self, dag, seconds):
        started = time.monotonic()
        result = dict(metric='expanded-numerator-factored-denominator-summands-v1',
                      source_digest=dag.digest, status='unknown', exact_terms=None,
                      factored_denominators=True, mathematical_identity_proof=False,
                      requested_seconds=seconds)
        try:
            # Extremely large symbolic exponents are outside this bounded
            # measurement service; do not allocate unbounded integer powers.
            if any(n['type'] == 'power' and abs(n['exponent']) > 4096 for n in dag.nodes):
                raise _kernel.MetricUnavailable('presentation exponent capacity exceeded')
            polynomial = _kernel.laurent(dag.record, cap=self.settings['term_cap'],
                work_cap=self.settings['work_cap'], factored_denominators=True,
                deadline=started + seconds)
            if time.monotonic() >= started + seconds:
                raise _kernel.MetricUnavailable('term metric wall budget exceeded')
            result.update(status='exact_presentation_count', exact_terms=len(polynomial))
        except (_kernel.MetricUnavailable, RecursionError) as error:
            result['reason'] = str(error) or type(error).__name__
        result['elapsed_monotonic_seconds'] = time.monotonic() - started
        return result

    def candidate_budget(self):
        source = self.source_metric
        elapsed = source.get('elapsed_monotonic_seconds')
        usable = (source.get('status') == 'exact_presentation_count'
                  and type(source.get('exact_terms')) is int and source['exact_terms'] >= 0
                  and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0)
        floor = self.settings['candidate_seconds']
        target = max(floor, self.settings['source_cost_multiplier'] * elapsed) if usable else floor
        return dict(policy='current-source-measured-cost-v1', source_digest=self.source_digest,
                    source_exact=usable, source_elapsed_seconds_used=elapsed if usable else None,
                    candidate_floor_seconds=floor, source_cost_multiplier=self.settings['source_cost_multiplier'],
                    candidate_max_seconds=self.settings['candidate_max_seconds'],
                    target_seconds=min(self.settings['candidate_max_seconds'], target),
                    unknown_source_policy='fixed floor only; original normalizer remains unknown')

    def measure(self, dag, *, eligible_tool_event=None):
        # Lookup, hashing and publication bookkeeping are charged as well as
        # the arithmetic kernel. Cached exact facts need no fresh candidate slot.
        started = time.monotonic()
        searching = self.count_contract and self.window['label'] == 'forward_round'
        if eligible_tool_event is not None and (not searching or type(eligible_tool_event) is not int or eligible_tool_event < 0):
            raise ValueError('eligible tool count requires a real search event index')
        receipt = None
        try:
            if self.settings != self._bound_settings:
                raise ValueError('presentation metric settings changed after source measurement')
            key = dag.digest
            budget = self.candidate_budget()
            remaining = self.settings['window_seconds'] - self.window['elapsed_monotonic_seconds'] - (time.monotonic()-started)
            if searching:
                total_remaining = self.settings['total_search_seconds'] - self.search_elapsed - (time.monotonic()-started)
                remaining = min(remaining, total_remaining)
            allocation = min(remaining, budget['target_seconds'])
            if self.count_contract:
                receipt = dict(digest=key, tool_event=eligible_tool_event)
            cached = self.cache.get(key, self.unknown_attempts.get(key))
            retry = bool(cached is not None and key != self.source_digest
                and cached.get('status') == 'unknown'
                and cached.get('reason') == 'term metric wall budget exceeded'
                and cached.get('measurement_attempt', 1) <= self.settings['maximum_unknown_retries']
                and allocation > cached.get('requested_seconds', math.inf) + 1e-9
                and self.window['fresh_candidates'] < self.settings['maximum_candidates'])
            if cached is not None and not retry:
                self.window['cache_hits'] += 1
                if key in self.cache:
                    self.cache.move_to_end(key)
                if receipt is not None:
                    receipt.update(admission='cached', exact_terms=cached['exact_terms'], reason=cached.get('reason'))
                return dict(deepcopy(cached), cache_reused=True)
            registry_full = key not in self.unknown_attempts and len(self.unknown_attempts) >= MAX_UNKNOWN_RECORDS
            limit = self.settings['maximum_candidates']
            reserve = self.settings['tool_endpoint_reserve'] if searching else 0
            reserved_used = self.window.get('reserved_used', 0)
            refusal = None
            if allocation <= 0:
                refusal = 'total_time' if searching and total_remaining <= 0 else 'window_time'
            elif registry_full:
                refusal = 'unknown_registry_capacity'
            elif searching and self.search_fresh >= self.settings['total_search_candidates']:
                refusal = 'total_quota'
            elif self.window['fresh_candidates'] >= limit:
                refusal = 'window_quota'
            elif eligible_tool_event is None and self.window['fresh_candidates'] - reserved_used >= limit - reserve:
                refusal = 'protected_slots'
            if refusal:
                self.window['unknown_requests'] += 1
                if receipt is not None:
                    receipt.update(admission='denied', exact_terms=None, reason=refusal)
                return dict(metric='expanded-numerator-factored-denominator-summands-v1',
                            source_digest=key, status='unknown', exact_terms=None,
                            reason=(refusal if self.count_contract else
                                    'presentation unknown-receipt registry capacity' if registry_full else 'presentation measurement window exhausted'),
                            factored_denominators=True, mathematical_identity_proof=False,
                            requested_seconds=0., elapsed_monotonic_seconds=0., candidate_budget=budget)
            self.window['fresh_candidates'] += 1
            if searching:
                self.search_fresh += 1
            protected = eligible_tool_event is not None and reserved_used < reserve
            if protected:
                self.window['reserved_used'] += 1
            if receipt is not None:
                receipt.update(admission='reserved' if protected else 'public', grant_seconds=allocation,
                               retry=retry, exact_terms=None, reason='interrupted')
            if retry:
                self.window['unknown_retries'] += 1
            result = self._measure(dag, allocation)
            if receipt is not None:
                receipt.update(exact_terms=result['exact_terms'], reason=result.get('reason'))
            result.update(candidate_budget=budget, measurement_window=len(self.windows)-1,
                          measurement_attempt=(cached.get('measurement_attempt', 1)+1) if retry else 1,
                          retry_reason='strictly_larger_timeout_allocation' if retry else None)
            if result['exact_terms'] is None:
                self.window['unknown_requests'] += 1
                self.unknown_attempts[key] = result
            else:
                self.unknown_attempts.pop(key, None)
            if key in self.cache:
                self.cache.pop(key)
            while len(self.cache) >= self.settings['cache_entries']:
                oldest = next(iter(self.cache))
                if oldest == self.source_digest:
                    self.cache.move_to_end(oldest)
                    if len(self.cache) == 1:
                        break
                    oldest = next(iter(self.cache))
                self.cache.pop(oldest)
            if self.settings['cache_entries'] > 1:
                self.cache[key] = result
            return dict(deepcopy(result), cache_reused=False)
        finally:
            elapsed = time.monotonic()-started
            self.window['elapsed_monotonic_seconds'] += elapsed
            if searching:
                self.search_elapsed += elapsed
            if receipt is not None:
                receipt['elapsed_seconds'] = elapsed
                self.window['requests'].append(receipt)

    def snapshot(self):
        return dict(schema='bounded-presentation-metric-v1', settings=dict(self.settings),
                    candidate_budget=self.candidate_budget(),
                    timeout_cache_policy='retry only with strictly larger time allocation; failed attempts survive LRU eviction; all retries charge the current window',
                    unknown_receipt_records=len(self.unknown_attempts), unknown_receipt_capacity=MAX_UNKNOWN_RECORDS,
                    source_metric_retried=False, cache_scope='one tracker in one solver attempt; no cross-arm or cross-case sharing',
                    window_charge_scope='whole measure call including digest/hash/cache operations and cooperative deadline overrun',
                    source=dict(self.source_metric), cache_entries=len(self.cache),
                    maximum_absolute_exponent=4096,
                    windows=[deepcopy(window) for window in self.windows],
                    elapsed_monotonic_seconds=self.source_metric['elapsed_monotonic_seconds'] +
                        sum(window['elapsed_monotonic_seconds'] for window in self.windows),
                    timebase='monotonic', owner_budget_refilled=False,
                    owner_budget_enforced_here=False, publication_reserve_enforced_here=False,
                    deadline_enforcement='cooperative kernel deadline; caller owns before/after or durable-stage checks and external hard deadline')
