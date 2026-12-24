"""Input-relative candidate selection and a small source-derived root frontier.

The summand bound is a syntactic optimization surrogate, not a measured final
term count.  This module checks prefix continuity; mathematical replay remains
the independent path verifier's responsibility.
"""
from dataclasses import dataclass, field
from fractions import Fraction

from spinor_simplify.core.kernel import core
from spinor_simplify.core.kernel.presentation_metric import PresentationMetrics,settings_record


OBJECTIVE = 'input_relative_C_term_bound_v1'
PRESENTATION = 'input_relative_C_presentation_v2'
LEGACY = 'legacy_C'


def candidate_rank(C, terms, *, source_C, source_terms, objective=OBJECTIVE):
    """Shared input-relative ordering; a missing metric is incomparable."""
    if objective not in (OBJECTIVE, PRESENTATION, LEGACY):
        raise ValueError('unregistered selection objective')
    if objective == LEGACY:
        return (C,)
    if source_terms is None or terms is None:
        return None
    c = Fraction(C, max(1, source_C))
    t = Fraction(terms, max(1, source_terms))
    return max(c, t), c + t, C


def fraction_summand_bound(dag, cap=1000000):
    """Bound distributive numerator summands without expanding any expression.

    Inverse sums remain factored denominators. Reaching the cap is unknown,
    never a clipped upper bound. Unreachable/cancelled-by-zero subexpressions
    do not make a finite root bound unknown.
    """
    if type(cap) is not int or cap < 2:
        raise ValueError('term_bound_cap must be an integer >= 2')

    def product(a, b):
        if a == 0 or b == 0:
            return 0
        if a is None or b is None or a > (cap - 1) // b:
            return None
        return a * b

    def power(a, exponent):
        if exponent == 0:
            return 1
        if a in (0, 1, None):
            return a
        result = 1
        while exponent:
            if exponent & 1:
                result = product(result, a)
                if result is None:
                    return None
            exponent >>= 1
            if exponent:
                a = product(a, a)
        return result

    values = []
    for node in dag.nodes:
        kind = node['type']
        if kind == 'add':
            children = [values[i] for i in node['children']]
            value = None if any(x is None for x in children) else sum(children)
            if value is not None and value >= cap:
                value = None
        elif kind == 'multiply':
            value = 1
            for child in node['children']:
                value = product(value, values[child])
        elif kind == 'power':
            exponent = node['exponent']
            value = power(values[node['base']], exponent) if exponent > 0 else 1
        elif kind == 'rational':
            value = int(node['numerator']) != 0
            value = int(value)
        else:
            value = 1
        values.append(value)
    value = values[dag.root]
    return dict(metric='fraction-summand-upper-bound-v1',
                status='saturated_unknown' if value is None else 'upper_bound',
                upper_bound=value, saturated=value is None, cap=cap,
                measured_final_terms=False,
                denominator_policy='negative powers remain factored')


@dataclass
class Candidate:
    dag: object
    prefix: list
    guards: list
    origin: dict
    C: int
    term_bound: dict
    arrival: int
    anchors: list = field(default_factory=list)
    visits: int = 0
    presentation_metric: dict = field(default_factory=dict)

    @property
    def identity(self):
        return self.dag.digest, core.digest(self.guards), core.digest(self.prefix)

    def summary(self):
        return dict(digest=self.dag.digest, C=self.C, term_bound=self.term_bound,
                    presentation_metric=dict(self.presentation_metric),
                    prefix_steps=len(self.prefix), prefix_sha256=core.digest(self.prefix),
                    guards_sha256=core.digest(self.guards), guard_count=len(self.guards),
                    origin=self.origin, anchors=list(self.anchors), visits=self.visits,
                    independent_path_audit_completed=False)


class Frontier:
    def __init__(self, source, source_guards, *, limit=3, cap=1000000,
                 objective=OBJECTIVE, metric_settings=None, presentation_metrics=None, prefer_improved_initial_direct=False, forbid_original_restart=False):
        if type(limit) is not int or not 1 <= limit <= 4:
            raise ValueError('root_pool_limit must be an integer in [1,4]')
        if objective not in (OBJECTIVE, PRESENTATION, LEGACY):
            raise ValueError('unregistered selection objective')
        if type(prefer_improved_initial_direct) is not bool:
            raise ValueError('initial direct scheduling preference must be boolean')
        self.prefer_improved_initial_direct = prefer_improved_initial_direct
        self.forbid_original_restart = forbid_original_restart
        self.original_canonical = core.normalize(source).digest if forbid_original_restart else None
        self.next_handoff = None
        self.source, self.limit, self.cap, self.objective = source, limit, cap, objective
        self.presentation_metrics = presentation_metrics
        if objective == PRESENTATION:
            if self.presentation_metrics is None:
                self.presentation_metrics = PresentationMetrics(source, metric_settings)
            elif self.presentation_metrics.source_digest != source.digest:
                raise ValueError('presentation metric source binding')
            elif metric_settings is not None and self.presentation_metrics.settings != settings_record(metric_settings):
                raise ValueError('presentation metric settings binding')
        self.ready, self.serial, self.roots = False, 0, []
        self.pending = []
        entry = self._entry(source, [], source_guards, {'kind': 'original_input'}, 'source')
        self.original = self.primary = self.C_champion = entry
        self.pending.append(entry)

    def _entry(self, dag, prefix, guards, origin, anchor=None):
        previous = self.source.record
        for step in prefix:
            if step['source'] != previous:
                raise ValueError('candidate prefix is not continuous from original input')
            previous = step['endpoint']
        if previous != dag.record:
            raise ValueError('candidate prefix does not end at candidate')
        result = Candidate(dag, list(prefix), list(guards), dict(origin),
                           core.cost(dag), fraction_summand_bound(dag, self.cap),
                           self.serial, [anchor] if anchor else [])
        if self.objective == PRESENTATION:
            result.presentation_metric = self.presentation_metrics.measure(dag)
        self.serial += 1
        return result

    def rank(self, entry):
        return candidate_rank(entry.C, self._terms(entry), source_C=self.original.C,
                              source_terms=self._terms(self.original), objective=self.objective)

    def _terms(self, entry):
        return (entry.presentation_metric.get('exact_terms') if self.objective == PRESENTATION
                else entry.term_bound['upper_bound'])

    def assessment(self, entry):
        rank = self.rank(entry)
        original = self.rank(self.original)
        return dict(objective=self.objective, comparable=rank is not None,
                    score=[str(x) for x in rank] if rank is not None else None,
                    improves_input=bool(rank is not None and original is not None and rank < original),
                    meaning=('C and bounded exact presentation count; unavailable metrics are incomparable'
                             if self.objective == PRESENTATION else
                             'C and syntactic fraction-summand bound; not measured final terms'),
                    source_C=self.original.C, source_term_bound=self.original.term_bound,
                    source_presentation_metric=dict(self.original.presentation_metric),
                    zero_normalizer_policy='max(1, original C or original bound)',
                    value_goal_is_separate=True)

    def _dominates(self, left, right):
        a, b = self._terms(left), self._terms(right)
        if a is None or b is None:
            return False
        return left.C <= right.C and a <= b and (left.C < right.C or a < b)

    def _trim(self, entries):
        unique = {}
        for entry in entries:
            key=entry.identity
            if key in unique:
                old = unique[key]
                old.anchors = sorted(set(old.anchors + entry.anchors))
            else:
                unique[key] = entry
        entries = list(unique.values())
        protected = [x for x in entries if x.anchors]
        protected.sort(key=lambda x: (0 if 'source' in x.anchors else
                                      1 if 'initial_direct' in x.anchors else 2, x.arrival))
        rest = [x for x in entries if not x.anchors and
                not any(self._dominates(y, x) for y in entries if y is not x)]
        rest.sort(key=lambda x: (self.rank(x) is None,
                                self.rank(x) if self.rank(x) is not None else (),
                                x.C, x.arrival))
        self.roots = (protected + rest)[:self.limit]

    def add(self, dag, prefix, guards, origin, *, anchor=None):
        if anchor=='tool_continuation' and self.ready and self.unvisited_continuation():
            raise ValueError('unvisited tool continuation must be scheduled before replacement')
        entry = self._entry(dag, prefix, guards, origin, anchor)
        if entry.C < self.C_champion.C:
            self.C_champion = entry
        rank, best = self.rank(entry), self.rank(self.primary)
        if rank is not None and (best is None or rank < best):
            self.primary = entry
        if anchor == 'tool_continuation':
            # One explicit continuation slot may retain a locally improved
            # endpoint even when global C/T Pareto filtering would discard it.
            for old in self.roots:
                old.anchors = [x for x in old.anchors if x != anchor]
        if self.ready:
            self._trim(self.roots + [entry])
            if self.forbid_original_restart and anchor == 'tool_continuation':
                self.next_handoff = entry.identity
        else:
            self.pending.append(entry)
        return entry

    def finish_initial(self):
        if not any('initial_direct' in x.anchors for x in self.pending):
            raise ValueError('initial direct result must be retained before pool construction')
        self._trim(self.pending)
        self.pending = []
        self.ready = True

    def next_root(self):
        if not self.ready:
            raise ValueError('root pool is not initialized')
        # First visits keep the original/direct anchors ahead of optional
        # Pareto roots, then give a retained continuation a real search turn.
        priority=lambda x: (0 if 'source' in x.anchors else
                            1 if 'initial_direct' in x.anchors else
                            2 if 'tool_continuation' in x.anchors else 3)
        eligible = self.roots
        if self.forbid_original_restart:
            departed = [x for x in eligible if core.normalize(x.dag).digest != self.original_canonical]
            eligible = departed or eligible
            continuation = [x for x in eligible if x.identity == self.next_handoff]
            if self.next_handoff is not None and not continuation:
                raise ValueError('pending bridge continuation was lost')
            self.next_handoff = None
            if continuation:
                eligible = continuation
        entry = min(eligible, key=lambda x: (x.visits, priority(x), x.arrival))
        if self.prefer_improved_initial_direct and not any(x.visits for x in self.roots):
            direct = next((x for x in eligible if 'initial_direct' in x.anchors), None)
            if direct is not None and self.assessment(direct)['improves_input']:
                entry = direct
        entry.visits += 1
        return entry

    def unvisited_continuation(self):
        return self.next_handoff is not None or any('tool_continuation' in x.anchors and not x.visits for x in self.roots)

    def snapshot(self):
        return dict(schema='input-derived-root-pool-v1', initialized=self.ready,
                    limit=self.limit, prefer_improved_initial_direct=self.prefer_improved_initial_direct,
                    forbid_original_restart=self.forbid_original_restart,
                    scheduling=('retain original for provenance; schedule changed roots and fresh handoffs first'
                                if self.forbid_original_restart else 'first improved initial-direct when enabled; then least visits; ties original, initial-direct, continuation, Pareto, then arrival'),
                    retention='protected original/initial-direct, at most one completed-tool continuation, plus bounded Pareto roots',
                    roots=[x.summary() for x in self.roots],
                    pending_initial_candidates=[x.summary() for x in self.pending],
                    primary=self.primary.summary(), primary_selection=self.assessment(self.primary),
                    C_champion=self.C_champion.summary(),
                    C_champion_is_auxiliary_unless_selected=True,
                    presentation_measurements=(self.presentation_metrics.snapshot()
                        if self.objective == PRESENTATION else None),
                    domain='original and all selected-prefix guards; no prior answers or target')
