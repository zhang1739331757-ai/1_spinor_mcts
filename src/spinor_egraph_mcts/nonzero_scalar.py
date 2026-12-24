"""Finite nonzero transport through checked equalities and rational units.

Premise equalities must already have been proved by the caller. Scalar
edges preserve zero loci, never values: c*x is NOT unioned with x.
No factor, power, sum, excluded-locus or nonempty-domain inference is made.
"""
from collections import deque
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from .expressions import ONE, ZERO, multiply, rational
from .proof import congruence_classes

PROFILE = 'explicit-rational-scalar-nonzero-v1'
SCHEMA = 'spinor-egraph-rational-scalar-nonzero-witness-v1'


def _record(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _inputs(equations, given, requested, maximum_terms, check):
    if type(maximum_terms) is not int or maximum_terms < 2:
        raise ValueError('finite positive nonzero proof capacity required')
    count = 0
    def term(value):
        nonlocal count
        check(); count += 1
        if count > maximum_terms:
            raise OverflowError('nonzero scalar input term capacity')
        if type(value) not in (tuple, list) or not value:
            raise ValueError('closed expression required for nonzero proof')
        tag = value[0]
        if tag == 'q' and len(value) == 3:
            if (any(type(x) is not int for x in value[1:]) or value[2] <= 0
                    or rational(Fraction(value[1], value[2])) != tuple(value)):
                raise ValueError('canonical rational scalar required')
            return tuple(value)
        if tag == 'bracket' and len(value) == 4:
            if value[1] not in ('a', 's') or any(type(x) is not str or not x for x in value[2:]):
                raise ValueError('typed bracket required')
            return tuple(value)
        if tag == 'parameter' and len(value) == 2 and type(value[1]) is str and value[1]:
            return tuple(value)
        if tag == 'power' and len(value) == 3 and type(value[2]) is int:
            return (tag, term(value[1]), value[2])
        if tag in ('add', 'multiply') and len(value) >= 3:
            return (tag, *(term(child) for child in value[1:]))
        raise ValueError('unregistered nonzero proof expression')
    pairs = []
    for pair in equations:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError('complete equality pair required')
        pairs.append((term(pair[0]), term(pair[1])))
    return tuple(pairs), tuple(term(e) for e in given), tuple(term(e) for e in requested)


def _strip(expression):
    """Only an explicit outer rational coefficient; no product factors."""
    if expression[0] == 'q':
        c = Fraction(expression[1], expression[2])
        return (c, ONE) if c else (Fraction(1), expression)
    if expression[0] != 'multiply':
        return Fraction(1), expression
    c = Fraction(1); factors = []
    for part in expression[1:]:
        if part[0] == 'q':
            c *= Fraction(part[1], part[2])
        else:
            factors.append(part)
    if not c:
        return Fraction(1), expression
    return c, multiply(*factors)


def _universe(equations, given, requested, maximum_terms, check):
    terms = []; indices = {}
    def insert(e):
        check()
        if e not in indices:
            if len(terms) >= maximum_terms:
                raise OverflowError('nonzero scalar root capacity')
            indices[e] = len(terms); terms.append(e)
        return indices[e]
    for e in (ZERO, ONE, *given, *requested, *(x for pair in equations for x in pair)):
        insert(e)
    edges = []
    for e in tuple(terms):
        c, body = _strip(e)
        if body != e and c and e == multiply(rational(c), body):
            edges.append((indices[e], insert(body), c))
    return tuple(terms), indices, edges


def _setup(equations, given, requested, maximum_terms, check):
    equations, given, requested = _inputs(equations, given, requested, maximum_terms, check)
    terms, indices, edges = _universe(equations, given, requested, maximum_terms, check)
    check()
    classes = congruence_classes(equations, terms, maximum_nodes=maximum_terms)
    check()
    known = {classes[indices[e]] for e in (*given, ONE)}
    zero = classes[indices[ZERO]]
    if zero in known:
        raise ValueError('nonzero premises collapse to zero; domain not admitted')
    return equations, given, requested, terms, indices, edges, classes, known, zero


def prove(equations, given, requested, *, maximum_terms=200000, maximum_steps=16384, check=lambda: None):
    if type(maximum_steps) is not int or maximum_steps < 0:
        raise ValueError('bounded nonzero proof steps required')
    equations, given, requested, terms, indices, edges, classes, known, zero = _setup(
        equations, given, requested, maximum_terms, check)
    adjacency = {}
    for a, b, c in edges:
        adjacency.setdefault(classes[a], []).append((a, b, c, 'strip'))
        adjacency.setdefault(classes[b], []).append((b, a, c, 'restore'))
    queue = deque(sorted(known)); steps = []
    while queue:
        check()
        for source, target, c, direction in adjacency.get(queue.popleft(), ()):
            new = classes[target]
            if new in known:
                continue
            if new == zero:
                raise ValueError('rational scalar transport reaches zero; domain not admitted')
            if len(steps) >= maximum_steps:
                raise OverflowError('nonzero scalar proof step capacity')
            steps.append(dict(source=source, target=target, direction=direction,
                              coefficient=[c.numerator, c.denominator]))
            known.add(new); queue.append(new)
    if any(classes[indices[e]] not in known for e in requested):
        return None
    return _record(dict(schema=SCHEMA, profile=PROFILE,
        inputs=dict(equations=equations, given=given, requested=requested),
        steps=steps, new_nonzero_assumptions=0,
        scope='conditional on all caller-checked equality and nonzero premises'))


def verify(equations, given, requested, witness, *, maximum_terms=200000,
           maximum_steps=16384, check=lambda: None):
    """Rebuild value congruence and check each scalar edge independently."""
    if type(maximum_steps) is not int or maximum_steps < 0:
        raise ValueError('bounded nonzero proof steps required')
    required = {'schema','profile','inputs','steps','new_nonzero_assumptions','scope'}
    if (type(witness) is not dict or set(witness) != required or witness['schema'] != SCHEMA
            or witness['profile'] != PROFILE or type(witness['new_nonzero_assumptions']) is not int
            or witness['new_nonzero_assumptions'] != 0
            or witness['scope'] != 'conditional on all caller-checked equality and nonzero premises'):
        raise ValueError('closed rational scalar nonzero witness required')
    equations, given, requested, terms, indices, _, classes, known, zero = _setup(
        equations, given, requested, maximum_terms, check)
    canonical=lambda value:json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
    if canonical(witness['inputs']) != canonical(dict(equations=equations, given=given, requested=requested)):
        raise ValueError('nonzero witness complete premises differ')
    steps = witness['steps']
    if type(steps) is not list or len(steps) > maximum_steps:
        raise OverflowError('complete nonzero proof step capacity')
    for step in steps:
        check()
        if type(step) is not dict or set(step) != {'source','target','direction','coefficient'}:
            raise ValueError('closed scalar proof step required')
        a, b = step['source'], step['target']; q = step['coefficient']
        if (type(a) is not int or type(b) is not int or not 0 <= a < len(terms)
                or not 0 <= b < len(terms) or type(q) is not list or len(q) != 2
                or any(type(x) is not int for x in q) or q[1] <= 0 or q[0] == 0):
            raise ValueError('valid term indices and nonzero rational coefficient required')
        c = Fraction(*q)
        if [c.numerator, c.denominator] != q:
            raise ValueError('canonical nonzero coefficient required')
        if step['direction'] == 'strip':
            product, body = terms[a], terms[b]
        elif step['direction'] == 'restore':
            product, body = terms[b], terms[a]
        else:
            raise ValueError('explicit scalar strip or restore required')
        if product != multiply(rational(c), body):
            raise ValueError('scalar zero-locus edge fails exact arithmetic replay')
        if classes[a] not in known or classes[b] == zero:
            raise ValueError('unproved or zero scalar step premise')
        known.add(classes[b])
    if any(classes[indices[e]] not in known for e in requested):
        raise ValueError('complete requested nonzero domain not proved')
    return dict(profile=PROFILE, accepted=True,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        independently_checked_steps=len(steps), new_nonzero_assumptions=0,
        value_equalities_added=0, domain_nonempty=None, pointwise_extension=False)


def certify(equations, given, requested, *, check=lambda: None):
    equations, given, requested = tuple(equations), tuple(given), tuple(requested)
    witness = prove(equations, given, requested, check=check)
    if witness is None:
        return None
    return dict(witness=witness, verification=verify(equations, given, requested, witness, check=check))
