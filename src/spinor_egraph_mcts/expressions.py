"""Exact immutable factor expressions and a lossless factor-DAG codec."""
from fractions import Fraction
from .context import Context, exact, digest
from .normalization_cache import repr_key,memoized_normalization
from .decoding_cache import cached_decode


def rational(q):
    q = Fraction(q)
    return ('q', q.numerator, q.denominator)


ZERO = rational(0)
ONE = rational(1)


def key(expr):
    return repr_key(expr)


def bracket(kind, i, j):
    if kind not in ('a', 's'):
        raise ValueError('bracket chirality')
    if i == j:
        return ZERO
    if i > j:
        return multiply(rational(-1), ('bracket', kind, j, i))
    return ('bracket', kind, i, j)


def multiply(*children):
    coefficient = Fraction(1)
    factors = []
    for child in children:
        parts = child[1:] if child[0] == 'multiply' else (child,)
        for part in parts:
            if part[0] == 'q':
                coefficient *= Fraction(part[1], part[2])
            else:
                factors.append(part)
    if not coefficient:
        return ZERO
    if len(factors) == 1 and factors[0][0] == 'add' and coefficient != 1:
        return add(*(multiply(rational(coefficient), part) for part in factors[0][1:]))
    if coefficient != 1 or not factors:
        factors.append(rational(coefficient))
    factors.sort(key=key)
    return factors[0] if len(factors) == 1 else ('multiply', *factors)


def add(*children):
    coefficients = {}
    for child in children:
        parts = child[1:] if child[0] == 'add' else (child,)
        for part in parts:
            factors = part[1:] if part[0] == 'multiply' else (part,)
            q = Fraction(1); rest = []
            for f in factors:
                if f[0] == 'q':
                    q *= Fraction(f[1], f[2])
                else:
                    rest.append(f)
            body = multiply(*rest)
            coefficients[body] = coefficients.get(body, Fraction(0)) + q
    values = [multiply(rational(q), body) for body, q in coefficients.items() if q]
    if not values:
        return ZERO
    values.sort(key=key)
    return values[0] if len(values) == 1 else ('add', *values)


def power(base, exponent):
    if type(exponent) is not int or abs(exponent) > 1024:
        raise ValueError('bounded integer exponent required')
    if exponent == 0:
        if base == ZERO:
            raise ValueError('undefined zero power')
        return ONE
    if exponent == 1:
        return base
    if base[0] == 'q':
        if base == ZERO and exponent < 0:
            raise ValueError('zero denominator')
        return rational(Fraction(base[1], base[2]) ** exponent)
    return ('power', base, exponent)


def rebuild(kind, children, original):
    if kind == 'add':
        return add(*children)
    if kind == 'multiply':
        return multiply(*children)
    if kind == 'power':
        return power(children[0], original[2])
    raise ValueError('not an operation')


def children(expr):
    if expr[0] in ('add', 'multiply'):
        return expr[1:]
    if expr[0] == 'power':
        return (expr[1],)
    return ()


def _expanded_size(expr,power_cost):
    memo={}
    def visit(e):
        identity=id(e)
        if identity not in memo:memo[identity]=(power_cost if e[0]=='power' else 1)+sum(visit(c) for c in children(e))
        return memo[identity]
    return visit(expr)


def structural_size(expr):
    """Expanded AST node count, memoized by object ID."""
    return _expanded_size(expr,1)


def native_expression_cost(expr):
    """Native encoded-DAG C: a power counts its operator AND exponent."""
    return _expanded_size(expr,2)


def at(expr, path):
    for i in path:
        if type(i) is not int or i < 0:
            raise ValueError('invalid occurrence path')
        expr = children(expr)[i]
    return expr


def replace(expr, path, replacement):
    if not path:
        return replacement
    parts = list(children(expr))
    index = path[0]
    if type(index) is not int or not 0 <= index < len(parts):
        raise ValueError('invalid occurrence path')
    parts[index] = replace(parts[index], path[1:], replacement)
    return rebuild(expr[0], parts, expr)


def occurrences(expr, limit=100000, *, unique=False):
    pending = [((), expr)]; count = 0;seen=set()
    while pending:
        path, node = pending.pop()
        if unique:
            if node in seen:continue
            seen.add(node)
        count += 1
        if count > limit:
            raise OverflowError('complete occurrence domain exceeds capacity')
        yield path, node
        pending.extend((path+(i,), child) for i, child in reversed(list(enumerate(children(node)))))


@cached_decode
@memoized_normalization
def decode_dag_nodes(record):
    if record.get('schema') != 'spinor-factor-dag-v1':
        raise ValueError('explicit factor DAG required')
    context = Context.from_dag(record)
    if type(record['root']) is not int or not 0 <= record['root'] < len(record['nodes']) or len(record['nodes']) > 1000000:
        raise ValueError('DAG allocation or root bound')
    values = []
    for index, node in enumerate(record['nodes']):
        kind = node['type']
        refs = node.get('children', [node['base']] if kind == 'power' else [])
        if any(type(i) is not int or not 0 <= i < index for i in refs):
            raise ValueError('DAG must be topologically ordered')
        if kind == 'rational':
            q = exact(node['numerator']) / exact(node['denominator'])
            value = rational(q)
        elif kind == 'bracket':
            if len(node['labels']) != 2 or not set(node['labels']) <= set(context.labels):
                raise ValueError('undeclared bracket label')
            value = bracket(node['kind'], *node['labels'])
        elif kind == 'parameter':
            if type(node['name']) is not str:
                raise ValueError('parameter identity')
            value = ('parameter', node['name'])
        elif kind in ('add', 'multiply'):
            if not refs:
                raise ValueError('empty DAG operation')
            value = (add if kind == 'add' else multiply)(*(values[i] for i in refs))
        elif kind == 'power':
            value = power(values[node['base']], node['exponent'])
        else:
            raise ValueError('unsupported DAG node')
        values.append(value)
    return values, context


def decode_dag(record):
    values,context=decode_dag_nodes(record)
    return values[record['root']],context


def encode_dag(expr, context, template=None):
    nodes = []; memo = {}

    def visit(e):
        if e in memo:
            return memo[e]
        kind = e[0]
        if kind == 'q':
            record = dict(type='rational', numerator=str(e[1]), denominator=str(e[2]))
        elif kind == 'bracket':
            record = dict(type='bracket', kind=e[1], labels=list(e[2:]))
        elif kind == 'parameter':
            record = dict(type='parameter', name=e[1])
        elif kind == 'power':
            record = dict(type='power', base=visit(e[1]), exponent=e[2])
        else:
            record = dict(type=kind, children=[visit(child) for child in children(e)])
        memo[e] = len(nodes); nodes.append(record)
        return memo[e]

    root = visit(expr)
    if template is not None:
        if Context.from_dag(template) != context:
            raise ValueError('original generator contract changed')
        rows = template['relations']; refs = template.get('references', [])
    else:
        rows = [[str(dict(r.members).get(p, Fraction(0))) for p in context.labels] for r in context.relations]
        refs = [context.labels.index(p)+1 for p in context.references]
    return dict(schema='spinor-factor-dag-v1', labels=list(context.labels), relations=rows,
                references=refs, nodes=nodes, root=root)
