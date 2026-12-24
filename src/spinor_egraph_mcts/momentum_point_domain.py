"""Independent decoding of complete raw-guard momentum-point domains.

The point proves nonemptiness only. Identity replay and owner authority remain
separate requirements. No chart pivot, gauge, or equality premise is inferred.
"""
from fractions import Fraction as Q

SCHEMA = 'spinor-egraph-unrestricted-momentum-domain-v1'


def chart_for(dag):
    return dict(schema=SCHEMA, labels=dag.record['labels'], relations=dag.record['relations'])


def validate_chart(chart, labels, rows):
    if (type(chart) is not dict or set(chart) != {'schema', 'labels', 'relations'}
            or chart['schema'] != SCHEMA or chart['labels'] != labels
            or [[Q(x) for x in row] for row in chart['relations']] != [[Q(x) for x in row] for row in rows]):
        raise ValueError('complete unrestricted momentum domain binding required')


def verify_witness(dag, witness, *, check=lambda: None):
    """Recompute every row and reachable inverse condition without Native code."""
    if type(witness) is not dict or set(witness) != {'point', 'verification'}:
        raise ValueError('closed exact momentum witness required')
    point = witness['point']; labels = dag.record['labels']; rows = dag.record['relations']
    if len(labels) > 256 or len(rows) > 64 or len(dag.nodes) > 100000:
        raise OverflowError('complete exact momentum witness capacity')
    if (type(point) is not dict or set(point) != {'schema', 'source', 'point', 'scope', 'identity_test'}
            or point['schema'] != 'exact-multirow-momentum-point-v1' or point['source'] != dag.digest
            or point['scope'] != 'nonempty original inverse domain only;not an equality test'
            or point['identity_test'] is not False or type(point['point']) is not dict
            or set(point['point']) != set(labels)):
        raise ValueError('full original exact-point binding required')
    parsed = {}
    for label in labels:
        check(); items = point['point'][label]
        if type(items) is not list or len(items) != 4 or any(type(x) is not str or len(x) > 10000 for x in items):
            raise ValueError('four bounded exact rational components required')
        values = tuple(Q(x) for x in items)
        if any(str(q) != raw or max(abs(q.numerator).bit_length(), q.denominator.bit_length()) > 32768
               for q, raw in zip(values, items)):
            raise ValueError('bounded canonical rational components required')
        parsed[label] = values
    for row in rows:
        for alpha in (0, 1):
            for beta in (0, 1):
                check()
                if sum((Q(c) * parsed[p][alpha] * parsed[p][2 + beta] for p, c in zip(labels, row)), Q(0)):
                    raise ValueError('original complete momentum row violated')
    # Native point records use det(lambda). The physical source evaluator uses
    # -det(lambda). Reflect one lambda component, preserving every zero momentum
    # tensor while making both bracket conventions agree exactly.
    spinors = dict(a={p: (-v[0], v[1]) for p, v in parsed.items()},
                   s={p: (v[2], v[3]) for p, v in parsed.items()})
    def children(node):
        return node.get('children', [node['base']] if node['type'] == 'power' else [])
    active = set(); todo = [dag.root]
    while todo:
        check(); i = todo.pop()
        if i not in active:
            active.add(i); todo.extend(children(dag.nodes[i]))
    inverses = [i for i in sorted(active) if dag.nodes[i]['type'] == 'power' and dag.nodes[i]['exponent'] < 0]
    needed = set(); todo = [dag.nodes[i]['base'] for i in inverses]
    while todo:
        check(); i = todo.pop()
        if i not in needed:
            needed.add(i); todo.extend(children(dag.nodes[i]))
    values = {}
    for i in sorted(needed):
        check(); node = dag.nodes[i]; kind = node['type']
        if kind == 'rational': value = Q(int(node['numerator']), int(node['denominator']))
        elif kind == 'parameter':
            if node['name'] not in {f'x1[{j}]' for j in range(1, 6)}:
                raise ValueError('unknown scalar parameter in exact-point domain')
            value = Q(int(node['name'][3:-1]) + 7)
        elif kind == 'bracket':
            a, b = (spinors[node['kind']][p] for p in node['labels'])
            value = a[0] * b[1] - a[1] * b[0]
            if node['kind'] == 'a': value = -value
        elif kind == 'add': value = sum((values[j] for j in node['children']), Q(0))
        elif kind == 'multiply':
            value = Q(1)
            for j in node['children']:
                value *= values[j]
                if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 32768:
                    raise OverflowError('exact inverse evaluation capacity')
        elif kind == 'power':
            base = values[node['base']]; exponent = node['exponent']
            if base not in (0, 1, -1) and abs(exponent) * max(abs(base.numerator).bit_length(), base.denominator.bit_length()) > 65536:
                raise OverflowError('exact inverse power capacity')
            value = base ** exponent
        else: raise ValueError('unknown exact-point domain node')
        if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 32768:
            raise OverflowError('exact inverse evaluation capacity')
        values[i] = value
    if any(not values[dag.nodes[i]['base']] for i in inverses):
        raise ValueError('original nonzero condition failed at supplied point')
    expected = dict(original_rows=len(rows), labels=len(labels), original_inverse_conditions=len(inverses),
                    original_inverse_base_nodes_evaluated=len(needed), all_complete_momenta_exactly_zero=True,
                    all_original_inverse_bases_nonzero=True, identity_test=False, Native_identity_test=False)
    receipt = witness['verification']
    if (type(receipt) is not dict or receipt != expected or set(receipt) != set(expected)
            or any(type(receipt[k]) is not type(v) for k, v in expected.items())):
        raise ValueError('independently recomputed exact-point receipt differs')
    return spinors
