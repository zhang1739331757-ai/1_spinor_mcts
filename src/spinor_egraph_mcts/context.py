"""Immutable, exact momentum contexts; aliases never imply equal momenta."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def exact(value):
    if type(value) not in (int, str):
        raise ValueError('exact integer or rational string required')
    if len(str(value)) > 4096:
        raise ValueError('coefficient allocation bound')
    q = Fraction(value)
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 8192:
        raise ValueError('coefficient bit bound')
    return q


@dataclass(frozen=True)
class Momentum:
    id: str
    role: str = 'declared-massless'


@dataclass(frozen=True)
class Relation:
    id: str
    members: tuple[tuple[str, Fraction], ...]
    scope: str
    provenance: str


@dataclass(frozen=True)
class Context:
    momenta: tuple[Momentum, ...]
    relations: tuple[Relation, ...] = ()
    references: tuple[str, ...] = ()
    original_guards: tuple[str, ...] = ()
    problem_binding: str | None = None

    def __post_init__(self):
        ids = self.labels
        if self.problem_binding is not None and (type(self.problem_binding) is not str
                or len(self.problem_binding)!=64 or any(c not in '0123456789abcdef' for c in self.problem_binding)):
            raise ValueError('canonical full problem/domain binding required')
        if not ids or len(set(ids)) != len(ids) or any(type(x) is not str or not x for x in ids):
            raise ValueError('unique nonempty momentum identities required')
        if len(ids) > 64:
            raise ValueError('context label capacity')
        if len(set(self.references)) != len(self.references) or not set(self.references) <= set(ids):
            raise ValueError('invalid reference identities')
        if any(m.role not in ('external', 'shared-cut', 'declared-massless', 'reference') for m in self.momenta):
            raise ValueError('unsupported momentum type; off-shell requires another algebra')
        if len({r.id for r in self.relations}) != len(self.relations):
            raise ValueError('duplicate relation identity')
        for row in self.relations:
            labels = [x for x, _ in row.members]
            if (not row.id or not row.scope or not row.provenance or not labels
                    or len(set(labels)) != len(labels) or not set(labels) <= set(ids)
                    or set(labels).intersection(self.references)):
                raise ValueError('invalid scoped momentum generator')
            if any(type(q) is not Fraction or not q for _, q in row.members):
                raise ValueError('nonzero exact rational relation members required')

    @property
    def labels(self):
        return tuple(m.id for m in self.momenta)

    def record(self):
        result=dict(schema='spinor-egraph-context-v1',
                    momenta=[dict(id=m.id, role=m.role) for m in self.momenta],
                    relations=[dict(id=r.id, scope=r.scope, provenance=r.provenance,
                                    members=[[p, str(q)] for p, q in r.members]) for r in self.relations],
                    references=list(self.references), original_guards=list(self.original_guards))
        if self.problem_binding is not None:result.update(schema='spinor-egraph-context-v2',problem_binding=self.problem_binding)
        return result

    @property
    def sha256(self):
        return digest(self.record())

    @classmethod
    def from_record(cls,record):
        fields={'schema','momenta','relations','references','original_guards'}
        bound=record.get('schema')=='spinor-egraph-context-v2'
        if bound:
            fields.add('problem_binding')
            if type(record.get('problem_binding')) is not str:raise ValueError('bound context requires its full problem identity')
        if set(record)!=fields or record['schema'] not in ('spinor-egraph-context-v1','spinor-egraph-context-v2'):
            raise ValueError('unknown exact context record')
        return cls(tuple(Momentum(m['id'],m['role']) for m in record['momenta']),
            tuple(Relation(r['id'],tuple((p,exact(q)) for p,q in r['members']),r['scope'],r['provenance'])
                  for r in record['relations']),tuple(record['references']),tuple(record['original_guards']),record.get('problem_binding'))

    @classmethod
    def from_dag(cls, dag):
        labels = tuple(dag['labels'])
        refs = tuple(labels[i - 1] for i in dag.get('references', [])
                     if type(i) is int and 1 <= i <= len(labels))
        if len(refs) != len(dag.get('references', [])):
            raise ValueError('invalid reference positions')
        rows = []
        for i, row in enumerate(dag['relations']):
            if len(row) != len(labels):
                raise ValueError('relation width differs')
            parsed = [(p, exact(q)) for p, q in zip(labels, row)]
            rows.append(Relation(f'declared-{i}', tuple((p, q) for p, q in parsed if q),
                                 'whole-input', 'original DAG generator in declared order'))
        return cls(tuple(Momentum(p, 'reference' if p in refs else 'declared-massless') for p in labels),
                   tuple(rows), refs)

    @classmethod
    def from_example(cls, record):
        if record['schema'] != 'spinor-egraph-context-v1-draft':
            raise ValueError('unknown context example')
        momenta = []
        for m in record['momenta']:
            if m['dimension'] != 4 or m['mass_shell'] != 'massless':
                raise ValueError('only declared four-dimensional massless momenta supported')
            momenta.append(Momentum(m['id'], m['role']))
        rows = tuple(Relation(r['id'], tuple((x['momentum_id'], exact(x['coefficient'])) for x in r['members']),
                              r['scope_id'], r['provenance']) for r in record['relation_generators'])
        if set(record['active_generator_ids']) != {r.id for r in rows}:
            raise ValueError('active generator set mismatch')
        context = cls(tuple(momenta), rows)
        mapping = record['label_view']['mapping']
        if ({x['momentum_id'] for x in mapping} != set(context.labels)
                or len(mapping) != len(context.labels)
                or len({x['tool_label'] for x in mapping}) != len(mapping)):
            raise ValueError('tool label view must be bijective')
        vertices = {v['id']: v for v in record['vertices']}
        if len(vertices) != len(record['vertices']):
            raise ValueError('duplicate vertex identity')
        incidence = {}
        for row in rows:
            edges = vertices[row.scope]['half_edges']
            if len({e['momentum_id'] for e in edges}) != len(edges):
                raise ValueError('repeated half edge')
            values = {}
            for e in edges:
                sign = e['outgoing_sign']
                if type(sign) is not int or sign not in (-1, 1):
                    raise ValueError('explicit outgoing orientation required')
                values[e['momentum_id']] = Fraction(sign)
                incidence.setdefault(e['momentum_id'], []).append(sign)
            if dict(row.members) != values:
                raise ValueError('relation does not match declared vertex incidence')
        for m in momenta:
            signs = incidence.get(m.id, [])
            if m.role == 'shared-cut' and (len(signs) != 2 or sum(signs) != 0):
                raise ValueError('shared cut needs two opposite half edges')
        return context
