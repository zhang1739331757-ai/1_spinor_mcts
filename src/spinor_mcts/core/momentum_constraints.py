"""Exact signed relations for four-dimensional massless cut kinematics."""
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from math import gcd,lcm
import hashlib,json

CONSTRAINT_VERSION='signed-massless-momentum-relations-v1'

@dataclass(frozen=True)
class MomentumConstraints:
    labels: tuple[str,...]
    relations: tuple[tuple[Fraction,...],...]
    references: tuple[int,...]=()

    def __post_init__(self):
        if type(self.labels) is not tuple or len(set(self.labels))!=len(self.labels) or len(self.labels)<2:raise ValueError('unique labels required')
        if any(type(x) is not str or not x for x in self.labels):raise ValueError('invalid label')
        if type(self.references) is not tuple or any(type(x) is not int or not 1<=x<=len(self.labels) for x in self.references):raise ValueError('invalid reference indices')
        rows=[]
        for row in self.relations:
            if len(row)!=len(self.labels):raise ValueError('relation width differs')
            if any(type(x) not in (int,Fraction) for x in row):raise ValueError('exact rational coefficients required')
            row=tuple(Fraction(x) for x in row)
            if any(row[i-1] for i in self.references):raise ValueError('reference spinor cannot enter momentum conservation')
            if not any(row):raise ValueError('zero relation')
            den=lcm(*(x.denominator for x in row));ints=[int(x*den) for x in row];div=reduce(gcd,(abs(x) for x in ints if x))
            sign=1 if next(x for x in ints if x)>0 else -1
            rows.append(tuple(Fraction(sign*x,div) for x in ints))
        object.__setattr__(self,'relations',tuple(sorted(set(rows))))

    def record(self):
        return dict(version=CONSTRAINT_VERSION,labels=list(self.labels),references=list(self.references),
                    dimension=4,massless=True,relations=[[[x.numerator,x.denominator] for x in r] for r in self.relations])
    @property
    def digest(self):return hashlib.sha256(json.dumps(self.record(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    @classmethod
    def from_record(cls,r):
        if r.get('version')!=CONSTRAINT_VERSION or r.get('dimension')!=4 or r.get('massless') is not True:raise ValueError('unsupported kinematics')
        return cls(tuple(r['labels']),tuple(tuple(Fraction(*x) for x in row) for row in r['relations']),tuple(r['references']))
    @classmethod
    def from_legacy(cls,context):
        if not context.massless or context.dimension!=4:raise ValueError('requires 4D massless context')
        return cls(tuple(str(i) for i in range(1,context.n_particles+1)),
                   (tuple(Fraction(1) for _ in range(context.n_particles)),) if context.total_momentum_zero else ())


def generator_normalization_map(labels, relations, references=()):
    """Retain every declared generator and its exact scale to canonical rows.

    This is not an RREF map: distinct row spaces never license action merging.
    """
    raw=tuple(tuple(Fraction(x) for x in row) for row in relations)
    normalized=MomentumConstraints(tuple(labels),raw,tuple(references))
    mapping=[]
    for index,row in enumerate(raw):
        singleton=MomentumConstraints(tuple(labels),(row,),tuple(references)).relations[0]
        target=normalized.relations.index(singleton)
        pivot=next(i for i,x in enumerate(singleton) if x)
        scale=row[pivot]/singleton[pivot]
        if any(a!=scale*b for a,b in zip(row,singleton)):raise ValueError('generator map proof')
        mapping.append(dict(original_index=index,canonical_index=target,scale=[scale.numerator,scale.denominator],
                            original=[[x.numerator,x.denominator] for x in row]))
    return dict(schema='momentum-generator-normalization-map-v1',constraints=normalized.record(),mapping=mapping)
