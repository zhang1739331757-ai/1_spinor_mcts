"""Typed, source-bound eclass basis selection followed by an ordinary rule."""
from dataclasses import dataclass,asdict
from .context import digest

MOVE_PROFILE='contextual-eclass-moves-v2'
ORDINARY_SCHEMA='spinor-egraph-eclass-move-v1'
SIGNED_SCHEMA='spinor-egraph-signed-eclass-move-v1'

@dataclass(frozen=True)
class EclassMove:
    context_sha256:str
    source_sha256:str
    basis_dag:dict
    primitive:object
    schema:str='spinor-egraph-eclass-move-v1'

    @property
    def sha256(self):return digest(asdict(self))
    @property
    def path(self):return self.primitive.path
    @property
    def rule(self):return 'eclass-apply-v1'
    @property
    def relation_id(self):return self.primitive.relation_id


def parse_action(raw):
    from .rules import Action
    record=dict(raw)
    if record.get('schema') in (ORDINARY_SCHEMA,SIGNED_SCHEMA):
        if set(record)!={'schema','context_sha256','source_sha256','basis_dag','primitive'}:
            raise ValueError('closed eclass move record required')
        primitive=parse_action(record['primitive'])
        if not isinstance(primitive,Action):raise ValueError('nested eclass selections are not primitive rules')
        return EclassMove(record['context_sha256'],record['source_sha256'],record['basis_dag'],primitive,record['schema'])
    record['path']=tuple(record['path']);record['positions']=tuple(record['positions'])
    if record['endpoints'] is not None:record['endpoints']=tuple(record['endpoints'])
    if record.get('contraction') is not None:record['contraction']=tuple(tuple(x) for x in record['contraction'])
    if record.get('factor_bindings') is not None:record['factor_bindings']=tuple((t,tuple(indices)) for t,indices in record['factor_bindings'])
    return Action(**record)


def signature(context):
    return context.labels,context.references,tuple(tuple(dict(r.members).get(p,0) for p in context.labels) for r in context.relations)


def checked_basis(current,context,move,equations):
    from .expressions import decode_dag
    from .proof import normalized_congruence_classes
    if move.schema not in (ORDINARY_SCHEMA,SIGNED_SCHEMA) or move.context_sha256!=context.sha256 or move.source_sha256!=digest(current):
        raise ValueError('eclass move current source/context binding')
    basis,bc=decode_dag(move.basis_dag)
    if signature(bc)!=signature(context) or move.primitive.context_sha256!=context.sha256 or move.primitive.source_sha256!=digest(basis):
        raise ValueError('eclass move basis/primitive binding')
    if move.schema==SIGNED_SCHEMA:
        from .proof import signed_equality_closure
        equations=signed_equality_closure(equations)
    classes=normalized_congruence_classes(equations,(current,basis))
    if classes[0]!=classes[1]:raise ValueError('eclass basis is not justified by this prefix')
    return basis
