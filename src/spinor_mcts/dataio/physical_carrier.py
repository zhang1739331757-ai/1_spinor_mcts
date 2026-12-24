"""Bounded metadata projection. Embedded paths are never opened."""
import json
from pathlib import Path
from ..core.tool_task_v2 import digest

def project(record, source_sha256):
    if record.get('schema')=='spinor-api-domain-carrier-v2':
        if (set(record)!={'schema','source_sha256','original_poles','original_nonzero_guards','problem_binding'}
                or record['source_sha256']!=source_sha256 or type(record['original_nonzero_guards']) is not list
                or len(record['original_nonzero_guards'])>4096):raise ValueError('guarded API carrier fields/source binding')
        binding=record['problem_binding']
        if binding is not None and (type(binding) is not str or len(binding)!=64 or any(c not in '0123456789abcdef' for c in binding)):
            raise ValueError('guarded API carrier problem binding')
        result=dict(schema='physical-carrier-context-v2',source_sha256=source_sha256,
                    original_poles=record['original_poles'],original_nonzero_guards=record['original_nonzero_guards'],
                    problem_binding=binding,scope='declared-domain-only',physical_parity_certified=False)
        result['sha256']=digest(result);return result
    if record.get('schema')=='spinor-api-domain-carrier-v1':
        if set(record)!={'schema','source_sha256','original_poles'} or record['source_sha256']!=source_sha256:
            raise ValueError('API carrier fields or source binding')
        result=dict(schema='physical-carrier-context-v1',source_sha256=source_sha256,
                    original_poles=record['original_poles'],scope='declared-domain-only',
                    physical_parity_certified=False)
        result['sha256']=digest(result)
        return result
    if record.get('schema') != 'fresh-six-gluon-coefficient-carrier-v1':
        raise ValueError('unsupported carrier schema')
    if record.get('source', {}).get('sha256') != source_sha256:
        raise ValueError('carrier source binding')
    case=record.get('case', {}); meta=record.get('metadata', {})
    order=case.get('order')
    if order is not None and (len(order)!=6 or sorted(order)!=list(range(1,7))):raise ValueError('carrier color order')
    for key in ('helicities','references'):
        if record.get(key) is not None and len(record[key])!=6:raise ValueError('carrier leg arity')
    result=dict(schema='physical-carrier-context-v1', source_sha256=source_sha256,
        leg_roles=record.get('leg_roles',{str(i):'external' for i in order} if order else None), reference_legs=record.get('references'),
        helicity=record.get('helicities'),
        color=dict(order=case.get('order'), basis=case.get('color_basis'),
                   definition=meta.get('color_basis_definition'), normalization=meta.get('color_normalization')),
        convention=meta.get('convention'), global_prefactor=meta.get('global_prefactor'),
        original_poles=record.get('original_poles',meta.get('original_poles', [])),
        phase=record.get('phase_mod4'), scope='scope-pending', physical_parity_certified=False)
    result['sha256']=digest(result)
    return result

def load(path, source_sha256):
    p=Path(path)
    if p.stat().st_size>64*1024*1024:raise ValueError('carrier allocation bound')
    record=json.loads(p.read_bytes())
    if record.get('schema')!='spinor-api-domain-carrier-v2' and p.stat().st_size>1024*1024:raise ValueError('carrier allocation bound')
    return project(record,source_sha256)


def separate_declared(source,spec=None,bindings=()):
    """Separate explicitly bound product factors; never identify a tree by its formula.

    Bindings are declaration data (vertex, root-child occurrence). Reconstruction
    is algebraic; using an extracted object as a certified physical tree still
    requires the generation/source certificate owned by the physical pipeline.
    """
    from ..frontend.physics.compiler import structural_objects
    from .cut_structure import Builder,fragment,normalize
    inventory=structural_objects(source,spec)
    if spec is None:
        if bindings:raise ValueError('tree bindings require declared metadata')
        return inventory
    record=spec.record
    declared=record['relations']
    if source.record['labels']!=declared['labels'] or source.record['relations']!=[r['coefficients'] for r in declared['rows']]:
        raise ValueError('declared generators/labels differ; explicit source adapter required')
    if not bindings:return inventory
    node=source.nodes[source.root]
    if node['type']!='multiply':raise ValueError('declared factor separation requires a product region')
    vertices={v['id']:v for v in record['tree_vertices']};chosen=set();objects=[];seen=set()
    from .factor_context import topology
    _,supports=topology(source)
    for binding in bindings:
        vertex=binding['vertex'];path=binding['occurrence']
        if vertex not in vertices or vertex in seen or len(path)!=1 or type(path[0]) is not int or not 0<=path[0]<len(node['children']):raise ValueError('invalid declared tree binding')
        position=path[0]
        if position in chosen:raise ValueError('overlapping tree bindings')
        chosen.add(position);seen.add(vertex);index=node['children'][position]
        allowed={e['id'] for e in record['external_legs'] if e['vertex']==vertex}
        allowed.update(e['id'] for e in record['cut_edges'] if any(end['vertex']==vertex for end in e['ends']))
        if not supports[index]<=allowed:raise ValueError('tree factor crosses undeclared boundary')
        objects.append(dict(vertex=vertex,occurrence=path,dag=fragment(source,index).record,
                            declaration=vertices[vertex],physical_ready=False))
    b=Builder();mapping=b.import_dag(source)
    coefficient=b.export(source,b.mul(mapping[j] for k,j in enumerate(node['children']) if k not in chosen))
    # Reinsert the very same occurrence IDs, including repeated shared DAG factors.
    rebuilt=b.export(source,b.mul(mapping[j] for j in node['children']))
    if rebuilt.digest!=normalize(source).digest:raise ValueError('declared partition reconstruction')
    roles={e['id']:'external' for e in record['external_legs']}
    roles.update({e['id']:'shared-cut' for e in record['cut_edges']})
    return dict(inventory,tree_objects=objects,algebraic_coefficient=coefficient.record,
        leg_roles=roles,shared_legs=[e['id'] for e in record['cut_edges']],
        color=record['color_treatment'],helicity={e['id']:e.get('helicity') for e in record['external_legs']},
        reference_legs=list(source.constraints.references),
        source_factor_assignment='explicit-occurrence-binding',generation_permitted=False,
        reconstruction=dict(source=source.digest,endpoint=rebuilt.digest,proof='exact product occurrence partition'),
        source_domain_retained=True,original_guards=record['domain']['additional_guards'],
        physical_ready=False)


def domain_guards(source, carrier):
    """Translate declared outgoing momentum/reference poles into exact guards.

    Overall nonzero convention factors do not change a pole's zero locus.
    This is domain preservation, not a physical amplitude or parity certificate.
    Unknown declarations fail closed rather than disappearing from the domain.
    """
    from itertools import combinations
    from .cut_structure import Builder
    poles=(carrier or {}).get('original_poles',[])
    if not isinstance(poles,list) or len(poles)>4096:raise ValueError('carrier pole allocation/schema')
    extra=(carrier or {}).get('original_nonzero_guards',[])
    if not isinstance(extra,list) or len(extra)>4096:raise ValueError('original guard DAG allocation/schema')
    if not poles and not extra:return None,None
    b=Builder();guards=[];labels=set(source.record['labels'])
    def bracket(kind,a,c):
        if a==c:return b.zero
        sign=1 if a<c else -1
        return b.mul([b.rat(sign),b.intern(dict(type='bracket',kind=kind,labels=sorted([a,c])))])
    for pole in poles:
        if not isinstance(pole,list) or len(pole)<3:raise ValueError('unsupported carrier pole')
        kind,*legs=pole
        if any(type(x) not in (int,str) or str(x) not in labels for x in legs):raise ValueError('carrier pole legs')
        legs=list(map(str,legs))
        if kind in ('reference_angle','reference_square'):
            if len(legs)!=2:raise ValueError('reference pole arity')
            value=bracket('a' if kind=='reference_angle' else 's',*legs)
        elif kind=='momentum_square':
            if len(set(legs))!=len(legs):raise ValueError('repeated momentum leg')
            value=b.add(b.mul([bracket('a',a,c),bracket('s',a,c)]) for a,c in combinations(legs,2))
        else:raise ValueError('unsupported carrier pole kind')
        if value==b.zero:raise ValueError('identically zero carrier pole')
        guards.append(b.power(value,-1))
    from .cut_dag import CutDAG
    for raw in extra:
        guard=CutDAG(raw)
        if guard.constraints!=source.constraints:raise ValueError('original guard DAG context differs')
        mapping=b.import_dag(guard);value=mapping[guard.root]
        # Do not normalize/sum away a source nonzero assumption, even when
        # several guards cancel algebraically as a rational sum.
        if value==b.zero:raise ValueError('identically zero original nonzero guard')
        guards.append(b.power(value,-1))
    # Keep separate guards even if their rational sum cancels.
    result=b.export(source,b.intern(dict(type='add',children=guards)))
    receipt=dict(schema='carrier-domain-guards-v1',carrier=digest(carrier),guards=result.digest,
        declarations=poles,scope='declared pole nonzero loci; no physical certification')
    if (carrier or {}).get('schema')=='physical-carrier-context-v2':
        receipt.update(original_nonzero_guard_digests=[CutDAG(g).digest for g in extra],problem_binding=carrier.get('problem_binding'),
            scope='all declared pole and explicit original nonzero loci; no physical certification')
    return result,receipt
