"""Exact common points of *owned* published proof domains, no identity sampling.

Supported tools: independently accepted context-closure and free-ring factor with explicit original
and intermediate guards. Nongauged projective, minor-map-v1 and free domains
retain every condition. Unknown codecs fail closed.
"""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,random,time
from .context import digest
from .expressions import decode_dag
from .decoding_cache import memoized_decoding
from .normalization_cache import memoized_normalization


class UnsupportedDomain(ValueError):pass


def rebuild_guards(source,endpoint,extra_sources):
    from spinor_mcts.dataio.cut_structure import Builder,fragment
    builder=Builder();guards=[];seen=set()
    for dag in [source,endpoint,*extra_sources]:
        if dag.constraints!=source.constraints:raise ValueError('domain constraints differ')
        pending=[dag.root];reachable=set()
        while pending:
            i=pending.pop()
            if i in reachable:continue
            reachable.add(i);node=dag.nodes[i]
            pending.extend(node.get('children',[node['base']] if node['type']=='power' else []))
            if node['type']=='power' and node['exponent']<0:
                base=fragment(dag,node['base'])
                if base.digest in seen:continue
                seen.add(base.digest);value=builder.import_dag(base)[base.root];guards.append(builder.power(value,-1))
    return builder.export(source,builder.intern(dict(type='add',children=guards)) if guards else builder.zero)


def published_domain(domain,directory,inputs,*,check=lambda:None):
    from spinor_mcts.dataio.cut_dag import CutDAG
    from spinor_mcts.replay.physical_domain import SpinorChart
    kind=domain.get('kind')
    fields={'joint-exact-chart-domain':{'kind','chart','guards','pointwise_extension','guard_source'},
        'joint-exact-rational-momentum-point-domain':{'kind','guard_source','witness','pointwise_extension','identity_test'},
        'joint-minor-domain':{'kind','audit','pointwise_extension','guard_source'},
        'free-spinor-open-domain':{'kind','scope','guard_source'}}
    if kind not in fields or set(domain)!=fields[kind] or kind!='free-spinor-open-domain' and domain['pointwise_extension'] is not False:
        raise UnsupportedDomain('complete supported published domain required')
    publication=domain['guard_source'];fields={'schema','file','file_sha256','dag_sha256','ordered_input_digests','extraction'}
    if (set(publication)!=fields or publication['schema']!='direct-joint-guard-source-v1'
            or publication['file']!='joint-guards-original.json'
            or publication['extraction']!='all reachable inverse bases before normalization; separate inverses; exact fragment deduplication'
            or publication['ordered_input_digests']!=[d.digest for d in inputs]):raise ValueError('published guard source/input binding differs')
    directory=Path(directory).resolve();path=(directory/publication['file']).resolve()
    if not path.is_relative_to(directory):raise ValueError('domain body escapes its owned directory')
    body=path.read_bytes()
    if len(body)>64*1024*1024 or hashlib.sha256(body).hexdigest()!=publication['file_sha256']:raise ValueError('guard body bytes/hash differ')
    dag=CutDAG(json.loads(body));rebuilt=rebuild_guards(inputs[0],inputs[1],inputs[2:])
    if dag.digest!=publication['dag_sha256'] or dag.record!=rebuilt.record:raise ValueError('guard body does not extract the complete original inverse domain')
    rows=dag.record['relations']
    if kind=='joint-exact-rational-momentum-point-domain':
        from .momentum_point_domain import verify_witness,chart_for
        if domain['identity_test'] is not False:raise ValueError('a nonempty point cannot certify identity')
        verify_witness(dag,domain['witness'],check=check)
        return dag,chart_for(dag)
    if kind=='joint-minor-domain':
        from .minor_domain import published_minor
        return dag,published_minor(domain,directory,dag)
    if kind=='free-spinor-open-domain':
        if rows or domain['scope']!='rational identity on source and endpoint nonzero guards':raise UnsupportedDomain('unknown free-domain scope')
        return dag,dict(schema='spinor-egraph-free-domain-v1',labels=dag.record['labels'],relations=[])
    if len(rows)!=1 or any(Q(q) not in (-1,1) for q in rows[0]) or len(rows[0])<4:raise UnsupportedDomain('only one signed nondegenerate projective row is supported')
    expected=SpinorChart(dag.record['labels'],rows,gauge=False).record
    if domain['chart']!=expected:raise UnsupportedDomain('unknown chart or changed pivot/gauge/coverage')
    guard=domain['guards']
    if (set(guard)!={'kind','point','guards','pivot_nonzero','coverage_evidence'} or guard['kind']!='exact-nonempty-witness'
            or guard['coverage_evidence']!=expected or guard['pivot_nonzero'] is not True):raise ValueError('guard/chart witness binding differs')
    nodes=[dict(dag=dag.digest,node=n['base']) for n in dag.nodes if n['type']=='power' and n['exponent']<0]
    if guard['guards']!=nodes:raise ValueError('a published nonzero condition was omitted or changed')
    return dag,expected


def spinors_from_point(chart,parameters):
    labels=chart['labels'];p,q=chart['pivots'];row=dict(zip(labels,map(Q,chart['relations'][0])));free=labels[:-2]
    if [p,q]!=labels[-2:] or chart['schema']!='physical-projective-spinor-chart-v2':raise UnsupportedDomain('unknown point chart')
    if set(parameters)!=set(chart['parameters']):raise ValueError('complete chart point required')
    z={x:Q(parameters['z'+str(i)]) for i,x in enumerate(labels)};scale={x:Q(parameters['scale'+str(i)]) for i,x in enumerate(labels)}
    t={x:[Q(parameters[f't{i}_{b}']) for b in range(2)] for i,x in enumerate(free)};t[p]=[Q(0)]*2;t[q]=[Q(0)]*2
    for b in range(2):
        s=sum((row[x]*t[x][b] for x in free),Q(0));v=sum((row[x]*z[x]*t[x][b] for x in free),Q(0))
        t[p][b]=(v-z[q]*s)/((z[q]-z[p])*row[p]);t[q][b]=(-s-row[p]*t[p][b])/row[q]
    return {'a':{x:(scale[x],scale[x]*z[x]) for x in labels},'s':{x:tuple(v/scale[x] for v in t[x]) for x in labels}}


def _reachable(dag):
    seen=set();todo=[dag.root]
    while todo:
        i=todo.pop()
        if i in seen:continue
        seen.add(i);n=dag.nodes[i];todo.extend(n.get('children',[n['base']] if n['type']=='power' else []))
    return seen


def values_at(dag,spinors,scalar_parameters=None):
    reachable=_reachable(dag)
    values=[]
    for i,n in enumerate(dag.nodes):
        if i not in reachable:values.append(None);continue
        kind=n['type']
        if kind=='rational':v=Q(n['numerator'])/Q(n['denominator'])
        elif kind=='bracket':
            a,b=(spinors[n['kind']][p] for p in n['labels']);v=a[0]*b[1]-a[1]*b[0]
            # Native physical-domain convention: angle=-det(lambda), square=det(tilde).
            if n['kind']=='a':v=-v
        elif kind=='parameter':
            name=n['name']
            if name not in {f'x1[{i}]' for i in range(1,6)} or scalar_parameters is None or name not in scalar_parameters:
                raise UnsupportedDomain('complete declared scalar-parameter point required')
            v=Q(scalar_parameters[name])
        elif kind=='power':v=values[n['base']]**n['exponent']
        elif kind=='add':v=sum((values[i] for i in n['children']),Q(0))
        elif kind=='multiply':
            v=Q(1)
            for i in n['children']:v*=values[i]
        else:raise UnsupportedDomain('parameter-dependent guard evaluation not supported')
        values.append(v)
    return values


def _random_spinors(labels,rows,rng,check):
    """Exact rational kernel solve of every declared momentum row."""
    lam={p:(Q(rng.randint(1,31)),Q(rng.randint(1,31))) for p in labels}
    matrix=[[Q(q)*lam[p][a] for p,q in zip(labels,row)] for row in rows for a in (0,1)]
    rank=0;pivots=[]
    for column in range(len(labels)):
        check();pivot=next((i for i in range(rank,len(matrix)) if matrix[i][column]),None)
        if pivot is None:continue
        matrix[rank],matrix[pivot]=matrix[pivot],matrix[rank];q=matrix[rank][column];matrix[rank]=[x/q for x in matrix[rank]]
        for i in range(len(matrix)):
            if i!=rank:
                q=matrix[i][column];matrix[i]=[x-q*y for x,y in zip(matrix[i],matrix[rank])]
        pivots.append(column);rank+=1
        if rank==len(matrix):break
    free=[i for i in range(len(labels)) if i not in pivots];tilde={p:[Q(rng.randint(1,31)),Q(rng.randint(1,31))] for p in labels}
    for i,column in enumerate(pivots):
        for beta in (0,1):tilde[labels[column]][beta]=-sum((matrix[i][j]*tilde[labels[j]][beta] for j in free),Q(0))
    return dict(a=lam,s={p:tuple(v) for p,v in tilde.items()})


def _chart_holds(chart,sp):
    schema=chart['schema']
    if schema=='spinor-egraph-nongauged-minor-domain-v1':
        from .minor_domain import holds
        return holds(chart,sp)
    if schema in ('spinor-egraph-free-domain-v1','spinor-egraph-unrestricted-momentum-domain-v1'):return True
    if schema!='physical-projective-spinor-chart-v2':raise UnsupportedDomain('unknown composed chart')
    p,q=chart['pivots']
    return (all(sp['a'][x][0] for x in chart['labels'])
        and bool(sp['a'][p][0]*sp['a'][q][1]-sp['a'][p][1]*sp['a'][q][0]))


def common_point(domains,additional_sources,original_guards,*,check=lambda:None,allow_covariant_orbit=False,
                 product_sources=(),product_symmetries=()):
    """One exact point of every condition; never a sampled equality certificate."""
    if type(allow_covariant_orbit) is not bool:raise ValueError('explicit covariant-domain opt-in required')
    if type(product_sources) not in (tuple,list) or len(product_sources)>64:
        raise ValueError('complete bounded typed product source list required')
    if type(product_symmetries) not in (tuple,list) or len(product_symmetries)+len(product_sources)>64:
        raise ValueError('complete bounded typed product symmetry list required')
    product_guards=[];product_inputs=[]
    if product_sources:
        from .product_source_bridge import _require as require_product
        from spinor_mcts.dataio.cut_dag import CutDAG
        for product in product_sources:
            require_product(product);body=product.record()['proof'];problem=product.problem
            product_guards.extend(CutDAG(raw) for raw in problem.guards.values())
            product_inputs.extend([CutDAG(problem.source),CutDAG(body['independent_reference'])])
    if product_symmetries:
        from .product_symmetry import _require as require_symmetry
        from spinor_mcts.dataio.cut_dag import CutDAG
        for symmetry in product_symmetries:
            require_symmetry(symmetry);body=symmetry.source.record()['proof'];problem=symmetry.problem
            product_guards.extend(CutDAG(raw) for raw in problem.guards.values())
            product_inputs.extend([CutDAG(problem.source),CutDAG(body['independent_reference'])])
    original_guards=[*original_guards,*product_guards]
    additional_sources=[*additional_sources,*product_inputs]
    all_dags={d.digest:d for d,_,_ in domains}
    for d in [*additional_sources,*original_guards]:all_dags[d.digest]=d
    if not all_dags:raise UnsupportedDomain('explicit original domain source required')
    source=next(iter(all_dags.values()));labels=source.record['labels'];rows=source.record['relations']
    if any(d.constraints!=source.constraints for d in all_dags.values()):raise ValueError('composed source constraints differ')
    reachable={key:_reachable(d) for key,d in all_dags.items()}
    covariant={}
    for _,chart,_ in domains:
        if chart.get('schema')=='physical-covariant-projective-chart-v3':
            if not allow_covariant_orbit:raise UnsupportedDomain('covariant orbit requires explicit independent-domain opt-in')
            from .covariant_domain import parse
            key=digest(chart)
            if key not in covariant:
                try:covariant[key]=parse(chart,labels,rows,check=check)
                except ValueError as error:raise UnsupportedDomain(str(error)) from error
            continue
        if chart['labels']!=labels or [[Q(x) for x in r] for r in chart['relations']]!=[[Q(x) for x in r] for r in rows]:raise UnsupportedDomain('composed chart constraints differ')
        schema=chart['schema']
        if schema=='spinor-egraph-nongauged-minor-domain-v1':
            from .minor_domain import validate_map
            if set(chart)!={'schema','labels','relations','mapping'}:raise UnsupportedDomain('unknown minor chart fields')
            validate_map(chart['mapping'],labels,rows,check=check)
        elif schema=='spinor-egraph-unrestricted-momentum-domain-v1':
            from .momentum_point_domain import validate_chart
            validate_chart(chart,labels,rows)
        elif schema=='spinor-egraph-free-domain-v1':
            if set(chart)!={'schema','labels','relations'} or rows:raise UnsupportedDomain('unknown free chart fields')
        elif schema=='physical-projective-spinor-chart-v2':
            from spinor_mcts.replay.physical_domain import SpinorChart
            if chart!=SpinorChart(labels,rows,gauge=False).record:raise UnsupportedDomain('unknown projective chart fields')
        else:raise UnsupportedDomain('unknown composed chart codec')
    # The registry already has each immutable record's complete digest. Never
    # serialize/hash the entire DAG once per node while scanning its parameters.
    parameter_names=sorted({n['name'] for key,d in all_dags.items() for i,n in enumerate(d.nodes) if i in reachable[key] and n['type']=='parameter'})
    if any(name not in {f'x1[{i}]' for i in range(1,6)} for name in parameter_names):raise UnsupportedDomain('unknown scalar parameter in common domain')
    rng=random.Random(20261102);scalar_rng=random.Random(20261103)
    candidates=[(None,product.preferred_spinors()) for product in (*product_sources,*product_symmetries)]
    for _,chart,point in domains:
        if chart['schema']=='spinor-egraph-unrestricted-momentum-domain-v1' and point is not None:candidates.append((None,point))
        if (chart['schema']=='physical-projective-spinor-chart-v2' or chart['schema']=='physical-covariant-projective-chart-v3' and allow_covariant_orbit) and point is not None:candidates.append((chart,point))
    first=next((chart for _,chart,_ in domains if chart['schema']=='physical-projective-spinor-chart-v2'),None)
    if first is None and allow_covariant_orbit:first=next((chart for _,chart,_ in domains if chart['schema']=='physical-covariant-projective-chart-v3'),None)
    if first is not None:candidates += [(first,{p:str(rng.randint(1,31)) for p in first['parameters']}) for _ in range(32)]
    candidates += [(None,None)]*32
    for attempt,(chart,point) in enumerate(candidates,1):
        check()
        try:
            if chart is not None and chart['schema']=='physical-covariant-projective-chart-v3':
                from .covariant_domain import from_parameters
                sp=from_parameters(covariant[digest(chart)],point,check=check)
            else:sp=spinors_from_point(chart,point) if chart is not None else point if point is not None else _random_spinors(labels,rows,rng,check)
            orbit_points={}
            if covariant:
                from .covariant_domain import orbit_point,normalized_spinors
                orbit_points={key:orbit_point(value,sp,check=check) for key,value in covariant.items()}
                if any(value is None for value in orbit_points.values()):continue
            if not all(_chart_holds(c,sp) for _,c,_ in domains if c['schema']!='physical-covariant-projective-chart-v3'):continue
            product_points=[product.domain_at(sp,check=check) for product in product_sources]
            if any(point is None for point in product_points):continue
            symmetry_points=[symmetry.domain_at(sp,check=check) for symmetry in product_symmetries]
            if any(point is None for point in symmetry_points):continue
            scalar_point={name:Q(scalar_rng.randint(1,31)) for name in parameter_names}
            evaluated={key:values_at(d,sp,scalar_point) for key,d in all_dags.items()}
            if any(sum((Q(q)*sp['a'][p][a]*sp['s'][p][b] for p,q in zip(labels,row)),Q(0)) for row in rows for a in range(2) for b in range(2)):raise ValueError('point violates exact momentum equations')
            conditions=[evaluated[key][d.nodes[i]['base']] for key,d in all_dags.items() for i in sorted(reachable[key]) if d.nodes[i]['type']=='power' and d.nodes[i]['exponent']<0]
            conditions += [evaluated[d.digest][d.root] for d in original_guards]
            covariant_conditions=[]
            for d,c,_ in domains:
                if c['schema']=='physical-covariant-projective-chart-v3':
                    check();image=normalized_spinors(orbit_points[digest(c)],check=check)
                    image_values=values_at(d,image,scalar_point)
                    covariant_conditions.extend(image_values[d.nodes[i]['base']] for i in sorted(reachable[d.digest])
                        if d.nodes[i]['type']=='power' and d.nodes[i]['exponent']<0)
            conditions += covariant_conditions
            if any(not x for x in conditions):continue
            transported_points=[];transport_valid=True;seen_images=set()
            # For the product physical profile retain every owned Native/tool
            # and rule/source domain in every complete physical frame. This is
            # an explicit intersection, never an assumption of domain invariance.
            for symmetry in product_symmetries:
                for element in symmetry.record()['complete_group']:
                    images=tuple(element['images'])
                    if images in seen_images:continue
                    seen_images.add(images);check();mapping=dict(zip(labels,images))
                    image={k:{p:sp[k][mapping[p]] for p in labels} for k in ('a','s')}
                    image_orbits={key:orbit_point(value,image,check=check) for key,value in covariant.items()} if covariant else {}
                    if any(value is None for value in image_orbits.values()):transport_valid=False;break
                    if not all(_chart_holds(c,image) for _,c,_ in domains if c['schema']!='physical-covariant-projective-chart-v3'):
                        transport_valid=False;break
                    image_values={key:values_at(d,image,scalar_point) for key,d in all_dags.items()}
                    image_conditions=[image_values[key][d.nodes[i]['base']] for key,d in all_dags.items() for i in sorted(reachable[key]) if d.nodes[i]['type']=='power' and d.nodes[i]['exponent']<0]
                    image_conditions.extend(image_values[d.digest][d.root] for d in original_guards)
                    for d,c,_ in domains:
                        if c['schema']=='physical-covariant-projective-chart-v3':
                            normal=normalized_spinors(image_orbits[digest(c)],check=check);values=values_at(d,normal,scalar_point)
                            image_conditions.extend(values[d.nodes[i]['base']] for i in sorted(reachable[d.digest]) if d.nodes[i]['type']=='power' and d.nodes[i]['exponent']<0)
                    if any(not x for x in image_conditions):transport_valid=False;break
                    transported_points.append(dict(images=list(images),complete_nonzero_conditions=len(image_conditions),
                        condition_values_sha256=digest([str(q) for q in image_conditions]),
                        complete_chart_conditions_checked=len(domains),source_guard_dags_checked=len(all_dags),
                        covariant_orbit_points=[image_orbits[key] for key in sorted(image_orbits)]))
                if not transport_valid:break
            if not transport_valid:continue
            if covariant:
                from .covariant_domain import rational_text,record_spinors
                condition_text=[rational_text(x,check=check) for x in conditions]
                spinor_record=record_spinors(sp,check=check)
            else:
                condition_text=[str(x) for x in conditions]
                spinor_record={k:{p:[str(x) for x in pair] for p,pair in v.items()} for k,v in sp.items()}
            result=dict(accepted=True,attempt=attempt,complete_nonzero_conditions=len(conditions),condition_values_sha256=digest(condition_text),
                spinors=spinor_record,
                bracket_convention='native physical chart: angle=-det(lambda), square=det(tilde)',
                exact_common_domain_nonempty=True,identity_verified_by_this_point=False,physical_certified=False,
                complete_chart_conditions_checked=len(domains),source_guard_dags_checked=len(all_dags))
            if parameter_names:result.update(scalar_parameters={k:str(v) for k,v in scalar_point.items()},scalar_parameter_scope='independent formal scalar coefficients explicitly declared by these DAGs; no physical relation to spinor/chart coordinates inferred')
            if product_sources:result.update(product_source_domain_points=product_points,
                complete_product_source_count=len(product_sources),
                complete_product_local_chart_count=sum(point['complete_local_covariant_charts'] for point in product_points),
                complete_product_raw_and_normalized_conditions_replayed=True)
            if product_symmetries:result.update(product_symmetry_domain_points=symmetry_points,
                complete_product_symmetry_count=len(symmetry_points),
                complete_product_symmetry_group_members=sum(point['complete_group_order'] for point in symmetry_points),
                complete_product_symmetry_local_charts=sum(point['complete_local_covariant_charts'] for point in symmetry_points),
                complete_product_symmetry_raw_and_normalized_conditions_replayed=True,
                complete_owned_domain_physical_frame_points=transported_points,
                all_registered_Native_rule_source_domains_checked_in_all_physical_frames=True)
            if covariant:result.update(covariant_orbit_points=[orbit_points[key] for key in sorted(orbit_points)],
                covariant_chart_domain_sources_checked=sum(c['schema']=='physical-covariant-projective-chart-v3' for _,c,_ in domains),
                covariant_chart_inverse_conditions_checked=len(covariant_conditions),
                covariant_chart_transport_scope='explicit invertible GL2xGL2 chart-image reconstruction;original and image guard conditions;no identity or physical/Native admission')
            return result
        except ZeroDivisionError:continue
    raise UnsupportedDomain('no exact common point found; not evidence of emptiness')


@memoized_decoding
@memoized_normalization
def witness_owned_pipeline(folder,*,seconds=90,export_native_predicates=False,product_source=None,
                           all_owned_native_paths=None,owner_channel=None,checked_physical_symmetry=None):
    """Audit this selected owned lineage; does not admit external acceptance flags."""
    from spinor_mcts.dataio.cut_dag import CutDAG
    from spinor_mcts.dataio.cut_structure import normalize
    from spinor_mcts.dataio.physical_carrier import domain_guards
    from spinor_mcts.evaluation.generic_closure import guard_dag
    from .problem import GuardedProblem
    from .pipeline import read_json
    from .native_acceptance import _bind_summary
    from .guarded_contract import check_frame
    from .certificate import certify
    from .context import Context
    from .moves import parse_action
    from .owned_lineage import baseline_lineage,native_frame,codec_link,owned_path
    from .guarded_contract import checked_request
    from .tool_domain_codec import intermediate_source
    from .problem import empty_domain
    if type(export_native_predicates) is not bool:raise ValueError('explicit Native predicate export switch required')
    if (all_owned_native_paths is None)!=(owner_channel is None):
        raise ValueError('all-output audit requires complete paths and fresh owner channel together')
    folder=Path(folder).resolve();started=time.monotonic();r=read_json(folder/'receipt.json');problem=GuardedProblem(read_json(folder/'problem.json'));registry={};domains=[];bindings=[];rule_certificates=[];chart_identities=[];predicate_carriers=[];retained_condition_recoveries=[];transport_certificates=[];framed_certificates=[];framed_guards=[];framed_candidate=None
    def check():
        if time.monotonic()-started>=seconds:raise TimeoutError('owned domain-witness allocation')
    if product_source is not None:
        from .product_source_bridge import _require as require_product
        require_product(product_source)
        if product_source.problem.record()!=problem.record():
            raise ValueError('owned product source theorem belongs to a different complete problem')
    physical_symmetry=None;physical_domain_count=0;product_symmetries=()
    physical_reference=r.get('physical_source_symmetry')
    if physical_reference is not None:
        from .physical_frame import replay as replay_physical,domain_components,product_conditions
        physical_record=read_json(owned_path(folder,physical_reference))
        if digest(physical_record)!=r.get('physical_source_symmetry_record_sha256'):
            raise ValueError('original episode physical source theorem binding differs')
        physical_symmetry=replay_physical(physical_record,problem,physical_record['specification'],
            check=check,checked=checked_physical_symmetry)
        product_symmetries=product_conditions(physical_symmetry)
        if not product_symmetries:domains.extend(domain_components(physical_symmetry,check=check))
        physical_domain_count=len(domains)
    elif checked_physical_symmetry is not None:
        raise ValueError('checked physical symmetry requires the complete episode wire theorem')
    if all_owned_native_paths is not None and product_source is None and not product_symmetries:
        raise ValueError('all-output product audit requires fresh checked source or product symmetry')
    def register(raw):
        dag=CutDAG(raw)
        for _ in range(3):
            check();registry.setdefault(dag.digest,dag);next_dag=normalize(dag)
            if next_dag.digest==dag.digest:break
            dag=next_dag
        if len(registry)>1024:raise OverflowError('complete proof-domain DAG registry capacity')
    paths,search_root,active,preparations=baseline_lineage(folder,problem,r,with_preparations=True,check=check)
    lineage_active=active
    baseline_paths=list(paths)
    if r['best']['kind'] in ('search','transported_search','framed_search'):
        selected_path=owned_path(folder,r['best']['observation']).parent/'direct'
        _,_,selected_binding=native_frame(selected_path,problem,active)
        if 'prepared_baseline_events' in r and selected_binding.get('retained_original_source_domain') is not True:raise ValueError('prepared continuation dropped original source domain')
        paths.append(selected_path)
    if 'prepared_baseline_events' in r and r.get('search_started'):
        pre=read_json(folder/'presearch_binding.json');request=read_json(folder/'search-request.json');check_frame(pre,problem,lineage_active)
        from .candidates import native_record_cost
        attained=min([native_record_cost(problem.source),*[native_record_cost(p['record']['endpoint']) for p in preparations],
                      *[native_record_cost(read_json(p/'result.json')['endpoint']) for p in baseline_paths]])
        if (pre['prepared_events']!=r['prepared_baseline_events'] or pre['incumbent_C']!=attained
                or request.get('schema') not in ('spinor-egraph-product-guarded-search-v1','spinor-egraph-guarded-search-v2','spinor-egraph-guarded-search-v3','spinor-egraph-guarded-search-v4','spinor-egraph-guarded-search-v5','spinor-egraph-guarded-search-v6','spinor-egraph-framed-search-v1','spinor-egraph-framed-program-search-v1','spinor-egraph-framed-course-search-v1','spinor-egraph-physical-framed-search-v1','spinor-egraph-physical-framed-program-search-v1','spinor-egraph-physical-framed-course-search-v1') or request['incumbent_C']!=attained
                or pre['baseline']!=request['baseline'] or request['problem']!=problem.record()
                or request['active_domain']!=lineage_active or request['source_dag']!=search_root
                or pre['root_sha256']!=digest(search_root)):raise ValueError('prepared search root/incumbent/chronological binding differs')
        if request.get('schema') in ('spinor-egraph-guarded-search-v3','spinor-egraph-guarded-search-v4','spinor-egraph-guarded-search-v5','spinor-egraph-guarded-search-v6') and request.get('matcher_profile') not in ('contextual-v2','relational-v1','symmetry-orbit-v1','symmetry-orbit-v2','symmetry-orbit-v3'):
            raise ValueError('complete-domain unknown matcher profile')
        if request.get('schema')=='spinor-egraph-product-guarded-search-v1':
            if product_source is None or request.get('matcher_profile') not in ('contextual-v2','relational-v1'):
                raise ValueError('fresh product source and complete ordinary matcher required')
            if request.get('product_source_provenance',{}).get('checked_source_sha256')!=product_source.digest:
                raise ValueError('product actor source capability binding differs')
        if request.get('schema') in ('spinor-egraph-framed-search-v1','spinor-egraph-framed-program-search-v1','spinor-egraph-framed-course-search-v1','spinor-egraph-physical-framed-search-v1','spinor-egraph-physical-framed-program-search-v1','spinor-egraph-physical-framed-course-search-v1'):
            from .framed_solve import validate_request
            validate_request(request)
        if (request.get('physical_source_symmetry') if 'physical_source_symmetry' in request else None)!=(physical_symmetry.record() if physical_symmetry is not None else None):
            raise ValueError('search physical source theorem differs from the complete original episode')
        raw=read_json(baseline_paths[-1].parent/'observation.json');adapted=dict(raw)
        if decode_dag(raw['endpoint'])[0]!=decode_dag(search_root)[0]:
            adapted.update(native_original_classification=raw['classification'],classification='resource_or_coverage_unknown',prepared_normalization_cycle=True,prepared_cycle_is_plateau=False)
        if request['baseline']!=adapted or raw['original_dag_sha256']!=digest(search_root):raise ValueError('Native cycle adapter changed more than its explicit engineering classification')
    codec=read_json(folder/'source_codec_certificate.json')
    source_record=read_json(folder/'source.json');codec_link(problem,problem.source,source_record)
    fresh_codec=certify(problem.source,source_record,problem.context(empty_domain()),(),source_record,guard_definitions=problem.guards)
    from .guarded_contract import frame
    ignored={'elapsed_seconds',*frame(problem,empty_domain())};check_frame(codec,problem,empty_domain())
    if {k:v for k,v in codec.items() if k not in ignored}!={k:v for k,v in fresh_codec.items() if k not in ignored}:
        raise ValueError('original source codec certificate differs from fresh replay')
    register(problem.source)
    for preparation in preparations:
        for raw in preparation['domain_sources']:register(raw)
    audit_paths=paths;extra_rule_certificates=[];all_output_seals=[]
    if all_owned_native_paths is not None:
        from .product_output_domains import replay_outputs
        audit_paths,extra_sources,extra_rule_certificates,all_output_seals=replay_outputs(
            folder,problem,search_root,lineage_active,paths,all_owned_native_paths,owner_channel,check=check,
            physical_symmetry=physical_symmetry)
        for raw in extra_sources:register(raw)
    for path in audit_paths:
        check();raw=read_json(path/'result.json');binding=read_json(path/'owned_acceptance.json');native_active=read_json(path/'active_domain.json');check_frame(binding,problem,native_active)
        fresh=_bind_summary(read_json(path/'input.json'),raw['summary'],raw['endpoint'],path)
        if not fresh['accepted'] or fresh['chain']!=binding['chain']:raise ValueError('owned native chain changed')
        for d in binding['domain_sources']:register(d)
        for d in [read_json(path/'input.json'),raw['endpoint']]:register(d)
        carrier=raw['summary']['carrier']
        for edge in binding['chain']:
            call=path/edge['artifact'];record=read_json(call/'result.json');proof=record['proof'];tool=proof['tool_proof']
            source=registry.get(proof['source'])
            if source is None:raise UnsupportedDomain('owned native source normalization body unavailable')
            endpoint=CutDAG(record['endpoint']);retained=proof['retained_domain_sources']
            if not retained or retained[0]!=source.digest:raise ValueError('retained source order differs')
            missing={h for h in retained if h not in registry}
            if missing:
                from .retained_condition_recovery import recover_retained_conditions
                retained_condition_recoveries.extend(recover_retained_conditions(path,call,carrier,registry,missing,register,check=check))
            if any(h not in registry for h in retained):raise UnsupportedDomain('retained native domain body unavailable')
            from spinor_mcts.dataio.cut_structure import fragment
            from .tool_domain_codec import replayed_region_source
            tool_source=replayed_region_source(source,record['region'])
            if (record['region']['anchor']!=source.digest or record['region']['content']!=fragment(source,record['region']['node']).digest
                    or proof['replay']['source']!=tool_source.digest):raise ValueError('owned native tool region/source binding differs')
            tool_endpoint=tool['endpoint'] if isinstance(tool['endpoint'],str) else CutDAG(tool['endpoint']).digest
            if proof['replay']['endpoint']!=tool_endpoint or proof['replay']['proof']!=digest(tool):
                raise ValueError('owned native replay tool proof/endpoint binding differs')
            local_endpoint=None
            if tool.get('kind')=='generic-chart-v1':
                local_endpoint=CutDAG(read_json(owned_path(folder,str((call/'worker/endpoint.json').relative_to(folder)))))
                if local_endpoint.digest!=proof['replay']['endpoint']:raise ValueError('generic chart actual local endpoint differs')
                # Retain inverse bases even if outer merging later cancels them.
                register(tool_source.record);register(local_endpoint.record)
            extra=[registry[h] for h in retained[1:]];carrier_guard,_=domain_guards(source,carrier);intermediate=intermediate_source(tool_source,tool,
                local_endpoint=local_endpoint,context=problem._context,identity_records=chart_identities,
                identity_domains=domains if physical_symmetry is not None else None,check=check)
            if (intermediate.record if intermediate is not None else None)!=proof['intermediate_domain_source']:raise ValueError('tool intermediate conditions differ')
            if carrier_guard is not None:extra.append(carrier_guard)
            if intermediate is not None:extra.append(intermediate)
            dag,chart=published_domain(proof['domain'],call/'verification/domain',[source,endpoint,*extra],check=check)
            point=proof['domain'].get('guards',{}).get('point')
            if proof['domain']['kind']=='joint-exact-rational-momentum-point-domain':
                from .momentum_point_domain import verify_witness
                point=verify_witness(dag,proof['domain']['witness'],check=check)
            domains.append((dag,chart,point));register(endpoint.record)
            if export_native_predicates:
                from .native_predicate_codec import export_predicates
                if len(predicate_carriers)>=512:raise OverflowError('complete Native predicate carrier capacity')
                predicate_carriers.append(dict(schema='spinor-egraph-owned-Native-predicate-carrier-v1',
                    proof_domain_id='proof-domain:'+digest(proof),native_binding=binding,native_binding_sha256=digest(binding),
                    original_native_input=read_json(path/'input.json'),original_native_endpoint=raw['endpoint'],
                    call_source=source.record,call_endpoint=endpoint.record,retained_inputs=[d.record for d in [source,endpoint,*extra]],
                    published_guard_source=dag.record,chart=chart,native_proof=proof,
                    predicates=export_predicates(dag.record,chart,check=check),
                    source_artifact=str(call.relative_to(folder)),owned_chain_reconstructed=True,
                    active_domain_transport_admitted=False))
            bindings.append(dict(native=str(path.relative_to(folder)),artifact=edge['artifact'],proof_sha256=digest(proof),guard_source=proof['domain']['guard_source']))
    for relative in r['best']['proofs']:
        if relative.endswith('framed_certificate.json'):
            if r['best']['kind'] not in ('framed_search','framed_rewrite'):
                raise ValueError('selected framed proof has an incompatible endpoint kind')
            from .framed_domain import replay_selected_frame
            record,sources,guards,framed_candidate=replay_selected_frame(folder,relative,problem,lineage_active,search_root,
                native_path=paths[-1] if r['best']['kind']=='framed_search' else None,check=check,
                physical_symmetry=physical_symmetry,channel=owner_channel)
            for raw in sources:register(raw)
            framed_certificates.append(record);framed_guards.extend(guards)
            continue
        if relative.endswith('symmetry_transport_certificate.json'):
            from .transport_job import replay_request
            file=owned_path(folder,relative);request=read_json(file.parent/'transport_request.json')
            certificate=replay_request(request,problem,lineage_active,check=check)
            if certificate!=read_json(file):raise ValueError('saved complete prefix transport proof differs')
            codec_link(problem,search_root,request['anchor'])
            if r['best']['kind']!='transported_search' or read_json(paths[-1]/'input.json')!=certificate['transported_endpoint']:
                raise ValueError('transported Native source differs from independently replayed candidate')
            from .native_owner_channel import OwnerChannel,_payload
            channel=OwnerChannel.from_environment()
            if channel is None:raise ValueError('fresh transported Native audit owner channel required')
            selected_binding=read_json(paths[-1]/'owned_acceptance.json')
            channel.verify(read_json(paths[-1]/'runtime_attestation.json'),_payload(channel,problem,lineage_active,selected_binding))
            for raw in [*certificate['original_history'],*certificate['transported_history']]:register(raw)
            transport_certificates.append(dict(path=relative,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                nonliteral_root_transport=certificate['nonliteral_root_transport']))
            continue
        if not relative.endswith('algebra_certificate.json'):continue
        file=owned_path(folder,relative);certificate=read_json(file);request=read_json(file.parent.parent/('request-'+file.parent.name.removeprefix('call-')+'.json'))
        checked_request(request,problem,lineage_active)
        codec_link(problem,search_root,request['origin_dag']);codec_link(problem,search_root,request['source_dag'])
        if r['best']['kind']=='search' and read_json(paths[-1]/'input.json')!=request['dag']:
            raise ValueError('selected native input differs from independently proved search candidate')
        check_frame(certificate,problem,request['active_domain']);fresh_rule=certify(request['origin_dag'],request['source_dag'],Context.from_record(request['context']),tuple(parse_action(a) for a in request['actions']),request['dag'],guard_definitions=problem.guards)
        from .guarded_contract import frame
        ignored={'elapsed_seconds',*frame(problem,request['active_domain'])}
        if {k:v for k,v in certificate.items() if k not in ignored}!={k:v for k,v in fresh_rule.items() if k not in ignored}:raise ValueError('named-rule certificate differs from fresh complete replay')
        rule_certificates.append(dict(path=relative,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        for raw in certificate['domain_sources']:register(raw)
    selected=CutDAG(read_json(folder/'best_endpoint.json'));register(selected.record)
    # Pure algebraic selected endpoints are independently tied to the last
    # named-rule proof. Identity endpoints still require an unchanged source.
    if r['best']['kind']=='verified_rewrite':
        if not rule_certificates:raise ValueError('selected algebraic endpoint lacks named-rule certificate')
        last=read_json(folder/rule_certificates[-1]['path'])
        if last['candidate_sha256']!=digest(selected.record):raise ValueError('selected endpoint differs from named-rule proof')
    elif r['best']['kind'] in ('framed_search','framed_rewrite'):
        if not framed_certificates:raise ValueError('selected framed endpoint lacks complete independent source proof')
        expected=read_json(paths[-1]/'result.json')['endpoint'] if r['best']['kind']=='framed_search' else framed_candidate
        if selected.record!=expected:raise ValueError('selected endpoint differs from the proved framed endpoint')
    elif r['best']['kind']=='source_identity':
        codec_link(problem,problem.source,selected.record)
    elif r['best']['kind']=='search':
        if not rule_certificates:raise ValueError('selected native continuation lacks named-rule source proof')
        if not paths or selected.digest!=CutDAG(read_json(paths[-1]/'result.json')['endpoint']).digest:raise ValueError('selected endpoint differs from final owned native endpoint')
    elif r['best']['kind']=='transported_search':
        if not transport_certificates:raise ValueError('selected transported Native endpoint lacks complete independently replayed source proof')
        if not paths or selected.digest!=CutDAG(read_json(paths[-1]/'result.json')['endpoint']).digest:
            raise ValueError('selected transported endpoint differs from actual owned Native endpoint')
    elif r['best']['kind']=='coverage_native_root':
        origin=r.get('coverage_root_binding',{})
        if (r.get('schema')!='spinor-egraph-owned-coverage-root-v1' or not baseline_paths
                or origin.get('source')!=digest(problem.source) or origin.get('root')!=selected.digest
                or origin.get('native_bindings')!=[e['guarded_binding_sha256'] for e in r['baseline_prefix']]
                or selected.record!=read_json(baseline_paths[-1]/'result.json')['endpoint']
                or r['best']['observation']!=r['baseline_prefix'][-1]['observation']):
            raise ValueError('selected coverage root differs from complete owned Native lineage')
    elif r['best']['kind'].startswith('direct-'):
        observation=owned_path(folder,r['best']['observation'])
        if observation.parent.name!=r['best']['kind'] or observation.parent/'direct' not in baseline_paths:
            raise ValueError('selected direct endpoint is not in bound baseline lineage')
        if selected.record!=read_json(observation)['endpoint']:raise ValueError('selected direct endpoint differs from bound observation')
    elif r['best']['kind']=='prepared_algebra':
        chosen=[p for p in preparations if p['file'] in r['best']['proofs'] and p['record']['endpoint']==selected.record]
        if not chosen:raise ValueError('selected preparation is not in the proved chronological lineage')
    else:raise UnsupportedDomain('unknown selected endpoint kind')
    from .candidates import native_record_cost
    if r['best']['C']!=native_record_cost(selected.record):raise ValueError('selected quality differs from exact bound endpoint')
    guards=[CutDAG(g) for g in [*problem.guards.values(),*framed_guards]];result=common_point(domains,list(registry.values()),guards,check=check,allow_covariant_orbit=physical_symmetry is not None,
        product_sources=() if product_source is None else (product_source,),product_symmetries=product_symmetries)
    result.update(schema='spinor-egraph-owned-composed-domain-witness-v2',problem_sha256=problem.sha256,
        selected_endpoint_sha256=digest(read_json(folder/'best_endpoint.json')),complete_native_domain_count=len(domains)-physical_domain_count,
        owned_native_proofs=bindings,fresh_named_rule_certificates=rule_certificates,elapsed_seconds=time.monotonic()-started,
        native_identity_replay_repeated=False,training_admitted=False,platform_certified=False,global_pointwise_extension=False,
        condition_scope='all reachable inverse bases in every registered source plus original explicit guards and every supported chart condition',
        original_source_to_search_root_bound=True,complete_active_prefix_reconstructed=True,
        scope='nonempty intersection of every supported published native/tool/source guard in this selected owned lineage; no new identity or physical/platform certification')
    if 'prepared_baseline_events' in r:result.update(schema='spinor-egraph-owned-composed-domain-witness-v3',complete_preparation_count=len(preparations),preparation_records=[p['file'] for p in preparations])
    full_field_identities=[v for v in chart_identities if v['schema']=='spinor-egraph-independent-Native-chart-identity-v1']
    projective_identities=[v for v in chart_identities if v['schema']=='spinor-egraph-independent-Native-projective-identity-v1']
    if full_field_identities:result.update(independent_full_field_chart_identities=full_field_identities,
        independent_chart_identity_count=len(full_field_identities),
        independent_chart_identity_scope='additional exact momentum-ideal proofs; original Native proofs unchanged and published minor/source/local-endpoint conditions retained')
    if projective_identities:result.update(independent_projective_chart_identities=projective_identities,
        independent_projective_chart_identity_count=len(projective_identities),
        independent_projective_chart_identity_scope='additional exact identities on complete nongauged charts;every local source/endpoint chart and inverse domain is included in this joint witness;no boundary extension')
    if retained_condition_recoveries:result['retained_condition_body_recoveries']=retained_condition_recoveries
    if transport_certificates:result['independent_whole_prefix_transports']=transport_certificates
    if framed_certificates:result['independent_complete_framed_proofs']=framed_certificates
    if physical_symmetry is not None:
        result.update(physical_source_symmetry_record_sha256=digest(physical_symmetry.record()),
            complete_physical_chart_domain_count=physical_domain_count,
            physical_source_certified_scoped=True,physical_chart_domains_independently_replayed=True,
            pointwise_extension_certified=False)
    if product_source is not None:
        result.update(checked_product_source_sha256=product_source.digest,
            physical_source_certified_scoped=True,
            product_source_original_and_normalized_domains_replayed=True,
            product_physical_symmetry_admitted=False,pointwise_extension_certified=False)
    if all_owned_native_paths is not None:
        result.update(all_owned_native_domains_joined=True,complete_owned_native_output_count=len(audit_paths),
            additional_owned_native_output_count=len(set(audit_paths)-set(paths)),
            fresh_unselected_named_rule_certificates=[c for c in extra_rule_certificates if c['proof_kind']=='named-rule'],
            fresh_unselected_frame_certificates=[c for c in extra_rule_certificates if c['proof_kind']=='complete-framed-rule'],
            complete_live_owned_output_bindings=all_output_seals,
            scope='nonempty intersection of every completed live-owned Native output and its independently replayed ordinary rule prefix with the full raw and normalized product source conditions; no physical symmetry or statistics admission')
    if export_native_predicates:
        result.update(Native_predicate_carriers=predicate_carriers,Native_predicate_export_complete=True,Native_predicate_dag_registry={key:dag.record for key,dag in registry.items()},Native_transport_admitted=False)
    return result
