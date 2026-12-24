"""Exact multirow momentum and original-inverse nonempty-domain witnesses."""
from fractions import Fraction as Q
from random import Random


def propose(dag,seed,check=lambda:None):
    labels=list(dag.record['labels']);rows=dag.record['relations'];n=len(labels)
    if n>256 or len(rows)>64:raise OverflowError('exact point matrix capacity')
    rng=Random(seed);left={p:(Q(rng.randint(-101,101)),Q(rng.randint(-101,101))) for p in labels}
    matrix=[[Q(c)*left[p][alpha] for c,p in zip(row,labels)] for row in rows for alpha in (0,1)]
    pivots=[];rank=0
    for column in range(n):
        check();found=next((i for i in range(rank,len(matrix)) if matrix[i][column]),None)
        if found is None:continue
        matrix[rank],matrix[found]=matrix[found],matrix[rank]
        scale=matrix[rank][column];matrix[rank]=[v/scale for v in matrix[rank]]
        for i in range(rank+1,len(matrix)):
            c=matrix[i][column]
            if c:matrix[i]=[a-c*b for a,b in zip(matrix[i],matrix[rank])]
        pivots.append(column);rank+=1
        if rank==len(matrix):break
    right=[[Q(rng.randint(-101,101)) for p in labels] for beta in (0,1)]
    for beta in (0,1):
        for row,column in reversed(list(zip(matrix[:rank],pivots))):
            check();right[beta][column]=-sum((row[j]*right[beta][j] for j in range(column+1,n)),Q(0))
    return dict(schema='exact-multirow-momentum-point-v1',source=dag.digest,
        point={p:[str(v) for v in (*left[p],right[0][i],right[1][i])] for i,p in enumerate(labels)},
        scope='nonempty original inverse domain only;not an equality test',identity_test=False)


def verify(dag,record,check=lambda:None):
    if (set(record)!={'schema','source','point','scope','identity_test'}
            or record['schema']!='exact-multirow-momentum-point-v1' or record['source']!=dag.digest
            or record['scope']!='nonempty original inverse domain only;not an equality test'
            or record['identity_test'] is not False or set(record['point'])!=set(dag.record['labels'])):
        raise ValueError('full original exact-point binding required')
    point={}
    for p,items in record['point'].items():
        if len(items)!=4 or any(type(v) is not str or len(v)>10000 for v in items):raise ValueError('four exact rational components required')
        values=[Q(v) for v in items]
        if any(str(v)!=raw or max(abs(v.numerator).bit_length(),v.denominator.bit_length())>32768 for raw,v in zip(items,values)):
            raise ValueError('bounded canonical rational components required')
        point[p]=values
    for row in dag.record['relations']:
        for alpha in (0,1):
            for beta in (0,1):
                check()
                if sum((Q(c)*point[p][alpha]*point[p][2+beta] for p,c in zip(dag.record['labels'],row)),Q(0)):
                    raise ValueError('original complete momentum row violated')
    active=set();todo=[dag.root]
    while todo:
        check();i=todo.pop()
        if i in active:continue
        active.add(i);node=dag.nodes[i];todo.extend(node.get('children',[node['base']] if node['type']=='power' else []))
    inverses=[i for i in sorted(active) if dag.nodes[i]['type']=='power' and dag.nodes[i]['exponent']<0]
    needed=set();todo=[dag.nodes[i]['base'] for i in inverses]
    while todo:
        check();i=todo.pop()
        if i in needed:continue
        needed.add(i);node=dag.nodes[i];todo.extend(node.get('children',[node['base']] if node['type']=='power' else []))
    values={}
    for i in sorted(needed):
        check();node=dag.nodes[i];kind=node['type']
        if kind=='rational':value=Q(int(node['numerator']),int(node['denominator']))
        elif kind=='parameter':value=Q(int(node['name'][3:-1])+7)
        elif kind=='bracket':
            a,b=(point[p] for p in node['labels']);offset=0 if node['kind']=='a' else 2
            value=a[offset]*b[offset+1]-a[offset+1]*b[offset]
        elif kind=='add':value=sum((values[j] for j in node['children']),Q(0))
        elif kind=='multiply':
            value=Q(1)
            for j in node['children']:value*=values[j]
        else:value=values[node['base']]**node['exponent']
        if max(abs(value.numerator).bit_length(),value.denominator.bit_length())>32768:raise OverflowError('exact inverse evaluation capacity')
        values[i]=value
    if any(not values[dag.nodes[i]['base']] for i in inverses):raise ValueError('original nonzero condition failed at supplied point')
    return dict(original_rows=len(dag.record['relations']),labels=len(point),original_inverse_conditions=len(inverses),
        original_inverse_base_nodes_evaluated=len(needed),all_complete_momenta_exactly_zero=True,all_original_inverse_bases_nonzero=True,
        identity_test=False,Native_identity_test=False)


def find(dag,check=lambda:None):
    """Failed exact points prove nothing; retain the original symbolic fallback."""
    for seed in range(20261104,20261109):
        check()
        try:
            record=propose(dag,seed,check);verification=verify(dag,record,check)
        except (ValueError,ZeroDivisionError):continue
        except OverflowError:return None
        return dict(point=record,verification=verification)
    return None
