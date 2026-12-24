"""Independent equality/domain replay of every completed factor-menu proposal."""
from ..dataio.cut_dag import CutDAG
from .controlled_algebra import verify_local


def verify(source,endpoint,proof,check=lambda:None):
    menu=proof['menu'];check()
    if menu.get('schema')!='factor-native-C-menu-v1' or menu.get('source')!=source.digest:raise ValueError('factor menu source/schema')
    if menu.get('selection')!='minimum-actual-native-C;factor-on-tie' or menu.get('maximum_nodes')!=10000:raise ValueError('factor menu configuration')
    rows=menu['rows']
    if [row.get('representation') for row in rows]!=['cancel','factor']:raise ValueError('factor menu representation domain')
    actual=[];replayed={}
    for row in rows:
        check()
        if row['status']=='censored':
            if not row.get('reason') or any(k in row for k in ('endpoint','certificate','C')):raise ValueError('censored factor proposal promoted')
            continue
        if row['status']!='completed':raise ValueError('factor proposal completion status')
        dag=CutDAG(row['endpoint'])
        if type(row['C']) is not int or dag.constraints!=source.constraints or dag.stats()['expanded_structure_nodes']!=row['C']:raise ValueError('factor proposal context/cost')
        prior=replayed.get(dag.digest)
        if prior is not None and prior[0].record!=dag.record:raise ValueError('factor replay digest collision')
        certificate=prior[1] if prior is not None else verify_local(source,dag)
        if certificate!=row['certificate']:raise ValueError('factor proposal independent certificate')
        replayed[dag.digest]=(dag,certificate);actual.append((row,dag,certificate))
    complete=len(actual)==2
    if menu.get('complete') is not complete or proof.get('completion_status')!=('completed' if complete else 'censored'):raise ValueError('factor menu completeness')
    if not actual:raise ValueError('no checked factor candidate')
    row,chosen,certificate=min(actual,key=lambda x:(x[0]['C'],0 if x[0]['representation']=='factor' else 1))
    if menu.get('selected')!=row['representation'] or chosen.record!=endpoint.record or proof.get('endpoint')!=endpoint.record or proof.get('certificate')!=certificate:raise ValueError('factor menu selected result')
    check();return endpoint
