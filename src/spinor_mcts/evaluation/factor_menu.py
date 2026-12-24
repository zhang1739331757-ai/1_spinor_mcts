"""Two source-only free-ring representations, independently checked before use."""
import time
from ..dataio.cut_algebra import require_sympy,sympy_expression,from_sympy
from ..dataio.cut_structure import normalize
from ..rewrite.cut_ring import RingLimit
from ..replay.controlled_algebra import verify_local
from .factor_worker import fixed_deadline,FixedOptionExpired


def execute(source,seconds,*,maximum_nodes=10000,metric_context=None,dominance_replay='worker',material=None):
    if dominance_replay not in ('worker','service'):
        raise ValueError('closed dominance replay owner required')
    rows=[dict(representation=name,status='unattempted') for name in ('cancel','factor')]
    certified={};started=time.monotonic();active=None;interrupted=None;proof_seconds=0.
    def candidate(row,value):
        nonlocal proof_seconds
        row['status']='constructing'
        try:endpoint=normalize(from_sympy(source,value,atoms,maximum_nodes=maximum_nodes))
        except RingLimit as error:
            row.update(status='censored',reason='representation_capacity:'+str(error));return
        row['status']='verifying'
        entry=certified.get(endpoint.digest)
        if entry is not None and entry[0].record!=endpoint.record:raise ValueError('factor menu digest collision')
        before=time.monotonic()
        try:certificate=entry[1] if entry is not None else verify_local(source,endpoint)
        except RingLimit as error:
            row.update(status='censored',reason='proof_capacity:'+str(error));return
        finally:proof_seconds+=time.monotonic()-before
        # Publish a completed row only after exact equality/domain verification.
        certified[endpoint.digest]=(endpoint,certificate)
        row.update(status='completed',endpoint=endpoint.record,C=endpoint.stats()['expanded_structure_nodes'],certificate=certificate)
    try:
        with fixed_deadline(max(.001,seconds*.9)):
            if source.stats()['expanded_structure_nodes']>=128 and maximum_nodes==10000 and metric_context is not False:
                from .factor_dominance import produce,verify,NotApplicable
                try:exclusion=produce(source,metric_context=metric_context,material=material)
                except (NotApplicable,OverflowError):pass
                else:
                    # Standalone callers retain their original independent
                    # replay. DirectTools explicitly owns a fresh replay
                    # before any result can be accepted or published.
                    if dominance_replay=='worker':
                        before=time.monotonic();verify(source,source,exclusion,expected_metric_context=metric_context,material=material)
                        exclusion['certificate_proof_seconds']=time.monotonic()-before
                    return source,exclusion
            prepared=normalize(source);s=require_sympy();expression,atoms=sympy_expression(prepared)
            active=rows[0];active['status']='computing';cancelled=s.cancel(expression);candidate(active,cancelled)
            active=rows[1];active['status']='computing';factored=s.factor(cancelled);candidate(active,factored)
    except FixedOptionExpired:interrupted='factor_menu_compute_or_proof_deadline'
    for row in rows:
        if row['status']!='completed' and row['status']!='censored':row.update(status='censored',reason=interrupted or 'factor_menu_incomplete')
    completed=[row for row in rows if row['status']=='completed'];proof_started=time.monotonic()
    if not completed:
        return source,dict(kind='factor-budget-noop-v1',source=source.digest,endpoint=source.digest,status='censored',reason=interrupted or 'no fully verified factor representation',menu=dict(schema='factor-native-C-menu-v1',source=source.digest,maximum_nodes=maximum_nodes,complete=False,rows=rows))
    chosen=min(completed,key=lambda row:(row['C'],0 if row['representation']=='factor' else 1))
    endpoint,certificate=certified[chosen['certificate']['endpoint']]
    complete=all(row['status']=='completed' for row in rows)
    proof=dict(kind='factor-ring',source=source.digest,endpoint=endpoint.record,certificate=certificate,
               completion_status='completed' if complete else 'censored',
               menu=dict(schema='factor-native-C-menu-v1',source=source.digest,maximum_nodes=maximum_nodes,complete=complete,rows=rows,selected=chosen['representation'],selection='minimum-actual-native-C;factor-on-tie'),
               producer_seconds=proof_started-started,certificate_proof_seconds=proof_seconds)
    return endpoint,proof
