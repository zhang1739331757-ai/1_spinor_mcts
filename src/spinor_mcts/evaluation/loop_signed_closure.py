"""Exact deterministic signed-momentum sweep, with its own attribution/proofs."""
import argparse,json,time,signal
from pathlib import Path
from spinor_mcts.dataio.cut_dag import CutDAG,ExpansionLimit
from spinor_mcts.rewrite.constrained import actions,apply,RelationAction
from spinor_mcts.rewrite.rank import complexity_rank
from spinor_mcts.evaluation.cut_structure import atomic
from spinor_mcts.evaluation.loop_trace_audit import action as decode_action

class Expired(BaseException):pass

def replay(source,certificate):
    if certificate['schema']!='signed-closure-dag-v1' or certificate['source']!=source.digest:raise ValueError('proof source')
    current=source
    for event in certificate['events']:
        if event['source']!=current.digest:raise ValueError('chain source')
        local=current.sparse(event['node'],maximum_terms=256,maximum_products=131072)
        for r in event['actions']:
            a=decode_action(r)
            if not isinstance(a,RelationAction):raise ValueError('not a signed momentum rule')
            local=apply(local,a,current.constraints)
        current=current.replace_sparse(event['node'],local)
        if current.digest!=event['endpoint']:raise ValueError('chain endpoint')
    if current.digest!=certificate['endpoint']:raise ValueError('proof endpoint')
    return current

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=120);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    source=CutDAG.load(a.source);current=source;events=[];attempted=set();start=time.monotonic();tested=0;scans=0;status='running'
    def expired(*args):raise Expired()
    old=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,a.seconds)
    def save():atomic(a.output/'certificate.json',dict(schema='signed-closure-dag-v1',source=source.digest,endpoint=current.digest,events=events,gnn_calls=0,reference_access=False));atomic(a.output/'endpoint.json',current.record)
    try:
        while True:
            changed=False
            for node,n in enumerate(current.nodes):
                if n['type']!='add':continue
                try:root=current.sparse(node,maximum_terms=256,maximum_products=131072)
                except ExpansionLimit:continue
                if root.term_count<2 or root.digest in attempted:continue
                attempted.add(root.digest);scans+=1;best=root;chain=[]
                for step in range(32):
                    choice=None;rank=complexity_rank(best)
                    for action in actions(best,current.constraints):
                        if not isinstance(action,RelationAction):continue
                        tested+=1;candidate=apply(best,action,current.constraints);r=complexity_rank(candidate)
                        if r<rank:choice=(action,candidate);rank=r
                    if choice is None:break
                    chosen,best=choice;chain.append(chosen.record)
                if chain:
                    candidate=current.replace_sparse(node,best)
                    if candidate.stats()['expanded_structure_nodes']<current.stats()['expanded_structure_nodes']:
                        event=dict(source=current.digest,endpoint=candidate.digest,node=node,actions=chain,before_rank=complexity_rank(root),after_rank=complexity_rank(best));events.append(event);current=candidate;save();changed=True;break
            if not changed:status='fixed_point_on_admissible_adds';break
    except Expired:status='resource_censored'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old);save()
        atomic(a.output/'receipt.json',dict(status=status,seconds=time.monotonic()-start,scans=scans,tested_signed_actions=tested,accepted=len(events),source_stats=source.stats(),endpoint_stats=current.stats(),gnn_calls=0,algorithm='deterministic signed-momentum greedy closure',scope='only admissible parameter-free add fragments'))
    # Independent fresh chain application, without candidate enumeration.
    checked=replay(source,json.loads((a.output/'certificate.json').read_text()))
    atomic(a.output/'replay.json',dict(exact=True,endpoint=checked.digest))
if __name__=='__main__':main()
