"""Replay all recorded exact transitions; audit policy/action binding separately."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from spinor_mcts.core.momentum_constraints import MomentumConstraints
from spinor_mcts.dataio.graph_records import expression_from_record,action_from_record
from spinor_mcts.rewrite.constrained import RelationAction,apply
from spinor_mcts.rewrite.rank import complexity_rank
from spinor_mcts.core.search_task import SearchTask,TASK_VERSION,RETURN_VERSION

def action(record):
    return RelationAction(record[1],record[2],bytes.fromhex(record[3]),record[4],record[5],record[6]) if record[0]=='momentum.signed-pair-v1' else action_from_record(record)

def audit(path):
    states={};domains={};count=Counter();maximum_depth=0;values=[];entropy=[];alias_sizes=[];seen=set();task=None
    with path.open() as f:
        for expected,line in enumerate(f):
            row=json.loads(line)
            if row['sequence']!=expected:raise ValueError('journal sequence gap')
            kind=row['kind'];count[kind]+=1
            if kind=='root':
                state=expression_from_record(row['state']);states[state.digest_hex]=state;constraints=MomentumConstraints.from_record(row['constraints']);task=row['task']
                if task['version']!=TASK_VERSION or task['return_version']!=RETURN_VERSION:raise ValueError('unknown task semantics')
                bound_task=SearchTask(tuple(task['root_rank']),task['horizon'],task['goal'],task['gamma'])
                if tuple(task['root_rank'])!=complexity_rank(state):raise ValueError('task root rank mismatch')
            elif kind=='domain':
                state=expression_from_record(row['expression'])
                if state.digest_hex!=row['state']:raise ValueError('state digest mismatch')
                states[row['state']]=state;domain={}
                for r in row['actions']:
                    a=action(r['record'])
                    if a.fingerprint.hex()!=r['fingerprint'] or r['fingerprint'] in domain:raise ValueError('action fingerprint binding')
                    domain[r['fingerprint']]=a
                domains[row['state']]=domain;count['candidate_descriptors']+=len(domain)
            elif kind=='prediction':
                if row['fingerprints']!=list(domains[row['state']]):raise ValueError('provider action order')
                for key in ['priors','used_priors']:
                    if len(row[key])!=len(row['fingerprints']) or any(not math.isfinite(p) or p<0 for p in row[key]) or not math.isclose(sum(row[key]),1.,abs_tol=2e-6):raise ValueError('invalid full policy')
                if not math.isfinite(row['value']):raise ValueError('nonfinite value')
                values.append(row['value']);entropy.append(row['entropy'])
            elif kind=='transition':
                state=states[row['source']];a=domains[row['source']][row['action']];endpoint=apply(state,a,constraints)
                if endpoint.digest_hex!=row['endpoint'] or list(complexity_rank(endpoint))!=row['rank']:raise ValueError('transition mismatch')
                if not 0<=row['step']<bound_task.horizon:raise ValueError('transition outside task horizon')
                success=bound_task.success(complexity_rank(endpoint));done=success or row['step']+1>=bound_task.horizon
                if row['success']!=success or row['done']!=done or row['reward']!=bound_task.reward(complexity_rank(endpoint),terminal=done):raise ValueError('task reward or termination mismatch')
                states[endpoint.digest_hex]=endpoint;maximum_depth=max(maximum_depth,row['step']+1)
                pair=(row['source'],row['endpoint']);count['duplicate_successor_transitions']+=pair in seen;seen.add(pair)
            elif kind=='selection':alias_sizes.extend(len(e['aliases']) for e in row['choices'])
    return dict(file=str(path),all_transitions_replayed=True,task_rewards_and_termination_verified=True,counts=dict(count),max_transition_depth=maximum_depth,value_min=min(values,default=None),value_max=max(values,default=None),mean_policy_entropy=sum(entropy)/len(entropy) if entropy else None,max_observed_alias_group=max(alias_sizes,default=0),value_calibration='not inferred from best-path diagnostics',task=task)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    rows=[audit(path) for path in sorted(a.run.rglob('trace-*.jsonl'))]
    result=dict(schema='loop-trace-audit-v1',rows=rows,total={key:sum(r['counts'].get(key,0) for r in rows) for key in ['prediction','transition','selection','backup','candidate_descriptors','duplicate_successor_transitions']})
    (a.run/'trace_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['total']))
if __name__=='__main__':main()
