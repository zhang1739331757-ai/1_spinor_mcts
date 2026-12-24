"""Separate candidate admission, family-conditioned traversal priors and leaf values."""
import hashlib
import random
import torch
from spinor_simplify.core.kernel.core import _native_canonical, canonical, digest
from spinor_simplify.core.kernel import position_network


def _fast_pool_digest(pool):
    parts = [_native_canonical(a) if 'native' in a else canonical(a) for a in pool]
    return hashlib.sha256(('[' + ','.join(parts) + ']').encode()).hexdigest()


def _sample_dirichlet(n, alpha, seed, state_digest, group_tag):
    h = hashlib.sha256(f'dirichlet-v1:{seed}:{state_digest}:{group_tag}:{n}'.encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], 'little'))
    raw = [rng.gammavariate(alpha, 1.0) for _ in range(n)]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / n] * n
    return [x / total for x in raw]


def validate(options):
    if not isinstance(options,dict) or set(options)!= {'policy','value','window'}:
        raise ValueError('policy/value/window required')
    if (options['policy'] not in ('position','old','uniform','heuristic')
            or options['value'] not in ('constant','whole_gain')
            or options['window'] not in ('hash','topk','mixed')):
        raise ValueError('unknown inference option')
    return dict(options)

def uses_position(options):
    return options['policy']=='position' or options['value']=='whole_gain' or options['window']!='hash'


class Runtime:
    def __init__(
        self,
        options,
        model_dir,
        emit,
        device='cpu',
        *,
        root_horizon=None,
        root_prior_temperature=1.0,
        root_dirichlet_alpha=0.0,
        root_dirichlet_epsilon=0.0,
        consistent_tree_value=False,
        gpu_worker_python=None,
    ):
        from spinor_simplify.core.kernel.forward import load_model
        from spinor_simplify.search.gnn_models import enforce_checkpoint_integrity
        from spinor_simplify.search.device import resolve_device, has_cuda
        from spinor_simplify.search.gpu_worker import GPUWorkerModel, find_cuda_python
        self.options=validate(options)
        self.root_horizon=root_horizon
        self.root_prior_temperature=float(root_prior_temperature)
        self.root_dirichlet_alpha=float(root_dirichlet_alpha)
        self.root_dirichlet_epsilon=float(root_dirichlet_epsilon)
        self.consistent_tree_value=bool(consistent_tree_value)
        self._gpu_worker=None

        spec = (device or 'cpu').strip().lower()
        want_worker = False
        worker_dev = 'cuda'
        if spec == 'auto_gpu':
            if has_cuda():
                self.device = resolve_device('cuda')
            else:
                py = find_cuda_python(gpu_worker_python)
                if py:
                    want_worker = True
                    self.device = torch.device('cpu')
                else:
                    self.device = resolve_device('auto')
        elif (spec == 'cuda' or spec.startswith('cuda:')) and not has_cuda():
            py = find_cuda_python(gpu_worker_python)
            if py:
                want_worker = True
                worker_dev = spec
                self.device = torch.device('cpu')
            else:
                self.device = resolve_device(device)
        elif gpu_worker_python and not has_cuda() and spec != 'cpu':
            py = find_cuda_python(gpu_worker_python)
            if py:
                want_worker = True
                self.device = torch.device('cpu')
            else:
                self.device = resolve_device(device)
        else:
            self.device = resolve_device(device)
            py = None

        self.device_label = str(self.device)
        self.old=None
        if options['policy']=='old':
            enforce_checkpoint_integrity(model_dir,'joint.pt')
            self.old=load_model(model_dir/'joint.pt')
        self.model=None
        if uses_position(options):
            enforce_checkpoint_integrity(model_dir,'position_whole.pt')
            if want_worker and py:
                self._gpu_worker = GPUWorkerModel(model_dir/'position_whole.pt', python_exe=py, device=worker_dev)
                self.model = self._gpu_worker
                self.device_label = self._gpu_worker.device_label
            else:
                self.model=position_network.load(model_dir/'position_whole.pt').to(self.device)
        self.emit=emit
        self.policy_forwards=self.value_forwards=self.window_forwards=0
        self.completed_forwards=self.completed_batches=0
        self.last_receipt=None

    def close(self):
        if self._gpu_worker is not None:
            self._gpu_worker.close()
            self._gpu_worker = None

    @property
    def forwards(self):
        return (self.old.forwards if self.old else 0)+(self.model.forwards if self.model else 0)

    @torch.no_grad()
    def predict(self,dag,actions,mass,goal,remaining,limit,seed):
        options=self.options
        mode=options['window']
        is_root=(self.root_horizon is not None and int(remaining)==int(self.root_horizon))
        val_remaining=(int(self.root_horizon) if (self.consistent_tree_value and self.root_horizon is not None) else remaining)
        native=[i for i,a in enumerate(actions) if 'native' in a]
        structural=[i for i,a in enumerate(actions) if 'native' not in a]
        sk=min(len(structural),max(1,limit//2)) if native and structural else min(len(structural),limit)
        nk=min(len(native),limit-sk)
        sk=min(len(structural),limit-nk)
        window=position_network.window_indices
        chosen=(window(actions,native,structural,nk,sk,seed,dag.digest,'hash',None)
                if mode=='hash' else list(range(len(actions))))
        policy_scores={}
        raw_gains={}
        calls=[]
        policy_index=value_index=None
        if self.model is not None:
            pool=[actions[i] for i in chosen]
            logits,gains=self.model(position_network.inputs_for_model(self.model,dag,pool,remaining=val_remaining))
            scores=dict(zip(chosen,logits.detach().cpu().tolist()))
            roles=[]
            if options['policy']=='position':
                policy_scores=scores.copy()
                self.policy_forwards+=1
                policy_index=self.forwards
                roles.append('policy')
            if options['value']=='whole_gain':
                raw_gains=dict(zip(chosen,gains.sigmoid().detach().cpu().tolist()))
                self.value_forwards+=1
                value_index=self.forwards
                roles.append('value')
            if mode!='hash':
                chosen=window(actions,native,structural,nk,sk,seed,dag.digest,mode,scores)
                self.window_forwards+=1
                roles.append('window')
            calls.append(dict(network='position',index=self.forwards,roles=roles,actions_sha256=_fast_pool_digest(pool),action_count=len(pool),device=self.device_label))
        if self.old:
            ns=[i for i in chosen if 'native' in actions[i]]
            pool=[actions[i] for i in ns]
            logits,_,_=self.old(dag,pool,goal,remaining)
            policy_scores=dict(zip(ns,logits.tolist()))
            self.policy_forwards+=1
            policy_index=self.forwards
            calls.append(dict(network='old',index=self.forwards,roles=['policy'],actions_sha256=_fast_pool_digest(pool),action_count=len(pool)))
        if options['policy']=='heuristic':
            policy_scores={i:position_network.heuristic(dag,actions[i]) for i in chosen}
        temp=self.root_prior_temperature if (is_root and self.root_prior_temperature>0.0) else 1.0
        use_dir=bool(is_root and self.root_dirichlet_epsilon>0.0 and self.root_dirichlet_alpha>0.0)
        eps=min(0.95,max(0.0,self.root_dirichlet_epsilon)) if use_dir else 0.0
        probs={}
        clean_probs={}
        for g_tag,group,weight in (('native',[i for i in chosen if 'native' in actions[i]],1-mass),
                                   ('structural',[i for i in chosen if 'native' not in actions[i]],mass)):
            if group:
                lg=torch.tensor([policy_scores.get(i,0.) for i in group],dtype=torch.float32)
                if temp!=1.0:
                    lg=lg/temp
                ps=lg.softmax(0).tolist()
                clean_probs.update({i:weight*p for i,p in zip(group,ps)})
                if use_dir and len(group)>1:
                    noise=_sample_dirichlet(len(group),self.root_dirichlet_alpha,seed,dag.digest,g_tag)
                    ps=[(1.0-eps)*p+eps*n for p,n in zip(ps,noise)]
                probs.update({i:weight*p for i,p in zip(group,ps)})
        value=.5 if options['value']=='constant' else sum(clean_probs[i]*raw_gains[i] for i in chosen)
        selected=[actions[i] for i in chosen]
        row=dict(state_digest=dag.digest,goal=goal,remaining=remaining,actions_sha256=_fast_pool_digest(selected),
                 action_count=len(selected),forward_index=self.forwards,value=value,action_scope='factorized_window',
                 policy=options['policy'],value_mode=options['value'],window=mode,network_calls=calls,
                 policy_forward_index=policy_index,value_forward_index=value_index,policy_forwards=self.policy_forwards,
                 value_forwards=self.value_forwards,window_forwards=self.window_forwards)
        self.last_receipt=row
        if calls:
            self.emit(row)
            self.completed_forwards+=len(calls)
            self.completed_batches+=1
        return selected,[probs[i] for i in chosen],value,0.
