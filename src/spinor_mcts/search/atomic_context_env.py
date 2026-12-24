"""Whole-expression atomic environment with domain-aware exact quotients."""
from dataclasses import replace, fields
from functools import cached_property
import json
import time
from contextlib import nullcontext
from ..core.atomic_context import AtomicContextStateV1, AtomicContextTaskV1, canonical, digest
from ..core.momentum_constraints import MomentumConstraints
from ..dataio.cut_dag import CutDAG
from ..dataio.cut_structure import normalize
from ..dataio.graph_records import expression_from_record
from ..rewrite.atomic_signed import enumerate_actions, apply_atomic, guards
from ..runtime.atomic_budget import AtomicCapacity, AtomicDeadline

class CachedAtomicContextState(AtomicContextStateV1):
    """Memoize the unchanged identity of a genuinely immutable byte state."""
    @cached_property
    def key(self):return digest(self.record())

def cached_state(state):
    if isinstance(state,CachedAtomicContextState):return state
    return CachedAtomicContextState(**{f.name:getattr(state,f.name) for f in fields(state)})

def initial_state(whole,region,*,horizon=8,work=4096,context=None,model='unbound',behavior='unbound'):
    local=whole.sparse(region,maximum_terms=256,maximum_products=65536)
    normalized=normalize(whole)
    normalized_bytes=canonical(normalized.record)
    size=normalized.stats()['expanded_structure_nodes']
    domain=set(guards(local))
    if context and 'cumulative_domain' in context:
        extra=context['cumulative_domain']
        if not isinstance(extra,list) or any(not isinstance(x,str) for x in extra):raise ValueError('cumulative domain codec')
        domain.update(extra)
    # Domain factors are bound to complete immutable source DAG node contents.
    for node in whole.nodes:
        if node['type']=='power' and node['exponent']<0:
            domain.add('dag:'+digest(dict(nodes=whole.nodes[:node['base']+1],root=node['base'])))
    if context and 'physical_atomic' in context:
        from ..dataio.physical_atomic_contract import validate
        validate(context['physical_atomic'],whole)
        if horizon!=2:raise ValueError('physical H2 required')
        domain.add('physical:'+context['physical_atomic']['sha256'])
    return AtomicContextStateV1(local.canonical_bytes,normalized_bytes,canonical(whole.record),region,
        canonical(whole.constraints.record()),tuple(sorted(domain)),AtomicContextTaskV1(size,horizon),
        normalized_bytes,size,horizon,work,canonical(context or {}),model_version=model,behavior_version=behavior)

class AtomicContextEnvironment:
    def __init__(self,*,maximum_candidates=65536,maximum_terms=256,maximum_U=50000,maximum_bits=4096,bridge_limit=8,peak=3,compression=True,budget=None,preparation="reference",common_native=False,observer=None,incremental=False,preaction_aliases=False,enumeration="reference"):
        if preparation not in ("reference","exact","lazy"):raise ValueError("preparation contract")
        if enumeration not in ("reference","indexed-v1","indexed-v2"):raise ValueError("enumeration implementation")
        self.enumeration=enumeration
        self.physical=False;self.observer=observer
        self.incremental=incremental;self.persistent={};self.preaction_aliases=preaction_aliases
        self.anchors={};self.bindings={};self.runtime_states={}
        if incremental and (preparation!='lazy' or common_native):raise ValueError('incremental requires complete lazy domain')
        self.common_native=common_native;self.preparation=preparation;self.parsed={};self.rebuilt={};self.pending={}
        self.maximum_candidates=maximum_candidates;self.maximum_terms=maximum_terms;self.maximum_U=maximum_U
        self.maximum_bits=maximum_bits;self.bridge_limit=bridge_limit;self.peak=peak;self.compression=compression
        self.budget=budget;self.stats=dict(raw_actions=0,classes=0,previews=0,cache_hits=0);self.cache={};self.total_descriptors=0
    def phase(self,name):
        return self.budget.phase(name) if self.budget else nullcontext()
    def parsed_state(self,s):
        key=(s.local,s.constraints,s.anchor)
        if self.preparation!='reference' and key in self.parsed:
            self.stats['parse_cache_hits']=self.stats.get('parse_cache_hits',0)+1
            return self.parsed[key]
        with self.phase('parse_seconds'):
            if self.preparation!='reference' and s.anchor in self.anchors:anchor=self.anchors[s.anchor]
            else:
                anchor=CutDAG(json.loads(s.anchor))
                if self.preparation!='reference':self.anchors[s.anchor]=anchor
            out=(expression_from_record(json.loads(s.local)),MomentumConstraints.from_record(json.loads(s.constraints)),anchor)
        if self.preparation!='reference':
            if len(self.parsed)>=4096:self.parsed.clear()
            self.parsed[key]=out
        return out
    def coverage(self):
        return dict(schema='atomic-domain-coverage-v3' if self.physical else 'atomic-domain-coverage-v2',preparation=self.preparation,enumeration=self.enumeration,
            policy_domain='native-common-restricted' if self.common_native else ('algebra-alias' if self.preparation=='lazy' else 'exact-successor-quotient'),
            states=[dict(**({'raw_actions':[a.record for a in d['raw']]} if self.physical else {}),state=k,raw_count=len(d['raw']),class_count=len(d['classes']),
                order_digest=d['order_digest'],complete=d['complete'],
                materialized=list(d['children'].values) if isinstance(d['children'],LazyChildren) else list(range(len(d['children']))),
                unmaterialized=[i for i in range(len(d['classes'])) if i not in d['children'].values] if isinstance(d['children'],LazyChildren) else [],
                raw_to_class=d['raw_to_class'],class_to_raw=d['class_to_raw']) for k,d in self.cache.items()],
            incomplete_decisions=self.pending)
    def runtime_state(self,s):
        if not self.incremental:return s
        if isinstance(s,CachedAtomicContextState):return s
        identity=id(s)
        if identity not in self.runtime_states:
            if len(self.runtime_states)>=4096:raise AtomicCapacity('runtime_state_cache_capacity')
            self.runtime_states[identity]=(s,cached_state(s))
        return self.runtime_states[identity][1]

    def binding(self,s):
        key=(s.anchor,s.region,s.context,s.constraints)
        if self.preparation!='reference' and key in self.bindings:return self.bindings[key]
        value=digest(dict(anchor=json.loads(s.anchor),region=s.region,context=json.loads(s.context),constraints=json.loads(s.constraints)))
        if self.preparation!='reference':self.bindings[key]=value
        return value
    def transition(self,s,a,*,preview=False):
        started=time.monotonic()
        try:return self._transition(s,a)
        finally:
            if self.budget:
                key='exact_preview_seconds' if preview else 'execution_replay_seconds'
                self.budget.timings[key]=self.budget.timings.get(key,0.)+time.monotonic()-started
    def _transition(self,s,a):
        if self.budget:self.budget.check(1)
        if not s.remaining_H or not s.remaining_work:raise ValueError('terminal state')
        local,c,anchor=self.parsed_state(s)
        with self.phase('local_rewrite_seconds'):child=apply_atomic(local,a,c,self.binding(s))
        if child.term_count>self.maximum_terms:raise AtomicCapacity('local_terms')
        if any(max(abs(t.coefficient.numerator).bit_length(),t.coefficient.denominator.bit_length())>self.maximum_bits for t in child.terms):raise AtomicCapacity('coefficient_bits')
        rebuild_key=(s.key,child.canonical_bytes)
        if self.preparation!='reference' and rebuild_key in self.rebuilt:
            whole,stats=self.rebuilt[rebuild_key];self.stats['rebuild_cache_hits']=self.stats.get('rebuild_cache_hits',0)+1
        else:
            if self.incremental:
                if s.anchor not in self.persistent:
                    with self.phase('persistent_import_seconds'):self.persistent[s.anchor]=anchor.persistent(budget=self.budget)
                with self.phase('incremental_normalization_seconds'):
                    view=self.persistent[s.anchor].replace_sparse(s.region,child)
                with self.phase('structure_seconds'):stats=view.stats()
                with self.phase('compatibility_export_seconds'):whole=view.export()
                self.stats['ancestors_recomputed']=self.stats.get('ancestors_recomputed',0)+view.ancestors
            else:
                with self.phase('parent_rebuild_seconds'):rebuilt=anchor.replace_sparse(s.region,child)
                with self.phase('normalization_seconds'):whole=normalize(rebuilt)
                with self.phase('structure_seconds'):stats=whole.stats()
            if self.preparation!='reference':
                if len(self.rebuilt)>=4096:self.rebuilt.clear()
                self.rebuilt[rebuild_key]=(whole,stats)
        C=stats['expanded_structure_nodes']
        if stats['unique_nodes']>self.maximum_U or C>max(1,s.task.root_C)*self.peak:raise AtomicCapacity('DAG_peak')
        improved=C<s.best_C;bridge=0 if improved else s.bridge_steps+1
        if bridge>self.bridge_limit:raise AtomicCapacity('bridge_capacity')
        out=replace(s,local=child.canonical_bytes,whole=canonical(whole.record),
            domain=tuple(sorted(set(s.domain)|set(a.record['required_domain']))),
            best_C=min(s.best_C,C),best_whole=canonical(whole.record) if improved else s.best_whole,
            remaining_H=s.remaining_H-1,remaining_work=s.remaining_work-1,bridge_steps=bridge)
        return out,out.q-s.q
    def domain(self,s):
        if any(x.startswith('physical:') for x in s.domain):self.physical=True
        if self.budget:self.budget.check()
        if s.key in self.cache:self.stats['cache_hits']+=1;return self.cache[s.key]
        if self.observer:self.observer('domain_started',dict(state=s.key,record=s.record(),preparation=self.preparation))
        local,constraints,_=self.parsed_state(s)
        started=time.monotonic()
        enumerator=enumerate_actions
        if self.enumeration=='indexed-v1':
            from ..rewrite.atomic_signed import enumerate_actions_indexed
            enumerator=enumerate_actions_indexed
        elif self.enumeration=='indexed-v2':
            from ..rewrite.atomic_signed import enumerate_actions_preaction
            enumerator=enumerate_actions_preaction
        try:raw=enumerator(local,constraints,self.binding(s),maximum=self.maximum_candidates,budget=self.budget)
        except (AtomicCapacity,AtomicDeadline) as exc:
            self.pending[s.key]=dict(status='enumeration_censored',reason=str(exc),complete=False,raw_count=None)
            if self.observer:self.observer('domain_censored',dict(state=s.key,**self.pending[s.key]))
            raise
        finally:
            if self.budget:self.budget.timings['enumeration_seconds']=self.budget.timings.get('enumeration_seconds',0.)+time.monotonic()-started
        if self.common_native:
            self.stats['unsupported_native_actions']=self.stats.get('unsupported_native_actions',0)+sum(a.record['native'] is None for a in raw)
            raw=tuple(a for a in raw if a.record['native'] is not None)
        if self.observer:self.observer('actions_enumerated',dict(state=s.key,raw_actions=[a.record for a in raw],raw_count=len(raw)))
        self.total_descriptors+=len(raw)
        if self.total_descriptors>1000000:raise AtomicCapacity('total_candidate_descriptors')
        if len(self.cache)>=4096:raise AtomicCapacity('materialized_states')
        if self.preparation=='lazy':
            from ..rewrite.atomic_signed import alias_key
            groups={}
            proofs={}
            for a in raw:
                if self.budget:self.budget.check(1)
                if self.preaction_aliases:
                    from ..rewrite.atomic_signed import bound_alias_certificate
                    with self.phase('local_alias_proof_seconds'):
                        certificate=bound_alias_certificate(local,a,constraints,self.binding(s))
                    key=certificate['key'];proofs[a.fingerprint.hex()]=certificate
                else:key=alias_key(a)
                groups.setdefault(key,[]).append(a)
            classes=tuple(tuple(g) for g in sorted(groups.values(),key=lambda g:min(a.fingerprint for a in g)))
            result=dict(raw=raw,classes=classes,children=LazyChildren(self,s,classes),
                raw_to_class={a.fingerprint.hex():i for i,g in enumerate(classes) for a in g},
                class_to_raw=[[a.fingerprint.hex() for a in g] for g in classes],
                complete=True,policy_domain='algebra-alias-v2' if self.preaction_aliases else 'algebra-alias-v1',alias_contract='bound-local-delta-alias-v1' if self.preaction_aliases else 'identical-bound-replacement-v1',alias_proofs=proofs,
                order_digest=digest([[a.fingerprint.hex() for a in g] for g in classes]))
            self.cache[s.key]=result;self.pending.pop(s.key,None);self.stats['raw_actions']+=len(raw);self.stats['classes']+=len(classes)
            if self.observer:self.observer('domain_completed',dict(state=s.key,raw_count=len(raw),class_count=len(classes),order_digest=result['order_digest'],class_to_raw=result['class_to_raw'],preparation=self.preparation))
            return result
        groups={};children={}
        self.pending[s.key]=dict(raw_count=len(raw),materialized=0,status='preparing')
        for a in raw:
            if self.budget:self.budget.check()
            # Capacity during preview invalidates the decision; never silently remove a legal action.
            try:child,reward=self.transition(s,a,preview=True)
            except AtomicCapacity as e:
                self.pending[s.key]['status']='preview_'+str(e)
                if self.observer:self.observer('domain_censored',dict(state=s.key,**self.pending[s.key]))
                raise AtomicCapacity('preview_'+str(e)) from e
            self.stats['previews']+=1;self.pending[s.key]['materialized']+=1
            if self.observer and self.pending[s.key]['materialized']%64==0:
                self.observer('domain_progress',dict(state=s.key,**self.pending[s.key]))
            key=child.key if self.compression else a.fingerprint.hex()
            groups.setdefault(key,[]).append(a);children[key]=(child,reward)
        ordered=sorted(groups,key=lambda k:min(a.fingerprint for a in groups[k]));classes=tuple(tuple(groups[k]) for k in ordered)
        result=dict(raw=raw,classes=classes,children=tuple(children[k] for k in ordered),
            raw_to_class={a.fingerprint.hex():i for i,g in enumerate(classes) for a in g},
            class_to_raw=[[a.fingerprint.hex() for a in g] for g in classes],
            complete=True,order_digest=digest([[a.fingerprint.hex() for a in g] for g in classes]))
        self.stats['raw_actions']+=len(raw);self.stats['classes']+=len(classes)
        self.cache[s.key]=result;self.pending.pop(s.key,None)
        if self.observer:self.observer('domain_completed',dict(state=s.key,raw_count=len(raw),class_count=len(classes),order_digest=result['order_digest'],class_to_raw=result['class_to_raw'],child_keys=[child.key for child,_ in result['children']],preparation=self.preparation))
        return result


class LazyChildren:
    """Complete edge domain; materialization failure is never a skipped edge."""
    def __init__(self,env,state,classes):
        self.env=env;self.state=state;self.classes=classes;self.values={};self.successors={};self.failures={}
    def __len__(self):return len(self.classes)
    def __getitem__(self,index):
        if not 0<=index<len(self.classes):raise IndexError(index)
        if index not in self.values:
            try:
                child,reward=self.env.transition(self.state,self.classes[index][0],preview=False)
            except (AtomicCapacity, AtomicDeadline) as exc:
                self.failures[index]=dict(status='censored',reason=str(exc))
                raise
            self.values[index]=(child,reward)
            self.successors[index]=child.key
            self.env.stats['selected_materializations']=self.env.stats.get('selected_materializations',0)+1
        return self.values[index]


class P0OutcomeAdapter:
    """Consume P0 records through explicit P1 verifier and state-codec callbacks.

    Never derives trusted hashes from submitted receipts. The state codec must
    carry exact resources and the frozen context; unsupported cumulative-domain
    changes are rejected by P0 rather than silently omitted.
    """
    def __init__(self,task,*,trusted_task,root_receipts,trusted_receipts,state_codec,tool,verify_receipt,stop_evidence=None,domain_verifier=None):
        from ..core.tool_task_v2 import validate_task,plateau
        validate_task(task,trusted_task)
        self.task=task;self.trusted_task=trusted_task;self.root_receipts=root_receipts
        self.trusted_receipts=frozenset(trusted_receipts)
        self.certificate=plateau(task,root_receipts,trusted_task=trusted_task,trusted_receipts=self.trusted_receipts)
        self.domain_verifier=domain_verifier
        self.state_codec=state_codec;self.tool=tool;self.verify_receipt=verify_receipt;self.stop_evidence=stop_evidence

    def __call__(self,state,path,reason):
        from ..core.tool_task_v2 import validate_state,outcome
        record=self.state_codec(state,path)
        validate_state(record,self.task,trusted_task=self.trusted_task)
        if record['raw']!=digest(json.loads(state.whole)) or record['path']!=digest(list(path)) or record['remaining_H']!=state.remaining_H:
            raise ValueError('P0 codec does not bind actual exploration/path/H')
        receipt=self.tool(state,record)
        accepted=self.verify_receipt(state,path,record,receipt)
        if accepted is not True:raise ValueError('independent receipt verification rejected')
        trusted=set(self.trusted_receipts);trusted.add(receipt['sha256'])
        stop=None
        if reason in ('empty_domain','cycle_stop'):
            if self.stop_evidence is None:raise AtomicCapacity('missing_stop_verifier')
            stop=self.stop_evidence(state,path,record,reason)
            # Callback is an independent verifier, not data from the tool.
            trusted.add(stop['sha256'])
        return outcome(self.task,record,self.certificate,self.root_receipts,receipt,
                       trusted_task=self.trusted_task,trusted_receipts=trusted,
                       terminal_reason=reason,terminal_evidence=stop)


    def validate_search_domain(self,state,path,domain):
        from ..core.tool_task_v2 import validate_domain
        if self.domain_verifier is None:raise AtomicCapacity('P0_complete_action_codec_pending')
        record=self.state_codec(state,path)
        contract_domain,trusted_domain=self.domain_verifier(state,path,domain,record)
        return validate_domain(contract_domain,self.task,record,trusted_task=self.trusted_task,trusted_domain=trusted_domain)
