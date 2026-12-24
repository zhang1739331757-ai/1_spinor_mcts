"""Atomic whole-context incremental return contract. No optional dependencies."""
from dataclasses import dataclass
import hashlib
import json
import math

TASK = 'atomic-context-best-gain-v1'
ACTION = 'signed-context-action-v2'
NORMALIZATION = 'exact-dag-normalization-v1'

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()

@dataclass(frozen=True)
class AtomicContextTaskV1:
    root_C: int
    horizon: int = 8
    gamma: int = 1
    def __post_init__(self):
        if type(self.root_C) is not int or self.root_C < 0: raise ValueError('root C')
        if type(self.horizon) is not int or not 1 <= self.horizon <= 32: raise ValueError('H contract')
        if self.gamma != 1: raise ValueError('incremental return requires gamma=1')
    def quality(self, best_C):
        if not 0 <= best_C <= self.root_C: raise ValueError('best must retain source')
        return 0. if not self.root_C else (math.log1p(self.root_C)-math.log1p(best_C))/math.log1p(self.root_C)
    def record(self):
        return dict(id=TASK, root_C=self.root_C, horizon=self.horizon, gamma=1)

@dataclass(frozen=True)
class AtomicContextStateV1:
    # Canonical bytes prevent caller mutations and keep core independent of DAG codecs.
    local: bytes
    whole: bytes
    anchor: bytes
    region: int
    constraints: bytes
    domain: tuple[str, ...]
    task: AtomicContextTaskV1
    best_whole: bytes
    best_C: int
    remaining_H: int
    remaining_work: int
    context: bytes = b'{}'
    bridge_steps: int = 0
    history: tuple[str, ...] = ()
    model_version: str = 'unbound'
    behavior_version: str = 'unbound'
    def __post_init__(self):
        if not 0 <= self.remaining_H <= self.task.horizon: raise ValueError('remaining H')
        if self.remaining_work < 0: raise ValueError('remaining work')
        self.task.quality(self.best_C)
        if tuple(sorted(set(self.domain))) != self.domain: raise ValueError('canonical cumulative domain required')
    def record(self):
        return dict(schema='atomic-context-state-v1',local=json.loads(self.local),whole=json.loads(self.whole),
            anchor=json.loads(self.anchor),region=self.region,constraints=json.loads(self.constraints),
            domain=list(self.domain),task=self.task.record(),best_whole=json.loads(self.best_whole),
            best_C=self.best_C,remaining_H=self.remaining_H,remaining_work=self.remaining_work,
            context=json.loads(self.context),bridge_steps=self.bridge_steps,history=list(self.history),
            model_version=self.model_version,behavior_version=self.behavior_version,
            action_version=ACTION,normalization=NORMALIZATION)
    @property
    def key(self): return digest(self.record())
    @property
    def q(self): return self.task.quality(self.best_C)

def observed_returns(qualities, *, completed, reason):
    if not completed: return [None] * max(0,len(qualities)-1)
    if reason not in ('horizon','empty_domain','work_budget'): raise ValueError('unobserved terminal')
    if any(b+1e-12<a for a,b in zip(qualities,qualities[1:])): raise ValueError('best quality decreased')
    return [qualities[-1]-q for q in qualities[:-1]]


def behavior_contract(*, model, value_mode, uniform=False, simulations=4,
                      compression=True, preparation='exact', maximum_work=1000000,
                      horizon=2, seconds=10, stopping='wall', features='atomic-quotient-context-v2'):
    """All decision-changing settings, separate from source/model identity."""
    if value_mode not in ('zero', 'diagnostic', 'admitted'):
        raise ValueError('unknown value activation mode')
    return dict(schema='atomic-behavior-v2', model=model, value_mode=value_mode,
                policy='uniform-classes' if uniform else 'learned', simulations=simulations,
                compression=compression, preparation=preparation, maximum_work=maximum_work,
                horizon=horizon, seconds=seconds, stopping=stopping, features=features,
                action=ACTION, task=TASK, normalization=NORMALIZATION,
                c_puct=1.5, temperature=1., noise=0., peak=3, bridge_limit=8,
                maximum_terms=256, maximum_U=50000, maximum_bits=4096,
                maximum_candidates=65536)


def value_activation(expert, mode, *, horizon, behavior=None):
    """Old label-presence flags never authorize deployment."""
    if mode == 'zero':
        return dict(enabled=False, mode=mode, reason='explicit_zero')
    if mode == 'diagnostic':
        return dict(enabled=True, mode=mode, reason='experimental_override', experimental=True)
    if mode != 'admitted':
        raise ValueError('unknown value mode')
    audit=expert.get('value_audit', {})
    admission=expert.get('value_admission', {})
    ok=(audit.get('effective_value_updates', 0)>0 and
        admission.get('calibration_status')=='passed' and
        admission.get('search_admission_status')=='passed' and
        admission.get('model_hash')==expert.get('checkpoint_sha256') and
        horizon in admission.get('validated_horizons', []) and
        behavior is not None and (decision_digest(behavior,enabled=True) if behavior.get('schema')=='atomic-behavior-v3' else digest(behavior)) in admission.get('behavior_digests', []))
    return dict(enabled=bool(ok), mode=mode, reason='admitted' if ok else 'missing_or_stale_admission')


def activated_behavior(settings,activation,admission=None):
    """Bind the actual switch and its evidence, including a refused admission."""
    return dict(settings,actual_value_enabled=bool(activation['enabled']),
                activation_reason=activation['reason'],
                admission_digest=digest(admission) if admission else None)


def provider_activation(model_hash,behavior,activation,zero_value,expert):
    """Validate actual value use at the direct provider boundary."""
    if activation is None:
        if zero_value is False:raise ValueError('explicit value requires admission or diagnostic activation')
        return dict(enabled=False,mode='zero',reason='no_admission'),True
    enabled=bool(activation.get('enabled'))
    if zero_value is not None and bool(zero_value)==enabled:raise ValueError('activation/effective value mismatch')
    if enabled:
        if not behavior or behavior.get('model')!=model_hash:raise ValueError('missing model/behavior binding')
        mode=activation.get('mode')
        if mode=='diagnostic':
            if activation.get('experimental') is not True or behavior.get('value_mode')!='diagnostic':raise ValueError('diagnostic must be explicit')
        elif mode=='admitted':
            settings={k:v for k,v in behavior.items() if k not in ('actual_value_enabled','activation_reason','admission_digest')}
            if not expert or expert.get('checkpoint_sha256')!=model_hash or not value_activation(expert,'admitted',horizon=behavior['horizon'],behavior=settings)['enabled']:raise ValueError('unverified value admission')
        else:raise ValueError('unknown enabled value mode')
    if behavior is not None and 'actual_value_enabled' in behavior and bool(behavior['actual_value_enabled'])!=enabled:raise ValueError('behavior/effective value mismatch')
    return dict(activation),not enabled


VALUE_TRANSFORMS = ('zero', 'constant', 'raw', 'scaled', 'shadow')

def value_settings(settings, *, transform='raw', scale=1., constant=.45, root_probe=False, scope=None):
    import math
    if transform not in VALUE_TRANSFORMS or not math.isfinite(scale) or not 0<=scale<=1 or not math.isfinite(constant) or not 0<=constant<=1:
        raise ValueError('value transform range')
    return dict(settings, schema='atomic-behavior-v3', value_transform=transform,
                value_scale=scale, value_constant=constant, root_probe=bool(root_probe),
                value_scope=scope or {'physics':'algebra-only','horizon':settings['horizon']})

def decision_digest(behavior, *, enabled=None):
    if behavior.get('schema')!='atomic-behavior-v3':return digest(behavior)
    b={k:v for k,v in behavior.items() if k not in ('activation_reason','admission_digest','value_mode')}
    b['actual_value_enabled']=bool(behavior.get('actual_value_enabled',False) if enabled is None else enabled)
    if b.get('value_transform') in ('zero','shadow'):b['actual_value_enabled']=False
    return digest(b)

def transformed_value(raw, q, settings, *, enabled, terminal=False):
    import math
    if not math.isfinite(raw) or not 0<=raw<=1-q+1e-6:raise ValueError('raw incremental value range')
    mode=settings.get('value_transform','raw');cap=max(0.,1-q)
    if mode not in VALUE_TRANSFORMS:raise ValueError('value transform')
    transformed = min(settings.get('value_constant',.45),cap) if mode=='constant' else raw*settings.get('value_scale',1.) if mode=='scaled' else raw
    if mode=='zero':transformed=0.
    actual=0. if terminal or not enabled or mode in ('zero','shadow') else transformed
    return transformed,actual
