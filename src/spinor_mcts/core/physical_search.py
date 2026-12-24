"""Versioned, dependency-free contracts for budget-conditioned factor search.

DAGs and proofs are immutable content-addressed objects.  A state includes the
original domain, relation generators, expert contract, and path budget; equal
row spaces alone never identify search states.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from math import isfinite, log1p

STATE_VERSION = 'physical-whole-state-v4'
ACTION_VERSION = 'physical-option-action-v4'
VALUE_VERSION = 'macro-extra-native-log-gain-v2'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def quality(root, best):
    if type(root) is not int or type(best) is not int or not 0 <= best <= root:
        raise ValueError('quality requires 0 <= best <= root')
    return 0.0 if root == 0 else (log1p(root) - log1p(best)) / log1p(root)


@dataclass(frozen=True)
class FactorState:
    dag: str
    best: str
    domain: str
    context: str
    root_size: int
    best_size: int
    budget_ms: int
    expert_contract: str
    focus: int = -1
    bridge_steps: int = 0
    attempted: tuple = ()
    ancestors: tuple = ()
    physical_spec: str = ""
    representation: str = "native-bracket-dag"
    task_progress: tuple = ()
    behavior_version: str = "macro-behavior-v2"
    certification: str = ""
    relations: str = ""
    version: str = STATE_VERSION

    def __post_init__(self):
        for name in ('dag', 'best', 'domain', 'context'):
            x = getattr(self, name)
            if not isinstance(x, str) or len(x) != 64 or any(c not in '0123456789abcdef' for c in x):
                raise ValueError('invalid content digest: ' + name)
        quality(self.root_size, self.best_size)
        if type(self.budget_ms) is not int or self.budget_ms < 0:
            raise ValueError('invalid remaining path budget')
        if self.version not in (STATE_VERSION, 'factor-whole-state-v2', 'factor-whole-state-v1') or not 0 <= self.bridge_steps <= 8:
            raise ValueError('invalid state contract')
        if type(self.attempted) is not tuple or type(self.ancestors) is not tuple:
            raise TypeError('state histories must be immutable')

    @property
    def loop_key(self):
        return sha256(canonical([self.dag,self.domain,self.context,self.physical_spec,self.representation,
            self.task_progress,self.expert_contract,self.behavior_version,self.certification,self.relations])).hexdigest()

    @property
    def record(self):
        return asdict(self)

    @property
    def canonical_bytes(self):
        return canonical(self.record)

    @property
    def digest(self):
        return sha256(self.canonical_bytes).digest()

    @classmethod
    def from_record(cls, record):
        r = dict(record)
        for key in ('attempted', 'ancestors', 'task_progress'):
            if key not in r: continue
            r[key] = tuple(tuple(x) if isinstance(x,list) else x for x in r[key])
        return cls(**r)


@dataclass(frozen=True)
class FactorAction:
    method: str
    region: int = -1
    seconds: int = 1
    expert: str = 'none'
    parameters: tuple = ()
    version: str = ACTION_VERSION

    def __post_init__(self):
        if self.version != ACTION_VERSION or self.seconds not in (0, 1, 10, 30, 60, 300):
            raise ValueError('unsupported option contract/budget tier')
        if type(self.parameters) is not tuple or type(self.region) is not int:
            raise TypeError('invalid option parameters')

    @property
    def rule_id(self):
        return self.method

    @property
    def record(self):
        return asdict(self)

    @property
    def fingerprint(self):
        return sha256(canonical(self.record)).digest()

    @classmethod
    def from_record(cls, record):
        r = dict(record); r['parameters'] = tuple(r['parameters'])
        return cls(**r)


@dataclass(frozen=True)
class FactorTransition:
    state: FactorState
    reward: float
    done: bool
    success: bool
    truncated: bool = False

    def __post_init__(self):
        if type(self.state) is not FactorState or type(self.reward) is not float or not isfinite(self.reward):
            raise TypeError('invalid factor transition')
        if not 0 <= self.reward <= 1 or any(type(x) is not bool for x in (self.done, self.success, self.truncated)):
            raise ValueError('invalid whole-return transition')
        if self.success and (not self.done or self.truncated):
            raise ValueError('inconsistent success')
        if self.truncated and (not self.done or self.success):
            raise ValueError('inconsistent censoring')

