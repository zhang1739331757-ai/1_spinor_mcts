"""Versioned task semantics shared by GNN, supervision and exact search.

Rank follows SciPostPhys1005 Eq.12 on the complete canonical Laurent state.
Budget censoring is not a negative training outcome.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math

TASK_VERSION = 'canonical-rank-task-v1'
RETURN_VERSION = 'single-player-horizon-markov-rank-return-v2'


@dataclass(frozen=True)
class SearchTask:
    root_rank: tuple[int, int, int, int, int]
    horizon: int
    goal: str = 'rank_decrease'
    gamma: float = 0.99

    def __post_init__(self):
        if (type(self.root_rank) is not tuple or len(self.root_rank) != 5 or
                any(type(x) is not int or x < 0 for x in self.root_rank)):
            raise ValueError('task requires exact nonnegative canonical root rank')
        if self.root_rank[1] != self.root_rank[2] + self.root_rank[3]:
            raise ValueError('inconsistent canonical rank')
        if type(self.horizon) is not int or not 1 <= self.horizon <= 8:
            raise ValueError('invalid task horizon')
        if self.goal not in ('rank_decrease', 'one_term'):
            raise ValueError('unknown task goal')
        if type(self.gamma) not in (int, float) or not math.isfinite(self.gamma) or not 0 < self.gamma <= 1:
            raise ValueError('invalid discount')

    def success(self, rank):
        return tuple(rank) < self.root_rank if self.goal == 'rank_decrease' else rank[0] <= 1

    def reward(self, rank, *, terminal):
        return (1.0 if self.success(rank) else -1.0) if terminal else 0.0

    def record(self):
        return dict(version=TASK_VERSION, return_version=RETURN_VERSION, **asdict(self))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.record(), sort_keys=True).encode()).hexdigest()

    def features(self, remaining_steps):
        if type(remaining_steps) is not int or not 0 <= remaining_steps <= self.horizon:
            raise ValueError('remaining steps outside task')
        # Remaining compute is a censoring guard, not a success/failure label.
        return [float(self.goal == 'rank_decrease'), float(self.goal == 'one_term'),
                *[math.log1p(x) / 32 for x in self.root_rank],
                remaining_steps / 8, self.horizon / 8, float(self.gamma)]

    def discounted_return(self, endpoint_rank, transitions, *, censored=False):
        if censored:
            return None
        if type(transitions) is not int or not 1 <= transitions <= self.horizon:
            raise ValueError('invalid completed trajectory length')
        return self.gamma ** (transitions - 1) * self.reward(endpoint_rank, terminal=True)
