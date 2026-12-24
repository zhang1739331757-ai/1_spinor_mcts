"""Realized deterministic-tool unlock semantics, independent of neural values."""
from dataclasses import dataclass
import math

VERSION = 'deterministic-tool-unlock-v1'
VALUE_VERSION = 'observed-tool-unlock-log-gain-v1'


@dataclass(frozen=True)
class ToolBridgeTask:
    root_measure: int
    metric: str = 'native-C'
    tool: str = 'signed-schouten-closure-v1'

    def __post_init__(self):
        if type(self.root_measure) is not int or self.root_measure < 0:
            raise ValueError('exact nonnegative root measure required')
        if self.metric not in ('native-C','whole-laurent-terms'):
            raise ValueError('unknown bridge measure')

    def outcome(self, raw_measure, closed_measure, *, completed):
        if any(type(x) is not int or x < 0 for x in (raw_measure,closed_measure)):
            raise ValueError('exact nonnegative measures required')
        if not completed:
            return dict(status='censored',escaped=False,reward=None)
        # Merely lowering the raw expression, or running a no-op tool, is
        # insufficient. Both an actual tool gain and net whole gain are needed.
        escaped=closed_measure < raw_measure and closed_measure < self.root_measure
        reward=((math.log1p(self.root_measure)-math.log1p(closed_measure))/math.log1p(self.root_measure)
                if escaped and self.root_measure else 0.)
        return dict(status='completed',escaped=escaped,reward=reward,
                    raw_measure=raw_measure,closed_measure=closed_measure,root_measure=self.root_measure,
                    tool_gain=raw_measure-closed_measure,net_gain=self.root_measure-closed_measure,
                    task=VERSION,value_contract=VALUE_VERSION,metric=self.metric,tool=self.tool,gamma=1)
