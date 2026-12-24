"""New atomic horizon contract; frozen H<=8 checkpoints keep their old contract."""
from dataclasses import asdict,dataclass
import math
from .search_task import SearchTask

TASK_VERSION='context-atomic-rank-h32-task-v1'
RETURN_VERSION='context-atomic-terminal-rank-return-v1'

@dataclass(frozen=True)
class ContextAtomicTask(SearchTask):
    def __post_init__(self):
        if type(self.horizon) is not int or not 1<=self.horizon<=32:raise ValueError('context horizon must be 1..32')
        SearchTask(self.root_rank,min(8,self.horizon),self.goal,self.gamma)
    def record(self):return dict(version=TASK_VERSION,return_version=RETURN_VERSION,**asdict(self))
    def features(self,remaining_steps):
        if type(remaining_steps) is not int or not 0<=remaining_steps<=self.horizon:raise ValueError('remaining horizon')
        return [float(self.goal=='rank_decrease'),float(self.goal=='one_term'),
                *[math.log1p(x)/32 for x in self.root_rank],remaining_steps/32,self.horizon/32,float(self.gamma)]
