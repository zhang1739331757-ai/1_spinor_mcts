"""Bounded same-run child-sum state inside an exact coordinate coefficient."""
from fractions import Fraction
from ..core.tool_task_v2 import digest


def encode(values):
    return [dict(scalar=str(v.scalar),powers=sorted(v.powers.items())) for v in values]


def keys(progress):
    """All live factors at both declared coordinate levels, including results."""
    found=set()
    maximum=progress.get('maximum_depth',2) if progress else 2
    if type(maximum) is not int or not 1<=maximum<=3:raise ValueError('coordinate child depth limit')
    for depth in range(maximum):
        if not progress:return found
        if not isinstance(progress,dict):raise ValueError('coordinate child progress')
        found.update(k for row in progress.get('coefficients',{}).values() for k,e in row['powers'])
        active=progress.get('child',{})
        found.update(k for row in active.get('remaining',[]) for k,e in row['powers'])
        progress=active.get('schedule',{}).get('linear_split',{})
    if progress:raise ValueError('coordinate child depth limit')
    return found


def attach(parent,child,progress,index,components,persist):
    signature=digest(encode(components))
    active=progress.get('child')
    child.current_node=index
    if active is not None:
        if active.get('schema')!='coordinate-child-sum-v2' or active.get('depth')!=child.linear_depth or active.get('coefficient')!=index or active.get('input')!=signature:
            raise ValueError('coordinate child input binding')
        remaining=active['remaining'];schedule=active['schedule'];count=len(remaining)
        if not isinstance(remaining,list) or count>len(components) or not isinstance(schedule,dict):raise ValueError('coordinate child coverage')
        if (schedule.get('mode') not in ('overlap','balanced') or type(schedule.get('cursor')) is not int
            or type(schedule.get('remaining')) is not int or not 0<=schedule['cursor']<=count
            or not 0<=schedule['remaining']<=count
            or 'linear_split' in schedule and child.linear_depth>=child.linear_maximum_depth
            or schedule['mode']=='balanced' and schedule['cursor']+schedule['remaining']!=count):
            raise ValueError('coordinate child schedule')
        decoded=[]
        for row in remaining:
            scalar=Fraction(row['scalar']);powers=row['powers']
            if str(scalar)!=row['scalar'] or len({k for k,e in powers})!=len(powers):raise ValueError('coordinate child scalar/factors')
            if any(k not in child.factors or type(e) is not int or not e for k,e in powers):raise ValueError('coordinate child factors')
            decoded.append(child.build(scalar,dict(powers)))
        child.sum_schedule=dict(schedule);child.pending_sum=(index,decoded)
    else:child.pending_sum=None

    first=True
    def checkpoint(remaining,force=False):
        nonlocal first
        parent.factors.update(child.factors)
        progress['child']=dict(schema='coordinate-child-sum-v2',depth=child.linear_depth,coefficient=index,input=signature,
            remaining=encode(remaining),schedule=dict(child.sum_schedule))
        import os
        persist(force or first and os.environ.get("SPINOR_CHART_FRONTIER_STORAGE")=="chunks-v1")
        first=False
    child.sum_checkpoint=checkpoint
