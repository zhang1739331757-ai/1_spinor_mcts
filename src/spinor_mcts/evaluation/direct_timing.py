"""Measured continuation costs; diagnostics do not certify arithmetic progress."""
import json
from pathlib import Path


def measured_costs(folder):
    costs={}
    for path in Path(folder).rglob('chart.log'):
        # Bounded diagnostic tails; no frontier decoding or historical inputs.
        with path.open('rb') as stream:
            stream.seek(max(0,path.stat().st_size-256000));raw=stream.read().decode(errors='replace')
        active={}
        for line in raw.splitlines():
            if not line.startswith('arithmetic-phase '):continue
            try:r=json.loads(line[len('arithmetic-phase '):])
            except (ValueError,TypeError):continue
            key=(r['phase'],r.get('depth'),r.get('node'))
            if r['event']=='start':active[key]=r['elapsed_seconds']
            elif r['event']=='completed' and key in active:
                costs[r['phase']]=max(costs.get(r['phase'],0.),r['elapsed_seconds']-active.pop(key))
    return costs


def continuation_window(costs, *, minimum_compute=2.):
    load=costs.get('frontier-load',0.)
    construct=costs.get('frontier-snapshot',0.)
    publish=costs.get('frontier-publish',0.)
    # Initial estimate remains explicit until a load has actually completed.
    # Snapshot and publication costs reserve a complete commit, not a percent.
    reserve=max(.5,construct+publish)*1.25+.25
    return dict(load_seconds=load,minimum_compute_seconds=minimum_compute,
                publish_reserve_seconds=reserve,minimum_seconds=load+minimum_compute+reserve)


def chart_slice(seconds, costs):
    window=continuation_window(costs)
    return max(.001,seconds-window['publish_reserve_seconds'])
