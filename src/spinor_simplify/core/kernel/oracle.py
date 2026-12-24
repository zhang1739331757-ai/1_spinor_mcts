"""Real public closure+chart oracle, cached with charged measured costs."""
from spinor_simplify.core.kernel import bootstrap
from spinor_simplify.core.kernel.bootstrap import ROOT
from spinor_simplify.core.kernel.core import *
import os,subprocess,sys,signal

PUBLIC_PROFILE={'schema':'public-closure-chart-demo-v1','seconds':8,'tool_seconds':3,'cheap_tool_seconds':2,
                'rounds':2,'maximum_regions':32,'post_whole_regions':0,'methods':['closure','chart'],
                'meaning':'finite bounded configuration; not all supported tool settings'}

class PublicOracle:
    def __init__(self,runtime,cache=None):
        self.runtime=str(Path(runtime).absolute());self.cache=Path(cache or ROOT/'runs/tool-cache');self.cache.mkdir(parents=True,exist_ok=True)
        self.calls=0;self.fresh_calls=0;self.charged_seconds=0.;self.hits=0
    def __call__(self,d):
        profile=dict(PUBLIC_PROFILE)
        if len(d.labels)==6:profile.update(seconds=30,tool_seconds=10,cheap_tool_seconds=5,schema='public-closure-chart-demo-n6-v2')
        self.calls+=1;key=digest({'source':d.record,'profile':profile});out=self.cache/key
        result=out/'observation.json'
        if result.exists():o=read(result);self.hits+=1
        else:
            self.fresh_calls+=1;out.mkdir(exist_ok=True);write(out/'source.json',d.record)
            cmd=[self.runtime,'-B',str(Path(__file__).absolute().parent/'probe.py'),str(out/'source.json'),str(out),'--seconds',str(profile['seconds'])]
            began=time.monotonic()
            with (out/'launcher.log').open('w') as log:
                p=subprocess.Popen(cmd,stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
                try:p.wait(timeout=profile['seconds']+20)
                except subprocess.TimeoutExpired:
                    # Only this newly created process group is stopped.
                    os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
            if not result.exists():
                o={'status':'outer_censored','source_C':cost(d),'endpoint_C':cost(d),'endpoint':d.record,'whole_seconds':time.monotonic()-began,'classification':'resource_or_coverage_unknown'};write(result,o)
            else:o=read(result)
        self.charged_seconds+=o.get('whole_seconds',0)
        endpoint=CutDAG(o.get('endpoint',d.record));gain=cost(endpoint)<cost(d)
        coverage=o.get('coverage',{});complete=bool(coverage.get('finite_scan_reported'))
        success=bool(gain and o.get('direct_chain_endpoint_bound'))
        return {'key':key,'source':d.digest,'source_C':cost(d),'endpoint_C':cost(endpoint),'endpoint':endpoint.record,
                'gain_fraction':max(0.,1-cost(endpoint)/max(1,cost(d))), 'verified_gain':success,
                'finite_scan_complete':complete,'strict_plateau_candidate':complete and not gain,
                'status':o['status'],'classification':o.get('classification'),
                'unknown':not success and not complete,'charged_seconds':o.get('whole_seconds',0),
                'artifact':str(result.relative_to(ROOT)),'effective_profile':profile,'production_global_plateau_certified':False}

