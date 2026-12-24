"""Parent-owned bounded work leases; workers cannot issue their own credit.

A progress/renewal acknowledgement never refunds credit. Only a normal final
RPC result reconciles its unused reservation. Legacy subcalls only confirm
lower bounds; they never return previously authorized credit.
Wire records are plain JSON and bound to one parent request and sequence.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import time

VERSION='parent-authorized-monotone-work-leases-v2'
RESOURCES=('chart_operations','native_events')
GLOBAL_ENVELOPE={'chart_operations':80_000_000,'native_events':2_000_000}
DEFAULT_QUANTA={key:value//100 for key,value in GLOBAL_ENVELOPE.items()}
MAX_MESSAGES=4096
_consumer=ContextVar('macro_work_lease_consumer_v5',default=None)

class WorkLeaseProtocolError(ValueError):pass
class WorkLeaseExhausted(RuntimeError):pass

def _integer(value,name,minimum=0):
    if type(value) is not int or value<minimum:raise WorkLeaseProtocolError('invalid '+name)
    return value

class ParentWorkLedger:
    """Trusted parent state. Authority is recorded before a reply is sent."""
    def __init__(self,request_id,allowances,*,quanta=None,segmented=True):
        if type(request_id) is not int or request_id<1:raise WorkLeaseProtocolError('invalid request id')
        if type(allowances) is not dict or set(allowances)!=set(RESOURCES):raise WorkLeaseProtocolError('invalid allowance fields')
        self.request_id=request_id;self.caps={key:_integer(allowances[key],key) for key in RESOURCES}
        if any(self.caps[k]>GLOBAL_ENVELOPE[k] for k in RESOURCES):raise WorkLeaseProtocolError('allowance exceeds global envelope')
        if type(segmented) is not bool:raise WorkLeaseProtocolError('invalid lease policy')
        self.segmented=segmented
        self.quanta=dict(DEFAULT_QUANTA if quanta is None else quanta) if segmented else {key:max(1,value) for key,value in self.caps.items()}
        if segmented and (set(self.quanta)!=set(RESOURCES) or any(type(v) is not int or not 1<=v<=DEFAULT_QUANTA[k] for k,v in self.quanta.items())):raise WorkLeaseProtocolError('lease exceeds one percent envelope')
        self.lower={key:0 for key in RESOURCES};self.upper=dict(self.lower)
        self.sequence=0;self.exact=False;self.legacy=None;self.legacy_ceiling=None;self._preauthorized=False;self.events=[];self.message_seconds=0.
    def preauthorize_full_call(self,allowances):
        if self.segmented or self._preauthorized or self.sequence or self.events or any(self.upper.values()):raise WorkLeaseProtocolError('full RPC preauthorization must precede all work')
        if type(allowances) is not dict or set(allowances)!=set(RESOURCES):raise WorkLeaseProtocolError('invalid full RPC resources')
        checked={k:_integer(allowances[k],k) for k in RESOURCES}
        if any(checked[k]>self.caps[k] for k in RESOURCES):raise WorkLeaseProtocolError('full RPC allowance exceeds cap')
        self._preauthorized=True;self.upper=checked
        for key,value in checked.items():
            if value:self.events.append(dict(sequence=0,resource=key,operation='parent_rpc_pre_authorize',confirmed=0,granted=value,authorized_upper=value,parent_monotonic=time.monotonic(),parent_processing_seconds=0.))
        return dict(checked)
    def handle(self,message):
        started=time.monotonic()
        fields={'schema','request_id','sequence','resource','operation','observed','minimum'}
        if type(message) is not dict or set(message)!=fields or message['schema']!=VERSION or message['request_id']!=self.request_id:raise WorkLeaseProtocolError('lease request binding differs')
        if type(message['sequence']) is not int or message['sequence']!=self.sequence+1 or message['sequence']>MAX_MESSAGES:raise WorkLeaseProtocolError('lease sequence is duplicate, out of order or excessive')
        key=message['resource'];operation=message['operation']
        if key not in RESOURCES or operation not in ('renew','legacy_open','legacy_close'):raise WorkLeaseProtocolError('unknown lease resource/operation')
        observed=_integer(message['observed'],'observed');minimum=_integer(message['minimum'],'minimum')
        if not self.lower[key]<=observed<=self.upper[key]:raise WorkLeaseProtocolError('lease observation is nonmonotone or unauthorized')
        if operation=='legacy_close' and self.legacy==key and observed>self.legacy_ceiling:raise WorkLeaseProtocolError('legacy subcall exceeds local authorization')
        self.sequence+=1;self.lower[key]=observed;self.exact=False
        granted=0;denied=False
        if operation=='legacy_close':
            if self.legacy!=key or minimum!=0:raise WorkLeaseProtocolError('legacy completion without active complete call')
            # A subcall completion is progress, never completion of its RPC.
            self.legacy=None;self.legacy_ceiling=None
        elif operation=='legacy_open':
            if minimum<1 or self.legacy is not None or key!='chart_operations':raise WorkLeaseProtocolError('invalid legacy open')
            required=observed+minimum
            denied=required>self.caps[key]
            if not denied:
                granted=max(0,required-self.upper[key])
                self.upper[key]+=granted
                self.legacy=key;self.legacy_ceiling=required
        else:
            if minimum<1 or self.legacy==key:raise WorkLeaseProtocolError('invalid renewal during legacy call')
            if observed!=self.upper[key] or minimum>self.quanta[key]:raise WorkLeaseProtocolError('renewal before credit exhaustion or oversized segment')
            granted=min(self.quanta[key],self.caps[key]-self.upper[key])
            if granted<minimum:granted=0;denied=True
            self.upper[key]+=granted
        elapsed=time.monotonic()-started;self.message_seconds+=elapsed
        self.events.append(dict(sequence=self.sequence,resource=key,operation=operation,confirmed=observed,
            granted=granted,authorized_upper=self.upper[key],parent_monotonic=time.monotonic(),parent_processing_seconds=elapsed))
        return dict(schema=VERSION,request_id=self.request_id,sequence=self.sequence,resource=key,
            authorized_upper=self.upper[key],granted=granted,denied=denied)
    def settle(self,observed):
        if type(observed) is not dict or set(observed)!=set(RESOURCES) or self.legacy is not None:raise WorkLeaseProtocolError('invalid final lease settlement')
        for key in RESOURCES:
            count=_integer(observed[key],key)
            if not self.lower[key]<=count<=self.upper[key]:raise WorkLeaseProtocolError('final counter exceeds authorization or prior confirmation')
        self.lower=dict(observed);self.upper=dict(observed);self.exact=True
    def confirm(self,observed):
        if type(observed) is not dict or set(observed)!=set(RESOURCES):raise WorkLeaseProtocolError('invalid work confirmation')
        for key in RESOURCES:
            value=_integer(observed[key],key)
            if not self.lower[key]<=value<=self.upper[key]:raise WorkLeaseProtocolError('invalid work confirmation range')
        self.lower=dict(observed)
    def record(self):
        return dict(schema=VERSION,request_id=self.request_id,exact=self.exact,sequence=self.sequence,
            policy='segmented' if self.segmented else 'conservative_full_call',
            resources={key:dict(confirmed_lower=self.lower[key],authorized_upper=self.upper[key],
                actual=None if not self.exact else self.lower[key],unknown_width=self.upper[key]-self.lower[key]) for key in RESOURCES},
            modes=sorted({'conservative_full_call' if not self.segmented else 'conservative_legacy_chart' if e['operation'].startswith('legacy') else 'segmented' for e in self.events}),
            message_count=len(self.events),parent_processing_seconds=self.message_seconds,events=list(self.events))

class WorkLeaseClient:
    def __init__(self,request_id,exchange,*,quanta=None,preauthorized=None):
        self.request_id=request_id;self.exchange=exchange;self.quanta=dict(DEFAULT_QUANTA if quanta is None else quanta)
        self.used={key:0 for key in RESOURCES};self.upper=dict(self.used);self.sequence=0;self.communication_seconds=0.;self.legacy=None;self.legacy_ceiling=None
        if preauthorized is not None:
            if type(preauthorized) is not dict or set(preauthorized)!=set(RESOURCES):raise WorkLeaseProtocolError('invalid parent preauthorization')
            self.upper={k:_integer(preauthorized[k],k) for k in RESOURCES}
            if any(self.upper[k]>GLOBAL_ENVELOPE[k] for k in RESOURCES):raise WorkLeaseProtocolError('preauthorization exceeds global cap')
    def _ask(self,key,operation,minimum):
        self.sequence+=1
        if self.sequence>MAX_MESSAGES:raise WorkLeaseProtocolError('lease message bound exceeded')
        message=dict(schema=VERSION,request_id=self.request_id,sequence=self.sequence,resource=key,
            operation=operation,observed=self.used[key],minimum=minimum)
        start=time.monotonic();answer=self.exchange(message);self.communication_seconds+=time.monotonic()-start
        names={'schema','request_id','sequence','resource','authorized_upper','granted','denied'}
        if type(answer) is not dict or set(answer)!=names or any(answer[k]!=message[k] for k in ('schema','request_id','sequence','resource')):raise WorkLeaseProtocolError('lease grant binding differs')
        upper=_integer(answer['authorized_upper'],'grant upper');grant=_integer(answer['granted'],'grant amount')
        if type(answer['denied']) is not bool:raise WorkLeaseProtocolError('invalid denial')
        if operation=='legacy_close':
            if upper!=self.upper[key] or upper<self.used[key] or grant!=0 or answer['denied']:raise WorkLeaseProtocolError('invalid legacy confirmation grant')
        elif upper!=self.upper[key]+grant or grant>(self.quanta[key] if operation=='renew' else minimum):raise WorkLeaseProtocolError('invalid grant capacity')
        if operation=='legacy_open' and not answer['denied'] and upper-self.used[key]<minimum:raise WorkLeaseProtocolError('legacy credit does not cover complete call')
        self.upper[key]=upper
        if answer['denied']:raise WorkLeaseExhausted(key+'_lease_exhausted')
    def consume(self,key,amount=1):
        if key not in RESOURCES:_integer(-1,'resource')
        _integer(amount,'amount')
        if self.legacy==key:raise WorkLeaseProtocolError('observed work inside uninstrumented legacy reservation')
        end=self.used[key]+amount
        if end<=self.upper[key]:
            self.used[key]=end;return
        while amount:
            available=self.upper[key]-self.used[key]
            if not available:self._ask(key,'renew',min(amount,self.quanta[key]));available=self.upper[key]-self.used[key]
            step=min(amount,available);self.used[key]+=step;amount-=step
    def open_legacy_chart(self,amount):
        if self.legacy is not None:raise WorkLeaseProtocolError('nested legacy call')
        self._ask('chart_operations','legacy_open',amount);self.legacy='chart_operations';self.legacy_ceiling=self.used['chart_operations']+amount
    def close_legacy_chart(self,observed):
        if self.legacy!='chart_operations':raise WorkLeaseProtocolError('legacy call not active')
        _integer(observed,'legacy actual')
        if self.used['chart_operations']+observed>self.legacy_ceiling:raise WorkLeaseProtocolError('legacy subcall exceeds local authorization')
        self.used['chart_operations']+=observed
        if self.used['chart_operations']>self.upper['chart_operations']:raise WorkLeaseProtocolError('legacy actual exceeds reserved upper')
        self._ask('chart_operations','legacy_close',0);self.legacy=None;self.legacy_ceiling=None

@contextmanager
def observe_work_leases(consumer):
    if _consumer.get() is not None:raise WorkLeaseProtocolError('work lease consumer already bound')
    token=_consumer.set(consumer)
    try:yield consumer
    finally:_consumer.reset(token)

def consume_chart_work(amount=1):
    consumer=_consumer.get()
    if consumer is not None:consumer.consume('chart_operations',amount)


def current_work_lease_consumer():
    return _consumer.get()
