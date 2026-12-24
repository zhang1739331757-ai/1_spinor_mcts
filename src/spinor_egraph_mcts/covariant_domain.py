"""Exact points in the GL2 x GL2 orbit of Native's covariant-v3 chart.

This codec checks chart membership and invertible coordinate reconstruction.
It never proves an expression identity or issues a physical/Native capability.
Source certification must independently prove the required covariance and
retain all guards. Both raw and chart-image guards need checking downstream.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
import json
import re

from .context import digest

SCHEMA='spinor-egraph-exact-covariant-chart-orbit-point-v2'
NUMERIC_CODEC='canonical-bounded-rational-v1'
_TOKEN=object()
MAX_BITS=32768
MAX_DIGITS=10000
_INTEGER=r'(?:0|[1-9][0-9]*|-[1-9][0-9]*)'
_RATIONAL=re.compile(_INTEGER+r'(?:/[1-9][0-9]*)?\Z')


def _bounded(value,check):
    check()
    if max(abs(value.numerator).bit_length(),value.denominator.bit_length())>MAX_BITS:
        raise OverflowError('complete covariant chart rational arithmetic capacity')
    return value


def _fraction(numerator,denominator=1):return Q(numerator,denominator)


def _integer(text,check):
    negative=text.startswith('-');digits=text[1:] if negative else text
    if len(digits)>MAX_DIGITS:raise OverflowError('covariant input decimal digit capacity')
    value=0
    for offset in range(0,len(digits),1000):
        check();chunk=digits[offset:offset+1000]
        value=value*(10**len(chunk))+int(chunk)
        if value.bit_length()>MAX_BITS:raise OverflowError('covariant input integer bit capacity')
    return -value if negative else value


def _integer_text(value,check):
    if abs(value).bit_length()>MAX_BITS:raise OverflowError('covariant output integer bit capacity')
    if not value:return '0'
    negative=value<0;value=abs(value);parts=[];base=10**1000
    while value:
        check();value,chunk=divmod(value,base);parts.append(chunk)
    text=str(parts.pop())+''.join(str(part).zfill(1000) for part in reversed(parts))
    if len(text)>MAX_DIGITS:raise OverflowError('covariant output decimal digit capacity')
    return ('-' if negative else '')+text


def rational_text(value,*,check=lambda:None):
    """Canonical bounded output without changing Python's integer-string cap."""
    if type(value) is int:
        if abs(value).bit_length()>MAX_BITS:raise OverflowError('covariant integer bit capacity')
        value=Q(value)
    if type(value) is not Q:raise ValueError('exact rational output required')
    value=_bounded(value,check);text=_integer_text(value.numerator,check)
    return text if value.denominator==1 else text+'/'+_integer_text(value.denominator,check)


def _q(value,check):
    check()
    if type(value) is Q:return _bounded(value,check)
    if type(value) is int:
        if abs(value).bit_length()>MAX_BITS:raise OverflowError('covariant input integer bit capacity')
        return _bounded(_fraction(value),check)
    if (type(value) is not str or len(value)>2*MAX_DIGITS+2
            or _RATIONAL.fullmatch(value) is None):
        raise ValueError('canonical integer or numerator/denominator string required')
    parts=value.split('/');numerator=_integer(parts[0],check)
    denominator=_integer(parts[1],check) if len(parts)==2 else 1
    result=_bounded(_fraction(numerator,denominator),check)
    if rational_text(result,check=check)!=value:raise ValueError('reduced canonical rational string required')
    return result


def _add(a,b,check):return _bounded(a+b,check)
def _mul(a,b,check):return _bounded(a*b,check)


def _det(m,check):
    return _add(_mul(m[0][0],m[1][1],check),-_mul(m[0][1],m[1][0],check),check)


def _inverse(m,check):
    d=_det(m,check)
    if not d:raise ZeroDivisionError('singular exact covariant transform')
    return tuple(tuple(_bounded(x/d,check) for x in row)
        for row in ((m[1][1],-m[0][1]),(-m[1][0],m[0][0])))


def _apply(m,v,check):
    return tuple(_add(_mul(row[0],v[0],check),_mul(row[1],v[1],check),check) for row in m)


def _matrix(a,b,check):
    return tuple(tuple(_add(_mul(a[i][0],b[0][j],check),
        _mul(a[i][1],b[1][j],check),check) for j in range(2)) for i in range(2))


def _columns(a,b):return ((a[0],b[0]),(a[1],b[1]))


@dataclass(frozen=True)
class CovariantChart:
    body:str
    source_labels:tuple
    source_row:tuple
    row_scale:Q
    token:object

    def record(self):return json.loads(self.body)


def parse(chart,labels,rows,*,check=lambda:None):
    """Reconstruct the installed chart, including every covariance/gauge field.

    An explicitly reordered chart is allowed only after an exact nonzero row
    scale binds its single momentum equation to the complete source equation.
    """
    check()
    if (type(chart) is not dict or chart.get('schema')!='physical-covariant-projective-chart-v3'
            or type(labels) is not list or not 4<=len(labels)<=64
            or any(type(x) is not str or not x for x in labels) or len(set(labels))!=len(labels)
            or type(rows) is not list or len(rows)!=1 or type(rows[0]) is not list
            or len(rows[0])!=len(labels)):
        raise ValueError('complete single-row covariant source chart required')
    order=chart.get('labels');own=chart.get('relations')
    if (type(order) is not list or len(order)!=len(labels) or any(type(x) is not str for x in order) or set(order)!=set(labels)
            or type(own) is not list or len(own)!=1 or type(own[0]) is not list
            or len(own[0])!=len(order) or any(type(q) is not int or q not in (-1,1) for q in own[0])):
        raise ValueError('complete ordered signed covariant chart equation required')
    source=tuple(_q(q,check) for q in rows[0])
    if any(not q for q in source):raise ValueError('covariant source equation has an absent leg')
    coefficients=dict(zip(order,own[0]));scales={Q(coefficients[p])/q for p,q in zip(labels,source)}
    if len(scales)!=1:raise ValueError('covariant chart momentum equation differs from source')
    from spinor_mcts.replay.physical_domain import SpinorChart
    expected=SpinorChart(order,own,gauge=True).record
    check()
    if chart!=expected:raise ValueError('covariant chart gauge,proof,parameters or coverage changed')
    body=json.dumps(chart,sort_keys=True,separators=(',',':'),allow_nan=False)
    if len(body.encode())>65536:raise OverflowError('complete covariant chart record capacity')
    return CovariantChart(body,tuple(labels),source,next(iter(scales)),_TOKEN)


def _require(chart):
    if type(chart) is not CovariantChart or chart.token is not _TOKEN:
        raise ValueError('independently reconstructed covariant chart required')


def _point(chart,spinors,check):
    _require(chart)
    if type(spinors) is not dict or set(spinors)!={'a','s'}:
        raise ValueError('complete raw undotted/dotted spinors required')
    result={}
    for kind in ('a','s'):
        values=spinors[kind]
        if type(values) is not dict or set(values)!=set(chart.source_labels):
            raise ValueError('covariant point loses or adds a source leg')
        result[kind]={}
        for label in chart.source_labels:
            value=values[label]
            if type(value) not in (tuple,list) or len(value)!=2:
                raise ValueError('two exact spinor components required')
            result[kind][label]=tuple(_q(x,check) for x in value)
    for a in (0,1):
        for b in (0,1):
            value=Q(0)
            for label,q in zip(chart.source_labels,chart.source_row):
                value=_add(value,_mul(q,_mul(result['a'][label][a],result['s'][label][b],check),check),check)
            if value:raise ValueError('covariant point violates an original momentum equation')
    return result


def from_parameters(chart,parameters,*,check=lambda:None):
    """Rebuild the literal chart image, with all pivot tildes solved exactly."""
    _require(chart);record=chart.record();labels=record['labels'];row=dict(zip(labels,map(Q,record['relations'][0])))
    if type(parameters) is not dict or set(parameters)!=set(record['parameters']):
        raise ValueError('complete covariant chart parameter point required')
    values={k:_q(v,check) for k,v in parameters.items()};n=len(labels)
    z={p:Q((0,1,-1)[i]) if i<3 else values['z'+str(i)] for i,p in enumerate(labels)}
    scales={p:values['scale'+str(i)] for i,p in enumerate(labels)}
    if any(not x for x in scales.values()):raise ZeroDivisionError('covariant chart scale is zero')
    t={}
    for i,p in enumerate(labels[:-2]):
        t[p]=(Q(1),Q(0)) if i==0 else (Q(0),Q(1)) if i==1 else tuple(values[f't{i}_{b}'] for b in (0,1))
    p,q=labels[-2:];delta=_add(z[q],-z[p],check)
    if not delta:raise ZeroDivisionError('covariant chart pivot is zero')
    t[p]=[];t[q]=[]
    for b in (0,1):
        s=Q(0);v=Q(0)
        for leg in labels[:-2]:
            term=_mul(row[leg],t[leg][b],check);s=_add(s,term,check);v=_add(v,_mul(z[leg],term,check),check)
        t[p].append(_bounded((v-_mul(z[q],s,check))/_mul(delta,row[p],check),check))
        t[q].append(_bounded((-s-_mul(row[p],t[p][b],check))/row[q],check))
    result=dict(a={p:(scales[p],_mul(scales[p],z[p],check)) for p in labels},
        s={p:tuple(_bounded(v/scales[p],check) for v in t[p]) for p in labels})
    return _point(chart,result,check)


def record_spinors(sp,*,check=lambda:None):
    return {kind:{p:[rational_text(x,check=check) for x in v] for p,v in values.items()} for kind,values in sp.items()}


def orbit_point(chart,spinors,*,check=lambda:None):
    """Give explicit inverse GL2 maps to the chart; singular patches return None.

    Raw lambda first components may vanish. Three independent projective
    anchors determine the fractional-linear map without dividing by them.
    This constructs orbit membership rather than extending a sampled identity.
    """
    sp=_point(chart,spinors,check);record=chart.record();labels=record['labels'];a,b,c=labels[:3]
    basis=_columns(sp['a'][a],sp['a'][b])
    if not _det(basis,check):return None
    inverse_basis=_inverse(basis,check);u,v=_apply(inverse_basis,sp['a'][c],check)
    if not u or not v:return None
    undotted=_matrix(((-2*v,u),(Q(0),u)),inverse_basis,check)
    lam={p:_apply(undotted,sp['a'][p],check) for p in labels}
    if any(not pair[0] for pair in lam.values()):return None
    p,q=labels[-2:]
    if not _det(_columns(lam[p],lam[q]),check):return None
    first=tuple(_mul(lam[a][0],x,check) for x in sp['s'][a])
    second=tuple(_mul(lam[b][0],x,check) for x in sp['s'][b])
    square_basis=_columns(first,second)
    if not _det(square_basis,check):return None
    dotted=_inverse(square_basis,check);tilde={p:_apply(dotted,sp['s'][p],check) for p in labels}
    variables={}
    for i,p in enumerate(labels):
        variables['z'+str(i)]=_bounded(lam[p][1]/lam[p][0],check)
        variables['scale'+str(i)]=lam[p][0]
        if i<len(labels)-2:
            for b in (0,1):variables[f't{i}_{b}']=_mul(lam[p][0],tilde[p][b],check)
    parameters={name:rational_text(variables[name],check=check) for name in record['parameters']}
    rebuilt=from_parameters(chart,parameters,check=check)
    if rebuilt!=dict(a=lam,s=tilde):raise ValueError('covariant chart image reconstruction differs')
    back_a=_inverse(undotted,check);back_s=_inverse(dotted,check)
    for p in labels:
        if _apply(back_a,rebuilt['a'][p],check)!=sp['a'][p] or _apply(back_s,rebuilt['s'][p],check)!=sp['s'][p]:
            raise ValueError('covariant chart inverse reconstruction differs')
    text=lambda value:rational_text(value,check=check)
    return dict(schema=SCHEMA,numeric_codec=NUMERIC_CODEC,chart_sha256=digest(record),source_labels=list(chart.source_labels),
        source_row=[text(q) for q in chart.source_row],chart_row_equals_source_row_times=text(chart.row_scale),
        input_spinors_sha256=digest(record_spinors(sp,check=check)),
        undotted_transform=[[text(q) for q in r] for r in undotted],
        dotted_transform=[[text(q) for q in r] for r in dotted],
        inverse_undotted_transform=[[text(q) for q in r] for r in back_a],
        inverse_dotted_transform=[[text(q) for q in r] for r in back_s],
        transform_determinants=[text(_det(undotted,check)),text(_det(dotted,check))],
        parameters=parameters,normalized_spinors=record_spinors(rebuilt,check=check),
        exact_component_roundtrips=4*len(labels),original_momentum_equations_checked=4,
        raw_first_components_required_nonzero=False,identity_verified_by_this_point=False,
        physical_certified=False,Native_statistics_admitted=False,policy_imitation_admitted=False)


def verify_orbit_point(chart,spinors,witness,*,check=lambda:None):
    rebuilt=orbit_point(chart,spinors,check=check)
    if rebuilt is None or witness!=rebuilt:raise ValueError('covariant orbit witness differs from exact reconstruction')
    return rebuilt


def normalized_spinors(witness,*,check=lambda:None):
    """Read only an internally rebuilt witness; this is not an admission API."""
    return {k:{p:tuple(_q(x,check) for x in pair) for p,pair in v.items()}
        for k,v in witness['normalized_spinors'].items()}
