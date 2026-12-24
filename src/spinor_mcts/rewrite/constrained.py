"""Replayable signed linear momentum identities; no implicit total relation."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib,json
from spinor_mcts.core.ir import SparseExpression,LaurentMonomial
from spinor_mcts.core.algebra import Bracket
from spinor_mcts.rewrite.identities import ActionRef,iter_core_actions,apply_action,RULE_SCHOUTEN

@dataclass(frozen=True)
class RelationAction:
    constraints_digest: str
    relation: int
    term_id: bytes
    left: int
    middle: int
    right: int
    @property
    def record(self):return ['momentum.signed-pair-v1',self.constraints_digest,self.relation,self.term_id.hex(),self.left,self.middle,self.right]
    @property
    def fingerprint(self):return hashlib.sha256(json.dumps(self.record,separators=(',',':')).encode()).digest()


def bracket(kind,i,j):
    if i==j:return 0,None
    return (1 if i<j else -1),Bracket(kind,min(i,j),max(i,j))


def validate(state,constraints):
    if state.context.total_momentum_zero or not state.context.massless or state.context.n_particles!=len(constraints.labels):
        raise ValueError('constrained search requires explicit relations and no implicit total conservation')


def actions(state,constraints):
    validate(state,constraints)
    yield from iter_core_actions(state,rules=(RULE_SCHOUTEN,))
    for term in state.terms:
        angles=[a for a,p in term.powers if isinstance(a,Bracket) and a.kind=='a' and p>0]
        squares=[a for a,p in term.powers if isinstance(a,Bracket) and a.kind=='s' and p>0]
        for a in angles:
            for b in squares:
                for middle in sorted({a.i,a.j}&{b.i,b.j}):
                    left=a.j if a.i==middle else a.i;right=b.j if b.i==middle else b.i
                    for index,row in enumerate(constraints.relations):
                        if row[middle-1]:yield RelationAction(constraints.digest,index,term.term_id,left,middle,right)


def apply(state,action,constraints):
    validate(state,constraints)
    if type(action) is ActionRef:
        if action.rule_id!=RULE_SCHOUTEN:raise ValueError('implicit momentum rule refused')
        return apply_action(state,action)
    if type(action) is not RelationAction or action.constraints_digest!=constraints.digest:raise ValueError('constraint action binding differs')
    if not 0<=action.relation<len(constraints.relations):raise ValueError('unknown relation')
    if any(type(i) is not int or not 1<=i<=len(constraints.labels) for i in (action.left,action.middle,action.right)):raise ValueError('invalid particle')
    row=constraints.relations[action.relation];cm=row[action.middle-1]
    if not cm:raise ValueError('pivot absent from relation')
    source=next((t for t in state.terms if t.term_id==action.term_id),None)
    if source is None:raise ValueError('stale term')
    sa,a=bracket('a',action.left,action.middle);sb,b=bracket('s',action.middle,action.right)
    if not sa or not sb or source.exponent(a)<=0 or source.exponent(b)<=0:raise ValueError('missing pair anchors')
    rest=source.with_power_delta(a,-1).with_power_delta(b,-1);new=[]
    for j,c in enumerate(row,1):
        if j==action.middle or not c:continue
        s1,a1=bracket('a',action.left,j);s2,b1=bracket('s',j,action.right)
        if not s1 or not s2:continue
        coefficient=-c/cm*sa*sb*s1*s2
        new.append(rest.multiply(LaurentMonomial.from_mapping(coefficient,{a1:1,b1:1})))
    return SparseExpression(tuple(t for t in state.terms if t.term_id!=action.term_id)+tuple(new),context=state.context)
