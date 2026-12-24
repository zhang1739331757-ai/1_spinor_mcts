"""Internal exact rank query for a single-term constrained rewrite.

Every replacement still uses the existing checked algebra. Only its selected
term is materialized while scoring; coefficients are merged against the entire
current canonical polynomial. The selected winner is subsequently applied to
the full source and replayed by the unchanged closure verifier.
"""
from fractions import Fraction
from ..core.ir import SparseExpression,require_exact_sparse_expression
from .constrained import apply,validate,RelationAction
from .identities import ActionRef,RULE_SCHOUTEN
from .rank import complexity_rank

VERSION='exact-single-term-rank-delta-v1'

def contribution(powers,coefficient):
    if not coefficient:return (0,0,0,0)
    return (1,sum(max(p,0) for _,p in powers),sum(max(-p,0) for _,p in powers),
            coefficient.numerator.bit_length()+coefficient.denominator.bit_length())

class DeltaRank:
    """One immutable native scan, never a shared or cross-root state cache."""
    def __init__(self,source,constraints):
        require_exact_sparse_expression(source);validate(source,constraints)
        self.source=source;self.constraints=constraints
        self.coefficients={term.powers:term.coefficient for term in source.terms}
        self.complexity=source.complexity

    def rank(self,action):
        local=(type(action) is RelationAction or type(action) is ActionRef
               and action.rule_id==RULE_SCHOUTEN and action.scope=='term')
        if not local:return complexity_rank(apply(self.source,action,self.constraints))
        term=self.source.term_by_id(action.term_id)
        if term is None:raise ValueError('stale term')
        singleton=SparseExpression((term,),context=self.source.context)
        replacement=apply(singleton,action,self.constraints)
        changes={term.powers:-term.coefficient}
        for child in replacement.terms:
            changes[child.powers]=changes.get(child.powers,Fraction(0))+child.coefficient
        totals=list(self.complexity)
        for powers,delta in changes.items():
            before=self.coefficients.get(powers,Fraction(0));after=before+delta
            old=contribution(powers,before);new=contribution(powers,after)
            for i in range(4):totals[i]+=new[i]-old[i]
        terms,positive,negative,bits=totals
        return terms,positive+negative,negative,positive,bits
