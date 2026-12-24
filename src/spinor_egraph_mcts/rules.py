"""Finite, division-free Schouten rewrites with independently replayable actions."""
from dataclasses import dataclass
from .context import digest
from .expressions import at, bracket, multiply, add, rational, occurrences, replace,power


RULE_PROFILE='division-free-shared-ring-v5'


def capabilities():
    return dict(rule_profile=RULE_PROFILE,full_algebra_action_domain=False,
        match_domain='unique syntactic expressions; deterministic proof occurrence; local egraph unions share equalities',
        implemented=['linear-factor Schouten in both chiralities','primitive signed rational sandwich expansion',
                     'complete-generator sandwich subset contraction','positive bracket-power factor matching',
                     'distribution at every sum factor','maximal exact common-monomial groups with observed rational content'],
        pending=[
                 'physical symmetry quotient',
                 'general momentum-reduced source symmetry proofs and nonliteral source-root transport'],
        optional_profiles={
            'prefix-ring-ideal-witness-v1':'bounded exact coefficient witnesses using only replayed prefix equations; independent exponent-vector residual check',
            'momentum-ideal-source-v1':'bounded multigraded exact momentum polynomial witnesses, independently replayed using exponent-vector arithmetic',
            'symmetry-orbit-v2':'explicit sign-congruence equality closure; independently replayed signed bases and complete source-root-stabilizer Native orbits',
            'relational-v1':'general typed nested/repeated-variable egglog query joins; complete finite declared query domain',
            'guarded-relational-ring-v1':'explicitly restricted nonzero problem forks; independent Schouten/momentum ratio certificates; existing-model transfer projection',
            'signed-symmetry-rewrite-v1':'full-carrier checked finite signed groups and audited rewrite action orbits; Native statistics sharing not admitted'})


@dataclass(frozen=True)
class Action:
    context_sha256: str
    source_sha256: str
    path: tuple[int, ...]
    rule: str
    positions: tuple[int, ...]
    direction: int
    relation_id: str | None = None
    endpoints: tuple[str, str] | None = None
    pivot: str | None = None
    contraction: tuple[tuple[int, int, int], ...] | None = None
    factor_bindings: tuple[tuple[int,tuple[int,...]], ...] | None = None
    factor_coefficient: str | None = None

    @property
    def sha256(self):
        from .action_digest import primitive_record
        return digest(primitive_record(self))


def positive_atom(factor):
    if factor[0]=='bracket':return factor
    if factor[0]=='power' and factor[1][0]=='bracket' and factor[2]>0:return factor[1]
    return None


def residual(factor):
    if factor[0]=='power' and factor[2]>1:return power(factor[1],factor[2]-1)
    return rational(1)

def local_schouten(product, positions, direction):
    if product[0] != 'multiply' or direction not in (0, 1):
        raise ValueError('Schouten requires a product and declared direction')
    parts = list(product[1:]); i, j = positions
    if not 0 <= i < j < len(parts):
        raise ValueError('invalid product positions')
    left, right = positive_atom(parts[i]),positive_atom(parts[j])
    if left is None or right is None or left[1] != right[1]:
        raise ValueError('same-chirality bracket factors required')
    kind = left[1]; a, b = left[2:]; c, d = right[2:]
    if direction:
        c, d = d, c
    first = multiply(bracket(kind, a, c), bracket(kind, b, d))
    second = multiply(rational(-1), bracket(kind, a, d), bracket(kind, b, c))
    result = add(first, second)
    if direction:
        result = multiply(rational(-1), result)
    rest = [part for n, part in enumerate(parts) if n not in positions]
    rest.extend(residual(parts[n]) for n in positions)
    return multiply(*rest, result)


def enumerate_schouten(expr, context, *, maximum_occurrences=100000, maximum_actions=65536):
    source = digest(expr); actions = []
    for path, node in occurrences(expr, maximum_occurrences,unique=True):
        if node[0] != 'multiply':
            continue
        factors = node[1:]
        for i, left in enumerate(factors):
            left=positive_atom(left)
            if left is None:
                continue
            for j in range(i+1, len(factors)):
                right = positive_atom(factors[j])
                if right is None or right[1] != left[1]:
                    continue
                # Repeated labels give trivial identities, not new representations.
                if len(set(left[2:]+right[2:])) != 4:
                    continue
                for direction in (0, 1):
                    actions.append(Action(context.sha256, source, path, 'schouten-product-v1', (i, j), direction))
                    if len(actions) > maximum_actions:
                        raise OverflowError('complete Schouten domain exceeds capacity')
    return tuple(actions)


def apply(expr, context, action):
    if action.context_sha256 != context.sha256 or action.source_sha256 != digest(expr):
        raise ValueError('action source or context binding mismatch')
    local = at(expr, action.path)
    if action.rule == 'schouten-product-v1':
        endpoint = local_schouten(local, action.positions, action.direction)
    elif action.rule == 'momentum-expand-v1':
        endpoint = local_momentum(local, context, action)
    elif action.rule == 'momentum-contract-v1':
        endpoint = local_contract(local, context, action)
    elif action.rule in ('ring-distribute-v1','ring-factor-v1'):
        endpoint = local_ring(local,action)
    elif action.rule in ('schouten-ratio-v1','momentum-ratio-v1'):
        from .conditional_rules import ratio_replacement
        endpoint=ratio_replacement(local,context,action)
    else:
        raise ValueError('unregistered rule')
    return replace(expr, action.path, endpoint)


def local_momentum(product, context, action):
    if product[0] != 'multiply' or len(action.positions) != 2 or action.direction != 0:
        raise ValueError('momentum expansion needs a product binding')
    i, j = action.positions; parts = product[1:]
    if not 0 <= i < len(parts) or not 0 <= j < len(parts) or i == j:
        raise ValueError('momentum factor positions')
    a, b = action.endpoints; k = action.pivot
    if a not in context.labels or b not in context.labels or k not in context.labels:
        raise ValueError('momentum endpoint not declared')
    expected_a = bracket('a', a, k); expected_s = bracket('s', k, b)
    def unsigned(e):
        if e[0] == 'multiply':
            coefficients = [f for f in e[1:] if f[0] == 'q']
            rest = [f for f in e[1:] if f[0] != 'q']
            if coefficients == [rational(-1)] and len(rest) == 1:
                return rest[0], -1
        return e, 1
    ea, sa = unsigned(expected_a); es, ss = unsigned(expected_s)
    if positive_atom(parts[i]) != ea or positive_atom(parts[j]) != es:
        raise ValueError('momentum sandwich orientation differs')
    rows = [row for row in context.relations if row.id == action.relation_id]
    if len(rows) != 1:
        raise ValueError('unknown primitive momentum generator')
    row = rows[0]; coefficients = dict(row.members)
    if k not in coefficients:
        raise ValueError('pivot absent from complete relation')
    replacements = [multiply(rational(-sa*ss*coefficient/coefficients[k]),
                    bracket('a', a, label), bracket('s', label, b))
                    for label, coefficient in row.members if label != k]
    rest = [part for index, part in enumerate(parts) if index not in (i, j)]
    rest.extend(residual(parts[index]) for index in (i,j))
    return multiply(*rest, add(*replacements))


def enumerate_actions(expr, context, *, maximum_occurrences=100000, maximum_actions=65536):
    actions = list(enumerate_schouten(expr, context,
        maximum_occurrences=maximum_occurrences, maximum_actions=maximum_actions))
    source = digest(expr)
    for path, node in occurrences(expr, maximum_occurrences,unique=True):
        for action in ring_actions(node,context,path,source):
            actions.append(action)
            if len(actions)>maximum_actions:raise OverflowError('complete declared ring domain exceeds capacity')
        if node[0]=='add':
            for action in contraction_actions(node,context,path,source):
                actions.append(action)
                if len(actions)>maximum_actions:raise OverflowError('complete declared action domain exceeds capacity')
        if node[0] != 'multiply':
            continue
        parts = node[1:]
        for i, angle in enumerate(parts):
            angle=positive_atom(angle)
            if angle is None or angle[0:2] != ('bracket', 'a'):
                continue
            for j, square in enumerate(parts):
                square=positive_atom(square)
                if square is None or square[0:2] != ('bracket', 's'):
                    continue
                for pivot in sorted(set(angle[2:]).intersection(square[2:])):
                    a = next(p for p in angle[2:] if p != pivot)
                    b = next(p for p in square[2:] if p != pivot)
                    for row in context.relations:
                        if pivot in dict(row.members):
                            actions.append(Action(context.sha256, source, path, 'momentum-expand-v1',
                                (i, j), 0, row.id, (a, b), pivot))
                            if len(actions) > maximum_actions:
                                raise OverflowError('complete declared action domain exceeds capacity')
    if any(name.startswith('conditional-nz:') for name in context.original_guards):
        from .conditional_rules import enumerate_ratios
        actions.extend(enumerate_ratios(expr,context,maximum_occurrences=maximum_occurrences,
                                       maximum_actions=maximum_actions))
        if len(actions)>maximum_actions:raise OverflowError('complete declared conditional domain exceeds capacity')
    return tuple(actions)


def local_ring(expression,action):
    if (type(action.direction) is not int or action.direction!=0 or any(x is not None for x in
            (action.relation_id,action.endpoints,action.pivot,action.contraction))):
        raise ValueError('ring action has unrelated bindings')
    if action.rule=='ring-distribute-v1':
        if expression[0]!='multiply' or len(action.positions)!=1 or action.factor_bindings is not None or action.factor_coefficient is not None:
            raise ValueError('distribution needs one sum factor')
        i=action.positions[0];parts=expression[1:]
        if type(i) is not int or not 0<=i<len(parts) or parts[i][0]!='add':raise ValueError('distribution factor binding')
        rest=[f for n,f in enumerate(parts) if n!=i]
        return add(*(multiply(*rest,term) for term in parts[i][1:]))
    if action.rule!='ring-factor-v1' or expression[0]!='add' or not action.factor_bindings:
        raise ValueError('registered common-factor action required')
    bindings=action.factor_bindings;selected=tuple(t for t,_ in bindings)
    if len(selected)<2 or selected!=tuple(sorted(set(selected))) or selected!=action.positions:
        raise ValueError('factor group term binding')
    from collections import Counter
    from fractions import Fraction
    from .context import exact
    coefficient=exact(action.factor_coefficient)
    if not coefficient:raise ValueError('nonzero rational factor content required')
    common=None;residuals=[];coefficients=[];intersection=None
    for ti,indices in bindings:
        if type(ti) is not int or not 0<=ti<len(expression)-1:raise ValueError('factor term index')
        term=expression[ti+1];parts=term[1:] if term[0]=='multiply' else (term,)
        if type(indices) is not tuple or not indices or indices!=tuple(sorted(set(indices))) or any(type(fi) is not int or not 0<=fi<len(parts) for fi in indices):
            raise ValueError('factor occurrence indices')
        factors=[parts[fi] for fi in indices];counts=Counter(f for f in parts if f[0]!='q')
        intersection=counts if intersection is None else intersection&counts
        if any(f[0]=='q' for f in factors) or common is not None and common!=tuple(factors):raise ValueError('exact common monomial required')
        common=tuple(factors);q=Fraction(1)
        for f in parts:
            if f[0]=='q':q*=Fraction(f[1],f[2])
        coefficients.append(q)
        residuals.append(multiply(rational(1/coefficient),*(x for i,x in enumerate(parts) if i not in indices)))
    if Counter(common)!=intersection:raise ValueError('complete common monomial required')
    if coefficient!=1 and coefficient not in coefficients:raise ValueError('factor content not observed in the selected terms')
    expected=[]
    for ti,term in enumerate(expression[1:]):
        parts=term[1:] if term[0]=='multiply' else (term,)
        counts=Counter(common);indices=[]
        for fi,f in enumerate(parts):
            if counts[f]>0:indices.append(fi);counts[f]-=1
        if not any(counts.values()):expected.append((ti,tuple(indices)))
    if tuple(expected)!=bindings:raise ValueError('complete maximal common-factor group required')
    return add(*(term for i,term in enumerate(expression[1:]) if i not in selected),multiply(rational(coefficient),*common,add(*residuals)))


def ring_actions(expression,context,path,source):
    if expression[0]=='multiply':
        for i,part in enumerate(expression[1:]):
            if part[0]=='add':
                action=Action(context.sha256,source,path,'ring-distribute-v1',(i,),0)
                # Canonical Mul has at least two nonzero factors here. Expanding
                # a canonical, multi-term Add changes its structure. Do not
                # materialize every potential expansion during enumeration.
                yield action
    if expression[0]=='add':
        from collections import Counter
        from fractions import Fraction
        groups={};parsed_terms=[]
        for ti,term in enumerate(expression[1:]):
            parts=term[1:] if term[0]=='multiply' else (term,)
            counts=Counter(f for f in parts if f[0]!='q');q=Fraction(1)
            for f in parts:
                if f[0]=='q':q*=Fraction(f[1],f[2])
            parsed_terms.append((parts,counts,q))
            for fi,factor in enumerate(parts):
                if factor[0]!='q' and factor not in parts[:fi]:groups.setdefault(factor,[]).append(ti)
        emitted=set();visited_groups=set()
        for terms in groups.values():
            if len(terms)<2:continue
            group=tuple(terms)
            if group in visited_groups:continue
            visited_groups.add(group)
            common=None;contents={Fraction(1)};parsed=[]
            for ti in terms:
                parts,counts,q=parsed_terms[ti]
                common=counts if common is None else common&counts
                contents.add(q);parsed.append((ti,parts))
            bindings=[]
            for ti,parts in parsed:
                remaining=common.copy();indices=[]
                for fi,f in enumerate(parts):
                    if remaining[f]>0:indices.append(fi);remaining[f]-=1
                bindings.append((ti,tuple(indices)))
            for q in sorted(contents):
                binding=tuple(bindings);key=(binding,q)
                if key in emitted:continue
                emitted.add(key)
                action=Action(context.sha256,source,path,'ring-factor-v1',tuple(terms),0,
                              factor_bindings=binding,factor_coefficient=str(q))
                # At least two canonical distinct terms share a non-scalar
                # monomial. Factoring changes syntax; verification and actual
                # construction remain mandatory when the action is selected.
                yield action


def sandwich_parts(term,angle_index,square_index):
    from fractions import Fraction
    parts=term[1:] if term[0]=='multiply' else (term,)
    if not 0<=angle_index<len(parts) or not 0<=square_index<len(parts) or angle_index==square_index:
        raise ValueError('sandwich factor positions')
    angle,square=positive_atom(parts[angle_index]),positive_atom(parts[square_index])
    if angle is None or square is None or angle[0:2]!=('bracket','a') or square[0:2]!=('bracket','s'):
        raise ValueError('sandwich chiralities')
    coefficient=Fraction(1);rest=[]
    for i,factor in enumerate(parts):
        if i in (angle_index,square_index):continue
        if factor[0]=='q':coefficient*=Fraction(factor[1],factor[2])
        else:rest.append(factor)
    rest.extend(residual(parts[index]) for index in (angle_index,square_index))
    return angle,square,coefficient,multiply(*rest)


def contract_piece(term,angle_index,square_index,endpoints):
    angle,square,coefficient,rest=sandwich_parts(term,angle_index,square_index)
    a,b=endpoints
    candidates=set(angle[2:]).intersection(square[2:])
    pivots=[k for k in candidates if set((a,k))==set(angle[2:]) and set((k,b))==set(square[2:])]
    if len(pivots)!=1:raise ValueError('ambiguous sandwich contraction')
    k=pivots[0]
    sign=(1 if (a,k)==angle[2:] else -1)*(1 if (k,b)==square[2:] else -1)
    return k,coefficient*sign,rest


def local_contract(expression,context,action):
    from .expressions import ZERO
    if expression[0]!='add' or not action.contraction or action.direction!=0:
        raise ValueError('contraction requires a sum and explicit term bindings')
    rows=[r for r in context.relations if r.id==action.relation_id]
    if len(rows)!=1:raise ValueError('primitive generator missing')
    row=dict(rows[0].members);a,b=action.endpoints;k=action.pivot
    if a not in context.labels or b not in context.labels or (k is not None and k not in row):
        raise ValueError('contraction labels not declared')
    expected={i for i in row if i not in (a,b,k)}
    values={};selected=set();common=None
    for term,ai,si in action.contraction:
        if term in selected or not 0<=term<len(expression)-1:raise ValueError('contraction term binding')
        selected.add(term)
        pivot,coefficient,rest=contract_piece(expression[1+term],ai,si,(a,b))
        if pivot in values:raise ValueError('duplicate contraction pivot')
        values[pivot]=coefficient
        if common is None:common=rest
        elif common!=rest:raise ValueError('contraction common factors differ')
    if set(values)!=expected or not expected:raise ValueError('full generator member coverage required')
    first=next(iter(values));scale=values[first]/row[first]
    if not scale or any(values[i]!=scale*row[i] for i in values):raise ValueError('generator coefficients differ')
    replacement=ZERO if k is None else multiply(rational(-scale*row[k]),common,
                                                bracket('a',a,k),bracket('s',k,b))
    return add(*(term for i,term in enumerate(expression[1:]) if i not in selected),replacement)


def contraction_actions(expression,context,path,source_digest):
    from itertools import product
    groups={}
    for term_index,term in enumerate(expression[1:]):
        factors=term[1:] if term[0]=='multiply' else (term,)
        for ai,angle in enumerate(factors):
            angle=positive_atom(angle)
            if angle is None or angle[0:2]!=('bracket','a'):continue
            for si,square in enumerate(factors):
                square=positive_atom(square)
                if square is None or square[0:2]!=('bracket','s'):continue
                for pivot in set(angle[2:]).intersection(square[2:]):
                    a=next(i for i in angle[2:] if i!=pivot);b=next(i for i in square[2:] if i!=pivot)
                    _,coefficient,rest=contract_piece(term,ai,si,(a,b))
                    group=groups.setdefault((a,b,rest),{})
                    group.setdefault(pivot,[]).append((coefficient,(term_index,ai,si)))
    for (a,b,rest),group in groups.items():
        for row in context.relations:
            coefficients=dict(row.members)
            for target in [None,*coefficients]:
                expected=[i for i in coefficients if i not in (a,b,target)]
                if not expected or any(i not in group for i in expected):continue
                attempts=0
                for selected in product(*(group[i] for i in expected)):
                    attempts+=1
                    if attempts>65536:raise OverflowError('complete contraction join exceeds capacity')
                    scale=selected[0][0]/coefficients[expected[0]]
                    if not scale or any(pair[0]!=scale*coefficients[i] for i,pair in zip(expected,selected)):continue
                    bindings=tuple(pair[1] for pair in selected)
                    if len({x[0] for x in bindings})!=len(bindings):continue
                    action=Action(context.sha256,source_digest,path,'momentum-contract-v1',
                        tuple(x[0] for x in bindings),0,row.id,(a,b),target,bindings)
                    if local_contract(expression,context,action)!=expression:yield action


def replay(source, context, actions):
    actions=tuple(actions)
    if any(not isinstance(a,Action) for a in actions):
        from .proof import checked_step_equalities
        current=source;equations=[]
        for action in actions:
            current,premises=checked_step_equalities(current,context,action,equations);equations.extend(premises)
        return current
    current = source
    for action in actions:
        current = apply(current, context, action)
    return current
