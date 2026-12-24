"""P0 tool-conditioned contracts. No execution engine or optional dependencies.

Digest arguments called ``trusted_*`` must come from the caller's frozen task or
independent verifier, never from the untrusted payload being checked. A receipt
hash is transport integrity, not an algebraic proof.
"""
from dataclasses import dataclass
import hashlib
import json
import math

TASK = 'tool-conditioned-bridge-task-v2'
STATE = 'tool-conditioned-bridge-state-v2'
RETURN = 'tool-unlock-return-v2'
FEATURE = 'tool-conditioned-gnn-features-v1'
PLATEAU = 'tool-plateau-certificate-v1'
RECEIPT = 'tool-receipt-v2'
BEHAVIOR = 'tool-rollout-behavior-v1'
BUDGET = 'tool-budget-ledger-v1'
MACRO = 'macro-toolchain-future-gain-v1'
STATUSES = frozenset(('completed_improvement', 'completed_no_improvement',
                      'structurally_inapplicable', 'censored', 'unsupported', 'proof_rejected'))
RESOURCES = ('wall_ns', 'exact_work', 'candidates', 'memory_bytes', 'gpu_bytes',
             'peak_C', 'peak_T', 'peak_blocks', 'peak_coordinate_terms')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(record):
    return hashlib.sha256(canonical(record)).hexdigest()


def uint(value):
    return type(value) is int and value >= 0


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def sealed(record):
    require('sha256' not in record, 'already sealed')
    return dict(record, sha256=digest(record))


def verify(record, schema, trusted_digest=None):
    require(isinstance(record, dict) and record.get('schema') == schema, 'contract version')
    actual = digest({k: v for k, v in record.items() if k != 'sha256'})
    require(record.get('sha256') == actual, 'content digest')
    if trusted_digest is not None:
        require(actual == trusted_digest, 'trusted binding mismatch')
    return record


def behavior(model):
    require(sha(model), 'model digest')
    return sealed(dict(schema=BEHAVIOR, model=model, policy_weight=[9, 10],
                       uniform='alias-class-uniform', tool_period=1,
                       cycle_stop='path-expression-context-repeat', value_mode='off',
                       gain_loss_scale=1, gamma=1, atomic_edge_reward=0))


@dataclass(frozen=True)
class ToolSpec:
    """A method configuration, including a finite coverage and resource tier."""
    method: str
    version: str
    representation: str
    parameters: dict
    coverage: list
    budget_tier: str
    limits: dict
    proof_backend: str
    completion: str

    def record(self):
        require(self.method in ('closure', 'factor', 'chart'), 'method')
        require(all(isinstance(x, str) and x for x in (self.version, self.representation,
                    self.budget_tier, self.proof_backend, self.completion)), 'tool identity')
        require(isinstance(self.parameters, dict) and isinstance(self.coverage, list)
                and self.coverage, 'finite tool coverage')
        require(set(self.limits) == set(RESOURCES) and all(uint(x) for x in self.limits.values()), 'tool limits')
        return sealed(dict(schema='tool-spec-v2', **self.__dict__))


def validate_task(task, trusted_digest=None):
    verify(task, TASK, trusted_digest)
    for key in ('source', 'root', 'domain', 'context', 'action_contract', 'model'):
        require(sha(task[key]), key)
    require(task['metric'] in ('native-C', 'whole-laurent-terms'), 'metric')
    require(uint(task['root_measure']) and uint(task['H']) and task['H'] > 0, 'root/H')
    require(type(task['semantic_zero']) is bool, 'zero flag')
    require(task['root_measure'] != 0 or task['semantic_zero'], 'zero measure')
    require(task['return_contract'] == RETURN and task['features'] == FEATURE, 'return/features')
    require(task['scope'] in ('algebra-only', 'scope-pending', 'certified'), 'scope')
    for key in ('family', 'ancestor', 'orbit', 'exposure'):
        require(isinstance(task[key], str) and task[key], key)
    require(task['split'] in ('train', 'dev', 'sealed', 'regression'), 'split')
    require(not (task['exposure'] == 'exposed' and task['split'] == 'sealed'), 'exposed sealed')
    verify(task['behavior'], BEHAVIOR)
    require(task['behavior'] == behavior(task['model']), 'unsupported behavior')
    require(set(task['limits']) == set(RESOURCES) and all(uint(x) for x in task['limits'].values()), 'limits')
    require(task['tools'] and len({t['sha256'] for t in task['tools']}) == len(task['tools']), 'tools')
    for t in task['tools']:
        verify(t, 'tool-spec-v2')
        require(ToolSpec(**{k: v for k, v in t.items() if k not in ('schema', 'sha256')}).record() == t, 'tool spec')
        require(all(t['limits'][k] <= task['limits'][k] for k in RESOURCES), 'child limit exceeds parent')
    return task


def validate_state(state, task, *, trusted_task):
    validate_task(task, trusted_task)
    verify(state, STATE)
    require(state['task'] == trusted_task, 'state task')
    for key in ('source', 'root', 'domain', 'model', 'features'):
        require(state[key] == task[key], 'state ' + key)
    require(state['behavior'] == task['behavior']['sha256'], 'state behavior')
    require(state['context_digest'] == digest(state['context']) == task['context'], 'outer context')
    context = state['context']
    require(set(context) == {'relation_generators', 'shared_legs', 'leg_roles', 'reference_legs',
                            'color', 'helicity', 'external_denominators', 'common_factors',
                            'parent', 'siblings', 'region', 'region_version'}, 'context fields')
    require(context['relation_generators'] and isinstance(context['region'], dict), 'context content')
    for row in context['relation_generators']:
        require(isinstance(row, list) and row, 'relation row')
        for coefficient in row:
            require(isinstance(coefficient, list) and len(coefficient) == 2 and
                    type(coefficient[0]) is int and type(coefficient[1]) is int and
                    coefficient[1] > 0 and math.gcd(*coefficient) == 1, 'exact relation coefficient')
    for key in ('raw', 'branch_best', 'global_best', 'path'):
        require(sha(state[key]), key)
    require(state['tool_copy_of'] == state['raw'], 'tool copy origin')
    require(state['tool'] in {t['sha256'] for t in task['tools']}, 'state tool')
    require(uint(state['remaining_H']) and state['remaining_H'] <= task['H'], 'remaining H')
    require(set(state['remaining']) == set(RESOURCES), 'remaining resources')
    require(all(uint(v) and v <= task['limits'][k] for k, v in state['remaining'].items()), 'remaining bounds')
    require(state['budget_tier'] == next(t['budget_tier'] for t in task['tools'] if t['sha256'] == state['tool']), 'tier')
    return state


def validate_domain(domain, task, state, *, trusted_task, trusted_domain):
    """trusted_domain comes from the complete enumerator, not a submitted prefix."""
    validate_state(state, task, trusted_task=trusted_task)
    verify(domain, 'tool-action-domain-v1', trusted_domain)
    require(domain['state'] == state['sha256'] and domain['action_contract'] == task['action_contract'], 'action binding')
    require(domain['complete'] is True and domain['enumerator_verified'] is True, 'incomplete action domain')
    raw, classes = domain['raw'], domain['classes']
    require(len({digest(a) for a in raw}) == len(raw), 'duplicate descriptors')
    for a in raw:
        require(set(a) == {'family', 'target', 'orientation', 'coefficient', 'relation', 'binding'}, 'descriptor fields')
        require(a['family'] in ('schouten', 'signed_momentum', 'generic_forward', 'generic_inverse'), 'macro in atomic domain')
        require(a['binding'] == state['sha256'] and uint(a['target']) and
                type(a['orientation']) is int and a['orientation'] in (-1, 1), 'action binding/orientation')
        c = a['coefficient']
        require(isinstance(c, list) and len(c) == 2 and type(c[0]) is int and
                type(c[1]) is int and c[1] > 0 and math.gcd(*c) == 1, 'exact action coefficient')
        require(a['relation'] is None or (uint(a['relation']) and
                a['relation'] < len(state['context']['relation_generators'])), 'relation number')
        require(a['family'] != 'signed_momentum' or a['relation'] is not None, 'missing momentum generator')
    flat = [i for c in classes for i in c]
    require(all(c for c in classes) and sorted(flat) == list(range(len(raw))), 'alias partition')
    require(len(domain['alias_proofs']) == len(classes), 'alias proof coverage')
    require(all(sha(p) for p in domain['alias_proofs']), 'alias proof')
    return domain


def pushforward(raw_prior, classes):
    require(all(math.isfinite(p) and p >= 0 for p in raw_prior) and
            math.isclose(sum(raw_prior), 1., abs_tol=1e-9), 'prior normalization')
    require(sorted(i for c in classes for i in c) == list(range(len(raw_prior))), 'alias partition')
    return [sum(raw_prior[i] for i in c) for c in classes]


def validate_receipt(receipt, task, *, input_digest, tool_digest, trusted_receipts, state_digest=None):
    verify(receipt, RECEIPT)
    require(receipt['sha256'] in trusted_receipts, 'independent verifier receipt required')
    require(receipt['task'] == task['sha256'] and receipt['input'] == input_digest and
            receipt['tool'] == tool_digest and receipt['domain'] == task['domain'], 'receipt binding')
    require(receipt['state'] == (state_digest or task['root']), 'receipt resource/state binding')
    require(receipt['status'] in STATUSES, 'tool status')
    require(uint(receipt['before']) and (receipt['after'] is None or uint(receipt['after'])), 'receipt measures')
    require(sha(receipt['cost_event']) and receipt['cost_owner'], 'cost receipt')
    require(set(receipt['cost']) == set(RESOURCES) and all(uint(x) for x in receipt['cost'].values()), 'cost ledger')
    if receipt['status'].startswith('completed_'):
        require(sha(receipt['endpoint']) and sha(receipt['proof']) and receipt['common_domain_nonempty'] is True
                and receipt['path_verified'] is True and receipt['merge_verified'] is True
                and receipt['new_poles_declared'] is True, 'proof/domain/merge')
        require(receipt['after'] is not None, 'missing endpoint measure')
        require((receipt['after'] < receipt['before']) == (receipt['status'] == 'completed_improvement'), 'improvement status')
    if receipt['status'] == 'structurally_inapplicable':
        require(sha(receipt['structural_proof']), 'structural applicability proof')
    return receipt


def plateau(task, receipts, *, trusted_task, trusted_receipts):
    validate_task(task, trusted_task)
    require(len(receipts) == len(task['tools']), 'complete method coverage')
    for spec, r in zip(task['tools'], receipts):
        validate_receipt(r, task, input_digest=task['root'], tool_digest=spec['sha256'], trusted_receipts=trusted_receipts)
        require(r['before'] == task['root_measure'], 'root metric')
    statuses = [r['status'] for r in receipts]
    strict = ('completed_no_improvement' in statuses and all(s in
              ('completed_no_improvement', 'structurally_inapplicable') for s in statuses))
    kind = 'strict' if strict else 'resource_hard' if 'censored' in statuses else 'unknown'
    return sealed(dict(schema=PLATEAU, task=trusted_task, root=task['root'], tools=[t['sha256'] for t in task['tools']],
                       receipts=[r['sha256'] for r in receipts], kind=kind, fixed_point=strict))


def outcome(task, state, certificate, root_receipts, receipt, *, trusted_task,
            trusted_receipts, terminal_reason=None, terminal_evidence=None):
    validate_state(state, task, trusted_task=trusted_task)
    expected = plateau(task, root_receipts, trusted_task=trusted_task, trusted_receipts=trusted_receipts)
    require(certificate == expected, 'platform binding')
    require(not task['semantic_zero'], 'zero source is already solved')
    validate_receipt(receipt, task, input_digest=state['raw'], tool_digest=state['tool'], trusted_receipts=trusted_receipts, state_digest=state['sha256'])
    if certificate['kind'] != 'strict' or not receipt['status'].startswith('completed_'):
        return dict(contract=RETURN, status='unknown', I=None, G=None, reason=receipt['status'])
    y, raw, root = receipt['after'], receipt['before'], task['root_measure']
    unlocked = y < raw and y < root
    if not unlocked and terminal_reason not in ('horizon', 'empty_domain', 'cycle_stop'):
        return dict(contract=RETURN, status='pending', I=None, G=None, reason='nonterminal')
    if not unlocked and terminal_reason in ('empty_domain', 'cycle_stop'):
        require(terminal_evidence is not None, 'verified stop evidence required')
        verify(terminal_evidence, 'tool-stop-evidence-v1')
        require(terminal_evidence['sha256'] in trusted_receipts and
                terminal_evidence['state'] == state['sha256'] and
                terminal_evidence['reason'] == terminal_reason, 'stop evidence binding')
    if terminal_reason == 'horizon':
        require(state['remaining_H'] == 0, 'false horizon terminal')
    g = (math.log1p(root) - math.log1p(y)) / math.log1p(root) if unlocked else 0.
    return dict(contract=RETURN, task=trusted_task, state=state['sha256'],
                terminal_receipt=receipt['sha256'], status='observed', I=int(unlocked), G=g, atomic_only_gain=max(0, root-raw),
                tool_gain=raw-y, net_gain=root-y, gamma=1, edge_reward=0)


def atomic_backup(g, edges):
    require(math.isfinite(g) and 0 <= g <= 1 and uint(edges), 'terminal return')
    return [g] * edges


def value(p_unlock, conditional_gain):
    require(all(math.isfinite(x) and 0 <= x <= 1 for x in (p_unlock, conditional_gain)), 'value range')
    return p_unlock * conditional_gain


def macro_return(root_measure, best_before, best_after, future=0.):
    require(uint(root_measure) and root_measure > 0 and uint(best_before) and uint(best_after)
            and best_after <= best_before <= root_measure, 'macro best measures')
    q = lambda m: (math.log1p(root_measure)-math.log1p(m))/math.log1p(root_measure)
    before, after = q(best_before), q(best_after)
    require(math.isfinite(future) and 0 <= future <= 1-after, 'remaining macro value')
    return dict(contract=MACRO, reward=after-before, remaining_value=future, backed=after-before+future)
