"""State-only binary readout for a replay-checked bounded direct-tool portfolio."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


TARGET = 'strict-C-gain/bracket-contractions+native-closure+native-factor/whole-v1'
SCHEMA = 'frozen-DAG-direct-tool-readout-v1'
FEATURES = ('log_nodes', 'log_max_sum', 'signed_summands', 'matching_multidegree',
            'shared_direct_factors', 'mean_sum_arity', 'inverse_node_fraction')


def structural_features(dag):
    """Linear pass over the DAG. Monomial multidegrees and sharing are local syntactic features."""
    labels = {label: i for i, label in enumerate(dag.labels)}
    width = 2 * len(labels)
    zero = (0,) * width
    degrees, signs = [], []
    sum_nodes = terms = negative = matched = common = inverses = max_arity = 0
    for node in dag.nodes:
        kind = node['type']
        degree, sign = None, 1
        if kind == 'bracket':
            vector = list(zero)
            offset = len(labels) if node['kind'] == 's' else 0
            for label in node['labels']:
                vector[offset + labels[label]] += 1
            degree = tuple(vector)
        elif kind == 'rational':
            degree, sign = zero, (1 if int(node['numerator']) >= 0 else -1)
        elif kind == 'power':
            exponent, base = node['exponent'], node['base']
            if degrees[base] is not None:
                degree = tuple(x * exponent for x in degrees[base])
            sign = signs[base] ** (abs(exponent) % 2)
            inverses += exponent < 0
        elif kind == 'multiply':
            children = node['children']
            if all(degrees[j] is not None for j in children):
                degree = tuple(map(sum, zip(*(degrees[j] for j in children))))
            sign = math.prod(signs[j] for j in children)
        elif kind == 'add':
            children = node['children']
            sum_nodes += 1
            terms += len(children)
            max_arity = max(max_arity, len(children))
            negative += sum(signs[j] < 0 for j in children)
            counts = Counter(degrees[j] for j in children if degrees[j] is not None)
            matched += sum(n for n in counts.values() if n > 1)
            seen = Counter()
            for j in children:
                child = dag.nodes[j]
                factors = child['children'] if child['type'] == 'multiply' else [j]
                seen.update({k for k in factors if dag.nodes[k]['type'] != 'rational'})
            common += max(seen.values(), default=0) if any(v > 1 for v in seen.values()) else 0
        degrees.append(degree)
        signs.append(sign)
    return [math.log1p(len(dag.nodes)), math.log1p(max_arity), negative / max(1, terms),
            matched / max(1, terms), common / max(1, terms), terms / max(1, sum_nodes),
            inverses / max(1, len(dag.nodes))]


def feature_vector(model, dag):
    key, activation = model.last_state_embedding
    if dag.digest != key:
        raise ValueError('direct readout requires a forward on this exact state')
    return activation.tolist() + structural_features(dag)


def _finite(values):
    return all(type(v) in (float, int) and math.isfinite(v) for v in values)


class DirectValue:
    target_id = TARGET

    def __init__(self, spec, file_sha256):
        self.sha256 = file_sha256
        if spec['schema'] != SCHEMA or spec['target'] != TARGET or spec['structural_features'] != list(FEATURES):
            raise ValueError('direct-tool probability target or features changed')
        self.width = spec['encoder_width']
        self.mean, self.scale, self.weights = (spec[k] for k in ('mean', 'scale', 'weights'))
        self.bias, self.temperature, self.offset = (spec[k] for k in ('bias', 'temperature', 'offset'))
        self.clip = spec['standardized_clip']
        if type(self.width) is not int or not 0 < self.width <= 256:
            raise ValueError('invalid direct readout width')
        if any(len(row) != self.width + len(FEATURES) or not _finite(row)
               for row in (self.mean, self.scale, self.weights)):
            raise ValueError('invalid direct readout vector')
        if (not _finite([self.bias, self.temperature, self.offset, self.clip])
                or min(self.scale) <= 0 or self.temperature <= 0 or self.clip <= 0):
            raise ValueError('invalid direct readout conditioning')

    def features(self, model, dag):
        return feature_vector(model, dag)

    def probability_from_features(self, features):
        if len(features) != len(self.weights) or not _finite(features):
            raise ValueError('invalid inferred direct features')
        z = self.bias + math.fsum(w * max(-self.clip, min(self.clip, (x - mu) / sigma))
                                 for w, x, mu, sigma in zip(self.weights, features, self.mean, self.scale))
        logit = z / self.temperature + self.offset
        # Numerically stable without clipping probabilities.
        if logit >= 0:
            return 1 / (1 + math.exp(-logit))
        odds = math.exp(logit)
        return odds / (1 + odds)

    def probability(self, model, dag):
        return self.probability_from_features(self.features(model, dag))


def load_head(path, backbone_path):
    raw = Path(path).read_bytes()
    spec = json.loads(raw)
    if spec['backbone_sha256'] != sha256(Path(backbone_path).read_bytes()).hexdigest():
        raise ValueError('frozen encoder digest differs from direct-value training')
    return DirectValue(spec, sha256(raw).hexdigest())
