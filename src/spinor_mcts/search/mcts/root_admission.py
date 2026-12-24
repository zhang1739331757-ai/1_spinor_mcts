"""Immutable root-only admission advice; no model scoring or algebra here."""
from dataclasses import dataclass

ROOT_ADMISSION_VERSION = 'root-reference-admission-v1'


@dataclass(frozen=True)
class RootAdmission:
    root_digest: bytes
    remaining_steps: int
    candidate_fingerprints: tuple[bytes, ...]
    reserved_fingerprints: tuple[bytes, ...]
    source_digest: bytes

    def __post_init__(self):
        for value in (self.root_digest, self.source_digest):
            if type(value) is not bytes or len(value) != 32:
                raise ValueError('root admission requires exact 32-byte bindings')
        if type(self.remaining_steps) is not int or self.remaining_steps < 1:
            raise ValueError('root admission requires positive remaining steps')
        for values, maximum in ((self.candidate_fingerprints, 262144),
                                (self.reserved_fingerprints, 16)):
            if type(values) is not tuple or not 1 <= len(values) <= maximum:
                raise ValueError('root admission requires bounded nonempty tuples')
            if any(type(v) is not bytes or len(v) != 32 for v in values):
                raise ValueError('root admission fingerprint must be exact bytes')
            if len(set(values)) != len(values):
                raise ValueError('duplicate root admission fingerprint')
        if not set(self.reserved_fingerprints) <= set(self.candidate_fingerprints):
            raise ValueError('foreign reserved action')

    def validate_root(self, digest, remaining_steps):
        self.__post_init__()
        if digest != self.root_digest or remaining_steps != self.remaining_steps:
            raise ValueError('root admission state or remaining budget differs')

    def validate_candidates(self, fingerprints):
        if fingerprints != self.candidate_fingerprints:
            raise ValueError('root admission candidate order differs')

    def version_token(self):
        return (ROOT_ADMISSION_VERSION, self.root_digest, self.remaining_steps,
                self.candidate_fingerprints, self.reserved_fingerprints, self.source_digest)


def prepare_root_admission(env, reference_provider, state, *, count, source_digest, step=0):
    """Read one reference prediction through native validation and ordering.

    The caller supplies an already bound provider and accounts for environment
    enumeration and elapsed time. No search or transition is executed here.
    Source provenance is opaque at this generic layer; a versioned integration
    must verify it. Exceptions are not successful zero-work readouts.
    """
    from .puct import SparseMCTS, _fingerprint

    if type(count) is not int or not 0 <= count <= 16:
        raise ValueError('root reservation count must lie in [0,16]')
    if type(source_digest) is not bytes or len(source_digest) != 32:
        raise ValueError('root reference source requires a 32-byte binding')
    if type(step) is not int or not 0 <= step < env.max_steps:
        raise ValueError('root reference requires remaining horizon')
    reader = SparseMCTS(env, reference_provider, simulations=0)
    view = reader._snapshot_state(state)
    before = reader._provider_token()
    if reader._is_solved(view):
        actions = ()
    else:
        actions = reader._actions(view)
    remaining = env.max_steps - step
    advice = None
    if actions:
        priors, _ = reader._predict(view, actions, remaining)
        ordered = reader._pending_order(actions, priors)
        if count:
            advice = RootAdmission(view.digest, remaining,
                tuple(_fingerprint(a) for a in actions),
                tuple(_fingerprint(a) for a, _ in ordered[:count]), source_digest)
    if reader._provider_token() != before:
        raise ValueError('reference provider identity changed while preparing advice')
    return advice, dict(version=ROOT_ADMISSION_VERSION,
        reference_prediction_returns=reader.provider_calls,
        reference_candidates_scored=reader.candidates_scored,
        candidates_enumerated=reader.candidates_enumerated,
        search_simulations=0, transitions=0,
        reservation_count=0 if advice is None else len(advice.reserved_fingerprints))
