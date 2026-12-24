"""Model-free fresh replay of selected fast-search edges."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from ..core.ir import SparseExpression
from ..core.snapshots import snapshot_sparse_expression
from ..frontend.lowering import prepare_for_search
from ..rewrite.identities import ActionRef, apply_action
from ..search.runner import FastSearchResult


SEARCH_REPLAY_RECEIPT_VERSION = "spinor-fast-search-replay-v1"


class SearchReplayError(RuntimeError):
    """A stored selected-edge trajectory failed exact fresh replay."""


@dataclass(frozen=True)
class SearchReplayReceipt:
    initial_digest: bytes
    final_digest: bytes
    action_count: int
    state_digest_trace: tuple[bytes, ...]
    action_fingerprints: tuple[bytes, ...]
    semantic_digest: bytes
    model_free: bool = True
    verified: bool = True
    version: str = SEARCH_REPLAY_RECEIPT_VERSION

    def __post_init__(self) -> None:
        for name in ("initial_digest", "final_digest", "semantic_digest"):
            value = getattr(self, name)
            if type(value) is not bytes or len(value) != 32:
                raise TypeError(f"{name} must be exact 32-byte data")
        if type(self.action_count) is not int or self.action_count < 0:
            raise TypeError("action_count must be a non-negative exact integer")
        if type(self.state_digest_trace) is not tuple:
            raise TypeError("state digest trace must be an exact tuple")
        if type(self.action_fingerprints) is not tuple:
            raise TypeError("action fingerprints must be an exact tuple")
        for digest in self.state_digest_trace + self.action_fingerprints:
            if type(digest) is not bytes or len(digest) != 32:
                raise TypeError("replay trace entries must be exact 32-byte data")
        if len(self.state_digest_trace) != self.action_count + 1:
            raise ValueError("state trace length differs from replay action count")
        if len(self.action_fingerprints) != self.action_count:
            raise ValueError("fingerprint count differs from replay action count")
        if not self.state_digest_trace:
            raise ValueError("replay state trace cannot be empty")
        if self.state_digest_trace[0] != self.initial_digest:
            raise ValueError("replay state trace has the wrong initial digest")
        if self.state_digest_trace[-1] != self.final_digest:
            raise ValueError("replay state trace has the wrong final digest")
        if type(self.model_free) is not bool or self.model_free is not True:
            raise ValueError("search replay receipt must be model-free")
        if type(self.verified) is not bool or self.verified is not True:
            raise ValueError("search replay receipt must be verified")
        if self.version != SEARCH_REPLAY_RECEIPT_VERSION:
            raise ValueError("search replay receipt version differs")
        if self.semantic_digest != _receipt_digest(
            self.initial_digest,
            self.final_digest,
            self.state_digest_trace,
            self.action_fingerprints,
        ):
            raise ValueError("search replay semantic digest differs")

    def to_record(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "action_count": self.action_count,
            "action_fingerprints": [value.hex() for value in self.action_fingerprints],
            "final_digest": self.final_digest.hex(),
            "initial_digest": self.initial_digest.hex(),
            "model_free": self.model_free,
            "semantic_digest": self.semantic_digest.hex(),
            "state_digest_trace": [value.hex() for value in self.state_digest_trace],
            "verified": self.verified,
            "version": self.version,
        }


def _receipt_digest(
    initial_digest: bytes,
    final_digest: bytes,
    trace: tuple[bytes, ...],
    fingerprints: tuple[bytes, ...],
) -> bytes:
    payload = {
        "action_fingerprints": [value.hex() for value in fingerprints],
        "final_digest": final_digest.hex(),
        "initial_digest": initial_digest.hex(),
        "state_digest_trace": [value.hex() for value in trace],
        "version": SEARCH_REPLAY_RECEIPT_VERSION,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(encoded).digest()


def replay_fast_search(
    state: SparseExpression,
    result: FastSearchResult,
) -> SearchReplayReceipt:
    """Apply only stored exact actions; no provider or tree search is called."""

    if type(result) is not FastSearchResult:
        raise TypeError("result must have exact type FastSearchResult")
    current = snapshot_sparse_expression(prepare_for_search(state))
    if current.digest != result.initial_digest:
        raise SearchReplayError("fresh replay root digest differs")
    trace = [current.digest]
    fingerprints: list[bytes] = []
    for index, step in enumerate(result.steps):
        if step.step_index != index or step.before_digest != current.digest:
            raise SearchReplayError("stored selected-edge lineage is discontinuous")
        if type(step.action) is not ActionRef:
            raise SearchReplayError(
                "M5 model-free replay supports exact core ActionRef trajectories"
            )
        if step.action.fingerprint.hex() not in {
            fingerprint for fingerprint, _visits in step.root_visits
        }:
            raise SearchReplayError("selected edge is absent from its root visit receipt")
        try:
            current = snapshot_sparse_expression(apply_action(current, step.action))
        except Exception as error:
            raise SearchReplayError(
                f"exact selected-edge replay failed at step {index}"
            ) from error
        if current.digest != step.after_digest:
            raise SearchReplayError(
                f"fresh replay successor differs at step {index}"
            )
        trace.append(current.digest)
        fingerprints.append(step.action.fingerprint)
    if current.digest != result.final_state.digest:
        raise SearchReplayError("fresh replay final digest differs")
    frozen_trace = tuple(trace)
    frozen_fingerprints = tuple(fingerprints)
    receipt = SearchReplayReceipt(
        initial_digest=result.initial_digest,
        final_digest=current.digest,
        action_count=len(frozen_fingerprints),
        state_digest_trace=frozen_trace,
        action_fingerprints=frozen_fingerprints,
        semantic_digest=_receipt_digest(
            result.initial_digest,
            current.digest,
            frozen_trace,
            frozen_fingerprints,
        ),
    )
    receipt.__post_init__()
    return receipt


__all__ = [
    "SEARCH_REPLAY_RECEIPT_VERSION",
    "SearchReplayError",
    "SearchReplayReceipt",
    "replay_fast_search",
]
