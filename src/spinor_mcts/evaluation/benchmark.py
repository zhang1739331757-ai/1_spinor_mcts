"""Explicit local FeynCalc benchmark manifests and deterministic safe bundles."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import stat
import tarfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import KinematicContext, LaurentMonomial, SparseExpression
from spinor_mcts.dataio.codecs.json import loads_json

from .contracts import (
    MODE_CLOSURE,
    MODE_FULL_MCTS,
    FastOnlyBudgetProfile,
    TaskSpec,
)


BENCHMARK_MANIFEST_SCHEMA = "spinor-mcts-feyncalc-benchmark-manifest-v1"
INPUT_STORE_SCHEMA = "spinor-mcts-tiny-bracket-input-store-v1"
REFERENCE_STORE_SCHEMA = "spinor-mcts-sealed-reference-store-v1"
MAX_BUNDLE_BYTES = 8 * 1024 * 1024
MAX_BUNDLE_FILES = 128
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class BenchmarkError(ValueError):
    """Invalid, unavailable, unsafe, or tampered benchmark material."""


class MissingBenchmarkError(BenchmarkError):
    """The frozen physical payload has not passed provenance/license review."""

    def __init__(self, suite_version: str, missing_cases: tuple[str, ...]) -> None:
        self.suite_version = suite_version
        self.missing_cases = missing_cases
        super().__init__(
            "reviewed physical FeynCalc payload is unavailable: "
            + ", ".join(missing_cases)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": "missing_benchmark",
            "suite_version": self.suite_version,
            "missing_cases": list(self.missing_cases),
            "reason": "physical_payload_missing_unreviewed",
            "network_attempted": False,
            "adjacent_repository_lookup": False,
        }


class BenchmarkCapabilityError(BenchmarkError):
    """A requested optional compression codec is unavailable."""

    def __init__(self, capability: str) -> None:
        self.capability = capability
        super().__init__(f"benchmark bundle requires unavailable capability: {capability}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": "missing_capability",
            "capability": self.capability,
            "network_attempted": False,
        }


def _read_regular_bytes(path: Path, *, max_bytes: int, label: str) -> bytes:
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise BenchmarkError(f"cannot stat {label}: {exc}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise BenchmarkError(f"{label} must be a regular non-symlink file")
    if before.st_size > max_bytes:
        raise BenchmarkError(f"{label} exceeds its byte cap")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            raw = stream.read(max_bytes + 1)
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise BenchmarkError(f"cannot read {label}: {exc}") from exc
    if len(raw) > max_bytes:
        raise BenchmarkError(f"{label} exceeds its byte cap")
    if (before.st_dev, before.st_ino, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
    ):
        raise BenchmarkError(f"{label} changed while it was read")
    return raw


def _digest(value: object, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BenchmarkError(f"{name} must be lowercase SHA-256 hex")
    return value


def _safe_relative(value: object, name: str) -> str:
    if type(value) is not str or not value:
        raise BenchmarkError(f"{name} must be non-empty text")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or any(
        not _SAFE_COMPONENT.fullmatch(part) for part in path.parts
    ):
        raise BenchmarkError(f"unsafe relative path in {name}: {value!r}")
    return value


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    case_class: str
    case_kind: str
    payload_status: str
    input_digest: str | None


@dataclass(frozen=True)
class BenchmarkManifest:
    root: Path
    suite_version: str
    release_status: str
    physical_release_ready: bool
    seed_status: str
    closure_seed: int
    full_mcts_seeds: tuple[int, int, int]
    physical_cases: tuple[BenchmarkCase, ...]
    internal_cases: tuple[BenchmarkCase, ...]
    files: dict[str, dict[str, Any]]
    input_store_path: str
    reference_store_path: str
    reference_store_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise BenchmarkError("manifest root must be a Path")
        if type(self.suite_version) is not str or not self.suite_version:
            raise BenchmarkError("suite_version must be non-empty text")
        if not _SAFE_COMPONENT.fullmatch(self.suite_version):
            raise BenchmarkError("suite_version is unsafe for local installation")
        if self.release_status != "incomplete_physical_payload":
            raise BenchmarkError("unexpected release status for the M10 tiny bundle")
        if type(self.physical_release_ready) is not bool or self.physical_release_ready:
            raise BenchmarkError("physical_release_ready must remain false")
        if self.seed_status != "frozen_contract_only_not_m0_authoritative":
            raise BenchmarkError("seed provenance status is not explicit")
        for seed in (self.closure_seed, *self.full_mcts_seeds):
            if type(seed) is not int or not 0 <= seed <= 2**64 - 1:
                raise BenchmarkError("evaluation seeds must be unsigned 64-bit ints")
        if len(set(self.full_mcts_seeds)) != 3:
            raise BenchmarkError("full-MCTS seeds must be three unique values")
        if len(self.physical_cases) != 6:
            raise BenchmarkError("physical contract must declare six cases")
        classes = [case.case_class for case in self.physical_cases]
        if (
            classes.count("exact_zero") != 2
            or classes.count("mhv") != 2
            or classes.count("anti_mhv") != 2
        ):
            raise BenchmarkError("physical case strata must be 2 zero/2 MHV/2 anti-MHV")
        if any(
            case.case_kind != "physical_feyncalc"
            or case.payload_status != "missing_unreviewed"
            or case.input_digest is not None
            for case in self.physical_cases
        ):
            raise BenchmarkError("physical cases must remain explicitly unavailable")
        if not self.internal_cases or any(
            case.case_kind != "internal_nonphysical"
            or case.payload_status != "available"
            or case.input_digest is None
            for case in self.internal_cases
        ):
            raise BenchmarkError("internal tiny cases must be available and digested")
        all_ids = [
            case.case_id for case in (*self.physical_cases, *self.internal_cases)
        ]
        if len(set(all_ids)) != len(all_ids):
            raise BenchmarkError("benchmark case IDs must be unique")
        _safe_relative(self.input_store_path, "input_store_path")
        _safe_relative(self.reference_store_path, "reference_store_path")
        _digest(self.reference_store_sha256, "reference_store_sha256")

    @property
    def missing_physical_case_ids(self) -> tuple[str, ...]:
        return tuple(case.case_id for case in self.physical_cases)

    def require_physical_payload(self) -> None:
        raise MissingBenchmarkError(
            self.suite_version, self.missing_physical_case_ids
        )

    def task_specs(
        self,
        budget: FastOnlyBudgetProfile,
        *,
        physical: bool,
    ) -> tuple[TaskSpec, ...]:
        if type(budget) is not FastOnlyBudgetProfile:
            raise TypeError("budget must be FastOnlyBudgetProfile")
        budget.__post_init__()
        cases = self.physical_cases if physical else self.internal_cases
        tasks: list[TaskSpec] = []
        for case in cases:
            tasks.append(
                TaskSpec(
                    suite_version=self.suite_version,
                    case_id=case.case_id,
                    case_kind=case.case_kind,
                    mode=MODE_CLOSURE,
                    seed=self.closure_seed,
                    budget_profile_digest=budget.digest,
                    payload_status=case.payload_status,
                )
            )
            tasks.extend(
                TaskSpec(
                    suite_version=self.suite_version,
                    case_id=case.case_id,
                    case_kind=case.case_kind,
                    mode=MODE_FULL_MCTS,
                    seed=seed,
                    budget_profile_digest=budget.digest,
                    payload_status=case.payload_status,
                )
                for seed in self.full_mcts_seeds
            )
        frozen = tuple(tasks)
        if physical and len(frozen) != 24:
            raise AssertionError("physical task contract must contain 24 tasks")
        if len({task.task_id for task in frozen}) != len(frozen):
            raise BenchmarkError("task IDs are not unique")
        return frozen


def _case_from_record(record: object) -> BenchmarkCase:
    if type(record) is not dict or set(record) != {
        "case_id",
        "case_class",
        "case_kind",
        "payload_status",
        "input_digest",
    }:
        raise BenchmarkError("benchmark case has invalid keys")
    for name in ("case_id", "case_class", "case_kind", "payload_status"):
        if type(record[name]) is not str or not record[name]:
            raise BenchmarkError(f"benchmark case {name} must be text")
    if not _SAFE_COMPONENT.fullmatch(record["case_id"]):
        raise BenchmarkError("benchmark case_id is unsafe")
    if record["input_digest"] is not None:
        _digest(record["input_digest"], "case input_digest")
    return BenchmarkCase(
        case_id=record["case_id"],
        case_class=record["case_class"],
        case_kind=record["case_kind"],
        payload_status=record["payload_status"],
        input_digest=record["input_digest"],
    )


def load_benchmark_manifest(path: str | os.PathLike[str]) -> BenchmarkManifest:
    manifest_path = Path(path).expanduser().absolute()
    record = loads_json(
        _read_regular_bytes(
            manifest_path,
            max_bytes=512 * 1024,
            label="benchmark manifest",
        ),
        where="benchmark manifest",
        max_bytes=512 * 1024,
    )
    expected_keys = {
        "schema_version",
        "suite_version",
        "release_status",
        "physical_release_ready",
        "seed_status",
        "evaluation",
        "physical_cases",
        "internal_cases",
        "files",
        "stores",
        "notice",
        "license",
    }
    if type(record) is not dict or set(record) != expected_keys:
        raise BenchmarkError("benchmark manifest has invalid keys")
    if record["schema_version"] != BENCHMARK_MANIFEST_SCHEMA:
        raise BenchmarkError("unsupported benchmark manifest schema")
    evaluation = record["evaluation"]
    if type(evaluation) is not dict or set(evaluation) != {
        "closure_only_seed",
        "full_mcts_seeds",
    }:
        raise BenchmarkError("benchmark evaluation seed record is invalid")
    full_seeds = evaluation["full_mcts_seeds"]
    if type(full_seeds) is not list or len(full_seeds) != 3:
        raise BenchmarkError("full_mcts_seeds must contain exactly three values")
    files = record["files"]
    if type(files) is not dict or not files:
        raise BenchmarkError("benchmark files inventory must be non-empty")
    checked_files: dict[str, dict[str, Any]] = {}
    for relative, descriptor in files.items():
        _safe_relative(relative, "files path")
        if type(descriptor) is not dict or set(descriptor) != {"sha256", "bytes"}:
            raise BenchmarkError("benchmark file descriptor has invalid keys")
        _digest(descriptor["sha256"], f"{relative} sha256")
        if (
            type(descriptor["bytes"]) is not int
            or descriptor["bytes"] < 0
            or descriptor["bytes"] > MAX_BUNDLE_BYTES
        ):
            raise BenchmarkError(
                "benchmark file byte count must be a bounded non-negative int"
            )
        checked_files[relative] = dict(descriptor)
    stores = record["stores"]
    if type(stores) is not dict or set(stores) != {
        "input_store",
        "sealed_reference_store",
    }:
        raise BenchmarkError("benchmark stores record is invalid")
    input_path = _safe_relative(stores["input_store"], "input_store")
    reference_path = _safe_relative(
        stores["sealed_reference_store"], "sealed_reference_store"
    )
    if input_path not in checked_files or reference_path not in checked_files:
        raise BenchmarkError("benchmark stores are absent from the file inventory")
    if set(checked_files) != {
        "LICENSE",
        "NOTICE.md",
        input_path,
        reference_path,
    }:
        raise BenchmarkError(
            "the M10 data-only bundle inventory differs from its frozen allowlist"
        )
    notice = record["notice"]
    if type(notice) is not dict or set(notice) != {
        "path",
        "physical_claims_allowed",
    }:
        raise BenchmarkError("benchmark notice record is invalid")
    if notice != {"path": "NOTICE.md", "physical_claims_allowed": False}:
        raise BenchmarkError("benchmark notice must forbid physical claims")
    license_record = record["license"]
    if type(license_record) is not dict or set(license_record) != {
        "path",
        "redistribution_status",
    }:
        raise BenchmarkError("benchmark license record is invalid")
    if license_record != {
        "path": "LICENSE",
        "redistribution_status": "local_synthetic_only_physical_missing",
    }:
        raise BenchmarkError("benchmark redistribution status is not frozen")
    manifest = BenchmarkManifest(
        root=manifest_path.parent,
        suite_version=record["suite_version"],
        release_status=record["release_status"],
        physical_release_ready=record["physical_release_ready"],
        seed_status=record["seed_status"],
        closure_seed=evaluation["closure_only_seed"],
        full_mcts_seeds=tuple(full_seeds),
        physical_cases=tuple(
            _case_from_record(item) for item in record["physical_cases"]
        ),
        internal_cases=tuple(
            _case_from_record(item) for item in record["internal_cases"]
        ),
        files=checked_files,
        input_store_path=input_path,
        reference_store_path=reference_path,
        reference_store_sha256=checked_files[reference_path]["sha256"],
    )
    manifest.__post_init__()
    return manifest


def verify_manifest_files(manifest: BenchmarkManifest) -> None:
    manifest.__post_init__()
    for relative, descriptor in manifest.files.items():
        _verify_manifest_file(manifest, relative, descriptor)


def _verify_manifest_file(
    manifest: BenchmarkManifest,
    relative: str,
    descriptor: dict[str, Any] | None = None,
) -> bytes:
    bound = manifest.files[relative] if descriptor is None else descriptor
    path = manifest.root / relative
    raw = _read_regular_bytes(
        path,
        max_bytes=MAX_BUNDLE_BYTES,
        label=f"benchmark file {relative}",
    )
    if len(raw) != bound["bytes"]:
        raise BenchmarkError(f"benchmark byte count mismatch: {relative}")
    if hashlib.sha256(raw).hexdigest() != bound["sha256"]:
        raise BenchmarkError(f"benchmark SHA-256 mismatch: {relative}")
    return raw


def load_internal_roots(
    manifest: BenchmarkManifest,
) -> dict[str, SparseExpression]:
    # Deliberately verify/read only the model-facing input store.  The sealed
    # reference file remains unopened until a post-search replay token exists.
    raw_input = _verify_manifest_file(manifest, manifest.input_store_path)
    record = loads_json(
        raw_input,
        where="tiny internal input store",
        max_bytes=512 * 1024,
    )
    if type(record) is not dict or set(record) != {"schema_version", "cases"}:
        raise BenchmarkError("tiny input store has invalid keys")
    if record["schema_version"] != INPUT_STORE_SCHEMA:
        raise BenchmarkError("unsupported tiny input store schema")
    cases = record["cases"]
    if type(cases) is not dict:
        raise BenchmarkError("tiny input cases must be an object")
    expected_ids = {case.case_id for case in manifest.internal_cases}
    if set(cases) != expected_ids:
        raise BenchmarkError("tiny input case IDs differ from manifest")
    roots: dict[str, SparseExpression] = {}
    expected_digest = {
        case.case_id: case.input_digest for case in manifest.internal_cases
    }
    for case_id, payload in cases.items():
        if type(payload) is not dict or set(payload) != {"context", "terms"}:
            raise BenchmarkError(f"invalid tiny input payload for {case_id}")
        context_record = payload["context"]
        if type(context_record) is not dict or set(context_record) != {
            "n_particles",
            "massless",
            "total_momentum_zero",
            "dimension",
            "metric",
            "epsilon0123",
        }:
            raise BenchmarkError(f"invalid context for {case_id}")
        context = KinematicContext(**context_record)
        term_records = payload["terms"]
        if type(term_records) is not list:
            raise BenchmarkError(f"terms for {case_id} must be an array")
        terms: list[LaurentMonomial] = []
        for term_record in term_records:
            if type(term_record) is not dict or set(term_record) != {
                "coefficient",
                "factors",
            }:
                raise BenchmarkError(f"invalid term in {case_id}")
            coefficient = term_record["coefficient"]
            if (
                type(coefficient) is not list
                or len(coefficient) != 2
                or any(type(value) is not int for value in coefficient)
            ):
                raise BenchmarkError(f"invalid coefficient in {case_id}")
            factors = term_record["factors"]
            if type(factors) is not list:
                raise BenchmarkError(f"invalid factors in {case_id}")
            powers = []
            for factor in factors:
                if (
                    type(factor) is not list
                    or len(factor) != 4
                    or type(factor[0]) is not str
                    or any(type(value) is not int for value in factor[1:])
                ):
                    raise BenchmarkError(f"invalid factor in {case_id}")
                kind, left, right, exponent = factor
                sign, bracket = Bracket.make(kind, left, right)
                if sign != 1 or bracket is None or exponent == 0:
                    raise BenchmarkError(
                        f"tiny factors must be canonical nonzero brackets in {case_id}"
                    )
                powers.append((bracket, exponent))
            terms.append(
                LaurentMonomial(
                    Fraction(coefficient[0], coefficient[1]), tuple(powers)
                )
            )
        expression = SparseExpression(tuple(terms), context=context)
        if expression.digest.hex() != expected_digest[case_id]:
            raise BenchmarkError(f"decoded input digest mismatch for {case_id}")
        roots[case_id] = expression
    return roots


@dataclass(frozen=True)
class ReplayCompletionToken:
    case_id: str
    replay_digests: tuple[str, ...]
    verified: bool = True

    def __post_init__(self) -> None:
        if type(self.case_id) is not str or not self.case_id:
            raise BenchmarkError("replay token case_id must be text")
        if type(self.replay_digests) is not tuple or not self.replay_digests:
            raise BenchmarkError("replay token needs at least one digest")
        for digest in self.replay_digests:
            _digest(digest, "replay digest")
        if type(self.verified) is not bool or not self.verified:
            raise BenchmarkError("reference reveal requires verified fresh replay")


class SealedReferenceStore:
    """A reference file that is not opened until given a replay token."""

    def __init__(self, path: str | os.PathLike[str], *, expected_sha256: str) -> None:
        self._path = Path(path).expanduser().absolute()
        self._expected_sha256 = _digest(expected_sha256, "reference store sha256")
        self._records: dict[str, dict[str, Any]] | None = None
        self.reveal_count = 0

    def reveal(
        self, case_id: str, *, completion: ReplayCompletionToken
    ) -> dict[str, Any]:
        completion.__post_init__()
        if completion.case_id != case_id:
            raise BenchmarkError("replay token case differs from requested reference")
        if self._records is None:
            raw = _read_regular_bytes(
                self._path,
                max_bytes=512 * 1024,
                label="sealed reference store",
            )
            if hashlib.sha256(raw).hexdigest() != self._expected_sha256:
                raise BenchmarkError("sealed reference store SHA-256 mismatch")
            document = loads_json(
                raw,
                where="sealed reference store",
                max_bytes=512 * 1024,
            )
            if type(document) is not dict or set(document) != {
                "schema_version",
                "references",
            }:
                raise BenchmarkError("sealed reference store has invalid keys")
            if document["schema_version"] != REFERENCE_STORE_SCHEMA:
                raise BenchmarkError("unsupported sealed reference schema")
            if type(document["references"]) is not dict:
                raise BenchmarkError("sealed references must be an object")
            self._records = document["references"]
        if case_id not in self._records:
            raise BenchmarkError(f"sealed reference is missing case {case_id}")
        reference = self._records[case_id]
        if type(reference) is not dict or set(reference) != {
            "target_digest",
            "target_term_count",
        }:
            raise BenchmarkError("sealed reference record has invalid keys")
        _digest(reference["target_digest"], "target_digest")
        if type(reference["target_term_count"]) is not int or reference[
            "target_term_count"
        ] < 0:
            raise BenchmarkError("target_term_count must be non-negative int")
        self.reveal_count += 1
        return dict(reference)


@dataclass(frozen=True)
class InstalledBenchmark:
    root: Path
    suite_version: str
    bundle_sha256: str
    file_count: int


def _local_regular_path(value: str | os.PathLike[str]) -> Path:
    text = os.fspath(value)
    if "://" in text:
        raise BenchmarkError("benchmark installation accepts local files only")
    path = Path(text).expanduser().absolute()
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise BenchmarkError(f"cannot stat local benchmark bundle: {exc}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise BenchmarkError("benchmark bundle must be a regular local file")
    return path


def _deterministic_tar_bytes(source_root: Path, paths: tuple[str, ...]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for relative in paths:
            raw = (source_root / relative).read_bytes()
            info = tarfile.TarInfo(relative)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(raw))
    return stream.getvalue()


def build_benchmark_bundle(
    source_root: str | os.PathLike[str],
    destination: str | os.PathLike[str],
) -> str:
    """Build deterministic local ``.tar`` or optional ``.tar.zst`` bytes."""

    source = Path(source_root).expanduser().absolute()
    manifest = load_benchmark_manifest(source / "benchmark_manifest.json")
    verify_manifest_files(manifest)
    paths = tuple(sorted(("benchmark_manifest.json", *manifest.files.keys())))
    tar_bytes = _deterministic_tar_bytes(source, paths)
    output = Path(destination).expanduser().absolute()
    if output.name.endswith(".tar.zst"):
        try:
            import zstandard
        except ImportError as exc:
            raise BenchmarkCapabilityError("zstandard") from exc
        payload = zstandard.ZstdCompressor(
            level=19,
            threads=0,
            write_checksum=True,
            write_content_size=True,
        ).compress(tar_bytes)
    elif output.suffix == ".tar":
        payload = tar_bytes
    else:
        raise BenchmarkError("benchmark bundle must end in .tar or .tar.zst")
    if len(payload) > MAX_BUNDLE_BYTES:
        raise BenchmarkError("benchmark bundle exceeds the M10 byte cap")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("xb") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise BenchmarkError(f"bundle destination already exists: {output}") from exc
    return hashlib.sha256(payload).hexdigest()


def _tar_payload(bundle: Path, raw: bytes) -> bytes:
    if bundle.name.endswith(".tar.zst"):
        try:
            import zstandard
        except ImportError as exc:
            raise BenchmarkCapabilityError("zstandard") from exc
        try:
            return zstandard.ZstdDecompressor().decompress(
                raw, max_output_size=MAX_BUNDLE_BYTES
            )
        except zstandard.ZstdError as exc:
            raise BenchmarkError("invalid zstandard benchmark bundle") from exc
    if bundle.suffix != ".tar":
        raise BenchmarkError("benchmark bundle must end in .tar or .tar.zst")
    return raw


def install_benchmark_bundle(
    bundle_path: str | os.PathLike[str],
    *,
    workspace: str | os.PathLike[str],
) -> InstalledBenchmark:
    """Verify and install a local data-only bundle without unsafe extraction."""

    bundle = _local_regular_path(bundle_path)
    raw = _read_regular_bytes(
        bundle,
        max_bytes=MAX_BUNDLE_BYTES,
        label="benchmark bundle",
    )
    if len(raw) > MAX_BUNDLE_BYTES:
        raise BenchmarkError("benchmark bundle exceeds the M10 byte cap")
    bundle_sha = hashlib.sha256(raw).hexdigest()
    tar_payload = _tar_payload(bundle, raw)
    members: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_payload), mode="r:") as archive:
            infos = archive.getmembers()
            if len(infos) > MAX_BUNDLE_FILES:
                raise BenchmarkError("benchmark bundle has too many files")
            for info in infos:
                relative = _safe_relative(info.name, "tar member")
                if not info.isfile() or info.mode & 0o111:
                    raise BenchmarkError(
                        "benchmark bundle may contain only non-executable regular files"
                    )
                if relative in members:
                    raise BenchmarkError("benchmark bundle has duplicate members")
                stream = archive.extractfile(info)
                if stream is None:
                    raise BenchmarkError("cannot read benchmark tar member")
                data = stream.read(MAX_BUNDLE_BYTES + 1)
                if len(data) != info.size or len(data) > MAX_BUNDLE_BYTES:
                    raise BenchmarkError("benchmark tar member size mismatch")
                members[relative] = data
    except (tarfile.TarError, OSError) as exc:
        raise BenchmarkError(f"invalid benchmark tar: {exc}") from exc
    if "benchmark_manifest.json" not in members:
        raise BenchmarkError("bundle lacks benchmark_manifest.json")

    manifest_record = loads_json(
        members["benchmark_manifest.json"],
        where="bundled benchmark manifest",
        max_bytes=512 * 1024,
    )
    suite_version = manifest_record.get("suite_version") if type(manifest_record) is dict else None
    if type(suite_version) is not str or not _SAFE_COMPONENT.fullmatch(suite_version):
        raise BenchmarkError("bundle suite_version is unsafe")
    declared_files = manifest_record.get("files") if type(manifest_record) is dict else None
    if type(declared_files) is not dict:
        raise BenchmarkError("bundled manifest lacks files inventory")
    if set(members) != {"benchmark_manifest.json", *declared_files.keys()}:
        raise BenchmarkError("bundle members differ from manifest inventory")
    for relative, descriptor in declared_files.items():
        _safe_relative(relative, "bundled file path")
        if type(descriptor) is not dict or set(descriptor) != {"sha256", "bytes"}:
            raise BenchmarkError("invalid bundled file descriptor")
        data = members[relative]
        if (
            descriptor["bytes"] != len(data)
            or descriptor["sha256"] != hashlib.sha256(data).hexdigest()
        ):
            raise BenchmarkError(f"bundled file integrity mismatch: {relative}")
    if "NOTICE.md" not in members or "LICENSE" not in members:
        raise BenchmarkError("bundle lacks NOTICE or LICENSE")

    workspace_root = Path(workspace).expanduser().absolute()
    target_parent = workspace_root / "datasets" / "benchmarks" / "feyncalc"
    target_parent.mkdir(parents=True, exist_ok=True)
    target = target_parent / suite_version
    created_target = False
    try:
        # Reserve the final name with an exclusive mkdir.  This deliberately
        # prefers fail-closed create-only semantics over renaming a directory
        # onto a concurrently-created destination.
        target.mkdir(mode=0o700, exist_ok=False)
        created_target = True
        for relative, data in sorted(members.items()):
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(data)
        installed_manifest = load_benchmark_manifest(
            target / "benchmark_manifest.json"
        )
        verify_manifest_files(installed_manifest)
    except FileExistsError as exc:
        if created_target:
            shutil.rmtree(target, ignore_errors=True)
        raise BenchmarkError(
            f"benchmark installation already exists: {target}"
        ) from exc
    except Exception:
        if created_target:
            shutil.rmtree(target, ignore_errors=True)
        raise
    return InstalledBenchmark(
        root=target,
        suite_version=suite_version,
        bundle_sha256=bundle_sha,
        file_count=len(members),
    )


__all__ = [
    "BENCHMARK_MANIFEST_SCHEMA",
    "BenchmarkCapabilityError",
    "BenchmarkCase",
    "BenchmarkError",
    "BenchmarkManifest",
    "INPUT_STORE_SCHEMA",
    "InstalledBenchmark",
    "MAX_BUNDLE_BYTES",
    "MissingBenchmarkError",
    "REFERENCE_STORE_SCHEMA",
    "ReplayCompletionToken",
    "SealedReferenceStore",
    "build_benchmark_bundle",
    "install_benchmark_bundle",
    "load_benchmark_manifest",
    "load_internal_roots",
    "verify_manifest_files",
]
