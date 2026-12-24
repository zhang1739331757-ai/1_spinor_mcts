"""Command-line interface for spinor-simplify."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from spinor_simplify.config import (
    PACKAGE_DIR,
    get_default_models_dir,
    list_presets,
    load_config,
    load_preset,
)
from spinor_simplify.core.dag import compact_text, profile_dag
from spinor_simplify.core.io import parse_packet
from spinor_simplify.core.packet import load_packet
from spinor_simplify.search.device import device_diagnostics
from spinor_simplify.search.gnn_models import verify_registry
from spinor_simplify.solver import Simplifier
from spinor_simplify.training.bridge_curriculum import BridgeCurriculumConfig, build_bridge_curriculum
from spinor_simplify.training.synthetic_curriculum import SyntheticCurriculumConfig, build_synthetic_curriculum
from spinor_simplify.training.trainer import TrainingConfig, train_position_model
from spinor_simplify.verifier.domain import audit_sealed_run
from spinor_simplify.verifier.sandbox import SandboxUnsupportedError, run_in_sandbox


def _format_relations(labels: list[str], relations: list[list[Any]]) -> list[str]:
    formatted: list[str] = []
    for row in relations:
        parts: list[str] = []
        for lbl, coeff in zip(labels, row):
            s = str(coeff).strip()
            if s in ("0", "0/1"):
                continue
            if not parts:
                if s == "1":
                    parts.append(f"p({lbl})")
                elif s == "-1":
                    parts.append(f"-p({lbl})")
                else:
                    parts.append(f"{s}*p({lbl})")
            else:
                if s == "1":
                    parts.append(f"+ p({lbl})")
                elif s == "-1":
                    parts.append(f"- p({lbl})")
                elif s.startswith("-"):
                    parts.append(f"- {s[1:]}*p({lbl})")
                else:
                    parts.append(f"+ {s}*p({lbl})")
        formatted.append((" ".join(parts) if parts else "0") + " = 0")
    return formatted


def _truncate_text(text: str, max_chars: int, full: bool) -> tuple[str, bool]:
    if full or max_chars <= 0 or len(text) <= max_chars:
        return text, False
    return text[:max_chars] + f" ... [truncated, total {len(text)} chars; pass --full to show all]", True


def _cmd_inspect(args: argparse.Namespace) -> int:
    import time

    sources_given = sum(bool(x) for x in (args.target, args.result, args.input, args.expr))
    if sources_given > 1:
        raise SystemExit(
            "Error: provide only one inspect source (positional target, --result, --input, or --expr)."
        )
    if args.labels and not args.expr:
        raise SystemExit("Error: --labels applies only to inline --expr inputs.")

    target = args.target
    result_dir: Path | None = Path(args.result) if args.result else None
    input_path: Path | None = Path(args.input) if args.input else None

    if target:
        p = Path(target)
        if p.is_dir() and (p / "SEALED.json").is_file():
            result_dir = p
        elif p.is_file() and p.name == "SEALED.json":
            result_dir = p.parent
        else:
            input_path = p

    if result_dir is not None:
        seal_file = result_dir / "SEALED.json"
        if not seal_file.is_file():
            raise SystemExit(f"Error: SEALED.json not found in {result_dir}")
        seal_bytes = seal_file.read_bytes()
        current_seal_sha = hashlib.sha256(seal_bytes).hexdigest()
        sealed = json.loads(seal_bytes.decode("utf-8"))
        path_file = result_dir / "SELECTED_PATH.json.gz"
        current_path_sha = (
            hashlib.sha256(path_file.read_bytes()).hexdigest() if path_file.is_file() else None
        )
        expected_path_sha = sealed.get("selected_path_sha256")
        path_matches_seal = bool(
            current_path_sha is not None and expected_path_sha is not None and current_path_sha == expected_path_sha
        )
        audit_file = result_dir / "PATH_AUDIT.json"
        raw_audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.is_file() else None
        audit_matches_seal = bool(
            raw_audit is not None
            and raw_audit.get("seal_sha256") == current_seal_sha
            and (raw_audit.get("path_sha256") is None or raw_audit.get("path_sha256") == current_path_sha)
        )
        audit = raw_audit if (audit_matches_seal and path_matches_seal) else None
        if not path_matches_seal:
            audit_status = "path_file_mismatch"
        elif audit is not None and audit.get("accepted"):
            audit_status = "verified"
        elif raw_audit is not None and not audit_matches_seal:
            audit_status = "stale_audit_mismatch"
        else:
            audit_status = "unverified"
        attr = sealed.get("attribution", {})
        ep_text = str(sealed.get("endpoint_text", ""))
        preview, truncated = _truncate_text(ep_text, args.max_chars, args.full)
        payload: dict[str, Any] = {
            "kind": "sealed_result",
            "result_dir": str(result_dir.resolve()),
            "preset": sealed.get("config", {}).get("name"),
            "termination": sealed.get("termination"),
            "source": attr.get("source"),
            "after_preprocess": attr.get("after_preprocess"),
            "after_direct": attr.get("after_direct"),
            "endpoint": attr.get("endpoint"),
            "gains": attr.get("gains"),
            "search_attribution": attr.get("search_attribution"),
            "solve_seconds": sealed.get("solve_seconds"),
            "verify_seconds": sealed.get("verify_seconds"),
            "audit_status": audit_status,
            "verified_common_domain": audit.get("exact_common_domain_nonempty") if audit else None,
            "audit_accepted": audit.get("accepted") if audit else None,
            "source_binding": sealed.get("source_binding"),
            "endpoint_text": ep_text if args.full else preview,
            "expression_truncated": truncated,
            "expression_chars": len(ep_text),
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        src = payload["source"] or {}
        pre = payload["after_preprocess"] or {}
        drc = payload["after_direct"] or {}
        end = payload["endpoint"] or {}
        sa = payload["search_attribution"] or {}
        print(f"=== Sealed Result: {result_dir} ===")
        print(f"Preset          : {payload['preset']}")
        print(f"Termination     : {payload['termination']}")
        print(f"Source          : T={src.get('T')}, C={src.get('C')}")
        print(f"After preprocess: T={pre.get('T')}, C={pre.get('C')}")
        print(f"After direct    : T={drc.get('T')}, C={drc.get('C')}")
        print(f"Final endpoint  : T={end.get('T')}, C={end.get('C')}")
        print(
            f"Search          : mode={sa.get('mode')}, status={sa.get('search_status')}, "
            f"rounds={sa.get('rounds_executed')}, visits={sa.get('search_visits')}, "
            f"real_gnn_forwards={sa.get('real_gnn_forwards')}, total_steps={sa.get('total_path_steps')}"
        )
        print(
            f"Timing          : solve={payload['solve_seconds']:.3f}s, verify={payload['verify_seconds']:.3f}s"
            if isinstance(payload["solve_seconds"], (int, float))
            and isinstance(payload["verify_seconds"], (int, float))
            else f"Timing          : elapsed={sealed.get('search_elapsed')}s"
        )
        print(
            f"Last audit      : status={payload['audit_status']}, accepted={payload['audit_accepted']}, "
            f"exact_common_domain_nonempty={payload['verified_common_domain']} (run `verify` to re-check)"
        )
        print(f"Endpoint expr ({len(ep_text)} chars):")
        print(preview)
        return 0

    if args.expr:
        labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
        packet = parse_packet(args.expr, labels=labels)
        source_label = "<inline --expr>"
    elif input_path is not None:
        packet = load_packet(input_path)
        source_label = str(input_path)
    else:
        raise SystemExit("Provide a packet path / sealed result dir, --input <file>, --result <dir>, or --expr '<expr>'")

    dag = packet.source_dag
    deadline = time.monotonic() + max(0.5, float(args.metric_seconds))
    prof = profile_dag(dag, deadline=deadline)
    labels_list = list(prof.get("labels", []))
    rels = dag.record.get("relations", [])
    rel_strings = _format_relations(labels_list, rels)
    expr_text = compact_text(dag)
    preview, truncated = _truncate_text(expr_text, args.max_chars, args.full)

    payload = {
        "kind": "source_packet",
        "source": source_label,
        "target_blind_sanitized": True,
        "source_dag_digest": dag.digest,
        "source_canonical_packet_sha256": packet.canonical_packet_sha256,
        "n_labels": prof["n_labels"],
        "labels": labels_list,
        "n_relations": prof["n_relations"],
        "momentum_relations": rel_strings,
        "parameters": prof.get("parameters", []),
        "source_nonzero_guard_count": len(packet.source_nonzero_guards),
        "dag_nodes": prof["dag_nodes"],
        "T": prof["T"],
        "C": prof["C"],
        "metric_status": prof.get("metric_status"),
        "exact_denominator_groups": prof.get("exact_denominator_groups"),
        "composite_groups": prof.get("composite_groups"),
        "has_topology": packet.topology is not None,
        "expression": expr_text if args.full else preview,
        "expression_truncated": truncated,
        "expression_chars": len(expr_text),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    print(f"=== Amplitude Packet (Target-Blind): {source_label} ===")
    print(f"Labels ({prof['n_labels']})      : {', '.join(labels_list)}")
    print(f"Relations ({prof['n_relations']})   :")
    for idx, r in enumerate(rel_strings, 1):
        print(f"  [{idx}] {r}")
    if payload["parameters"]:
        print(f"Parameters      : {', '.join(payload['parameters'])}")
    print(
        f"Complexity      : T={prof['T']} ({prof.get('metric_status')}), C={prof['C']}, "
        f"DAG nodes={prof['dag_nodes']}, nonzero guards={len(packet.source_nonzero_guards)}"
    )
    if prof.get("exact_denominator_groups") is not None:
        print(
            f"Denom groups    : total={prof['exact_denominator_groups']}, "
            f"composite={prof['composite_groups']}"
        )
    print(f"DAG digest      : {dag.digest}")
    print(f"Expression ({len(expr_text)} chars):")
    print(preview)
    return 0


def _cmd_list_presets(_args: argparse.Namespace) -> int:
    presets = list_presets()
    print(json.dumps(presets, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    registry = verify_registry()
    all_models_verified = bool(registry) and all(bool(entry.get("verified")) for entry in registry.values())
    info = {
        "diagnostics": device_diagnostics(),
        "presets": sorted(list_presets().keys()),
        "models_registry": registry,
        "all_models_verified": all_models_verified,
    }
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0 if all_models_verified else 1


def _cmd_simplify(args: argparse.Namespace) -> int:
    if args.expr and args.input:
        raise SystemExit("Error: --input and --expr are mutually exclusive; provide exactly one.")
    if not args.expr and not args.input:
        raise SystemExit("Error: provide either --input <packet.json[.gz]> or --expr '<spinor expression>'.")
    if args.input and args.labels:
        raise SystemExit(
            "Error: --labels applies only to inline --expr inputs (JSON packets already declare their labels and relations)."
        )
    if args.sandbox:
        if not args.input or not args.output:
            raise SystemExit("Error: --sandbox requires both --input <json> and --output <dir>.")
        inner_args = [
            "simplify",
            "--input",
            str(Path(args.input).resolve()),
            "--output",
            str(Path(args.output).resolve()),
            "--preset",
            args.preset,
        ]
        if args.config:
            inner_args += ["--config", str(Path(args.config).resolve())]
        if args.model_dir:
            inner_args += ["--model-dir", str(Path(args.model_dir).resolve())]
        if args.device:
            inner_args += ["--device", args.device]
        if args.total_seconds is not None:
            inner_args += ["--total-seconds", str(args.total_seconds)]
        if args.max_rounds is not None:
            inner_args += ["--max-rounds", str(args.max_rounds)]
        if args.root_visits is not None:
            inner_args += ["--root-visits", str(args.root_visits)]
        if args.horizon is not None:
            inner_args += ["--horizon", str(args.horizon)]
        if args.search_mode is not None:
            inner_args += ["--search-mode", args.search_mode]
        if args.round_seconds is not None:
            inner_args += ["--round-seconds", str(args.round_seconds)]
        if args.tool_calls is not None:
            inner_args += ["--tool-calls", str(args.tool_calls)]
        if args.seed is not None:
            inner_args += ["--seed", str(args.seed)]
        if args.no_search:
            inner_args.append("--no-search")
        if args.no_exact_chart:
            inner_args.append("--no-exact-chart")
        if args.root_temp is not None:
            inner_args += ["--root-temp", str(args.root_temp)]
        if args.dirichlet_alpha is not None:
            inner_args += ["--dirichlet-alpha", str(args.dirichlet_alpha)]
        if args.dirichlet_epsilon is not None:
            inner_args += ["--dirichlet-epsilon", str(args.dirichlet_epsilon)]
        if args.consistent_value is not None:
            inner_args += ["--consistent-value" if args.consistent_value else "--no-consistent-value"]
        if args.gpu_worker_python:
            inner_args += ["--gpu-worker-python", args.gpu_worker_python]
        if args.no_verify:
            inner_args.append("--no-verify")

        pkg_parent = str(PACKAGE_DIR.parent.resolve())
        bootstrap = (
            f"import sys; sys.path.insert(0, {pkg_parent!r}); "
            f"from spinor_simplify.cli import main; raise SystemExit(main({inner_args!r}))"
        )
        inner = [sys.executable, "-I", "-B", "-c", bootstrap]

        reads: list[Path] = [PACKAGE_DIR.parent.resolve(), Path(args.input).resolve()]
        if args.config:
            reads.append(Path(args.config).resolve())
        if args.model_dir:
            reads.append(Path(args.model_dir).resolve())
        else:
            default_models = get_default_models_dir()
            if default_models.exists():
                reads.append(default_models.resolve())

        res = run_in_sandbox(
            inner,
            read_paths=reads,
            write_dir=args.output,
            deny_probes=args.deny_probe or [],
            timeout_seconds=(args.total_seconds or 400.0) + 60.0,
            allow_gpu=bool(args.device and args.device.lower().startswith(("cuda", "rocm"))),
        )
        print(res["stdout"], end="")
        return 0

    cfg = load_config(args.config) if args.config else load_preset(args.preset)
    cfg = cfg.with_budget(
        total_seconds=args.total_seconds,
        max_rounds=args.max_rounds,
        root_visits_per_round=args.root_visits,
        horizon=args.horizon,
        tool_calls_per_round=args.tool_calls,
        round_seconds=args.round_seconds,
        search_mode=args.search_mode,
        search_enabled=(False if args.no_search else None),
        allow_exact_chart=(False if args.no_exact_chart else None),
        model_dir=args.model_dir,
        device=args.device,
        seed=args.seed,
        root_prior_temperature=args.root_temp,
        root_dirichlet_alpha=args.dirichlet_alpha,
        root_dirichlet_epsilon=args.dirichlet_epsilon,
        consistent_tree_value=args.consistent_value,
        gpu_worker_python=args.gpu_worker_python,
    )
    solver = Simplifier(cfg)
    if args.expr:
        labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
        packet = parse_packet(args.expr, labels=labels)
    elif args.input:
        packet = load_packet(args.input)
    else:
        raise SystemExit("Provide either --input <packet.json[.gz]> or --expr '<spinor expression>'")

    result = solver.simplify(packet, output_dir=args.output, verify=(False if args.no_verify else None))
    sa = result.attribution["search_attribution"]
    summary: dict[str, Any] = {
        "termination": result.attribution["termination_status"],
        "source": result.attribution["source"],
        "after_preprocess": result.attribution["after_preprocess"],
        "after_direct": result.attribution["after_direct"],
        "endpoint": result.attribution["endpoint"],
        "search_status": sa["search_status"],
        "search_visits": sa["search_visits"],
        "real_gnn_forwards": sa["real_gnn_forwards"],
        "selected_steps": len(result.stages),
        "elapsed_seconds": round(result.elapsed_seconds, 3),
        "verified_common_domain": result.audit["exact_common_domain_nonempty"] if result.audit else None,
        "endpoint_text": result.endpoint_text,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    receipt = audit_sealed_run(args.work_dir, args.source, seconds=args.seconds)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


def _cmd_generate_curriculum(args: argparse.Namespace) -> int:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    levels = tuple(int(x) for x in args.levels.split(","))
    result: dict[str, Any] = {}
    syn_dir = out / "synthetic" if args.kind == "both" else out
    if args.kind in ("synthetic", "both"):
        syn_cfg = SyntheticCurriculumConfig(
            seed=args.seed,
            levels=levels,
            train_per_level=args.train_per_level,
            calibration_per_level=args.cal_per_level,
            include_parameters=args.include_parameters,
        )
        result["synthetic"] = build_synthetic_curriculum(syn_dir, syn_cfg)
    if args.kind in ("bridge", "both"):
        src_jsonl = Path(args.source_jsonl) if args.source_jsonl else (syn_dir / "synthetic_curriculum.jsonl")
        bridge_dir = out / "bridge" if args.kind == "both" else out
        b_cfg = BridgeCurriculumConfig(
            seed=args.seed,
            candidates_per_state=args.candidates,
            tool_seconds=args.tool_seconds,
            allow_exact_chart=args.allow_exact_chart,
        )
        result["bridge"] = build_bridge_curriculum(
            src_jsonl,
            bridge_dir,
            config=b_cfg,
            max_states=args.max_states,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    t_cfg = TrainingConfig(
        model_seed=args.seed,
        width=args.width,
        policy_epochs=args.policy_epochs,
        value_epochs=args.value_epochs,
        policy_lr=args.policy_lr,
        value_lr=args.value_lr,
        curriculum_level_schedule=not args.no_schedule,
        device=args.device,
    )
    report = train_position_model(args.dataset, args.output, config=t_cfg)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_preprocess_list_cut(args: argparse.Namespace) -> int:
    from spinor_simplify.preprocess.list_cut import command
    try:
        return command(args)
    except (TimeoutError, RuntimeError, ArithmeticError, FileExistsError) as exc:
        raise ValueError(f"Known-cut verification did not complete ({exc})") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spinor-simplify",
        description="Target-blind spinor-helicity simplifier: preprocessing -> exact algebra -> GNN-MCTS bridge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fmt = argparse.ArgumentDefaultsHelpFormatter
    p_cut = sub.add_parser(
        "preprocess-list-cut",
        help="Reproduce a registered historical N=4 cut only",
        description="Known-input cut preprocessing, separate from blind solving and training.",
    )
    p_cut.add_argument("--input", type=Path, required=True, help="Complete original source packet")
    dest = p_cut.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path, help="New directory for the expression and exact evidence")
    dest.add_argument("--verify", type=Path, help="Replay and compare a completed directory")
    p_cut.set_defaults(func=_cmd_preprocess_list_cut)

    p_presets = sub.add_parser("list-presets", help="List built-in preset configurations", formatter_class=fmt)
    p_presets.set_defaults(func=_cmd_list_presets)

    p_doc = sub.add_parser("doctor", help="Check platform, PyTorch accelerators (CPU/CUDA/ROCm/MPS), FLINT, and models", formatter_class=fmt)
    p_doc.set_defaults(func=_cmd_doctor)

    p_ins = sub.add_parser("inspect", help="Inspect a target-blind amplitude packet, expression string, or sealed result directory", formatter_class=fmt)
    p_ins.add_argument("target", nargs="?", type=str, help="Optional path to input .json/.json.gz packet or sealed output directory")
    p_ins.add_argument("--input", type=str, help="Path to source-only .json or .json.gz amplitude packet")
    p_ins.add_argument("--result", type=str, help="Path to sealed output directory containing SEALED.json")
    p_ins.add_argument("--expr", type=str, help="Human-readable spinor expression string")
    p_ins.add_argument("--labels", type=str, help="Comma-separated particle labels when using --expr")
    p_ins.add_argument("--max-chars", type=int, default=600, help="Maximum expression characters to print")
    p_ins.add_argument("--full", action="store_true", help="Print the full spinor expression without truncation")
    p_ins.add_argument("--metric-seconds", type=float, default=5.0, help="Deadline in seconds for exact term counting")
    p_ins.add_argument("--json", action="store_true", help="Output structured JSON instead of human-readable summary")
    p_ins.set_defaults(func=_cmd_inspect)

    p_sim = sub.add_parser("simplify", help="Simplify an unknown spinor amplitude JSON packet or expression string", formatter_class=fmt)
    p_sim.add_argument("--input", type=str, help="Path to source-only .json or .json.gz packet")
    p_sim.add_argument("--expr", type=str, help="Human-readable spinor expression string")
    p_sim.add_argument("--labels", type=str, help="Comma-separated particle labels when using --expr")
    p_sim.add_argument("--preset", type=str, default="cascade_gnn_default", help="Named preset")
    p_sim.add_argument("--config", type=str, help="Explicit JSON config file overriding --preset")
    p_sim.add_argument("--model-dir", type=str, help="Directory containing position_whole.pt checkpoint")
    p_sim.add_argument("--device", type=str, default=None, help="Accelerator device: auto | auto_gpu | cpu | cuda | rocm | mps")
    p_sim.add_argument("--output", type=str, help="Directory to write SEALED.json, SELECTED_PATH.json.gz, ATTRIBUTION.json, PATH_AUDIT.json (and ROUNDS.jsonl when search runs)")
    p_sim.add_argument("--total-seconds", type=float, help="Override total wall-clock budget (seconds)")
    p_sim.add_argument("--max-rounds", type=int, help="Override MCTS rounds")
    p_sim.add_argument("--root-visits", type=int, help="Override MCTS root visits per round")
    p_sim.add_argument("--horizon", type=int, help="Override MCTS rollout horizon")
    p_sim.add_argument("--tool-calls", type=int, help="Override direct tool call budget per round")
    p_sim.add_argument("--round-seconds", type=float, help="Override per-round search time cap")
    p_sim.add_argument("--search-mode", choices=("learned", "uniform", "heuristic"), help="Override MCTS policy/value mode")
    p_sim.add_argument("--seed", type=int, help="Override RNG seed")
    p_sim.add_argument("--root-temp", type=float, default=None, help="Override AlphaZero root prior temperature (e.g. 1.5)")
    p_sim.add_argument("--dirichlet-alpha", type=float, default=None, help="Override AlphaZero root Dirichlet alpha (e.g. 0.3)")
    p_sim.add_argument("--dirichlet-epsilon", type=float, default=None, help="Override AlphaZero root Dirichlet mix epsilon (e.g. 0.25)")
    p_sim.add_argument("--consistent-value", dest="consistent_value", action="store_true", default=None, help="Use consistent root-horizon value evaluation inside MCTS")
    p_sim.add_argument("--no-consistent-value", dest="consistent_value", action="store_false", help="Disable consistent root-horizon value evaluation")
    p_sim.add_argument("--gpu-worker-python", type=str, default=None, help="Optional Linux CUDA Python path for cross-interpreter GPU inference worker")
    p_sim.add_argument("--no-search", action="store_true", help="Disable Stage 3 GNN-MCTS")
    p_sim.add_argument("--no-exact-chart", action="store_true", help="Disable Stage 2 exact_chart")
    p_sim.add_argument("--no-verify", action="store_true", help="Skip immediate symbolic replay & domain audit")
    p_sim.add_argument("--sandbox", action="store_true", help="Run inside Linux unshare -Un + Landlock + seccomp sandbox")
    p_sim.add_argument("--deny-probe", action="append", help="Path to negatively probe inside sandbox")
    p_sim.set_defaults(func=_cmd_simplify)

    p_ver = sub.add_parser("verify", help="Independently replay and verify a sealed output directory", formatter_class=fmt)
    p_ver.add_argument("work_dir", type=str, help="Sealed output directory containing SEALED.json & SELECTED_PATH.json.gz")
    p_ver.add_argument("source", type=str, help="Original source JSON / JSON.GZ packet")
    p_ver.add_argument("--seconds", type=float, default=90.0, help="Replay deadline in seconds")
    p_ver.set_defaults(func=_cmd_verify)

    p_cur = sub.add_parser("generate-curriculum", help="Generate synthetic and/or forward-certified bridge curricula", formatter_class=fmt)
    p_cur.add_argument("--kind", choices=("synthetic", "bridge", "both"), default="both", help="Curriculum kind to generate")
    p_cur.add_argument("--output", type=str, required=True, help="Output directory")
    p_cur.add_argument("--source-jsonl", type=str, help="Existing synthetic_curriculum.jsonl when --kind bridge")
    p_cur.add_argument("--levels", type=str, default="1,2,3", help="Comma-separated curriculum levels (1..4)")
    p_cur.add_argument("--train-per-level", type=int, default=16, help="Training states per curriculum level")
    p_cur.add_argument("--cal-per-level", type=int, default=6, help="Calibration states per curriculum level")
    p_cur.add_argument("--include-parameters", action="store_true", help="Include parametric curriculum states")
    p_cur.add_argument("--candidates", type=int, default=8, help="Bridge candidate actions per state")
    p_cur.add_argument("--tool-seconds", type=float, default=0.8, help="Direct tool budget per candidate probe (seconds)")
    p_cur.add_argument("--allow-exact-chart", action="store_true", help="Allow exact_chart during bridge candidate probing")
    p_cur.add_argument("--max-states", type=int, help="Optional cap on number of bridge states probed")
    p_cur.add_argument("--seed", type=int, default=20261130, help="Random seed")
    p_cur.set_defaults(func=_cmd_generate_curriculum)

    p_tr = sub.add_parser("train", help="Train PositionModel from a certified bridge_curriculum.jsonl", formatter_class=fmt)
    p_tr.add_argument("--dataset", type=str, required=True, help="Path to bridge_curriculum.jsonl")
    p_tr.add_argument("--output", type=str, required=True, help="Output directory for checkpoint & TRAINING.json")
    p_tr.add_argument("--width", type=int, default=32, help="Hidden embedding width")
    p_tr.add_argument("--policy-epochs", type=int, default=12, help="Policy training epochs")
    p_tr.add_argument("--value-epochs", type=int, default=8, help="Value training epochs")
    p_tr.add_argument("--policy-lr", type=float, default=0.002, help="Policy learning rate")
    p_tr.add_argument("--value-lr", type=float, default=0.003, help="Value learning rate")
    p_tr.add_argument("--device", type=str, default="auto", help="Training device: auto | cpu | cuda | rocm | mps")
    p_tr.add_argument("--seed", type=int, default=20261130, help="Random seed")
    p_tr.add_argument("--no-schedule", action="store_true", help="Disable progressive curriculum-level schedule")
    p_tr.set_defaults(func=_cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, SandboxUnsupportedError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
