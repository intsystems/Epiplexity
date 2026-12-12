"""Measure and join requential milestones declared in a sweep manifest."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from requential_plot import render_figure
from v_information_transfer import LARGE, REPO, SMALL, archive

from episynth.estimators import build
from episynth.estimators.requential import (
    _Learner,
    _projection_schedule,
    _public,
)
from episynth.splits import source_description
from episynth.train import RunConfig, build_generator, resolve_context_table
from episynth.training import build_model, weights_digest, window_nll
from episynth.windows import WindowStream


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def save_pt(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def learner_state(learner: _Learner) -> dict:
    return {
        "raw": learner.raw.state_dict(),
        "ema": learner.ema.state_dict(),
        "optimizer": learner.optimizer.state_dict(),
        "clock": learner.clock,
    }


def restore(learner: _Learner, state: dict) -> None:
    learner.raw.load_state_dict(state["raw"])
    learner.ema.load_state_dict(state["ema"])
    learner.optimizer.load_state_dict(state["optimizer"])
    learner.clock = state["clock"]


def identity_digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def experiment_identity(config: RunConfig, budget: int, estimator, splits: dict) -> dict:
    data_seeds = {name: split.copy() for name, split in splits.items()}
    for name in ("teacher_train", "public_context"):
        data_seeds[name]["n_windows"] = budget
    return {
        "data": config.data.model_dump(mode="json"),
        "budget": budget,
        "init_seed": config.train.init_seed,
        "data_seeds": data_seeds,
        "teacher_sampling_seed": estimator.sampling_seed,
    }


def experiment_id(config: RunConfig, budget: int) -> str:
    estimator = build("requential", **config.estimator_config)
    return identity_digest(
        experiment_identity(config, budget, estimator, estimator._split_ranges(config.train))
    )


def run_directory(root: Path, config: RunConfig) -> Path:
    return root / "runs" / "manifest-v1" / experiment_id(config, config.train.n_windows)


def run_environment(device: str, workers: int) -> dict:
    cuda = torch.device(device).type == "cuda"
    props = torch.cuda.get_device_properties(device) if cuda else None
    diff = subprocess.check_output(
        ["git", "diff", "--binary", "HEAD", "--", "src/episynth", "experiments/episynth/scripts"],
        cwd=REPO,
    )
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "code_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "pytorch": str(torch.__version__),
        "numpy": str(np.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "device": device,
        "device_name": props.name if props else None,
        "device_capability": [props.major, props.minor] if props else None,
        "worker_processes_per_stream": workers,
        "background_threads_per_stream": int(workers == 0),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def corpus_identity(source: dict) -> dict:
    files = {}
    for corpus in source.get("corpora", []):
        path = Path(corpus["path"]) / "series.npy"
        stat = path.stat()
        files[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for component in source.get("components", []):
        files.update(corpus_identity(component))
    return files


def read_milestone(folder: Path, identity: dict, protocol: dict, protocol_id: str) -> dict:
    checkpoint = folder / "student.pt"
    config = protocol["config"]
    try:
        result = json.loads((folder / "measurement.json").read_text())
        key = identity_digest(identity)
        step = result["student_steps"]
        recovery = sum(event["recovery_windows"] for event in result["projections"])
        if (
            result["experiment_id"] != key
            or result["experiment"] != identity
            or result["protocol_sha256"] != protocol_id
            or result["real_windows"] != identity["budget"]
            or result["init_seed"] != identity["init_seed"]
            or result["generator"] != protocol["source"]["name"]
            or result["initial_weights_sha256"] != protocol["initial_weights_sha256"]
            or result["first_seed"] != identity["data_seeds"]["teacher_train"]["first_seed"]
            or type(step) is not int
            or step < 0
            or result["message_count"] != step * config["train"]["batch_size"]
            or result["message_count"] + recovery != identity["budget"]
        ):
            raise ValueError("measurement identity or step mismatch")
        with checkpoint.open("rb") as handle:
            if file_digest(handle) != result["checkpoint_sha256"]:
                raise ValueError("checkpoint digest mismatch")
            handle.seek(0)
            state = torch.load(handle, map_location="cpu", weights_only=True)
        if (
            state["experiment_id"] != key
            or state["protocol_sha256"] != protocol_id
            or state["step"] != step
            or state["model_config"] != config["model"]
            or not state["model"]
            or not state["ema"]
        ):
            raise ValueError("checkpoint identity or step mismatch")
    except Exception as exc:
        raise ValueError(f"invalid milestone checkpoint or measurement at {folder}: {exc}") from exc
    return result


def validate_budgets(config: RunConfig, budgets: list[int]) -> None:
    cfg = config.train
    if (
        cfg.batch_size <= 0
        or not budgets
        or len(set(budgets)) != len(budgets)
        or any(
            type(n) is not int or n <= 0 or n > cfg.n_windows or n % cfg.batch_size for n in budgets
        )
    ):
        raise ValueError("invalid real-window milestones")


def measure(config: RunConfig, out: Path, budgets: list[int], workers: int) -> None:
    """Continue the same protocol across real-window milestones, including
    during recovery.
    """
    import fcntl

    cfg, spec = config.train, config.spec
    if (
        config.estimator != "requential"
        or config.estimator_config.get("mode", "direct") != "direct"
    ):
        raise ValueError("the transfer measurement uses direct EMA-teacher sampling")
    validate_budgets(config, budgets)
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    source = build_generator(config.data, spec.series_length)
    model = build_model(config.model, cfg.init_seed)
    estimator = build("requential", **config.estimator_config)
    splits = estimator._splits(model, source, spec, cfg)
    schedule = _projection_schedule(estimator.projection_steps, cfg.n_steps)
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((out / "fit.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "protocol.json"
        previous = json.loads(manifest.read_text()) if manifest.exists() else None
        if previous is not None and previous.get("version") != 1:
            raise ValueError(f"historical measurement at {out}; use a fresh output directory")
        if previous is None and any(
            p.name not in {"fit.lock", "protocol.tmp.json"} for p in out.iterdir()
        ):
            raise ValueError(f"output directory has artifacts without a protocol: {out}")
        source_info = source_description(source)
        signature = {
            "version": 1,
            "config": config.model_dump(mode="json"),
            "splits": splits,
            "source": source_info,
            "corpus_files": corpus_identity(source_info),
            "initial_weights_sha256": weights_digest(model),
            "estimator": {
                **vars(estimator),
                "public_first_seed": splits["public_context"]["first_seed"],
                "validation_first_seed": splits["projection_validation"]["first_seed"],
                "validation_windows": splits["projection_validation"]["n_windows"],
                "projection_steps": sorted(schedule),
            },
            "environment": run_environment(cfg.device, workers),
        }
        if previous is not None and previous != signature:
            raise ValueError(f"incompatible measurement at {out}")
        if previous is None:
            write_json(manifest, signature)
        protocol_id = identity_digest(signature)
        model_config = signature["config"]["model"]
        identities = {n: experiment_identity(config, n, estimator, splits) for n in budgets}
        pending = set()
        for n, identity in identities.items():
            try:
                read_milestone(out / str(n), identity, signature, protocol_id)
            except ValueError as exc:
                pending.add(n)
                if (out / str(n)).exists():
                    print(f"{exc}; scheduling repair", file=sys.stderr, flush=True)
        if not pending:
            return

        teacher = _Learner(model, spec, cfg, estimator.teacher_ema, teacher=True)
        student = _Learner(model, spec, cfg, estimator.student_ema)
        real_steps, steps, events, active = 0, [], [], None
        last = out / "resume.pt"
        earliest = min(pending)
        snapshots = {
            int(path.parent.name): path
            for path in out.glob("*/resume.pt")
            if path.parent.name.isdigit()
        }

        def read_resume(path: Path, expected: int | None = None) -> dict | None:
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
                step = state["real_steps"]
                if (
                    state["protocol_sha256"] != protocol_id
                    or type(step) is not int
                    or not 0 <= step <= cfg.n_steps
                    or (expected is not None and step * cfg.batch_size != expected)
                    or state["student"]["clock"] != len(state["steps"])
                ):
                    raise ValueError("resume protocol or step mismatch")
                return state
            except Exception as exc:
                print(f"Cannot read {path}: {exc}", file=sys.stderr, flush=True)
                return None

        state = read_resume(snapshots[earliest], expected=earliest) if earliest in snapshots else None
        if state is None and last.exists():
            state = read_resume(last)
            if state is not None and state["real_steps"] * cfg.batch_size > earliest:
                state = None
        for n in sorted(snapshots, reverse=True):
            if n >= earliest:
                continue
            if state is not None and state["real_steps"] * cfg.batch_size >= n:
                break
            candidate = read_resume(snapshots[n], expected=n)
            if candidate is not None:
                state = candidate
                break
        if state is not None:
            restore(teacher, state["teacher"])
            restore(student, state["student"])
            real_steps, steps, events, active = (
                state[k] for k in ("real_steps", "steps", "events", "active")
            )
            del state
        if real_steps * cfg.batch_size < earliest and any(n > earliest for n in snapshots):
            raise ValueError(
                f"cannot repair {earliest} at {out} without its recovery snapshot "
                "because a later milestone already exists"
            )

        target = max(pending)

        def stream(split: str, first_batch: int):
            start = splits[split]["first_seed"]
            return stack.enter_context(
                closing(
                    iter(
                        WindowStream(
                            source,
                            spec,
                            cfg.batch_size,
                            start,
                            target // cfg.batch_size,
                            first_batch=first_batch,
                            workers=workers,
                        )
                    )
                )
            )

        real = stream("teacher_train", real_steps)
        public = stream("public_context", student.clock)
        cached = {}

        @torch.no_grad()
        def evaluate(learner: _Learner, split: str) -> float:
            if split not in cached:
                first, n = (
                    splits[split]["first_seed"],
                    splits[split]["n_windows"],
                )
                batches = WindowStream(
                    source,
                    spec,
                    cfg.eval_batch_size,
                    first,
                    math.ceil(n / cfg.eval_batch_size),
                    workers=workers,
                    seed_limit=first + n,
                )
                cached[split] = [b.to(cfg.device) for b in batches]
            total = torch.zeros((), device=cfg.device, dtype=torch.float64)
            for b in cached[split]:
                total += (
                    window_nll(learner.predict(b), b, spec.patch_size)
                    .double()
                    .sum()
                )
            mean = total.item() / splits[split]["n_windows"]
            if not math.isfinite(mean):
                raise FloatingPointError(
                    f"nonfinite {split} loss at real step {real_steps}"
                )
            return mean

        def publish(n: int) -> None:
            identity = identities[n]
            key = identity_digest(identity)
            folder = out / str(n)
            folder.mkdir(exist_ok=True)
            totals = {
                key: math.fsum(s[key] for s in steps)
                for key in (
                    "estimated_kl_bits",
                    "estimated_overhead_bits",
                    "plugin_expected_length_bound_bits",
                )
            }
            measurement = {
                **totals,
                "experiment": identity,
                "experiment_id": key,
                "protocol_sha256": protocol_id,
                "real_windows": n,
                "first_seed": cfg.first_seed,
                "message_count": student.clock * cfg.batch_size,
                "student_steps": student.clock,
                "estimated_kl_mc_se_bits": math.sqrt(
                    math.fsum(s["conditional_mc_variance_bits2"] for s in steps)
                ),
                "projections": events + ([active] if active else []),
                "heldout_nats_per_window": {
                    key: evaluate(learner, "final_eval")
                    for key, learner in (
                        ("student", student),
                        ("teacher", teacher),
                    )
                },
                "generator": source.name,
                "init_seed": cfg.init_seed,
                "mc_repeats": estimator.mc_repeats,
                "initial_weights_sha256": signature["initial_weights_sha256"],
            }
            save_pt(
                folder / "student.pt",
                {
                    "model": student.raw.state_dict(),
                    "ema": [p.detach().cpu() for p in student.ema.parameters()],
                    "model_config": model_config,
                    "experiment_id": key,
                    "protocol_sha256": protocol_id,
                    "step": student.clock,
                },
            )
            with (folder / "student.pt").open("rb") as handle:
                measurement["checkpoint_sha256"] = file_digest(handle)
            write_json(folder / "measurement.json", measurement)

        if real_steps * cfg.batch_size in pending:
            publish(real_steps * cfg.batch_size)
        t0 = time.monotonic()
        initial_steps = real_steps
        while real_steps * cfg.batch_size < target:
            step = student.clock
            if (
                active is None
                and step in schedule
                and (not events or events[-1]["student_step"] != step)
            ):
                previous = evaluate(teacher, "projection_validation")
                teacher.project(student)
                current = evaluate(teacher, "projection_validation")
                active = {
                    "student_step": step,
                    "message_count": step * cfg.batch_size,
                    "real_windows_before": real_steps * cfg.batch_size,
                    "recovery_windows": 0,
                    "previous_nll": previous,
                    "recovered_nll": current,
                    "complete": current <= previous,
                }
                if active["complete"]:
                    events.append(active)
                    active = None
            if active is None:
                batch = _public(next(public).to(cfg.device))
                synthetic, record, _ = estimator._message_batch(
                    student, teacher, batch, step
                )
                student.update(synthetic, step + 1)
                steps.append(record)
            teacher.update(next(real).to(cfg.device), real_steps + 1)
            real_steps += 1
            if active is not None:
                active["recovery_windows"] += cfg.batch_size
                active["recovered_nll"] = evaluate(
                    teacher, "projection_validation"
                )
                active["complete"] = (
                    active["recovered_nll"] <= active["previous_nll"]
                )
                if active["complete"]:
                    events.append(active)
                    active = None
            n = real_steps * cfg.batch_size
            if (
                real_steps % 50 == 0
                or n in budgets
                or real_steps == initial_steps + 1
            ):
                progress = {
                    "real_windows": n,
                    "student_steps": student.clock,
                    "recovery": active,
                    "real_windows_per_second": round(
                        (real_steps - initial_steps)
                        * cfg.batch_size
                        / (time.monotonic() - t0),
                        1,
                    ),
                }
                write_json(out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            if n in pending or real_steps % 512 == 0:
                path = last
                if n in pending:
                    folder = out / str(n)
                    folder.mkdir(exist_ok=True)
                    path = folder / "resume.pt"
                save_pt(
                    path,
                    {
                        "protocol_sha256": protocol_id,
                        "student": learner_state(student),
                        "teacher": learner_state(teacher),
                        "steps": steps,
                        "real_steps": real_steps,
                        "events": events,
                        "active": active,
                    },
                )
            if n in pending:
                publish(n)


def _resolve_data_paths(data: dict, base: Path) -> None:
    if data.get("corpus"):
        data["corpus"] = [str((base / p).resolve()) for p in data["corpus"]]
    for component in data.get("mixture", []):
        _resolve_data_paths(component, base)


def read_manifest(path: Path) -> dict[str, tuple[RunConfig, list[int]]]:
    plans = {}
    seen = set()
    for entry in json.loads(path.read_text())["runs"]:
        name = entry["name"]
        if not isinstance(name, str) or not name or name in plans:
            raise ValueError(f"invalid or duplicate run name: {name!r}")
        raw = entry["config"]
        base = path.parent
        if isinstance(raw, str):
            config_path = (base / raw).resolve()
            raw = json.loads(config_path.read_text())
            base = config_path.parent
        _resolve_data_paths(raw["data"], base)
        if raw.get("context_table"):
            raw["context_table"] = str((base / raw["context_table"]).resolve())
        config = RunConfig.model_validate(resolve_context_table(raw))
        if (
            config.estimator != "requential"
            or config.estimator_config.get("mode", "direct") != "direct"
        ):
            raise ValueError(f"{name} must use the direct requential estimator")
        budgets = entry["milestones"]
        validate_budgets(config, budgets)
        keys = {experiment_id(config, n) for n in {*budgets, config.train.n_windows}}
        if seen & keys:
            raise ValueError(f"duplicate experiment or trajectory in manifest: {name}")
        seen.update(keys)
        plans[name] = (config, sorted(budgets))
    if not plans:
        raise ValueError("empty experiment manifest")
    return plans


def fit(
    root: Path, manifest: Path, *, workers: int, name: str | None = None, through: int | None = None
) -> None:
    plans = read_manifest(manifest)
    if name is not None and name not in plans:
        raise ValueError(f"unknown run {name!r} in {manifest}")
    for run, (config, budgets) in plans.items():
        if name is not None and run != name:
            continue
        selected = [n for n in budgets if through is None or n <= through]
        if selected:
            measure(config, run_directory(root, config), selected, workers)


def join(root: Path, manifest: Path, metrics: list[dict]) -> list[dict]:
    by_id = {}
    for row in metrics:
        key = row["experiment_id"]
        if key in by_id:
            raise ValueError(f"duplicate downstream metric for {key}")
        by_id[key] = row
    rows = []
    for name, (config, budgets) in read_manifest(manifest).items():
        out = run_directory(root, config)
        protocol = json.loads((out / "protocol.json").read_text())
        estimator = build("requential", **config.estimator_config)
        splits = estimator._split_ranges(config.train)
        if (
            protocol["version"] != 1
            or protocol["config"] != config.model_dump(mode="json")
            or protocol["splits"] != splits
        ):
            raise ValueError(f"manifest config does not match the saved protocol at {out}")
        protocol_id = identity_digest(protocol)
        for n in budgets:
            identity = experiment_identity(config, n, estimator, splits)
            key = identity_digest(identity)
            if key not in by_id:
                raise ValueError(f"missing downstream metric for {name} at {n} windows ({key})")
            metric = by_id.pop(key)
            folder = out / str(n)
            result = read_milestone(
                folder,
                identity,
                protocol,
                protocol_id,
            )
            if metric["checkpoint_sha256"] != result["checkpoint_sha256"]:
                raise ValueError(f"downstream checkpoint does not match {folder}")
            crps = float(metric["crps_geo"])
            if not math.isfinite(crps) or crps <= 0:
                raise ValueError(f"invalid CRPS ratio for {key}")
            rows.append(
                {
                    "run": name,
                    "generator": result["generator"],
                    "init_seed": result["init_seed"],
                    "n_windows": n,
                    "experiment_id": key,
                    "checkpoint_sha256": result["checkpoint_sha256"],
                    "crps_geo": crps,
                    **measurement_columns(result),
                    "measurement": str((folder / "measurement.json").relative_to(root)),
                }
            )
    if by_id:
        raise ValueError(f"unexpected downstream metric IDs: {', '.join(by_id)}")
    return rows


def measurement_columns(result: dict) -> dict:
    return {
        **{
            key: result[key]
            for key in (
                "estimated_kl_bits",
                "estimated_kl_mc_se_bits",
                "estimated_overhead_bits",
                "plugin_expected_length_bound_bits",
                "student_steps",
                "message_count",
            )
        },
        "recovery_windows": sum(event["recovery_windows"] for event in result["projections"]),
    }


def plot(
    root: Path, through: int = LARGE, *, partial: bool = False, output: Path | None = None
) -> None:
    rows = []
    for archived in archive():
        if int(archived["n_windows"]) > through:
            continue
        generator = archived["generator"]
        seed = int(archived["init_seed"])
        budget = int(archived["n_windows"])
        name = archived["run"]
        if int(archived["series"]) == 1 and generator != "kernelsynth":
            name = f"s2_{generator}" + (f"_seed{seed}" if seed else "")
        path = root / "runs" / name / str(budget) / "measurement.json"
        if partial and not path.is_file():
            continue
        result = json.loads(path.read_text())
        if (
            result["generator"],
            result["init_seed"],
            result["real_windows"],
        ) != (
            generator,
            seed,
            budget,
        ):
            raise ValueError(f"measurement does not match the archive at {path}")
        try:
            state = torch.load(path.with_name("student.pt"), map_location="cpu", weights_only=True)
            protocol = path.parents[1] / "protocol.json"
            if (
                state["step"] != result["student_steps"]
                or not state["model"]
                or not state["ema"]
                or (
                    protocol.exists()
                    and state["model_config"] != json.loads(protocol.read_text())["config"]["model"]
                )
            ):
                raise ValueError("checkpoint model or student step mismatch")
        except Exception as exc:
            raise ValueError(f"invalid historical student checkpoint at {path.parent}: {exc}") from exc
        recovery = sum(e["recovery_windows"] for e in result["projections"])
        if result["message_count"] + recovery != budget:
            raise ValueError(f"inconsistent coding and recovery counts at {path}")
        row = {
            k: archived[k]
            for k in (
                "series",
                "run",
                "generator",
                "init_seed",
                "n_windows",
                "crps_geo",
            )
        }
        row.update(measurement_columns(result), measurement=str(path.relative_to(root)))
        rows.append(row)
    if rows:
        render(
            rows,
            output or (root / "results/progress" if partial else root / "results"),
            legacy=True,
        )


def render(rows: list[dict], out: Path, *, legacy: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    name = "requential_vs_crps"
    if legacy and {int(r["n_windows"]) for r in rows} == {SMALL}:
        name += "_2m"
    stem = out / name
    if any(stem.with_suffix(ext).exists() for ext in (".csv", ".png", ".pdf")):
        raise FileExistsError(f"results already exist at {stem}; choose a fresh --output directory")
    render_figure(rows, stem)
    with stem.with_suffix(".csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", help="Run a named trajectory from the manifest")
    action.add_argument(
        "--all", action="store_true", help="Run all manifest trajectories sequentially"
    )
    action.add_argument("--plot", action="store_true")
    parser.add_argument("--metrics", type=Path, help="Downstream metric CSV for a manifest plot")
    parser.add_argument("--output", type=Path, help="Directory for a new plot and CSV")
    parser.add_argument("--through", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.plot:
        if args.manifest is None:
            plot(root, args.through or LARGE, output=args.output)
        else:
            if args.metrics is None or args.through is not None:
                parser.error("manifest plots require --metrics and all declared milestones")
            with args.metrics.open(newline="") as handle:
                rows = join(root, args.manifest, list(csv.DictReader(handle)))
            render(rows, args.output or root / "manifest-results")
    else:
        if os.name != "posix":
            parser.error("Requential sweep fits require POSIX file locking")
        if args.manifest is None:
            parser.error("--run and --all require --manifest")
        fit(root, args.manifest, name=args.run, through=args.through, workers=args.workers)


if __name__ == "__main__":
    main()
