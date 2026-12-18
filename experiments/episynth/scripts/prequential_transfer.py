"""Run independent prequential budgets and score the same EMA checkpoints."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from statistics import geometric_mean

import numpy as np
import torch
from requential_transfer import (
    corpus_identity,
    file_digest,
    identity_digest,
    run_environment,
    write_json,
)
from v_information_transfer import LARGE, NAMES, REPO, SMALL

from episynth.analysis import run_area
from episynth.evaluation.forecasters import MoiraiForecaster
from episynth.evaluation.gift_eval import SHORT_CONFIGS, GiftDataset
from episynth.evaluation.run import evaluate_config
from episynth.splits import source_description
from episynth.train import RunConfig, build_generator, check_seed_ranges
from episynth.training import Trainer, build_model, weights_digest

ARCHIVE = REPO / "experiments/episynth"
SEEDS = (0, 1, 2)
BUDGETS = (SMALL, LARGE)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle)


def code_version() -> dict:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=REPO)

    scope = (
        "--",
        "src/episynth",
        "experiments/episynth/scripts/prequential_transfer.py",
        "experiments/episynth/scripts/prequential_queue.py",
        "tests/episynth",
    )
    changes = hashlib.sha256(git("diff", "--binary", "HEAD", *scope))
    for name in sorted(
        git("ls-files", "--others", "--exclude-standard", "-z", *scope).split(b"\0")
    ):
        if name:
            changes.update(name + b"\0" + sha(REPO / os.fsdecode(name)).encode())
    return {
        "git_commit": git("rev-parse", "HEAD").decode().strip(),
        "changes_sha256": changes.hexdigest(),
    }


def key(row: dict) -> tuple[str, int, int]:
    return row["generator"], row["budget"], row["init_seed"]


def unique(rows: list[dict]) -> dict:
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate measurement")
    return indexed


def entry(cfg: RunConfig, version: dict, evaluation: dict, initial: str) -> dict:
    source = build_generator(cfg.data, cfg.spec.series_length)
    check_seed_ranges(source, cfg.train)
    desc = source_description(source)
    t = cfg.train
    row = dict(
        generator=source.name,
        budget=t.n_windows,
        init_seed=t.init_seed,
        config=cfg.model_dump(mode="json"),
        source=desc,
        corpus=corpus_identity(desc),
        initial_weights_sha256=initial,
        code=version,
        evaluation=evaluation,
        data_seeds={
            "train": [t.first_seed, t.first_seed + t.n_windows],
            "heldout": [t.heldout_first_seed, t.heldout_first_seed + t.heldout_windows],
            "validation": None,
            "length_crop_dequantization_streams": [0, 1, 2],
        },
        runtime_seed=0,
        variants=["ema", "raw"],
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(),
    )
    return {**row, "experiment_id": identity_digest(row)}


def prepare(root: Path) -> None:
    base = root.parents[1]
    req = base / "experiments/requential-production-20261211"
    ref = unique([{**r, "budget": r["real_windows"]} for r in read(req / "milestones.json")])
    version = code_version()
    baseline = read(root / "checks/baseline.json")
    if len(baseline) != len(SHORT_CONFIGS) or {r["name"] for r in baseline} != set(SHORT_CONFIGS):
        raise ValueError("wrong task panel")
    data = base / "datasets/gift-eval-30841734"
    files = {str(f.relative_to(data)): sha(f) for f in sorted(data.rglob("*.arrow"))}
    expected = {
        r["path"]: r["lfs"]["oid"]
        for r in read(root / "checks/tree.json")
        if r["path"].endswith(".arrow") and str(Path(r["path"]).parent) in SHORT_CONFIGS
    }
    if files != expected:
        raise ValueError("wrong GIFT-Eval snapshot")
    evaluation = dict(
        data=str(data),
        files_sha256=identity_digest(files),
        baseline_sha256=identity_digest(baseline),
        weights="ema",
        protocol="ours",
        n_samples=100,
        batch_size=256,
        forecast_seed=0,
        chunk=2048,
        term="short",
        patch_size=32,
        context_max=512,
        horizon_max=64,
    )
    rows = []
    hashes = {}
    for series, prefix, budget in [(1, "series_", SMALL), (2, "s2_", LARGE)]:
        for name in sorted(NAMES):
            raw = read(ARCHIVE / f"series{series}_2026-10-19/runs/{prefix}{name}/run.json")
            raw["context_table"] = None
            raw["estimator_config"] = {"variant": "ema"}
            cfg = RunConfig.model_validate(raw)
            if (cfg.data.generator, cfg.train.n_windows, cfg.estimator) != (
                name,
                budget,
                "prequential",
            ):
                raise ValueError("wrong archive configuration")
            paths = []
            if name == "kernelsynth":
                for p in (base / "side-projects/epiplexity-v-information/data/kernelsynth").glob(
                    "*/manifest.json"
                ):
                    m = read(p)
                    if m["first_seed"] < budget or m["first_seed"] == cfg.train.heldout_first_seed:
                        paths.append(str(p.parent))
            elif budget == SMALL:
                paths = [
                    str(root / "corpora" / name / str(i)) for i in (0, cfg.train.heldout_first_seed)
                ]
            cfg.data.corpus = sorted(paths)
            cfg.train.stream_workers = 0 if paths else 7
            for seed in SEEDS:
                cfg.train.init_seed = seed
                if seed not in hashes:
                    hashes[seed] = weights_digest(build_model(cfg.model, seed))
                r = entry(cfg, version, evaluation, hashes[seed])
                if hashes[seed] != ref[key(r)]["initial_weights_sha256"]:
                    raise ValueError("requential initialization mismatch")
                rows.append(r)
    unique(rows)
    manifest = {
        "runs": rows,
        "baseline": baseline,
        "gift_files": files,
        "reference": str(req / "milestones.json"),
        "reference_sha256": sha(req / "milestones.json"),
    }
    path = root / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("refusing to replace another manifest")
    else:
        write_json(path, manifest)


def prefix_hashes(folder: Path, count: int) -> dict:
    hashes = {}
    for name in ("window_loss.f32", "window_log_scale.f32"):
        array = np.memmap(folder / name, dtype=np.float32, mode="r", shape=(count,))
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite trajectory in {name}")
        hashes[name] = hashlib.sha256(array).hexdigest()
    return hashes


class SweepTrainer(Trainer):
    resume_interval = 500
    experiment_id: str

    def _checkpoint_state(self) -> dict:
        state = super()._checkpoint_state()
        state.update(
            experiment_id=self.experiment_id,
            prefix=prefix_hashes(self.out_dir, self.step * self.config.batch_size),
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state() if self.config.device.startswith("cuda") else None,
        )
        algo, keys, pos, flag, value = np.random.get_state()
        state["numpy_rng"] = (algo, keys.tolist(), pos, flag, value)
        return state

    def save(self, path: Path) -> None:
        # Either digest remains valid if the process stops between the two renames.
        stage = path.with_suffix(".pending")
        super().save(stage)
        write_json(
            path.with_suffix(".json"),
            {"current": sha(stage), "previous": sha(path) if path.exists() else None},
        )
        stage.replace(path)

    def load(self, path: Path) -> None:
        if sha(path) not in read(path.with_suffix(".json")).values():
            raise ValueError("damaged resume state")
        super().load(path)

    def _validate_saved_config(self, saved: dict, *, checkpoint: bool = False) -> None:
        super()._validate_saved_config(saved, checkpoint=checkpoint)
        if not checkpoint:
            return
        if (
            saved["experiment_id"] != self.experiment_id
            or not 0 < saved["step"] <= self.config.n_steps
        ):
            raise ValueError("wrong resume identity or step")
        if saved["prefix"] != prefix_hashes(self.out_dir, saved["step"] * self.config.batch_size):
            raise ValueError("trajectory mismatch")
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())


def validate_checkpoint(path: Path, row: dict, digest: str) -> dict:
    cfg = RunConfig.model_validate(row["config"])
    with path.open("rb") as handle:
        if file_digest(handle) != digest:
            raise ValueError("checkpoint SHA-256 mismatch")
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    if (
        state["experiment_id"] != row["experiment_id"]
        or state["step"] != cfg.train.n_steps
        or state["generator"] != row["generator"]
        or state["source"] != row["source"]
        or state["config"] != cfg.train.model_dump()
        or state["spec"] != cfg.spec.model_dump()
        or state["model_config"] != cfg.model.model_dump()
    ):
        raise ValueError("checkpoint identity or step mismatch")
    model = build_model(cfg.model, cfg.train.init_seed)
    model.load_state_dict(state["model"], strict=True)
    for p, e in zip(model.parameters(), state["ema"], strict=True):
        if p.shape != e.shape or not torch.isfinite(e).all() or not torch.isfinite(p).all():
            raise ValueError("invalid raw or EMA weights")
    opt = state["optimizer"]["state"]
    if not opt or any(
        v["step"].item() != state["step"]
        or not torch.isfinite(v["exp_avg"]).all()
        or not torch.isfinite(v["exp_avg_sq"]).all()
        for v in opt.values()
    ):
        raise ValueError("invalid optimizer")
    if state["prefix"] != prefix_hashes(path.parent, row["budget"]):
        raise ValueError("checkpoint trajectory mismatch")
    return state


def measure(folder: Path, row: dict, digest: str) -> dict:
    validate_checkpoint(folder / "ckpt_1.pt", row, digest)
    cfg = RunConfig.model_validate(row["config"])
    held = json.loads((folder / "heldout.jsonl").read_text().splitlines()[-1])
    curve = np.fromfile(folder / "window_loss.f32", dtype=np.float32).reshape(
        -1, cfg.train.batch_size
    )
    means = curve.mean(axis=1, dtype=np.float64) / cfg.spec.horizon
    total = math.fsum(means) * cfg.train.batch_size * cfg.spec.horizon
    record = {
        k: row[k]
        for k in ("generator", "budget", "init_seed", "experiment_id", "initial_weights_sha256")
    }
    record.update(
        checkpoint_sha256=digest, step=cfg.train.n_steps, sum_loss_nats=total, heldout=held
    )
    for variant in row["variants"]:
        area = run_area(folder, variant)
        endpoint = held[variant]["nats_per_window"]
        if (
            area.n_windows != row["budget"]
            or area.n_heldout != cfg.train.heldout_windows
            or area.l_fin != endpoint
            or not math.isclose(
                area.area, total - row["budget"] * endpoint, rel_tol=1e-12, abs_tol=1e-5
            )
        ):
            raise ValueError("inconsistent area")
        record[f"area_{variant}_mnats"] = area.area / 1e6
        record[f"area_{variant}_bits"] = area.area / math.log(2)
    return record


def train(folder: Path, row: dict) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig.model_validate(row["config"])
    model = build_model(cfg.model, cfg.train.init_seed)
    initial = weights_digest(model)
    if row != entry(cfg, row["code"], row["evaluation"], initial):
        raise ValueError("mismatched experiment identity, source or initialization")
    env = run_environment(cfg.train.device, cfg.train.stream_workers)
    env.update(row["code"], gpu=os.getenv("CUDA_VISIBLE_DEVICES"))
    write_json(folder / f"attempt-{time.time_ns()}.json", env)
    random.seed(row["runtime_seed"])
    np.random.seed(row["runtime_seed"])
    torch.manual_seed(row["runtime_seed"])
    source = build_generator(cfg.data, cfg.spec.series_length)
    trainer = SweepTrainer(model, source, cfg.spec, cfg.train, folder)
    trainer.experiment_id = row["experiment_id"]
    trainer.run()
    checkpoints = {p.name: sha(p) for p in sorted(folder.glob("ckpt_*.pt"))}
    write_json(folder / "checkpoints.json", checkpoints)
    digest = sha(folder / "last.pt")
    if digest != read(folder / "last.json")["current"]:
        raise ValueError("invalid last checkpoint")
    result = measure(folder, row, digest)
    write_json(folder / "measurement.json", result)
    return result


def score(folder: Path, row: dict, result: dict, baseline: list[dict]) -> dict:
    settings = row["evaluation"]
    if identity_digest(baseline) != settings["baseline_sha256"]:
        raise ValueError("baseline changed")
    digest = result["checkpoint_sha256"]
    state = validate_checkpoint(folder / "ckpt_1.pt", row, digest)
    cfg = RunConfig.model_validate(row["config"])
    model = build_model(cfg.model, cfg.train.init_seed)
    model.load_state_dict(state["model"])
    with torch.no_grad():
        for p, e in zip(model.parameters(), state["ema"], strict=True):
            p.copy_(e)
    forecaster = MoiraiForecaster(
        model,
        device=cfg.train.device,
        **{
            k: settings[k]
            for k in (
                "protocol",
                "context_max",
                "horizon_max",
                "patch_size",
                "batch_size",
                "n_samples",
            )
        },
    )
    target = folder / "eval" / digest
    target.mkdir(exist_ok=True, parents=True)
    identity = {
        k: result[k]
        for k in ("generator", "budget", "init_seed", "experiment_id", "checkpoint_sha256")
    }
    tasks = []
    for base in baseline:
        path = target / (base["config"].replace("/", "__") + ".json")
        if path.exists():
            rec = read(path)
        else:
            dataset = GiftDataset(settings["data"], base["name"], settings["term"])
            _, metrics = evaluate_config(
                dataset,
                forecaster,
                chunk=settings["chunk"],
                forecast_seed=settings["forecast_seed"],
            )
            rec = {
                **identity,
                "config": dataset.config,
                "metrics": metrics,
                "crps_ratio": metrics["scaled_crps"] / base["scaled_crps"],
            }
            write_json(path, rec)
        verify_task(identity, rec, base)
        tasks.append(rec)
    report = {
        **identity,
        "settings": settings,
        "tasks": tasks,
        "crps_geo": geometric_mean(t["crps_ratio"] for t in tasks),
    }
    write_json(folder / "evaluation.json", report)
    return report


def verify_task(identity: dict, task: dict, base: dict) -> None:
    metrics = task["metrics"]
    if (
        any(task[k] != identity[k] for k in identity)
        or task["config"] != base["config"]
        or any(metrics[k] != base[k] for k in ("n_windows", "n_points", "n_excluded"))
        or not all(math.isfinite(v) for v in metrics.values())
        or task["crps_ratio"] <= 0
        or task["crps_ratio"] != metrics["scaled_crps"] / base["scaled_crps"]
    ):
        raise ValueError("incompatible forecast metrics")


def join(
    rows: list[dict], measurements: list[dict], scores: list[dict], baseline: list[dict]
) -> list[dict]:
    runs, training, downstream = map(unique, (rows, measurements, scores))
    if runs.keys() != training.keys() or runs.keys() != downstream.keys():
        raise ValueError("incomplete join")
    joined = []
    for k, row in runs.items():
        result, report = training[k], downstream[k]
        identity = {
            f: result[f]
            for f in ("generator", "budget", "init_seed", "experiment_id", "checkpoint_sha256")
        }
        if (
            row["experiment_id"] != result["experiment_id"]
            or any(report[f] != v for f, v in identity.items())
            or report["settings"] != row["evaluation"]
            or identity_digest(baseline) != report["settings"]["baseline_sha256"]
            or len({t["config"] for t in report["tasks"]}) != len(baseline)
        ):
            raise ValueError("invalid evaluation identity")
        for task, base in zip(report["tasks"], baseline, strict=True):
            verify_task(identity, task, base)
        ratio = geometric_mean(t["crps_ratio"] for t in report["tasks"])
        if ratio != report["crps_geo"]:
            raise ValueError("incorrect aggregate CRPS")
        joined.append({**result, "crps_geo": ratio})
    return joined


def collect(root: Path) -> list[dict]:
    manifest = read(root / "manifest.json")
    rows = manifest["runs"]
    results, scores = [], []
    for row in rows:
        folder = root / "runs" / row["experiment_id"]
        measurement = read(folder / "measurement.json")
        if measurement != measure(folder, row, measurement["checkpoint_sha256"]):
            raise ValueError("saved measurement does not match checkpoint or trajectory")
        results.append(measurement)
        scores.append(read(folder / "evaluation.json"))
    joined = join(rows, results, scores, manifest["baseline"])
    write_json(root / "measurements.json", joined)
    return joined


def replay(root: Path) -> None:
    cfg = RunConfig.model_validate(read(ARCHIVE / "series2_2026-10-19/runs/s2_waveform/run.json"))
    cfg.context_table = None
    cfg.train.stream_workers = 0
    cfg.train.n_windows = 12 * cfg.train.batch_size
    cfg.train.heldout_windows = 2 * cfg.train.batch_size
    cfg.train.checkpoint_fractions = (0.5, 1.0)
    cfg.train.log_every = 1
    row = entry(
        cfg, code_version(), {}, weights_digest(build_model(cfg.model, cfg.train.init_seed))
    )
    folder = root / "checks" / f"replay-{time.time_ns()}"
    folder.mkdir(parents=True)
    write_json(folder / "run.json", row)
    runs = [train(folder / name, row) for name in ("a", "b")]

    def difference(a, b):
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return {
            "changed": int(np.count_nonzero(x != y)),
            "count": int(x.size),
            "max_abs": float(np.max(np.abs(x - y))),
            "mean_abs": float(np.mean(np.abs(x - y))),
        }

    states = [
        torch.load(folder / n / "ckpt_1.pt", map_location="cpu", weights_only=True)
        for n in ("a", "b")
    ]
    result = {
        "folder": str(folder),
        "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "loss": difference(
            *(np.fromfile(folder / n / "window_loss.f32", dtype=np.float32) for n in ("a", "b"))
        ),
    }
    for variant in ("raw", "ema"):
        field = f"area_{variant}_mnats"
        result[field] = [r[field] for r in runs]
        result[field + "_delta"] = runs[1][field] - runs[0][field]
        weights = [s["ema"] if variant == "ema" else list(s["model"].values()) for s in states]
        result[variant] = difference(
            *(torch.cat([p.flatten() for p in w]).numpy() for w in weights)
        )
    write_json(root / "checks/replay.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("prepare", "replay", "run", "collect"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action != "run":
        {"prepare": prepare, "replay": replay, "collect": collect}[args.action](root)
        return
    manifest = read(root / "manifest.json")
    row = manifest["runs"][args.index]
    gift = Path(row["evaluation"]["data"])
    if identity_digest(manifest["gift_files"]) != row["evaluation"]["files_sha256"] or any(
        sha(gift / name) != digest for name, digest in manifest["gift_files"].items()
    ):
        raise ValueError("GIFT-Eval data changed")
    if row["code"] != code_version():
        raise ValueError("working tree changed since manifest creation")
    folder = root / "runs" / row["experiment_id"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.time()
        result = train(folder, row)
        trained = time.time()
        report = score(folder, row, result, manifest["baseline"])
        join([row], [result], [report], manifest["baseline"])
        print(
            json.dumps(
                {
                    "task": key(row),
                    "train_seconds": trained - start,
                    "eval_seconds": time.time() - trained,
                }
            )
        )


if __name__ == "__main__":
    main()
