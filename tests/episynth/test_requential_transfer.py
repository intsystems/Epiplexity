"""Check sweep identity, checkpoint validation, and recovery."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from episynth.estimators import build
from episynth.train import DataConfig, RunConfig, build_generator
from episynth.training import build_model

SCRIPTS = Path(__file__).resolve().parents[2] / "experiments/episynth/scripts"
sys.path.insert(0, str(SCRIPTS))


def test_restart_matches_estimator(tmp_path):
    pytest.importorskip("fcntl", reason="Requential sweep uses POSIX file locking")
    from requential_transfer import measure

    base = json.loads(
        (SCRIPTS.parents[1] / "demos/requential.json").read_text()
    )
    cfg = RunConfig.model_validate(base)
    cfg.estimator_config.update(
        projection_steps=[2], mc_repeats=3, sampling_seed=0
    )
    model = build_model(cfg.model, cfg.train.init_seed)
    source = build_generator(
        DataConfig(generator="waveform"), cfg.spec.series_length
    )
    expected = build("requential", **cfg.estimator_config).run(
        model, source, cfg.spec, cfg.train, tmp_path / "reference"
    )
    out = tmp_path / "sweep"
    measure(cfg, out, [12], 0)
    first = json.loads((out / "12/measurement.json").read_text())
    assert (
        first["student_steps"] == 2 and not first["projections"][0]["complete"]
    )
    measure(cfg, out, [12, 32], 0)
    actual = json.loads((out / "32/measurement.json").read_text())
    assert actual["first_seed"] == 0
    for key in (
        "estimated_kl_bits",
        "estimated_overhead_bits",
        "plugin_expected_length_bound_bits",
        "estimated_kl_mc_se_bits",
        "real_windows",
        "student_steps",
        "message_count",
    ):
        assert actual[key] == pytest.approx(expected[key], abs=1e-9)
    assert actual["heldout_nats_per_window"] == pytest.approx(
        expected["heldout_nats_per_window"]
    )
    assert actual["projections"] == expected["projections"]


def test_plot_joins_archived_crps_and_preserves_units(tmp_path):
    import csv

    import torch

    pytest.importorskip("matplotlib")
    import requential_transfer as sweep

    archived = sweep.archive()
    for idx, row in enumerate(archived):
        n, seed = int(row["n_windows"]), int(row["init_seed"])
        name = row["run"]
        if row["series"] == "1" and row["generator"] != "kernelsynth":
            name = f"s2_{row['generator']}" + (f"_seed{seed}" if seed else "")
        folder = tmp_path / "runs" / name / str(n)
        folder.mkdir(parents=True)
        point = {
            "generator": row["generator"],
            "init_seed": seed,
            "real_windows": n,
            "estimated_kl_bits": (idx + 1) * 1e6,
            "estimated_kl_mc_se_bits": 200.0,
            "estimated_overhead_bits": 10.0,
            "plugin_expected_length_bound_bits": 20.0,
            "student_steps": n // 1024,
            "message_count": n,
            "projections": [],
        }
        (folder / "measurement.json").write_text(json.dumps(point))
        weight = torch.zeros(1)
        torch.save(
            {"step": point["student_steps"], "model": {"weight": weight}, "ema": [weight]},
            folder / "student.pt",
        )
    sweep.plot(tmp_path)
    stem = tmp_path / "results/requential_vs_crps"
    assert stem.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
    assert stem.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    with stem.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["crps_geo"] for r in rows] == [r["crps_geo"] for r in archived]
    assert [float(r["estimated_kl_bits"]) for r in rows] == [
        (i + 1) * 1e6 for i in range(len(archived))
    ]
    sweep.plot(tmp_path, sweep.SMALL)
    with (tmp_path / "results/requential_vs_crps_2m.csv").open() as f:
        small = list(csv.DictReader(f))
    assert small == [row for row in rows if row["series"] == "1"]


def _tiny_config():
    base = json.loads((SCRIPTS.parents[1] / "demos/requential.json").read_text())
    base["estimator_config"].update(projection_steps=[2], mc_repeats=3)
    return base


@pytest.mark.parametrize("damage", ["missing", "corrupt", "foreign", "wrong_step"])
def test_repairs_student_checkpoint(tmp_path, damage):
    import torch
    from requential_transfer import measure

    cfg = RunConfig.model_validate(_tiny_config())
    measure(cfg, tmp_path, [12, 32], 0)
    first = tmp_path / "12/student.pt"
    final = tmp_path / "32/student.pt"
    final_before = final.read_bytes()
    if damage == "missing":
        first.unlink()
    elif damage == "corrupt":
        first.write_bytes(b"partial write")
    elif damage == "foreign":
        first.write_bytes(final_before)
    else:
        state = torch.load(first, weights_only=True)
        state["step"] += 1
        torch.save(state, first)
    if damage in {"foreign", "wrong_step"}:
        path = first.with_name("measurement.json")
        result = json.loads(path.read_text())
        result["checkpoint_sha256"] = hashlib.sha256(first.read_bytes()).hexdigest()
        path.write_text(json.dumps(result))
    measure(cfg, tmp_path, [12, 32], 0)
    repaired = torch.load(first, weights_only=True)
    assert repaired["step"] == 2
    result = json.loads(first.with_name("measurement.json").read_text())
    assert repaired["experiment_id"] == result["experiment_id"]
    assert final.read_bytes() == final_before


def test_manifest_sweep_and_join(tmp_path):
    from requential_transfer import fit, join

    manifest = tmp_path / "sweep.json"
    runs = []
    for seed in range(3):
        cfg = _tiny_config()
        cfg["train"]["init_seed"] = seed
        cfg["estimator_config"]["sampling_seed"] = 100 + seed
        runs.append({"name": f"waveform-{seed}", "config": cfg, "milestones": [12, 32]})
    manifest.write_text(json.dumps({"runs": runs}))
    fit(tmp_path, manifest, workers=0)

    metrics = []
    paths = sorted(tmp_path.glob("runs/*/*/*/measurement.json"))
    assert len(paths) == 6
    protocols = [json.loads(p.read_text()) for p in tmp_path.glob("runs/*/*/protocol.json")]
    assert len({p["initial_weights_sha256"] for p in protocols}) == 3
    assert {p["estimator"]["sampling_seed"] for p in protocols} == {100, 101, 102}
    for protocol in protocols:
        assert protocol["environment"]["git_commit"]
        assert protocol["environment"]["pytorch"]
        assert protocol["environment"]["worker_processes_per_stream"] == 0
        assert protocol["estimator"]["projection_steps"] == [2]
        assert protocol["splits"]["teacher_train"]["first_seed"] == 0
    assert len({path.parent.parent for path in paths}) == 3
    assert {path.parent.name for path in paths} == {"12", "32"}
    for index, path in enumerate(paths):
        result = json.loads(path.read_text())
        checkpoint = path.with_name("student.pt")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert result["checkpoint_sha256"] == digest
        metrics.append({
            "experiment_id": result["experiment_id"],
            "checkpoint_sha256": digest,
            "crps_geo": 0.7 + index / 10,
        })

    rows = join(tmp_path, manifest, metrics[::-1])
    assert {(row["init_seed"], row["n_windows"]) for row in rows} == {
        (seed, budget) for seed in range(3) for budget in (12, 32)
    }
    by_id = {row["experiment_id"]: row["crps_geo"] for row in metrics}
    assert all(row["crps_geo"] == by_id[row["experiment_id"]] for row in rows)
    with pytest.raises(ValueError, match="duplicate"):
        join(tmp_path, manifest, [*metrics, metrics[0]])
    with pytest.raises(ValueError, match="checkpoint"):
        join(tmp_path, manifest, [{**metrics[0], "checkpoint_sha256": "wrong"}, *metrics[1:]])
    with pytest.raises(ValueError, match="missing"):
        join(tmp_path, manifest, metrics[1:])

    manifest.write_text(json.dumps({"runs": [*runs, {**runs[0], "name": "duplicate"}]}))
    with pytest.raises(ValueError, match="duplicate"):
        fit(tmp_path, manifest, workers=0)


def test_interrupted_recovery_resumes_from_saved_state(tmp_path, monkeypatch):
    import requential_transfer as sweep

    cfg = RunConfig.model_validate(_tiny_config())
    reference = tmp_path / "reference"
    interrupted = tmp_path / "interrupted"
    sweep.measure(cfg, reference, [12, 32], 0)

    save = sweep.save_pt

    def stop_after_save(path, state):
        save(path, state)
        if path.name == "resume.pt" and state["active"] is not None:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sweep, "save_pt", stop_after_save)
        with pytest.raises(KeyboardInterrupt):
            sweep.measure(cfg, interrupted, [12, 32], 0)
    assert (interrupted / "12/resume.pt").is_file()
    assert not (interrupted / "12/measurement.json").exists()
    assert not (interrupted / "32/measurement.json").exists()
    sweep.measure(cfg, interrupted, [12, 32], 0)
    for budget in ("12", "32"):
        left = json.loads((reference / budget / "measurement.json").read_text())
        right = json.loads((interrupted / budget / "measurement.json").read_text())
        assert left == right



def test_measure_preserves_historical_artifacts(tmp_path):
    from requential_transfer import measure

    cfg = RunConfig.model_validate(_tiny_config())
    historical = tmp_path / "protocol.json"
    historical.write_text(json.dumps({"config": cfg.model_dump(mode="json")}))
    archived = tmp_path / "12"
    archived.mkdir()
    checkpoint = archived / "student.pt"
    checkpoint.write_bytes(b"archived checkpoint")
    before = historical.read_bytes()
    with pytest.raises(ValueError, match="historical"):
        measure(cfg, tmp_path, [12], 0)
    assert historical.read_bytes() == before
    assert checkpoint.read_bytes() == b"archived checkpoint"



@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("train", "first_seed", 4),
        ("train", "heldout_first_seed", 76),
        ("estimator_config", "public_first_seed", 36),
        ("estimator_config", "validation_first_seed", 68),
        ("estimator_config", "sampling_seed", 11),
    ],
)
def test_independent_seed_changes_experiment_identity(section, key, value):
    from requential_transfer import experiment_id

    raw = _tiny_config()
    base = RunConfig.model_validate(raw)
    raw[section][key] = value
    changed = RunConfig.model_validate(raw)
    assert experiment_id(base, 12) != experiment_id(changed, 12)
