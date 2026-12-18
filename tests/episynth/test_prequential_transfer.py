"""Check training, interruption, checkpoint repair, and seeded forecast joins."""

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from episynth.train import RunConfig
from episynth.training import build_model, weights_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/episynth/scripts"))
import prequential_transfer as sweep  # noqa: E402


def tiny(seed: int, n: int, settings: dict) -> dict:
    cfg = RunConfig.model_validate(
        {
            "data": {"generator": "waveform"},
            "spec": {
                "series_length": 128,
                "context_max": 32,
                "context_lengths": [16, 32],
                "patch_size": 8,
                "horizon": 64,
            },
            "model": {
                "d_model": 64,
                "num_layers": 1,
                "patch_sizes": [8],
                "components": ["student_t", "normal_fixed", "log_normal"],
            },
            "train": {
                "device": "cpu",
                "batch_size": 4,
                "eval_batch_size": 4,
                "heldout_windows": 12,
                "precision": "fp32",
                "init_seed": seed,
                "n_windows": n,
                "log_every": 1,
                "checkpoint_fractions": [0.5, 1],
                "warmup_steps": 2,
            },
        }
    )
    return sweep.entry(cfg, {}, settings, weights_digest(build_model(cfg.model, seed)))


def test_paired_grid(tmp_path: Path) -> None:
    import pyarrow as pa

    from episynth.evaluation.forecasters import SeasonalNaive

    data = tmp_path / "data"
    task = data / "m4_hourly"
    task.mkdir(parents=True)
    table = pa.table(
        {
            "item_id": ["a", "b"],
            "freq": ["H", "H"],
            "target": [np.arange(160, dtype=np.float32), np.arange(180, dtype=np.float32)],
        }
    )
    with pa.ipc.new_stream(str(task / "data-0.arrow"), table.schema) as writer:
        writer.write_table(table)
    dataset = sweep.GiftDataset(data, task.name)
    _, metrics = sweep.evaluate_config(dataset, SeasonalNaive(dataset.season))
    base = [
        dict(
            name=task.name,
            config=dataset.config,
            **{k: metrics[k] for k in ("n_windows", "n_points", "n_excluded", "scaled_crps")},
        )
    ]
    settings = dict(
        data=str(data),
        baseline_sha256=sweep.identity_digest(base),
        weights="ema",
        protocol="ours",
        n_samples=100,
        batch_size=256,
        forecast_seed=0,
        chunk=2048,
        term="short",
        patch_size=8,
        context_max=32,
        horizon_max=64,
    )
    rows = [tiny(s, n, settings) for n in (16, 32) for s in (0, 1, 2)]
    folders = [tmp_path / r["experiment_id"] for r in rows]
    assert len(set(folders)) == 6
    train, evals = [], []
    for row, folder in zip(rows, folders, strict=True):
        result = sweep.train(folder, row)
        train.append(result)
        losses = np.fromfile(folder / "window_loss.f32", dtype=np.float32)
        assert losses.size == row["budget"]
        for v in ("ema", "raw"):
            held = np.fromfile(folder / f"heldout_{v}_1.f32", dtype=np.float32)
            estimate = math.fsum(losses) - len(losses) * math.fsum(held) / len(held)
            assert result[f"area_{v}_mnats"] == pytest.approx(estimate / 1e6)
        evals.append(sweep.score(folder, row, result, base))
    assert len(sweep.join(rows, train, evals[::-1], base)) == 6
    for bad in (evals[:-1], evals + [evals[0]]):
        with pytest.raises(ValueError):
            sweep.join(rows, train, bad, base)
    for field in ("experiment_id", "checkpoint_sha256"):
        bad = copy.deepcopy(evals)
        bad[1][field] = bad[0][field]
        with pytest.raises(ValueError):
            sweep.join(rows, train, bad, base)
    path = folders[0] / "ckpt_1.pt"
    for damage in (None, b"broken", (folders[1] / path.name).read_bytes()):
        if damage is None:
            path.unlink()
        else:
            path.write_bytes(damage)
        with pytest.raises((ValueError, FileNotFoundError)):
            sweep.validate_checkpoint(path, rows[0], train[0]["checkpoint_sha256"])
        assert sweep.train(folders[0], rows[0]) == train[0]


def test_interrupted_stream(tmp_path: Path, monkeypatch) -> None:
    row = tiny(2, 40, {})
    direct = tmp_path / "direct"
    resumed = tmp_path / "resumed"
    monkeypatch.setattr(sweep.SweepTrainer, "resume_interval", 3)
    result = sweep.train(direct, row)
    forward = sweep.SweepTrainer.compute_loss

    def interrupt(self, batch):
        if self.step == 7:
            raise InterruptedError
        return forward(self, batch)

    with monkeypatch.context() as m:
        m.setattr(sweep.SweepTrainer, "compute_loss", interrupt)
        with pytest.raises(InterruptedError):
            sweep.train(resumed, row)
    assert torch.load(resumed / "last.pt", weights_only=True)["step"] == 6
    actual = sweep.train(resumed, row)
    for k in ("area_ema_mnats", "area_raw_mnats", "heldout"):
        assert actual[k] == result[k]
    for name in ("window_loss.f32", "window_log_scale.f32"):
        assert (direct / name).read_bytes() == (resumed / name).read_bytes()
    a, b = [torch.load(f / "last.pt", weights_only=True) for f in (direct, resumed)]
    for k in ("model", "ema", "optimizer"):
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    with (resumed / "window_loss.f32").open("r+b") as f:
        f.write(b"\x00" * 4)
    with pytest.raises(ValueError, match="trajectory mismatch"):
        sweep.train(resumed, row)
