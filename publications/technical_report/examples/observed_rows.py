"""Run a tiny prequential estimate on two already separated sets of observed rows."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from episynth.estimators import build
from episynth.estimators.base import write_estimator_result
from episynth.generators import Generator
from episynth.model.moirai import MoiraiConfig
from episynth.training import TrainConfig, build_model
from episynth.windows import WindowSpec


class ObservedRows(Generator):
    """Serve aligned, fixed-length rows by seed, rather than generating them."""

    name = "observed_rows"

    def __init__(self, train_path: str, heldout_path: str):
        train = np.load(train_path, allow_pickle=False)
        heldout = np.load(heldout_path, allow_pickle=False)
        if (
            train.ndim != 2 or heldout.ndim != 2
            or train.shape[1] != heldout.shape[1] or train.shape[1] < 12
            or len(train) == 0 or len(heldout) < 2
        ):
            raise ValueError(
                "Provide nonempty (rows, length) training and held-out arrays "
                "with equal length >= 12 and at least two held-out rows."
            )
        if train.dtype.kind not in "iuf" or heldout.dtype.kind not in "iuf":
            raise ValueError("Input arrays must contain real numeric values.")
        rows = np.vstack((train, heldout)).astype(np.float32)
        if not np.isfinite(rows).all():
            raise ValueError("All input values must be finite.")
        super().__init__(rows.shape[1])
        self.train_path = train_path
        self.heldout_path = heldout_path
        self.n_train = len(train)
        self.n_heldout = len(heldout)
        self._rows = rows

    def _batch(self, seeds: np.ndarray) -> np.ndarray:
        if (seeds < 0).any() or (seeds >= len(self._rows)).any():
            raise ValueError("A seed does not identify an input row.")
        return self._rows[seeds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.train.resolve() == args.heldout.resolve():
        parser.error("Use separate arrays from disjoint original observations.")
    source = ObservedRows(str(args.train.resolve()), str(args.heldout.resolve()))
    spec = WindowSpec(
        series_length=source.length, context_max=8, context_lengths=(8,),
        horizon=4, patch_size=4, dequantize_width=0.0,
    )
    train = TrainConfig(
        n_windows=source.n_train, batch_size=1, first_seed=0,
        heldout_first_seed=source.n_train, heldout_windows=source.n_heldout,
        eval_batch_size=2, lr=0.0003, warmup_steps=1, precision="fp32",
        eval_precision="fp32", device="cpu",
    )
    cfg = MoiraiConfig(
        d_model=64, num_layers=1, max_seq_len=16,
        patch_sizes=(4,), components=("student_t",),
    )
    estimator = build("prequential", variant="ema")
    args.out.mkdir(parents=True, exist_ok=False)
    result = estimator.run(build_model(cfg, train.init_seed), source, spec, train, args.out)
    before = np.fromfile(args.out / "window_loss.f32", dtype=np.float32).astype(float)
    endpoint = np.fromfile(args.out / "heldout_ema_1.f32", dtype=np.float32).astype(float)
    excess = (before.sum() - len(before) * endpoint.mean()) / math.log(2)
    if not math.isclose(result["model_part_bits"], excess, abs_tol=1e-8):
        raise RuntimeError("The saved losses did not reproduce the estimate.")
    result["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in (("train", args.train), ("heldout", args.heldout))
    }
    write_estimator_result(args.out, result)


if __name__ == "__main__":
    main()
