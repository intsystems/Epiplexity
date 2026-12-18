"""Schedule one independent training and evaluation process per idle GPU."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

DRIVER = Path(__file__).with_name("prequential_transfer.py")


def devices() -> list[list[int]]:
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=60,
    )
    return [[int(v) for v in line.split(",")] for line in info.splitlines()]


def environment(root: Path, gpu: int) -> dict:
    cache = root / "cache" / f"gpu{gpu}"
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        TORCHINDUCTOR_COMPILE_THREADS="4",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )


def queue(root: Path) -> None:
    logs = root / "logs"
    replay = json.loads((root / "checks/replay.json").read_text())
    if not replay["loss"]["count"]:
        raise ValueError("missing GPU replay")
    rows = json.loads((root / "manifest.json").read_text())["runs"]
    order = sorted(
        range(len(rows)),
        key=lambda i: (-rows[i]["budget"], rows[i]["init_seed"], rows[i]["generator"]),
    )
    pending = deque(order)
    running = {}
    attempts = Counter()
    failed = []
    while pending or running:
        for gpu, (idx, proc) in list(running.items()):
            status = proc.poll()
            if status is None:
                continue
            del running[gpu]
            print(time.time(), "finished", gpu, idx, status, flush=True)
            if status:
                if attempts[idx] < 4:
                    pending.append(idx)
                else:
                    failed.append(idx)
        try:
            stats = devices()
        except (OSError, subprocess.SubprocessError) as err:
            print(time.time(), str(err), flush=True)
            time.sleep(20)
            continue
        with (logs / "health.jsonl").open("a") as log:
            progress = {}
            for gpu, (idx, proc) in running.items():
                path = root / "runs" / rows[idx]["experiment_id"] / "steps.csv"
                last = path.read_text().splitlines()[-1:] if path.exists() else []
                progress[gpu] = dict(index=idx, pid=proc.pid, latest=last)
            print(
                json.dumps(
                    dict(
                        time=time.time(),
                        gpu=stats,
                        progress=progress,
                        pending=len(pending),
                        failed=failed,
                        free_bytes=shutil.disk_usage(root).free,
                    )
                ),
                file=log,
            )
        for gpu, used, load in stats:
            if not pending or gpu in running or used > 512 or load > 5:
                continue
            if shutil.disk_usage(root).free < 50 * 1024**3:
                raise RuntimeError("insufficient free disk space")
            idx = pending.popleft()
            attempts[idx] += 1
            r = rows[idx]
            name = f"{r['generator']}-{r['budget']}-init{r['init_seed']}"
            with (logs / f"{name}.log").open("a") as log:
                proc = subprocess.Popen(
                    [sys.executable, str(DRIVER), str(root), "run", "--index", str(idx)],
                    env=environment(root, gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            running[gpu] = (idx, proc)
            print(time.time(), "started", gpu, idx, name, proc.pid, flush=True)
        if running or pending:
            time.sleep(15)
    if failed:
        raise RuntimeError(f"exhausted retries for rows {failed}")
    subprocess.run([sys.executable, str(DRIVER), str(root), "collect"], check=True)
    print(time.time(), "verified", len(rows), flush=True)
    subprocess.run(
        [sys.executable, str(DRIVER.with_name("prequential_analysis.py")), str(root)], check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue(root)
