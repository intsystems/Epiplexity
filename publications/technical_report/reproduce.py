"""Run the library examples and tests, then generate the report figures."""
import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

CHECK_GROUPS = {
    "DataWindows": ("test_generators", "test_chaotic", "test_corpus", "test_windows"),
    "ModelTraining": ("test_model", "test_training", "test_train_cli"),
    "PrequentialOU": ("test_estimators", "test_ou_bayes", "test_prequential_transfer"),
    "Requential": ("test_requential", "test_requential_transfer"),
    "VInformation": ("test_v_information", "test_v_information_transfer"),
    "Evaluation": ("test_analysis", "test_evaluation"),
}


def reserve_run_root(path=None):
    """Create a new output directory; never silently resume a report run."""
    if path is None:
        base = ROOT / "build" / "report_demo"
        base.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix="run-", dir=base))
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_check_summary(result, output_dir):
    cases = [(case["module"].rsplit(".", 1)[-1], case["status"]) for case in result["cases"]]
    grouped_modules = {module for modules in CHECK_GROUPS.values() for module in modules}
    ungrouped = {module for module, _ in cases} - grouped_modules
    if ungrouped:
        raise ValueError(f"No report group for tests in {', '.join(sorted(ungrouped))}")
    lines = ["% Generated from test_results.json by reproduce.py."]
    platform = {"win32": "Windows", "linux": "Linux", "darwin": "macOS"}.get(
        result["platform"], result["platform"]
    )
    lines.extend([
        rf"\newcommand{{\ChecksPlatform}}{{{platform}}}",
        rf"\newcommand{{\ChecksPassed}}{{{result['counts']['passed']}}}",
        rf"\newcommand{{\ChecksSkipped}}{{{result['counts']['skipped']}}}",
    ])
    for group, modules in CHECK_GROUPS.items():
        counts = Counter(status for module, status in cases if module in modules)
        failed = counts["failure"] + counts["error"]
        cells = f"{counts['passed']} & {counts['skipped']} & {failed}"
        lines.append(rf"\newcommand{{\Checks{group}}}{{{cells}}}")
    (output_dir / "check_summary.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_checks(output_dir):
    """Record the CPU suite results and skip reasons for the current platform."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTHONIOENCODING"] = "utf-8"
    # External reference data/checkpoints are absent; avoid unrelated caches.
    env.pop("GIFT_EVAL_DIR", None)
    env.pop("MOIRAI_SMALL_DIR", None)
    with TemporaryDirectory(prefix="check-", dir=output_dir) as scratch:
        junit = Path(scratch) / "junit.xml"
        command = [
            sys.executable, "-m", "pytest", "tests/episynth",
            "-q", "-rs", "--junitxml=" + str(junit),
            "--basetemp=" + str(Path(scratch) / "tmp"),
        ]
        proc = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        tree = ET.parse(junit) if junit.is_file() else None
    print(proc.stdout, end="", flush=True)
    print(proc.stderr, end="", flush=True)
    (output_dir / "pytest_output.txt").write_text(
        proc.stdout + proc.stderr, encoding="utf-8"
    )
    if tree is None:
        raise RuntimeError("pytest did not produce a test report")
    cases = []
    for node in tree.iter("testcase"):
        status = "passed"
        details = ""
        for result in ("failure", "error", "skipped"):
            child = node.find(result)
            if child is not None:
                status, details = result, child.get("message", "")
                break
        cases.append(
            {
                "name": node.get("name"),
                "module": node.get("classname"),
                "status": status,
                "details": details,
            }
        )
    result = {
        "provenance": "Fresh CPU run of tests/episynth for the technical report",
        "platform": sys.platform,
        "cases": cases,
    }
    result["counts"] = {
        s: sum(c["status"] == s for c in cases)
        for s in ("passed", "skipped", "failure", "error")
    }
    write_check_summary(result, output_dir)
    (output_dir / "test_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if proc.returncode:
        raise RuntimeError(
            f"Test suite failed; see {output_dir / 'pytest_output.txt'}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-checks", action="store_true")
    parser.add_argument("--run-root", type=Path, help="New directory for reproducibility outputs.")
    args = parser.parse_args()
    try:
        output = reserve_run_root(args.run_root)
    except FileExistsError:
        parser.error("the output path already exists; choose a new --run-root")
    examples = output / "examples"
    print(f"Reproduction output: {output}", flush=True)
    subprocess.run(
        [sys.executable, str(HERE / "run_examples.py"), "--run-root", str(examples)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(HERE / "make_plots.py"),
            "--results", str(examples / "example_results.json"),
            "--out", str(output / "figures"),
        ],
        cwd=ROOT,
        check=True,
    )
    if not args.skip_checks:
        run_checks(output)


if __name__ == "__main__":
    main()
