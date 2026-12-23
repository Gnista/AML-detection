"""Run a complete local Wikipedia reproduction from the baseline directory."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

URL = "https://snap.stanford.edu/jodie/wikipedia.csv"


def verify(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Check the source before retrying."
        )


def ensure_data():
    raw = Path("data/wikipedia.csv")
    expected = raw.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
    if raw.exists():
        verify(raw, expected)
        return
    print("Downloading JODIE Wikipedia (534 MiB)...", flush=True)
    with tempfile.TemporaryDirectory(dir=raw.parent) as tmp:
        part = Path(tmp) / "wikipedia.part"
        with urlopen(URL, timeout=120) as response, part.open("wb") as sink:
            shutil.copyfileobj(response, sink, 1024 * 1024)
        verify(part, expected)
        part.replace(raw)


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("run"))
    cli.add_argument("--eval-only", action="store_true")
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument(
        "--exclude-current",
        action="store_true",
        help="Train with random controls that cannot equal the positive page.",
    )
    args = cli.parse_args()
    out = args.out
    if args.eval_only and (args.prepare_only or args.exclude_current):
        cli.error(
            "Evaluation reads the saved protocol. Do not combine with training options."
        )
    artifacts = [out / f for f in ("encoder.pt", "classifier.pt", "metrics.json")]
    if args.eval_only and not all(p.is_file() for p in artifacts):
        cli.error(
            "No complete training run in --out. Train first or select an existing run."
        )
    if not (args.prepare_only or args.eval_only) and any(p.exists() for p in artifacts):
        cli.error("Select a new --out to train, or use --eval-only to check this run.")
    run("-m", "unittest", "-v")
    ensure_data()
    run("process.py")
    if args.prepare_only:
        return
    flags = (
        ["--eval-only"]
        if args.eval_only
        else (["--exclude-current"] if args.exclude_current else [])
    )
    run("run.py", "--out", str(out), *flags)
    for script in ("inspect_features.py", "reading_checks.py", "aml_eval.py"):
        run(script, "--out", str(out))


if __name__ == "__main__":
    main()
