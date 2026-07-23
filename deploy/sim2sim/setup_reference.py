#!/usr/bin/env python3
"""Fetch visual G1 MuJoCo assets without vendoring third-party binaries."""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

REPOSITORY = "https://github.com/jie0110/hiking-in-the-wild-sim2sim.git"
REVISION = "557d07479d76a6a077b142636fba9d1de58c7e06"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESTINATION = ROOT / "third_party" / "hiking-in-the-wild-sim2sim"


def run(*command: str, cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    destination = parser.parse_args().destination.resolve()
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--filter=blob:none", REPOSITORY, str(destination))
    elif not (destination / ".git").is_dir():
        raise RuntimeError(f"Destination exists but is not a git checkout: {destination}")
    revision_exists = subprocess.run(
        ("git", "cat-file", "-e", f"{REVISION}^{{commit}}"), cwd=destination, check=False
    ).returncode == 0
    if not revision_exists:
        run("git", "fetch", "origin", REVISION, "--depth", "1", cwd=destination)
    run("git", "checkout", "--detach", REVISION, cwd=destination)
    print(f"Visual sim2sim reference ready: {destination}\nrevision: {REVISION}")


if __name__ == "__main__":
    main()
