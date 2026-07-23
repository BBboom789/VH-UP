"""Download the official Hiking in the Wild motion reference and ONNX policies."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import gdown


FILE_ID = "10tQylYHdKLVDVnmVHrygLB70neHnPdoF"
EXPECTED_FILES = (
    "parkour_motion_reference/parkour_motion_without_run.yaml",
    "parkour_motion_reference/parkour_motion_without_run_retargetted.npz",
    "checkpoints/parkour_onboard_preview_stair/exported/0-depth_encoder.onnx",
    "checkpoints/parkour_onboard_preview_stair/exported/actor.onnx",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download and replace existing files.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "data" / "hiking-in-the-wild"
    archive = project_root / "data" / "downloads" / "hiking-in-the-wild_Data_and_Model.zip"

    if not args.force and all((output_dir / name).is_file() for name in EXPECTED_FILES):
        print(f"Official visual-stairs assets already exist at: {output_dir}")
        return

    archive.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading the official Hiking in the Wild Data & Model package...")
    gdown.download(id=FILE_ID, output=str(archive), quiet=False)

    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            prefix = "data&model/"
            if member.is_dir() or not member.filename.startswith(prefix):
                continue
            relative_name = member.filename[len(prefix) :]
            target = output_dir / relative_name
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)

    missing = [name for name in EXPECTED_FILES if not (output_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Downloaded archive is missing expected files: {missing}")
    print(f"Official visual-stairs assets installed at: {output_dir}")


if __name__ == "__main__":
    main()
