from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DEFAULT_MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512"
DEFAULT_TARGET_DIR = Path("FunAudioLLM") / "Fun-ASR-Nano-2512"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the local FunASR model from ModelScope.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="ModelScope model id.")
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR, help="Local model directory.")
    parser.add_argument("--force", action="store_true", help="Replace target directory if it already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_dir = args.target_dir.expanduser().resolve()

    if target_dir.exists() and not args.force:
        print(f"Model directory already exists: {target_dir}")
        print("Use --force to replace it.")
        return

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    from modelscope.hub.snapshot_download import snapshot_download

    downloaded_path = Path(
        snapshot_download(
            args.model_id,
            local_dir=str(target_dir),
        )
    )
    print(f"Downloaded {args.model_id} to {downloaded_path}")


if __name__ == "__main__":
    main()
