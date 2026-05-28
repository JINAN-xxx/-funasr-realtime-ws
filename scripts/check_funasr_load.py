from __future__ import annotations

import argparse
import faulthandler
import sys
import time
from pathlib import Path

faulthandler.enable()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether the local FunASR model can be loaded.")
    parser.add_argument("--model-dir", default="FunAudioLLM/Fun-ASR-Nano-2512")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print(f"python={sys.executable}", flush=True)
    print(f"device={args.device}", flush=True)

    import torch

    print(f"torch={torch.__version__}", flush=True)
    print(f"cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}", flush=True)

    from ars.compat import patch_funasr_checkpoint_loader

    patch_funasr_checkpoint_loader()
    from funasr import AutoModel

    started_at = time.perf_counter()
    print("loading_model=true", flush=True)
    model = AutoModel(
        model=args.model_dir,
        trust_remote_code=True,
        disable_update=True,
        device=args.device,
    )
    print(f"loaded_model={type(model)} elapsed={time.perf_counter() - started_at:.3f}s", flush=True)


if __name__ == "__main__":
    main()
