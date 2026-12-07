#!/usr/bin/env python3
"""Train and evaluate Luna V1 from the mixed pretraining checkpoint."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runtime import configure_device
from train.sft_workflow import load_sft_config, run_sft_workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--run-name", default="luna-v1-repro")
    parser.add_argument("--device")
    args = parser.parse_args()
    try:
        settings = load_sft_config(args.config)
        if args.device is not None:
            settings["device"] = args.device
        target = configure_device(settings["device"])
        result = run_sft_workflow(settings, target, run_name=args.run_name, init=args.init)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
