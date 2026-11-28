"""Create a perception initialization checkpoint from the official ResNet34 encoder."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navsim.agents.surround_perception.checkpoint_converter import convert_checkpoint
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--config", type=Path, help="Optional JSON overrides for SurroundPerceptionConfig")
    args = parser.parse_args()
    overrides = json.loads(args.config.read_text()) if args.config else {}
    config = replace(SurroundPerceptionConfig(), **overrides)
    report = convert_checkpoint(args.source, args.output, config)
    print(f"Loaded {len(report['loaded'])} tensors. Report {args.output}.json")


if __name__ == "__main__":
    main()
