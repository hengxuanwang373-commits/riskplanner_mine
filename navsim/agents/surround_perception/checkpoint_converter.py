import json
from dataclasses import asdict
from pathlib import Path

import torch

from .surround_perception_model import SurroundPerceptionModel


def convert_checkpoint(source, output, config):
    source, output = Path(source), Path(output)
    report_path = output.with_suffix(output.suffix + ".json")
    if output.resolve() == source.resolve() or report_path.resolve() == source.resolve():
        raise ValueError("Choose a new path for the perception checkpoint and report")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    model = SurroundPerceptionModel(config, initialize_image=False)
    raw = torch.load(source, map_location="cpu", weights_only=True)
    state = raw.get("state_dict", raw.get("model_state_dict", raw.get("model", raw)))
    encoder = model.backbone.image_encoder.state_dict()
    report = dict(source=str(source), loaded={}, skipped={}, shape_mismatch={}, missing=[], unexpected=[])
    selected = {}
    for original, value in state.items():
        wrappers = {"module", "agent", "meanfuser_model", "model", "_backbone", "backbone",
                    "image_encoder", "resnet", "resnet34"}
        parts = original.split(".")
        first = next((index for index, part in enumerate(parts) if part not in wrappers), len(parts))
        key = ".".join(parts[first:])
        if key in encoder:
            if key in selected:
                raise ValueError(f"Duplicate encoder weight {key}")
            if value.shape == encoder[key].shape:
                selected[key] = value
                report["loaded"][original] = f"backbone.image_encoder.{key}"
            else:
                report["shape_mismatch"][original] = [list(value.shape), list(encoder[key].shape)]
        elif "meanfuser_model" in parts[:first] or key.startswith(("fc.", "classifier.")):
            report["skipped"][original] = "Outside the default ResNet34 feature transfer"
        else:
            report["unexpected"].append(original)
    report["missing"] = sorted(set(encoder) - set(selected))
    report["new_model_parameters"] = sorted(key for key in model.state_dict()
                                            if not key.startswith("backbone.image_encoder."))
    output.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
    if report["missing"]:
        raise ValueError(f"ResNet34 transfer incomplete. See {report_path}")
    model.backbone.image_encoder.load_state_dict(selected, strict=True)
    with output.open("xb") as stream:
        torch.save({"state_dict": model.state_dict(), "config": asdict(config)}, stream)
    return report
