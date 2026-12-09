"""Refine token-keyed MeanFuser trajectories, visualize READ and optionally score PDMS."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navsim.agents.read_plug_and_play.config import DT, OUTPUT, RefinerConfig, VELOCITY
from navsim.agents.read_plug_and_play.runtime import configure, gpu_inventory, output_path, verify_frozen, write_json


def _score(rows, root):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    cache = MetricCacheLoader(root)
    poses = TrajectorySampling(num_poses=8, interval_length=DT)
    simulation = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator, scorer = PDMSimulator(simulation), PDMScorer(simulation)
    report = []
    for row in rows:
        metric = cache.get_from_token(row["token"])
        result = {"token": row["token"]}
        for key in ("baseline", "refined"):
            if key == "refined" and not row["changed"]:
                result[key] = dict(result["baseline"])
                continue
            scores = asdict(pdm_score(metric, Trajectory(row[key].numpy(), poses),
                                      simulation, simulator, scorer))
            result[key] = {name: float(value) for name, value in scores.items()}
        report.append(result)
    return report


def _plot(token, field, baseline, refined, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from navsim.agents.read_plug_and_play.gaussian_field import dense_risk

    risk = dense_risk(field)[0].mean(dim=0).cpu().numpy()
    fig, axis = plt.subplots(figsize=(7.5, 7), layout="constrained")
    image = axis.imshow(risk.T, extent=(-32, 32, -32, 32), origin="lower", cmap="inferno")
    for name, path, color in (("MeanFuser", baseline, "#72d3ff"), ("READ refined", refined, "#37efb1")):
        path = path.cpu().numpy()
        axis.plot([0, *path[:, 0]], [0, *path[:, 1]], "o-", color=color, label=name, markersize=4)
    for edge in (-30, 30):
        axis.axhline(edge, color="white", alpha=0.35, linewidth=0.8)
        axis.axvline(edge, color="white", alpha=0.35, linewidth=0.8)
    axis.set(xlabel="Ego x (m)", ylabel="Ego y (m)", title=f"Mean risk across 0.5–4.0 s · {token}")
    axis.legend(loc="upper left")
    fig.colorbar(image, ax=axis, label="Additive risk")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Stage 1 READ model checkpoint")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Torch file with tokens [N], trajectory [N,8,3], and optional candidates and arm_scores")
    parser.add_argument("--split", choices=("train", "val", "navtest_pdms"), default="val")
    parser.add_argument("--mode", choices=("single", "candidate_plus_refine"), default="single")
    parser.add_argument("--rho", type=float, default=0.25)
    parser.add_argument("--disabled", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--visualize", type=int, default=8, help="Number of token plots to write")
    parser.add_argument("--metric-cache", type=Path, help="Score PDMS only when a metric-cache root is supplied")
    parser.add_argument("--output", type=Path, default=OUTPUT / "vis_diagnostics")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.visualize < 0:
        parser.error("Batch size must be positive and visualization count must be nonnegative")
    if args.device == "cuda":
        print(gpu_inventory(), flush=True)
    verify_frozen()

    import torch
    from torch.utils.data import default_collate
    from navsim.agents.read_plug_and_play.aux_cache import save_shard
    from navsim.agents.read_plug_and_play.dataset import READCacheDataset
    from navsim.agents.read_plug_and_play.gaussian_field import GaussianRiskField, Primitives
    from navsim.agents.read_plug_and_play.refiner import TrajectoryRefiner, mean_risk
    from navsim.agents.read_plug_and_play.uncertainty_priors import Calibration, uncertainty_priors

    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.set_float32_matmul_precision("highest")
    data = torch.load(args.predictions, map_location="cpu", weights_only=True)
    tokens = data["tokens"]
    baseline = data["trajectory"]
    if not tokens or len(set(tokens)) != len(tokens) or baseline.shape != (len(tokens), 8, 3):
        parser.error("Predictions require unique tokens and matching [N,8,3] poses")
    if not torch.isfinite(baseline).all():
        parser.error("Baseline trajectories must contain finite coordinates and headings")
    if args.mode == "candidate_plus_refine" and not {"candidates", "arm_scores"} <= data.keys():
        parser.error("Candidate mode requires external MeanFuser proposals and ARM scores in the prediction file")
    dataset = READCacheDataset(args.split, supervision=False)
    index = {token: row for row, token in enumerate(dataset.manifest["tokens"])}
    unknown = set(tokens) - index.keys()
    if unknown:
        parser.error(f"{len(unknown)} input tokens are missing from the {args.split} cache")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GaussianRiskField().to(device).requires_grad_(False).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    calibration = Calibration.load(checkpoint["calibrated"])
    refiner = TrajectoryRefiner(RefinerConfig(enabled=not args.disabled, mode=args.mode, rho=args.rho))
    destination = output_path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for start in range(0, len(tokens), args.batch_size):
            block = tokens[start:start + args.batch_size]
            batch = default_collate([dataset[index[token]] for token in block])
            batch = {key: tensor.to(device) for key, tensor in batch.items() if isinstance(tensor, torch.Tensor)}
            priors = uncertainty_priors(batch, calibration)
            network_input = torch.cat((batch["bev_feature"].float(), priors), dim=1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                field = model(network_input, batch["ego_status"])
            poses = baseline[start:start + len(block)].to(device)
            extra = ({key: data[key][start:start + len(block)].to(device) for key in ("candidates", "arm_scores")}
                     if args.mode == "candidate_plus_refine" else {})
            refined = refiner(field, poses, batch["ego_status"][:, VELOCITY], **extra)
            risks_before, risks_after = mean_risk(field, poses), mean_risk(field, refined)
            for i, token in enumerate(block):
                rows.append({"token": token, "baseline": poses[i].cpu(), "refined": refined[i].cpu(),
                             "risk_before": risks_before[i].item(), "risk_after": risks_after[i].item(),
                             "changed": not torch.equal(poses[i], refined[i])})
                if start + i < args.visualize:
                    single = Primitives(*(part[i:i + 1] for part in field))
                    _plot(token, single, poses[i], refined[i], destination / f"scene_{start+i:05d}.png")
    save_shard(destination / "refined_trajectories.pt", {"rows": rows})
    scores = _score(rows, args.metric_cache) if args.metric_cache else []
    result = {"split": args.split, "refiner": asdict(refiner.config), "frames": len(rows),
              "changed": sum(row["changed"] for row in rows),
              "risk_before": sum(row["risk_before"] for row in rows) / len(rows),
              "risk_after": sum(row["risk_after"] for row in rows) / len(rows)}
    if scores:
        write_json(destination / "pdms_by_token.json", scores)
        result["pdms"] = {
            mode: {name: sum(row[mode][name] for row in scores) / len(scores) for name in scores[0][mode]}
            for mode in ("baseline", "refined")
        }
    verify_frozen()
    write_json(destination / "summary.json", result)


if __name__ == "__main__":
    main()
