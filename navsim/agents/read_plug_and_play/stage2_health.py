"""Standalone Gaussian field diagnostics on the frozen validation split."""

import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import DT, FRAMES, GRID, LOGS, LOSS_WEIGHTS, OUTPUT, REPO, STEPS, VELOCITY
from .runtime import configure, write_json
from .stage2_baseline import METRICS, METRIC_CACHE, PREDICTIONS, val_by_log

REGIONS = ("static", "dynamic", "clear_drivable")
TRAJECTORIES = ("expert", "meanfuser", "high_residual_cv")
RISK_TYPES = ("path_mean", "terminal_in_fov", "t4_in_fov")
FRACTIONS = (0.01, 0.02, 0.05, 0.10)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 703219
GRID_BINS = 2048
HEALTH = OUTPUT / "val_risk_field_health_metrics.json"
REPORTS = OUTPUT / "codex_reports"


def trajectory_stats(field, poses, valid):
    import torch
    from .gaussian_field import ego_risk
    from .losses import in_fov

    inside = valid & in_fov(poses[..., :2]) & torch.isfinite(poses).all(dim=-1)
    risk = ego_risk(field, torch.where(inside[..., None], poses, 0.0)).masked_fill(~inside, 0.0)
    count = inside.sum(dim=1)
    path = (risk.sum(dim=1) / count.clamp_min(1)).masked_fill(count == 0, torch.nan)
    last = torch.where(inside, torch.arange(STEPS, device=poses.device), -1).amax(dim=1)
    terminal = risk.gather(1, last.clamp_min(0)[:, None]).squeeze(1).masked_fill(last < 0, torch.nan)
    fixed = risk[:, -1].masked_fill(~inside[:, -1], torch.nan)
    return torch.stack((path, terminal, fixed), dim=-1)


def grid_metrics(field, batch, log_index, scored):
    import torch
    from .gaussian_field import dense_risk

    dense = dense_risk(field)
    static = batch["static_mask"][:, None].expand_as(dense)
    dynamic = batch["dynamic_mask"]
    clear = batch["drivable_mask"][:, None] & ~(static | dynamic)
    strata = (static, dynamic, clear)
    mass = torch.stack([dense.masked_fill(~mask, 0).sum(dim=(2, 3), dtype=torch.float64)
                        for mask in strata], dim=1)
    counts = torch.stack([mask.sum(dim=(2, 3)) for mask in strata], dim=1)

    # Keep a per-log risk histogram for bootstrap. Transform risk onto [0,1)
    # to retain resolution near zero and accommodate unbounded additive risk.
    bins = (GRID_BINS * dense / (1 + dense)).long().clamp_(0, GRID_BINS - 1)
    background_bin = 2 * LOGS["val"] * GRID_BINS
    offsets = log_index[:, None, None, None] * GRID_BINS
    scored_bin = LOGS["val"] * GRID_BINS
    skipped_cells = background_bin + torch.arange(GRID * GRID, device=dense.device).reshape(GRID, GRID)
    histogram_size = background_bin + GRID * GRID
    histograms = []
    for mask in strata:
        ids = torch.where(mask, bins + offsets, skipped_cells)
        all_counts = torch.bincount(ids.flatten(), minlength=histogram_size)
        sub_ids = torch.where(mask & scored[:, None, None, None], bins + offsets + scored_bin, skipped_cells)
        sub_counts = torch.bincount(sub_ids.flatten(), minlength=histogram_size)
        histograms.append((all_counts + sub_counts)[:background_bin].reshape(2, LOGS["val"], GRID_BINS))
    return mass, counts, torch.stack(histograms, dim=2)


def health_worker(rank, val_tokens, token_logs, scored, output):
    import torch

    from .aux_cache import save_shard
    from .dataset import READCacheDataset, load_residual_scales
    from .gaussian_field import GaussianRiskField
    from .losses import _yaw_weight
    from .stage2_training import BATCH, MODELS, batches, forward, prefetch, shard_plan

    configure()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dataset = READCacheDataset("val")
    if dataset.manifest["tokens"] != val_tokens:
        raise ValueError("Risk-health predictions differ from the frozen validation token order")
    orders, _, _ = shard_plan(dataset)
    order = orders[rank]
    scales = load_residual_scales().to(device)
    poses = torch.load(PREDICTIONS / "predictions.pt", map_location="cpu", weights_only=True)["tau_0"]
    all_valid = torch.ones((BATCH, STEPS), dtype=torch.bool, device=device)
    time = DT * torch.arange(1, STEPS + 1, device=device, dtype=torch.float32)
    kept = {model: {"risks": [], "grid_sum": [], "grid_count": [],
                    "grid_hist": torch.zeros((2, LOGS["val"], len(REGIONS), GRID_BINS),
                                             dtype=torch.int64, device=device)} for model in MODELS}
    networks = {}
    from .uncertainty_priors import Calibration
    for name, calibrated in MODELS.items():
        checkpoint = torch.load(OUTPUT / "checkpoints" / name / "best.pt", map_location=device, weights_only=True)
        if checkpoint["calibrated"] != calibrated or checkpoint["loss_weights"] != LOSS_WEIGHTS:
            raise ValueError(f"{name} checkpoint does not match Stage 2 configuration")
        network = GaussianRiskField().to(device, memory_format=torch.channels_last).eval()
        network.load_state_dict(checkpoint["model"], strict=True)
        networks[name] = (network, Calibration.load(calibrated=calibrated))
        del checkpoint

    select_cv = []
    with torch.inference_mode():
        for step, batch in enumerate(prefetch(dataset, batches(order), drivable=True)):
            indices = order[step * BATCH:step * BATCH + len(batch["bev_feature"])]
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            baseline = poses[indices].to(device)
            gt, valid = batch["gt_trajectory"].float(), batch["gt_trajectory_mask"].bool()
            velocity = batch["ego_status"][:, VELOCITY].float()
            xy = velocity[:, None, :] * time[None, :, None]
            heading = torch.where(velocity.norm(dim=-1) > 0.1,
                                  torch.atan2(velocity[:, 1], velocity[:, 0]), 0.0)
            cv = torch.cat((xy, heading[:, None, None].expand(-1, STEPS, 1)), dim=-1)
            yaw = _yaw_weight(gt[..., 2], valid)
            residual = ((xy[:, -1] - gt[:, -1, :2]).norm(dim=-1) / scales[-1]).clamp(0.0, 1.0)
            high = valid[:, -1] & (yaw > 0.5) & (residual >= 0.8)
            select_cv.append(high.cpu())
            log_index = torch.as_tensor(token_logs[indices], device=device)
            pdms_scored = torch.as_tensor(scored[indices], device=device)
            bev = batch["bev_feature"].float()
            for name, (network, calibration) in networks.items():
                result = kept[name]
                field = forward(network, batch, calibration, bev=bev)
                statistics = torch.stack((
                    trajectory_stats(field, gt, valid),
                    trajectory_stats(field, baseline, all_valid[:len(baseline)]),
                    trajectory_stats(field, cv, valid),
                ), dim=1)
                mass, counts, hist = grid_metrics(field, batch, log_index, pdms_scored)
                result["risks"].append(statistics.cpu())
                result["grid_sum"].append(mass.cpu())
                result["grid_count"].append(counts.cpu())
                result["grid_hist"].add_(hist)
            if step % 20 == 0:
                print(f"Val health rank {rank}: {step * BATCH + len(batch['bev_feature'])}/{len(order)} frames", flush=True)
    for result in kept.values():
        for key in ("risks", "grid_sum", "grid_count"):
            result[key] = torch.cat(result[key])
        result["grid_hist"] = result["grid_hist"].cpu()
    save_shard(output / f"rank{rank}.pt", {"indices": order.tolist(), "models": kept,
                                          "cv_selected": torch.cat(select_cv)})


def distribution(values):
    valid = values[np.isfinite(values)]
    return {"requested": len(values), "n": len(valid),
            "mean": float(valid.mean(dtype=np.float64)) if len(valid) else None,
            **{key: float(np.quantile(valid, quantile)) if len(valid) else None
               for key, quantile in (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99))}}


def exact_curve(labels, scores, logs):
    if not len(scores):
        empty = np.zeros((0, LOGS["val"]), dtype=np.int32)
        return scores, empty, empty
    order = np.argsort(scores, kind="stable")[::-1]
    scores, labels, logs = scores[order], labels[order], logs[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores))]
    positives = np.zeros((len(starts), LOGS["val"]), dtype=np.int32)
    negatives = np.zeros_like(positives)
    score_group = np.cumsum(np.r_[True, np.diff(scores) != 0]) - 1
    np.add.at(positives, (score_group[labels], logs[labels]), 1)
    np.add.at(negatives, (score_group[~labels], logs[~labels]), 1)
    return scores[starts], positives, negatives


def interpolate_rank(scores, counts, rank):
    cumulative = np.cumsum(counts)
    low, high = int(np.floor(rank)), int(np.ceil(rank))
    lo_idx, hi_idx = np.searchsorted(cumulative, [low, high], side="right")
    return float(scores[lo_idx] + (rank - low) * (scores[hi_idx] - scores[lo_idx]))


def curve_values(scores, positive, negative):
    p, n = int(positive.sum()), int(negative.sum())
    if not p or not n:
        return None
    total = positive + negative
    tp = np.cumsum(positive)
    fp = np.cumsum(negative)
    precision = np.divide(tp, fp + tp, where=(fp + tp) != 0, out=np.zeros_like(tp, dtype=float))
    auroc = np.dot(positive.astype(float), n - fp + 0.5 * negative) / (p * n)
    pr = np.dot(positive.astype(float), precision) / p
    tails = {}
    for fraction in FRACTIONS:
        threshold = interpolate_rank(scores, total, (p + n - 1) * fraction)
        selection = np.searchsorted(-scores, -threshold, side="left")
        hits, false = (int(tp[selection - 1]), int(fp[selection - 1])) if selection else (0, 0)
        tpr, fpr = hits / p, false / n
        tails[f"top_{round(100 * fraction)}pct"] = {
            "threshold": threshold, "selected_positives": hits, "selected_negatives": false,
            "actual_selected_fraction": (hits + false) / (p + n),
            "recall": tpr, "false_positive_rate": fpr,
            "precision": hits / (hits + false) if hits + false else None,
            "enrichment_ratio": tpr / fpr if fpr else None,
            "infinite_enrichment": not fpr and hits > 0,
        }
    return {"positives": p, "negatives": n, "auroc": float(auroc), "auprc": float(pr), "tails": tails}


def comparisons(a, b, replicates_a, replicates_b):
    a, b = float(a), float(b)
    replicates_a, replicates_b = np.asarray(replicates_a), np.asarray(replicates_b)
    delta = a - b
    bootstrap_delta = replicates_a - replicates_b

    def interval(values):
        return [float(value) for value in np.quantile(values, (0.025, 0.975))] if len(values) else None

    return {"A_minus_B": delta, "A_ci95": interval(replicates_a), "B_ci95": interval(replicates_b),
            "delta_ci95": interval(bootstrap_delta), "valid_draws": len(bootstrap_delta),
            "p_two_sided": ((1 + int(np.count_nonzero(np.abs(bootstrap_delta - delta) >= abs(delta))))
                            / (1 + len(bootstrap_delta))) if len(bootstrap_delta) else None}


def bootstrap_weights(active_logs):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(active_logs, size=(BOOTSTRAP_DRAWS, len(active_logs)), replace=True)
    return np.stack([np.bincount(draw, minlength=LOGS["val"]) for draw in draws]).astype(np.int32)


def curve_comparison(curves, active_logs):
    observed = [curve_values(x, p.sum(axis=1), n.sum(axis=1)) for x, p, n in curves]
    if not all(observed):
        return {"A": observed[0], "B": observed[1], "paired_bootstrap": None}
    draws = bootstrap_weights(active_logs)
    keys = ("auroc", *(f"top_{round(100 * p)}pct" for p in FRACTIONS))

    def flatten(metrics):
        return [metrics["auroc"], *(metrics["tails"][key]["recall"] for key in keys[1:])]

    paired_a, paired_b = [], []
    # Matrix multiplication in blocks keeps peak memory bounded and preserves
    # duplicate-log frequency in each clustered bootstrap draw.
    for first in range(0, len(draws), 64):
        weight = draws[first:first + 64].T.astype(np.float64)
        weighted = [(x, p @ weight, n @ weight) for x, p, n in curves]
        for j in range(weight.shape[1]):
            a, b = [curve_values(x, p[:, j], n[:, j]) for x, p, n in weighted]
            if a is not None and b is not None:
                paired_a.append(flatten(a))
                paired_b.append(flatten(b))
    a_draws = np.asarray(paired_a).reshape(-1, len(keys))
    b_draws = np.asarray(paired_b).reshape(-1, len(keys))
    bootstrap = {key: comparisons(a, b, a_draws[:, i], b_draws[:, i])
                 for i, (key, a, b) in enumerate(zip(keys, flatten(observed[0]), flatten(observed[1])))}
    return {"A": observed[0], "B": observed[1], "paired_bootstrap": bootstrap}


def compare_trajectory(a, b, positive, negative, log_index):
    keep = (positive | negative) & np.isfinite(a) & np.isfinite(b)
    labels, logs = positive[keep], log_index[keep]
    curves = [exact_curve(labels, values[keep], logs) for values in (a, b)]
    result = curve_comparison(curves, np.unique(logs))
    result.update(requested_positives=int(positive.sum()), requested_negatives=int(negative.sum()),
                  excluded_missing_risk=int((positive | negative).sum() - keep.sum()))
    return result


def paired_expert(risks, collision, log_index):
    margins = [values[:, 1, 0] - values[:, 0, 0] for values in risks]
    keep = collision & np.isfinite(margins[0]) & np.isfinite(margins[1])
    compare = np.concatenate((keep, keep))
    labels = np.concatenate((keep, np.zeros_like(keep)))
    logs = np.concatenate((log_index, log_index))
    a, b = [np.concatenate((values[:, 1, 0], values[:, 0, 0])) for values in risks]
    result = compare_trajectory(a, b, labels, compare & ~labels, logs)
    result["requested_pairs"] = int(collision.sum())
    result["excluded_pairs"] = int(collision.sum() - keep.sum())
    groups = log_index[keep]
    if len(groups):
        draws = bootstrap_weights(np.unique(groups))
        n = np.bincount(groups, minlength=LOGS["val"])
        resamples = {"fraction_higher": [], "mean_margin": []}
        values = {"fraction_higher": [], "mean_margin": []}
        for label, margin in zip(("A", "B"), margins):
            margin = margin[keep]
            result[label]["paired_risk_margin"] = distribution(margin)
            result[label]["fraction_meanfuser_higher"] = float((margin > 0).mean())
            result[label]["fraction_tied"] = float((margin == 0).mean())
            for key, data in (("fraction_higher", margin > 0), ("mean_margin", margin)):
                sums = np.bincount(groups, weights=data, minlength=LOGS["val"])
                values[key].append(float(data.mean()))
                resamples[key].append((draws @ sums) / (draws @ n))
        for key in values:
            result["paired_bootstrap"][key] = comparisons(*values[key], *resamples[key])
    return result


def grid_summary(sums, counts, histograms, log_index, scored):
    scores = np.arange(GRID_BINS, dtype=np.float64) / GRID_BINS
    descending = (scores / (1 - scores))[::-1]
    output = {}
    for cohort_index, (cohort, selection) in enumerate((("all_val", np.ones(len(scored), dtype=bool)),
                                                      ("pdms_scored", scored))):
        active = np.unique(log_index[selection])
        draws = bootstrap_weights(active)
        cohort_output = {}
        for i, region in enumerate(REGIONS):
            region_output, estimates, replicates = {}, [], []
            for m, model in enumerate(("A", "B")):
                numerators = sums[m][selection, i]
                denominators = counts[m][selection, i]
                numerator = numerators.sum(axis=0)
                denominator = denominators.sum(axis=0)
                if histograms[m][cohort_index, :, i].sum() != denominator.sum() or not denominator.sum():
                    raise ValueError(f"Inconsistent cell support for {model}/{cohort}/{region}")
                mean = float(numerator.sum() / denominator.sum())
                region_output[model] = {"mean": mean, "cells": int(denominator.sum()),
                                        "mean_by_timestep": np.divide(numerator, denominator).tolist(),
                                        "cells_by_timestep": denominator.tolist()}
                group = log_index[selection]
                p = np.bincount(group, weights=numerators.sum(axis=1), minlength=LOGS["val"])
                c = np.bincount(group, weights=denominators.sum(axis=1), minlength=LOGS["val"])
                estimates.append(mean)
                replicates.append((draws @ p) / (draws @ c))
            region_output["paired_bootstrap"] = comparisons(*estimates, *replicates)
            if region != "clear_drivable":
                curves = []
                for hist in histograms:
                    positive = hist[cohort_index, :, i, ::-1].T
                    negative = hist[cohort_index, :, 2, ::-1].T
                    occupied = (positive + negative).any(axis=1)
                    curves.append((descending[occupied], positive[occupied], negative[occupied]))
                region_output["discrimination_against_clear_drivable"] = curve_comparison(curves, active)
            cohort_output[region] = region_output
        output[cohort] = cohort_output
    return output


def histories(require_complete=True, *, output=OUTPUT):
    import torch
    from .stage2_training import EPOCHS, MODELS

    result = {}
    for alias, (name, calibration) in zip(("A", "B"), MODELS.items()):
        directory = output / "checkpoints" / name
        saved = json.loads((directory / "history.json").read_text())
        epochs = saved["epochs"]
        settings = saved["settings"]
        smoke_batches = settings.get("smoke_batches")
        if require_complete and (smoke_batches or [row["epoch"] for row in epochs] != list(range(1, EPOCHS + 1))):
            raise ValueError(f"{name}: training history does not contain all 10 epochs")
        train_frames, val_frames = FRAMES["train"], FRAMES["val"]
        if smoke_batches:
            batch = settings["batch_per_rank"]
            train_frames = smoke_batches * batch * settings["world_size"]
            val_frames = sum(min(batch, rank["frames_read"]) for rank in settings["val_shards_by_rank"])
        if not epochs or any(row["val_frames"] != val_frames or row["train_frames"] != train_frames for row in epochs):
            raise ValueError(f"{name}: training or validation coverage is incomplete")
        best = min(epochs, key=lambda row: row["val_total"])
        for filename, expected in (("best.pt", best), ("last.pt", epochs[-1])):
            checkpoint = torch.load(directory / filename, map_location="cpu", weights_only=True, mmap=True)
            if (checkpoint["epoch"] != expected["epoch"] or checkpoint["val_total"] != expected["val_total"]
                    or checkpoint["calibrated"] != calibration or checkpoint["settings"] != saved["settings"]):
                raise ValueError(f"{name}: {filename} disagrees with its validation history")
        result[alias] = {**saved, "name": name, "best_epoch": best["epoch"], "best_val_total": best["val_total"]}
    if [row["order_sha256"] for row in result["A"]["epochs"]] != [
            row["order_sha256"] for row in result["B"]["epochs"]]:
        raise ValueError("Model A and Model B used different shard and batch orders")
    settings = [{key: value for key, value in model["settings"].items() if key != "calibrated"}
                for model in result.values()]
    if settings[0] != settings[1]:
        raise ValueError("Model A and Model B differ in training settings or initialization")
    for epoch in result["A"]["epochs"]:
        shard_lists = [rank["shards"] for rank in epoch["shards_by_rank"]]
        if len({shard for rank in shard_lists for shard in rank}) != 282 or sum(map(len, shard_lists)) != 282:
            raise ValueError(f"Invalid disjoint shard coverage, epoch {epoch['epoch']}")
    return result


def health():
    from tempfile import TemporaryDirectory
    import torch

    started = perf_counter()
    torch.set_num_threads(1)
    trained = histories()
    logs, manifest = val_by_log()
    tokens = manifest["tokens"]
    positions = {token: index for index, token in enumerate(tokens)}
    token_logs = np.zeros(len(tokens), dtype=np.int64)
    for i, values in enumerate(logs.values()):
        token_logs[[positions[token] for token in values]] = i

    expected = json.loads((METRIC_CACHE / "manifest.json").read_text())
    pdms = np.full((len(tokens), 3), np.nan)
    with (PREDICTIONS / "val_baseline_pdms.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if {row["token"]: row["log_name"] for row in rows} != {
            row["token"]: row["log_name"] for row in expected["rows"]} or len(rows) != expected["num_scenes"]:
        raise ValueError("Baseline CSV and validation metric cache differ")
    for row in rows:
        pdms[positions[row["token"]]] = [float(row[METRICS[key]]) for key in ("NC", "DAC", "TTC")]
    scored = np.isfinite(pdms).all(axis=1)
    safe = scored & (pdms == 1).all(axis=1)
    failures = scored & (pdms < 1).any(axis=1)
    coll, dac, ttc = (scored & (pdms[:, i] < 1) for i in range(3))
    coll_offroad = coll | dac
    if not np.array_equal(safe | failures, scored):
        raise ValueError("PDMS safety groups do not partition the scored scenes")

    with TemporaryDirectory(prefix="val-health-", dir=OUTPUT) as temporary:
        temp = Path(temporary)
        torch.multiprocessing.spawn(health_worker, args=(tokens, token_logs, scored, temp), nprocs=4, join=True)
        shards = [torch.load(temp / f"rank{rank}.pt", weights_only=True) for rank in range(4)]
    indices = np.asarray([index for shard in shards for index in shard["indices"]])
    order = np.argsort(indices)
    if not np.array_equal(indices[order], np.arange(FRAMES["val"])):
        raise ValueError("Health inference did not cover all validation frames once")
    cv = np.concatenate([shard["cv_selected"].numpy() for shard in shards])[order]
    risks, grid_sums, grid_counts, grid_hist = [], [], [], []
    for model in trained.values():
        blocks = [shard["models"][model["name"]] for shard in shards]
        for key, output in (("risks", risks), ("grid_sum", grid_sums), ("grid_count", grid_counts)):
            output.append(torch.cat([block[key] for block in blocks]).numpy()[order])
        grid_hist.append(sum(block["grid_hist"] for block in blocks).numpy())

    full = np.ones(len(tokens), dtype=bool)
    baseline_groups = {"safe": safe, "any_safety_failure": failures, "at_fault_collision": coll,
                       "off_road": dac, "ttc_violation": ttc, "collision_or_off_road": coll_offroad}
    distributions = {}
    for label, values in zip(("A", "B"), risks):
        cohorts = {}
        for cohort, subset in (("all_val", full), ("pdms_scored", scored)):
            groups = {"expert": (0, subset), "meanfuser": (1, subset), "high_residual_cv": (2, subset & cv)}
            if cohort == "pdms_scored":
                groups.update({f"meanfuser_{name}": (1, selection) for name, selection in baseline_groups.items()})
            cohorts[cohort] = {
                name: {risk: distribution(values[selection, trajectory, i])
                       for i, risk in enumerate(RISK_TYPES)}
                for name, (trajectory, selection) in groups.items()
            }
        distributions[label] = cohorts
    print("Health inference complete. Computing paired log-bootstrap statistics.", flush=True)
    checks = {
        "any_failure_vs_safe": compare_trajectory(risks[0][:, 1, 0], risks[1][:, 1, 0], failures, safe, token_logs),
        "collision_or_off_road_vs_safe": compare_trajectory(risks[0][:, 1, 0], risks[1][:, 1, 0],
                                                             coll_offroad, safe, token_logs),
        "collision_or_off_road_vs_same_scene_expert": paired_expert(risks, coll_offroad, token_logs),
    }
    grid = grid_summary(grid_sums, grid_counts, grid_hist, token_logs, scored)
    result = {
        "val_frames": len(tokens), "val_logs": len(logs), "pdms_scenes": int(scored.sum()),
        "pdms_logs": expected["num_logs"], "category_counts": {key: int(value.sum())
                                                               for key, value in baseline_groups.items()},
        "cv_frames": int(cv.sum()), "cv_pdms_frames": int((cv & scored).sum()),
        "models": {label: {key: value[key] for key in ("name", "best_epoch", "best_val_total")}
                   for label, value in trained.items()},
        "method": {
            "risk": "FP32 additive Gaussian field averaged over 3 equal-weight ego discs",
            "fov": "Inclusive [-30,30] m on both waypoint-center axes. Reports separate the last valid in-FOV waypoint and t=4 s.",
            "cv": "Valid 4 s expert waypoint, yaw weight > 0.5 and CV 4 s displacement residual / train p90 >= 0.8",
            "grid_free": "Every 0.25 m subcell is drivable and the 1 m cell is outside static and timestep-specific dynamic supervision",
            "grid_scores": "Grid discrimination bins risk/(1+risk) into 2048 equal bins. Grid means use original FP32 risks.",
            "auprc": "Average precision computed by step integration with tied scores grouped",
            "tail": "Select risk strictly above the empirical (1-f) quantile within the comparison pool. Enrichment is TPR/FPR.",
            "bootstrap": "Paired resampling of validation logs with replacement. Percentile intervals and two-sided centered-bootstrap p values.",
            "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "trajectory_distributions": distributions, "trajectory_discrimination": checks,
        "grid": grid, "wall_seconds": perf_counter() - started,
    }
    write_json(HEALTH, result)
    write_health_report(result)
    print(f"Stage 2 field health complete for {len(tokens)} validation frames", flush=True)


def number(value):
    return "—" if value is None else f"{value:.6f}"


def confidence(value):
    return "—" if value is None else "[" + ", ".join(map(number, value)) + "]"


def curve_tables(lines, group, result):
    lines.extend(["", f"#### {group}", ""])
    a, b = result["A"], result["B"]
    if a is None or b is None:
        lines.append("One or both classes have no usable observations.")
        return
    lines.extend([
        f"Positive support {a['positives']:,}. Negative support {a['negatives']:,}.",
        "", "| Model | AUROC | AUPRC |", "|---|---:|---:|",
        *[f"| {label} | {number(row['auroc'])} | {number(row['auprc'])} |"
          for label, row in (("A", a), ("B", b))],
        "", "| Tail | Model | Threshold | TP | FP | Recall | Precision | TPR / FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key in a["tails"]:
        for label, model in (("A", a), ("B", b)):
            row = model["tails"][key]
            enrichment = "∞" if row["infinite_enrichment"] else number(row["enrichment_ratio"])
            lines.append(f"| {key} | {label} | {number(row['threshold'])} | {row['selected_positives']:,} | "
                         f"{row['selected_negatives']:,} | {number(row['recall'])} | "
                         f"{number(row['precision'])} | {enrichment} |")
    lines.extend(["", "| Metric | A − B | 95% CI | Paired p | Draws |", "|---|---:|---:|---:|---:|"])
    for key, row in result["paired_bootstrap"].items():
        lines.append(f"| {key} | {number(row['A_minus_B'])} | {confidence(row['delta_ci95'])} | "
                     f"{number(row['p_two_sided'])} | {row['valid_draws']:,} |")
    if "paired_risk_margin" in a:
        lines.extend(["", "| Model | Fraction MeanFuser higher | Fraction tied | Mean margin | P50 | P90 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for label, row in (("A", a), ("B", b)):
            margin = row["paired_risk_margin"]
            lines.append(f"| {label} | {number(row['fraction_meanfuser_higher'])} | "
                         f"{number(row['fraction_tied'])} | {number(margin['mean'])} | "
                         f"{number(margin['p50'])} | {number(margin['p90'])} |")


def write_health_report(result):
    lines = [
        "# Stage 2 validation risk-field health",
        "",
        f"Both best checkpoints were evaluated on {result['val_frames']:,} frames from {result['val_logs']} "
        f"validation logs. PDMS safety labels cover {result['pdms_scenes']:,} scenes on {result['pdms_logs']} logs.",
        f"Model A is calibrated (epoch {result['models']['A']['best_epoch']}). Model B is uncalibrated "
        f"(epoch {result['models']['B']['best_epoch']}).",
        "",
        "Three-disc risk is averaged across valid waypoint centers in the inclusive ±30 m square. Terminal risk "
        "uses the last valid in-FOV waypoint. The fixed 4.0 s metric requires that specific waypoint to be in FOV. "
        "N gives the number of usable risks for each statistic. The remaining frames in the requested column "
        "have no eligible waypoint for that statistic.",
        "",
        "## Trajectory risk distributions",
    ]
    for label, cohorts in result["trajectory_distributions"].items():
        for cohort, values in cohorts.items():
            lines.extend(["", f"### Model {label}, {cohort}", "",
                          "| Trajectory group | Risk | N | Requested | Mean | P50 | P90 | P95 | P99 |",
                          "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
            for group, risks in values.items():
                for risk, row in risks.items():
                    quantiles = " | ".join(number(row[key]) for key in ("mean", "p50", "p90", "p95", "p99"))
                    lines.append(f"| {group} | {risk} | {row['n']:,} | {row['requested']:,} | {quantiles} |")
    lines.extend([
        "", "## Discrimination and selective-trigger tails", "",
        "Trajectory scores use in-FOV path-mean risk. AUPRC is average precision. The trigger is strictly "
        "above each model's empirical threshold in the indicated comparison pool. Tied values at the "
        "threshold can reduce the selected fraction. Tail enrichment is the positive selection rate divided "
        "by the negative selection rate. The 2,000 paired bootstrap draws resample logs and keep each "
        "same-scene MeanFuser/expert pair together.",
    ])
    for group, scores in result["trajectory_discrimination"].items():
        curve_tables(lines, group, scores)
    lines.extend(["", "## Grid quality", "",
                  "The static mask is evaluated over eight timesteps. The dynamic mask varies by timestep. "
                  "Clear drivable cells have 16 drivable subcells and fall outside both masks. Cell means use the "
                  "original additive field, and grid ROC/PR and tail metrics use 2,048 bins of risk/(1 + risk)."])
    for cohort, regions in result["grid"].items():
        lines.extend(["", f"### {cohort}", "", "| Region | Cells × timesteps | A mean | B mean | A − B | 95% CI |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key, row in regions.items():
            diff = row["paired_bootstrap"]
            lines.append(f"| {key} | {row['A']['cells']:,} | {number(row['A']['mean'])} | "
                         f"{number(row['B']['mean'])} | {number(diff['A_minus_B'])} | {confidence(diff['delta_ci95'])} |")
        for key, row in regions.items():
            if "discrimination_against_clear_drivable" in row:
                curve_tables(lines, f"{key} versus clear drivable", row["discrimination_against_clear_drivable"])
    lines.extend(["", "[Raw JSON metrics](val_risk_field_health_metrics.json)", ""])
    (OUTPUT / "val_risk_field_health_report.md").write_text("\n".join(lines))


def report():
    import subprocess

    trained = histories()
    baseline = json.loads((PREDICTIONS / "val_baseline_pdms_summary.json").read_text())
    health_result = json.loads(HEALTH.read_text())
    verification = json.loads((PREDICTIONS / "cache_verification.json").read_text())
    before = json.loads((REPORTS / "stage2_verify-before.json").read_text())
    after = json.loads((REPORTS / "stage2_verify-after.json").read_text())
    if before != after or len(after) != 3:
        raise ValueError("Frozen asset integrity check failed")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO, text=True).strip()
    tracked_changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, text=True)
    if tracked_changes or (branch, head) != ("全量感知重训+规划0.8499", "7032c19"):
        raise ValueError(f"Tracked working tree or HEAD changed during Stage 2: {tracked_changes}")
    warm_path = REPORTS / "stage2_train_warmup.json"
    warm = json.loads(warm_path.read_text()) if warm_path.is_file() else {}
    train_cache = trained["A"]["settings"]["train_cache"]
    warm_source = warm.get("source", "frozen_mmap")
    warm_source = "frozen_mmap" if warm_source == "mmap" else warm_source
    warm_fields = ("wall_seconds", "tensor_bytes_warmed", "physical_read_bytes")
    warm_summary = []
    if warm_source == train_cache and all(key in warm for key in warm_fields):
        warm_summary.append(f"The training cache warmup took {warm['wall_seconds']:.1f} s for "
                            f"{warm['tensor_bytes_warmed'] / 2**30:.2f} GiB of training tensors and recorded "
                            f"{warm['physical_read_bytes'] / 2**30:.2f} GiB of physical reads.")
    gpu = json.loads((REPORTS / "stage2_gpu_inventory.json").read_text())
    resources = ", ".join(f"{index} ({int(free) / 1024:.2f} GiB free)" for index, _, free, _ in gpu["selected"])
    total_seconds = {label: sum(row["train_seconds"] + row["val_seconds"] for row in model["epochs"])
                     for label, model in trained.items()}
    training_byte_totals = {sum(rank["source_bytes"] for rank in row["shards_by_rank"])
                            for row in trained["A"]["epochs"]}
    if len(training_byte_totals) != 1:
        raise ValueError("Epoch frozen cache byte totals differ")
    lines = [
        "# Stage 2 training and validation health",
        "",
        f"Branch `{branch}` at `{head}`. The tracked working tree is clean.",
        "",
        "## Paired training",
        "",
        "Models A and B each completed 10 epochs with 3,104,472 parameters, seed 703219, the same per-epoch "
        "batch order, and AdamW (3e-4 peak learning rate, 1e-2 weight decay, one epoch of linear warmup, "
        "cosine decay to 1e-5, and gradient clipping at 1.0). The network used BF16 autocast and the additive "
        "Gaussian field and READ loss used FP32. Each batch used one backward pass per model.",
        "",
        "READ weights were `ndr=1.0, agent=2.0, reg=0.5, gt=1.0, res=1.0`. All 142,982 train "
        "frames and 8,444 validation frames contributed to both models in a single pass per split and epoch. "
        "The four ranks owned disjoint slices "
        "of the seeded shard permutation. The loader shuffled within four-shard windows and exchanged a "
        "bounded number of rows at the tail to fill global batches without dropping or padding samples.",
        "",
        f"The 282 shard files total {next(iter(training_byte_totals)) / 2**30:.2f} GiB per epoch. "
        f"The paired training launch verified GPUs {resources}.",
        *(["The loader read the frozen shard files through mmap and used the Linux page cache."]
          if train_cache == "frozen_mmap" else []),
        *(["Shared volatile Linux memory held the exact training tensors across both models. "
           "Each rank loaded only its assigned shards."] if train_cache == "shared_memory" else []),
        *warm_summary,
        "",
        "| Model | Best epoch | Best validation total | Paired training + validation time |",
        "|---|---:|---:|---:|",
        *[f"| {label} | {item['best_epoch']} | {item['best_val_total']:.7f} | "
          f"{total_seconds[label] / 60:.2f} min |" for label, item in trained.items()],
    ]
    for label, model in trained.items():
        lines.extend(["", f"### Model {label}", "",
                      "| Epoch | Val total | NDR | Agent | Reg | GT | Res | Train s | Val s | Train disk GiB |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in model["epochs"]:
            loss = " | ".join(f"{row[f'val_{key}']:.7f}" for key in ("total", *LOSS_WEIGHTS))
            disk = row["train_physical_read_bytes"] / 2**30
            lines.append(f"| {row['epoch']} | {loss} | {row['train_seconds']:.1f} | "
                         f"{row['val_seconds']:.1f} | {disk:.2f} |")
        lines.extend(["", f"[Epoch history](../checkpoints/{model['name']}/history.json) · "
                      f"[Best checkpoint](../checkpoints/{model['name']}/best.pt) · "
                      f"[Last checkpoint](../checkpoints/{model['name']}/last.pt)"])
    lines.extend([
        "", "## Frozen MeanFuser baseline", "",
        f"MeanFuser inference used `{verification['source']}` for all 8,444 frames. "
        f"The live-camera comparison covered {verification['frames_compared']} frames. "
        f"Proposal capture changed the reference trajectory by {verification['capture_tau_max_abs']:.1f} "
        "and preserved the CUDA RNG state.",
        *([f"The FP32 encoder cache differed from live inference in the official evaluation batches. "
           f"The largest trajectory difference was {verification['evaluation_cache_tau_max_abs']:.9f}."]
          if verification["evaluation_cache_tau_max_abs"] else []),
        "",
        f"PDMS scored {baseline['num_scenes']:,} scenes on {baseline['num_logs']} logs. The NAVSIM SceneFilter "
        "required 4 history frames, 10 future frames, a route, and an interval of one frame. "
        "The CSV stores the checkout's official NAVSIM comfort subscore as `history_comfort`.",
        "",
        "| NC | DAC | DDC | TTC | Comfort | EP | PDMS |", "|---:|---:|---:|---:|---:|---:|---:|",
        "| " + " | ".join(f"{baseline['metrics'][metric]:.8f}" for metric in METRICS) + " |",
        "",
        "[MeanFuser outputs](../val_meanfuser_preds/predictions.pt) · "
        "[32-frame verification](../val_meanfuser_preds/cache_verification.json) · "
        "[Per-scene PDMS](../val_meanfuser_preds/val_baseline_pdms.csv) · "
        "[Metric-cache manifest](../val_metric_cache/manifest.json)",
        *(["[Saved live predictions verification](../val_meanfuser_preds/saved_live_verification.json)"]
          if (PREDICTIONS / "saved_live_verification.json").is_file() else []),
        "", "## Risk field health", "",
    ])
    for group, outcome in health_result["trajectory_discrimination"].items():
        if outcome["paired_bootstrap"]:
            delta = outcome["paired_bootstrap"]["auroc"]
            lines.append(f"- {group} AUROC {number(outcome['A']['auroc'])} for A and "
                         f"{number(outcome['B']['auroc'])} for B. Paired 95% CI for A − B "
                         f"{confidence(delta['delta_ci95'])}, p={number(delta['p_two_sided'])}.")
    lines.extend(["", "[Health report](../val_risk_field_health_report.md) · [Raw metrics](../val_risk_field_health_metrics.json)",
                  "", "## Integrity", "",
                  f"Stage 2 subprocesses inherited Landlock ABI {os.environ['READ_LANDLOCK_ABI']} and a "
                  "repository-local TMPDIR. Project writes to `/tmp` and `/root` were blocked.",
                  "",
                  "| Frozen file | SHA-256 before and after |", "|---|---|",
                  *[f"| `{Path(path).name}` | `{digest}` |" for path, digest in after.items()], ""])
    (REPORTS / "stage2_training_and_val_health_report.md").write_text("\n".join(lines))
