"""Calibration and center-distance suppression for surround OD predictions."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional, Union

import torch


@dataclass(frozen=True)
class ODCalibration:
    platt_a: float = 1.0
    platt_b: float = 0.0
    laplace_alpha: float = 1.0
    laplace_alpha_le_15m: Optional[float] = None
    laplace_alpha_gt_15m: Optional[float] = None

    @classmethod
    def from_dict(cls, calibration: Optional[dict]) -> "ODCalibration":
        parameters = calibration or {}
        if "od" in parameters:
            parameters = (parameters["od"] or {}).get("full_fit") or {}
        return cls(**{field.name: parameters[field.name] for field in fields(cls)
                      if parameters.get(field.name) is not None})


def platt_probability(logits: torch.Tensor, a: float = 1.0, b: float = 0.0) -> torch.Tensor:
    return torch.sigmoid(a * logits.float() + b)


def calibrate_laplace_scale(
    centers: torch.Tensor,
    scales: torch.Tensor,
    *,
    alpha: float = 1.0,
    near_alpha: Optional[float] = None,
    far_alpha: Optional[float] = None,
    split_distance: float = 15.0,
    min_scale: float = 0.3,
    max_scale: float = 10.0,
) -> torch.Tensor:
    scales = scales.float()
    if near_alpha is not None and far_alpha is not None:
        near = centers[..., :2].float().norm(dim=-1, keepdim=True) <= split_distance
        alpha = torch.where(near, scales.new_tensor(near_alpha), scales.new_tensor(far_alpha))
    return (scales * alpha).clamp(min_scale, max_scale)


def laplace_scale_to_gaussian_var(scales: torch.Tensor) -> torch.Tensor:
    return 2.0 * scales.float().square()


def bev_center_nms_mask(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    *,
    radius: float = 1.5,
    score_threshold: float = 0.0,
) -> torch.Tensor:
    """Return a mask in original query order, favoring earlier queries for tied scores."""
    eligible = scores >= score_threshold
    if radius <= 0 or not scores.numel():
        return eligible

    unbatched = scores.ndim == 1
    if unbatched:
        boxes, scores, eligible = boxes.unsqueeze(0), scores.unsqueeze(0), eligible.unsqueeze(0)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    centers = boxes[..., :2]
    if centers.dtype != torch.float64:
        centers = centers.float()
    centers = centers.gather(1, order[..., None].expand(-1, -1, 2))
    remaining = eligible.gather(1, order)
    kept = torch.empty_like(remaining)
    for rank in range(scores.shape[1]):
        selected = remaining[:, rank]
        kept[:, rank] = selected
        offset = centers[:, rank + 1:] - centers[:, rank:rank + 1]
        overlaps = offset.square().sum(dim=-1) < radius ** 2
        remaining[:, rank + 1:] &= ~(selected[:, None] & overlaps)

    mask = kept.scatter(1, order, kept)
    return mask.squeeze(0) if unbatched else mask


def postprocess_od_predictions(
    outputs: dict,
    calibration: Optional[dict] = None,
    *,
    nms_radius: float = 1.5,
    score_threshold: float = 0.0,
    use_distance_bins: bool = False,
    min_scale: float = 0.3,
    max_scale: float = 10.0,
) -> dict:
    """Apply deployment calibration while retaining one output slot per input query."""
    params = ODCalibration.from_dict(calibration)
    boxes = outputs["od_boxes"]
    probs = platt_probability(outputs["od_exist_logits"], params.platt_a, params.platt_b)
    keep = bev_center_nms_mask(boxes, probs, radius=nms_radius, score_threshold=score_threshold)
    scale = calibrate_laplace_scale(
        boxes, outputs["od_center_scale"], alpha=params.laplace_alpha,
        near_alpha=params.laplace_alpha_le_15m if use_distance_bins else None,
        far_alpha=params.laplace_alpha_gt_15m if use_distance_bins else None,
        min_scale=min_scale, max_scale=max_scale,
    )
    return {
        "od_probs": probs,
        "od_nms_keep_mask": keep,
        "od_effective_probs": probs * keep.float(),
        "od_calibrated_scale": scale,
        "od_gaussian_var": laplace_scale_to_gaussian_var(scale),
        "od_boxes": boxes,
    }


def load_calibration_json(path: Union[str, Path]) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)
