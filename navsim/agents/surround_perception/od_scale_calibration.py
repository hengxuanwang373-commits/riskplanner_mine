"""Post-processing of OD Laplace scales in ego coordinates."""

import torch


def calibrate_od_scale(centers, scale, calibration, *, bounds=(0.3, 10.0)):
    range_m, near_alpha, far_alpha = calibration
    near = centers.float().square().sum(dim=-1, keepdim=True) < range_m ** 2
    scale = scale.float()
    alpha = torch.where(near, scale.new_tensor(near_alpha), scale.new_tensor(far_alpha))
    return (scale * alpha).clamp(*bounds)
