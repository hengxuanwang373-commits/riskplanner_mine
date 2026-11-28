"""NAVSIM calibration and Brown–Conrady projection in the current ego frame."""

import cv2
import numpy as np
import torch


def calibration(camera, output_size, lidar_to_ego=None):
    """Return resized K, ego-to-camera T, distortion, and the calibrated ray radius."""
    height, width = camera.image.shape[:2]
    out_height, out_width = output_size
    intrinsic = np.asarray(camera.intrinsics, dtype=np.float64)
    distortion = np.asarray(camera.distortion, dtype=np.float64).reshape(-1)
    camera_to_lidar = np.eye(4)
    camera_to_lidar[:3, :3] = camera.sensor2lidar_rotation
    camera_to_lidar[:3, 3] = camera.sensor2lidar_translation
    if distortion.size != 5 or not all(
        np.isfinite(value).all() for value in (intrinsic, distortion, camera_to_lidar)
    ):
        raise ValueError("Invalid camera calibration or unsupported distortion model")
    camera_to_ego = camera_to_lidar if lidar_to_ego is None else lidar_to_ego @ camera_to_lidar
    sx, sy = out_width / width, out_height / height
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    corners = np.array([[-.5, -.5], [width - .5, -.5], [-.5, height - .5],
                        [width - .5, height - .5]]).reshape(-1, 1, 2)
    rays = cv2.undistortPointsIter(corners, intrinsic, distortion, None, None, (3, 50, 1e-10))
    radius = np.square(rays).sum(-1).max() + 1e-5
    return resize @ intrinsic, np.linalg.inv(camera_to_ego), distortion, radius


def project(points, features):
    """Project [B,P,3] to resized pixel centers [B,N,P,2] with a validity mask."""
    with torch.autocast(device_type=points.device.type, enabled=False):
        matrices = features["camera_extrinsics"].float()
        xyz = torch.einsum("bnij,bpj->bnpi", matrices[..., :3, :3], points.float())
        xyz = xyz + matrices[..., :3, 3].unsqueeze(-2)
        depth = xyz[..., 2]
        x, y = (xyz[..., :2] / depth.clamp_min(1e-3).unsqueeze(-1)).unbind(-1)
        r2 = x.square() + y.square()
        valid = (depth > 1e-3) & (r2 <= features["camera_ray_radius"][..., None])
        x, y, r2 = (value.masked_fill(~valid, 0) for value in (x, y, r2))
        k1, k2, p1, p2, k3 = features["camera_distortion"].float().unsqueeze(-2).unbind(-1)
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x.square())
        yd = y * radial + p1 * (r2 + 2 * y.square()) + 2 * p2 * x * y
        rays = torch.stack((xd, yd, torch.ones_like(xd)), dim=-1)
        pixels = torch.einsum("bnij,bnpj->bnpi", features["camera_intrinsics"].float(), rays)[..., :2]
        height, width = features["images"].shape[-2:]
        u, v = pixels.unbind(-1)
        valid = (valid & (u >= -.5) & (u < width - .5) & (v >= -.5) & (v < height - .5)
                 & features["camera_valid_mask"][..., None])
    return pixels, valid


def xy_at_height(xy, height):
    return torch.cat((xy, torch.full_like(xy[..., :1], height)), dim=-1)


def visible(points, features):
    return project(points, features)[1].any(dim=1)
