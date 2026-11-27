"""Calibrated camera-crop field of view for current-frame BEV vehicle centers."""

import cv2
import numpy as np


# Left, front, right in the order concatenated by MFFeatureBuilder.
CAMERA_CROPS = (("cam_l0", 416), ("cam_f0", 0), ("cam_r0", 416))
VERTICAL_CROP = 28
CENTER_PLANE_Z_M = 0.5


def crop_image(image, horizontal_crop):
    x_stop = image.shape[1] - horizontal_crop
    return image[VERTICAL_CROP:-VERTICAL_CROP, horizontal_crop:x_stop]


def camera_projection(frame_cameras, image_sizes):
    """Pack per-camera extrinsics, intrinsics, OpenCV distortion and crop limits."""
    rotations, translations, intrinsics, distortions, rectangles, radii = [], [], [], [], [], []
    for name, horizontal_crop in CAMERA_CROPS:
        camera = frame_cameras[name.upper()]
        rotation = np.linalg.inv(camera["sensor2lidar_rotation"])
        intrinsic = np.asarray(camera["cam_intrinsic"], dtype=np.float64)
        distortion = np.asarray(camera["distortion"], dtype=np.float64).reshape(-1)
        if len(distortion) != 5:
            raise ValueError(f"Expected 5 distortion coefficients for {name}")
        width, height = image_sizes[name]
        x_max, y_max = width - horizontal_crop, height - VERTICAL_CROP
        corners = np.array([[0, 0], [0, height], [width, 0], [width, height]],
                           dtype=np.float64).reshape(-1, 1, 2)
        rays = cv2.undistortPointsIter(
            corners, intrinsic, distortion, None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10),
        )
        rotations.append(rotation)
        translations.append(-rotation @ camera["sensor2lidar_translation"])
        intrinsics.append(intrinsic)
        distortions.append(distortion)
        rectangles.append((horizontal_crop, VERTICAL_CROP, x_max, y_max))
        # Outside the calibrated image domain the radial polynomial can fold rays inward.
        radii.append(float(np.square(rays).sum(axis=-1).max()) + 1e-5)
    return tuple(map(np.stack, (rotations, translations, intrinsics, distortions, rectangles, radii)))


def project_centers(centers, calibration):
    """Project [batch, points, 3] to [batch, cameras, points, 2] and test each crop."""
    rotation, translation, intrinsics, distortion, rectangles, max_radius_sq = calibration
    coords = np.einsum("bcij,bpj->bcpi", rotation, centers) + translation[:, :, None]
    positive = coords[..., 2] > 1e-3
    xy = coords[..., :2] / np.maximum(coords[..., 2:], 1e-3)
    x, y = xy[..., 0], xy[..., 1]
    radius_sq = x * x + y * y
    calibrated = radius_sq <= max_radius_sq[:, :, None]
    x, y, r = [np.where(calibrated, value, 0) for value in (x, y, radius_sq)]
    k1, k2, p1, p2, k3 = np.moveaxis(distortion[:, :, None], -1, 0)
    radial = 1 + r * (k1 + r * (k2 + r * k3))
    x_distorted = x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x)
    y_distorted = y * radial + p1 * (r + 2 * y * y) + 2 * p2 * x * y
    distorted = np.stack((x_distorted, y_distorted, np.ones_like(x_distorted)), axis=-1)
    pixels = np.einsum("bcij,bcpj->bcpi", intrinsics, distorted)[..., :2]
    inside = (
        positive & calibrated
        & (pixels >= rectangles[:, :, None, :2]).all(axis=-1)
        & (pixels < rectangles[:, :, None, 2:]).all(axis=-1)
    )
    pixels[~(positive & calibrated)] = np.nan
    return pixels, inside


def centers_in_view(xy, calibration, bounds):
    """Apply the same nominal-height projection and BEV limits to GT and model boxes."""
    xyz = np.concatenate((xy, np.full_like(xy[..., :1], CENTER_PLANE_Z_M)), axis=-1)
    _, inside = project_centers(xyz, calibration)
    min_x, min_y, max_x, max_y = bounds
    in_bev = (xy >= [min_x, min_y]).all(axis=-1) & (xy <= [max_x, max_y]).all(axis=-1)
    return inside.any(axis=1) & in_bev
