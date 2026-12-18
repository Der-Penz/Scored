"""Fit the regulation ring layout in a perspective-corrected board plane."""

import cv2
import numpy as np

from scored_lib.dart.constants import RING_RADIUS_NORMALIZED, Position
from scored_lib.detection.board.contours import find_bull_center, find_ring_candidates
from scored_lib.detection.board.geometry import Ellipse

RING_RADII = {
    name: radius / RING_RADIUS_NORMALIZED["double_outer"]
    for name, radius in RING_RADIUS_NORMALIZED.items()
    if name != "edge"
}


def project_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Project two-dimensional points through a homography.

    Parameters
    ----------
    points : np.ndarray
        Array with shape ``(..., 2)``, containing ``(x, y)`` points.
    transform : np.ndarray
        3-by-3 matrix mapping those coordinates into the destination plane.

    Returns
    -------
    np.ndarray
        Projected coordinates, with the same shape as ``points``.
    """
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(points.shape)


def _ellipse_to_board(ellipse: Ellipse, center: Position, radius: float) -> np.ndarray | None:
    """Map the candidate ellipse and bull to a circle and its center.

    Parameters
    ----------
    ellipse : Ellipse
        Candidate ring boundary in OpenCV format, in image pixels.
    center : Position
        Estimated bullseye in image pixels.
    radius : float
        Expected radius of this boundary relative to the outer double wire.

    Returns
    -------
    np.ndarray or None
        Image-to-board homography, if the bull lies sufficiently far inside the ellipse.
    """
    (x, y), (width, height), angle = ellipse
    phi = np.deg2rad(angle)
    rotation = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    linear = np.diag([2 / width, 2 / height]) @ rotation
    normalization = np.eye(3)
    normalization[:2, :2] = linear
    normalization[:2, 2] = -linear @ [x, y]
    bull = linear @ [center[0] - x, center[1] - y]
    offset_squared = bull @ bull
    if offset_squared >= 0.45**2:
        return None

    # This projective transform preserves the unit circle while moving the bull
    # to the origin. An affine ellipse-to-circle map alone cannot do both.
    gamma = 1 / np.sqrt(1 - offset_squared)
    correction = np.eye(3)
    correction[:2, :2] += gamma**2 / (gamma + 1) * np.outer(bull, bull)
    correction[:2, 2] = -gamma * bull
    correction[2, :2] = -gamma * bull
    correction[2, 2] = gamma
    return np.diag([radius, radius, 1]) @ correction @ normalization


def fit_ring_layout(red_mask: np.ndarray, green_mask: np.ndarray) -> tuple[np.ndarray, Position]:
    """Find a perspective model supported by both the double and triple bands.

    Parameters
    ----------
    red_mask : np.ndarray
        Binary ``uint8`` mask of red beds and the inner bull.
    green_mask : np.ndarray
        Binary ``uint8`` mask of green beds and the outer bull, matching ``red_mask``.

    Returns
    -------
    tuple of (np.ndarray, Position)
        Board-to-image homography and estimated bullseye in pixels. In board
        coordinates the bull is at the origin and the outer double radius is one.

    Raises
    ------
    ValueError
        If no candidate fits both colored bands at the expected distances from
        the bull and has sufficiently clear space alongside them.
    """
    mask = cv2.bitwise_or(red_mask, green_mask)
    bands = np.array(
        [
            [RING_RADII["triple_inner"], RING_RADII["triple_outer"]],
            [RING_RADII["double_inner"], RING_RADII["double_outer"]],
        ]
    )
    # Sample inside each band and on both adjacent uncolored strips. Checking
    # both bands rejects a pair made from two edges of the same double ring.
    radii = bands[:, :1] + np.diff(bands) * np.array(
        [-0.45, -0.25, -0.12, 0.12, 0.25, 0.5, 0.75, 0.88, 1.12, 1.25, 1.45]
    )
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    samples = radii[..., None, None] * directions

    best = None
    best_score = 0.0
    for ellipse in find_ring_candidates(mask):
        center = find_bull_center(red_mask, ellipse[0], max(ellipse[1]) * 0.18)
        for radius in bands.flat:
            image_to_board = _ellipse_to_board(ellipse, center, radius)
            if image_to_board is None:
                continue
            board_to_image = np.linalg.inv(image_to_board)
            positions = project_points(samples, board_to_image).astype(np.float32)
            colored = (
                cv2.remap(
                    mask,
                    positions[..., 0].reshape(-1, len(angles)),
                    positions[..., 1].reshape(-1, len(angles)),
                    cv2.INTER_NEAREST,
                ).reshape(*radii.shape, 4, -1)
                != 0
            )
            inside = colored[:, 3:8].mean(axis=(1, 3))
            outside = colored[:, (0, 1, 2, 8, 9, 10)].mean(axis=(1, 3))
            contrast = inside - outside
            if np.min(inside.mean(axis=1)) < 0.35 or np.min(contrast.mean(axis=1)) < 0.2:
                continue
            if np.min((contrast >= 0.15).sum(axis=1)) < 3:
                continue
            score = float(contrast.mean())
            if score > best_score:
                best_score = score
                best = (board_to_image, center)

    if best is None:
        raise ValueError("Could not verify both double and triple rings at regulation spacing")
    return best
