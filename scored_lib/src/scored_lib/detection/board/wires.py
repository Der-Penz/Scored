"""Verify equally spaced sector dividers using scoring-bed color transitions."""

import cv2
import numpy as np

from scored_lib.dart.constants import BED_ANGLE_DEGREES, DARTBOARD_NUMBERS
from scored_lib.detection.board.rings import RING_RADII, project_points


def find_sector_wires(
    red_mask: np.ndarray, green_mask: np.ndarray, board_to_image: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find a common phase for the 20 equally spaced sector dividers.

    Parameters
    ----------
    red_mask : np.ndarray
        Binary ``uint8`` mask of red scoring regions.
    green_mask : np.ndarray
        Binary ``uint8`` mask of green scoring regions, matching ``red_mask``.
    board_to_image : np.ndarray
        Homography from board coordinates (outer double radius one) to image pixels.

    Returns
    -------
    tuple of np.ndarray
        Divider angles in degrees in the board plane and a boolean flag for each
        angle indicating direct color-transition support. Unsupported dividers
        are inferred from the spacing. Both arrays are empty if fewer than 12
        dividers have direct evidence or evidence is missing from a quadrant.
    """
    count = len(DARTBOARD_NUMBERS)
    phases = np.linspace(0, BED_ANGLE_DEGREES, 72, endpoint=False)
    angles = phases[:, None] + np.arange(count) * BED_ANGLE_DEGREES
    # Sample on both sides at several offsets so an actual divider can still
    # be found when the wire or its shadow masks the nearest pixels.
    offsets = np.array([1.25, 2.25, 3.25])
    samples = np.deg2rad(angles[..., None] + np.stack((-offsets, offsets))[:, None, None, :])
    directions = np.stack((np.cos(samples), np.sin(samples)), axis=-1)
    radii = np.concatenate(
        [
            np.linspace(RING_RADII[f"{band}_inner"], RING_RADII[f"{band}_outer"], 5)[1:-1]
            for band in ("triple", "double")
        ]
    )
    points = project_points(radii[:, None, None, None, None, None] * directions, board_to_image)
    map_x = points[..., 0].reshape(len(radii) * 2, -1).astype(np.float32)
    map_y = points[..., 1].reshape(map_x.shape).astype(np.float32)
    shape = points.shape[:-1]
    red = cv2.remap(red_mask, map_x, map_y, cv2.INTER_NEAREST).reshape(shape) != 0
    green = cv2.remap(green_mask, map_x, map_y, cv2.INTER_NEAREST).reshape(shape) != 0
    transitions = (red[:, 0] & green[:, 1]) | (green[:, 0] & red[:, 1])
    strength = np.average(transitions.mean(axis=0), axis=-1, weights=[3, 2, 1])
    supported = strength >= 0.25
    enough_support = supported.sum(axis=1) >= 12
    spread = supported.reshape(len(phases), 4, count // 4).any(axis=2).all(axis=1)
    verified = enough_support & spread
    if not verified.any():
        return np.empty(0), np.empty(0, dtype=bool)

    best = np.argmax(np.where(verified, strength.mean(axis=1), -1))
    return angles[best], supported[best]
