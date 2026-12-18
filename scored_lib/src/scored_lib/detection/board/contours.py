"""Fit dartboard landmarks to contours in scoring-bed masks."""

from math import hypot

import cv2
import numpy as np

from scored_lib.dart.constants import Position
from scored_lib.detection.board.geometry import Ellipse


def find_ring_candidates(mask: np.ndarray) -> list[Ellipse]:
    """Fit ellipse candidates to closed contours at several gap sizes.

    Parameters
    ----------
    mask : np.ndarray
        Non-empty, single-channel ``uint8`` mask combining red and green beds.

    Returns
    -------
    list of Ellipse
        Plausible ellipse outlines in image coordinates, with no ring assignment.
    """
    short_side = min(mask.shape)
    min_diameter = max(24, short_side * 0.06)
    candidates: list[Ellipse] = []
    for gap in (5, max(7, round(short_side * 0.012) | 1), max(9, round(short_side * 0.028) | 1)):
        # Bridge the wire gaps without broadening the bands with dilation.
        horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1))
        vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal)
        closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vertical)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if len(contour) < 5 or area < min_diameter**2 / 4:
                continue
            ellipse = cv2.fitEllipse(contour)
            minor, major = sorted(ellipse[1])
            ellipse_area = np.pi * minor * major / 4
            if minor >= min_diameter and minor >= major * 0.2 and 0.7 < area / ellipse_area < 1.3:
                candidates.append(ellipse)
    return candidates


def find_bull_center(
    red_mask: np.ndarray,
    reference_center: Position,
    max_distance: float | None = None,
) -> Position:
    """Find the nearest small red contour as a bullseye candidate.

    Parameters
    ----------
    red_mask : np.ndarray
        Single-channel ``uint8`` foreground mask for red regions.
    reference_center : Position
        Approximate ``(x, y)`` center in pixels, typically from the outer ellipse.
    max_distance : float or None, optional
        Maximum pixel distance from the reference center. Defaults to 12 percent
        of the shorter image dimension.

    Returns
    -------
    Position
        The fitted center of the closest qualifying contour in pixels, or
        ``reference_center`` if no contour qualifies.
    """
    height, width = red_mask.shape
    if max_distance is None:
        max_distance = min(height, width) * 0.12
    contours, _ = cv2.findContours(red_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if 5 <= area <= height * width * 0.01 and len(contour) >= 5:
            (x, y), _, _ = cv2.fitEllipse(contour)
            distance = hypot(x - reference_center[0], y - reference_center[1])
            if distance <= max_distance:
                candidates.append((distance, (x, y)))
    return min(candidates, default=(0.0, reference_center), key=lambda item: item[0])[1]
