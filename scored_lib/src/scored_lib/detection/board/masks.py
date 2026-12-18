"""Color segmentation for dartboard scoring beds."""

import cv2
import numpy as np


def create_color_masks(
    image: np.ndarray,
    red_hue_ranges: tuple[tuple[int, int], ...] = ((0, 10), (170, 179)),
    green_hue_range: tuple[int, int] = (35, 85),
    min_saturation: int = 40,
    min_value: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract red and green scoring-bed masks with HSV thresholding.

    Parameters
    ----------
    image : np.ndarray
        Non-empty RGB image with shape ``(height, width, 3)`` and dtype ``uint8``.
    red_hue_ranges : tuple of tuple of int, optional
        Inclusive red hue intervals on OpenCV's 0–179 scale. Red wraps around
        the ends of that scale, so the default uses two intervals.
    green_hue_range : tuple of int, optional
        Inclusive lower and upper hue bounds for green on the same scale.
    min_saturation : int, optional
        Minimum saturation for either color, from 0 to 255.
    min_value : int, optional
        Minimum brightness for either color, from 0 to 255.

    Returns
    -------
    tuple of np.ndarray
        The red and green masks, in that order. Each is a single-channel
        ``uint8`` array with 255 for foreground and 0 for background.

    Raises
    ------
    ValueError
        If the input is not a non-empty RGB ``uint8`` image.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
        or image.dtype != np.uint8
    ):
        raise ValueError("image must be a non-empty RGB uint8 array")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = np.zeros(image.shape[:2], dtype=np.uint8)
    for lower_hue, upper_hue in red_hue_ranges:
        red |= cv2.inRange(hsv, (lower_hue, min_saturation, min_value), (upper_hue, 255, 255))
    lower_green, upper_green = green_hue_range
    green = cv2.inRange(hsv, (lower_green, min_saturation, min_value), (upper_green, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return (
        cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel),
        cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel),
    )
