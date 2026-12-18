"""Warp a detected board to a square and map dart tips into the scoring frame."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from scored_lib.dart.constants import BED_ANGLE_DEGREES, RING_RADIUS_NORMALIZED, Position
from scored_lib.detection.board.detector import DartboardDetection
from scored_lib.detection.board.rings import RING_RADII, project_points
from scored_lib.util.position import canvas_to_relative_position


@dataclass(frozen=True)
class BoardRectification:
    """Top-down transform for one camera image and detected board.

    Parameters
    ----------
    image_to_top_down : np.ndarray
        Homography from original image pixels to normalized top-down coordinates.
        The bull is at (0.5, 0.5) and the outer double circle touches all four sides.
    scoring_aligned : bool
        Whether the transform has been oriented with the 20 bed at the top.
    """

    image_to_top_down: np.ndarray
    scoring_aligned: bool

    @classmethod
    def from_detection(
        cls,
        detection: DartboardDetection,
        *,
        sector_20_pixel: Position | None = None,
        assume_top_is_20: bool = False,
    ) -> "BoardRectification":
        """Build a rectification from the fitted perspective and optional sector reference.

        Parameters
        ----------
        detection : DartboardDetection
            Fit for the image to rectify.
        sector_20_pixel : Position or None, optional
            Original image pixel inside the 20 bed, between the outer bull and
            outer double. With a verified divider grid, the point selects the
            closest bed center. Without a grid, aim along the centerline of the
            20 bed because the point itself sets the rotation.
        assume_top_is_20 : bool, optional
            With a verified divider grid and no explicit reference, treat the
            bed straddling the upward ray from the bull in the photo as 20.

        Returns
        -------
        BoardRectification
            Transform with the 20 bed centered at the top when explicitly
            referenced or inferred from the divider grid.

        Raises
        ------
        ValueError
            If the reference does not project inside the scoring beds.
        """
        image_to_board = np.linalg.inv(detection.board_to_image)
        bed_angle = None
        if sector_20_pixel is not None:
            x, y = project_points(np.asarray([sector_20_pixel], dtype=float), image_to_board)[0]
            radius = math.hypot(x, y)
            if not RING_RADII["outer_bull"] < radius < 1:
                raise ValueError("The 20 reference must be inside a bed, outside the bull.")
            bed_angle = math.degrees(math.atan2(y, x))
        elif assume_top_is_20 and detection.wire_angles.size:
            # At the bull, the inverse projection's x and y numerators vanish.
            # Its derivative along image-up is therefore -column_y / w at the bull.
            up_x, up_y = -image_to_board[:2, 1] * detection.board_to_image[2, 2]
            bed_angle = math.degrees(math.atan2(up_y, up_x))

        if bed_angle is not None and detection.wire_angles.size:
            first_center = detection.wire_angles[0] + BED_ANGLE_DEGREES / 2
            bed_index = round((bed_angle - first_center) / BED_ANGLE_DEGREES)
            bed_angle = first_center + bed_index * BED_ANGLE_DEGREES
        rotation = math.radians(-90 - bed_angle) if bed_angle is not None else 0.0
        cos, sin = math.cos(rotation), math.sin(rotation)
        board_to_top_down = np.array(
            [[0.5 * cos, -0.5 * sin, 0.5], [0.5 * sin, 0.5 * cos, 0.5], [0, 0, 1]]
        )
        return cls(board_to_top_down @ image_to_board, bed_angle is not None)

    def warp_image(self, image: np.ndarray, *, size: int = 801) -> np.ndarray:
        """Render the top-down board in a square image with the source channel order.

        Parameters
        ----------
        image : np.ndarray
            Original camera image used for detection.
        size : int, optional
            Output width and height in pixels, at least two. Normalized coordinates
            0 and 1 map to pixel centers 0 and ``size - 1``.

        Returns
        -------
        np.ndarray
            Perspective-corrected image spanning the diameter of the outer double.
        """
        if size < 2:
            raise ValueError("The top-down image size must be at least two pixels.")
        to_pixels = np.diag([size - 1, size - 1, 1])
        return cv2.warpPerspective(image, to_pixels @ self.image_to_top_down, (size, size))

    def image_to_normalized(self, position: Position) -> Position:
        """Map an original image pixel to the normalized top-down square.

        Parameters
        ----------
        position : Position
            ``(x, y)`` in original image pixels. Values outside the square are
            preserved so hits beyond the outer double can be scored as misses.

        Returns
        -------
        Position
            Top-down ``(x, y)`` with the bull at (0.5, 0.5).
        """
        x, y = project_points(np.asarray([position], dtype=float), self.image_to_top_down)[0]
        return float(x), float(y)

    def normalized_to_scoring(self, position: Position) -> Position:
        """Convert a top-down position for use with ``score_dart_throw``.

        Parameters
        ----------
        position : Position
            Normalized top-down ``(x, y)``. For a point picked in a warped image,
            divide each pixel coordinate by the output size minus one.

        Returns
        -------
        Position
            Coordinates relative to the bull, using the scoring module's radii.

        Raises
        ------
        ValueError
            If no explicit or inferred sector 20 was available when building the rectification.
        """
        if not self.scoring_aligned:
            raise ValueError("A sector 20 orientation is required to score numbered beds.")
        x, y = canvas_to_relative_position(position)
        radius = RING_RADIUS_NORMALIZED["double_outer"]
        return x * radius, y * radius
