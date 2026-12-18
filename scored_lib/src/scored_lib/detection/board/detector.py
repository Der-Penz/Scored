"""Run dartboard detection and render its diagnostic overlay."""

from dataclasses import dataclass

import cv2
import numpy as np

from scored_lib.dart.constants import Position
from scored_lib.detection.board.geometry import Ellipse
from scored_lib.detection.board.masks import create_color_masks
from scored_lib.detection.board.refinement import (
    RingRefinementStep,
    refine_ring_geometry,
    refine_wire_phase,
)
from scored_lib.detection.board.rings import RING_RADII, fit_ring_layout, project_points
from scored_lib.detection.board.wires import find_sector_wires


@dataclass(frozen=True)
class DartboardDiagnostics:
    """Intermediate evidence for inspecting a detection.

    Parameters
    ----------
    initial_ring_boundaries : dict of str to np.ndarray
        Image-space ring outlines from the initial color-mask fit.
    ring_steps : tuple of RingRefinementStep
        HLS edge peaks and fit decisions for each attempted correction.
    used_refined_geometry : bool
        Whether the final detection uses the HLS-refined geometry.
    wire_phase_shift : float
        Rotation in degrees applied by the divider edge fit, or zero without a grid.
    """

    initial_ring_boundaries: dict[str, np.ndarray]
    ring_steps: tuple[RingRefinementStep, ...]
    used_refined_geometry: bool
    wire_phase_shift: float


@dataclass(frozen=True)
class DartboardDetection:
    """Detected dartboard landmarks and intermediate masks.

    Parameters
    ----------
    red_mask : np.ndarray
        Binary mask of red regions, at the input image resolution.
    green_mask : np.ndarray
        Binary mask of green regions, at the input image resolution.
    center : Position
        Refined bullseye location in ``(x, y)`` image pixels. When the inner bull
        is obscured, refinement starts at the center of the candidate ellipse.
    board_to_image : np.ndarray
        Homography from the board plane to image pixels. The board center is
        the origin and the outer double radius is one. Sector numbers are not assigned.
    ring_boundaries : dict of str to np.ndarray
        Closed ring outlines in image pixels, keyed by their regulation radius names.
    wire_angles : np.ndarray
        Validated 18-degree divider grid in the board plane, or empty.
    wire_supported : np.ndarray
        Boolean flags distinguishing directly supported dividers from inferred ones.
    overlay : np.ndarray
        RGB copy of the input showing the model rings and verified divider grid.
    diagnostics : DartboardDiagnostics or None
        Intermediate fitting evidence when requested.
    """

    red_mask: np.ndarray
    green_mask: np.ndarray
    center: Position
    board_to_image: np.ndarray
    ring_boundaries: dict[str, np.ndarray]
    wire_angles: np.ndarray
    wire_supported: np.ndarray
    overlay: np.ndarray
    diagnostics: DartboardDiagnostics | None = None

    @property
    def outer_ellipse(self) -> Ellipse:
        """Outer double boundary in OpenCV ellipse format, in image pixels."""
        return cv2.fitEllipse(self.ring_boundaries["double_outer"].astype(np.float32))

    @property
    def inner_ellipse(self) -> Ellipse:
        """Outer triple boundary in OpenCV ellipse format, in image pixels."""
        return cv2.fitEllipse(self.ring_boundaries["triple_outer"].astype(np.float32))

    @property
    def wire_extended(self) -> np.ndarray:
        """Boolean flags for unobserved dividers opposite a directly observed divider."""
        opposite = np.roll(self.wire_supported, self.wire_supported.size // 2)
        return ~self.wire_supported & opposite


def detect_dartboard(image: np.ndarray, *, include_diagnostics: bool = False) -> DartboardDetection:
    """Fit the regulation rings and validate sector dividers on a red-and-green board.

    Parameters
    ----------
    image : np.ndarray
        Non-empty RGB ``uint8`` camera image with shape ``(height, width, 3)``.
    include_diagnostics : bool, optional
        Include the initial ring outlines, sampled HLS edges, and divider phase change.

    Returns
    -------
    DartboardDetection
        Color masks, six ring outlines, center estimate, divider evidence, and
        an overlay. A local edge fit refines the shared board geometry and divider
        phase while preserving regulation radii and angles.

    Raises
    ------
    ValueError
        If the image is invalid or the double and triple bands cannot be verified.
    """
    red_mask, green_mask = create_color_masks(image)
    initial, _ = fit_ring_layout(red_mask, green_mask)
    initial_angles, initial_support = find_sector_wires(red_mask, green_mask, initial)
    hls = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2HLS)
    steps = [] if include_diagnostics else None
    board_to_image = refine_ring_geometry(
        red_mask,
        green_mask,
        initial,
        hls=hls,
        wire_angles=initial_angles[initial_support],
        steps=steps,
    )
    wire_angles, wire_supported = initial_angles, initial_support
    if board_to_image is not initial:
        wire_angles, wire_supported = find_sector_wires(red_mask, green_mask, board_to_image)
    if not wire_angles.size and initial_angles.size:
        board_to_image = initial
        wire_angles, wire_supported = initial_angles, initial_support
    center_x, center_y = project_points(np.zeros((1, 2)), board_to_image)[0]
    center = (float(center_x), float(center_y))
    refined_angles = refine_wire_phase(hls[..., 1], board_to_image, wire_angles, wire_supported)
    phase_shift = float(refined_angles[0] - wire_angles[0]) if wire_angles.size else 0.0
    wire_angles = refined_angles % 360
    order = np.argsort(wire_angles)
    wire_angles, wire_supported = wire_angles[order], wire_supported[order]

    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    circles = np.array(list(RING_RADII.values()))[:, None, None] * circle
    rings = dict(zip(RING_RADII, project_points(circles, board_to_image), strict=True))
    diagnostics = None
    if steps is not None:
        initial_rings = dict(zip(RING_RADII, project_points(circles, initial), strict=True))
        diagnostics = DartboardDiagnostics(
            initial_rings, tuple(steps), board_to_image is not initial, phase_shift
        )

    result = DartboardDetection(
        red_mask,
        green_mask,
        center,
        board_to_image,
        rings,
        wire_angles,
        wire_supported,
        image.copy(),
        diagnostics,
    )
    draw_dartboard_overlay(result.overlay, result)
    return result


def draw_dartboard_overlay(image: np.ndarray, detection: DartboardDetection) -> None:
    """Draw the detected rings and dividers on an RGB image in place.

    Parameters
    ----------
    image : np.ndarray
        Writable RGB image with the same framing as the detection, possibly resized.
    detection : DartboardDetection
        Board geometry to draw.
    """
    source_height, source_width = detection.red_mask.shape
    height, width = image.shape[:2]
    scale = np.array([width / source_width, height / source_height])
    if detection.wire_angles.size:
        radians = np.deg2rad(detection.wire_angles)
        directions = np.column_stack((np.cos(radians), np.sin(radians)))
        # Leave the bull unobscured; all the drawn rays extrapolate to its center.
        rays = directions[:, None, :] * np.array([RING_RADII["outer_bull"], 1])[None, :, None]
        image_rays = project_points(rays, detection.board_to_image)
        for ray, supported, extended in zip(
            image_rays, detection.wire_supported, detection.wire_extended, strict=True
        ):
            pixels = np.rint(ray * scale * 16).astype(np.int32)
            if supported:
                color = (0, 225, 255)
            elif extended:
                color = (205, 150, 255)
            else:
                color = (180, 180, 180)
            cv2.line(image, tuple(pixels[0]), tuple(pixels[1]), color, 1, cv2.LINE_AA, shift=4)

    for name, points in detection.ring_boundaries.items():
        if name.startswith("double"):
            color = (255, 110, 30)
        elif name.startswith("triple"):
            color = (80, 255, 120)
        else:
            color = (255, 225, 40)
        pixels = np.rint(points * scale * 16).astype(np.int32)
        cv2.polylines(image, [pixels], True, color, 2, cv2.LINE_AA, shift=4)

    center = tuple(np.rint(detection.center * scale).astype(int))
    cv2.circle(image, center, 5, (0, 255, 0), -1)
