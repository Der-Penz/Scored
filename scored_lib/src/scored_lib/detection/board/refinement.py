"""Refine a detected board against nearby edges without changing its layout."""

from dataclasses import dataclass

import cv2
import numpy as np

from scored_lib.detection.board.rings import RING_RADII, project_points


@dataclass(frozen=True)
class RingRefinementStep:
    """Image-space evidence from one ring refinement iteration.

    Parameters
    ----------
    edge_points : np.ndarray
        Local HLS peaks on ring boundaries, as ``(x, y)`` image pixels.
    inliers : np.ndarray
        Boolean flags for peaks retained by the robust fit.
    accepted : bool
        Whether the resulting correction passed the movement limits.
    """

    edge_points: np.ndarray
    inliers: np.ndarray
    accepted: bool


def refine_ring_geometry(
    red_mask: np.ndarray,
    green_mask: np.ndarray,
    board_to_image: np.ndarray,
    *,
    hls: np.ndarray,
    wire_angles: np.ndarray | None = None,
    steps: list[RingRefinementStep] | None = None,
) -> np.ndarray:
    """Adjust a common homography to nearby color edges on the six ring boundaries.

    Parameters
    ----------
    red_mask : np.ndarray
        Binary mask of the red scoring beds and inner bull.
    green_mask : np.ndarray
        Binary mask of the green scoring beds and outer bull.
    board_to_image : np.ndarray
        Initial homography from normalized board coordinates to image pixels.
    hls : np.ndarray
        OpenCV float HLS image, with hue in degrees and lightness and saturation in [0, 1].
    wire_angles : np.ndarray or None, optional
        Angles of directly supported dividers. Ring crossings are estimated
        from matching edges just to either side of these wires.
    steps : list of RingRefinementStep or None, optional
        If supplied, receives the evidence used for each attempted correction.

    Returns
    -------
    np.ndarray
        Refined homography, or the initial fit if local edge evidence is insufficient.
    """
    colored = cv2.bitwise_or(red_mask, green_mask)
    regular_count = 144
    angles = np.linspace(0, 2 * np.pi, regular_count, endpoint=False)
    wire_radians = np.deg2rad(wire_angles) if wire_angles is not None else np.empty(0)
    flanks = wire_radians[:, None] + np.deg2rad([-2.5, 2.5])
    angles = np.r_[angles, flanks.ravel()]
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    masks = (red_mask, green_mask, colored, colored, colored, colored)
    radii = np.array(
        [
            RING_RADII[name]
            for name in (
                "inner_bull",
                "outer_bull",
                "triple_inner",
                "triple_outer",
                "double_inner",
                "double_outer",
            )
        ]
    )
    polarity = np.array([-1, -1, 1, -1, 1, -1])
    # A narrow search avoids matching the other edge of the same scoring band.
    half_width = np.where(radii < 0.1, 0.009, 0.025)
    offsets = half_width[:, None] * np.linspace(-1, 1, 23)
    samples = (radii[:, None] + offsets)[..., None, None] * directions
    hue, lightness, saturation = np.moveaxis(hls, -1, 0)
    hue = np.deg2rad(hue)
    # Interpolate hue on a circle and fade its contribution in neutral areas.
    channels = np.stack(
        (lightness, saturation, saturation * np.cos(hue), saturation * np.sin(hue)), axis=-1
    )
    channels = cv2.GaussianBlur(channels, (3, 3), 0.65)

    refined = board_to_image
    shifts = offsets[:, 1:-1]
    for _ in range(3):
        positions = project_points(samples, refined).astype(np.float32)
        map_x = positions[..., 0].reshape(-1, len(angles))
        map_y = positions[..., 1].reshape(map_x.shape)
        hls_profiles = cv2.remap(channels, map_x, map_y, cv2.INTER_LINEAR).reshape(
            *positions.shape[:-1], 4
        )
        profiles = (
            np.stack(
                [
                    cv2.remap(mask, points[..., 0], points[..., 1], cv2.INTER_LINEAR)
                    for mask, points in zip(masks, positions, strict=True)
                ]
            ).astype(float)
            / 255
        )
        mask_edges = (profiles[:, 2:] - profiles[:, :-2]) * polarity[:, None, None]
        # Use the mask only to locate a transition with the expected direction.
        # Pick the edge position from continuous HLS contrast, not the threshold.
        padded = np.pad(mask_edges, ((0, 0), (2, 2), (0, 0)))
        nearby_mask_edge = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=1).max(axis=-1)
        delta = hls_profiles[:, 2:] - hls_profiles[:, :-2]
        hls_edges = np.linalg.norm(delta * [0.85, 0.65, 0.35, 0.35], axis=-1)
        score = hls_edges * (1 - 0.35 * np.abs(shifts / half_width[:, None]))[..., None]
        score = np.where(nearby_mask_edge >= 0.45, score, 0)
        peak = score.argmax(axis=1, keepdims=True)
        observed = np.take_along_axis(score, peak, axis=1)[:, 0] >= 0.025
        spread = observed[:, :regular_count].reshape(len(radii), 4, -1).sum(axis=2)
        usable = (spread >= 8).sum(axis=1) >= 3
        if not (usable[2:4].any() and usable[4:].any()):
            if steps is not None:
                peaks = np.take_along_axis(positions[:, 1:-1], peak[..., None], axis=1)[:, 0]
                steps.append(
                    RingRefinementStep(peaks[observed], np.zeros(observed.sum(), bool), False)
                )
            break

        # Interpolate the contrast peak between samples rather than snapping it
        # to the radial grid. A gated-out neighbor cannot define a valid peak.
        center = peak[:, 0]
        left = np.take_along_axis(score, np.maximum(peak - 1, 0), axis=1)[:, 0]
        right = np.take_along_axis(score, np.minimum(peak + 1, score.shape[1] - 1), axis=1)[:, 0]
        middle = np.take_along_axis(score, peak, axis=1)[:, 0]
        curvature = 2 * middle - left - right
        fractional = np.divide(
            right - left,
            2 * curvature,
            out=np.zeros_like(middle),
            where=(left > 0) & (right > 0) & (curvature > 0),
        )
        displacements = np.take_along_axis(shifts, center, axis=1)
        displacements += np.clip(fractional, -0.5, 0.5) * np.diff(offsets, axis=1)[:, :1]
        edge_index, angular_index = np.nonzero(observed[:, :regular_count] & usable[:, None])
        target = displacements[edge_index, angular_index]
        radius = radii[edge_index]
        fit_angles = angles[angular_index]
        flank_offsets = displacements[:, regular_count:].reshape(len(radii), -1, 2)
        flank_observed = observed[:, regular_count:].reshape(len(radii), -1, 2)
        # At a clean crossing the two nearby beds agree on the radius. Ignore
        # isolated highlights and occlusions that only affect one side.
        agreed = np.abs(np.diff(flank_offsets, axis=2)[..., 0]) <= 0.008
        crossing_ring, crossing_wire = np.nonzero(
            agreed & flank_observed.all(axis=2) & usable[:, None] & (radii[:, None] > 0.1)
        )
        target = np.r_[target, flank_offsets[crossing_ring, crossing_wire].mean(axis=1)]
        radius = np.r_[radius, radii[crossing_ring]]
        fit_angles = np.r_[fit_angles, wire_radians[crossing_wire]]
        x, y = np.cos(fit_angles), np.sin(fit_angles)
        # Linearized radial displacement caused by translation, stretch, shear,
        # and perspective. Keeping one transform preserves all regulation radii.
        design = np.column_stack(
            (
                x,
                y,
                radius * x**2,
                radius * y**2,
                2 * radius * x * y,
                -(radius**2) * x,
                -(radius**2) * y,
            )
        )
        # Give reliable crossings extra influence and keep a visible bull from
        # being displaced by the many samples on the larger rings.
        weights = np.where(radius < 0.1, 2.0, 1.0)
        weights[len(edge_index) :] = 1.5
        fit = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)[0]
        residual = np.abs(design @ fit - target)
        inliers = residual <= max(0.004, 2.5 * np.median(residual))
        tx, ty, sx, sy, shear, px, py = np.linalg.lstsq(
            (design * weights[:, None])[inliers], (target * weights)[inliers], rcond=None
        )[0]
        correction = np.array([[1 + sx, shear, tx], [shear, 1 + sy, ty], [px, py, 1]])
        # Do not let a cluttered or occluded image pull the local fit off the board.
        relative = np.linalg.solve(board_to_image, refined @ correction)
        anchors = np.vstack((directions, [[0.0, 0.0]]))
        movement = np.linalg.norm(project_points(anchors, relative) - anchors, axis=1)
        accepted = bool(movement[-1] <= 0.015 and np.max(movement) <= 0.035)
        if steps is not None:
            points = project_points((radius + target)[:, None] * np.column_stack((x, y)), refined)
            steps.append(RingRefinementStep(points, inliers, accepted))
        if not accepted:
            break
        refined = refined @ correction
    return refined


def refine_wire_phase(
    lightness: np.ndarray,
    board_to_image: np.ndarray,
    angles: np.ndarray,
    supported: np.ndarray,
) -> np.ndarray:
    """Align the verified divider grid to nearby image edges in the single beds.

    Parameters
    ----------
    lightness : np.ndarray
        OpenCV HLS lightness channel as floats in [0, 1].
    board_to_image : np.ndarray
        Refined homography from normalized board coordinates to image pixels.
    angles : np.ndarray
        Initial divider angles in degrees in the board plane.
    supported : np.ndarray
        Boolean flags for dividers with direct color-transition evidence.

    Returns
    -------
    np.ndarray
        Divider angles with a shared phase adjustment, preserving the original
        order and exact spacing. The input angles are kept if evidence is weak.
    """
    if not angles.size:
        return angles

    shifts = np.linspace(-1.25, 1.25, 21)
    probes = np.deg2rad(angles[supported] + shifts[:, None])
    probes = probes[:, :, None] + np.deg2rad([-0.65, 0.65])
    directions = np.stack((np.cos(probes), np.sin(probes)), axis=-1)
    radii = np.r_[np.linspace(0.20, 0.51, 24), np.linspace(0.69, 0.90, 18)]
    points = project_points(radii[:, None, None, None, None] * directions, board_to_image)
    x = points[..., 0].reshape(len(radii) * len(shifts), -1).astype(np.float32)
    y = points[..., 1].reshape(x.shape).astype(np.float32)
    pixels = cv2.remap(lightness, x, y, cv2.INTER_LINEAR).reshape(points.shape[:-1])
    contrast = np.abs(pixels[..., 1] - pixels[..., 0])
    # Cap individual responses to suppress darts, reflections, and other outliers.
    responses = np.minimum(contrast, 48 / 255).mean(axis=0)
    baseline = responses[len(shifts) // 2]
    best = responses.mean(axis=1).argmax()
    if (responses[best] - baseline).mean() < 0.5 / 255 or np.median(responses[best] - baseline) < 0:
        return angles
    return angles + shifts[best]
