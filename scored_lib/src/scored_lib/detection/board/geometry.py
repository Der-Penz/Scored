"""Ellipse geometry in camera-image coordinates."""

import math

from scored_lib.dart.constants import Position

type Ellipse = tuple[Position, tuple[float, float], float]


def ellipse_line_intersections(
    ellipse: Ellipse,
    center: Position,
    angle_degrees: float,
) -> list[Position]:
    """Intersect an infinite line with an ellipse in image space.

    Parameters
    ----------
    ellipse : Ellipse
        OpenCV ellipse in the form ``((x, y), (width, height), rotation)``.
        Width and height are diameters in pixels; rotation is in degrees.
    center : Position
        An ``(x, y)`` pixel coordinate on the line. It need not be the ellipse center.
    angle_degrees : float
        Line direction measured clockwise from image-right, with y increasing down.

    Returns
    -------
    list of Position
        Subpixel intersections ordered along the line direction. A miss returns
        an empty list; a tangent returns the same point twice.

    Raises
    ------
    ValueError
        If either ellipse diameter is nonpositive.
    """
    (ellipse_x, ellipse_y), (width, height), rotation = ellipse
    radius_x, radius_y = width / 2, height / 2
    if radius_x <= 0 or radius_y <= 0:
        raise ValueError("ellipse axes must be positive")

    phi, theta = math.radians(rotation), math.radians(angle_degrees)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    dx, dy = math.cos(theta), math.sin(theta)
    offset_x, offset_y = center[0] - ellipse_x, center[1] - ellipse_y
    origin_x = (offset_x * cos_phi + offset_y * sin_phi) / radius_x
    origin_y = (-offset_x * sin_phi + offset_y * cos_phi) / radius_y
    direction_x = (dx * cos_phi + dy * sin_phi) / radius_x
    direction_y = (-dx * sin_phi + dy * cos_phi) / radius_y

    a = direction_x**2 + direction_y**2
    b = 2 * (origin_x * direction_x + origin_y * direction_y)
    c = origin_x**2 + origin_y**2 - 1
    discriminant = b**2 - 4 * a * c
    if discriminant < 0:
        return []

    root = math.sqrt(discriminant)
    offsets = ((-b - root) / (2 * a), (-b + root) / (2 * a))
    return [(center[0] + offset * dx, center[1] + offset * dy) for offset in offsets]
