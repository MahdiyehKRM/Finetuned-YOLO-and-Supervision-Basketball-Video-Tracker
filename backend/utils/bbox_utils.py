"""
A module providing utility functions for bounding box calculations and measurements.

This module contains helper functions for working with bounding boxes, including
calculations for centers, widths, and distances between points.

Bounding boxes are represented as tuples in the format (x1, y1, x2, y2) where:
    - (x1, y1) is the top-left corner
    - (x2, y2) is the bottom-right corner
"""

from typing import Tuple

# Type aliases for clarity
BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]


def get_center_of_bbox(bbox: BBox) -> Tuple[int, int]:
    """
    Calculate the center coordinates of a bounding box.

    Args:
        bbox: Bounding box coordinates in format (x1, y1, x2, y2).

    Returns:
        Center coordinates (x, y) of the bounding box as integers.

    Raises:
        ValueError: If bbox doesn't contain exactly 4 elements.

    Example:
        >>> get_center_of_bbox((0, 0, 100, 50))
        (50, 25)
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 elements, got {len(bbox)}")
    
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return center_x, center_y


def get_bbox_width(bbox: BBox) -> float:
    """
    Calculate the width of a bounding box.

    Args:
        bbox: Bounding box coordinates in format (x1, y1, x2, y2).

    Returns:
        Width of the bounding box.

    Raises:
        ValueError: If bbox doesn't contain exactly 4 elements.

    Example:
        >>> get_bbox_width((10, 20, 110, 80))
        100
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 elements, got {len(bbox)}")
    
    return bbox[2] - bbox[0]


def get_bbox_height(bbox: BBox) -> float:
    """
    Calculate the height of a bounding box.

    Args:
        bbox: Bounding box coordinates in format (x1, y1, x2, y2).

    Returns:
        Height of the bounding box.

    Raises:
        ValueError: If bbox doesn't contain exactly 4 elements.

    Example:
        >>> get_bbox_height((10, 20, 110, 80))
        60
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 elements, got {len(bbox)}")
    
    return bbox[3] - bbox[1]


def measure_distance(p1: Point, p2: Point) -> float:
    """
    Calculate the Euclidean distance between two points.

    Args:
        p1: First point coordinates (x, y).
        p2: Second point coordinates (x, y).

    Returns:
        Euclidean distance between the two points.

    Raises:
        ValueError: If points don't contain exactly 2 elements.

    Example:
        >>> measure_distance((0, 0), (3, 4))
        5.0
    """
    if len(p1) != 2 or len(p2) != 2:
        raise ValueError("Points must contain exactly 2 elements (x, y)")
    
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx ** 2 + dy ** 2) ** 0.5


def measure_xy_distance(p1: Point, p2: Point) -> Tuple[float, float]:
    """
    Calculate the separate x and y distances between two points.

    Args:
        p1: First point coordinates (x, y).
        p2: Second point coordinates (x, y).

    Returns:
        The (x_distance, y_distance) between the points.
        Positive values indicate p1 is right of/below p2.

    Raises:
        ValueError: If points don't contain exactly 2 elements.

    Example:
        >>> measure_xy_distance((10, 20), (5, 15))
        (5, 5)
    """
    if len(p1) != 2 or len(p2) != 2:
        raise ValueError("Points must contain exactly 2 elements (x, y)")
    
    return p1[0] - p2[0], p1[1] - p2[1]


def get_foot_position(bbox: BBox) -> Tuple[int, int]:
    """
    Calculate the position of the bottom center point of a bounding box.

    This is useful for representing the ground position of objects in the bounding box.

    Args:
        bbox: Bounding box coordinates in format (x1, y1, x2, y2).

    Returns:
        Coordinates (x, y) of the bottom center point as integers.

    Raises:
        ValueError: If bbox doesn't contain exactly 4 elements.

    Example:
        >>> get_foot_position((0, 0, 100, 50))
        (50, 50)
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 elements, got {len(bbox)}")
    
    x1, x2, y2 = bbox[0], bbox[2], bbox[3]
    return int((x1 + x2) / 2), int(y2)


def get_bbox_area(bbox: BBox) -> float:
    """
    Calculate the area of a bounding box.

    Args:
        bbox: Bounding box coordinates in format (x1, y1, x2, y2).

    Returns:
        Area of the bounding box.

    Raises:
        ValueError: If bbox doesn't contain exactly 4 elements.

    Example:
        >>> get_bbox_area((0, 0, 10, 20))
        200
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 elements, got {len(bbox)}")
    
    return get_bbox_width(bbox) * get_bbox_height(bbox)