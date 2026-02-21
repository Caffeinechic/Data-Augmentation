"""Validation utility functions (Procedural Programming)."""
from typing import List, Tuple, Optional
import numpy as np


def validate_yolo_bbox(
    bbox: Tuple[int, float, float, float, float]
) -> bool:
    """
    Validate YOLO format bounding box.
    
    Args:
        bbox: Tuple of (class_id, x_center, y_center, width, height)
        
    Returns:
        True if valid, False otherwise
    """
    if len(bbox) != 5:
        return False
    
    class_id, x_center, y_center, width, height = bbox
    
    # Check class ID is non-negative integer
    if not isinstance(class_id, int) or class_id < 0:
        return False
    
    # Check coordinates are in [0, 1] range
    if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
        return False
    
    if not (0 < width <= 1 and 0 < height <= 1):
        return False
    
    return True


def validate_yolo_bboxes(
    bboxes: List[Tuple[int, float, float, float, float]]
) -> Tuple[bool, List[str]]:
    """
    Validate list of YOLO bounding boxes.
    
    Args:
        bboxes: List of YOLO format bboxes
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    for idx, bbox in enumerate(bboxes):
        if not validate_yolo_bbox(bbox):
            errors.append(f"Invalid bbox at index {idx}: {bbox}")
    
    return len(errors) == 0, errors


def validate_probability(prob: float) -> bool:
    """
    Validate probability value.
    
    Args:
        prob: Probability value
        
    Returns:
        True if valid (0 to 1), False otherwise
    """
    return 0.0 <= prob <= 1.0


def validate_image_dimensions(
    width: int,
    height: int,
    min_size: int = 1,
    max_size: int = 10000
) -> bool:
    """
    Validate image dimensions.
    
    Args:
        width: Image width
        height: Image height
        min_size: Minimum dimension
        max_size: Maximum dimension
        
    Returns:
        True if valid, False otherwise
    """
    return (
        min_size <= width <= max_size and
        min_size <= height <= max_size
    )


def clamp_value(
    value: float,
    min_val: float,
    max_val: float
) -> float:
    """
    Clamp value to range.
    
    Args:
        value: Input value
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        Clamped value
    """
    return max(min_val, min(value, max_val))


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by removing invalid characters.
    
    Args:
        filename: Input filename
        
    Returns:
        Sanitized filename
    """
    invalid_chars = '<>:"/\\|?*'
    
    sanitized = ''.join(c if c not in invalid_chars else '_' for c in filename)
    
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip('. ')
    
    return sanitized if sanitized else 'unnamed'
