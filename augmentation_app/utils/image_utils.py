"""Image utility functions (Procedural Programming)."""
import cv2
import numpy as np
from typing import List, Tuple, Optional


def get_color_for_class(class_id: int) -> Tuple[int, int, int]:
    """
    Get distinct color for each class ID.
    
    Args:
        class_id: Class identifier
        
    Returns:
        RGB color tuple
    """
    # Color palette - distinct colors for classes
    colors = [
        (0, 255, 0),      # Green
        (255, 0, 0),      # Red
        (0, 0, 255),      # Blue
        (255, 255, 0),    # Cyan
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Yellow
        (128, 0, 0),      # Maroon
        (0, 128, 0),      # Dark Green
        (0, 0, 128),      # Navy
        (128, 128, 0),    # Olive
        (128, 0, 128),    # Purple
        (0, 128, 128),    # Teal
    ]
    return colors[class_id % len(colors)]


def draw_bboxes(
    image: np.ndarray,
    bboxes: List[Tuple[int, float, float, float, float]],
    color: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2
) -> np.ndarray:
    """
    Draw YOLO format bounding boxes on image.
    Uses distinct colors for each class.
    
    Args:
        image: Input image (RGB)
        bboxes: List of (class_id, x_center, y_center, width, height) in normalized coords
        color: Optional override color, else uses class-based colors
        thickness: Line thickness
        
    Returns:
        Image with drawn bounding boxes
    """
    img_with_boxes = image.copy()
    h, w = image.shape[:2]
    
    for class_id, x_center, y_center, width, height in bboxes:
        # Use per-class color if no override color provided
        box_color = color if color is not None else get_color_for_class(int(class_id))
        
        # Convert to pixel coordinates
        x_min = int((x_center - width / 2) * w)
        y_min = int((y_center - height / 2) * h)
        x_max = int((x_center + width / 2) * w)
        y_max = int((y_center + height / 2) * h)
        
        # Draw rectangle with thicker line
        cv2.rectangle(img_with_boxes, (x_min, y_min), (x_max, y_max), box_color, thickness)
        
        # Draw class ID label
        label = f"Class {int(class_id)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Draw background for text
        cv2.rectangle(
            img_with_boxes,
            (x_min, y_min - text_height - 5),
            (x_min + text_width, y_min),
            box_color,
            -1
        )
        cv2.putText(
            img_with_boxes,
            label,
            (x_min, y_min - 5),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )
    
    return img_with_boxes


def resize_image(
    image: np.ndarray,
    max_width: int = 800,
    max_height: int = 600
) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio.
    
    Args:
        image: Input image
        max_width: Maximum width
        max_height: Maximum height
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    
    # Calculate scaling factor
    scale = min(max_width / w, max_height / h, 1.0)
    
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    return image


def create_comparison_view(
    original: np.ndarray,
    augmented: np.ndarray,
    bboxes_original: Optional[List[Tuple[int, float, float, float, float]]] = None,
    bboxes_augmented: Optional[List[Tuple[int, float, float, float, float]]] = None
) -> np.ndarray:
    """
    Create side-by-side comparison of original and augmented images.
    
    Args:
        original: Original image
        augmented: Augmented image
        bboxes_original: Bboxes for original image
        bboxes_augmented: Bboxes for augmented image
        
    Returns:
        Combined comparison image
    """
    # Draw bboxes if provided
    img1 = draw_bboxes(original, bboxes_original) if bboxes_original else original
    img2 = draw_bboxes(augmented, bboxes_augmented) if bboxes_augmented else augmented
    
    # Resize to same height
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    target_height = max(h1, h2)
    
    if h1 != target_height:
        img1 = cv2.resize(img1, (int(w1 * target_height / h1), target_height))
    if h2 != target_height:
        img2 = cv2.resize(img2, (int(w2 * target_height / h2), target_height))
    
    # Concatenate horizontally
    return np.hstack([img1, img2])


def get_bbox_corners(bbox: Tuple[int, float, float, float, float], 
                     img_height: int, img_width: int) -> np.ndarray:
    """
    Get corner points of bbox in pixel coordinates.
    
    Args:
        bbox: (class_id, x_center, y_center, width, height) in normalized coords
        img_height: Image height in pixels
        img_width: Image width in pixels
        
    Returns:
        Array of 4 corner points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """
    class_id, x_center, y_center, width, height = bbox
    
    # Convert to pixel coordinates
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    # Corner points (top-left, top-right, bottom-right, bottom-left)
    corners = np.array([
        [x_center_px - width_px/2, y_center_px - height_px/2],
        [x_center_px + width_px/2, y_center_px - height_px/2],
        [x_center_px + width_px/2, y_center_px + height_px/2],
        [x_center_px - width_px/2, y_center_px + height_px/2]
    ], dtype=np.float32)
    
    return corners


def rotate_bbox(corners: np.ndarray, angle: float, center: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Rotate bbox corners by given angle.
    
    Args:
        corners: Array of corner points
        angle: Rotation angle in degrees (positive = CCW)
        center: Rotation center [x, y], default is centroid
        
    Returns:
        Rotated corner points
    """
    if center is None:
        center = np.mean(corners, axis=0)
    
    angle_rad = np.radians(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Rotation matrix
    rot_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    # Translate to origin, rotate, translate back
    center_arr = np.asarray(center)
    rotated = (corners - center_arr) @ rot_matrix.T + center_arr
    
    return rotated


def draw_rotated_bboxes(
    image: np.ndarray,
    bboxes: List[Tuple[int, float, float, float, float]],
    color: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2
) -> np.ndarray:
    """
    Draw YOLO bboxes as rotated rectangles (oriented bounding boxes).
    Uses distinct colors for each class.
    
    Args:
        image: Input image (RGB)
        bboxes: List of YOLO format bboxes
        color: Optional override color, else uses class-based colors
        thickness: Line thickness
        
    Returns:
        Image with drawn rotated bounding boxes
    """
    img_with_boxes = image.copy()
    h, w = image.shape[:2]
    
    for bbox in bboxes:
        class_id = int(bbox[0])
        # Use per-class color if no override color provided
        box_color = color if color is not None else get_color_for_class(class_id)
        corners = get_bbox_corners(bbox, h, w)
        
        # Draw rotated rectangle as polygon with thick line
        corners_int = corners.astype(np.int32)
        cv2.polylines(img_with_boxes, [corners_int], isClosed=True, color=box_color, thickness=thickness)
        
        # Draw filled corners for visibility
        for pt in corners_int:
            cv2.circle(img_with_boxes, tuple(pt), 2, box_color, -1)
        
        # Draw center point
        center = np.mean(corners, axis=0).astype(int)
        cv2.circle(img_with_boxes, tuple(center), 4, (255, 255, 255), -1)
        cv2.circle(img_with_boxes, tuple(center), 3, box_color, -1)
        
        # Draw class ID at center with background
        label = f"C{class_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 2
        
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Background rectangle for text
        cv2.rectangle(
            img_with_boxes,
            (center[0] - text_width//2 - 3, center[1] - text_height//2 - 3),
            (center[0] + text_width//2 + 3, center[1] + text_height//2 + 3),
            box_color,
            -1
        )
        
        cv2.putText(
            img_with_boxes,
            label,
            (center[0] - text_width//2, center[1] + text_height//2),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )
    
    return img_with_boxes


def apply_transforms_to_bboxes(
    bboxes: List[Tuple[int, float, float, float, float]],
    img_height: int,
    img_width: int,
    rotation: float = 0,
    scale: float = 1.0,
    shear: float = 0,
    flip_h: bool = False,
    flip_v: bool = False
) -> List[Tuple[int, float, float, float, float]]:
    """
    Apply geometric transformations to bboxes for visualization.
    This helps show how bboxes transform with the image.
    
    Args:
        bboxes: Original YOLO format bboxes
        img_height: Image height
        img_width: Image width
        rotation: Rotation angle in degrees
        scale: Scale factor
        shear: Shear angle in degrees
        flip_h: Horizontal flip
        flip_v: Vertical flip
        
    Returns:
        Transformed bboxes in YOLO format
    """
    transformed_bboxes = []
    center_x, center_y = img_width / 2, img_height / 2
    center = np.array([center_x, center_y], dtype=np.float32)
    
    for bbox in bboxes:
        class_id, x, y, w, h = bbox
        corners = get_bbox_corners(bbox, img_height, img_width)
        
        # Apply transformations in order
        if flip_h:
            corners[:, 0] = img_width - corners[:, 0]
        
        if flip_v:
            corners[:, 1] = img_height - corners[:, 1]
        
        if rotation != 0:
            corners = rotate_bbox(corners, rotation, center=center)
        
        if scale != 1.0:
            corners = (corners - center) * scale + center
        
        if shear != 0:
            # Shear transformation matrix
            shear_rad = np.radians(shear)
            shear_matrix = np.array([
                [1, np.tan(shear_rad)],
                [0, 1]
            ])
            corners = (corners - center) @ shear_matrix.T + center
        
        # Get new bbox from transformed corners
        new_x_min, new_y_min = np.min(corners, axis=0)
        new_x_max, new_y_max = np.max(corners, axis=0)
        
        # Clamp to image boundaries
        new_x_min = max(0, min(new_x_min, img_width))
        new_y_min = max(0, min(new_y_min, img_height))
        new_x_max = max(0, min(new_x_max, img_width))
        new_y_max = max(0, min(new_y_max, img_height))
        
        # Convert back to YOLO format
        new_width = (new_x_max - new_x_min) / img_width
        new_height = (new_y_max - new_y_min) / img_height
        new_x_center = (new_x_min + new_x_max) / (2 * img_width)
        new_y_center = (new_y_min + new_y_max) / (2 * img_height)
        
        transformed_bboxes.append((class_id, new_x_center, new_y_center, new_width, new_height))
    
    return transformed_bboxes


def validate_image(image: np.ndarray) -> bool:
    """
    Validate image array.
    
    Args:
        image: Image array
        
    Returns:
        True if valid, False otherwise
    """
    if image is None:
        return False
    
    if not isinstance(image, np.ndarray):
        return False
    
    if len(image.shape) not in [2, 3]:
        return False
    
    if len(image.shape) == 3 and image.shape[2] not in [1, 3, 4]:
        return False
    
    return True
