"""Transform tracking for bbox visualization."""
from typing import Dict, List, Tuple, Optional
import albumentations as A
from dataclasses import dataclass


@dataclass
class TransformInfo:
    """Information about applied transformations."""
    rotation_angle: float = 0.0
    scale_factor: float = 1.0
    shear_angle: float = 0.0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    perspective_applied: bool = False
    crop_applied: bool = False
    transform_names: List[str] = None  # type: ignore
    
    def __post_init__(self):
        if self.transform_names is None:
            self.transform_names = []


def extract_transform_params(transform) -> TransformInfo:  # type: ignore
    """
    Extract transformation parameters from Albumentations transforms.
    
    Args:
        transform: Albumentations transform instance
        
    Returns:
        TransformInfo object with extracted parameters
    """
    info = TransformInfo()
    transform_name = transform.__class__.__name__
    info.transform_names = [transform_name]
    
    # Extract parameters based on transform type
    if hasattr(transform, 'limit') and hasattr(transform, 'p'):
        # Brightness, Contrast, etc.
        pass
    
    elif isinstance(transform, A.Rotate):
        if hasattr(transform, 'limit'):
            # limit could be a tuple or int
            limit = transform.limit
            if isinstance(limit, (tuple, list)):
                info.rotation_angle = sum(limit) / 2
            else:
                info.rotation_angle = limit
    
    elif isinstance(transform, A.Perspective):
        info.perspective_applied = True
    
    elif isinstance(transform, A.HorizontalFlip):
        info.flip_horizontal = True
    
    elif isinstance(transform, A.VerticalFlip):
        info.flip_vertical = True
    
    elif isinstance(transform, A.Affine):
        if hasattr(transform, 'rotate'):
            info.rotation_angle = transform.rotate if isinstance(transform.rotate, (int, float)) else 0
        if hasattr(transform, 'scale'):
            info.scale_factor = transform.scale if isinstance(transform.scale, (int, float)) else 1.0
        if hasattr(transform, 'shear'):
            info.shear_angle = transform.shear if isinstance(transform.shear, (int, float)) else 0
    
    elif isinstance(transform, (A.Crop, A.CenterCrop, A.RandomCrop)):
        info.crop_applied = True
    
    elif hasattr(transform, 'transforms'):
        # For Compose-like objects, extract info from all child transforms
        all_names = []
        for t in transform.transforms:
            sub_info = extract_transform_params(t)
            if sub_info.rotation_angle != 0:
                info.rotation_angle += sub_info.rotation_angle
            if sub_info.scale_factor != 1.0:
                info.scale_factor *= sub_info.scale_factor
            if sub_info.shear_angle != 0:
                info.shear_angle += sub_info.shear_angle
            info.flip_horizontal = info.flip_horizontal or sub_info.flip_horizontal
            info.flip_vertical = info.flip_vertical or sub_info.flip_vertical
            info.perspective_applied = info.perspective_applied or sub_info.perspective_applied
            info.crop_applied = info.crop_applied or sub_info.crop_applied
            all_names.extend(sub_info.transform_names if sub_info.transform_names else [])
        info.transform_names = all_names
    
    return info


def build_transform_summary(pipeline: A.Compose) -> Dict:
    """
    Build summary of transforms in pipeline.
    
    Args:
        pipeline: Albumentations Compose pipeline
        
    Returns:
        Dictionary with transform information
    """
    summary = {
        'total_transforms': len(pipeline.transforms) if hasattr(pipeline, 'transforms') else 0,
        'has_rotation': False,
        'has_flip': False,
        'has_perspective': False,
        'has_crop': False,
        'transform_names': [],
        'transform_details': {}
    }
    
    if hasattr(pipeline, 'transforms'):
        for transform in pipeline.transforms:
            name = transform.__class__.__name__
            summary['transform_names'].append(name)
            
            if 'Rotate' in name:
                summary['has_rotation'] = True
            if 'Flip' in name:
                summary['has_flip'] = True
            if 'Perspective' in name or 'Affine' in name:
                summary['has_perspective'] = True
            if 'Crop' in name:
                summary['has_crop'] = True
            
            summary['transform_details'][name] = str(transform)
    
    return summary


class BboxTransformationTracker:
    """Track bbox transformations through augmentation pipeline."""
    
    def __init__(self):
        """Initialize tracker."""
        self.applied_transforms = []
        self.transform_info = TransformInfo()
    
    def track_rotation(self, angle: float):
        """Track rotation."""
        self.transform_info.rotation_angle += angle
        self.applied_transforms.append(f"rotate({angle})")
    
    def track_scale(self, scale: float):
        """Track scale."""
        self.transform_info.scale_factor *= scale
        self.applied_transforms.append(f"scale({scale})")
    
    def track_flip(self, horizontal: bool = False, vertical: bool = False):
        """Track flip."""
        if horizontal:
            self.transform_info.flip_horizontal = not self.transform_info.flip_horizontal
        if vertical:
            self.transform_info.flip_vertical = not self.transform_info.flip_vertical
        self.applied_transforms.append(f"flip(h={horizontal}, v={vertical})")
    
    def get_summary(self) -> str:
        """Get human-readable summary."""
        parts = []
        if self.transform_info.rotation_angle != 0:
            parts.append(f"Rotation: {self.transform_info.rotation_angle:.1f}°")
        if self.transform_info.scale_factor != 1.0:
            parts.append(f"Scale: {self.transform_info.scale_factor:.2f}x")
        if self.transform_info.flip_horizontal:
            parts.append("Flip H")
        if self.transform_info.flip_vertical:
            parts.append("Flip V")
        if self.transform_info.perspective_applied:
            parts.append("Perspective")
        if self.transform_info.crop_applied:
            parts.append("Crop")
        return ", ".join(parts) if parts else "No transforms"
    
    def reset(self):
        """Reset tracker."""
        self.applied_transforms = []
        self.transform_info = TransformInfo()
