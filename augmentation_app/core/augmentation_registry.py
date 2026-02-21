"""Custom augmentation plugin system."""
from typing import Callable, Dict, Any, Optional
import albumentations as A
import numpy as np


class AugmentationRegistry:
    """Registry for custom augmentations (plugin system)."""
    
    _registry: Dict[str, Callable] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable:
        """
        Decorator to register custom augmentation.
        
        Args:
            name: Augmentation name
            
        Returns:
            Decorator function
        """
        def decorator(func: Callable) -> Callable:
            cls._registry[name] = func
            return func
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Optional[Callable]:
        """Get registered augmentation."""
        return cls._registry.get(name)
    
    @classmethod
    def list_all(cls) -> list:
        """List all registered augmentations."""
        return list(cls._registry.keys())


@AugmentationRegistry.register("custom_brightness_boost")
def custom_brightness_boost(image: np.ndarray, **kwargs) -> np.ndarray:
    """Custom brightness boost transform."""
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.2, p=1.0)
    ])(image=image)['image']


@AugmentationRegistry.register("custom_color_jitter")
def custom_color_jitter(image: np.ndarray, **kwargs) -> np.ndarray:
    """Custom color jitter with multiple transforms."""
    return A.Compose([
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=20, val_shift_limit=10, p=0.8),
        A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.5)
    ])(image=image)['image']


@AugmentationRegistry.register("custom_mild_blur")
def custom_mild_blur(image: np.ndarray, **kwargs) -> np.ndarray:
    """Custom mild blur stack."""
    return A.Compose([
        A.GaussianBlur(blur_limit=5, p=0.7),
        A.MotionBlur(blur_limit=3, p=0.3)
    ])(image=image)['image']


def create_custom_augmentation(
    name: str,
    transform_list: list
) -> Callable:
    """
    Create custom augmentation from list of transforms.
    
    Args:
        name: Augmentation name
        transform_list: List of albumentations transforms
        
    Returns:
        Augmentation function
    """
    def augment(image: np.ndarray, **kwargs) -> np.ndarray:
        compose = A.Compose(transform_list)
        return compose(image=image)['image']
    
    # Register the custom augmentation
    AugmentationRegistry._registry[name] = augment
    return augment
