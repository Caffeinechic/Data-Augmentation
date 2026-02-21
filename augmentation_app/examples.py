"""Example usage and custom augmentation setup."""
from core.config import AugmentationConfig
from core.pipeline import AugmentationPipeline
from core.augmentation_registry import AugmentationRegistry, create_custom_augmentation
import albumentations as A
import cv2
import numpy as np


def example_basic_usage():
    """Basic usage example."""
    # Create configuration
    config = AugmentationConfig()
    
    # Enable some augmentations
    config.horizontal_flip = True
    config.rotate = True
    config.rotate_limit = 30
    config.brightness = True
    config.resize = True
    config.resize_width = 640
    config.resize_height = 640
    
    # Create pipeline
    pipeline = AugmentationPipeline(config)
    
    # Load image
    image = cv2.imread("image.jpg")
    if image is None:
        print("Error: Could not load image")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Apply augmentation
    result = pipeline.apply(image)
    augmented_image = result['image']
    
    return augmented_image


def example_with_bboxes():
    """Example with YOLO bounding boxes."""
    config = AugmentationConfig()
    config.rotate = True
    config.perspective = True
    config.cutout = True
    config.resize = True
    
    pipeline = AugmentationPipeline(config)
    
    image = cv2.imread("image.jpg")
    if image is None:
        print("Error: Could not load image")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # YOLO format: (class_id, x_center, y_center, width, height)
    bboxes = [
        (0, 0.5, 0.5, 0.3, 0.4),  # Person
        (1, 0.2, 0.3, 0.15, 0.2),  # Car
    ]
    
    result = pipeline.apply(image, bboxes)
    augmented_image = result['image']
    augmented_bboxes = result['bboxes']
    
    return augmented_image, augmented_bboxes


def example_batch_processing():
    """Example batch processing."""
    config = AugmentationConfig()
    config.horizontal_flip = True
    config.brightness = True
    config.gaussian_blur = True
    config.resize = True
    
    pipeline = AugmentationPipeline(config)
    
    images = []
    for i in range(3):
        img = cv2.imread(f"image{i}.jpg")
        if img is not None:
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    results = pipeline.apply_batch(images, num_augmentations=5)
    
    return results


def example_custom_augmentation():
    """Example of creating and using custom augmentation."""
    @AugmentationRegistry.register("my_contrast_boost")
    def my_contrast_boost(image, **kwargs):
        transform = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=0.4, p=1.0),
            A.GaussianBlur(blur_limit=3, p=0.5)
        ])
        return transform(image=image)['image']
    
    try:
        thermal_effect = create_custom_augmentation(
            "thermal_effect",
            [
                A.CLAHE(clip_limit=8.0, p=1.0),
                A.Equalize(p=0.5),
                A.Sharpen(alpha=(0.5, 1.0), lightness=(0.5, 1.0), p=1.0)
            ]
        )
    except Exception as e:
        print(f"Note: {e}")
        thermal_effect = None
    
    config = AugmentationConfig()
    config.register_custom_augmentation("my_contrast_boost", my_contrast_boost)
    if thermal_effect:
        config.register_custom_augmentation("thermal_effect", thermal_effect)
    
    custom_augs = AugmentationRegistry.list_all()
    print(f"Available custom augmentations: {custom_augs}")
    
    return config


def example_advanced_config():
    """Advanced configuration example."""
    config = AugmentationConfig()
    
    # Geometry stack
    config.rotate = True
    config.rotate_limit = 45
    config.rotate_prob = 0.8
    
    config.perspective = True
    config.perspective_scale = 0.1
    config.perspective_prob = 0.5
    
    config.elastic = True
    config.elastic_prob = 0.3
    
    # Color stack
    config.brightness = True
    config.brightness_limit = 0.3
    config.brightness_prob = 0.7
    
    config.hue = True
    config.hue_shift = 30
    config.hue_prob = 0.6
    
    config.saturation = True
    config.saturation_shift = 50
    config.saturation_prob = 0.6
    
    # Effects
    config.gaussian_blur = True
    config.blur_limit = 9
    config.gaussian_blur_prob = 0.4
    
    config.noise = True
    config.noise_prob = 0.3
    
    # Advanced
    config.cutout = True
    config.cutout_holes = 12
    config.cutout_height = 30
    config.cutout_width = 30
    config.cutout_prob = 0.5
    
    # Output
    config.resize = True
    config.resize_width = 1280
    config.resize_height = 720
    
    return config


if __name__ == "__main__":
    print("Data Augmentation Studio - Examples")
    print("=" * 50)
    
    print("\n1. Basic usage:")
    print("   Create config -> Enable augmentations -> Build pipeline -> Apply")
    
    print("\n2. Custom augmentation:")
    print("   Use @AugmentationRegistry.register() to add custom transforms")
    
    print("\n3. Batch processing:")
    print("   pipeline.apply_batch(images, num_augmentations=5)")
    
    print("\nSee example functions for detailed code")