"""Generate sample image and show augmentation preview."""
import numpy as np
import cv2
from pathlib import Path
from core.config import AugmentationConfig
from core.pipeline import AugmentationPipeline
from utils.image_utils import draw_bboxes, create_comparison_view


def create_sample_image(width: int = 640, height: int = 640) -> np.ndarray:
    """Create a sample image with objects."""
    image = np.ones((height, width, 3), dtype=np.uint8) * 200
    
    # Add colored shapes
    # Red square
    cv2.rectangle(image, (50, 50), (200, 200), (255, 0, 0), -1)
    
    # Green circle
    cv2.circle(image, (400, 150), 80, (0, 255, 0), -1)
    
    # Blue triangle
    pts = np.array([[100, 400], [250, 250], [250, 400]], np.int32)
    cv2.polylines(image, [pts], True, (0, 0, 255), 3)
    cv2.fillPoly(image, [pts], (0, 0, 255))
    
    # Yellow ellipse
    cv2.ellipse(image, (500, 450), (80, 60), 45, 0, 360, (0, 255, 255), -1)
    
    # Add some text
    cv2.putText(image, "Sample Image", (250, 600), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    
    # Add grid pattern
    for i in range(0, width, 50):
        cv2.line(image, (i, 0), (i, height), (150, 150, 150), 1)
    for i in range(0, height, 50):
        cv2.line(image, (0, i), (width, i), (150, 150, 150), 1)
    
    return image


def create_sample_with_bboxes() -> tuple:
    """Create sample image with YOLO bounding boxes."""
    image = create_sample_image()
    
    # YOLO format: (class_id, x_center_norm, y_center_norm, width_norm, height_norm)
    bboxes = [
        (0, 0.17, 0.17, 0.23, 0.23),   # Red square (class 0)
        (1, 0.62, 0.23, 0.25, 0.25),   # Green circle (class 1)
        (2, 0.23, 0.56, 0.25, 0.3),    # Blue triangle (class 2)
        (3, 0.78, 0.70, 0.25, 0.19),   # Yellow ellipse (class 3)
    ]
    
    return image, bboxes


def demo_single_augmentation(aug_name: str, enabled: bool = True):
    """Demo a single augmentation."""
    print(f"\n{'='*60}")
    print(f"  DEMO: {aug_name}")
    print(f"{'='*60}")
    
    # Create config
    config = AugmentationConfig()
    setattr(config, aug_name, enabled)
    setattr(config, f"{aug_name}_prob", 1.0)  # Always apply
    config.resize = False
    
    # Load sample
    image, bboxes = create_sample_with_bboxes()
    
    # Create pipeline
    pipeline = AugmentationPipeline(config)
    
    # Apply
    result = pipeline.apply(image, bboxes)
    
    print(f"\n  Original image size: {image.shape}")
    print(f"  Original bboxes: {len(bboxes)}")
    print(f"  Augmented image size: {result['image'].shape}")
    print(f"  Augmented bboxes: {len(result['bboxes'])}")
    
    # Save comparison
    img_with_orig_boxes = draw_bboxes(image.copy(), bboxes)
    img_with_aug_boxes = draw_bboxes(result['image'].copy(), result['bboxes'])
    
    # Save to disk
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    cv2.imwrite(
        str(output_dir / f"{aug_name}_comparison.jpg"),
        cv2.cvtColor(create_comparison_view(img_with_orig_boxes, img_with_aug_boxes), cv2.COLOR_RGB2BGR)
    )
    
    print(f"  [OK] Saved: demo_output/{aug_name}_comparison.jpg")


def demo_all_augmentations():
    """Demo all augmentations one by one."""
    augmentations = [
        "horizontal_flip",
        "vertical_flip",
        "rotate",
        "scale",
        "perspective",
        "brightness",
        "contrast",
        "hue",
        "saturation",
        "gaussian_blur",
        "noise",
        "cutout",
    ]
    
    for aug in augmentations:
        try:
            demo_single_augmentation(aug)
        except Exception as e:
            print(f"  [ERROR] {str(e)}")


def demo_combined_augmentations():
    """Demo combined augmentations (like Roboflow)."""
    print(f"\n{'='*60}")
    print(f"  DEMO: Combined Augmentations (Roboflow-style)")
    print(f"{'='*60}")
    
    # Create config with multiple augmentations
    config = AugmentationConfig()
    
    # Geometric
    config.horizontal_flip = True
    config.horizontal_flip_prob = 0.5
    config.rotate = True
    config.rotate_limit = 30
    config.rotate_prob = 0.7
    config.perspective = True
    config.perspective_prob = 0.5
    
    # Color
    config.brightness = True
    config.brightness_limit = 0.2
    config.brightness_prob = 0.6
    config.hue = True
    config.hue_shift = 20
    config.hue_prob = 0.5
    
    # Effects
    config.gaussian_blur = True
    config.blur_limit = 5
    config.gaussian_blur_prob = 0.3
    
    config.noise = True
    config.noise_prob = 0.2
    
    # Advanced
    config.cutout = True
    config.cutout_holes = 5
    config.cutout_height = 30
    config.cutout_width = 30
    config.cutout_prob = 0.4
    
    config.resize = False
    
    # Load sample
    image, bboxes = create_sample_with_bboxes()
    
    # Create pipeline
    pipeline = AugmentationPipeline(config)
    
    print(f"\n  Active transforms:")
    for transform in pipeline.get_active_transforms():
        print(f"    - {transform}")
    
    # Generate 4 augmentations
    print(f"\n  Generating 4 augmented versions...")
    results = pipeline.apply_batch([image], [bboxes], num_augmentations=4)
    
    # Save all
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    for idx, result in enumerate(results):
        img_with_boxes = draw_bboxes(result['image'].copy(), result['bboxes'])
        cv2.imwrite(
            str(output_dir / f"combined_aug_{idx}.jpg"),
            cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR)
        )
    
    print(f"  [OK] Saved 4 augmentations to demo_output/")


def demo_save_sample():
    """Save sample image and labeled version."""
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    # Save sample
    image, bboxes = create_sample_with_bboxes()
    
    # Original
    cv2.imwrite(
        str(output_dir / "sample_original.jpg"),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    
    # With bboxes
    img_with_boxes = draw_bboxes(image.copy(), bboxes)
    cv2.imwrite(
        str(output_dir / "sample_with_bboxes.jpg"),
        cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR)
    )
    
    # Save label file
    with open(output_dir / "sample.txt", "w") as f:
        for class_id, x_c, y_c, w, h in bboxes:
            f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
    
    print(f"\n[OK] Sample image files created in demo_output/:")
    print(f"   - sample_original.jpg")
    print(f"   - sample_with_bboxes.jpg")
    print(f"   - sample.txt (YOLO labels)")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DATA AUGMENTATION DEMO")
    print("="*60)
    
    # Create sample
    demo_save_sample()
    
    # Demo individual augmentations
    print("\n\nDemoing individual augmentations...")
    demo_all_augmentations()
    
    # Demo combined
    print("\n\nDemoing combined augmentations...")
    demo_combined_augmentations()
    
    print("\n" + "="*60)
    print("  ✅ Demo complete! Check demo_output/ folder")
    print("="*60)
