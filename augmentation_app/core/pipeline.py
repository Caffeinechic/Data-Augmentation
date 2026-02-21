"""Augmentation pipeline execution."""
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import albumentations as A
from .config import AugmentationConfig
from .builder import AugmentationBuilder


class AugmentationPipeline:
    """Execute augmentation pipeline on images and labels."""
    
    def __init__(self, config: AugmentationConfig):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: AugmentationConfig instance
        """
        self.config = config
        self.builder = AugmentationBuilder(config)
        self.transform = self.builder.build()
        self.logger = logging.getLogger(__name__)
    
    def apply(
        self,
        image: np.ndarray,
        bboxes: Optional[List[Tuple[int, float, float, float, float]]] = None
    ) -> Dict:
        """
        Apply augmentation pipeline to image and bounding boxes.
        
        Args:
            image: Input image as numpy array
            bboxes: Optional list of (class_id, x_center, y_center, width, height) in YOLO format
            
        Returns:
            Dictionary containing:
                - 'image': Augmented image
                - 'bboxes': Augmented bboxes in YOLO format
                - 'class_labels': Class IDs
        """
        try:
            if bboxes is None or len(bboxes) == 0:
                # No bounding boxes
                transformed = self.transform(image=image, bboxes=[], class_labels=[])
            else:
                # Extract class labels and bbox coordinates
                class_labels = [bbox[0] for bbox in bboxes]
                bbox_coords = [[bbox[1], bbox[2], bbox[3], bbox[4]] for bbox in bboxes]
                
                # Apply transformation
                transformed = self.transform(
                    image=image,
                    bboxes=bbox_coords,
                    class_labels=class_labels
                )
            
            # Reconstruct YOLO format
            result_bboxes = []
            if transformed['bboxes']:
                for bbox, class_id in zip(transformed['bboxes'], transformed['class_labels']):
                    result_bboxes.append((class_id, bbox[0], bbox[1], bbox[2], bbox[3]))
            
            return {
                'image': transformed['image'],
                'bboxes': result_bboxes,
                'class_labels': transformed.get('class_labels', [])
            }
        
        except Exception as e:
            self.logger.error(f"Augmentation failed: {str(e)}")
            # Return original data on failure
            return {
                'image': image,
                'bboxes': bboxes if bboxes else [],
                'class_labels': [bbox[0] for bbox in bboxes] if bboxes else []
            }
    
    def apply_batch(
        self,
        images: List[np.ndarray],
        bboxes_list: Optional[List[List[Tuple[int, float, float, float, float]]]] = None,
        num_augmentations: int = 1
    ) -> List[Dict]:
        """
        Apply augmentation pipeline to batch of images.
        
        Args:
            images: List of input images
            bboxes_list: Optional list of bbox lists for each image
            num_augmentations: Number of augmented versions per image
            
        Returns:
            List of augmentation results
        """
        results = []
        
        if bboxes_list is None:
            bboxes_list = [[] for _ in range(len(images))]
        
        for idx, (image, bboxes) in enumerate(zip(images, bboxes_list)):
            for aug_idx in range(num_augmentations):
                result = self.apply(image, bboxes)
                result['original_index'] = idx
                result['augmentation_index'] = aug_idx
                results.append(result)
        
        return results
    
    def get_active_transforms(self) -> List[str]:
        """
        Get list of active transform names.
        
        Returns:
            List of transform names
        """
        return [transform.__class__.__name__ for transform in self.transform.transforms]
