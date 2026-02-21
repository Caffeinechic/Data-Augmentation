"""YOLO format processing and conversion."""
from typing import List, Tuple, Optional
import numpy as np
from pathlib import Path


class YOLOProcessor:
    """Handle YOLO format bounding box operations."""
    
    def __init__(self):
        """Initialize YOLO processor."""
        pass
    
    @staticmethod
    def parse_yolo_label(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
        """
        Parse YOLO format label file.
        
        Args:
            label_path: Path to YOLO .txt label file
            
        Returns:
            List of tuples (class_id, x_center, y_center, width, height)
        """
        if not label_path.exists():
            return []
        
        labels = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    labels.append((class_id, x_center, y_center, width, height))
        
        return labels
    
    @staticmethod
    def yolo_to_pascal(
        yolo_labels: List[Tuple[int, float, float, float, float]],
        image_width: int,
        image_height: int
    ) -> List[Tuple[int, int, int, int, int]]:
        """
        Convert YOLO format to Pascal VOC format.
        
        Args:
            yolo_labels: List of (class_id, x_center, y_center, width, height) in normalized coords
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            List of (class_id, x_min, y_min, x_max, y_max) in pixel coordinates
        """
        pascal_boxes = []
        
        for class_id, x_center, y_center, width, height in yolo_labels:
            x_min = int((x_center - width / 2) * image_width)
            y_min = int((y_center - height / 2) * image_height)
            x_max = int((x_center + width / 2) * image_width)
            y_max = int((y_center + height / 2) * image_height)
            
            # Clamp to image boundaries
            x_min = max(0, min(x_min, image_width - 1))
            y_min = max(0, min(y_min, image_height - 1))
            x_max = max(0, min(x_max, image_width))
            y_max = max(0, min(y_max, image_height))
            
            pascal_boxes.append((class_id, x_min, y_min, x_max, y_max))
        
        return pascal_boxes
    
    @staticmethod
    def pascal_to_yolo(
        pascal_boxes: List[Tuple[int, int, int, int, int]],
        image_width: int,
        image_height: int
    ) -> List[Tuple[int, float, float, float, float]]:
        """
        Convert Pascal VOC format to YOLO format.
        
        Args:
            pascal_boxes: List of (class_id, x_min, y_min, x_max, y_max) in pixel coordinates
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            List of (class_id, x_center, y_center, width, height) in normalized coords
        """
        yolo_labels = []
        
        for class_id, x_min, y_min, x_max, y_max in pascal_boxes:
            x_center = ((x_min + x_max) / 2) / image_width
            y_center = ((y_min + y_max) / 2) / image_height
            width = (x_max - x_min) / image_width
            height = (y_max - y_min) / image_height
            
            # Clamp to [0, 1]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            width = max(0.0, min(1.0, width))
            height = max(0.0, min(1.0, height))
            
            yolo_labels.append((class_id, x_center, y_center, width, height))
        
        return yolo_labels
    
    @staticmethod
    def save_yolo_label(
        label_path: Path,
        yolo_labels: List[Tuple[int, float, float, float, float]]
    ) -> None:
        """
        Save YOLO format labels to file.
        
        Args:
            label_path: Path to output .txt file
            yolo_labels: List of (class_id, x_center, y_center, width, height)
        """
        with open(label_path, 'w') as f:
            for class_id, x_center, y_center, width, height in yolo_labels:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    @staticmethod
    def albumentations_to_yolo(
        bboxes: List[List[float]],
        class_labels: List[int],
        image_width: int,
        image_height: int
    ) -> List[Tuple[int, float, float, float, float]]:
        """
        Convert Albumentations bboxes to YOLO format.
        
        Args:
            bboxes: List of [x_min, y_min, x_max, y_max] in normalized coordinates
            class_labels: List of class IDs
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            List of (class_id, x_center, y_center, width, height)
        """
        yolo_labels = []
        
        for bbox, class_id in zip(bboxes, class_labels):
            x_min, y_min, x_max, y_max = bbox
            
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            width = x_max - x_min
            height = y_max - y_min
            
            yolo_labels.append((class_id, x_center, y_center, width, height))
        
        return yolo_labels
