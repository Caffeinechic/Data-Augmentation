"""File management and export operations."""
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2
from .yolo import YOLOProcessor


class FileManager:
    """Manage file I/O operations for augmented data."""
    
    def __init__(self, output_dir: Path):
        """
        Initialize file manager.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        self.yolo_processor = YOLOProcessor()
    
    def save_augmented_image(
        self,
        image: np.ndarray,
        filename: str,
        bboxes: Optional[List[Tuple[int, float, float, float, float]]] = None
    ) -> Tuple[Path, Optional[Path]]:
        """
        Save augmented image and optional label file.
        
        Args:
            image: Image array to save
            filename: Base filename (without extension)
            bboxes: Optional YOLO format bboxes
            
        Returns:
            Tuple of (image_path, label_path)
        """
        # Save image
        image_path = self.output_dir / f"{filename}.jpg"
        cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
        # Save label if bboxes provided
        label_path = None
        if bboxes and len(bboxes) > 0:
            label_path = self.output_dir / f"{filename}.txt"
            self.yolo_processor.save_yolo_label(label_path, bboxes)
        
        return image_path, label_path
    
    def save_batch(
        self,
        results: List[Dict],
        base_filename: str = "augmented"
    ) -> List[Tuple[Path, Optional[Path]]]:
        """
        Save batch of augmented results.
        
        Args:
            results: List of augmentation results
            base_filename: Base name for files
            
        Returns:
            List of (image_path, label_path) tuples
        """
        saved_files = []
        
        for idx, result in enumerate(results):
            filename = f"{base_filename}_{idx:04d}"
            image_path, label_path = self.save_augmented_image(
                result['image'],
                filename,
                result.get('bboxes')
            )
            saved_files.append((image_path, label_path))
        
        return saved_files
    
    def load_image(self, image_path: Path) -> np.ndarray:
        """
        Load image from file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Image as numpy array in RGB format
        """
        image = cv2.imread(str(image_path))
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return np.zeros((100, 100, 3), dtype=np.uint8)
    
    def load_image_with_labels(
        self,
        image_path: Path,
        label_path: Optional[Path] = None
    ) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
        """
        Load image and corresponding YOLO labels.
        
        Args:
            image_path: Path to image file
            label_path: Optional path to label file
            
        Returns:
            Tuple of (image, bboxes)
        """
        image = self.load_image(image_path)
        bboxes = []
        
        if label_path and label_path.exists():
            bboxes = self.yolo_processor.parse_yolo_label(label_path)
        
        return image, bboxes
    
    def clear_output_dir(self) -> None:
        """Clear all files in output directory."""
        if self.output_dir.exists():
            for file in self.output_dir.iterdir():
                if file.is_file():
                    file.unlink()
    
    def get_output_files(self) -> List[Path]:
        """
        Get list of all files in output directory.
        
        Returns:
            List of file paths
        """
        if not self.output_dir.exists():
            return []
        
        return list(self.output_dir.glob("*"))
