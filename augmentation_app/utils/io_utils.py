"""I/O utility functions (Procedural Programming)."""
import zipfile
import logging
from pathlib import Path
from typing import List, BinaryIO
import io


def create_zip_archive(
    files: List[Path],
    output_name: str = "augmented_data.zip"
) -> bytes:
    """
    Create ZIP archive from list of files.
    
    Args:
        files: List of file paths to include
        output_name: Name for the ZIP file
        
    Returns:
        ZIP file content as bytes
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in files:
            if file_path.exists():
                zip_file.write(file_path, file_path.name)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def get_file_extension(filename: str) -> str:
    """
    Get file extension from filename.
    
    Args:
        filename: File name
        
    Returns:
        Extension (lowercase, with dot)
    """
    return Path(filename).suffix.lower()


def is_image_file(filename: str) -> bool:
    """
    Check if file is an image based on extension.
    
    Args:
        filename: File name
        
    Returns:
        True if image file, False otherwise
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    return get_file_extension(filename) in image_extensions


def is_label_file(filename: str) -> bool:
    """
    Check if file is a label file.
    
    Args:
        filename: File name
        
    Returns:
        True if label file, False otherwise
    """
    return get_file_extension(filename) == '.txt'


def generate_unique_filename(
    base_name: str,
    extension: str,
    directory: Path,
    counter: int = 0
) -> str:
    """
    Generate unique filename in directory.
    
    Args:
        base_name: Base file name
        extension: File extension
        directory: Target directory
        counter: Starting counter
        
    Returns:
        Unique filename
    """
    while True:
        if counter == 0:
            filename = f"{base_name}{extension}"
        else:
            filename = f"{base_name}_{counter}{extension}"
        
        if not (directory / filename).exists():
            return filename
        
        counter += 1


def setup_logging(log_level: int = logging.INFO) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level
    """
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def bytes_to_mb(size_bytes: int) -> float:
    """
    Convert bytes to megabytes.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Size in megabytes
    """
    return size_bytes / (1024 * 1024)
