"""Utility functions for annotation handling and statistics."""
from typing import List, Tuple, Dict
import numpy as np


def calculate_bbox_stats(bboxes: List[Tuple]) -> Dict:
    """
    Calculate statistics about bboxes.
    
    Args:
        bboxes: List of YOLO format bboxes (class_id, x_center, y_center, width, height)
        
    Returns:
        Dict with bbox statistics
    """
    if not bboxes:
        return {
            'count': 0,
            'classes': [],
            'avg_area': 0,
            'area_range': (0, 0),
            'coverage': 0
        }
    
    bboxes_array = np.array(bboxes)
    
    # Calculate areas (width * height)
    areas = bboxes_array[:, 3] * bboxes_array[:, 4]
    
    return {
        'count': len(bboxes),
        'classes': sorted(set([int(b[0]) for b in bboxes])),
        'avg_area': float(np.mean(areas)),
        'area_range': (float(np.min(areas)), float(np.max(areas))),
        'coverage': float(np.sum(areas))
    }


def compare_bbox_preservation(original_bboxes: List[Tuple], augmented_bboxes: List[Tuple]) -> Dict:
    """
    Compare bboxes before and after augmentation.
    
    Args:
        original_bboxes: Original YOLO bboxes
        augmented_bboxes: Augmented YOLO bboxes
        
    Returns:
        Dict with preservation statistics
    """
    orig_count = len(original_bboxes)
    aug_count = len(augmented_bboxes)
    
    stats = {
        'original_count': orig_count,
        'augmented_count': aug_count,
        'created': max(0, aug_count - orig_count),
        'removed': max(0, orig_count - aug_count),
        'preserved_percentage': (aug_count / orig_count * 100) if orig_count > 0 else 0
    }
    
    if orig_count > 0:
        orig_stats = calculate_bbox_stats(original_bboxes)
        aug_stats = calculate_bbox_stats(augmented_bboxes)
        
        stats['original_coverage'] = orig_stats['coverage']
        stats['augmented_coverage'] = aug_stats['coverage']
        stats['original_avg_area'] = orig_stats['avg_area']
        stats['augmented_avg_area'] = aug_stats['avg_area']
    
    return stats


def verify_annotation_files(image_names: List[str], label_names: List[str]) -> Dict:
    """
    Verify that annotation files match image files.
    
    Args:
        image_names: List of image file names (with extensions)
        label_names: List of annotation file names (with extensions)
        
    Returns:
        Dict with verification results
    """
    from pathlib import Path
    
    image_stems = {Path(img).stem: img for img in image_names}
    label_stems = {Path(lbl).stem: lbl for lbl in label_names}
    
    matched = []
    unmatched_images = []
    unmatched_labels = []
    
    # Find matched pairs
    for stem in image_stems:
        if stem in label_stems:
            matched.append((image_stems[stem], label_stems[stem]))
        else:
            unmatched_images.append(image_stems[stem])
    
    # Find unmatched labels
    for stem in label_stems:
        if stem not in image_stems:
            unmatched_labels.append(label_stems[stem])
    
    return {
        'total_images': len(image_names),
        'total_labels': len(label_names),
        'matched_pairs': len(matched),
        'unmatched_images': unmatched_images,
        'unmatched_labels': unmatched_labels,
        'match_percentage': (len(matched) / len(image_names) * 100) if image_names else 0,
        'matched_pairs_list': matched
    }


def generate_annotation_report(matched_pairs: List[Tuple], unmatched: List[Tuple]) -> str:
    """
    Generate a text report of annotation verification.
    
    Args:
        matched_pairs: List of (image_name, label_name) tuples
        unmatched: List of (image_name, reason) tuples
        
    Returns:
        Formatted report string
    """
    report = []
    report.append("=" * 60)
    report.append("ANNOTATION VERIFICATION REPORT")
    report.append("=" * 60)
    report.append(f"\nMatched pairs: {len(matched_pairs)}")
    report.append(f"Unmatched images: {len(unmatched)}\n")
    
    if matched_pairs:
        report.append("MATCHED PAIRS:")
        report.append("-" * 60)
        for img, lbl in matched_pairs:
            report.append(f"  {img:40} <-> {lbl:15}")
    
    if unmatched:
        report.append("\nUNMATCHED IMAGES:")
        report.append("-" * 60)
        for img, reason in unmatched:
            report.append(f"  {img:40} - {reason}")
    
    report.append("\n" + "=" * 60)
    return "\n".join(report)
