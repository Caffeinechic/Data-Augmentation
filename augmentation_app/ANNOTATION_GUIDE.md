# Annotation Verification & Preview Guide

## Overview
This guide explains how to use the file verification and annotation preview features when working with labeled datasets.

## Key Features

### 1. Automatic File Matching
The system automatically matches image files with their corresponding YOLO label files:
- Image: `dog.jpg` → Label: `dog.txt`
- Image: `person_1.png` → Label: `person_1.txt`
- Image: `scene.bmp` → Label: `scene.txt`

**Name matching rule**: Image stem (filename without extension) MUST match label file stem.

### 2. Verification Report
When you load files, a comprehensive verification report appears showing:

#### Metrics
- **Total Images**: How many images you uploaded
- **Matched Labels**: How many images have corresponding .txt files
- **Missing Labels**: How many images don't have labels

#### Detailed Panels
- **Expandable "Matched Image-Label Pairs"**: Shows all successful matches
  - Format: `image_name.jpg ✓ label_name.txt`
- **Expandable "Unmatched Images"**: Shows images without labels
  - Format: `image_name.jpg ⚠️ No matching .txt file`

### 3. Preview with Annotations
All image previews now show:
- **Bounding boxes** drawn on top of images
- **Captions** indicating label status:
  - `Image 1 [Labeled]` - Has annotations
  - `Image 2 [No Labels]` - No annotations

## Workflow Example

### Step 1: Prepare Files
Upload two groups of files:

**Group A: Images with labels**
```
dog.jpg + dog.txt
cat.jpg + cat.txt
bird.jpg + bird.txt
```

**Group B: Images without labels**
```
uncategorized_1.jpg
uncategorized_2.jpg
```

### Step 2: Load Files
1. Go to **Upload** tab
2. Upload all 5 images in one batch
3. Upload the 3 .txt files
4. Click "Load Files"

### Step 3: View Verification Report
You should see:
```
Total Images: 5
Matched Labels: 3
Missing Labels: 2

Matched Image-Label Pairs:
✓ bird.jpg ✓ bird.txt
✓ cat.jpg ✓ cat.txt
✓ dog.jpg ✓ dog.txt

Unmatched Images (No Labels):
⚠️ uncategorized_1.jpg: No matching .txt file
⚠️ uncategorized_2.jpg: No matching .txt file
```

### Step 4: Preview Images
Scroll down to see thumbnails:
- `dog.jpg [Labeled]` - Shows bounding boxes
- `cat.jpg [Labeled]` - Shows bounding boxes
- `bird.jpg [Labeled]` - Shows bounding boxes
- `uncategorized_1.jpg [No Labels]` - No boxes shown
- `uncategorized_2.jpg [No Labels]` - No boxes shown

### Step 5: Apply Augmentations
1. Choose augmentation settings
2. Click "Apply Augmentations"
3. View statistics:
   ```
   Images with annotations: 3/5
   Augmented images with bboxes: 9/15 (3 images × 3 augmentations + 2 unlabeled × 3)
   ```

### Step 6: Preview Results
Results preview shows:
- `Aug 1 [Labeled]` - Augmented bbox shown
- `Aug 2 [Labeled]` - Augmented bbox shown
- `Aug 3 [No Labels]` - No bbox shown
- etc.

### Step 7: Download
Click "Prepare Download" to save files:
- All 15 augmented images as .jpg files
- 9 corresponding .txt files (for labeled images)
- 6 images without labels (no .txt files)

## YOLO Label File Format

Label files (.txt) must contain bounding boxes in YOLO format:
```
class_id x_center y_center width height
```

**Rules**:
- One bbox per line
- `class_id`: Integer (0, 1, 2, ...)
- `x_center, y_center, width, height`: Floats between 0.0 and 1.0
- Coordinates are normalized to image dimensions

### Example `dog.txt`:
```
0 0.5 0.5 0.3 0.4
1 0.2 0.7 0.15 0.25
```

This means:
- Class 0 bbox centered at (50%, 50%), size 30%×40%
- Class 1 bbox centered at (20%, 70%), size 15%×25%

## Annotation Statistics

After augmentation, the system shows:

### Bbox Preservation
- **Original bboxes**: Count in original image
- **Augmented bboxes**: Count after transformation
- **Preservation %**: How many were kept (some may be cropped out)

### Coverage
- Total area covered by bboxes
- Average bbox size
- Class distribution

## Troubleshooting

### Problem: Images not matching with labels
**Solution**: Check that filenames exactly match:
- Image: `photo_001.jpg`
- Label: `photo_001.txt` (NOT `photo_001.txt.txt` or `photo001.txt`)

### Problem: No annotations showing in preview
**Causes**:
1. Label file not named correctly
2. Label file not uploaded
3. YOLO format incorrect
**Solution**: Check verification report for warnings

### Problem: Some bboxes missing after augmentation
**Cause**: Some bboxes may go outside image boundaries during rotation/perspective transforms
**Solution**: Check "Preserve bboxes" settings or adjust rotation limits

## Advanced Features

### Batch Processing with Verification
Process large datasets:
1. Upload 100s of images + labels
2. System automatically verifies all matches
3. See statistics on matched vs unmatched
4. Export report if needed

### Mixed Labeled/Unlabeled Data
Work with incomplete datasets:
- Labeled images: Get augmented with bbox transformations
- Unlabeled images: Get augmented without bbox handling
- Report shows exact counts of each

### Label Transformation
Annotations automatically:
- Rotate with image
- Scale with resize operations
- Adjust with perspective transforms
- Crop when parts go out of bounds

## Tips & Best Practices

✓ **Naming**: Use clear, consistent naming:
  - Good: `img_001.jpg` + `img_001.txt`
  - Bad: `image_001_final.jpg` + `001_label.txt`

✓ **Verification**: Always check the verification report before augmenting
  - Expand "Unmatched Images" if count is high
  - Fix missing labels before proceeding

✓ **Preview**: Look at preview images to verify annotations look correct
  - Bboxes should be tight around objects
  - Colors should indicate different classes

✓ **Augmentations**: Conservative rotations preserve more bboxes
  - Rotation < 30°: Most bboxes preserved
  - Rotation 30-45°: Some bboxes cropped
  - Rotation > 45°: Many bboxes may be lost

✓ **Downloading**: Always download before processing new batch
  - Results accumulate in output folder
  - New augmentations overwrite old ones
