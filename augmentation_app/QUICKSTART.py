"""Quick Start Guide - Run This First!"""

print("""
==================================================================
                      QUICK START GUIDE
         Data Augmentation Studio - Setup & Demo
==================================================================

INSTALLATION
============
1. Install dependencies:
   pip install -r requirements.txt

2. Or use Conda:
   conda env create -f environment.yml
   conda activate augmentation-studio

------------------------------------------------------------------

RUN STREAMLIT APP
=================
   streamlit run app.py

   Then open: http://localhost:8501
   
   Features:
   - Upload images and YOLO labels
   - Apply 50+ augmentations
   - Export as ZIP
   - Try with sample images

------------------------------------------------------------------

GENERATE DEMO SAMPLES
=====================
   python demo.py
   
   Creates sample images with:
   - Individual augmentation examples
   - Combined Roboflow-style augmentations  
   - Side-by-side before/after comparisons
   - Saved to: demo_output/

------------------------------------------------------------------

USAGE EXAMPLES
==============
   python examples.py
   
   Shows how to:
   - Basic augmentation
   - Batch processing
   - Custom augmentations
   - YOLO label handling

------------------------------------------------------------------

50+ AUGMENTATIONS
=================

Geometric (10):
  - Horizontal/Vertical Flip
  - Rotate, RandomRotate90, Transpose
  - Elastic, Grid, Optical Distortion
  - Perspective, Scale, Translate

Color (16):
  - Brightness, Contrast, Combined B/C
  - Hue, Saturation, RGB Shift
  - Channel Shuffle/Dropout
  - Grayscale, Invert, Solarize
  - Equalize, Posterize
  - 3x Blur types, 2x Noise types
  - CLAHE, Sharpen

Weather (4):
  - Rain, Fog, Sun Flare, Shadow

Advanced (4):
  - Cutout, Grid Dropout, Mask Dropout
  - Random Erasing

------------------------------------------------------------------

APP WORKFLOW
============

Step 1: UPLOAD
   - Drag/drop images
   - Optional: Upload YOLO .txt labels
   - View preview

Step 2: CONFIGURE
   - Use expandable sidebar sections
   - Enable augmentations
   - Adjust probabilities & parameters
   - 7 collapsible groups

Step 3: AUGMENT  
   - Select 1-10 augmentations per image
   - View progress bar
   - Real-time preview

Step 4: DOWNLOAD
   - Prepare files
   - Download as ZIP
   - Includes both .jpg and .txt files

Step 5: DEMO (Optional)
   - Generate sample image
   - Try quick presets
   - See before/after preview

------------------------------------------------------------------

TIPS & TRICKS
=============

1. Use Demo Tab to preview augmentations BEFORE uploading
   
2. Quick Presets in demo:
   - Light: Basic transforms
   - Medium: Moderate + blur
   - Strong: All features
   - Custom: Pick your own

3. For best results:
   - Enable 2-3 geometric + 2-3 color transforms
   - Set probability 0.5-1.0
   - Use resize for consistency

4. YOLO Labels:
   - Format: class_id x_center y_center width height
   - All coordinates normalized (0-1)
   - Automatically transformed during augmentation

------------------------------------------------------------------

FILES STRUCTURE
===============

augmentation_app/
├── app.py                      Main Streamlit app
├── demo.py                     Demo generator
├── examples.py                 Usage examples
├── core/
│   ├── config.py              Configuration (50+ params)
│   ├── builder.py             Pipeline builder
│   ├── pipeline.py            Execution engine
│   ├── yolo.py                YOLO format handler
│   ├── file_manager.py        I/O operations
│   └── augmentation_registry.py  Custom plugin system
├── utils/
│   ├── image_utils.py         Drawing & resizing
│   ├── io_utils.py            ZIP & file ops
│   └── validation.py          Validations
├── requirements.txt           Dependencies
├── environment.yml            Conda environment
└── README.md                  Full documentation

------------------------------------------------------------------

COMMON WORKFLOWS
================

Workflow 1: Simple Augmentation
   1. streamlit run app.py
   2. Upload images
   3. Enable: Horizontal Flip + Rotate + Brightness
   4. Augment 3x per image
   5. Download ZIP

Workflow 2: Dataset Augmentation
   1. streamlit run app.py
   2. Upload 100 images + labels
   3. Enable 5-6 augmentations
   4. Augment 2-3x per image
   5. Download (now 200-300 images!)

Workflow 3: Roboflow-style
   1. streamlit run app.py
   2. Go to Demo tab
   3. Select "Strong" preset
   4. Click "Preview"
   5. See side-by-side comparison
   6. Then upload your data

------------------------------------------------------------------

CUSTOM AUGMENTATIONS
====================

Add your own transforms:

from core.augmentation_registry import AugmentationRegistry

@AugmentationRegistry.register("my_custom")
def my_custom(image, **kwargs):
    # Your code here
    return image

Then enable in app and use!

------------------------------------------------------------------

TROUBLESHOOTING
===============

Issue: Port 8501 already in use
→ streamlit run app.py --server.port 8502

Issue: Out of memory with large images
→ Reduce output size in "Output" settings

Issue: No augmentations visible
→ Check probability is > 0.0

Issue: Labels not preserved
→ Ensure .txt files match image names (no .txt = no labels)

------------------------------------------------------------------

YOU'RE READY!
=============

Next steps:
1. pip install -r requirements.txt
2. streamlit run app.py
3. Open http://localhost:8501
4. Try the Demo tab first!
5. Upload your images
6. Generate augmented dataset

Questions? Check README.md for full documentation.

==================================================================
""")