# 🎨 Data Augmentation Studio

A production-ready Streamlit web application for image data augmentation, replicating major Roboflow augmentations using Albumentations.

## ✨ Features

### 50+ Augmentations

**Geometric Transformations** (10)
- Horizontal/Vertical Flip  
- Rotate, Rotate90, Transpose
- Elastic Distortion, Grid Distortion, Optical Distortion
- Perspective Transform
- Random Scale, Translate, Shear
- Random Crop

**Color Transformations** (16)
- Brightness, Contrast, Combined B/C
- Hue Shift, Saturation, RGB Shift
- Channel Shuffle, Channel Dropout
- Grayscale, Invert, Solarize
- Equalize, Posterize
- Gaussian Blur, Motion Blur, Median Blur
- Gaussian Noise, ISO Noise
- CLAHE, Sharpen

**Environmental/Weather** (4)
- Rain, Fog, Sun Flare, Shadow

**Advanced Augmentations** (4)
- Cutout / Coarse Dropout
- Grid Dropout, Mask Dropout
- Random Erasing

**Custom Augmentations** (Extensible)
- Plugin system for user-defined transforms
- Pre-built custom stacks (color jitter, blur stack, etc.)

### Key Capabilities

✅ 50+ Roboflow-style augmentations  
✅ YOLO format bbox support  
✅ Batch processing (1-10x per image)  
✅ Real-time preview  
✅ ZIP archive export  
✅ Custom augmentation plugin system  
✅ Clean OOP + POP architecture  
✅ Fully configurable parameters  
✅ Production-ready code  

## 🏗 Architecture

```
augmentation_app/
├── app.py                              # Streamlit UI
├── core/                               # OOP Core
│   ├── config.py                      # AugmentationConfig (50+params)
│   ├── builder.py                     # AugmentationBuilder
│   ├── pipeline.py                    # AugmentationPipeline
│   ├── yolo.py                        # YOLOProcessor
│   ├── file_manager.py                # FileManager
│   └── augmentation_registry.py       # Plugin System
├── utils/                              # POP Utilities
│   ├── image_utils.py                 # Drawing, resizing
│   ├── io_utils.py                    # I/O, ZIP creation
│   └── validation.py                  # Validation helpers
└── requirements.txt
```

## ⚡ Installation

```bash
pip install -r requirements.txt
```

Or with Conda:

```bash
conda env create -f environment.yml
conda activate augmentation-studio
```

## 🚀 Usage

```bash
streamlit run app.py
```

### Workflow

1. **Upload** - Select images + optional YOLO labels
2. **Configure** - Use expandable sidebar sections
3. **Augment** - Apply 1-10 versions per image
4. **Download** - Export as ZIP archive

## 🔧 Custom Augmentations

### Using Plugin System

```python
from core.augmentation_registry import AugmentationRegistry
import albumentations as A

# Register custom augmentation
@AugmentationRegistry.register("my_custom_aug")
def my_aug(image, **kwargs):
    transform = A.Compose([
        A.GaussianBlur(blur_limit=5, p=0.7),
        A.RandomBrightness(limit=0.2, p=0.5)
    ])
    return transform(image=image)['image']

# Use in config
config.register_custom_augmentation("my_custom_aug", my_aug)
```

### Pre-built Custom Stacks

- `custom_brightness_boost` - Brightness + Contrast
- `custom_color_jitter` - HSV + RGB shifts
- `custom_mild_blur` - Gaussian + Motion blur

## 📊 Configuration

Each augmentation exposes:
- **Toggle** - Enable/disable
- **Probability** - Application chance (0-1)
- **Parameters** - Transform-specific settings

All organized in collapsible sidebar sections:
- 📐 Geometric
- 🎨 Color
- 🌫️ Blur & Noise
- ✨ Effects
- 🌦️ Weather
- 🔧 Advanced
- 📏 Output

## 📦 YOLO Support

Automatically handles:
- Parsing `.txt` label files
- YOLO ↔ Pascal VOC conversion
- Bbox integrity during transforms
- Export augmented labels

## 💾 Output Format

Generated files:
```
aug_0000.jpg  +  aug_0000.txt
aug_0001.jpg  +  aug_0001.txt
...
augmented_dataset.zip
```

## 🛠 Tech Stack

- **Python 3.10+**
- **Streamlit** - Web UI
- **Albumentations** - 50+ transforms
- **OpenCV** - Image processing
- **NumPy** - Array operations

## 🎯 Design Principles

### Object-Oriented (Core)
- `AugmentationConfig` - Configuration
- `AugmentationBuilder` - Pipeline construction
- `AugmentationPipeline` - Execution
- `YOLOProcessor` - Label handling
- `FileManager` - I/O

### Procedural (Utilities)
- Image drawing/visualization
- ZIP creation
- Validation helpers
- File operations

### Extensible
- Plugin registry system
- Custom augmentation support
- Easy to add new transforms

## 📝 License

MIT

## 👨‍💻 Built For

Computer vision teams needing simple, powerful augmentation workflows.

