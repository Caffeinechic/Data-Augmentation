"""Streamlit Data Augmentation Web Application."""
import streamlit as st
import numpy as np
from pathlib import Path
import tempfile
from typing import List, Tuple, Optional
import cv2

from core.config import AugmentationConfig
from core.pipeline import AugmentationPipeline
from core.file_manager import FileManager
from core.yolo import YOLOProcessor
from utils.image_utils import draw_bboxes, draw_rotated_bboxes, resize_image, apply_transforms_to_bboxes
from utils.io_utils import create_zip_archive, is_image_file, setup_logging


# Page configuration
st.set_page_config(
    page_title="Data Augmentation Studio",
    page_icon="A",
    layout="wide"
)

# Setup logging
setup_logging()


def init_session_state():
    """Initialize session state variables."""
    if 'uploaded_images' not in st.session_state:
        st.session_state.uploaded_images = []
    if 'uploaded_labels' not in st.session_state:
        st.session_state.uploaded_labels = []
    if 'augmented_results' not in st.session_state:
        st.session_state.augmented_results = []
    if 'verification_report' not in st.session_state:
        st.session_state.verification_report = {}
    if 'file_manager' not in st.session_state:
        temp_dir = tempfile.mkdtemp()
        st.session_state.file_manager = FileManager(Path(temp_dir) / "output")


def render_sidebar() -> AugmentationConfig:
    """Render sidebar with augmentation controls."""
    st.sidebar.title("Augmentation Controls")
    
    config = AugmentationConfig()
    
    # Geometric Augmentations
    with st.sidebar.expander("Geometric", expanded=True):
        config.horizontal_flip = st.checkbox("Horizontal Flip", value=False, key="hflip")
        if config.horizontal_flip:
            config.horizontal_flip_prob = st.slider("H-Flip Prob", 0.0, 1.0, 0.5, 0.1, key="hflip_p")
        
        config.vertical_flip = st.checkbox("Vertical Flip", value=False, key="vflip")
        if config.vertical_flip:
            config.vertical_flip_prob = st.slider("V-Flip Prob", 0.0, 1.0, 0.5, 0.1, key="vflip_p")
        
        config.rotate = st.checkbox("Rotate", value=False, key="rot")
        if config.rotate:
            config.rotate_limit = st.slider("Rotation (°)", 0, 180, 45, 5, key="rot_lim")
            config.rotate_prob = st.slider("Rotate Prob", 0.0, 1.0, 0.5, 0.1, key="rot_p")
        
        config.rotate90 = st.checkbox("Rotate 90°", value=False, key="rot90")
        if config.rotate90:
            config.rotate90_prob = st.slider("Rotate90 Prob", 0.0, 1.0, 0.5, 0.1, key="rot90_p")
        
        config.transpose = st.checkbox("Transpose", value=False, key="trans")
        if config.transpose:
            config.transpose_prob = st.slider("Transpose Prob", 0.0, 1.0, 0.5, 0.1, key="trans_p")
        
        config.elastic = st.checkbox("Elastic Distortion", value=False, key="elast")
        if config.elastic:
            config.elastic_prob = st.slider("Elastic Prob", 0.0, 1.0, 0.5, 0.1, key="elast_p")
        
        config.grid_distortion = st.checkbox("Grid Distortion", value=False, key="grid_d")
        if config.grid_distortion:
            config.grid_distortion_prob = st.slider("GridDist Prob", 0.0, 1.0, 0.5, 0.1, key="grid_d_p")
        
        config.optical_distortion = st.checkbox("Optical Distortion", value=False, key="opt_d")
        if config.optical_distortion:
            config.optical_distortion_prob = st.slider("OptDist Prob", 0.0, 1.0, 0.5, 0.1, key="opt_d_p")
        
        config.scale = st.checkbox("Random Scale", value=False, key="scale")
        if config.scale:
            config.scale_limit = st.slider("Scale Limit", 0.0, 0.5, 0.2, 0.05, key="scale_lim")
            config.scale_prob = st.slider("Scale Prob", 0.0, 1.0, 0.5, 0.1, key="scale_p")
        
        config.perspective = st.checkbox("Perspective", value=False, key="persp")
        if config.perspective:
            config.perspective_scale = st.slider("Perspective Scale", 0.0, 0.15, 0.05, 0.01, key="persp_s")
            config.perspective_prob = st.slider("Perspective Prob", 0.0, 1.0, 0.5, 0.1, key="persp_p")
    
    # Color Augmentations
    with st.sidebar.expander("Color"):
        config.brightness = st.checkbox("Brightness", value=False, key="bright")
        if config.brightness:
            config.brightness_limit = st.slider("Brightness Limit", 0.0, 0.5, 0.2, 0.05, key="bright_lim")
            config.brightness_prob = st.slider("Brightness Prob", 0.0, 1.0, 0.5, 0.1, key="bright_p")
        
        config.contrast = st.checkbox("Contrast", value=False, key="cont")
        if config.contrast:
            config.contrast_limit = st.slider("Contrast Limit", 0.0, 0.5, 0.2, 0.05, key="cont_lim")
            config.contrast_prob = st.slider("Contrast Prob", 0.0, 1.0, 0.5, 0.1, key="cont_p")
        
        config.brightness_contrast = st.checkbox("Combined Brightness/Contrast", value=False, key="bc")
        if config.brightness_contrast:
            config.brightness_contrast_prob = st.slider("B/C Prob", 0.0, 1.0, 0.5, 0.1, key="bc_p")
        
        config.hue = st.checkbox("Hue Shift", value=False, key="hue")
        if config.hue:
            config.hue_shift = st.slider("Hue Shift", 0, 50, 20, 5, key="hue_s")
            config.hue_prob = st.slider("Hue Prob", 0.0, 1.0, 0.5, 0.1, key="hue_p")
        
        config.saturation = st.checkbox("Saturation", value=False, key="sat")
        if config.saturation:
            config.saturation_shift = st.slider("Saturation Shift", 0, 100, 30, 10, key="sat_s")
            config.saturation_prob = st.slider("Saturation Prob", 0.0, 1.0, 0.5, 0.1, key="sat_p")
        
        config.rgb_shift = st.checkbox("RGB Shift", value=False, key="rgb")
        if config.rgb_shift:
            config.rgb_shift_prob = st.slider("RGB Prob", 0.0, 1.0, 0.5, 0.1, key="rgb_p")
        
        config.channel_shuffle = st.checkbox("Channel Shuffle", value=False, key="ch_sh")
        if config.channel_shuffle:
            config.channel_shuffle_prob = st.slider("ChShuffle Prob", 0.0, 1.0, 0.5, 0.1, key="ch_sh_p")
        
        config.channel_dropout = st.checkbox("Channel Dropout", value=False, key="ch_do")
        if config.channel_dropout:
            config.channel_dropout_prob = st.slider("ChDropout Prob", 0.0, 1.0, 0.5, 0.1, key="ch_do_p")
        
        config.grayscale = st.checkbox("Grayscale", value=False, key="gray")
        if config.grayscale:
            config.grayscale_prob = st.slider("Grayscale Prob", 0.0, 1.0, 0.5, 0.1, key="gray_p")
        
        config.invert = st.checkbox("Invert", value=False, key="inv")
        if config.invert:
            config.invert_prob = st.slider("Invert Prob", 0.0, 1.0, 0.5, 0.1, key="inv_p")
    
    # Blur & Noise
    with st.sidebar.expander("Blur & Noise"):
        config.gaussian_blur = st.checkbox("Gaussian Blur", value=False, key="gblur")
        if config.gaussian_blur:
            config.blur_limit = st.slider("Blur Limit", 3, 15, 7, 2, key="gblur_lim")
            config.gaussian_blur_prob = st.slider("GBlur Prob", 0.0, 1.0, 0.5, 0.1, key="gblur_p")
        
        config.motion_blur = st.checkbox("Motion Blur", value=False, key="mblur")
        if config.motion_blur:
            config.motion_blur_limit = st.slider("Motion Blur Limit", 3, 15, 7, 2, key="mblur_lim")
            config.motion_blur_prob = st.slider("MBlur Prob", 0.0, 1.0, 0.5, 0.1, key="mblur_p")
        
        config.median_blur = st.checkbox("Median Blur", value=False, key="med_blur")
        if config.median_blur:
            config.median_blur_limit = st.slider("Median Blur Limit", 3, 15, 5, 2, key="med_blur_lim")
            config.median_blur_prob = st.slider("MedBlur Prob", 0.0, 1.0, 0.5, 0.1, key="med_blur_p")
        
        config.noise = st.checkbox("Gaussian Noise", value=False, key="noise")
        if config.noise:
            config.noise_prob = st.slider("Noise Prob", 0.0, 1.0, 0.5, 0.1, key="noise_p")
        
        config.iso_noise = st.checkbox("ISO Noise", value=False, key="iso_n")
        if config.iso_noise:
            config.iso_noise_prob = st.slider("ISONoise Prob", 0.0, 1.0, 0.5, 0.1, key="iso_n_p")
        
        config.clahe = st.checkbox("CLAHE", value=False, key="clahe")
        if config.clahe:
            config.clahe_prob = st.slider("CLAHE Prob", 0.0, 1.0, 0.5, 0.1, key="clahe_p")
    
    # Effects
    with st.sidebar.expander("Effects"):
        config.solarize = st.checkbox("Solarize", value=False, key="sol")
        if config.solarize:
            config.solarize_prob = st.slider("Solarize Prob", 0.0, 1.0, 0.5, 0.1, key="sol_p")
        
        config.equalize = st.checkbox("Equalize", value=False, key="eq")
        if config.equalize:
            config.equalize_prob = st.slider("Equalize Prob", 0.0, 1.0, 0.5, 0.1, key="eq_p")
        
        config.posterize = st.checkbox("Posterize", value=False, key="post")
        if config.posterize:
            config.posterize_bits = st.slider("Posterize Bits", 1, 8, 4, 1, key="post_b")
            config.posterize_prob = st.slider("Posterize Prob", 0.0, 1.0, 0.5, 0.1, key="post_p")
        
        config.sharpen = st.checkbox("Sharpen", value=False, key="sharp")
        if config.sharpen:
            config.sharpen_prob = st.slider("Sharpen Prob", 0.0, 1.0, 0.5, 0.1, key="sharp_p")
    
    # Weather
    with st.sidebar.expander("Weather"):
        config.rain = st.checkbox("Rain", value=False, key="rain")
        if config.rain:
            config.rain_prob = st.slider("Rain Prob", 0.0, 1.0, 0.5, 0.1, key="rain_p")
        
        config.fog = st.checkbox("Fog", value=False, key="fog")
        if config.fog:
            config.fog_prob = st.slider("Fog Prob", 0.0, 1.0, 0.5, 0.1, key="fog_p")
        
        config.sun_flare = st.checkbox("Sun Flare", value=False, key="sun")
        if config.sun_flare:
            config.sun_flare_prob = st.slider("SunFlare Prob", 0.0, 1.0, 0.5, 0.1, key="sun_p")
        
        config.shadow = st.checkbox("Shadow", value=False, key="shad")
        if config.shadow:
            config.shadow_prob = st.slider("Shadow Prob", 0.0, 1.0, 0.5, 0.1, key="shad_p")
    
    # Advanced
    with st.sidebar.expander("Advanced"):
        config.cutout = st.checkbox("Cutout / Coarse Dropout", value=False, key="cutout")
        if config.cutout:
            config.cutout_holes = st.slider("Holes", 1, 20, 8, 1, key="cutout_h")
            config.cutout_height = st.slider("Hole Height", 5, 100, 20, 5, key="cutout_hh")
            config.cutout_width = st.slider("Hole Width", 5, 100, 20, 5, key="cutout_w")
            config.cutout_prob = st.slider("Cutout Prob", 0.0, 1.0, 0.5, 0.1, key="cutout_p")
        
        config.grid_dropout = st.checkbox("Grid Dropout", value=False, key="grid_do")
        if config.grid_dropout:
            config.grid_dropout_prob = st.slider("GridDropout Prob", 0.0, 1.0, 0.5, 0.1, key="grid_do_p")
        
        config.mask_dropout = st.checkbox("Mask Dropout", value=False, key="mask_do")
        if config.mask_dropout:
            config.mask_dropout_prob = st.slider("MaskDropout Prob", 0.0, 1.0, 0.5, 0.1, key="mask_do_p")
    
    # Output
    with st.sidebar.expander("Output"):
        config.resize = st.checkbox("Resize Output", value=True, key="res")
        if config.resize:
            config.resize_width = st.number_input("Output Width", 64, 2048, 640, 64, key="res_w")
            config.resize_height = st.number_input("Output Height", 64, 2048, 640, 64, key="res_h")
    
    return config


def verify_and_load_files(image_files, label_files) -> Tuple[List[np.ndarray], List, dict]:
    """Load and verify images with matching labels.
    
    Returns:
        images: List of loaded images
        labels: List of bboxes for each image
        verification_report: Dict with matched/unmatched info
    """
    images = []
    labels = []
    yolo_processor = YOLOProcessor()
    temp_dir = Path(tempfile.mkdtemp())
    
    matched = []
    unmatched = []
    
    # Create lookup for label files
    label_lookup = {}
    if label_files:
        for lbl in label_files:
            # Remove .txt extension to match with image stems
            name_without_ext = Path(lbl.name).stem
            label_lookup[name_without_ext] = lbl
    
    for img_file in image_files:
        # Save image temporarily
        img_path = temp_dir / img_file.name
        with open(img_path, 'wb') as f:
            f.write(img_file.getbuffer())
        
        # Load image
        image = cv2.imread(str(img_path))
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
            
            # Try to find matching label file
            image_stem = img_path.stem
            
            if image_stem in label_lookup:
                # Found matching label
                matching_label = label_lookup[image_stem]
                lbl_path = temp_dir / matching_label.name
                with open(lbl_path, 'wb') as f:
                    f.write(matching_label.getbuffer())
                
                try:
                    bboxes = yolo_processor.parse_yolo_label(lbl_path)
                    labels.append(bboxes)
                    matched.append((img_file.name, matching_label.name))
                except Exception as e:
                    labels.append([])
                    unmatched.append((img_file.name, f"Error reading label: {str(e)}"))
            else:
                # No matching label found
                labels.append([])
                unmatched.append((img_file.name, "No matching .txt file"))
    
    verification_report = {
        'total_images': len(image_files),
        'loaded_images': len(images),
        'matched_pairs': len(matched),
        'unmatched_images': len(unmatched),
        'matched': matched,
        'unmatched': unmatched
    }
    
    return images, labels, verification_report


def load_uploaded_files(image_files, label_files) -> Tuple[List[np.ndarray], List]:
    """Load uploaded images and labels (legacy)."""
    images, labels, _ = verify_and_load_files(image_files, label_files)
    return images, labels


def main():
    """Main application entry point."""
    init_session_state()
    
    st.title("Data Augmentation Studio")
    st.markdown("**Professional-grade image augmentation for computer vision**")
    
    # Sidebar configuration
    config = render_sidebar()
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload", "🔄 Augment", "📥 Download", "📸 Demo"])
    
    with tab1:
        st.header("Upload Images")
        
        col1, col2 = st.columns(2)
        
        with col1:
            image_files = st.file_uploader(
                "Upload Images",
                type=['jpg', 'jpeg', 'png', 'bmp'],
                accept_multiple_files=True,
                key='image_upload'
            )
        
        with col2:
            label_files = st.file_uploader(
                "Upload YOLO Labels (Optional)",
                type=['txt'],
                accept_multiple_files=True,
                key='label_upload'
            )
        
        if image_files:
            if st.button("Load Files", type="primary"):
                with st.spinner("Loading and verifying files..."):
                    images, labels, verification = verify_and_load_files(image_files, label_files)
                    st.session_state.uploaded_images = images
                    st.session_state.uploaded_labels = labels
                    st.session_state.verification_report = verification
                    
                    # Display verification report
                    st.success(f"Loaded {verification['loaded_images']} images")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Images", verification['total_images'])
                    with col2:
                        st.metric("Matched Labels", verification['matched_pairs'])
                    with col3:
                        st.metric("Missing", verification['unmatched_images'])
                    with col4:
                        match_pct = (verification['matched_pairs'] / verification['total_images'] * 100) if verification['total_images'] > 0 else 0
                        st.metric("Match Rate", f"{match_pct:.0f}%")
                    
                    # Show matched files
                    if verification['matched']:
                        with st.expander("Matched Image-Label Pairs", expanded=True):
                            for img_name, lbl_name in verification['matched']:
                                st.write(f"✓ {img_name} <-> {lbl_name}")
                    
                    # Show unmatched files with warnings
                    if verification['unmatched']:
                        with st.expander("Unmatched Images (No Labels)", expanded=False):
                            for img_name, reason in verification['unmatched']:
                                st.warning(f"⚠️ {img_name}: {reason}")
        
        # DETAILED PREVIEW WITH ANNOTATIONS
        if st.session_state.uploaded_images:
            st.subheader("Uploaded Images with Annotations")
            
            # Statistics
            total_imgs = len(st.session_state.uploaded_images)
            labeled_imgs = sum(1 for lbl in st.session_state.uploaded_labels if lbl)
            unlabeled_imgs = total_imgs - labeled_imgs
            
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("Total Images", total_imgs)
            with col_stat2:
                st.metric("With Annotations", labeled_imgs, delta=f"+{labeled_imgs}")
            with col_stat3:
                st.metric("Without Annotations", unlabeled_imgs, delta=f"-{unlabeled_imgs}")
            
            st.divider()
            
            # View options
            view_mode = st.radio(
                "Preview Mode",
                ["Grid View (All)", "Individual View", "Detailed Inspector"],
                key="upload_view_mode",
                horizontal=True
            )
            
            if view_mode == "Grid View (All)":
                # Show all images in grid format
                cols_per_row = 4
                for i in range(0, total_imgs, cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        idx = i + j
                        if idx < total_imgs:
                            with cols[j]:
                                display_img = st.session_state.uploaded_images[idx].copy()
                                has_labels = bool(st.session_state.uploaded_labels[idx])
                                bbox_count = len(st.session_state.uploaded_labels[idx]) if has_labels else 0
                                
                                # Draw annotations prominently
                                if has_labels:
                                    display_img = draw_rotated_bboxes(
                                        display_img,
                                        st.session_state.uploaded_labels[idx],
                                        color=(0, 255, 0),
                                        thickness=2
                                    )
                                
                                display_img = resize_image(display_img, max_width=250, max_height=250)
                                caption = f"Image {idx+1}\n[{bbox_count} boxes]" if has_labels else f"Image {idx+1}\n[No Labels]"
                                st.image(display_img, caption=caption, use_container_width=True)
            
            elif view_mode == "Individual View":
                # Show one image at a time with full details
                selected_idx = st.slider(
                    "Select Image",
                    0,
                    total_imgs - 1,
                    0
                )
                
                st.divider()
                
                display_img = st.session_state.uploaded_images[selected_idx].copy()
                has_labels = bool(st.session_state.uploaded_labels[selected_idx])
                
                col_view1, col_view2 = st.columns([2, 1])
                
                with col_view1:
                    if has_labels:
                        display_img = draw_rotated_bboxes(display_img, st.session_state.uploaded_labels[selected_idx])
                        st.image(display_img, caption=f"Image {selected_idx+1} with Annotations", use_container_width=True)
                    else:
                        st.image(display_img, caption=f"Image {selected_idx+1} (No Annotations)", use_container_width=True)
                
                with col_view2:
                    st.write(f"**Image Number:** {selected_idx+1}")
                    st.write(f"**Dimensions:** {display_img.shape[1]} x {display_img.shape[0]}")
                    
                    if has_labels:
                        bbox_list = st.session_state.uploaded_labels[selected_idx]
                        st.write(f"**Bboxes:** {len(bbox_list)}")
                        st.write("**Details:**")
                        for i, bbox in enumerate(bbox_list):
                            class_id, x, y, w, h = bbox
                            st.code(f"Box {i+1}: Class {int(class_id)}\nCenter: ({x:.3f}, {y:.3f})\nSize: {w:.3f} x {h:.3f}")
                    else:
                        st.info("No annotations for this image")
            
            elif view_mode == "Detailed Inspector":
                # Show each image with full annotation details
                for idx in range(total_imgs):
                    with st.expander(f"Image {idx+1} - {'LABELED' if st.session_state.uploaded_labels[idx] else 'NO LABELS'}", expanded=(idx==0)):
                        col_detail1, col_detail2 = st.columns([2, 1])
                        
                        with col_detail1:
                            display_img = st.session_state.uploaded_images[idx].copy()
                            has_labels = bool(st.session_state.uploaded_labels[idx])
                            
                            if has_labels:
                                display_img = draw_rotated_bboxes(display_img, st.session_state.uploaded_labels[idx])
                                st.image(display_img, use_container_width=True)
                            else:
                                st.image(display_img, use_container_width=True)
                        
                        with col_detail2:
                            st.write(f"**Dimensions:** {display_img.shape[1]} x {display_img.shape[0]}")
                            
                            if has_labels:
                                bbox_list = st.session_state.uploaded_labels[idx]
                                st.write(f"**Total Boxes:** {len(bbox_list)}")
                                st.write("**Annotations:**")
                                for i, bbox in enumerate(bbox_list, 1):
                                    class_id, x, y, w, h = bbox
                                    st.write(f"✓ Box {i}: Class {int(class_id)}")
                                    st.write(f"  └─ Center: ({x:.2%}, {y:.2%})")
                                    st.write(f"  └─ Size: {w:.2%} × {h:.2%}")
                            else:
                                st.warning("No annotations")
            
            st.divider()
    
    with tab2:
        st.header("Apply Augmentations")
        
        if not st.session_state.uploaded_images:
            st.info("Please upload images first (see Upload tab)")
        else:
            num_augmentations = st.slider(
                "Augmentations per Image",
                min_value=1,
                max_value=10,
                value=1
            )
            
            if st.button("Apply Augmentations", type="primary"):
                pipeline = AugmentationPipeline(config)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                total = len(st.session_state.uploaded_images) * num_augmentations
                images_with_labels = 0
                
                for img_idx, (image, labels) in enumerate(
                    zip(st.session_state.uploaded_images, st.session_state.uploaded_labels)
                ):
                    if labels:
                        images_with_labels += 1
                    
                    for aug_idx in range(num_augmentations):
                        status_text.text(
                            f"Processing image {img_idx+1}/{len(st.session_state.uploaded_images)} - "
                            f"Augmentation {aug_idx+1}/{num_augmentations}"
                        )
                        
                        result = pipeline.apply(image, labels)
                        result['original_idx'] = img_idx
                        result['aug_idx'] = aug_idx
                        results.append(result)
                        
                        progress = len(results) / total
                        progress_bar.progress(progress)
                
                st.session_state.augmented_results = results
                status_text.text("")
                st.success(f"Generated {len(results)} augmented images")
                
                # Show augmentation summary
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"Images with annotations: {images_with_labels}/{len(st.session_state.uploaded_images)}")
                with col2:
                    annotations_count = sum(1 for r in results if r['bboxes'])
                    st.info(f"Augmented images with bboxes: {annotations_count}/{len(results)}")
            
            # Display results with transformed annotations
            if st.session_state.augmented_results:
                st.subheader("Results with Transformed Annotations")
                
                # Display mode selection
                display_mode = st.selectbox(
                    "Annotation Display Mode",
                    ["Standard Boxes", "Rotated Boxes", "Both"],
                    key="display_mode_aug"
                )
                
                display_count = st.slider(
                    "Display Count",
                    min_value=1,
                    max_value=min(12, len(st.session_state.augmented_results)),
                    value=min(6, len(st.session_state.augmented_results))
                )
                
                cols_per_row = 3
                for i in range(0, display_count, cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        idx = i + j
                        if idx < display_count:
                            result = st.session_state.augmented_results[idx]
                            with cols[j]:
                                display_img = result['image'].copy()
                                has_bboxes = bool(result['bboxes'])
                                
                                if has_bboxes:
                                    if display_mode == "Rotated Boxes":
                                        display_img = draw_rotated_bboxes(display_img, result['bboxes'])
                                    elif display_mode == "Both":
                                        # Draw both standard and rotated
                                        display_img = draw_bboxes(display_img, result['bboxes'], color=(0, 255, 0), thickness=1)
                                        display_img = draw_rotated_bboxes(display_img, result['bboxes'], color=(255, 0, 0), thickness=2)
                                    else:  # Standard
                                        display_img = draw_bboxes(display_img, result['bboxes'])
                                    
                                    display_img = resize_image(display_img, max_width=300, max_height=300)
                                    caption = f"Aug {idx+1} [Labeled]"
                                else:
                                    display_img = resize_image(display_img, max_width=300, max_height=300)
                                    caption = f"Aug {idx+1} [No Labels]"
                                
                                st.image(
                                    display_img,
                                    caption=caption,
                                    use_container_width=True
                                )
    
    with tab3:
        st.header("Download Results")
        
        if not st.session_state.augmented_results:
            st.info("Generate augmentations first (see Augment tab)")
        else:
            st.write(f"**Total augmented images:** {len(st.session_state.augmented_results)}")
            
            # Save all results
            if st.button("Prepare Download", type="primary"):
                with st.spinner("Saving files..."):
                    file_manager = st.session_state.file_manager
                    file_manager.clear_output_dir()
                    
                    for idx, result in enumerate(st.session_state.augmented_results):
                        file_manager.save_augmented_image(
                            result['image'],
                            f"aug_{idx:04d}",
                            result['bboxes']
                        )
                    
                    st.success("Files prepared for download")
            
            # Create and offer ZIP download
            output_files = st.session_state.file_manager.get_output_files()
            if output_files:
                zip_data = create_zip_archive(output_files)
                
                col_download, col_info = st.columns([2, 1])
                with col_download:
                    st.download_button(
                        label="Download ZIP Archive",
                        data=zip_data,
                        file_name="augmented_dataset.zip",
                        mime="application/zip"
                    )
                with col_info:
                    st.info(f"Archive: {len(output_files)} files")
    
    with tab4:
        st.header("Demo & Samples")
        
        st.markdown("""
        **Generate and preview sample augmentations** with a built-in sample image and annotations and annotations.
        """)
        
        if st.button("Generate Demo Sample", type="primary"):
            with st.spinner("Creating sample..."):
                import numpy as np
                
                # Create sample image
                height, width = 500, 500
                image = np.ones((height, width, 3), dtype=np.uint8) * 200
                
                # Add colored shapes
                cv2.rectangle(image, (50, 50), (150, 150), (255, 0, 0), -1)
                cv2.circle(image, (350, 100), 60, (0, 255, 0), -1)
                pts = np.array([[100, 400], [200, 300], (200, 400)], np.int32)
                cv2.fillPoly(image, [pts], (0, 0, 255))
                cv2.ellipse(image, (380, 380), (70, 50), 45, 0, 360, (0, 255, 255), -1)
                
                # Add grid
                for i in range(0, width, 50):
                    cv2.line(image, (i, 0), (i, height), (150, 150, 150), 1)
                for i in range(0, height, 50):
                    cv2.line(image, (0, i), (width, i), (150, 150, 150), 1)
                
                # YOLO bboxes
                bboxes = [
                    (0, 0.15, 0.15, 0.2, 0.2),
                    (1, 0.7, 0.2, 0.24, 0.24),
                    (2, 0.3, 0.8, 0.2, 0.24),
                    (3, 0.76, 0.76, 0.28, 0.2)
                ]
                
                st.session_state.demo_image = image
                st.session_state.demo_bboxes = bboxes
                st.success("Sample created with annotations")
        
        if hasattr(st.session_state, 'demo_image'):
            st.subheader("Sample Transformations")
            
            demo_config = AugmentationConfig()
            
            # Quick presets
            preset = st.selectbox(
                "Quick Preset",
                ["None", "Light", "Medium", "Strong", "Custom"]
            )
            
            if preset == "Light":
                demo_config.horizontal_flip = True
                demo_config.brightness = True
                demo_config.brightness_limit = 0.1
            elif preset == "Medium":
                demo_config.rotate = True
                demo_config.rotate_limit = 20
                demo_config.brightness = True
                demo_config.brightness_limit = 0.2
                demo_config.gaussian_blur = True
                demo_config.blur_limit = 3
            elif preset == "Strong":
                demo_config.rotate = True
                demo_config.rotate_limit = 45
                demo_config.perspective = True
                demo_config.brightness = True
                demo_config.saturation = True
                demo_config.gaussian_blur = True
                demo_config.cutout = True
            elif preset == "Custom":
                col1, col2, col3 = st.columns(3)
                with col1:
                    demo_config.rotate = st.checkbox("Rotate")
                    demo_config.scale = st.checkbox("Scale")
                with col2:
                    demo_config.brightness = st.checkbox("Brightness")
                    demo_config.hue = st.checkbox("Hue")
                with col3:
                    demo_config.gaussian_blur = st.checkbox("Blur")
                    demo_config.cutout = st.checkbox("Cutout")
            
            if st.button("Preview Augmentation", type="primary"):
                with st.spinner("Applying augmentation..."):
                    pipeline = AugmentationPipeline(demo_config)
                    result = pipeline.apply(st.session_state.demo_image, st.session_state.demo_bboxes)
                    
                    # Display comparison with transformed annotations
                    st.subheader("Augmentation Preview - Annotations Transform with Image")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        img_orig = draw_rotated_bboxes(st.session_state.demo_image.copy(), st.session_state.demo_bboxes)
                        st.image(resize_image(img_orig), caption="Original [Annotated]", use_container_width=True)
                    
                    with col2:
                        img_aug = draw_rotated_bboxes(result['image'].copy(), result['bboxes'])
                        st.image(resize_image(img_aug), caption="Augmented [Transformed Boxes]", use_container_width=True)
                    
                    # Show bbox transformation details
                    orig_bbox_count = len(st.session_state.demo_bboxes)
                    aug_bbox_count = len(result['bboxes'])
                    
                    col_info1, col_info2 = st.columns(2)
                    with col_info1:
                        st.metric("Original Bboxes", orig_bbox_count)
                    with col_info2:
                        st.metric("Augmented Bboxes", aug_bbox_count)
                    
                    st.success(f"Transforms applied: {', '.join(pipeline.get_active_transforms())}")


if __name__ == "__main__":
    main()
